"""Camera handoff audit. Track only observed vehicles. Instance labels are used solely to score."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from rvr.data.nuscenes_mini import Index,CHANNELS,VALID,pose


@dataclass
class Observation:
    xyz: np.ndarray
    camera: int
    box: np.ndarray
    count: int
    track: int=-1
    color: np.ndarray | None=None


def assign(cost,limit):
    """Maximize the number of gated pairs first, minimize cost second."""
    if not cost.size:return []
    valid=cost<=limit
    r,c=linear_sum_assignment(np.where(valid,cost,(limit+1)*(min(cost.shape)+1)))
    return [(i,j) for i,j in zip(r,c) if valid[i,j]]


def unambiguous(dist,limit=1.8,margin=.45):
    """Reject close competing candidates in either direction, even after assignment."""
    result=[]
    for i,j in assign(dist,limit):
        others=np.r_[np.delete(dist[i],j),np.delete(dist[:,j],i)]
        if not np.any(others<dist[i,j]+margin):
            result.append((i,j))
    return result


def associate(views,previous,counter,shared=True,strict=False):
    """Merge simultaneous cross-camera surfaces followed by constant-velocity association."""
    groups=[]
    for row in sorted(views,key=lambda r:-r.count):
        near=[(np.linalg.norm(row.xyz[:2]-g[0].xyz[:2]),k)
              for k,g in enumerate(groups) if all(item.camera!=row.camera for item in g)]
        if near and min(near)[0]<1.45 and shared:
            groups[min(near)[1]].append(row)
        else:groups.append([row])
    dist=np.full((len(previous),len(groups)),1e3)
    for i,(tid,center,velocity,cam) in enumerate(previous):
        for j,g in enumerate(groups):
            if shared or cam==g[0].camera:
                dist[i,j]=np.linalg.norm(center+velocity-g[0].xyz[:2])
    links={j:i for i,j in (unambiguous(dist) if strict else assign(dist,3.4))}
    state=[]
    for j,g in enumerate(groups):
        p=g[0].xyz[:2]
        if j in links:
            tid,center,velocity,_=previous[links[j]]
            velocity=.30*velocity+.70*(p-center)
        else:
            tid=counter
            counter+=1
            velocity=np.zeros(2)
        state.append((tid,p,velocity,g[0].camera))
        for item in g:item.track=tid
    return state,counter


def image_points(world,K,world_to_camera):
    q=(world@world_to_camera[:3,:3].T+world_to_camera[:3,3])@K.T
    return q[:,:2]/np.maximum(q[:,2:3],.001),q[:,2]


def observations(rgb,world,cam,K,inv,pred):
    """Take a robust LiDAR surface location from the current instance mask."""
    h,w=rgb.shape[:2]
    uv,z=image_points(world,K,inv)
    u,v=np.rint(uv).astype('int64').T
    ok=(z>1)&(z<65)&(u>=0)&(u<w)&(v>=0)&(v<h)
    pts=world[ok]
    result=[]
    for box,mask in pred:
        selected=pts[mask[v[ok],u[ok]]]
        if len(selected)<4:continue
        center=np.median(selected,axis=0)
        valid=selected[np.linalg.norm(selected-center,axis=1)<3.]
        if len(valid)<4:continue
        color=np.median(rgb[mask],axis=0)
        result.append(Observation(np.median(valid,axis=0),cam,box,len(valid),color=color))
    return result


def truth_boxes(labels,K,inv,w,h):
    signs=np.array(np.meshgrid([-1,1],[-1,1],[-1,1])).reshape(3,-1).T
    out=[]
    for b in labels:
        points=signs*np.array(b['size'])[[1,0,2]]*.5
        M=pose(b)
        uv,z=image_points(points@M[:3,:3].T+M[:3,3],K,inv)
        if z.min()<=.5:continue
        uv=uv.clip([0,0],[w,h])
        p,q=uv.min(0),uv.max(0)
        if (q-p).prod()>=64:out.append((b['instance_token'],np.r_[p,q]))
    return out


def overlap(a,b):
    left=np.maximum(a[:2],b[:2])
    right=np.minimum(a[2:],b[2:])
    area=(right-left).clip(0).prod()
    return area/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-area)


def identities(views,labels):
    matched=defaultdict(list)
    for cam,truth in enumerate(labels):
        obs=[item for item in views if item.camera==cam]
        if not obs or not truth:continue
        cost=np.array([[1-overlap(o.box,box) for o in obs] for _,box in truth])
        for j,i in assign(cost,.5):
            matched[truth[j][0]].append(obs[i])
    return matched


def evaluate(frames,shared,strict=False,tracker=associate):
    state=[]
    counter=0
    prev={}
    stats=dict(keyframes=len(frames),matched=0,adjacent=0,kept=0,changes=0,retained=0,
               wrong_links=0,linked=0,simultaneous=0,merged=0)
    for views,truth in frames:
        state,counter=tracker(views,state,counter,shared,strict)
        matches=identities(views,truth)
        current={}
        for gt,rows in matches.items():
            if len(rows)>1:
                stats['simultaneous']+=1
                stats['merged']+=int(len({r.track for r in rows})==1)
            r=max(rows,key=lambda x:x.count)
            current[gt]=(r.track,r.camera)
            stats['matched']+=1
            if gt in prev:
                tid,cam=prev[gt]
                stats['adjacent']+=1
                stats['kept']+=int(tid==r.track)
                if cam!=r.camera:
                    stats['changes']+=1
                    stats['retained']+=int(tid==r.track)
            old=[key for key,(tid,_) in prev.items() if tid==r.track]
            if old:
                stats['linked']+=1
                stats['wrong_links']+=int(gt not in old)
        prev=current
    return stats


def gather(db,scene,net,vehicles):
    import torch
    root=db.scenes[scene]['token']
    rows={k:{r['sample_token']:r for r in db.frames[root,k] if r['is_key_frame']} for k in CHANNELS}
    frames=[]
    for sample in sorted(db.keys[root],key=lambda x:x['timestamp']):
        key=sample['token']
        laser=rows['LIDAR_TOP'][key]
        xyz=np.fromfile(db.path(laser),dtype='<f4').reshape(-1,5)[:,:3]
        m=db.sensor(laser)
        world=xyz@m[:3,:3].T+m[:3,3]
        views=[]
        cameras=[]
        rgbs=[]
        for cam,k in enumerate(CHANNELS[:-1]):
            r=rows[k][key]
            rgb=cv2.imread(str(db.path(r)),cv2.IMREAD_REDUCED_COLOR_4)
            if rgb is None:raise ValueError('Missing camera')
            h,w=rgb.shape[:2]
            K=np.diag([w/r['width'],h/r['height'],1])@db.cal[r['calibrated_sensor_token']]['camera_intrinsic']
            cameras.append((K,np.linalg.inv(db.sensor(r)),w,h))
            rgbs.append(rgb[:,:,::-1])
        with torch.inference_mode():
            for start in range(0,6,2):
                tensor=torch.tensor(np.stack(rgbs[start:start+2]),device='cuda').permute(0,3,1,2).float()/255
                for c,pred in enumerate(net(list(tensor)),start):
                    keep=torch.isin(pred['labels'],pred['labels'].new_tensor([3,4,6,8]))&(pred['scores']>=.5)
                    selected=zip(pred['boxes'][keep].cpu().numpy(),(pred['masks'][keep,0]>.5).cpu().numpy())
                    views.extend(observations(rgbs[c],world,c,*cameras[c][:2],selected))
        boxes=[b for b in db.boxes[key] if b['instance_token'] in vehicles]
        truth=[truth_boxes(boxes,*c) for c in cameras]
        frames.append((views,truth))
        if len(frames)%10==0:print(scene,len(frames),flush=True)
    return frames


def main(experiment=None):
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    from rvr.data.six_masks import SHA
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    weights=Path('tmp/base15/maskrcnn.pth')
    with weights.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unexpected detector')
    net=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=384,max_size=672)
    net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    net.cuda().eval()
    db=Index(Path('tmp/v9/mini'))
    def rows(key):return json.loads((db.root/'v1.0-mini'/(key+'.json')).read_text())
    classes={r['token'] for r in rows('category') if r['name'].startswith(
        ('vehicle.car','vehicle.bus','vehicle.truck','vehicle.motorcycle'))}
    vehicles={r['token'] for r in rows('instance') if r['category_token'] in classes}
    results={}
    # 0655 is a diffusion-training scene but is untouched by the initial tracker audit.
    for scene in (*VALID,'0655'):
        frames=gather(db,scene,net,vehicles)
        results[scene]=dict(separate=evaluate(frames,False),shared=evaluate(frames,True),
                            strict=evaluate(frames,True,True))
        if experiment:results[scene].update(experiment(frames))
        print(scene,results[scene])
    Path('benchmarks/v19-tracks.json' if experiment else 'benchmarks/v18-tracks.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
