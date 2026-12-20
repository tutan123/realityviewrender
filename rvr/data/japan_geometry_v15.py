"""Feed calibrated Japanese LiDAR and tracked boxes to upstream RealityView geometry.

This bridge uses the recorded depths and instance IDs, not Pi3X or GMOS-S.
No projected image or scene metadata is required by the generation model
other than the final warp, its two masks and the target cameras.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from rvr.data.cross_scenes import Index,JP,WIDE,japan_groups
from rvr.data.nuscenes_mini import CHANNELS,depth_map,pose
from rvr.official.official_checkout import upstream
from rvr.data.pcd_xyz import load_xyz

SIZE=(480,310)
NATIVE=(832,480)


def calibration(db,r,size):
    cal=db.cal[r['calibrated_sensor_token']]
    if any((cal.get('distortion') or {}).values()):
        raise ValueError('Only rectified source cameras are supported')
    k=np.diag([size[0]/r['width'],size[1]/r['height'],1.])@np.array(cal['camera_intrinsic'])
    if not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0:
        raise ValueError('Invalid calibration')
    return k


def read_rgb(db,r,size):
    x=cv2.imread(str(db.path(r)))
    if x is None or x.shape[:2]!=(r['height'],r['width']):
        raise ValueError('Missing image or calibration resolution mismatch')
    return cv2.cvtColor(cv2.resize(x,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)


def tracked_mask(xyz,valid,boxes,origin):
    """Only mark *visible points* in oriented 3-D instances, never an entire 2-D hull."""
    mask=np.zeros_like(valid)
    if not boxes or not valid.any():return mask
    pts=xyz[valid]
    tree=cKDTree(pts)
    moving=np.zeros(len(pts),bool)
    for b in boxes:
        obj=origin@pose(b)
        half=np.array(b['size'])[[1,0,2]]*.5+.15
        ids=tree.query_ball_point(obj[:3,3],np.linalg.norm(half))
        if ids:
            q=(pts[ids]-obj[:3,3])@obj[:3,:3]
            moving[ids]|=(np.abs(q)<=half).all(axis=1)
    mask[valid]=moving
    return mask


def exposure_gains(xyz,colors,valid,moving,k,poses,z,previous):
    """Match overlapping static surfaces using current observations and past gains."""
    from realityview.preprocessing import exposure
    views=[]
    for i,(im,depth) in enumerate(zip(colors,z)):
        blur=cv2.blur(im,(5,5))
        mask=valid[i]&~moving[i]&(depth>2)&(depth<65)
        mask&=(blur.min(2)>22)&(blur.max(2)<241)
        mask&=cv2.dilate(depth,None)-cv2.erode(depth,None)<.08*depth
        y,x=np.nonzero(mask[2::5,2::5])
        y,x=y*5+2,x*5+2
        views.append((xyz[i,y,x],blur[y,x],k[i]@np.linalg.inv(poses[i])[:3],depth,mask,blur))
    order=np.argsort(np.arctan2(poses[:,1,2],poses[:,0,2]))
    edges=[]
    n=len(views)
    offset=n if previous is not None else 0
    for i,j in zip(order,np.roll(order,-1)):
        a,b=exposure.correspondences(views[i],views[j])
        if len(a)<30:continue
        logs=np.log(b.astype('f')/a)
        delta=np.median(logs,axis=0)
        spread=np.median(np.abs(logs-delta))
        edges.append((i+offset,j+offset,delta,min(1,len(a)/220)/(1+(spread/.10)**2)))
    return exposure.solve(1+int(previous is not None),n,edges,previous)[-1]


def cloud(db,group,origin,ego,previous):
    from realityview.render import unproject
    from realityview.preprocessing import exposure
    sensors=group[:-1]
    k=np.stack([calibration(db,r,SIZE) for r in sensors])
    cameras=np.stack([origin@db.sensor(r) for r in sensors])
    lidar=origin@db.sensor(group[-1])
    pts=load_xyz(db.path(group[-1]))
    depths=np.stack([depth_map(pts,np.linalg.inv(cam)@lidar,K,*SIZE)
                     for K,cam in zip(k,cameras)])
    images=[read_rgb(db,r,SIZE) for r in sensors]
    valid=depths>1.6
    data=dict(depth=depths,intrinsics=k,camera_to_world=cameras,valid=valid,
              moving=np.zeros_like(valid),stats=[])
    xyz,colors,valid=unproject(data,images,filter_flying_points=True)
    # Exclude samples inside the recording vehicle before the cross-camera z-test.
    inv=np.linalg.inv(ego)
    body=xyz@inv[:3,:3].astype('f').T+inv[:3,3].astype('f')
    valid&=~((body[...,0]>-2.4)&(body[...,0]<2.5)&(abs(body[...,1])<1.04))
    boxes=db.boxes[group[0]['sample_token']]
    moving=tracked_mask(xyz,valid,boxes,origin)
    gains=exposure_gains(xyz,colors,valid,moving,k,cameras,depths,previous)
    exposure.apply(colors,gains)
    points=xyz[valid],colors[valid],moving[valid]
    exposure.reduce_road_cast(*points,inv,0.)
    return points,gains,valid.sum((1,2)),{b['instance_token'] for b in boxes}


def prepare(db,name,start,n,out,asset,mode,history):
    from realityview import render,trajectory,vehicle
    groups=japan_groups(db,name,start,n)
    stamps=np.array([[r['timestamp'] for r in g] for g in groups],dtype=np.int64)
    skew=abs(stamps-stamps[:,:1]).max()
    if skew>50000 or not (np.diff(stamps,axis=0)>0).all():
        raise ValueError('Asynchronous or repeated exposures')
    origin=np.linalg.inv(pose(db.ego[groups[0][0]['ego_pose_token']]))
    poses=[origin@pose(db.ego[g[0]['ego_pose_token']]) for g in groups]
    front=mode=='front'
    if not front:
        car=vehicle.load_black_car(asset)
        if mode=='follow':
            mounts,ks,_=trajectory.follow(0,n)
        else:
            mount=np.linalg.inv(poses[0])@origin@db.sensor(groups[0][0])
            mounts,ks,_=trajectory.orbit(mount,0,calibration(db,groups[0][0],NATIVE),n)
    cloud_cache={}
    rows=[]
    truth=[]
    coverage=[]
    counts=[]
    instances=set()
    gains=None
    for i,(g,ego) in enumerate(zip(groups,poses)):
        sensors=[g[-1],*g[1:7]] if front else g[:7]
        if front:
            if g[0]['filename'] in {r['filename'] for r in sensors}:raise ValueError('Reference leakage')
            target=origin@db.sensor(g[0])
            tk=calibration(db,g[0],NATIVE)
            truth.append(read_rgb(db,g[0],NATIVE))
        else:
            target=ego@mounts[i]
            tk=ks[i]
            if mode=='orbit' or not i:
                mesh=vehicle.layer(car,mounts[i],tk[[0,1,0,1],[0,1,2,2]])
        cloud_cache[i],gains,views,tracks=cloud(db,sensors,origin,ego,gains)
        counts.append(views)
        instances.update(tracks)
        point_view,cov=render.project(cloud_cache,i,target,tk,history_frames=history)
        cloud_cache.pop(i-history,None)
        if front:rgb,_,mask,motion=point_view
        else:rgb,mask,motion=render.composite(point_view,mesh)
        rows.append((read_rgb(db,sensors[0],NATIVE),calibration(db,sensors[0],NATIVE),
                     origin@db.sensor(sensors[0]),target,tk,rgb,mask,motion))
        coverage.append([cov['current_pixels'],cov['covered_pixels']])
        if i%5==0:print(name,mode,i,'support',round(float(mask.mean()),4),flush=True)
    src,k,poses,dest,tk,rgb,mask,motion=map(np.stack,zip(*rows))
    out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'scene.npz',rgb=src,K=k.astype('f'),c2w=poses.astype('f'),
             target_K=tk.astype('f'),target_c2w=dest.astype('f'),warp=rgb,valid=mask,motion=motion)
    if front:np.save(out/'reference.npy',np.stack(truth))
    names=[WIDE if front else CHANNELS[0],*CHANNELS[1:6]]
    current,filled=np.mean(coverage,axis=0)/np.prod(NATIVE)
    stats=dict(site=name,mode=mode,start=start,frames=n,max_skew_ms=float(skew/1000),
               active_source_points=dict(zip(names,np.sum(counts,axis=0).tolist())),
               tracked_instance_ids=len(instances),history=history,current=float(current),
               filled=float(filled),with_mesh=float(mask.mean()),motion=float(motion.mean()))
    (out/'info.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--asset',type=Path,default=Path('tmp/wan15/sedan.glb'))
    p.add_argument('--sites',nargs='+',default=['15367','1341','2144'])
    p.add_argument('--modes',nargs='+',choices=['follow','orbit','front'],default=['follow','front'])
    p.add_argument('--history',type=int,default=10)
    p.add_argument('--frames',type=int,default=37)
    p.add_argument('--out',type=Path,default=Path('tmp/geo15'))
    a=p.parse_args()
    if not 17<=a.frames<=32767 or a.history<0:p.error('Expected 17..32767 frames and nonnegative history')
    cv2.setNumThreads(1)
    upstream(a.official)
    index=Index(a.data,'v2.X-train',(WIDE,))
    starts={**JP,'4651':129,'1987':75}
    for site in a.sites:
        for mode in a.modes:
            prepare(index,site,starts[site],a.frames,a.out/mode/('jp'+site),a.asset,mode,a.history)
