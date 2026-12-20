"""Prepare calibrated six-camera mini scenes for DriveRender, using local nuScenes files.

Camera frames are matched by exposure time. Only camera images, LIDAR_TOP and
the necessary metadata are read. The virtual chase camera has no ground-truth
images. Ground/sky completion and dynamic box masks are approximate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tarfile
from collections import defaultdict

import cv2
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

# nuScenes devkit python-sdk/nuscenes/utils/splits.py, mini_train and mini_val.
TRAIN=('0061','0553','0655','0757','0796','1077','1094','1100')
VALID=('0103','0916')
CHANNELS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK_RIGHT','CAM_BACK','LIDAR_TOP')
TABLES=('scene','sample','sample_data','calibrated_sensor','sensor','ego_pose',
        'sample_annotation','instance','category')
SHA256='e5d9c2b5ced29f9e3d39651e2093d27e892d0571f10962409974b21033a254ee'


def unpack(archive,root):
    with archive.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA256:
            raise ValueError('Unexpected v1.0-mini.tgz checksum')
    root.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'r|gz') as src:
        for m in src:
            p=Path(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts:continue
            table=len(p.parts)==2 and p.parts[0]=='v1.0-mini' and p.stem in TABLES and p.suffix=='.json'
            data=(len(p.parts)==3 and p.parts[0] in ('sweeps','samples') and
                  p.parts[1] in CHANNELS and p.suffix in ('.jpg','.bin'))
            if not (table or data):continue
            target=(root/p).resolve()
            if not target.is_relative_to(root.resolve()):raise ValueError('Unexpected archive path')
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and target.stat().st_size==m.size:continue
            with src.extractfile(m) as inp,target.open('wb') as dst:shutil.copyfileobj(inp,dst)


def pose(rec):
    mat=np.eye(4)
    mat[:3,:3]=Rotation.from_quat(np.roll(rec['rotation'],-1)).as_matrix()
    mat[:3,3]=rec['translation']
    return mat


def chase():
    # nuScenes vehicle axes (forward,left,up) from OpenCV (right,down,forward).
    s,c=np.sin(.27),np.cos(.27)
    return np.array([[0,-s,c,-10],[-1,0,0,0],[0,-c,-s,3.9],[0,0,0,1]],float)


def sync(streams,n,max_skew=50000):
    """Match to front exposures, never pair one image to two output frames."""
    ts=[np.array([x['timestamp'] for x in rows],dtype=np.int64) for rows in streams]
    if any(len(t)<n or np.any(np.diff(t)<=0) for t in ts):
        raise ValueError('Missing or unordered sensor stream')
    used=np.full(len(ts),-1)
    candidates=[]
    for stamp in ts[0]:
        if any(j+1>=len(t) for t,j in zip(ts,used)):break
        ids=np.array([j+1+abs(t[j+1:]-stamp).argmin() for t,j in zip(ts,used)])
        skew=max(abs(t[j]-stamp) for t,j in zip(ts,ids))
        if skew>max_skew:continue
        candidates.append([rows[j] for rows,j in zip(streams,ids)])
        used=ids
    if len(candidates)<n:raise ValueError(f'Only {len(candidates)} aligned timestamps, need {n}')
    # Center the contiguous sequence within the clip, without joining scenes.
    start=(len(candidates)-n)//2
    return candidates[start:start+n]


class Index:
    def __init__(self,root,version='v1.0-mini',extra=()):
        self.root=root.resolve()
        def rows(name):
            return json.loads((root/version/(name+'.json')).read_text('utf8'))
        def index(name):return {r['token']:r for r in rows(name)}
        self.cal=index('calibrated_sensor')
        self.ego=index('ego_pose')
        sensors=index('sensor')
        self.scenes={s['name'][6:]:s for s in rows('scene')}
        keys=index('sample')
        self.keys=defaultdict(list)
        for k in keys.values():self.keys[k['scene_token']].append(k)
        self.frames=defaultdict(list)
        for r in rows('sample_data'):
            chan=sensors[self.cal[r['calibrated_sensor_token']]['sensor_token']]['channel']
            if chan in CHANNELS+tuple(extra):
                key=keys[r['sample_token']]['scene_token']
                self.frames[key,chan].append(r)
        for seq in self.frames.values():seq.sort(key=lambda a:a['timestamp'])
        self.boxes=defaultdict(list)
        cat=index('category')
        objects=index('instance')
        for b in rows('sample_annotation'):
            group=cat[objects[b['instance_token']]['category_token']]['name']
            if group.startswith(('vehicle.','human.','animal')) or group in {
                    'Car','Bus','Bicycle','Motorcycle','Kickscooter','Pedestrian','Large Vehicle'}:
                self.boxes[b['sample_token']].append(b)

    def bundle(self,name,n):
        key=self.scenes[name]['token']
        return sync([self.frames[key,c] for c in CHANNELS],n)

    def path(self,r):
        path=(self.root/r['filename']).resolve()
        if not path.is_relative_to(self.root):raise ValueError('Invalid sensor path')
        return path

    def sensor(self,r):
        return pose(self.ego[r['ego_pose_token']])@pose(self.cal[r['calibrated_sensor_token']])

    def motion(self,name,stamp,target,K,w,h):
        # Boxes come from the nearest 2 Hz keyframe. They are a prior,
        # not a measured motion field or a source of texture.
        key=min(self.keys[self.scenes[name]['token']],key=lambda x:abs(x['timestamp']-stamp))
        mask=np.zeros((h,w),np.uint8)
        corners=np.array(np.meshgrid([-1,1],[-1,1],[-1,1])).reshape(3,-1).T
        w2c=np.linalg.inv(target)
        for b in self.boxes[key['token']]:
            M=w2c@pose(b)
            if not 2<M[2,3]<75:continue
            points=corners*(np.array(b['size'])[[1,0,2]]*.5)
            q=(points@M[:3,:3].T+M[:3,3])@K.T
            if q[:,2].min()<1:continue
            uv=np.rint(q[:,:2]/q[:,2:]).astype('int32')
            cv2.fillConvexPoly(mask,cv2.convexHull(uv),1)
        return mask.astype(bool)


def depth_map(points,lidar_to_cam,K,w,h):
    # Sparse measured returns -> local nearest-depth support. Do not interpolate
    # across the full image when the LiDAR did not observe a region.
    q=points@lidar_to_cam[:3,:3].T+lidar_to_cam[:3,3]
    q=q[(q[:,2]>1.4)&(q[:,2]<90)]
    pix=q@K.T
    uv=np.rint(pix[:,:2]/pix[:,2:]).astype('int32')
    u,v=uv.T
    ok=(u>=0)&(u<w)&(v>=0)&(v<h)
    z=np.full((h,w),np.inf,'f')
    np.minimum.at(z,(v[ok],u[ok]),q[ok,2])
    seen=np.isfinite(z)
    if seen.sum()<10:return np.zeros_like(z)
    distance,labels=cv2.distanceTransformWithLabels((~seen).astype('uint8'),
        cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    table=np.zeros(int(labels.max())+1,'f')
    table[labels[seen]]=z[seen]
    return np.where(distance<=.048*w,table[labels],0.).astype('f')


@njit(cache=True)
def splat(rgb,z,K,cam_ego,cam_target,TK,out,zbuf,owner,channel):
    h,w=rgb.shape[:2]
    for y in range(1,h-1):
        for x in range(1,w-1):
            a=(x-K[0,2])/K[0,0];b=(y-K[1,2])/K[1,1]
            vertical=cam_ego[2,0]*a+cam_ego[2,1]*b+cam_ego[2,2]
            d=z[y,x]
            if d==0 and vertical>.04:d=85.
            if vertical<-.022:
                road=-cam_ego[2,3]/vertical
                if (d>0 and abs(d-road)<.135*road) or (d==0 and road<10):
                    d=road
            # Reject ego bodywork close to the camera.
            if d<1.6:continue
            X=(cam_ego[0,0]*a+cam_ego[0,1]*b+cam_ego[0,2])*d+cam_ego[0,3]
            Y=(cam_ego[1,0]*a+cam_ego[1,1]*b+cam_ego[1,2])*d+cam_ego[1,3]
            if -1.25<X<3.7 and abs(Y)<1.02:continue
            Z=(cam_target[2,0]*a+cam_target[2,1]*b+cam_target[2,2])*d+cam_target[2,3]
            if Z<1.5:continue
            u=(cam_target[0,0]*a+cam_target[0,1]*b+cam_target[0,2])*d+cam_target[0,3]
            v=(cam_target[1,0]*a+cam_target[1,1]*b+cam_target[1,2])*d+cam_target[1,3]
            j=round(TK[0,0]*u/Z+TK[0,2]);i=round(TK[1,1]*v/Z+TK[1,2])
            if not (0<=j<w and 0<=i<h) or Z>=zbuf[i,j]:continue
            zbuf[i,j]=Z
            owner[i,j]=channel
            for c in range(3):out[i,j,c]=rgb[y,x,c]


def frame(db,name,group,w,h,TK,*,points=None,target_pose=None,read_mode=cv2.IMREAD_REDUCED_COLOR_4):
    front=group[0]
    target=pose(db.ego[front['ego_pose_token']])@chase() if target_pose is None else target_pose
    raw=np.fromfile(db.path(group[-1]),dtype='<f4').reshape(-1,5)[:,:3] if points is None else points
    lidar=db.sensor(group[-1])
    image=np.zeros((h,w,3),np.uint8)
    zbuf=np.full((h,w),1e6,'f')
    owner=np.full((h,w),6,np.uint8)
    for cam,r in enumerate(group[:-1]):
        rgb=cv2.imread(str(db.path(r)),read_mode)
        if rgb is None:raise ValueError('Unreadable camera frame')
        rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
        cal=db.cal[r['calibrated_sensor_token']]
        K=np.diag([w/r['width'],h/r['height'],1.])@np.array(cal['camera_intrinsic'])
        if cam==0:source,source_K=rgb,K
        M=db.sensor(r)
        z=depth_map(raw,np.linalg.inv(M)@lidar,K,w,h)
        splat(rgb,z,K,pose(cal),np.linalg.inv(target)@M,TK,image,zbuf,owner,cam)
    valid=owner<6
    # Fill only small sampling gaps. Never paint wide blind regions as observed.
    small=(cv2.morphologyEx(valid.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))>0)&~valid
    weight=cv2.GaussianBlur(valid.astype('f'),(5,5),1)
    fill=small&(weight>.24)
    image[fill]=(cv2.GaussianBlur(image.astype('f'),(5,5),1)[fill]/weight[fill,None]).clip(0,255)
    valid|=fill
    motion=db.motion(name,front['timestamp'],target,TK,w,h)&valid
    counts=np.bincount(owner.ravel(),minlength=7)[:6]
    return source[...,::-1],source_K,db.sensor(front),target,image[...,::-1],valid,motion,counts,zbuf


def history_ground(image,valid,motion,depth,target,K,stamps):
    """Fill near road gaps using only earlier directly projected, static, ground-consistent points."""
    n,h,w=valid.shape
    v,u=np.indices((h,w))
    rays=np.stack((u,v,np.ones_like(v)),-1)@np.linalg.inv(K).T
    rig=chase()
    directions=rays@rig[:3,:3].T
    z=-rig[2,3]/np.minimum(-1e-5,directions[:,:,2])
    xyz=directions*z[:,:,None]+rig[:3,3]
    near=(np.abs(xyz[:,:,1])<4.5)&(np.abs(xyz[:,:,0])<7)
    # Never recursively fill from history or use large holes as source evidence.
    direct=valid&~motion&(np.abs(depth-z)<.045*z)
    for i in range(1,n):
        y,x=np.where(near&~valid[i])
        points=rays[y,x]*z[y,x,None]
        for j in range(i-1,-1,-3):
            if not len(x) or stamps[i]-stamps[j]>2200000:break
            m=np.linalg.inv(target[j])@target[i]
            q=(points@m[:3,:3].T+m[:3,3])@K.T
            a,b=np.rint(q[:,:2]/np.maximum(q[:,2:],1.)).astype(int).T
            good=(a>=0)&(a<w)&(b>=0)&(b<h)&(q[:,2]>1)
            a,b=a.clip(0,w-1),b.clip(0,h-1)
            good&=direct[j,b,a]&(np.abs(q[:,2]-depth[j,b,a])<.06*q[:,2])
            image[i,y[good],x[good]]=image[j,b[good],a[good]]
            valid[i,y[good],x[good]]=True
            y,x,points=y[~good],x[~good],points[~good]


def prepare(db,name,root,n=117):
    if n<17 or n%20!=17:raise ValueError('Expected 17+20k frames')
    w,h=320,192
    TK=np.array([[221.,0,w/2],[0,221.,h/2],[0,0,1]],float)
    groups=db.bundle(name,n)
    stamps=np.array([[r['timestamp'] for r in g] for g in groups],np.int64)
    outputs=[frame(db,name,g,w,h,TK) for g in groups]
    rgb,K,src,dst,warp,valid,motion,counts,depth=map(np.stack,zip(*outputs))
    initial=float(valid.mean())
    history_ground(warp,valid,motion,depth,dst,TK,stamps[:,0])
    if np.any(counts.sum(0)==0):raise ValueError('Camera made no contribution to projection')
    base=np.linalg.inv(src[0])
    folder=root/('train' if name in TRAIN else 'valid')/name
    folder.mkdir(parents=True,exist_ok=True)
    np.savez(folder/'scene.npz',rgb=rgb,K=K.astype('f'),c2w=(base@src).astype('f'),
             target_K=TK.astype('f'),target_c2w=(base@dst).astype('f'),warp=warp,
             valid=valid,motion=motion)
    np.save(folder/'timestamps.npy',stamps)
    stats=dict(scene=name,frames=n,split=folder.parent.name,coverage=round(float(valid.mean()),4),
               initial_coverage=round(initial,4),motion=round(float(motion.mean()),4),
               sensor_pixels=dict(zip(CHANNELS[:-1],counts.sum(0).tolist())),
               max_skew_ms=float(abs(stamps-stamps[:,:1]).max()/1e3),
               max_gap_ms=float(np.diff(stamps[:,0]).max()/1e3),
               duration_s=round(float(stamps[-1,0]-stamps[0,0])/1e6,3))
    (folder/'info.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    p.add_argument('--data',type=Path,default=Path('tmp/v9/mini'))
    p.add_argument('--out',type=Path,default=Path('tmp/v9/data'))
    p.add_argument('--frames',type=int,default=117)
    p.add_argument('--scenes',nargs='+',choices=TRAIN+VALID,default=TRAIN+VALID)
    a=p.parse_args()
    cv2.setNumThreads(1)
    if a.archive:unpack(a.archive,a.data)
    db=Index(a.data)
    for name in a.scenes:prepare(db,name,a.out,a.frames)
