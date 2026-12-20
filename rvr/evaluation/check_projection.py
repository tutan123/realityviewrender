"""A/B of reprojection on static image tracks. Requires DA3, VDA, masks and a speed log."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from rvr.geometry.road_motion import intrinsic,metric_depth,fit_scale,rolling_scale,history_poses
from rvr.geometry.road_view import pose

def compare(root,clip,scene):
    src=root.parent/'v2'/clip
    work=root/clip
    stats=json.loads((work/scene/'stats.json').read_text())
    if stats['radial']['accepted']:raise ValueError('Test expects unrectified frames')
    frames=np.load(src/'front.npy',mmap_mode='r')
    labels=np.load(work/'front_tracks.npy',mmap_mode='r')[:,:440]
    dyn=labels>0
    K=intrinsic(stats['focal'])
    p=np.load(work/scene/'poses.npz')
    speed=np.diff(np.load(src/'travel2.npy'))
    pnp=p['pnp'][:,0]
    fixed=fit_scale(pnp[:17],speed[:17])
    factors=[np.full(len(speed),fixed),rolling_scale(pnp,speed)]
    poses=[history_poses(p['world'],s)@pose(0,1.37,.7) for s in factors]
    inv=1./np.maximum(np.load(work/'da3.npz')['depth'],1e-5)
    depth=metric_depth(inv,dyn,K)
    del inv
    # Restrict to the lower half where VDA sky substitution is inactive.
    grid=np.mgrid[190:411:8,30:610:8][::-1].transpose(1,2,0).copy().reshape(-1,1,2).astype('f')
    x,y=grid[:,0].astype(int).T
    ray=np.stack([x,y,np.ones_like(x)],1)@np.linalg.inv(K).T
    errors=[]
    old=cv2.cvtColor(frames[18,:440],cv2.COLOR_BGR2GRAY)
    for i in range(19,len(frames)):
        cur=cv2.cvtColor(frames[i,:440],cv2.COLOR_BGR2GRAY)
        pts,s1,_=cv2.calcOpticalFlowPyrLK(old,cur,grid,None)
        back,s2,_=cv2.calcOpticalFlowPyrLK(cur,old,pts,None)
        u,v=pts[:,0].T
        ok=(s1[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm(back[:,0]-grid[:,0],axis=-1)<.6)
        ok&=(u>10)&(u<630)&(v>20)&(v<420)
        ok&=cv2.cornerMinEigenVal(old,5)[y,x]>.00004
        for j,X,Y in [(i-1,x,y),(i,u.clip(0,639).astype(int),v.clip(0,439).astype(int))]:
            ok&=~cv2.dilate(dyn[j].astype('uint8'),np.ones((23,23),'uint8'))[Y,X].astype(bool)
        errs=[]
        for view in poses:
            m=np.linalg.inv(view[i])@view[i-1]
            px=(ray*depth[i-1,y,x,None]@m[:3,:3].T+m[:3,3])@K.T
            ok&=px[:,2]>1
            xy=px[:,:2]/np.maximum(.01,px[:,2:])
            errs.append(np.linalg.norm(xy-pts[:,0],axis=1))
        errors.append(np.stack(errs,axis=1)[ok])
        old=cur
    a=np.vstack(errors)
    if not len(a):raise ValueError('No static matches')
    return dict(matches=len(a),columns=['fixed','rolling'],median_px=np.median(a,axis=0).tolist(),
                p90_px=np.percentile(a,90,axis=0).tolist())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('clip')
    p.add_argument('scene')
    a=p.parse_args()
    cv2.setNumThreads(3)
    print(json.dumps(compare(a.root,a.clip,a.scene),indent=2))
