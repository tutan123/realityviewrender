"""Paired depth check against tracked static source pixels for the road fixture.

All candidates must use the same camera poses, speed-aligned rolling scale,
crop and input timestamps. This measures reprojection, not absolute depth.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import cv2
from rvr.geometry.road_motion import rolling_scale,history_poses,intrinsic
from rvr.geometry.road_view import pose

def reprojection(frames,dyn,K,views,depths):
    grid=np.mgrid[28:414:6,16:625:6][::-1].transpose(1,2,0).reshape(-1,1,2).astype('f').copy()
    x,y=grid[:,0].astype(int).T
    ray=np.stack([x,y,np.ones_like(x)],1)@np.linalg.inv(K).T
    rows=[]
    prev=cv2.cvtColor(frames[18,:440],cv2.COLOR_BGR2GRAY)
    for i in range(19,len(views)):
        cur=cv2.cvtColor(frames[i,:440],cv2.COLOR_BGR2GRAY)
        uv,sa,_=cv2.calcOpticalFlowPyrLK(prev,cur,grid,None)
        back,sb,_=cv2.calcOpticalFlowPyrLK(cur,prev,uv,None)
        u,v=uv[:,0].T
        good=(sa[:,0]>0)&(sb[:,0]>0)&(np.linalg.norm(back[:,0]-grid[:,0],axis=-1)<.6)
        good&=(u>10)&(u<630)&(v>20)&(v<420)
        good&=cv2.cornerMinEigenVal(prev,5)[y,x]>.00004
        for j,X,Y in [(i-1,x,y),(i,u.clip(0,639).astype(int),v.clip(0,439).astype(int))]:
            good&=~cv2.dilate(dyn[j].astype('uint8'),np.ones((23,23),'uint8'))[Y,X].astype(bool)
        errors=[]
        a=np.linalg.inv(views[i])@views[i-1]
        for z in depths:
            q=(ray*z[i-1,y,x,None]@a[:3,:3].T+a[:3,3])@K.T
            good&=q[:,2]>1
            errors.append(np.linalg.norm(q[:,:2]/np.maximum(.01,q[:,2:])-uv[:,0],axis=1))
        rows.append(np.stack([x,y,*errors],axis=1)[good])
        prev=cur
    tracks=np.vstack(rows)
    def stats(a):
        if len(a)==0:raise ValueError('No valid static matches')
        return dict(matches=len(a),median_px=np.median(a[:,2:],0).tolist(),
                    p90_px=np.percentile(a[:,2:],90,axis=0).tolist())
    return dict(all_static=stats(tracks),
                upper_outer=stats(tracks[(tracks[:,1]<190)&(abs(tracks[:,0]-320)>125)]))

def check(folders):
    work=folders[0].parent
    src=work.parents[1]/'v2'/work.name
    inputs=np.load(src/'front.npy',mmap_mode='r')
    labels=np.load(work/'front_tracks.npy',mmap_mode='r')
    depths=[]
    seams=[]
    for folder in folders:
        cfg=json.loads((folder/'stats.json').read_text())
        if folder.parent!=work or cfg['radial']['accepted'] or 'rolling_range' not in cfg:
            raise ValueError('Use matching, unrectified rolling-scale scenes from the same clip')
        with np.load(folder/'poses.npz') as p:
            if not depths:
                world,pnp,local=p['world'],p['pnp'],p['local']
                n=len(world)
                focal=cfg['focal']
            elif not (np.array_equal(p['world'],world) and np.array_equal(p['local'],local)
                      and np.array_equal(p['pnp'],pnp,equal_nan=True) and cfg['focal']==focal):
                raise ValueError('Projection conditions differ. Use --lock-to.')
        depths.append(np.load(folder/'front_z.npy',mmap_mode='r'))
        with np.load(folder/'scene.npz') as s:
            band=s['warp'][:,75:77].astype('f')
            seams.append(float(np.mean(abs(band[:,0]-band[:,1]))))
    scale=rolling_scale(pnp[:,0],np.diff(np.load(src/'travel2.npy')[:n]))
    views=history_poses(world,scale)@pose(0,1.37,.7)
    return dict(columns=[p.name for p in folders],row_75_to_76_rgb_difference=seams,
                **reprojection(inputs[:n],labels[:n,:440]>0,intrinsic(focal),views,depths))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scenes',type=Path,nargs='+')
    cv2.setNumThreads(4)
    print(json.dumps(check([p.resolve() for p in parser.parse_args().scenes]),indent=2))
