"""Project Japanese front-holdout and chase pairs at native DriveRender resolution."""
import argparse
from pathlib import Path
import json

import cv2
import numpy as np

from rvr.data.cross_scenes import JP, WIDE, Index, japan_groups
from rvr.data.nuscenes_mini import frame, history_ground, CHANNELS
from rvr.data.pcd_xyz import load_xyz


def prepare(db,name,groups,out,front):
    w,h=832,480
    stamps=np.array([[v['timestamp'] for v in g] for g in groups],dtype='int64')
    skew=int(abs(stamps-stamps[:,:1]).max())
    if skew>50000 or not (np.diff(stamps,axis=0)>0).all():
        raise ValueError('Unsynchronized sensors')
    items,targets=[],[]
    for g in groups:
        ref=g[0]
        sources=[g[-1],*g[1:7]] if front else g[:7]
        points=load_xyz(db.path(sources[-1]))
        if front:
            if ref['filename'] in {p['filename'] for p in sources}:
                raise ValueError('Target leakage')
            target=db.sensor(ref)
            cal=db.cal[ref['calibrated_sensor_token']]
            if any((cal.get('distortion') or {}).values()):
                raise ValueError('Undistort first')
            tk=np.diag([w/ref['width'],h/ref['height'],1.])@np.array(cal['camera_intrinsic'])
            truth=cv2.imread(str(db.path(ref)))
            targets.append(cv2.resize(truth,(w,h),interpolation=cv2.INTER_AREA)[:,:,::-1])
        else:
            target=None
            tk=np.array([[221*w/320,0,w/2],[0,221*h/192,h/2],[0,0,1.]])
        items.append(frame(db,name,sources,w,h,tk,points=points,target_pose=target,
                           read_mode=cv2.IMREAD_COLOR))
    rgb,K,src,dst,warp,valid,motion,counts,depth=map(np.stack,zip(*items))
    if not front:
        history_ground(warp,valid,motion,depth,dst,tk,stamps[:,0])
    base=np.linalg.inv(src[0])
    folder=out/('jp'+name+('-front' if front else ''))
    folder.mkdir(parents=True,exist_ok=True)
    np.savez(folder/'scene.npz',rgb=rgb,K=K.astype('f'),c2w=(base@src).astype('f'),
             target_K=tk.astype('f'),target_c2w=(base@dst).astype('f'),warp=warp,
             valid=valid,motion=motion)
    if front:np.save(folder/'reference.npy',np.stack(targets))
    names=[WIDE if front else CHANNELS[0],*CHANNELS[1:6]]
    stats=dict(scene=name,frames=len(groups),mode='front' if front else 'chase',
               sensor_pixels=dict(zip(names,counts.sum(0).tolist())),coverage=float(valid.mean()),
               max_skew_ms=skew/1000,duration_s=float((stamps[-1,0]-stamps[0,0])/1e6))
    (folder/'info.json').write_text(json.dumps(stats,indent=2))
    print(folder,stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--out',type=Path,default=Path('tmp/jp14/native'))
    p.add_argument('--sites',nargs='+',choices=list(JP),default=['1341'])
    a=p.parse_args()
    cv2.setNumThreads(2)
    db=Index(a.data,'v2.X-train',(WIDE,))
    for site in a.sites:
        groups=japan_groups(db,site,JP[site],37)
        for heldout in [False,True]:prepare(db,site,groups,a.out,heldout)
