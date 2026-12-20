"""Trace one camera handoff. Only aggregated counts go to Git."""
import os
import json
from pathlib import Path
import cv2
import numpy as np
from rvr.data.cross_scenes import JP,Index,WIDE,japan_groups
from rvr.data.nuscenes_mini import pose
from rvr.official.official_checkout import upstream
from rvr.data.six_project import load_frame,calibration,NATIVE
from rvr.experiments.audit_replay import ROOT,controls


def run():
    upstream(Path(os.environ['DR_OFFICIAL']))
    from realityview import render
    from realityview.preprocessing.cloud import read_frame
    cv2.setNumThreads(1)
    site='jp1341'
    db=Index(Path('tmp/cross/japan'),'v2.X-train',(WIDE,))
    groups=japan_groups(db,'1341',JP['1341'],37)
    origin=np.linalg.inv(pose(db.ego[groups[0][0]['ego_pose_token']]))
    src=Path('tmp/base15')
    dense=np.load(ROOT/(site+'.npy'))
    _,pair=controls(site)
    records=[]
    with np.load(src/'scenes/stream/follow'/site/'scene.npz') as raw:
        warp,valid,motion=raw['warp'],raw['valid'],raw['motion']
        targets,K=raw['target_c2w'],np.broadcast_to(raw['target_K'],(37,3,3))
    for i in (11,16,19,20,21,24,28):
        rows=groups[i][:7]
        poses=np.stack([origin@db.sensor(r) for r in rows[:-1]])
        data,mask=load_frame(db,rows,poses,src/'depth/follow'/site/f'{i:03d}.npz')
        maps=[dict(k=calibration(db,r,NATIVE),valid=np.ones((294,504),bool),
                   min_depth_confidence=.1,motion_frames={i:mask}) for r in rows[:-1]]
        samples=read_frame({i:data},src/'rig'/site,i,maps,poses,origin@db.sensor(rows[-1]),True,'nuscenes')
        xyz,colors,keep=render.unproject(samples,data['images'],filter_flying_points=True)
        inv=np.linalg.inv(targets[i])
        xyz=xyz@inv[:3,:3].T+inv[:3,3]
        uvz=xyz@K[i].T
        front=uvz[...,2]>.00001
        uv=uvz[...,:2]/np.maximum(uvz[...,2:],.00001)
        # Count point centres, not splat fragments. Same normalized box as the output crop.
        x,y=uv[...,0],uv[...,1]
        hit=front&(x>=546)&(x<832)&(y>=300)&(y<480)
        roi=np.s_[120:192,210:320]
        support=cv2.resize(valid[i].astype('f'),(320,192),interpolation=cv2.INTER_AREA)>=.1
        projected=cv2.resize(warp[i],(320,192),interpolation=cv2.INTER_AREA)
        panels=[cv2.resize(data['images'][j],(320,192),interpolation=cv2.INTER_AREA) for j in (2,4)]
        views=[projected,np.repeat(support[:,:,None],3,axis=2).astype('uint8')*255,
               pair[0][i].copy(),pair[1][i].copy(),dense[i].copy()]
        for view in views:cv2.rectangle(view,(210,120),(319,191),(255,166,15),1)
        # Top row: two right cameras, native warp for display and validity mask.
        frame=np.vstack([np.hstack([*panels,*views[:2]]),np.hstack([cv2.resize(data['images'][0],(320,192)),*views[2:]])])
        cv2.imwrite(str(ROOT/f'camera{i+1}.png'),frame[:,:,::-1])
        records.append(dict(frame=i+1,observed=int(support[roi].sum()),total=int(support[roi].size),
            dynamic=int(motion[i,300:,546:].sum()),points_valid=int((hit&samples['valid']).sum()),
            kept_by_camera=(hit&keep).sum(axis=(1,2)).tolist()))
    print(records)
    Path('benchmarks/audit-projection.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':run()
