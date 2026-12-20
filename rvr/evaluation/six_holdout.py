"""Two new recording logs. Keep the normal front camera entirely on the scoring side."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rvr.data.cross_scenes import Index,JP,WIDE,japan_groups,scaled_intrinsics,W,H
from rvr.data.six_depth import EXTRA,sources
from rvr.evaluation.six_results import read,OUT


def prepare(db,site):
    logs=[db.scenes[k]['log_token'] for k in [*JP,'4651','1987',*EXTRA]]
    if len(logs)!=len(set(logs)):raise ValueError('Overlapping recording logs')
    groups=japan_groups(db,site,EXTRA[site],37)
    ts=np.array([[r['timestamp'] for r in group] for group in groups])
    if abs(ts-ts[:,:1]).max()>50000 or (np.diff(ts,axis=0)<=0).any():
        raise ValueError('Unsynchronized test')
    truth=[]
    for group in groups:
        inputs=sources(group,True)
        if db.path(group[0]) in {db.path(r) for r in inputs}:raise ValueError('Target in source')
        frame=cv2.imread(str(db.path(group[0])),cv2.IMREAD_REDUCED_COLOR_4)
        if frame is None:raise ValueError('Missing ground truth')
        truth.append(cv2.resize(frame,(W,H),interpolation=cv2.INTER_AREA)[:,:,::-1])
    dest=Path('tmp/cross/scenes')/('jp'+site+'-front')
    dest.mkdir(parents=True,exist_ok=True)
    poses=np.stack([db.sensor(g[0]) for g in groups])
    np.savez(dest/'scene.npz',target_K=scaled_intrinsics(db,groups[0][0]),
             target_c2w=np.linalg.inv(poses[0])@poses)
    np.save(dest/'reference.npy',np.stack(truth))
    print(site,len(truth),abs(ts-ts[:,:1]).max()/1000)


def summarize():
    data={}
    for site,start in EXTRA.items():
        stats={}
        for arm in ('stream','stream_refs','seg_history','seg_history_refs'):
            r=read(OUT/'small'/arm/('jp'+site)/'front.json')
            if not (r['seed']==57000+int(site) and r['steps']==2 and r['frames']==37 and r['prompt']
                    and r['front_references']==arm.endswith('_refs') and r['arm']==arm
                    and r['projection']['site']==site and r['projection']['mode']=='front'
                    and r['resolution']==[320,192]):
                raise ValueError('Mismatched test conditions')
            stats[arm]=r['metrics']
        data[site]=dict(start=start,scores=stats)
        print(site,stats)
    Path('benchmarks/base15-holdout.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','summarize'])
    p.add_argument('--sites',choices=EXTRA,nargs='+',default=list(EXTRA))
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    a=p.parse_args()
    cv2.setNumThreads(1)
    if a.mode=='prepare':
        db=Index(a.data,'v2.X-train',(WIDE,))
        for site in a.sites:prepare(db,site)
    else:summarize()
