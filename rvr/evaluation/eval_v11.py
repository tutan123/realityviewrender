"""Evaluate the V11 postprocessor on disjoint inputs and withheld views (v11_cases.py)."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from rvr.evaluation.cross_eval import align_wide, score
from rvr.evaluation.eval_drive import Scorers
from rvr.live.refine_v11 import Refiner
from rvr.core.stream_render import Session, windows


def masked(x,gt,mask):
    if mask.any():
        return float(cv2.absdiff(x[mask],gt[mask]).mean())


def evaluate(d,x,gt,lp):
    valid=d['valid']
    motion=d['motion']
    start=time.perf_counter()
    f=Refiner()
    y=np.concatenate([f.process(d,lo,x[lo:hi]) for _,lo,hi in windows(len(x),5)])
    ms=(time.perf_counter()-start)*1000/len(x)
    base=np.linalg.norm(d['target_c2w'][:,:3,3]-d['c2w'][:,:3,3],axis=1)
    arms=dict(v10=x,v11=y)
    if base.max()<.2:
        arms['rotation']=align_wide(d)
    else:
        assert np.array_equal(y[~valid|motion],x[~valid|motion])
        arms['copy']=np.where((valid&~motion)[...,None],d['warp'],x)
    out=dict(frames=len(x),distance=float(base.mean()),ms_per_frame=ms,
             changed=float(np.any(x!=y,axis=-1).mean()),coverage=float(valid.mean()))
    for name,a in arms.items():
        out[name]=dict(**score(a,gt,lp),static=masked(a,gt,valid&~motion),
                       dynamic=masked(a,gt,motion),holes=masked(a,gt,~valid))
    return out,y


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,default=Path('tmp/v11/cases'))
    p.add_argument('--out',type=Path,default=Path('output/v11'))
    p.add_argument('--compact',type=Path,default=Path('output/v10/DriveRender-v10.safetensors'))
    p.add_argument('--tiny-root',type=Path,default=Path('output/v10/runtime/taehv'))
    p.add_argument('--lpips',action='store_true')
    p.add_argument('--reuse-raw',action='store_true',help='Use matching seed 42 raw RGB saved in this output directory')
    a=p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    session=None if a.reuse_raw else Session(2,a.tiny_root,True,a.compact)
    lp=Scorers(None,a.lpips).lp
    results={}
    for folder in sorted(a.cases.glob('*/scene.npz')):
        key=folder.parent.name
        with np.load(folder) as data:d=dict(data)
        cache=a.out/'raw'/key
        if session is not None:
            chunks=[]
            session.render(folder,cache.with_suffix('.mp4'),42,one_pass=True,variant='thin',
                           codec_mode='tiny',on_chunk=lambda i,x:chunks.append(x))
            np.save(cache.with_suffix('.npy'),np.concatenate(chunks))
        raw=np.load(cache.with_suffix('.npy'))
        gt=np.load(folder.parent/'reference.npy')
        row,frames=evaluate(d,raw,gt,lp)
        np.save(a.out/(key+'-v11.npy'),frames)
        results[key]=row
        print(key,round(row['v10']['mae'],3),round(row['v11']['mae'],3),flush=True)
    if not results:raise ValueError('No validation cases')
    (a.out/'metrics.json').write_text(json.dumps(dict(seed=42,scenes=results),indent=2,allow_nan=False)+'\n')
