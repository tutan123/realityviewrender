"""Controlled inference on stored scene projections. Run stages separately on a 12 GiB GPU."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from rvr.official.v15 import load_aligned,render,scene_data
from rvr.training.v16_pairs import clips,conditions,TINY
from rvr.training.v16_train import RUN
from rvr.evaluation.v16_eval import prefix
from rvr.experiments.v17_profile import measured
from rvr.core.short_window import Predictor
from rvr.core.stream_render import Session
from rvr.core.student import attach

ROOT=Path('output/compare18')
CASES=['jp15367-stream','jp15367-history','jp1341-stream','jp3525-front','jp18277-front','mini0103','mini0916']


def case(name):
    if name not in CASES:raise ValueError(name)
    for label,path,seed,_ in clips('valid'):
        if label==name:return path,seed
    site,typ=name.split('-')
    src='seg_history' if typ=='history' else 'stream'
    return Path('tmp/base15/scenes')/src/'follow'/site/'scene.npz',57000+int(site[2:])


def save(name,key,video,stats):
    dest=ROOT/name
    dest.mkdir(exist_ok=True,parents=True)
    np.save(dest/(key+'.npy'),video)
    (dest/(key+'.json')).write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(name,key,len(video),stats['seconds'],flush=True)


def archived():
    """Use prior full-resolution official renders only after matching the small control."""
    for name,variant in zip(CASES[:2],['stream','seg_history']):
        src=Path('output/base15/native')/variant/'jp15367'
        small=json.loads((ROOT/name/'base.json').read_text())
        info=json.loads((src/'follow.json').read_text())
        if small['prior_max']!=0 or not info['native'] or any(
                info[k]!=small[k] for k in ('prompt','steps','seed','sigmas','sampler','checkpoint','front_references','frames')):
            raise ValueError('Mismatched native run')
        frames=np.load(src/'follow.npy')
        if frames.shape!=(small['frames'],480,832,3):raise ValueError('Unexpected native video')
        save(name,'native',frames,dict(info,archived=True))


def author(a):
    pipe,prompt=load_aligned(a.official)
    for name in (CASES if a.stage=='base' else []):
        path,seed=case(name)
        if name==CASES[0]:
            # Prime both the first and continuation window in this process.
            render(pipe,prompt,conditions(path)[0],seed)
        d,_=conditions(path)
        video,s=render(pipe,prompt,d,seed)
        assert s['steps']==2 and not s['front_references'] and not s['native']
        if name.startswith('jp'):
            site,kind=name.split('-')
            old=Path('output/base15/small')/('stream' if kind=='stream' else 'seg_history')/site/('front.npy' if kind=='front' else 'follow.npy')
            s['prior_max']=int(abs(np.load(old).astype(int)-video).max())
        save(name,'base',video,s)
    if a.stage=='native':
        name=a.scene
        path,seed=case(name)
        video,s=render(pipe,prompt,scene_data(path)[0],seed)
        assert s['native'] and not s['front_references']
        save(name,'native',video,s)


def student(a):
    session=Session(2,TINY,True)
    attach(session,RUN/'endpoint.safetensors')
    for name in CASES:
        path,seed=case(name)
        target,d=conditions(path)
        assert all(np.array_equal(d[k],target[k]) for k in ('valid','motion','warp'))
        if name==CASES[0]:measured(Predictor(session,seed),prefix(d,0),0,dual=True)
        model=Predictor(session,seed)
        frames=[]
        records=[]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=perf_counter()
        for i in range((len(d['warp'])+3)//4):
            x,stats=measured(model,prefix(d,i),i,dual=True)
            if not i:first=perf_counter()-start
            records.append(stats)
            frames.append(x)
        torch.cuda.synchronize()
        s=dict(seed=seed,seconds=perf_counter()-start,first=first,stages=records,
               peak_mib=torch.cuda.max_memory_allocated()/2**20)
        frames=np.stack(frames)
        prev=Path('output/v18')/name/'hybrid.npy'
        if prev.exists():
            s['prior_max']=int(abs(np.load(prev).astype(int)-frames).max())
        save(name,'hybrid',frames,s)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['base','native','hybrid','archive'])
    p.add_argument('--scene',choices=CASES[:3],default=CASES[0])
    p.add_argument('--official',type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if a.stage=='archive':archived()
    elif a.stage=='hybrid':student(a)
    elif not a.official:p.error('Pass --official for author inference')
    else:author(a)


if __name__=='__main__':
    main()
