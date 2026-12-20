"""Interleaved stage timings on identical projected input prefixes, no personal media."""
from pathlib import Path
from copy import copy
import json
import time
import numpy as np
import torch

from rvr.evaluation.eval_dmd import fresh_view
from rvr.evaluation.v16_eval import prefix
from rvr.training.v16_pairs import CACHE,TINY,V14
from rvr.training.v16_train import RUN
from rvr.core.short_window import Predictor
from rvr.core.stream_render import Session
from rvr.core.student import attach


@torch.inference_mode()
def measured(model,x,i,*,dual=False,gated=False):
    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    start=time.perf_counter()
    z,frames=model.push(x,i,events=events)
    rgb=frames[-1]
    if dual:
        from rvr.core.tiny_wan import TinyVideo
        from rvr.live.v18_detail import hybrid
        fresh=TinyVideo(model.session.tiny).pull(z)[-1]
        if gated:
            from rvr.live.v19_detail import gated as hybrid
        rgb=hybrid(rgb,fresh,x['warp'][-1],x['valid'][-1],x['motion'][-1])
        events[-1].record()
    events[-1].synchronize()
    dt=(time.perf_counter()-start)*1000
    return rgb,dict(wall=dt,**{k:a.elapsed_time(b) for k,a,b in zip(
        ['encode','denoise','decode'],events,events[1:])})


def summary(rows):
    return {k:np.percentile([r[k] for r in rows],[50,95,100]).round(3).tolist()
            for k in ('wall','encode','denoise','decode')}


def run():
    torch.set_num_threads(3)
    base=Session(2,TINY,True)
    models={}
    for key,path in [('v14',V14),('endpoint',RUN/'endpoint.safetensors'),('dmd',RUN/'dmd.safetensors')]:
        s=copy(base)
        s.net=fresh_view(base.net)
        attach(s,path)
        models[key]=Predictor(s,91916,v15_noise=True)
    with np.load(CACHE/'valid/mini0916/inputs.npz') as raw:data=dict(raw)
    for m in models.values():measured(m,prefix(data,0),0)
    rows=[]
    # Rotate launch order to share any clock or system load changes.
    for i in range(1,30):
        x=prefix(data,i)
        keys=list(models)
        for key in keys[i%3:]+keys[:i%3]:
            frame,metrics=measured(models[key],x,i)
            ref=np.load(Path('output/v16/eval/mini0916')/(key+'.npy'),mmap_mode='r')[i]
            rows.append(dict(i=i,key=key,**metrics,maxdiff=int(abs(frame.astype(int)-ref).max())))
    stats={k:summary([r for r in rows if r['key']==k]) for k in models}
    out=dict(scene='mini0916',percentiles=[50,95,100],summary=stats,records=rows)
    Path('benchmarks/v17-stages.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(stats,'maxdiff',max(r['maxdiff'] for r in rows))


if __name__=='__main__':
    run()
