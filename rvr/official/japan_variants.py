"""Re-run local full, inference-only, and adapted paths on the Japan benchmark."""
import argparse
import gc
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from rvr.evaluation.eval_dmd import fresh_view
from rvr.official.japan_official import cases, save
from rvr.core.short_window import Predictor
from rvr.core.stream_render import Session, windows
from rvr.core.student import config, prepare, attach

ADAPTERS={'v9':'v10/v9','v10':'v10/v10','endpoint':'v13/pilot/endpoint',
          'dmd':'v13/pilot/dmd','v14':'v14/still/short'}
ARMS=['own2','fast2','raw1','v9','v10','endpoint','dmd','v14','own4']


def stream(session,scene,seed):
    with np.load(scene) as f:d=dict(f)
    n,h,w=d['valid'].shape
    engine=Predictor(session,seed,h,w)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times,frames=[],[]
    start=time.perf_counter()
    for i,_,_ in windows(n,1):
        _,x=engine.push(d,i)
        frames.append(x[-1])
        times.append(time.perf_counter()-start)
    return np.stack(frames),dict(frames=len(frames),seconds=times[-1],first=times[0],
                                steps=1,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                seed=seed,current_only=True,source_frames=n)


def offline(session,scene,arm,seed):
    frames=[]
    tiny=arm not in ['own2','own4','v9']
    cfg=dict(one_pass=arm not in ['own2','own4','fast2'],
             codec_mode='tiny' if tiny else 'wan',
             variant='thin' if tiny else ('last' if arm=='v9' else 'baseline'))
    r=session.render(scene,None,seed,on_chunk=lambda offset,x:frames.append(x),**cfg)
    return np.concatenate(frames),dict(frames=r['frames'],seconds=r['seconds'],
                                       first=r['chunk_ready_seconds'][0],steps=r['nfe'],
                                       peak_mib=r['peak_mib'],seed=seed,**cfg)


def batch(a,steps,arms):
    tiny_only=all(k not in ('own2','own4','v9') for k in arms)
    tiny=a.tiny if any(k not in ('own2','own4','v9') for k in arms) else None
    session=Session(steps,tiny,tiny_only)
    base=session.net.requires_grad_(False)
    for arm in arms:
        if hasattr(session,'student'):del session.student
        session.net=fresh_view(base) if arm in ADAPTERS or arm=='raw1' else base
        if arm=='raw1':
            prepare(session.net,config('v10'))
        if arm in ADAPTERS:
            attach(session,Path('output')/(ADAPTERS[arm]+'.safetensors'))
        for tag,seed in cases(a.sites):
            print('start',tag,arm,flush=True)
            src=a.data/tag/'scene.npz'
            x,r=stream(session,src,seed) if arm=='v14' else offline(session,src,arm,seed)
            save(a.out,tag,arm,x,r)
        session.net=base


def run(a):
    for steps in [2,4]:
        arms=[k for k in a.arms if (k=='own4')==(steps==4)]
        if arms:
            batch(a,steps,arms)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/scenes'))
    p.add_argument('--out',type=Path,default=Path('output/jp14/standard'))
    p.add_argument('--tiny',type=Path,default=Path('tmp/bench6/taehv'))
    p.add_argument('--sites',nargs='+',default=['1341','15367','2144'])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    run(p.parse_args())
