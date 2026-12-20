"""Dense offline replay. Drive the existing V18 predictor at every observation, without dropping frames."""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT=Path('output/audit')
SITES={'jp15367':'台场','jp1341':'品川','jp2144':'涩谷'}


def context(d,t):
    n=len(d['valid'])
    if not 0<=t<n:raise ValueError('Invalid observation')
    idx=np.maximum(0,np.arange(t-12,t+1))
    return {k:(v if k in ('K','target_K') and v.ndim==2 else v[idx]) for k,v in d.items()}


def controls(site):
    base=Path('output/base15/small')
    paths=[base/variant/site/'follow' for variant in ('stream','stream_refs')]
    a,b=[json.loads(p.with_suffix('.json').read_text()) for p in paths]
    if (a['front_references'] or not b['front_references'] or a['steps']!=2 or a['native']
        or a['projection']['variant']!='stream' or b['projection']['variant']!='stream'
        or any(a[k]!=b[k] for k in ('prompt','seed','steps','sigmas','checkpoint','resolution','native','frames'))):
        raise ValueError('Unmatched two-step controls')
    videos=[np.load(p.with_suffix('.npy')) for p in paths]
    if any(x.shape!=(37,192,320,3) for x in videos):raise ValueError('Video grid mismatch')
    return a['seed'],videos


def run(noise='cycle'):
    import torch
    from rvr.experiments.compare_official18 import TINY,RUN,conditions,Session,attach,Predictor,measured
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():
        s=Session(2,TINY,True)
        attach(s,RUN/'endpoint.safetensors')
        from safetensors import safe_open
        with safe_open(str(RUN/'endpoint.safetensors'),framework='pt') as f:
            print('Adapter',[(k,f.get_slice(k).get_shape()) for k in f.keys()])
        print('Student parameters',sum(p.numel() for p in s.net.parameters()),'buffers',sum(p.numel() for p in s.net.buffers()))
        for site in SITES:
            seed,vid=controls(site)
            _,data=conditions(Path('tmp/base15/scenes/stream/follow')/site/'scene.npz')
            player=Predictor(s,seed)
            if noise=='fixed':
                player.template=player.template[:,:,:1].contiguous()
            elif noise=='shift':
                player.template=player.template.roll(-2,dims=2)
            frames=[]
            for t in range(len(vid[0])):
                frame,_=measured(player,context(data,t),3,dual=True)
                frames.append(frame)
            dest=ROOT/(site+('' if noise=='cycle' else '-'+noise)+'.npy')
            np.save(dest,np.stack(frames))
            print(site,len(frames),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--noise',choices=['cycle','fixed','shift'],default='cycle')
    run(p.parse_args().noise)
