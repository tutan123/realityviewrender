"""Evaluate deployed one-step adapters at equal current timestamps using hard input prefixes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_dmd import fresh_view
from rvr.evaluation.eval_drive import Scorers
from rvr.core.short_window import Predictor
from rvr.core.stream_render import Session
from rvr.core.student import attach
from rvr.training.v16_pairs import CACHE,V14,TINY,clips
from rvr.training.v16_train import RUN

OUT=Path('output/v16/eval')
ARMS=('v14','endpoint','dmd')


def prefix(data,i):
    n=i*4+1
    if n<1 or n>len(data['valid']):raise ValueError('Observation outside clip')
    return {k:(a if k in ('K','target_K') and a.ndim==2 else a[:n]) for k,a in data.items()}


def errors(x,y,lp,motion=None):
    if len(x)<6:raise ValueError('Need two adjacent five-latent groups')
    m=score(x,y,lp)
    m.pop('boundary') # cross_eval's 17/20 boundary is in RGB time, not current-only time.
    e=x.astype('f')-y
    m['reset_delta']=float(np.abs(np.diff(e,axis=0)[4::5]).mean())
    if motion is not None:
        if motion.shape!=x.shape[:3] or motion.dtype!=np.bool_:
            raise ValueError('Mask does not correspond to current samples')
        if motion.any():
            m['motion_mae']=float(np.abs(e[motion]).mean())
    return m


def render(session,d,seed,n,paired=None,*,legacy=False):
    if legacy and paired is not None:raise ValueError('Legacy noise is not paired with V15')
    player=Predictor(session,seed,v15_noise=not legacy)
    frames,latents,times=[],[],[]
    torch.cuda.synchronize()
    for i in range(5*n):
        limited=prefix(d,i)
        start=perf_counter()
        z,x=player.push(limited,i)
        torch.cuda.synchronize()
        times.append(perf_counter()-start)
        if paired is not None and i%5==0 and not torch.equal(player.noise.cpu(),paired[i//5]['noise']):
            raise ValueError('Noise did not match the actual V15 input')
        if len(x)!=(1 if i==0 else 4):raise ValueError('Unexpected decode stride')
        frames.append(x[-1])
        latents.append(z.float().cpu())
    return np.stack(frames),torch.cat(latents,dim=2),times


def avg(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if all(k in r for r in rows)}


@torch.inference_mode()
def evaluate(a):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    a.out.mkdir(exist_ok=False,parents=True)
    session=Session(2,a.tiny,True)
    base=session.net.requires_grad_(False)
    lp=Scorers(None,True).lp
    data={}
    for label,path,seed,n in clips('valid'):
        folder=a.cache/'valid'/label
        info=json.loads((folder/'complete.json').read_text())
        if (info['split'],info['label'],info['windows'],info['seed'])!=('valid',label,n,seed):
            raise ValueError('Incorrect scoring split')
        data[label]=dict(seed=seed,count=n*5,arms={})
        if label.startswith('jp'):
            truth=np.load(Path('tmp/cross/scenes')/label/'reference.npy')[::4]
            with np.load(folder/'inputs.npz') as d:motion=d['motion'][::4]
            data[label]['teacher_vs_truth']=errors(np.load(folder/'rgb.npy')[::4],truth,lp,motion)
    summary={}
    paths=dict(v14_native=a.base,v14=a.base,endpoint=a.run/'endpoint.safetensors',dmd=a.run/'dmd.safetensors')
    for arm,path in paths.items():
        legacy=arm=='v14_native'
        session.net=fresh_view(base)
        cfg=attach(session,path)
        if cfg['version']!=('v14-still' if arm.startswith('v14') else 'v16'):
            raise ValueError('Unexpected baseline or adapter')
        times=[]
        measured=[]
        alt=[]
        mini=[]
        torch.cuda.reset_peak_memory_stats()
        for label,_,seed,n in clips('valid'):
            folder=a.cache/'valid'/label
            with np.load(folder/'inputs.npz') as raw:d=dict(raw)
            pairs=[load_file(str(folder/f'{i:02d}.safetensors')) for i in range(n)]
            teacher=np.load(folder/'rgb.npy')[::4]
            target=torch.cat([z['terminal'].float() for z in pairs],2)
            if not times: # same one-observation warm-up for each adapter
                Predictor(session,0,v15_noise=not legacy).push(prefix(d,0),0)
            x,z,seconds=render(session,d,seed,n,None if legacy else pairs,legacy=legacy)
            times.extend(seconds)
            row=dict(latent_mse=None if legacy else float((z-target).square().mean()),
                     vs_teacher=errors(x,teacher,lp),seconds=sum(seconds))
            dest=a.out/label
            dest.mkdir(exist_ok=True)
            np.save(dest/(arm+'.npy'),x)
            if label.startswith('jp'):
                truth=np.load(Path('tmp/cross/scenes')/label/'reference.npy')[::4]
                row['vs_truth']=errors(x,truth,lp,d['motion'][::4])
                measured.append(row['vs_truth'])
                y,_,_=render(session,d,seed+100000,n,legacy=legacy)
                row['second_seed_vs_truth']=errors(y,truth,lp,d['motion'][::4])
                alt.append(row['second_seed_vs_truth'])
            else:
                mini.append(row['vs_teacher'])
            data[label]['arms'][arm]=row
            print('scored',arm,label,row['latent_mse'],row.get('vs_truth',row['vs_teacher'])['lpips'],flush=True)
        summary[arm]=dict(japan=avg(measured),second_seed=avg(alt),mini=avg(mini),
                          current=len(times),hz=len(times)/sum(times),p50_ms=float(np.median(times)*1000),
                          p95_ms=float(np.percentile(times,95)*1000),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    result=dict(summary=summary,scenes=data,teacher_japan=avg([r['teacher_vs_truth'] for r in data.values()
                                                              if 'teacher_vs_truth' in r]))
    (a.out/'scores.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--tiny',type=Path,default=TINY)
    p.add_argument('--base',type=Path,default=V14)
    p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--out',type=Path,default=OUT)
    evaluate(p.parse_args())
