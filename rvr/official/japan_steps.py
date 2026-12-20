"""Matched inference ablations of the Tokyo comparison, no parameter updates.

V10 and V13 were optimized at sigma=1. For two evaluations restore the
original continuous time embedding and keep the same folded prompt and FFN.
"""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from rvr.evaluation.eval_dmd import fresh_view
from rvr.official.japan_official import cases, save
from rvr.official.japan_variants import ADAPTERS
from rvr.core.stream_render import CausalVideo, Session
from rvr.core.student import install


def restore_time(net,base):
    if not hasattr(net,'fixed_e') or not hasattr(net,'fixed_mod'):
        raise ValueError('Expected a folded student')
    del net.fixed_e,net.fixed_mod
    net.time_embedding=base.time_embedding
    net.time_projection=base.time_projection
    return net


class SplitStep:
    """Same conditioning, camera, history and early update as the student."""
    def __init__(self,student,original):
        self.student=student
        self.original=original

    def sample(self,hist,z,*args):
        cond=args[:5]
        sigmas=args[5]
        options=args[6:]
        if len(sigmas)!=3:
            raise ValueError('Need exactly two steps')
        mid=self.student.sample(hist,z,*cond,sigmas[:2],*options)
        return self.original.sample(hist,mid,*cond,sigmas[1:],*options)


@torch.inference_mode()
def experiment(session,scene,seed,net,steps,codec,thin,decode):
    session.net=net
    session.opts.shift=5.
    frames,latents=[],[]
    stats=session.render(scene,None,seed,one_pass=steps==1,codec_mode=codec,
                         variant='thin' if thin else 'baseline',
                         on_chunk=lambda start,x:frames.append(x),
                         on_latent=latents.append if decode else None,profile=decode)
    row=dict(seconds=stats['seconds'],steps=stats['nfe'],frames=stats['frames'],
             sigmas=stats['sigmas'],seed=seed,codec=codec,thin=thin)
    output=np.concatenate(frames)
    if not decode:
        return output,row,None
    decoder=CausalVideo(session.vae)
    torch.cuda.synchronize()
    start=time.perf_counter()
    wan=np.concatenate([decoder.pull(z) for z in latents])
    decode_time=time.perf_counter()-start
    return output,row,(wan,dict(row,decoder='wan',wan_seconds=decode_time,
                                 tiny_seconds=stats['stage_totals']['decode']))


def run(a):
    session=Session(2,a.tiny)
    base=session.net.requires_grad_(False)
    models={}
    for key in ('v10','dmd'):
        net=fresh_view(base)
        install(net,Path('output')/(ADAPTERS[key]+'.safetensors'))
        models[key]=restore_time(net,base)
    tests={}
    for key,net in models.items():
        tests[key]=(net,1,'tiny',True,key=='v10')
        tests[key+'_two']=(net,2,'tiny',True,False)
        tests[key+'_mix']=(SplitStep(net,base),2,'tiny',True,False)
    tests['v10_wan']=(models['v10'],1,'wan',True,False)
    tests['v10_dense']=(models['v10'],1,'tiny',False,False)
    tests['base_full_one']=(base,1,'wan',False,False)
    for tag,seed in cases(a.sites):
        for k in a.arms or tests:
            print('start',tag,k,flush=True)
            x,stats,extra=experiment(session,a.data/tag/'scene.npz',seed,*tests[k])
            if k in ('v10','dmd'):
                prev=np.load(a.previous/tag/(k+'.npy'))
                stats['baseline_mae']=float(cv2.absdiff(x.reshape(-1,3),prev.reshape(-1,3)).mean())
                if stats['baseline_mae']>.1:
                    raise ValueError(f'Original one-step behavior changed {stats}')
            save(a.out,tag,k,x,stats)
            if extra is not None:save(a.out,tag,'v10_decoder',*extra)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('tmp/cross/scenes'))
    parser.add_argument('--tiny',type=Path,default=Path('tmp/bench6/taehv'))
    parser.add_argument('--out',type=Path,default=Path('output/jp14/steps_probe'))
    parser.add_argument('--previous',type=Path,default=Path('output/jp14/standard'))
    parser.add_argument('--sites',nargs='+',default=['15367','1341','2144'])
    parser.add_argument('--arms',nargs='+')
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    run(parser.parse_args())
