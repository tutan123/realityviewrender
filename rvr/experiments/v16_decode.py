"""Decoder ablation. Replay exactly the deployed V16 latent, then substitute the V15 decoder."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from rvr.evaluation.eval_drive import Scorers
from infer import DTYPE
from rvr.official.japan_official import original_vae
from rvr.official.official_checkout import upstream
from rvr.core.stream_render import Session
from rvr.core.student import attach
from rvr.core.tiny_wan import TinyVideo
from rvr.evaluation.v16_eval import render,errors,avg,OUT
from rvr.training.v16_pairs import clips,CACHE,TINY
from rvr.training.v16_train import RUN


@torch.inference_mode()
def decode(vae,z):
    from driverender.streaming import video_frames
    vae.clear_cache()
    frames=[]
    try:
        for sub in z.split(1,2):
            decoded=video_frames(vae.streaming_decode(sub.cuda().to(DTYPE)))
            if len(decoded)!=(4 if frames else 1):raise ValueError('Unexpected time stride')
            frames.append(decoded[-1])
    finally:
        vae.clear_cache()
    return np.stack(frames)


@torch.inference_mode()
def evaluate(a):
    upstream(a.official)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    session=Session(2,a.tiny,True)
    attach(session,a.run/'dmd.safetensors')
    lp=Scorers(None,True).lp
    latents={}
    for key,_,seed,n in clips('valid'):
        folder=a.cache/'valid'/key
        with np.load(folder/'inputs.npz') as f:d=dict(f)
        pairs=[load_file(str(folder/f'{i:02d}.safetensors')) for i in range(n)]
        x,z,_=render(session,d,seed,n,pairs)
        previous=np.load(a.out/key/'dmd.npy')
        if not np.array_equal(x,previous):raise ValueError('V16 latent replay differs from scored RGB')
        latents[key]=z
        teacher=torch.cat([p['terminal'] for p in pairs],2)
        decoder=TinyVideo(session.tiny)
        light=np.stack([decoder.pull(t.cuda())[-1] for t in teacher.split(1,2)])
        np.save(a.out/key/'teacher_tiny.npy',light)
        print('verified',key,len(x),flush=True)
    del session,decoder
    torch.cuda.empty_cache()
    vae=original_vae()
    scores={}
    for key,z in latents.items():
        folder=a.cache/'valid'/key
        x=decode(vae,z)
        np.save(a.out/key/'dmd_wan.npy',x)
        target=(np.load(Path('tmp/cross/scenes')/key/'reference.npy') if key.startswith('jp') else
                np.load(folder/'rgb.npy'))[::4]
        options=dict(dmd_tiny=np.load(a.out/key/'dmd.npy'),dmd_wan=x,
                     teacher_tiny=np.load(a.out/key/'teacher_tiny.npy'),teacher_wan=np.load(folder/'rgb.npy')[::4])
        scores[key]={k:errors(v,target,lp) for k,v in options.items()}
        print(key,{k:r['lpips'] for k,r in scores[key].items()},flush=True)
    result={'scenes':scores}
    for prefix in ['jp','mini']:
        result[prefix]={k:avg([s[k] for key,s in scores.items() if key.startswith(prefix)]) for k in options}
    (a.out/'decoder.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--tiny',type=Path,default=TINY)
    evaluate(p.parse_args())
