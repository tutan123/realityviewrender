"""2x2 intervention on upstream 1.3B DiT. Tokyo held-out front camera, no teacher targets."""
import argparse
from pathlib import Path
import json

import cv2
import numpy as np
import torch

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers
from rvr.core.geometry import intrinsics
from infer import ROOT, DTYPE, load_vae, get_text, encode
from rvr.official.official_v12 import upstream, load_pipe, window, from_scene
from rvr.core.stream_render import CausalVideo


def solve(pipe,points,alpha,motion,hist,cam,kv,refs,ref_cam,seed,shift):
    from driverender.pipelines.wan_video_driverender import pack_masks
    from driverender.diffusion.flow_match import FlowMatchScheduler
    first=hist is None
    draws=torch.randn((2 if first else 1,*points.shape[1:]),
                      generator=torch.Generator().manual_seed(seed)).to(points)
    z=draws[:1]
    if first:hist=draws[1:,:,0:3]
    mask=pack_masks(alpha,motion,first,points)
    scheduler=FlowMatchScheduler(2,'euler',seed)
    scheduler.sigmas[1]=shift/(1+shift)
    # Derive times after intervening on the interior sigma.
    ts=(scheduler.sigmas[:-1]*1000).to(points)
    args=pipe.dit.prepare_window(z,hist,None,points,mask,cam,refs,ref_cam)
    for i,t in enumerate(ts):
        v=pipe.dit.denoise(z,t.reshape(1),kv,*args)
        z=scheduler.step(v,i,z)
    return z


@torch.inference_mode()
def run(a):
    upstream(a.official)
    from driverender.rollout import camera_tokens,window_plan
    pipe=load_pipe(a.official,ROOT/'1.3b_2step.safetensors')
    vae=load_vae()
    kv=pipe.dit.prepare_text(get_text(ROOT/'assets/empty_umt5.npy').to(DTYPE))
    lp=Scorers(None,a.lpips).lp
    results={}
    for scene in (1341,15367,2144):
        seed=57000+scene
        key=f'jp{scene}-front'
        folder=a.data/key
        with np.load(folder/'scene.npz') as f:src=dict(f)
        d=from_scene(src)
        n,h,w=d['valid'].shape
        K=intrinsics(src['K'],n)[:,[0,1,0,1],[0,1,2,2]]
        src_pose=(np.linalg.inv(src['target_c2w'][0].astype('d'))@src['c2w']).astype('f')
        prepared=[]
        codec=CausalVideo(vae)
        for _,_,lo,hi in window_plan(n,pad_last_window=True):
            rgb,alpha,motion,k,poses=window(d,lo,hi)
            points=codec.push(rgb).to(DTYPE)
            camera=camera_tokens(pipe,k,poses,h,w,pipe.device)
            ids=[lo,min(n,hi)-1]
            # The references use only input-wide images and source calibration.
            refs=torch.cat([encode(vae,src['rgb'][i:i+1]) for i in ids],2).to(DTYPE)
            ref_cam=camera_tokens(pipe,K[ids],src_pose[ids],h,w,pipe.device)
            prepared.append((points,alpha,motion,camera,refs,ref_cam))
        result=results[key]=dict(seed=seed)
        for shift,keep in [(5,False),(3,False),(5,True),(3,True)]:
            name=f'shift{shift}_refs{2 if keep else 0}'
            codec=CausalVideo(vae)
            hist=None
            frames=[]
            for points,alpha,motion,cam,refs,ref_cam in prepared:
                z=solve(pipe,points,alpha,motion,hist,cam,kv,refs if keep else None,
                        ref_cam if keep else None,seed,shift)
                hist=z[:,:,-3:].contiguous()
                frames.append(codec.pull(z.float()))
            x=np.concatenate(frames)[:n]
            np.save(a.out/(key+'-'+name+'.npy'),x)
            row=score(x,np.load(folder/'reference.npy'),lp)
            if name=='shift5_refs0' and (a.out/(key+'.npy')).exists():
                base=np.load(a.out/(key+'.npy'))
                row['control_mae']=float(np.abs(base.astype('f')-x).mean())
            print(key,name,row,flush=True)
            result[name]=row
        (a.out/'ablation.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/scenes'))
    p.add_argument('--out',type=Path,default=Path('output/v12'))
    p.add_argument('--lpips',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    run(a)
