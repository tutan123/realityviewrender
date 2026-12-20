"""Small 2->1 PSR experiment. Frozen official backbone and matched real history, no DMD."""
import json
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from safetensors.torch import save_file
from rvr.official.v15 import load_aligned,prepared
from rvr.official.japan_official import front_refs
from rvr.training.v16_pairs import clips,conditions
from rvr.training.fit_endpoint import pack_output
from rvr.training.train_student import unpatchify


def velocity(noise,terminal,hi=1.,lo=0.):
    if not 0<=lo<hi<=1 or noise.shape!=terminal.shape:
        raise ValueError('Invalid nested interval')
    return (noise.float()-terminal.float())/(hi-lo)


def capture(pipe,prompt,path,name,seed):
    from driverender.rollout import prepared_window,camera_tokens
    from driverender.streaming import video_tensor
    d,src=conditions(path)
    sample=prepared(d)
    gt=np.load(Path('tmp/cross/scenes')/name/'reference.npy')
    if len(gt)!=37 or np.array_equal(src['rgb'],gt):raise ValueError('Invalid holdout')
    # Latents ending at 8, 12, 16. No target frames from 17..36 enter either arm.
    vae=pipe.vae
    vae.clear_cache()
    hist=vae.streaming_encode(video_tensor(gt[:17],pipe),include_head=True)[:,:,-3:].contiguous()
    vae.clear_cache()
    ref,rays=front_refs(pipe,src,17,37)
    vae.clear_cache()
    for lo,hi in [(0,17),(17,37)]:
        rgb,alpha,motion,K,poses=prepared_window(sample,lo,hi)
        z=vae.streaming_encode(video_tensor(rgb,pipe),include_head=lo==0)
    vae.clear_cache()
    camera=camera_tokens(pipe,K[3::4],poses[3::4],192,320,pipe.device)
    kv=pipe.dit.prepare_text(pipe.encode_prompt(prompt))
    dit=pipe.dit
    run=dit.denoise
    xs=[]
    def trace(x,t,*args):
        v=run(x,t,*args)
        xs.append((x.clone(),float(t.item()),v.clone()))
        return v
    inputs=[]
    hook=dit.head.head.register_forward_pre_hook(lambda _,args:inputs.append(args[0].clone()))
    try:
        with patch.object(dit,'denoise',trace):
            terminal=pipe(points=z,alpha=alpha,motion=motion,history=hist,camera=camera,references=ref,
                          reference_camera=rays,text_kv=kv,seed=seed,steps=2,sampler='euler')
    finally:hook.remove()
    if len(xs)!=2 or len(inputs)!=2 or abs(xs[1][1]-1000*5/6)>3 or xs[0][1]!=1000:
        raise ValueError('Not a two-step teacher')
    noise,_,v=xs[0]
    if not torch.allclose(pipe.scheduler.step(v,0,noise),xs[1][0]) or not torch.equal(
            pipe.scheduler.step(xs[1][2],1,xs[1][0]),terminal):
        raise ValueError('Euler replay mismatch')
    x=inputs[0].reshape(-1,inputs[0].shape[-1]).float()
    target=velocity(noise,terminal)
    return x,pack_output(target-v.float()),noise,v,terminal,gt


def fit(pairs,regularization=.02):
    # Ridge fit on the residual of the first evaluation. No validation windows in solve.
    x,y=(torch.cat(z).double() for z in zip(*pairs,strict=True))
    a=x.T@x
    a.diagonal().add_(a.diagonal().mean()*regularization)
    return torch.linalg.solve(a,x.T@y).float()


@torch.inference_mode()
def run():
    from driverender.streaming import video_tensor,video_frames
    torch.set_num_threads(3)
    pipe,prompt=load_aligned(Path(os.environ['DR_OFFICIAL']))
    pairs=[]
    out=Path('output/v19/psr')
    out.mkdir(exist_ok=True,parents=True)
    result={}
    for split in ['train','valid']:
        for name,path,seed,_ in clips(split):
            if not name.endswith('-front'):continue
            x,y,noise,v,terminal,gt=capture(pipe,prompt,path,name,seed)
            if split=='train':
                pairs.append((x,y))
                print('train',name,x.shape,flush=True)
                continue
            adapted=v.float()+unpatchify(x@w,v)
            samples={'teacher':terminal,'raw':noise.float()-v.float(),'psr':noise.float()-adapted}
            row={}
            for k,pred in samples.items():
                vae=pipe.vae
                vae.clear_cache()
                context=vae.streaming_encode(video_tensor(gt[:17],pipe),include_head=True)
                vae.clear_cache()
                vae.streaming_decode(context)
                video=video_frames(vae.streaming_decode(pred.to(terminal)))
                if video.shape!=gt[17:].shape:raise ValueError('Frame mismatch')
                np.save(out/(name+'-'+k+'.npy'),video)
                row[k]=dict(mse=float((pred.float()-terminal.float()).square().mean()),
                            mae=float(np.abs(video.astype('f')-gt[17:]).mean()))
                vae.clear_cache()
            result[name]=row
            print(name,row,flush=True)
        if split=='train':
            if len(pairs)!=3:raise ValueError('Need three train clips')
            w=fit(pairs)
            save_file({'delta_weight':w.T.contiguous().cpu()},str(out/'head.safetensors'))
    Path('benchmarks/psr19.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    from rvr.official.official_checkout import upstream
    upstream(Path(os.environ['DR_OFFICIAL']))
    run()
