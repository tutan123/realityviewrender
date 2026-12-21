"""Run official DriveRender on the six-camera Japanese projection benchmark.

The native 832x480 baseline calls the upstream generate() unchanged. Smaller
grids use its constituent operations with ray dimensions taken from the scene.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from infer import ROOT, DTYPE, get_text
from rvr.official.official_v12 import upstream, from_scene, load_pipe
from rvr.core.geometry import intrinsics


def original_vae():
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    from driverender.models.wan_video_vae import WanVideoVAE
    with torch.device('meta'):
        vae=WanVideoVAE(96)
    keys=list(vae.model.state_dict())
    # Invert the installed Diffusers key mapping. Do not alter tensor values.
    mapping=convert_wan_vae_to_diffusers({k:k for k in keys})
    weights=load_file(str(ROOT/'vae/diffusion_pytorch_model.safetensors'))
    if set(mapping)!=set(weights) or set(mapping.values())!=set(keys) or len(mapping)!=len(keys):
        raise ValueError('Expected a bijective Wan 2.1 VAE tensor mapping')
    vae.model.load_state_dict({k:weights[name] for name,k in mapping.items()},strict=True,assign=True)
    print('VAE tensors',len(keys),flush=True)
    return vae.eval().requires_grad_(False).to(device='cuda',dtype=DTYPE)


def input_sample(d):
    p=from_scene(d)
    return dict(point_cloud_video=p['warp'], point_cloud_alpha_mask=p['valid'],
                point_cloud_motion_mask=p['motion'],target_intrinsics=p['intr'],
                target_cam_c2w=p['pose'],history_video=None)


def front_refs(pipe,d,lo,hi):
    from driverender.rollout import camera_tokens
    from driverender.streaming import video_tensor
    n,h,w=d['valid'].shape
    idx=[lo,min(n,hi)-1]
    poses=(np.linalg.inv(d['target_c2w'][0].astype('d'))@d['c2w'][idx]).astype('f')
    k=intrinsics(d['K'],n)[idx][:,[0,1,0,1],[0,1,2,2]]
    rgb=[pipe.vae.encode(video_tensor(d['rgb'][i:i+1],pipe)) for i in idx]
    return torch.cat(rgb,dim=2),camera_tokens(pipe,k,poses,h,w,pipe.device)


def adapted(pipe,sample,d,steps,seed,writer,refs,*,prompt='',window_steps=None,window_hook=None):
    from driverender.rollout import window_plan,prepared_window,camera_tokens
    from driverender.streaming import video_tensor,video_frames
    n,h,w=d['valid'].shape
    windows=window_plan(n,pad_last_window=True)
    context=pipe.encode_prompt(prompt)
    references=[front_refs(pipe,d,lo,hi) if refs else (None,None) for _,_,lo,hi in windows]
    text=pipe.dit.prepare_text(context)
    pipe.vae.clear_cache()
    history=None
    try:
        for wi, ((_,_,lo,hi),(zref,rays)) in enumerate(zip(windows,references)):
            if window_hook is not None:
                window_hook(wi)
            step_count = steps if window_steps is None else window_steps[wi]
            rgb,alpha,motion,k,poses=prepared_window(sample,lo,hi)
            points=pipe.vae.streaming_encode(video_tensor(rgb,pipe),include_head=lo==0)
            idx=slice(0 if lo==0 else 3,None,4)
            camera=camera_tokens(pipe,k[idx],poses[idx],h,w,pipe.device)
            output=pipe(points=points,alpha=alpha,motion=motion,history=history,camera=camera,
                        references=zref,reference_camera=rays,text_kv=text,seed=seed,
                        steps=step_count,sampler='euler')
            history=output[:,:,-3:]
            valid=min(hi,n)-lo
            groups=(valid+(3 if lo==0 else 0)+3)//4
            decoded=pipe.vae.streaming_decode(output[:,:,:groups])
            for x in video_frames(decoded[:,:,:valid]):writer.append_data(x)
    finally:
        pipe.vae.clear_cache()


class Frames:
    def __init__(self):
        self.images=[]
        self.first=None

    def append_data(self,frame):
        if not self.images:self.first=time.perf_counter()
        self.images.append(frame)


@torch.inference_mode()
def render(pipe,d,steps,refs,seed):
    from driverender.rollout import generate
    n,h,w=d['valid'].shape
    sample=input_sample(d)
    writer=Frames()
    native=(w,h)==(832,480) and not refs
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    if native:
        generate(pipe,sample,'',steps,'euler',seed,writer)
    else:
        adapted(pipe,sample,d,steps,seed,writer,refs)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    frames=np.stack(writer.images)
    if frames.shape!=d['warp'].shape or frames.dtype!=np.uint8:
        raise ValueError('Unexpected upstream frame layout')
    stats=dict(frames=n,seconds=elapsed,first=writer.first-start,steps=steps,
               peak_mib=torch.cuda.max_memory_allocated()/2**20,
               native=native,front_references=refs,seed=seed)
    return frames,stats


def cases(sites):
    for site in sites:
        for suffix in ['','-front']:yield 'jp'+site+suffix,57000+int(site)


def save(out,tag,arm,video,stats):
    folder=out/tag
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/(arm+'.npy'),video)
    (folder/(arm+'.json')).write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(tag,arm,stats,flush=True)


def run(a):
    upstream(a.official)
    vae=original_vae()
    for steps in a.steps:
        pipe=load_pipe(a.official,ROOT/f'1.3b_{steps}step.safetensors')
        pipe.vae=vae
        pipe._prompts['']=get_text(ROOT/'assets/empty_umt5.npy').to(DTYPE).cpu()
        for tag,seed in cases(a.sites):
            with np.load(a.data/tag/'scene.npz') as f:d=dict(f)
            for refs in (False,True):
                if refs and (steps!=2 or a.no_refs):continue
                arm='refs' if refs else f'official{steps}'
                print('start',tag,arm,flush=True)
                video,stats=render(pipe,d,steps,refs,seed)
                save(a.out,tag,arm,video,stats)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/scenes'))
    p.add_argument('--out',type=Path,default=Path('output/jp14/standard'))
    p.add_argument('--sites',nargs='+',default=['1341','15367','2144'])
    p.add_argument('--steps',type=int,nargs='+',choices=[2,4],default=[2,4])
    p.add_argument('--no-refs',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    run(a)
