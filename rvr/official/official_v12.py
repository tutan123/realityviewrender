"""Run the upstream RealityView denoiser on prepared inputs with our local Wan codec.

Point --official at a trusted checkout of XUjiayi777/DriveRender. This imports
its Python code. No pretrained modules, input media or third-party code bundled.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from rvr.core.geometry import intrinsics, pack_masks, rays
from infer import ROOT, DTYPE, get_text, load_vae, encode
from rvr.core.stream_render import CausalVideo
from rvr.official.official_checkout import upstream


def load_case(folder,limit):
    from driverender.dataset import inspect_input,load_sample
    s=load_sample(inspect_input(folder,limit))
    if s['history_video'] is not None:
        raise ValueError('Expected a RealityView projection case, not a lane shift')
    return dict(warp=np.stack([np.asarray(im) for im in s['point_cloud_video']]),
                valid=s['point_cloud_alpha_mask'],motion=s['point_cloud_motion_mask'],
                pose=s['target_cam_c2w'],intr=s['target_intrinsics'])


def from_scene(d,limit=0):
    n=len(d['valid'])
    k=intrinsics(d['target_K'],n)
    pose=d['target_c2w'].astype(np.float64)
    anchor=np.linalg.inv(pose[0])@pose
    end=limit or n
    return dict(warp=d['warp'][:end],valid=d['valid'][:end].astype(bool),
                motion=d['motion'][:end].astype(bool),pose=anchor[:end].astype('f'),
                intr=k[:end,[0,1,0,1],[0,1,2,2]])


def resize(d,size):
    n,h,w,c=d['warp'].shape
    if not n or c!=3 or d['warp'].dtype!=np.uint8 or any(d[k].shape!=(n,h,w) for k in ('valid','motion')):
        raise ValueError('Invalid projected RGB / mask shapes')
    if d['pose'].shape!=(n,4,4) or d['intr'].shape!=(n,4) or not (
            np.isfinite(d['pose']).all() and np.isfinite(d['intr']).all() and (d['intr'][:,:2]>0).all()):
        raise ValueError('Invalid target calibration')
    W,H=size or (w,h)
    if W%16 or H%16 or not (0<W<=w and 0<H<=h):
        raise ValueError('Use positive multiples of 16 within source resolution')
    if (W,H)==(w,h):return d
    def scale(x,mode):
        return np.stack([cv2.resize(y,(W,H),interpolation=mode) for y in x])
    return dict(warp=scale(d['warp'],cv2.INTER_AREA),pose=d['pose'],
                intr=d['intr']*np.array([W/w,H/h,W/w,H/h],'f'),
                **{k:scale(d[k].astype('uint8'),cv2.INTER_NEAREST)>0 for k in ('valid','motion')})


def window(d,start,stop):
    # Repeat the final real observation, but never write the padding to disk.
    idx=np.minimum(np.arange(start,stop),len(d['warp'])-1)
    poses=idx[0 if start==0 else 3::4]
    return (d['warp'][idx],d['valid'][idx],d['motion'][idx],d['intr'][poses],d['pose'][poses])


def encode_front(pipe,vae,src,lo,hi,n,h,w):
    """Optional hybrid. Only input cameras are used, including for the final padded window."""
    from driverender.rollout import camera_tokens
    ids=[lo,min(n,hi)-1]
    frames=src['rgb'][ids]
    H,W=frames.shape[1:3]
    K=intrinsics(src['K'],len(src['rgb']))[ids]
    intr=K[:,[0,1,0,1],[0,1,2,2]]*np.array([w/W,h/H,w/W,h/H],'f')
    origin=np.linalg.inv(src['target_c2w'][0].astype('d'))
    poses=(origin@src['c2w'][ids]).astype('f')
    if (H,W)!=(h,w):
        frames=np.stack([cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA) for im in frames])
    refs=torch.cat([encode(vae,im[None]) for im in frames],2).to(DTYPE)
    return refs,camera_tokens(pipe,intr,poses,h,w,pipe.device)


def read_bf16(checkpoint, device):
    """Stage one bounded tensor at a time, without slicing a multi-GB mapped storage."""
    import math
    from safetensors import safe_open

    # Let safetensors validate metadata, tensor sizes, offsets and completeness.
    with safe_open(str(checkpoint), framework='pt', device='cpu') as f:
        shapes = {k: list(f.get_slice(k).get_shape()) for k in f.keys()}
    result = {}
    with open(checkpoint, "rb") as src:
        length = int.from_bytes(src.read(8), 'little')
        header = json.loads(src.read(length))
        for key in sorted(shapes, key=lambda k: header[k]['data_offsets'][0]):
            entry = header[key]
            start, end = entry['data_offsets']
            if (entry['dtype'] != 'BF16' or entry['shape'] != shapes[key]
                    or end-start != 2*math.prod(shapes[key]) or not 0 < end-start <= 128*1024**2):
                raise ValueError(f'Expected DriveRender BF16 tensor: {key}')
            buf = bytearray(end-start)
            src.seek(8+length+start)
            if src.readinto(buf) != len(buf):
                raise EOFError(key)
            result[key] = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(shapes[key]).to(device)
    return result


def load_pipe(root,checkpoint,*,stream_weights=False):
    import yaml
    from driverender.configs.model_configs import DIT_CONFIGS
    from driverender.models.wan_video_dit import WanModel
    from driverender.pipelines.wan_video_driverender import DriveRenderPipeline
    cfg=yaml.safe_load((root/'driverender/configs/driverender.yaml').read_text())
    with torch.device('meta'):
        dit=WanModel(**DIT_CONFIGS['1.3b'],config=cfg['dit'],attention_backend='sdpa')
    state=read_bf16(checkpoint,'cuda') if stream_weights else load_file(str(checkpoint),device='cpu')
    dit.load_state_dict(state,strict=True,assign=True)
    print('Strict load:',len(state),'tensors')
    pipe=DriveRenderPipeline(dit,None,None,None,null_history=cfg['inference']['null_history'])
    return pipe.eval().requires_grad_(False).to(device='cuda',dtype=DTYPE)


def compare_contract(alpha,motion,k,poses,first,cam,points):
    from driverender.pipelines.wan_video_driverender import pack_masks as official_masks
    from rvr.core.model import grid_rope
    from driverender.models.wan_video_dit import get_freqs,precompute_freqs_cis_3d
    n,h,w=alpha.shape
    if not first:
        alpha=np.concatenate([alpha[:1],alpha])
        motion=np.concatenate([motion[:1],motion])
    own=pack_masks(alpha,motion)[:,:,-5:]
    ref=official_masks(alpha[-n:],motion[-n:],first,points).float().cpu().numpy()
    K=np.broadcast_to(np.eye(3,dtype='f'),(len(k),3,3)).copy()
    K[:,[0,1,0,1],[0,1,2,2]]=k
    diff=abs(rays(K,poses,h,w)-cam.float().cpu().numpy()).max()
    # Both implementations place references at 16 and 20 when they exist.
    errors=[]
    for nr in [0,2]:
        t=list(range(3))+list(range(3,8))*2+[16,20][:nr]
        freq=grid_rope(t,h//16,w//16,'cpu')
        other=get_freqs(precompute_freqs_cis_3d(128),(5,h//16,w//16),3,True,nr,'cpu')
        errors.append(float((freq-other).abs().max()))
    return dict(masks_equal=bool(np.array_equal(own,ref)),ray_max_abs=float(diff),
                rope_max_abs=max(errors))


@torch.inference_mode()
def run(a):
    upstream(a.official)
    from driverender.rollout import window_plan,camera_tokens
    from driverender.diffusion.flow_match import FlowMatchScheduler
    if a.case:
        if a.front_references:raise ValueError('The official RealityView cases contain no front RGB')
        d=load_case(a.case,a.frames)
    else:
        with np.load(a.scene,allow_pickle=False) as data:
            d=from_scene(data,a.frames)
            if a.front_references:
                src={key:data[key] for key in ('rgb','c2w','K','target_c2w')}
    d=resize(d,a.size)
    n,h,w,_=d['warp'].shape
    if n<17:raise ValueError('At least 17 real frames required')
    plan=window_plan(n,pad_last_window=True)
    pipe=load_pipe(a.official,ROOT/'1.3b_2step.safetensors')
    codec=CausalVideo(load_vae())
    context=pipe.dit.prepare_text(get_text(a.text).to(DTYPE))
    history=None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    batches=[]
    checks=[]
    start=time.perf_counter()
    for _,_,lo,hi in plan:
        rgb,alpha,motion,k,poses=window(d,lo,hi)
        points=codec.push(rgb).to(DTYPE)
        camera=camera_tokens(pipe,k,poses,h,w,pipe.device)
        if a.audit:
            from driverender.utils.geometry.camera import get_plucker_embedding
            raw=get_plucker_embedding(torch.from_numpy(k[None]),torch.from_numpy(poses[None]),h,w,h//16,w//16)
            checks.append(compare_contract(alpha,motion,k,poses,lo==0,raw,points))
        refs,ref_camera=(encode_front(pipe,codec.vae,src,lo,hi,n,h,w)
                         if a.front_references else (None,None))
        z=pipe(points=points,alpha=alpha,motion=motion,history=history,camera=camera,
               references=refs,reference_camera=ref_camera,text_kv=context,seed=a.seed,steps=2,sampler=a.sampler)
        history=z[:,:,-3:].contiguous()
        valid=min(n,hi)-lo
        groups=(valid+(3 if lo==0 else 0)+3)//4
        frames=codec.pull(z[:,:,:groups].float())[:valid]
        batches.append(frames)
        print(f'{lo}..{lo+valid}, pad={hi-lo-valid}',flush=True)
    elapsed=time.perf_counter()-start
    output=np.concatenate(batches)
    if len(output)!=n:raise RuntimeError('Missing output frames')
    stats=dict(frames=n,width=w,height=h,seconds=elapsed,fps=n/elapsed,seed=a.seed,
               peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),windows=len(plan),
               prompt_cache=a.text.name,front_references=a.front_references,codec='local Diffusers Wan',sampler=a.sampler,
               sigmas=FlowMatchScheduler(2,a.sampler,a.seed).sigmas.tolist(),checks=checks)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    video=cv2.VideoWriter(str(a.out.with_suffix('.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),a.fps,(w,h))
    if not video.isOpened():raise OSError(a.out)
    try:
        for frame in output:video.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
    finally:video.release()
    np.save(a.out.with_suffix('.npy'),output)
    a.out.with_suffix('.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--scene',type=Path,help='Our scene.npz (target projection only)')
    source.add_argument('--case',type=Path,help='Upstream prepared RealityView directory')
    p.add_argument('--size',nargs=2,type=int,metavar=('W','H'))
    p.add_argument('--frames',type=int,default=0,help='Limit real frames, or 0 for the full clip')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fps',type=float,default=10)
    p.add_argument('--text',type=Path,default=ROOT/'assets/empty_umt5.npy')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--sampler',choices=['euler','dmd'],default='euler',
                   help='Keep Euler for 1.3B. DMD is a re-noising control, not distillation.')
    p.add_argument('--front-references',action='store_true',help='Hybrid only: feed window endpoints from source RGB')
    a=p.parse_args()
    if a.frames<0 or a.fps<=0:p.error('Check frames and fps')
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    run(a)
