"""V15 RealityView. The author's model, scheduler and streaming VAE are authoritative.

The default profile uses two evaluations, no added references and the exact
fixed prompt. All deviations are explicit options and recorded in the run log.
"""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from infer import ROOT, DTYPE, get_text
from rvr.official.japan_official import Frames, adapted, original_vae, save
from rvr.official.official_v12 import from_scene, load_case, load_pipe, resize, upstream
from rvr.official.v15_prompt import CACHE, cached_context


def scene_data(scene):
    with np.load(scene,allow_pickle=False) as archive:
        d=dict(archive)
    n,h,w=d['valid'].shape
    if not n or d['target_c2w'].shape!=(n,4,4) or not np.allclose(
            d['target_c2w'][:,3,:],[0,0,0,1],atol=1e-5,rtol=0):
        raise ValueError('Expected one homogeneous pose per frame')
    for k in ('valid','motion'):
        mask=d[k]
        if mask.shape!=(n,h,w):raise ValueError(f'Misaligned mask {k}')
        # Avoid a full-video int64 temporary while the native pipeline is resident.
        if mask.dtype!=np.bool_ and any(not ((plane==0)|(plane==1)).all() for plane in mask):
            raise ValueError(f'Nonbinary mask {k}')
    return resize(from_scene(d),None),d


def compact(d,size=(320,192)):
    """Average observed fragments only. Missing pixels are not black measurements."""
    small=resize(d,size)
    if small is d:return d
    for i,(rgb,valid,motion) in enumerate(zip(d['warp'],d['valid'],d['motion'])):
        def area(x):
            return cv2.resize(x.astype(np.float32),size,interpolation=cv2.INTER_AREA)
        weight=area(valid)
        supported=weight>=.1
        color=area(rgb*valid[...,None])/np.maximum(weight,.1)[...,None]
        color[~supported]=0
        small['warp'][i]=np.rint(color).clip(0,255).astype(np.uint8)
        small['valid'][i]=supported
        small['motion'][i]=supported&(area(valid&motion)>.5*weight)
    return small


def prepared(d):
    return dict(point_cloud_video=d['warp'],point_cloud_alpha_mask=d['valid'],
                point_cloud_motion_mask=d['motion'],history_video=None,
                target_cam_c2w=d['pose'],target_intrinsics=d['intr'].astype('f'))


def export_case(scene,folder):
    """Lossless interchange. Verify using the upstream loader on the written files."""
    d,raw=scene_data(scene)
    n,h,w=d['valid'].shape
    if n<17 or (w,h)!=(832,480):raise ValueError('Expected 17+ native 832x480 frames')
    folder.mkdir(exist_ok=False,parents=True)
    frames=folder/'frames_pc'
    frames.mkdir()
    for i,frame in enumerate(d['warp']):
        if not cv2.imwrite(str(frames/f'{i:06}.png'),frame[:,:,::-1]):
            raise OSError(f'Could not write frame {i}')
    np.savez(folder/'masks.npz',shape=[n,h,w],alpha=np.packbits(d['valid']),
             dynamic=np.packbits(d['motion']))
    np.savez(folder/'camera_pose.npz',cam_c2w_world=raw['target_c2w'],intrinsics=d['intr'].astype('f'))
    loaded=load_case(folder,0)
    for key in d:
        if not np.array_equal(d[key],loaded[key]):
            raise ValueError(f'Round trip changed {key}')
    return loaded


def load_aligned(root,cache=CACHE,*,empty=False,adapter=None,stream_weights=False):
    upstream(root)
    from realityview import PROMPT
    prompt='' if empty else PROMPT
    context=(get_text(ROOT/'assets/empty_umt5.npy').to(DTYPE).cpu() if empty
             else cached_context(cache,prompt))
    vae=original_vae()
    pipe=load_pipe(root,ROOT/'1.3b_2step.safetensors',stream_weights=stream_weights)
    if adapter is not None:
        from rvr.core.student import install
        install(pipe.dit,adapter,weights_only=True)
    pipe.vae=vae
    pipe._prompts[prompt]=context
    return pipe,prompt


def compare(x,y):
    if x.shape!=y.shape or x.dtype!=np.uint8 or y.dtype!=np.uint8:
        raise ValueError('Expected matching uint8 videos')
    diff=np.abs(x.astype(np.int16)-y)
    return dict(oracle_mae=float(diff.mean()),max_error=int(diff.max()),
                different_values=int(np.count_nonzero(diff)))


@torch.inference_mode()
def render(pipe,prompt,d,seed=0,*,steps=2,refs=None,verify=False):
    from driverender.rollout import generate
    n,h,w=d['valid'].shape
    native=(w,h)==(832,480) and refs is None and n>=17
    if verify and not native:raise ValueError('Verification requires native inputs without references')
    if refs is not None and refs['rgb'].shape!=d['warp'].shape:
        raise ValueError('Source references must match output dimensions')
    sample=prepared(d)
    writer=Frames()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    if native:
        generate(pipe,sample,prompt,steps,'euler',seed,writer)
    else:
        adapted(pipe,sample,refs if refs is not None else d,steps,seed,writer,
                refs is not None,prompt=prompt)
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    frames=np.stack(writer.images)
    if frames.shape!=d['warp'].shape:raise ValueError('Frame count changed')
    stats=dict(seconds=elapsed,frames=n,first=writer.first-start,seed=seed,
               steps=steps,sigmas=pipe.scheduler.sigmas.tolist(),sampler='euler',
               checkpoint='1.3b_2step',native=native,front_references=refs is not None,
               prompt=prompt,adapter=getattr(pipe.dit,'student_config',None),
               resolution=[w,h],peak_mib=torch.cuda.max_memory_allocated()/2**20)
    if verify:
        alternate=Frames()
        adapted(pipe,sample,d,steps,seed,alternate,False,prompt=prompt)
        stats.update(compare(frames,np.stack(alternate.images)))
        if stats['different_values']:raise RuntimeError(f'Window parity failure {stats}')
    return frames,stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    sources=p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--scene',type=Path)
    sources.add_argument('--case',type=Path)
    p.add_argument('--export-case',type=Path)
    p.add_argument('--export-only',action='store_true')
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--empty',action='store_true',help='Legacy control only')
    p.add_argument('--refs',action='store_true',help='Experimental source-camera conditioning')
    p.add_argument('--adapter',type=Path,help='Experimental merge, without student fast path')
    p.add_argument('--steps',type=int,choices=(1,2),default=2,help='One is an ablation of the two-step checkpoint')
    p.add_argument('--size',nargs=2,type=int,metavar=('WIDTH','HEIGHT'),
                   help='Optional downsample using only valid observations')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--verify',action='store_true',help='Cross-check native and flexible window paths')
    p.add_argument('--fps',type=float,default=10)
    p.add_argument('--out',type=Path,default=Path('output/v15/render'))
    args=p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    upstream(args.official)
    if args.case and (args.refs or args.export_case):p.error('Use --scene for refs or export')
    if args.export_only and not args.export_case:p.error('--export-only requires --export-case')
    if args.fps<=0:p.error('Expected positive playback fps')
    if args.export_case:
        export_case(args.scene,args.export_case)
        if args.export_only:return
    d,raw=scene_data(args.scene) if args.scene else (load_case(args.case,0),None)
    if args.size:
        w,h=args.size
        d=compact(d,(w,h))
        if args.refs:
            _,sh,sw,_=raw['rgb'].shape
            fit=np.diag([w/sw,h/sh,1.])
            raw=dict(raw,valid=d['valid'],K=(fit@raw['K']).astype('f'),
                     rgb=np.stack([cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA) for x in raw['rgb']]))
    pipe,prompt=load_aligned(args.official,args.cache,empty=args.empty,adapter=args.adapter)
    video,stats=render(pipe,prompt,d,args.seed,steps=args.steps,
                       refs=raw if args.refs else None,verify=args.verify)
    stats['adapter_file']=args.adapter.name if args.adapter else None
    save(args.out.parent,args.out.name,'v15',video,stats)
    from rvr.media.japan_media import movie
    movie(args.out/'v15.mp4',iter(video),args.fps)


if __name__=='__main__':
    main()
