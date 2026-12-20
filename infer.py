"""Unofficial, batch-one DriveRender inference. Run python infer.py --help."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from rvr.core.geometry import pack_masks, window_rays
from rvr.core.model import DTYPE, Renderer

ROOT = Path(__file__).resolve().parent


def demo(image, h, w, windows=1, yaw=0, video=None, hfov=None):
    n = 20*windows-3
    if windows < 1 or h < 16 or w < 16 or h%16 or w%16:
        raise ValueError('Use at least one window and positive multiples of 16 for H,W')
    if video:
        cap = cv2.VideoCapture(str(video))
        rgb = np.empty((n,h,w,3),np.uint8)
        try:
            for i in range(n):
                ok,frame = cap.read()
                if not ok:
                    raise ValueError(f'Could read {i}/{n} frames from {video}')
                rgb[i] = cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)[:,:,::-1]
        finally:
            cap.release()
    else:
        frame = cv2.imread(str(image))
        if frame is None:
            raise FileNotFoundError(image)
        frame = cv2.resize(frame,(w,h),interpolation=cv2.INTER_CUBIC)[:,:,::-1]
        rgb = np.repeat(frame[None], n, axis=0)
    poses = np.tile(np.eye(4,dtype=np.float32), (n,1,1))
    if hfov is not None and not 0 < hfov < 180:
        raise ValueError('Horizontal field of view must be between 0 and 180 degrees')
    focal = w if hfov is None else w/(2*np.tan(np.deg2rad(hfov)/2))
    K = np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]],np.float32)
    valid = np.ones((n,h,w),np.uint8)
    target = poses.copy()
    warp = rgb.copy()
    if yaw:
        # Pure rotation around the optical center induces a depth-independent
        # homography. It cannot simulate parallax or translational occlusions.
        for i,angle in enumerate(np.linspace(0,np.deg2rad(yaw),n)):
            c,s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]],np.float32)
            target[i,:3,:3] = rotation
            transform = K @ rotation.T @ np.linalg.inv(K)
            warp[i] = cv2.warpPerspective(rgb[i],transform,(w,h))
            valid[i] = cv2.warpPerspective(valid[i],transform,(w,h),flags=cv2.INTER_NEAREST)
    print(f'Diagnostic only: pure yaw {yaw} deg, coverage {valid.mean():.2%}.')
    return dict(rgb=rgb,warp=warp,valid=valid,motion=np.zeros_like(valid),
                K=K,target_K=K,c2w=poses,target_c2w=target)


def get_data(args):
    if args.scene:
        with np.load(args.scene,allow_pickle=False) as raw:
            data = dict(raw)
    else:
        data = demo(args.image,args.height,args.width,args.windows,args.yaw,args.video,args.hfov)
    n,h,w,c = data['warp'].shape
    if c!=3 or n%20!=17 or h%16 or w%16:
        raise ValueError('Need 17+20k frames, RGB, H and W divisible by 16')
    for key in ['rgb','warp']:
        if data[key].shape != (n,h,w,3) or data[key].dtype != np.uint8:
            raise ValueError(f'Expected {key} as uint8 RGB [T,H,W,3]')
    for key in ['valid','motion']:
        if data[key].shape != (n,h,w) or not np.isin(data[key], [0,1]).all():
            raise ValueError(f'Expected {key} [T,H,W] with 0/1 values')
    for key in ['c2w','target_c2w']:
        if data[key].shape != (n,4,4) or not np.isfinite(data[key]).all():
            raise ValueError(f'Expected {key} [T,4,4]')
    return data


def schedule(args):
    if args.sigmas:
        s = [float(x) for x in args.sigmas.split(',')]
    else:
        uniform = np.linspace(1.,0.,args.steps+1)
        s = (args.shift*uniform/(1+(args.shift-1)*uniform)).tolist()
    if len(s)!=args.steps+1 or s[0]!=1 or s[-1]!=0 or not all(a>b for a,b in zip(s,s[1:])):
        raise ValueError('Provide steps+1 strictly descending sigmas, 1 to 0')
    return s


def load_vae(tiled=False):
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(str(ROOT/'vae'), torch_dtype=DTYPE,
                                          low_cpu_mem_usage=False, local_files_only=True).eval().cuda()
    if tiled:
        vae.enable_tiling()
    return vae


def scale_params(vae):
    return [torch.tensor(x,device='cuda').view(1,16,1,1,1)
            for x in (vae.config.latents_mean,vae.config.latents_std)]


def encode(vae, frames):
    x = torch.from_numpy(np.ascontiguousarray(frames)).cuda().permute(3,0,1,2)[None]
    mean,std = scale_params(vae)
    z = vae.encode((x.float()/127.5-1).to(DTYPE)).latent_dist.mode()
    return (z.float()-mean)/std


def decode(vae, z):
    mean,std = scale_params(vae)
    x = vae.decode((z*std+mean).to(DTYPE)).sample
    if not torch.isfinite(x).all():
        raise FloatingPointError('Non-finite VAE output')
    return ((x[0].float()+1)*127.5).round().clamp(0,255).byte().permute(1,2,3,0).cpu().numpy()


def get_text(path):
    e = np.load(path,allow_pickle=False)
    if e.ndim!=2 or not (1<=len(e)<=512 and e.shape[1]==4096) or not np.isfinite(e).all():
        raise ValueError('Expected raw UMT5 hidden states [1..512,4096]')
    return torch.from_numpy(np.pad(e.astype(np.float32), ((0,512-len(e)),(0,0)))).cuda()[None]


def write_video(path,frames,fps):
    path.parent.mkdir(exist_ok=True,parents=True)
    h,w = frames.shape[1:3]
    v = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not v.isOpened():
        raise RuntimeError(f'Cannot open {path} for writing')
    try:
        for f in frames:
            v.write(cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
    finally:
        v.release()
    cap = cv2.VideoCapture(str(path))
    count = 0
    while cap.grab():
        count += 1
    cap.release()
    if count != len(frames):
        raise RuntimeError(f'Wrote {count} of {len(frames)} frames')
    cv2.imwrite(str(path.with_suffix('.png')),frames[len(frames)//2,:, :,::-1])


def record(stats,name,start):
    torch.cuda.synchronize()
    stats[name] = dict(seconds=round(perf_counter()-start,3),
                       peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                       peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
    print(name,stats[name],flush=True)
    torch.cuda.reset_peak_memory_stats()
    return perf_counter()


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This implementation needs a CUDA GPU with BF16 support')
    sigmas = schedule(args)
    source = get_data(args)
    n,h,w = source['valid'].shape
    windows = (n+3)//20
    weights = ROOT/f'1.3b_{args.steps}step.safetensors'
    if not weights.is_file():
        raise FileNotFoundError(weights)
    stats = dict(gpu=torch.cuda.get_device_name(),frames=n,height=h,width=w,
                 steps=args.steps, sigmas=sigmas, options=vars(args).copy())
    print(f'{stats["gpu"]}, {w}x{h}, {n} frames, {windows} window(s), sigmas {sigmas}')
    text = get_text(args.text)
    rng = torch.Generator(device='cuda').manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    vae = load_vae(args.tile)
    start = record(stats,'load_vae',start)
    geo = encode(vae,source['warp'])
    masks = pack_masks(source['valid'],source['motion'],args.mask_layout,args.swap_masks)
    masks = torch.from_numpy(masks).to('cuda',DTYPE)
    refs, cameras = [], []
    for i in range(windows):
        indices = [max(0,20*i-3),20*i+16]
        refs.append(torch.cat([encode(vae,source['rgb'][j:j+1]) for j in indices],2))
        r = window_rays(source,i*5,indices,args.direction_first)
        cameras.append(torch.from_numpy(r).to('cuda',DTYPE))
    if args.history=='noise':
        hist = torch.randn((1,16,3,h//8,w//8),device='cuda',generator=rng)
    else:
        first = refs[0][:,:,:1] if args.history=='source' else geo[:,:,:1]
        hist = first.repeat(1,1,3,1,1)
    vae.cpu()
    torch.cuda.empty_cache()
    start = record(stats,'encode',start)
    model = Renderer.load(weights)
    start = record(stats,'load_dit',start)
    chunks = []
    for i in range(windows):
        sl = slice(i*5,i*5+5)
        z = torch.randn(geo[:,:,sl].shape,device='cuda',generator=rng)
        z = model.sample(hist,z,geo[:,:,sl],masks[:,:,sl],refs[i],text,cameras[i],
                         sigmas,args.camera,args.clean_context)
        chunks.append(z)
        hist = z[:,:,-3:]
        start = record(stats,f'denoise_{i}',start)
    del model
    torch.cuda.empty_cache()
    out = decode(vae.cuda(),torch.cat(chunks,2))
    record(stats,'decode',start)
    if out.shape != (n,h,w,3):
        raise RuntimeError(f'Unexpected decoded shape {out.shape}')
    path = args.out or ROOT/f'output/test_{args.steps}step.mp4'
    write_video(path,out,args.fps)
    # Only a sanity metric on the static identity test, not an NVS benchmark.
    if not args.scene and not args.yaw and not args.video:
        stats['static_rgb_mae_255'] = round(float(np.abs(out.astype(np.float32)-source['rgb']).mean()),3)
    if args.yaw and not args.scene:
        write_video(path.with_name(path.stem+'_warp.mp4'),source['warp'],args.fps)
    path.with_suffix('.json').write_text(json.dumps(stats,indent=2,default=str))
    print(f'Wrote {path}',flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--scene',type=Path,help='prepared NPZ from geometry.py')
    mode.add_argument('--image',type=Path,default=ROOT/'sample.jpg',help='static diagnostic only')
    mode.add_argument('--video',type=Path,help='diagnostic, first 20*windows-3 frames, assumes fixed camera center')
    p.add_argument('--hfov',type=float,help='horizontal field of view in degrees for image/video')
    p.add_argument('--steps',type=int,choices=[2,4],default=2)
    p.add_argument('--out',type=Path)
    p.add_argument('--text',type=Path,default=ROOT/'assets/empty_umt5.npy')
    p.add_argument('--fps',type=float,default=10)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--height',type=int,default=192)
    p.add_argument('--width',type=int,default=336)
    p.add_argument('--windows',type=int,default=1,help='number of windows for static diagnostic')
    p.add_argument('--yaw',type=float,default=0,help='image/video diagnostic, total horizontal rotation in degrees')
    p.add_argument('--shift',type=float,default=3.)
    p.add_argument('--sigmas',help='override e.g. 1,0.75,0')
    p.add_argument('--tile',action='store_true',help='VAE spatial tiling')
    p.add_argument('--camera',choices=['pre','post','add','off'],default='post')
    p.add_argument('--direction-first',action='store_true')
    p.add_argument('--mask-layout',choices=['ct','tc'],default='ct')
    p.add_argument('--swap-masks',action='store_true')
    p.add_argument('--history',choices=['noise','source','warp'],default='noise')
    p.add_argument('--clean-context',action='store_true')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
