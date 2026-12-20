"""Paired, free-running V8 / V9 / V10 benchmarks on held-out scenes."""
import argparse
import gc
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from rvr.training.fit_endpoint import check_pairs,install_head
from rvr.data.nuscenes_mini import VALID
from rvr.core.stream_render import Session
from rvr.core.student import attach,metadata


def read_frames(path,n):
    cap=cv2.VideoCapture(str(path))
    frames=[]
    try:
        for _ in range(n):
            ok,img=cap.read()
            if not ok:raise ValueError(f'Incomplete video: {path}')
            frames.append(img)
        if cap.grab():raise ValueError('Too many frames')
    finally:cap.release()
    return np.stack(frames)


@torch.no_grad()
def measure(student,teacher,n,lp):
    predicted=read_frames(student,n).astype('f')
    reference=read_frames(teacher,n).astype('f')
    if predicted.shape!=reference.shape:raise ValueError('Unmatched dimensions')
    err=predicted-reference
    diff=np.abs(np.diff(err,axis=0)).mean(axis=(1,2,3))
    sides=err[:,:err.shape[1]//3]
    w=err.shape[2]//4
    corners=np.concatenate((sides[:,:,:w],sides[:,:,-w:]),axis=2)
    result=dict(mae=float(np.abs(err).mean()),upper_corner_mae=float(np.abs(corners).mean()),
                temporal_delta_mae=float(diff.mean()),
                boundary_delta_mae=float(diff[16::20].mean()) if n>17 else None)
    if lp is not None:
        def images(x):
            return torch.from_numpy(x[...,::-1].copy()).cuda().permute(0,3,1,2)/127.5-1
        scores=[lp(images(predicted[i:i+6]),images(reference[i:i+6])).flatten().cpu()
                for i in range(0,n,6)]
        result['lpips_squeeze']=torch.cat(scores).mean().item()
    return result


def benchmark(args):
    scenes=[]
    if args.data:
        for s in VALID:
            base=args.data/'valid'/s
            desc=json.loads((base/'info.json').read_text())
            if desc['scene']!=s or desc['split']!='valid':raise ValueError('Split mismatch')
            scenes.append((s,base/'scene.npz',base/'pairs',base/'teacher.mp4'))
    if args.public:
        scenes.append(('public',args.public/'scene.npz',args.v8.parent/'validation',
                       args.public/'scene_teacher320.mp4'))
    if not scenes:raise ValueError('Specify validation data')
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.lpips:
        from rvr.evaluation.eval_drive import Scorers
        lp=Scorers(None,True).lp
    else:lp=None
    results={}
    for arm,weights in [('v8',args.v8),('v9',args.v9),('v10',args.v10)]:
        if weights is None:continue
        if arm!='v8' and metadata(weights)['version']!=arm:raise ValueError('Wrong adapter')
        tiny=arm=='v10'
        session=Session(2,args.tiny_root if tiny else None,tiny)
        if arm=='v8':
            install_head(session.net,weights)
            session.endpoint_head=weights.name
            cfg={'variant':'baseline','codec':'wan'}
        else:cfg=attach(session,weights)
        codec=session.tiny if tiny else session.vae
        count=dict(dit=sum(t.numel() for t in session.net.parameters()),
                   codec=sum(t.numel() for t in codec.parameters()),
                   buffers=sum(t.numel() for m in (session.net,codec) for t in m.buffers()))
        for name,scene,pairs,teacher in scenes:
            n=check_pairs(pairs)
            with safe_open(str(pairs/'window_00000.safetensors'),framework='pt') as f:
                seed=int(f.metadata()['seed'])
            target=out/f'{name}-{arm}.mp4'
            latents=[]
            stats=session.render(scene,target,seed,size=(320,192),one_pass=True,variant=cfg['variant'],
                                 codec_mode=cfg['codec'],on_latent=latents.append,profile=True)
            if len(latents)!=n:raise ValueError('Length mismatch')
            mse=[(z.cpu().float()-load_file(str(pairs/f'window_{j:05d}.safetensors'))['terminal'].float())
                 .square().mean().item() for j,z in enumerate(latents)]
            quality=measure(target,teacher,stats['frames'],lp)
            result=dict(scene=name,version=arm,seed=seed,frames=stats['frames'],parameters=count,
                        seconds=stats['seconds'],fps=stats['generated_fps'],peak_mib=stats['peak_mib'],
                        ready_s=stats['chunk_ready_seconds'],latent_mse=float(np.mean(mse)),window_mse=mse,
                        stages_s={k:round(sum(v),5) for k,v in stats['stage_seconds'].items()},**quality)
            print(name,arm,'metrics',result,flush=True)
            results[name+'-'+arm]=result
            (out/'metrics.json').write_text(json.dumps(results,indent=2))
            del latents
        del session,codec
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v8',type=Path,required=True)
    p.add_argument('--v9',type=Path)
    p.add_argument('--v10',type=Path)
    p.add_argument('--tiny-root',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--public',type=Path)
    p.add_argument('--lpips',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.v10 and not args.tiny_root:p.error('V10 needs --tiny-root')
    benchmark(args)
