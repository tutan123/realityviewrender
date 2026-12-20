"""Evaluate a frozen teacher and two one-step students using decoded RGB before compression."""
from pathlib import Path
import argparse
import gc
import json

import torch
import numpy as np
import cv2

from rvr.core.stream_render import Session
from rvr.core.student import attach
from rvr.evaluation.eval_drive import Scorers
from rvr.core.geometry import intrinsics


def align_wide(d):
    """Rotation-only baseline for near-coincident wide and normal lens cameras."""
    n,h,w,_=d['rgb'].shape
    rotation=np.linalg.inv(d['target_c2w'][:,:3,:3])@d['c2w'][:,:3,:3]
    homography=intrinsics(d['target_K'],n)@rotation@np.linalg.inv(intrinsics(d['K'],n))
    return np.stack([cv2.warpPerspective(im,M,(w,h)) for im,M in zip(d['rgb'],homography)])


@torch.no_grad()
def score(x,y,lp=None):
    if x.shape!=y.shape or len(x)<2:raise ValueError('Expected matched video')
    error=x.astype(np.float32)-y.astype(np.float32)
    width=x.shape[2]//4
    corners=error[:,:x.shape[1]//3]
    diff=abs(np.diff(error,axis=0)).mean(axis=(1,2,3))
    result=dict(mae=float(abs(error).mean()),delta=float(diff.mean()),
                corners=float(abs(np.concatenate([corners[:,:,:width],corners[:,:,-width:]],axis=2)).mean()),
                boundary=float(diff[16::20].mean()) if len(x)>17 else None)
    if lp is not None:
        def tensor(a):
            return torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(0,3,1,2).float()/127.5-1
        values=[lp(tensor(x[i:i+6]),tensor(y[i:i+6])).flatten().cpu() for i in range(0,len(x),6)]
        result['lpips']=torch.cat(values).mean().item()
    return result


def run(a):
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    results={}
    scenes=[a.data/k for k in a.scenes]
    if any(not (f/'info.json').exists() for f in scenes):raise ValueError('Missing input')
    for arm in ['teacher','v9','v10']:
        session=Session(2,a.tiny_root,True,a.compact) if arm=='v10' else Session(2)
        if arm=='v9':attach(session,a.v9)
        cfg=getattr(session.net,'student_config',dict(variant='baseline',codec='wan'))
        for folder in scenes:
            key=folder.name
            info=json.loads((folder/'info.json').read_text())
            seed=a.seed+int(info['scene'])
            if key not in results:results[key]=dict(info=info,seed=seed)
            out_file=out/(key+'-'+arm+'.mp4')
            video=[]
            stats=session.render(folder/'scene.npz',out_file,seed,profile=True,
                                 variant=cfg['variant'],codec_mode=cfg['codec'],one_pass=arm!='teacher',
                                 on_chunk=lambda start,rgb:video.append(rgb))
            rgb=np.concatenate(video)
            if len(rgb)!=info['frames']:raise ValueError('Unexpected length')
            np.save(out_file.with_suffix('.npy'),rgb)
            results[key][arm]=dict(seconds=stats['seconds'],fps=stats['generated_fps'],
                first=stats['chunk_ready_seconds'][0],mib=stats['peak_mib'],nfe=stats['nfe'],
                stages={k:round(sum(v),4) for k,v in stats['stage_seconds'].items()})
            print('rendered',arm,key,stats['generated_fps'],flush=True)
        del session
        gc.collect()
        torch.cuda.empty_cache()

    lp=Scorers(None,True).lp if a.lpips else None
    for folder in scenes:
        key=folder.name
        row=results[key]
        images={arm:np.load(out/(key+'-'+arm+'.npy')) for arm in ['teacher','v9','v10']}
        for arm in ('v9','v10'):
            row[arm]['vs_teacher']=score(images[arm],images['teacher'],lp)
        if row['info']['mode']=='front':
            ref=np.load(folder/'reference.npy')
            with np.load(folder/'scene.npz') as raw:
                images['projection']=raw['warp']
                aligned=images['rotated_wide']=align_wide(raw)
            for arm in ('v9','v10'):
                images['mix_'+arm]=np.rint(.75*aligned.astype('f')+.25*images[arm]).astype('uint8')
            np.save(out/(key+'-aligned.npy'),aligned)
            np.save(out/(key+'-blend.npy'),images['mix_v10'])
            for arm,image in images.items():
                row.setdefault(arm,{})['vs_real']=score(image,ref,lp)
    (out/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=57000)
    p.add_argument('--v9',type=Path,required=True)
    p.add_argument('--compact',type=Path,required=True)
    p.add_argument('--tiny-root',type=Path,required=True)
    p.add_argument('--lpips',action='store_true')
    run(p.parse_args())
