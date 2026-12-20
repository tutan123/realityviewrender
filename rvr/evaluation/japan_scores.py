"""Paired measurements. Front scores use only camera pixels held out from inference."""
import argparse
from pathlib import Path
import json
from time import perf_counter

import cv2
import numpy as np
import torch

from rvr.evaluation.cross_eval import score, align_wide
from rvr.evaluation.eval_drive import Scorers
from rvr.live.guard_v14 import guard
from rvr.live.refine_v11 import Refiner
from rvr.official.japan_official import cases

STANDARD=['official2','official4','refs','refs_plus','own2','own4','fast2','raw1',
          'v9','v10','v10_plus','endpoint','dmd','v14']


def evaluate_chase(rgb,d,teacher,lp):
    # Relative similarity and agreement with static visible points are diagnostics.
    # Neither supplies the missing ground truth for the external camera.
    masks=[cv2.erode((a&~b).astype(np.uint8),None,iterations=2)>0
           for a,b in zip(d['valid'],d['motion'])]
    safe=np.stack(masks)
    if not safe.any():raise ValueError('No supported static pixels')
    err=cv2_mean_error(rgb,d['warp'],safe)
    s=score(rgb,teacher,lp)
    return dict(static_mae=err,to_official_mae=s['mae'],to_official_lpips=s['lpips'])


def cv2_mean_error(x,y,mask):
    total=sum(float(cv2.absdiff(a,b)[m].sum()) for a,b,m in zip(x,y,mask))
    return total/(3*float(mask.sum()))


def select(d,step):
    return {k:v[::step] for k,v in d.items() if k in ('valid','motion','warp')}


def enhanced(d,raw,front):
    refined=Refiner().process(d,0,raw)
    if front:return refined
    return np.stack([guard(x,w,a,m)[0] for x,w,a,m in
                     zip(refined,d['warp'],d['valid'],d['motion'])])


def means(rows):
    return {key:float(np.mean([r[key] for r in rows])) for key in rows[0]
            if all(r.get(key) is not None for r in rows)}


def run(a):
    lp=Scorers(None,True).lp
    all_rows={}
    for tag,seed in cases(a.sites):
        folder=a.data/tag
        front=tag.endswith('-front')
        with np.load(folder/'scene.npz') as f:d=dict(f)
        scene=a.out/tag
        truth=np.load(folder/'reference.npy') if front else np.load(scene/'official2.npy')
        n=len(truth)
        info=json.loads((folder/'info.json').read_text())
        if n!=info['frames'] or len(info['sensor_pixels'])!=6:
            raise ValueError('Need six source views and all time steps')
        rows={}
        for arm in a.arms:
            base=arm.removesuffix('_plus')
            stats=json.loads((scene/(base+'.json')).read_text())
            step=4 if arm=='v14' else 1
            video=np.load(scene/(base+'.npy'))
            if stats['seed']!=seed or video.shape!=truth[::step].shape or stats['frames']!=len(video):
                raise ValueError(f'Mismatched input {tag} {arm}')
            if arm.endswith('_plus'):
                start=perf_counter()
                video=enhanced(d,video,front)
                stats['post_seconds']=perf_counter()-start
                stats['seconds']+=stats['post_seconds']
                # Full offline enhancement is timed as a batch. No time-to-first claim.
                stats['first']=None
                np.save(scene/(arm+'.npy'),video)
            row=rows[arm]=dict(timing=stats)
            if front:
                if step==1:row['full']=score(video,truth,lp)
                row['current']=score(video[::4//step],truth[::4],lp)
            else:
                row['chase']=evaluate_chase(video,select(d,step),truth[::step],lp)
        if front:rows['rotation']=dict(full=score(align_wide(d),truth,lp))
        all_rows[tag]=dict(meta=info,arms=rows)
        print('scored',tag,flush=True)
    summary={}
    for arm in a.arms+['rotation']:
        rows=[v['arms'][arm] for v in all_rows.values() if arm in v['arms']]
        item=summary[arm]={}
        for field in ('full','current','chase'):
            subset=[r[field] for r in rows if field in r]
            if subset:item[field]=means(subset)
        if arm!='rotation':
            runs=[r['timing'] for r in rows]
            total=sum(t['seconds'] for t in runs)
            first=[t['first'] for t in runs if t['first'] is not None]
            item.update(fps=sum(t['frames'] for t in runs)/total,
                        first=float(np.median(first)) if first else None,
                        peak_mib=max(t['peak_mib'] for t in runs),seconds=total)
        print(arm,{k:item.get(k) for k in ('fps','first')},
              'LPIPS',item.get('full',{}).get('lpips'),flush=True)
    output=dict(size=[int(truth.shape[2]),int(truth.shape[1])],gpu=torch.cuda.get_device_name(),
                summary=summary,routes=all_rows)
    (a.out/'scores.json').write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/scenes'))
    p.add_argument('--out',type=Path,default=Path('output/jp14/standard'))
    p.add_argument('--sites',nargs='+',default=['1341','15367','2144'])
    p.add_argument('--arms',nargs='+',choices=STANDARD,default=STANDARD)
    cv2.setNumThreads(2)
    run(p.parse_args())
