"""Evaluate V12 from raw RGB before compression. See V12.md for the scene matrix."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers,static_pairs,flow_l1
from rvr.core.stream_render import resize_scene


def load_scene(root,name):
    with np.load(root/name/'scene.npz') as f:
        return resize_scene({k:f[k] for k in f if k!='target_depth'},(320,192))


def static_check(root,outputs,keys):
    reference=load_scene(root,keys[0])
    common=reference['valid']&~reference['motion']
    for key in keys[1:]:
        scene=load_scene(root,key)
        if not all(np.array_equal(reference[k],scene[k]) for k in ('rgb','K','c2w','target_K','target_c2w')):
            raise ValueError('Geometry comparisons require a locked camera and source')
        common&=scene['valid']&~scene['motion']
    arms={k:np.load(outputs/(k+'.npy')) for k in keys}
    errs={k:[] for k in keys}
    for i,(xy,ok) in enumerate(static_pairs(reference['warp'],common)):
        for k,video in arms.items():
            errs[k].append(flow_l1(video[i],video[i+1],xy,ok))
    rows={}
    for k,err in errs.items():
        frames=arms[k]
        if len(frames)!=len(common):raise ValueError(k)
        boundary=np.arange(len(err))%20==16
        cfg=json.loads((root/k/'stats.json').read_text())
        rows[k]=dict(coverage=cfg['coverage'],common_static=float(common.mean()),
                     proxy_flow_median=float(np.nanmedian(err)),
                     boundary=float(np.mean(np.array(err)[boundary])),
                     input=cfg.get('v12',{}))
    return rows


def aggregate(rows):
    return {metric:float(np.mean([r[metric] for r in rows if r[metric] is not None]))
            for metric in rows[0] if all(r[metric] is not None for r in rows)}


def compare(a):
    cv2.setNumThreads(2)
    lp=Scorers(None,a.lpips).lp
    result={}
    for tag in ('front','shift'):
        scenes={}
        for name in ('4651','1987'):
            key=f'jp{name}-{tag}'
            gt=np.load(a.scenes/key/'reference.npy')
            scores={}
            for label,suffix in [('old','-old'),('no_ref','-base'),('hybrid','')]:
                raw=np.load(a.output/(key+suffix+'.npy'))
                scores[label]=score(raw,gt,lp)
            scenes[key]=scores
        result[tag]=scenes
        result[tag+'_mean']={arm:aggregate([r[arm] for r in scenes.values()])
                             for arm in ['old','no_ref','hybrid']}
        print(tag,result[tag+'_mean'],flush=True)
    if a.japan_only:
        (a.output/'tokyo-metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        return
    controls={}
    for key in ['jp1341-front','jp15367-front','jp2144-front']:
        gt=np.load(a.cross/key/'reference.npy')
        e=np.load(a.previous/(key+'-hybrid.npy'))
        d=np.load(a.output/(key+'-dmd.npy'))
        controls[key]=dict(euler=score(e,gt,lp),dmd=score(d,gt,lp),
                           deviation=float(abs(e.astype('f')-d).mean()))
    result['sampling']=controls
    result['sampling_mean']={arm:aggregate([r[arm] for r in controls.values()])
                             for arm in ['euler','dmd']}
    sets=[['local-ego','local-full','local-all','local-moge','local-proxy'],
          ['passing-ego','passing-full'],['dawn-baseline','dawn-all']]
    result['geometry']={}
    for keys in sets:
        row=static_check(a.scenes,a.output,keys)
        result['geometry'].update(row)
        print({k:round(v['proxy_flow_median'],4) for k,v in row.items()},flush=True)
    keys=['local-'+k for k in ('baseline','filter','gaps','gains','clean')]
    result['individual']=static_check(a.scenes,a.output,keys)
    result['sampler_test']=json.loads((a.output/'sampler.json').read_text())
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',type=Path,default=Path('tmp/v12/scenes'))
    p.add_argument('--cross',type=Path,default=Path('tmp/cross/scenes'))
    p.add_argument('--previous',type=Path,default=Path('output/v12'))
    p.add_argument('--output',type=Path,default=Path('output/v12/next'))
    p.add_argument('--lpips',action='store_true')
    p.add_argument('--japan-only',action='store_true',help='Score new Tokyo routes without the private clips or older sampler runs')
    compare(p.parse_args())
