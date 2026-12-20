"""Score only held-out real front views. Chase images are qualitative."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers
from rvr.official.japan_official import save
from rvr.evaluation.japan_scores import means
from rvr.official.official_v12 import resize
from rvr.official.v15 import compact,load_aligned,render,scene_data
from rvr.official.v15_prompt import CACHE


def audit(d,name,site):
    with np.load(Path('tmp/cross/scenes')/(site+'-front')/'scene.npz') as q:
        a=q['target_K']
        b=q['target_c2w'].astype('d')
    k=a[[0,1,0,1],[0,1,2,2]]
    if not np.allclose(d['intr'],k,atol=1e-4):raise ValueError(name+' calibration changed')
    if not np.allclose(d['pose'],np.linalg.inv(b[0])@b,atol=1e-4):
        raise ValueError(name+' exposure-time mismatch')


@torch.inference_mode()
def run(a):
    pipe,prompt=load_aligned(a.official,a.cache,empty=a.empty)
    lp=Scorers(None,True).lp if a.score else None
    rows={}
    for site in a.sites+a.follow_only:
        tag='jp'+site
        seed=57000+int(site)
        rows[tag]={}
        for mode in (['follow'] if site in a.follow_only else a.modes):
            folder=a.data/mode/tag
            d,_=scene_data(folder/'scene.npz')
            info=json.loads((folder/'info.json').read_text())
            if info['site']!=site or info['mode']!=mode:raise ValueError('Wrong projection')
            if not a.native:d=resize(d,(320,192)) if a.naive else compact(d)
            if not a.native and mode=='front':audit(d,mode,tag)
            x,stats=render(pipe,prompt,d,seed,verify=a.verify)
            stats['resampling']='native' if a.native else ('plain' if a.naive else 'masked')
            stats['input_coverage']=float(d['valid'].mean())
            if mode=='front' and a.score:
                truth=(np.load(folder/'reference.npy') if a.native else
                       np.load(Path('tmp/cross/scenes')/(tag+'-front')/'reference.npy'))
                stats['metrics']=score(x,truth,lp)
            stats['projection']=info
            save(a.out,tag,mode,x,stats)
            rows[tag][mode]=stats
    if a.score and 'front' in a.modes:
        avg=means([r['front']['metrics'] for r in rows.values() if 'front' in r])
        print('mean front:',avg)
        rows['mean_front']=avg
    (a.out/'summary.json').write_text(json.dumps(rows,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--data',type=Path,default=Path('tmp/geo15'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--sites',nargs='+',default=['15367','1341','2144'])
    p.add_argument('--follow-only',nargs='*',default=[],help='Extra scenes without a held-out front reference')
    p.add_argument('--modes',nargs='+',choices=['front','follow','orbit'],default=['follow','front'])
    p.add_argument('--empty',action='store_true')
    p.add_argument('--native',action='store_true')
    p.add_argument('--naive',action='store_true',help='Control with unweighted RGB downsampling')
    p.add_argument('--score',action='store_true')
    p.add_argument('--verify',action='store_true')
    opts=p.parse_args()
    if set(opts.sites)&set(opts.follow_only):p.error('Repeated site in primary and additional scenes')
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    run(opts)
