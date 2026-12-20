"""Hold the author checkpoint and prompt fixed, switch one spatial condition at a time."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers
from rvr.evaluation.eval_geometry_v15 import audit
from rvr.official.japan_official import save
from rvr.official.v15 import compact,load_aligned,render,scene_data

ARMS=('stream','seg','seg_history','stream_refs','seg_history_refs')


def refs(d,src):
    _,sh,sw,_=src['rgb'].shape
    _,h,w=d['valid'].shape
    k=(np.diag([w/sw,h/sh,1.])@src['K']).astype('f')
    return dict(valid=d['valid'],K=k,c2w=src['c2w'],target_c2w=src['target_c2w'],
                rgb=np.stack([cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA) for im in src['rgb']]))


@torch.inference_mode()
def run(a):
    pipe,prompt=load_aligned(a.official)
    lp=Scorers(None,True).lp if not a.native and 'front' in a.modes else None
    for site in a.sites:
        tag='jp'+site
        seed=57000+int(site)
        for mode in a.modes:
            front=mode=='front'
            if front:
                truth=np.load(Path('tmp/cross/scenes')/(tag+'-front')/'reference.npy')
            for name in a.arms:
                arm=name.removesuffix('_refs')
                folder=a.data/arm/mode/tag
                original,raw=scene_data(folder/'scene.npz')
                d=original if a.native else compact(original)
                if front:audit(d,name,tag)
                cond=refs(d,raw) if name.endswith('_refs') else None
                if front and np.array_equal(cond['rgb'] if cond else raw['rgb'],truth):
                    raise ValueError('Reference leakage')
                del raw,original
                video,stats=render(pipe,prompt,d,seed,refs=cond)
                stats['arm']=name
                stats['projection']=json.loads((folder/'info.json').read_text())
                if stats['projection']['variant']!=arm or stats['projection']['site']!=site:
                    raise ValueError('Unexpected projection identity')
                if front:stats['metrics']=score(video,truth,lp)
                stats['coverage']=float(d['valid'].mean())
                root=a.out/('native' if a.native else 'small')
                save(root/name,tag,mode,video,stats)
                del video,d,cond


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('tmp/base15/scenes'))
    p.add_argument('--out',type=Path,default=Path('output/base15'))
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--sites',nargs='+',default=['15367','1341','2144'])
    p.add_argument('--modes',nargs='+',choices=['follow','front'],default=['follow','front'])
    p.add_argument('--native',action='store_true')
    a=p.parse_args()
    if a.native and 'front' in a.modes:p.error('Held-out scores use the matched 320x192 grid')
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    run(a)
