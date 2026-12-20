"""Tokyo and independent upstream replay probes for the V15 quality profile."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from rvr.official.japan_official import cases,save
from rvr.official.japan_variants import ADAPTERS
from rvr.official.official_v12 import load_case,resize
from rvr.core.student import install
from rvr.official.v15 import load_aligned,scene_data,render,compare
from rvr.official.v15_prompt import CACHE


def run(a):
    pipe,prompt=load_aligned(a.official,a.cache,empty=a.empty)
    if a.examples:
        for case in ('argoverse2/353','nuscenes/000','pandaset/001'):
            d=load_case(a.official/'realityview/examples'/case,29)
            for name,size in [('native',None),('small',(320,192))]:
                if name=='native' and case!='pandaset/001':continue
                data=resize(d,size)
                y,stats=render(pipe,prompt,data,0,verify=size is None)
                save(a.out/'examples',case.replace('/','-'),name,y,stats)
        return
    adapter=a.adapter
    if adapter!='base':
        install(pipe.dit,Path('output')/(ADAPTERS[adapter]+'.safetensors'),weights_only=True)
    for tag,seed in cases(a.sites):
        if a.chase and tag.endswith('-front'):continue
        d,raw=scene_data(a.data/tag/'scene.npz')
        for arm in a.arms:
            name=('empty' if a.empty else 'fixed')+'_'+adapter+'_'+arm
            x,stats=render(pipe,prompt,d,seed,steps=1 if arm=='one' else 2,
                           refs=raw if arm=='refs' else None,verify=a.verify)
            if a.previous and arm!='one' and adapter=='base' and a.empty:
                previous='refs' if arm=='refs' else 'official2'
                oracle=np.load(a.previous/tag/(previous+'.npy'))
                stats.update(compare(x,oracle))
            stats['weights']=adapter
            save(a.out,tag,name,x,stats)
            if stats.get('different_values'):raise RuntimeError(f'Upstream replay mismatch {stats}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',required=True,type=Path)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/scenes'))
    p.add_argument('--out',type=Path,default=Path('output/v15'))
    p.add_argument('--previous',type=Path)
    p.add_argument('--sites',nargs='+',default=['15367','1341','2144'])
    p.add_argument('--chase',action='store_true')
    p.add_argument('--empty',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--examples',action='store_true')
    p.add_argument('--adapter',choices=['base','v10','dmd'],default='base')
    p.add_argument('--arms',nargs='+',choices=['one','two','refs'],default=['two','one'])
    args=p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    run(args)
