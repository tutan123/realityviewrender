"""Freeze the V15 two-step teacher with input references. Cache exact model inputs for DMD."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from safetensors.torch import save_file

from rvr.core.geometry import intrinsics
from rvr.official.official_v12 import from_scene
from rvr.evaluation.six_eval import refs
from rvr.official.v15 import compact, load_aligned, render

TRAIN_JP = ('15367', '1341', '2144')
TEST_JP = ('3525', '18277')
TRAIN_MINI = ('0061', '0553', '0655', '0757', '0796', '1077', '1094', '1100')
TEST_MINI = ('0103', '0916')
CACHE = Path('tmp/v16/pairs')
TINY = Path('tmp/bench6/taehv')
V14 = Path('output/v14/still/short.safetensors')
SIZE = (320,192)
DIMS = (1,16,5,24,40)


def clips(split):
    if split not in ('train','valid'):
        raise ValueError('Unknown split')
    for site in TRAIN_JP if split=='train' else TEST_JP:
        for view in ('front','follow') if split=='train' else ('front',):
            label=f'jp{site}-{view}'
            path=Path('tmp/base15/scenes/seg_history')/view/('jp'+site)/'scene.npz'
            yield label, path, 57000+int(site), 2
    for name in TRAIN_MINI if split=='train' else TEST_MINI:
        yield 'mini'+name, Path('tmp/v9/six')/split/name/'scene.npz', 91000+int(name), 6


def aligned_noise(seed):
    # Matches the original CPU fp32 draw and bf16 conversion in every V15 window.
    draw=torch.randn((2,*DIMS[1:]),generator=torch.Generator().manual_seed(seed),dtype=torch.float32)
    z=draw.bfloat16()
    return z[:1],z[1:2,:,:3].contiguous()


def conditions(path):
    with np.load(path,allow_pickle=False) as f:
        raw=dict(f)
    target=compact(from_scene(raw),SIZE)
    src=refs(target,raw)
    src.update(warp=target['warp'],motion=target['motion'])
    n=len(src['rgb'])
    h,w=raw['valid'].shape[1:]
    src['target_K']=(np.diag([SIZE[0]/w,SIZE[1]/h,1])@intrinsics(raw['target_K'],n)).astype('f')
    return target,src


def capture_teacher(pipe,prompt,target,src,seed,folder,train):
    """Observe, never modify, the author's first denoise call and pipeline output."""
    method=pipe.dit.denoise
    current={}
    count=0
    calls=0
    expected,_=aligned_noise(seed)

    def trace(x,t,kv,history,points,camera,ref,history_cache=None):
        nonlocal calls
        if calls==0:
            if not torch.equal(x.cpu(),expected) or t.item()!=1000 or ref is None:
                raise ValueError('Expected the V15 noise draw, first time and references')
            current['noise']=x.cpu()
            if train:
                for name,value in zip(('history','points','camera','ref'),(history,points,camera,ref)):
                    current[name]=value.detach().contiguous().cpu()
                if not (folder.parent.parent/'text.safetensors').is_file():
                    save_file({'kv':kv.cpu()},folder.parent.parent/'text.safetensors')
        elif calls!=1 or abs(t.item()-1000*5/6)>3:
            raise ValueError('Expected the second Euler evaluation')
        calls+=1
        return method(x,t,kv,history,points,camera,ref,history_cache)

    def save(module,args,y):
        nonlocal calls,count
        if calls!=2 or tuple(y.shape)!=DIMS or not torch.isfinite(y).all():
            raise ValueError('Invalid teacher output')
        current['terminal']=y.cpu().contiguous()
        save_file(current,folder/f'{count:02d}.safetensors')
        calls=0
        count+=1
        current.clear()

    hook=pipe.register_forward_hook(save)
    try:
        with patch.object(pipe.dit,'denoise',trace):
            video,stats=render(pipe,prompt,target,seed,refs=src)
    finally:
        hook.remove()
    if count*20-3!=len(video) or calls:
        raise ValueError('Only complete teacher windows are supported')
    return video,stats


@torch.inference_mode()
def run(a):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    start=perf_counter()
    pipe,prompt=load_aligned(a.official)
    for split in ['train','valid']:
        for label,path,seed,n in clips(split):
            folder=a.cache/split/label
            done=folder/'complete.json'
            if done.exists():
                meta=json.loads(done.read_text())
                if (meta['seed']!=seed or meta['prompt']!=prompt or meta['windows']!=n
                        or not all((folder/f'{i:02d}.safetensors').exists() for i in range(n))):
                    raise ValueError('Stale teacher cache')
                continue
            folder.mkdir(parents=True,exist_ok=True)
            target,src=conditions(path)
            if len(src['rgb'])!=20*n-3:
                raise ValueError('Unexpected scene length')
            video,stats=capture_teacher(pipe,prompt,target,src,seed,folder,split=='train')
            if label.startswith('jp'):
                site,mode=label.split('-')
                prior=np.load(Path('output/base15/small/seg_history_refs')/site/(mode+'.npy'))
                diff=abs(prior.astype('int16')-video)
                stats.update(v15_max=int(diff.max()),v15_mae=float(diff.mean()))
                if stats['v15_mae']>1.0:
                    raise ValueError(f'Teacher differs from V15 {stats}')
            np.savez(folder/'inputs.npz',**src)
            np.save(folder/'rgb.npy',video)
            stats.update(label=label,split=split,windows=n)
            done.write_text(json.dumps(stats,indent=2,allow_nan=False))
            print(split,label,n,round(stats['seconds'],2),stats.get('v15_mae'),flush=True)
    print('complete',round(perf_counter()-start,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=CACHE)
    run(p.parse_args())
