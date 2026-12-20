"""Cache the frozen prefix from individual causal observations, never from V15 text or image features."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from rvr.core.short_window import encode
from rvr.core.stream_render import Session
from rvr.core.student import metadata, prepare
from rvr.core.tiny_wan import TinyVideo
from rvr.training.train_student import Tail, capture
from rvr.training.v16_pairs import aligned_noise, clips, CACHE, V14, TINY

FEATURES=Path('tmp/v16/features')


@torch.no_grad()
def extract(session,src,index,noise,history):
    # TAEW reference() encodes each frame in isolation. The decoder is not involved here.
    codec=TinyVideo(session.tiny)
    hidden=[]
    ffns=[]
    for j in range(5):
        cond=encode(codec,src,index*5+j,noise[:,:,j:j+1].contiguous(),session.text,True)
        h,ff,_=capture(session.net,cond,history,'thin')
        hidden.append(h)
        ffns.append(ff)
    return {'h':torch.cat(hidden).cpu(),'ff':torch.cat(ffns).cpu()}


def run(a):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(1729)
    cfg=metadata(a.adapter)
    if cfg['version']!='v14-still':
        raise ValueError('Expected current-only geometry from V14-still')
    session=Session(2,a.tiny,True)
    session.net.requires_grad_(False)
    session.tiny.requires_grad_(False)
    prepare(session.net,cfg)
    values=load_file(str(a.adapter),device='cuda')
    tail=Tail(session.net,len(values['a']))
    tail.load_state_dict({**tail.state_dict(),**values},strict=True)
    a.out.mkdir(parents=True,exist_ok=True)
    state={k:t.detach().cpu().contiguous() for k,t in tail.state_dict().items()}
    init=a.out/'initial.safetensors'
    if init.exists():
        prev=load_file(str(init))
        if set(prev)!=set(state) or any(not torch.equal(prev[k],t) for k,t in state.items()):
            raise ValueError('Incompatible initial adapter')
    else:save_file(state,init)
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    count=0
    for label,_,seed,n in clips('train'):
        folder=a.cache/'train'/label
        meta=json.loads((folder/'complete.json').read_text())
        if (meta['seed'],meta['split'],meta['windows'],meta['label'])!=(seed,'train',n,label):
            raise ValueError('Teacher scene mismatch')
        with np.load(folder/'inputs.npz') as data:
            src=dict(data)
        z,history=aligned_noise(seed)
        for index in range(n):
            dest=a.out/f'{label}-{index:02d}.safetensors'
            count+=1
            if dest.exists():continue
            sample=extract(session,src,index,z.cuda(),history.cuda())
            sample['noise']=z
            save_file(sample,dest,metadata={'label':label,'window':str(index),'seed':str(seed)})
        print('features',label,count,round(perf_counter()-start,2),flush=True)
    info=dict(training_windows=count,observations=5*count,seconds=perf_counter()-start,
              peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (a.out/'features.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--out',type=Path,default=FEATURES)
    p.add_argument('--adapter',type=Path,default=V14)
    p.add_argument('--tiny',type=Path,default=TINY)
    run(p.parse_args())
