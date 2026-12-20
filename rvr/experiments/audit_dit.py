"""Isolate the DiT implementation from geometry, references, sampling and codec differences."""
import argparse
import gc
import json
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from rvr.core.model import DTYPE, Renderer
from rvr.official.official_v12 import ROOT, get_text, load_pipe, upstream


@torch.inference_mode()
def audit(root):
    upstream(root)
    path=ROOT/'1.3b_2step.safetensors'
    text=get_text(ROOT/'assets/empty_umt5.npy').to(DTYPE)
    rng=torch.Generator().manual_seed(42)
    def rand(*shape):
        return torch.randn(*shape,generator=rng).to('cuda',DTYPE)
    # Small grids allow both the full and target-only last block on the 3060.
    h,w=12,20
    shape=(1,16,5,h,w)
    x,p=rand(*shape),rand(*shape)
    m=(rand(1,512,5,h,w)>0).to(DTYPE)
    r=rand(1,16,2,h,w)
    hist=rand(1,16,3,h,w)
    camera=rand(1,5*h*w//4,6)
    source=rand(1,2*h*w//4,6)
    zero=source.new_zeros(1,3*h*w//4,6)
    pipe=load_pipe(root,path)
    expected={}
    for nr in (0,2):
        for sigma in (1.,5/6):
            t=x.new_tensor([sigma*1000])
            expected[nr,sigma]=pipe.dit(x,t,text,hist,None,p,m,camera,r if nr else None,
                                        source if nr else None).float()
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    model=Renderer.load(path)
    rows=[]
    for (nr,sigma),target in expected.items():
        rays=torch.cat((zero,camera,camera,source[:,:nr*h*w//4]),1)
        # The local API returns a sample after an Euler update. Recover the
        # pre-update velocity with a known step to zero, without a second call.
        z=model.sample(hist,x,p,m,r[:,:,:nr],text,rays,[sigma,0.],variant='last')
        v=(x.float()-z)/sigma
        rows.append(dict(refs=nr,sigma=sigma,cosine=float(cosine_similarity(v.flatten(),target.flatten(),dim=0)),
                         relative_l2=float((v-target).norm()/target.norm()),
                         mean_abs=float((v-target).abs().mean())))
    return dict(seed=42,latent_shape=shape,measure='velocity',cases=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('output/v12/dit.json'))
    a=p.parse_args()
    torch.set_num_threads(3)
    data=audit(a.official)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data)
