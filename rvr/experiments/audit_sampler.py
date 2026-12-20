"""Check the released two-step scheduler on equal latents, without loading a model."""
from pathlib import Path
import argparse
import json

import torch

from rvr.official.official_v12 import upstream


def compare(seed=42):
    from driverender.diffusion.flow_match import FlowMatchScheduler
    rows=[]
    shape=(1,16,5,24,40)
    for first in (True,False):
        g=torch.Generator().manual_seed(seed)
        x=torch.randn((2 if first else 1,*shape[1:]),generator=g)[:1]
        v=torch.randn(shape,generator=g)
        for dtype in (torch.float32,torch.bfloat16):
            a,b=x.to(dtype),v.to(dtype)
            def scheduler(n,name):return FlowMatchScheduler(n,name,seed)
            def delta(n,independent=False):
                e=scheduler(n,'euler').step(b,0,a)
                d=FlowMatchScheduler(n,'dmd',seed+int(independent)).step(b,0,a)
                return float((d.float()-e.float()).abs().mean())
            check=scheduler(2,'dmd')
            fresh=torch.randn(shape,generator=check.generator)
            rows.append(dict(first=first,dtype=str(dtype),noise_equal=torch.equal(x,fresh),
                             one_step_mae=delta(1),two_step_first_mae=delta(2),
                             independent_one_step_mae=delta(1,True),
                             independent_two_step_first_mae=delta(2,True)))
    return dict(seed=seed,device='cpu',shape=shape,tests=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('output/v12/next/sampler.json'))
    args=p.parse_args()
    upstream(args.official)
    torch.set_num_threads(2)
    result=compare()
    print(result)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
