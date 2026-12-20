"""Rank redundant interior layers on a training export only, on the sigma=1 pass."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from rvr.training.teacher_pairs import load_pair
from rvr.training.fit_endpoint import check_pairs,predict


def choose(scores,count):
    """Keep the input/output layers and avoid consecutive holes."""
    drop=[]
    for i in sorted(range(2,len(scores)-2),key=scores.__getitem__):
        if all(abs(k-i)>1 for k in drop):
            drop.append(i)
            if len(drop)==count:return sorted(drop)
    raise ValueError('Not enough independent candidates')


@torch.no_grad()
def importance(net,folder,n):
    rows=[]
    for i in range(n):
        inputs={}
        a=load_pair(folder,i,'cuda')
        scores={}
        def before(block,args):
            # Block updates its residual stream in place.
            inputs[block]=args[0][0,::8].float().clone()
        def after(block,args,out):
            scores[block]=1-F.cosine_similarity(inputs.pop(block),out[0,::8].float(),dim=1).mean()
        hooks=[h for b in net.blocks for h in (b.register_forward_pre_hook(before),b.register_forward_hook(after))]
        try:predict(net,a,a['history'])
        finally:
            for h in hooks:h.remove()
        rows.append(torch.stack([scores[b] for b in net.blocks]).cpu())
    return torch.stack(rows).mean(0).tolist()


if __name__=='__main__':
    from infer import ROOT,Renderer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('--windows',type=int,default=6)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    n=min(a.windows,check_pairs(a.pairs))
    net=Renderer.load(ROOT/'1.3b_2step.safetensors')
    scores=importance(net,a.pairs,n)
    result=dict(windows=n,one_minus_cosine=scores,drop=choose(scores,5))
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(result,indent=2))
    print(result)
