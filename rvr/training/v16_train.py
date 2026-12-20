"""V16 matched endpoint vs endpoint+proxy-DMD. Single GPU, V15 five-latent scorer."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rvr.training.fit_endpoint import pack_output
from infer import ROOT
from rvr.official.official_v12 import load_pipe,upstream
from rvr.core.student import config,write_adapter
from rvr.training.train_dmd import direction,flow_sample,optimizer,step,surrogate
from rvr.training.train_student import Tail,unpatchify
from rvr.training.v16_features import FEATURES
from rvr.training.v16_pairs import CACHE,DIMS,clips,aligned_noise

RUN=Path('output/v16/run')
SIGMA=5/6


class CachedTail(Tail):
    """Only these four tensors are optimized. Other entries are fixed timestep modulation."""
    def __init__(self,state):
        nn.Module.__init__(self)
        if set(state)!={'weight','bias','a','b','scale','shift','gate'}:
            raise ValueError('Incomplete training head')
        for name,value in state.items():
            if name in ('weight','bias','a','b'):
                self.register_parameter(name,nn.Parameter(value.float().clone()))
            else:
                self.register_buffer(name,value.float())


def batches():
    return [(label,i,seed) for label,_,seed,n in clips('train') for i in range(n)]


def check_pair(features,pair,seed):
    if (features['noise'].shape!=DIMS or pair['terminal'].shape!=DIMS
            or features['h'].shape[0]!=1200 or features['ff'].shape[0]!=1200
            or not torch.equal(features['noise'],pair['noise'])
            or not torch.equal(features['noise'].cpu(),aligned_noise(seed)[0])):
        raise ValueError('Mismatched teacher and causal student grids or noise')


def read_batch(key,a):
    label,i,seed=key
    path=a.features/f'{label}-{i:02d}.safetensors'
    with safe_open(str(path),framework='pt') as f:
        meta=f.metadata()
    if meta!={'label':label,'window':str(i),'seed':str(seed)}:
        raise ValueError('Mismatched student features')
    features=load_file(str(path),device='cuda')
    pair=load_file(str(a.cache/'train'/label/f'{i:02d}.safetensors'),device='cuda')
    check_pair(features,pair,seed)
    return features,pair


def generate(head,x):
    # Five independently captured one-latent features. All remaining operations are token-wise.
    velocity=unpatchify(head(x['h'],x['ff']),x['noise'])
    return x['noise'].float()-velocity


@torch.no_grad()
def score(dit,kv,pair,sample,rng):
    eps=torch.randn(sample.shape,device=sample.device,generator=rng)
    noisy,target=flow_sample(sample,eps,SIGMA)
    # Use the actual V15 timestep, prompt K/V, projected condition, history and reference tokens.
    noisy=noisy.to(pair['noise'])
    t=noisy.new_tensor([1000*SIGMA])
    features=[]
    hook=dit.head.head.register_forward_pre_hook(lambda _,args:features.append(args[0]))
    try:
        velocity=dit.denoise(noisy,t,kv,pair['history'],pair['points'],pair['camera'],pair['ref'])
    finally:
        hook.remove()
    if len(features)!=1 or velocity.shape!=sample.shape:
        raise ValueError('Unexpected scorer layout')
    return noisy.float(),target,velocity.float(),features[0].flatten(0,1).float()


def update_aux(dit,kv,pair,sample,rng,aux,opt):
    _,target,v,h=score(dit,kv,pair,sample,rng)
    loss=F.mse_loss(pack_output(v)+aux(h),pack_output(target))
    step(aux,opt,loss)
    return loss.item()


@torch.no_grad()
def update_direction(dit,kv,pair,sample,rng,aux):
    # Fresh noise independent of the auxiliary training draw.
    noisy,target,v,h=score(dit,kv,pair,sample,rng)
    corrected=v+unpatchify(aux(h),v)
    real=noisy-SIGMA*v
    fake=noisy-SIGMA*corrected
    return direction(sample,real,fake),F.mse_loss(v,target).item(),F.mse_loss(corrected,target).item()


def run(a):
    upstream(a.official)
    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    rng=torch.Generator(device='cuda').manual_seed(a.seed+1)
    shuffle=random.Random(a.seed)
    keys=batches()
    info=json.loads((a.features/'features.json').read_text())
    if info['training_windows']!=len(keys):
        raise ValueError('Incomplete training set')
    a.out.mkdir(exist_ok=False,parents=True)
    dit=load_pipe(a.official,ROOT/'1.3b_2step.safetensors').dit.requires_grad_(False)
    kv=load_file(str(a.cache/'text.safetensors'),device='cuda')['kv']
    student=CachedTail(load_file(str(a.features/'initial.safetensors'),device='cuda'))
    plain=deepcopy(student)
    opt,control=optimizer(student,a.lr),optimizer(plain,a.lr)
    aux=nn.Linear(student.weight.shape[1],student.weight.shape[0],device='cuda')
    nn.init.zeros_(aux.weight)
    nn.init.zeros_(aux.bias)
    aux_opt=torch.optim.AdamW(aux.parameters(),lr=a.aux_lr)
    records=[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    warm=shuffle.sample(keys,min(len(keys),a.warmup))
    for key in warm:
        x,p=read_batch(key,a)
        update_aux(dit,kv,p,generate(student,x).detach(),rng,aux,aux_opt)
    for epoch in range(a.epochs):
        shuffle.shuffle(keys)
        for key in keys:
            x,p=read_batch(key,a)
            sample=generate(student,x)
            other=generate(plain,x)
            if not records:
                torch.testing.assert_close(sample,other,rtol=0,atol=0)
            losses=[update_aux(dit,kv,p,sample.detach(),rng,aux,aux_opt) for _ in range(a.ratio)]
            g,base,learned=update_direction(dit,kv,p,sample.detach(),rng,aux)
            endpoint=F.mse_loss(sample,p['terminal'].float())
            regression=F.mse_loss(other,p['terminal'].float())
            step(plain,control,regression)
            step(student,opt,endpoint+a.weight*surrogate(sample,g))
            records.append(dict(epoch=epoch+1,clip=key[0],window=key[1],control=regression.item(),
                                endpoint=endpoint.item(),base_flow=base,aux_flow=learned,
                                aux_fit=float(np.mean(losses)),dmd_rms=g.square().mean().sqrt().item()))
            if len(records)%5==0 or len(records)==1:
                print('trained',len(records),key[0],round(base,5),round(learned,5),
                      round(perf_counter()-start,2),flush=True)
    torch.cuda.synchronize()
    if any(t.grad is not None for t in dit.parameters()):
        raise RuntimeError('Unexpected gradients on frozen teacher')
    gap=sum((p.detach()-q.detach()).square().sum().item()
            for p,q in zip(student.parameters(),plain.parameters(),strict=True))**.5
    if not gap>0 or not all(torch.isfinite(t).all() for m in (student,plain,aux) for t in m.parameters()):
        raise FloatingPointError('Divergent training or missing DMD effect')
    result=dict(method='V15 fixed two-step with references, causal V14-still initialization, five-latent proxy DMD',
                seed=a.seed,epochs=a.epochs,train_windows=len(keys),unique_latents=len(keys)*5,
                steps_each=len(records),aux_steps=len(records)*a.ratio+len(warm),warmup=len(warm),
                sigma=SIGMA,ratio=a.ratio,weight=a.weight,lr=a.lr,aux_lr=a.aux_lr,
                student_parameters=sum(p.numel() for p in student.parameters()),
                aux_parameters=sum(p.numel() for p in aux.parameters()),adapter_distance=gap,
                device=torch.cuda.get_device_name(),seconds=perf_counter()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,records=records)
    for name,head in [('endpoint',plain),('dmd',student)]:
        write_adapter(a.out/(name+'.safetensors'),config('v16'),dict(head.named_parameters()))
    save_file({k:v.detach().cpu() for k,v in aux.named_parameters()},a.out/'aux.safetensors')
    (a.out/'train.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print({k:v for k,v in result.items() if k!='records'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--features',type=Path,default=FEATURES)
    p.add_argument('--out',type=Path,default=RUN)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--warmup',type=int,default=8)
    p.add_argument('--ratio',type=int,default=2)
    p.add_argument('--lr',type=float,default=.0002)
    p.add_argument('--aux-lr',type=float,default=.0001)
    p.add_argument('--weight',type=float,default=.25)
    args=p.parse_args()
    if (min(args.epochs,args.ratio)<1 or args.warmup<0 or min(args.lr,args.aux_lr,args.weight)<=0):
        p.error('Invalid training settings')
    run(args)
