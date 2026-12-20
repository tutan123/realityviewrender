"""Train one-step LoRA + output head on frozen two-step trajectories, one GPU."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rvr.training.fit_endpoint import check_pairs,ResidualFit,pack_output
from rvr.core.student import config,prepare,write_adapter
from rvr.training.teacher_pairs import load_pair


def unpatchify(tokens,like):
    b,c,t,h,w=like.shape
    return tokens.reshape(b,t,h//2,w//2,2,2,c).permute(0,6,1,2,4,3,5).reshape_as(like)


class Tail(nn.Module):
    """Train the final FFN projection residual and readout without storing the prefix graph."""
    def __init__(self,net,rank):
        super().__init__()
        block=net.blocks[-1]
        fc=block.ffn[2]
        head=net.head.head
        self.a=nn.Parameter(torch.empty(rank,fc.in_features,device=fc.weight.device))
        self.b=nn.Parameter(torch.zeros(fc.out_features,rank,device=fc.weight.device))
        nn.init.kaiming_uniform_(self.a,a=5**.5)
        self.weight=nn.Parameter(head.weight.detach().float().clone())
        self.bias=nn.Parameter(head.bias.detach().float().clone())
        e,mod=net.time(1.,False)
        self.register_buffer('gate',(block.modulation.float()+mod)[0,5])
        shift,scale=(net.head.modulation.float()+e).chunk(2,1)
        self.register_buffer('shift',shift.flatten())
        self.register_buffer('scale',scale.flatten())

    def features(self,h):
        return F.layer_norm(h,(h.shape[-1],),eps=1e-6)*(1+self.scale)+self.shift

    def forward(self,h,ff):
        delta=F.linear(F.linear(ff.float(),self.a),self.b)
        return F.linear(self.features(h.float()+self.gate*delta),self.weight,self.bias)


@torch.no_grad()
def capture(net,p,history,variant):
    """Read the post-residual state and input to the last projection, before any adaptation."""
    ff,states=[],[]
    block=net.blocks[-1]
    hooks=[block.ffn[2].register_forward_pre_hook(lambda m,args:ff.append(args[0])),
           block.register_forward_hook(lambda m,args,y:states.append(y))]
    try:
        z=net.sample(history,p['noise'],p['geometry'],p['mask'],p['refs'],p['text'],p['rays'],
                     [1.,0.],'post',False,variant)
    finally:
        for hook in hooks:hook.remove()
    h=states[0].flatten(0,1)
    f=torch.cat(ff,dim=1).flatten(0,1)
    if len(h)!=len(f) or len(h)!=z.numel()//64:raise RuntimeError('Unexpected target layout')
    return h,f,z


@torch.no_grad()
def collect(net,tail,cfg,clips,tiny,fit=None):
    from rvr.core.stream_render import resize_scene,windows
    from rvr.core.tiny_wan import TinyVideo
    examples=[]
    for label,scene,folder,n in clips:
        hist=None
        if tiny is not None:
            encoder=TinyVideo(tiny)
            with np.load(scene) as raw:d=resize_scene(dict(raw),(320,192))
            segments=list(windows(len(d['warp']),5))
            if len(segments)!=n:raise ValueError('Mismatched source and teacher length')
        for i in range(n):
            p=load_pair(folder,i,'cuda')
            if tiny is not None:
                _,start,end=segments[i]
                p['geometry']=encoder.push(d['warp'][start:end])
                p['refs']=encoder.reference(d['rgb'][[start,end-1]])
            h,ff,z=capture(net,p,p['history'] if hist is None else hist,cfg['variant'])
            if fit is not None:
                fit.add(tail.features(h).bfloat16(),pack_output(z-p['terminal'].float()))
            else:
                # Self-generated history, with the original matched teacher endpoint as target.
                # Simulate the bfloat16 readout used by the merged model.
                z=p['noise'].float()-unpatchify(tail(h,ff).bfloat16().float(),p['noise'])
                hist=z[:,:,-3:].contiguous()
            examples.append((h.cpu(),ff.cpu(),pack_output(p['velocity']).cpu()))
        print('collected',label,n,flush=True)
    return examples


def train_epochs(tail,examples,epochs,lr):
    opt=torch.optim.AdamW([{'params':[tail.a,tail.b],'lr':lr},
                           {'params':[tail.weight,tail.bias],'lr':lr*.05}],weight_decay=.01)
    losses=[]
    for epoch in range(epochs):
        order=list(range(len(examples)))
        random.shuffle(order)
        total=0.
        for j in order:
            h,ff,target=(t.cuda() for t in examples[j])
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(tail(h,ff),target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()
        losses.append(total/len(order))
        print('epoch',epoch+1,'train_mse',losses[-1],flush=True)
    return losses


def training_set(root,tesla):
    from rvr.data.nuscenes_mini import TRAIN
    clips=[]
    if root:
        for name in TRAIN:
            base=root/'train'/name
            info=json.loads((base/'info.json').read_text())
            count=check_pairs(base/'pairs')
            if (info['scene']!=name or info['split']!='train' or info['frames']!=count*20-3):
                raise ValueError('Invalid training scene')
            clips.append((name,base/'scene.npz',base/'pairs',count))
    if tesla:
        clips.append(('public_train',tesla/'training/scene.npz',tesla/'teacher',check_pairs(tesla/'teacher')))
    if not clips:raise ValueError('Provide --data and/or --tesla with exported two-step windows')
    return clips


def run(a):
    from infer import ROOT,Renderer
    from rvr.core.tiny_wan import load_tiny
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter()
    clips=training_set(a.data,a.tesla)
    cfg=config(a.version,json.loads(a.layers.read_text())['drop'] if a.version=='pilot' else [])
    tiny=load_tiny(a.tiny_root) if cfg['codec']=='tiny' else None
    net=Renderer.load(ROOT/'1.3b_2step.safetensors').requires_grad_(False)
    prepare(net,cfg)
    tail=Tail(net,a.rank)
    fit=ResidualFit(tail.weight.shape[1],tail.weight.shape[0])
    examples=collect(net,tail,cfg,clips,tiny,fit)
    dw,db=fit.solve(a.ridge)
    with torch.no_grad():
        tail.weight.add_(dw.cuda())
        tail.bias.add_(db.cuda())
    losses=train_epochs(tail,examples,a.epochs,a.lr)
    roll=collect(net,tail,cfg,clips,tiny)
    recovery=train_epochs(tail,examples+roll,a.recovery,a.lr*.35)
    torch.cuda.synchronize()
    result=dict(config=cfg,seed=a.seed,rank=a.rank,lr=a.lr,ridge=a.ridge,train_scenes={s:n for s,_,_,n in clips},
                windows=len(examples),tokens=int(fit.xx[-1,-1]),train_mse=losses,recovery_mse=recovery,
                optimizer_steps=a.epochs*len(examples)+a.recovery*(len(examples)+len(roll)),
                trainable=sum(t.numel() for t in tail.parameters()),active_dit=sum(t.numel() for t in net.parameters()),
                lora_norm=(tail.b@tail.a).norm().item(),peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                seconds=round(time.perf_counter()-start,3))
    if not all(torch.isfinite(p).all() for p in tail.parameters()):raise FloatingPointError()
    write_adapter(a.out,cfg,dict(tail.named_parameters()))
    a.out.with_suffix('.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('version',choices=['v9','v10','pilot'])
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--data',type=Path)
    cli.add_argument('--tesla',type=Path,help='V8 training folder with teacher/ and training/scene.npz')
    cli.add_argument('--layers',type=Path)
    cli.add_argument('--tiny-root',type=Path)
    cli.add_argument('--rank',type=int,default=16)
    cli.add_argument('--ridge',type=float,default=1.)
    cli.add_argument('--epochs',type=int,default=8)
    cli.add_argument('--recovery',type=int,default=3)
    cli.add_argument('--lr',type=float,default=.0005)
    cli.add_argument('--seed',type=int,default=1729)
    args=cli.parse_args()
    if args.version=='pilot' and not args.layers:cli.error('Pilot needs --layers')
    if args.version!='v9' and not args.tiny_root:cli.error('Provide --tiny-root')
    if not (1<=args.rank<=256 and args.epochs>0 and args.recovery>0 and args.lr>0):cli.error('Invalid hyperparameters')
    run(args)
