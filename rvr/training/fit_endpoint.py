"""Fit a one-step DriveRender output layer to exported two-step teacher endpoints.

The transformer and all conditions stay frozen. Accumulate only the normal
equations of a ridge regression on the residual velocity in the original head's
input space. No optimization state or backward graph for the transformer.
"""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch

from rvr.training.teacher_pairs import load_pair

SCHEMA='dr-head-v1'
TEACHER='1.3b_2step'


def pack_output(z):
    """Inverse of Renderer.sample's final 2x2 spatial unpatchify."""
    b,c,t,h,w=z.shape
    if c!=16 or h%2 or w%2:raise ValueError('Expected 16 channels and even spatial dimensions')
    return z.reshape(b,c,t,h//2,2,w//2,2).permute(0,2,3,5,4,6,1).reshape(-1,64)


class ResidualFit:
    """Centered residual regression with the prior centered on the frozen head."""
    def __init__(self,dim,outputs):
        self.xx=torch.zeros(dim+1,dim+1,dtype=torch.float64)
        self.xy=torch.zeros(dim+1,outputs,dtype=torch.float64)

    def add(self,x,y):
        if x.ndim!=2 or y.ndim!=2 or x.shape[0]!=y.shape[0] or not len(x):
            raise ValueError('Need non-empty paired feature and residual rows')
        x=x.detach().cpu().double()
        y=y.detach().cpu().double()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError('Non-finite training data')
        a=torch.cat([x,x.new_ones((len(x),1))],1)
        self.xx.addmm_(a.T,a)
        self.xy.addmm_(a.T,y)

    def solve(self,ridge):
        count=self.xx[-1,-1]
        if count<=1 or not 0<ridge<float('inf'):raise ValueError('Need examples and a positive ridge')
        mx=self.xx[-1,:-1]/count
        my=self.xy[-1]/count
        cov=self.xx[:-1,:-1]-count*torch.outer(mx,mx)
        rhs=self.xy[:-1]-count*torch.outer(mx,my)
        strength=ridge*float(cov.diagonal().mean())
        if strength<=0:raise ValueError('Degenerate features')
        cov.diagonal().add_(strength)
        delta=torch.linalg.solve(cov,rhs)
        return delta.T.float(),(my-mx@delta).float()


def check_pairs(folder):
    paths=sorted(folder.glob('window_*.safetensors'))
    if not paths:raise ValueError('No exported windows')
    for i,p in enumerate(paths):
        with safe_open(p,framework='pt') as f:
            meta=f.metadata() or {}
        expected=dict(schema='dr-endpoint-v1',teacher=TEACHER,clean='false',camera='post',
                      codec='wan',window=str(i),sigmas='1.0,0.75,0.0',history='noise_then_teacher')
        if p.name!=f'window_{i:05d}.safetensors' or any(meta.get(k)!=v for k,v in expected.items()):
            raise ValueError('Expected consecutive, unmodified two-step teacher exports')
    return len(paths)


def install_head(net,path):
    with safe_open(path,framework='pt') as f:meta=f.metadata() or {}
    if (meta.get('schema'),meta.get('base'),meta.get('camera'))!=(SCHEMA,TEACHER,'post'):
        raise ValueError('Not a two-step DriveRender endpoint head')
    data=load_file(path)
    head=net.head.head
    if (set(data)!={'weight','bias'} or any(
        data[k].shape!=v.shape or not torch.isfinite(data[k]).all() for k,v in head.state_dict().items())):
        raise ValueError('Invalid head weights')
    head.load_state_dict(data)


def predict(net,pair,history):
    return net.sample(history,pair['noise'],pair['geometry'],pair['mask'],pair['refs'],
                      pair['text'],pair['rays'],[1.,0.],'post',False)


@torch.no_grad()
def fit(net,folders,counts,ridge,out):
    head=net.head.head
    fit=ResidualFit(head.in_features,head.out_features)
    features=[]
    hook=head.register_forward_pre_hook(lambda module,args:features.append(args[0]))
    try:
        for folder,count in zip(folders,counts):
            for i in range(count):
                pair=load_pair(folder,i,'cuda')
                z=predict(net,pair,pair['history'])
                if len(features)!=1:raise RuntimeError('Expected one final readout')
                x=features.pop().reshape(-1,head.in_features)
                # At sigma 1 -> 0, z_out = noise - predicted velocity.
                residual=pack_output(z-pair['terminal'].float())
                fit.add(x,residual)
    finally:
        hook.remove()
    dw,db=fit.solve(ridge)
    weights=dict(weight=(head.weight.float().cpu()+dw).to(head.weight.dtype).contiguous(),
                 bias=(head.bias.float().cpu()+db).to(head.bias.dtype).contiguous())
    out.parent.mkdir(parents=True,exist_ok=True)
    save_file(weights,str(out),metadata=dict(schema=SCHEMA,base=TEACHER,camera='post',
              windows=str(sum(counts)),ridge=str(ridge)))
    return int(fit.xx[-1,-1])


@torch.no_grad()
def evaluate(net,folder,count):
    """Keep the teacher's geometry and refs but feed the student's own previous latents."""
    errors=[]
    hist=None
    for i in range(count):
        pair=load_pair(folder,i,'cuda')
        z=predict(net,pair,pair['history'] if hist is None else hist)
        diff=z-pair['terminal'].float()
        errors.append(dict(mse=diff.square().mean().item(),mae=diff.abs().mean().item()))
        hist=z[:,:,-3:].contiguous()
    return dict(rollout=errors,mean_mse=sum(x['mse'] for x in errors)/len(errors),
                mean_mae=sum(x['mae'] for x in errors)/len(errors))


def main():
    from infer import ROOT,Renderer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',nargs='+',type=Path,required=True)
    p.add_argument('--valid',type=Path,required=True)
    p.add_argument('--ridge',type=float,default=1.)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if len({s.resolve() for s in args.train+[args.valid]})!=1+len(args.train):
        p.error('Provide distinct training and validation folders')
    if args.out.suffix!='.safetensors' or args.out.exists() or args.out.with_suffix('.json').exists():
        p.error('Use a new .safetensors file')
    counts=[check_pairs(d) for d in args.train]
    count=check_pairs(args.valid)
    torch.set_num_threads(4)
    net=Renderer.load(ROOT/(TEACHER+'.safetensors')).requires_grad_(False)
    tokens=fit(net,args.train,counts,args.ridge,args.out)
    baseline=evaluate(net,args.valid,count)
    install_head(net,args.out)
    student=evaluate(net,args.valid,count)
    result=dict(train_windows=sum(counts),train_tokens=tokens,validation_windows=count,
                ridge=args.ridge,base=TEACHER,one_step=baseline,one_step_fitted=student)
    args.out.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=='__main__':
    main()
