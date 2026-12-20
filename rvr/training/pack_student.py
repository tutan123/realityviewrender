"""Merge a V10 adapter into a compact local DiT. TAEW2.1 is still loaded separately."""
import argparse
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from rvr.core.fixed_condition import skeleton
from rvr.core.student import config,install,metadata


SCHEMA='dr-v10-fixed-empty-v1'


def load_compact(path,device='cuda'):
    with safe_open(str(path),framework='pt') as f:
        if (f.metadata() or {}).get('schema')!=SCHEMA:raise ValueError('Expected packed V10 weights')
    net=skeleton()
    tensors=load_file(str(path))
    net.load_state_dict(tensors,strict=True,assign=True)
    net.student_config=config('v10')
    return net.to(device).eval()


def pack(adapter,out):
    from infer import ROOT,Renderer
    if out.exists():raise FileExistsError(out)
    if metadata(adapter)['version']!='v10':raise ValueError('Only V10 can be packed')
    net=Renderer.load(ROOT/'1.3b_2step.safetensors')
    install(net,adapter)
    out.parent.mkdir(parents=True,exist_ok=True)
    state={k:v.cpu().contiguous() for k,v in net.state_dict().items()}
    save_file(state,str(out),metadata={'schema':SCHEMA})
    reloaded=load_compact(out,'cpu')
    for k,v in reloaded.state_dict().items():
        if not torch.equal(v,state[k]):raise ValueError(f'Changed tensor: {k}')
    print('verified',len(state),'tensors',sum(t.numel() for t in state.values()),'elements',out.stat().st_size,'bytes')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('adapter',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    pack(args.adapter,args.out)
