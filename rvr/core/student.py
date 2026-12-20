"""One-pass adapters for DriveRender. Fold LoRA into the last FFN at load time."""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

SCHEMA='dr-one-step-lora-v1'


def config(version,drop=()):
    if version=='v16':
        return dict(config('v14-still',drop),version='v16',geometry='current',
                    noise='v15_cpu_per_window',history='fixed_noise')
    if version in ('v14','v14-still'):
        return dict(config('v10',drop), version=version, window_latents=1,
                    references='previous_and_current')
    if version not in ('v9','v10','pilot'):raise ValueError('Expected v9, v10 or pilot')
    if (len(drop)!=(5 if version=='pilot' else 0) or len(set(drop))!=len(drop)
            or any(type(i)!=int or i<1 or i>=29 for i in drop)):
        raise ValueError('Unexpected layer selection')
    return dict(version=version,drop=sorted(drop),base='1.3b_2step',camera='post',
                variant='last' if version=='v9' else 'thin',
                codec='wan' if version=='v9' else 'tiny',window_latents=5)


def metadata(path):
    with safe_open(str(path),framework='pt') as f:
        data=f.metadata() or {}
    if data.get('schema')!=SCHEMA:raise ValueError('Unsupported adapter schema')
    cfg=json.loads(data['config'])
    if cfg!=config(cfg['version'],cfg['drop']):raise ValueError('Unexpected adapter configuration')
    return cfg


def write_adapter(path,cfg,tensors):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    save_file({k:v.detach().cpu().float().contiguous() for k,v in tensors.items()},
              str(path),metadata=dict(schema=SCHEMA,config=json.dumps(cfg,sort_keys=True)))


def prepare(net,cfg):
    if len(net.blocks)!=30:raise ValueError('Expected the original 30-layer model')
    net.blocks=torch.nn.ModuleList(b for i,b in enumerate(net.blocks) if i not in cfg['drop'])
    if cfg['version'] in ('v10','v14','v14-still','v16'):
        from rvr.core.fixed_condition import fold
        from infer import ROOT,get_text
        fold(net,get_text(ROOT/'assets/empty_umt5.npy'))


@torch.no_grad()
def install(net,path,*,weights_only=False):
    """Merge the readout. V15 probes keep the upstream text/time modules intact."""
    cfg=metadata(path)
    if weights_only and (cfg['drop'] or cfg['window_latents']!=5 or len(net.blocks)!=30):
        raise ValueError('Use a full-depth five-latent adapter for the upstream probe')
    if getattr(net,'student_config',None) is not None:raise ValueError('Adapter already installed')
    fc=net.blocks[-1].ffn[2]
    head=net.head.head
    tensors=load_file(str(path))
    if set(tensors)!={'a','b','weight','bias'}:raise ValueError('Incomplete adapter')
    a,b,w,z=[tensors[k] for k in ('a','b','weight','bias')]
    if (a.ndim!=2 or not 1<=a.shape[0]<=256 or a.shape[1]!=fc.in_features
            or b.shape!=(fc.out_features,a.shape[0]) or head.weight.shape!=w.shape
            or head.bias.shape!=z.shape or any(not torch.isfinite(t).all() for t in tensors.values())):
        raise ValueError('Invalid tensor in adapter')
    if not weights_only:prepare(net,cfg)
    update=b.to(fc.weight.device)@a.to(fc.weight.device)
    fc.weight.copy_(fc.weight.float()+update)
    head.weight.copy_(w)
    head.bias.copy_(z)
    net.student_config=cfg
    return cfg


def attach(session,path):
    cfg=metadata(path)
    if session.opts.steps!=2 or session.opts.camera!=cfg['camera']:
        raise ValueError('Use base two-step weights with the default camera mode')
    if cfg['codec']=='tiny' and session.tiny is None:
        raise ValueError('Pass --tiny-root pointing to the pinned TAEHV checkout')
    install(session.net,path)
    session.student=Path(path).name
    return cfg
