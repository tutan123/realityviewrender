"""Audit public tensor shapes and temporal diagnostics. Never store values from model weights."""
from pathlib import Path
from math import prod
import json
import numpy as np
from rvr.experiments.audit_replay import SITES,ROOT,controls


def header(p):
    with Path(p).open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 1<n<4_000_000:raise ValueError('Unexpected header')
        data=json.loads(f.read(n))
    data.pop('__metadata__',None)
    return data


def inventory():
    weights=header('1.3b_2step.safetensors')
    adapter=header('output/v16/run/endpoint.safetensors')
    if len(weights)!=951 or {v['dtype'] for v in weights.values()}!={'BF16'}:
        raise ValueError('Use the 1.3B two-step weights')
    rows={}
    for key,item in sorted(weights.items()):
        parts=key.split('.')
        if parts[0]=='blocks':
            tag='blocks.*.'+'.'.join(parts[2:])
        else:tag=key
        if parts[0] in ('text_embedding','time_embedding','time_projection') or (
            parts[0]=='blocks' and parts[2]=='cross_attn' and parts[3] in ('k','v','o','norm_k')):
            action='fold'
        elif key=='blocks.29.ffn.2.weight':action='merge'
        elif key in ('head.head.weight','head.head.bias'):action='replace'
        else:action='keep'
        r=rows.setdefault((tag,action),dict(name=tag,shape=item['shape'],action=action,n=0,count=0))
        if r['shape']!=item['shape']:raise ValueError(key)
        r['n']+=1
        r['count']+=prod(item['shape'])
    before=sum(x['count'] for x in rows.values())
    after=sum(x['count'] for x in rows.values() if x['action']!='fold')
    if (before,after)!=(1493491264,1255395904):raise ValueError('Unexpected model')
    return dict(before=before,after=after,rows=list(rows.values()),
                adapter={k:v['shape'] for k,v in adapter.items()})


def temporal(x):
    """Frame-centered second difference; 7 samples at each of 5 phases."""
    if x.shape!=(37,192,320,3) or x.dtype!=np.uint8:raise ValueError('Need a 37-frame RGB clip')
    x=x.astype('f')
    roi=np.concatenate([x[:,144:,:80],x[:,144:,240:]],axis=2)
    delta=np.abs(np.diff(roi,n=2,axis=0)).mean((1,2,3))
    phase=np.arange(1,36)%5
    chroma=(np.ptp(roi,axis=3)>100).mean((1,2))*100
    return dict(full=float(np.abs(np.diff(x,n=2,axis=0)).mean()),corners=float(delta.mean()),
                by_phase=[float(delta[phase==j].mean()) for j in range(5)],
                saturation=[float(chroma[1:-1][phase==j].mean()) for j in range(5)])


def run():
    stats={}
    for site in SITES:
        seed,images=controls(site)
        movies=dict(official=images[0],refs=images[1],cycle=np.load(ROOT/(site+'.npy')),
                    fixed=np.load(ROOT/(site+'-fixed.npy')),shift=np.load(ROOT/(site+'-shift.npy')))
        if not np.array_equal(movies['cycle'][0],movies['fixed'][0]):
            raise ValueError('Same first draw should give identical first output')
        stats[site]={k:temporal(x) for k,x in movies.items()}
        print(site,[(k,round(v['full'],1),round(v['corners'],1)) for k,v in stats[site].items()])
    Path('benchmarks/audit.json').write_text(json.dumps(dict(model=inventory(),temporal=stats),
        indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
