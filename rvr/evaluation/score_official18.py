"""Report full-window throughput separately from aligned current-frame evaluation."""
import json
import hashlib
from pathlib import Path
import numpy as np
import cv2
import torch

from rvr.experiments.compare_official18 import CASES,ROOT,case,conditions
from rvr.evaluation.v18_eval import array_eval,counts_by_frame
from rvr.evaluation.v16_objects import detections,SHA
from rvr.evaluation.eval_drive import Scorers


def read(p):return json.loads(p.read_text())


def pair(folder,arm):
    a=np.load(folder/(arm+'.npy'))
    if arm in ('base','native'):a=a[::4]
    return a


def masked_mae(pred,target,mask):
    if mask.dtype!=bool or mask.shape!=pred.shape[:3] or pred.shape!=target.shape:
        raise ValueError('Incompatible mask or target')
    if not mask.any():return None
    return float(np.abs(pred.astype('f')[mask]-target[mask]).mean())


def speed(folder,k):
    r=read(folder/(k+'.json'))
    return {key:r[key] for key in ('seconds','first','seed','peak_mib','prior_max','archived') if key in r}


@torch.inference_mode()
def run(gated=False):
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    lp=Scorers(None,True).lp
    weights=Path('tmp/base15/maskrcnn.pth')
    with weights.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unexpected detector')
    net=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=384,max_size=672)
    net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    net.cuda().eval()
    result={}
    for name in CASES:
        folder=ROOT/name
        source,seed=case(name)
        d,_=conditions(source)
        a=pair(folder,'base')
        valid=d['valid'][::4]
        motion=d['motion'][::4]
        front=name.endswith('front')
        ref=np.load(Path('tmp/cross/scenes')/name/'reference.npy')[::4] if front else a
        real=detections(net,ref) if front else None
        r=dict(seed=seed,frames=len(d['warp']),current=len(a),coverage=float(valid.mean()),
               reference='real' if front else 'official',timing={},quality={})
        for k in ['base','hybrid','native']:
            if k=='native' and not (folder/'native.npy').exists():continue
            m=speed(folder,k)
            if m['seed']!=seed:raise ValueError('Seed mismatch')
            r['timing'][k]=m
        for k in (('gated',) if gated else ('base','hybrid','single')):
            if k=='base' and not front:continue
            x=pair(folder,k)
            row=array_eval(x,ref,motion,lp)
            for area,mask in [('observed',valid),('missing',~valid),('moving',motion&valid)]:
                row[area]=masked_mae(x,ref,mask)
            if front:row['objects']=counts_by_frame(real,detections(net,x))
            r['quality'][k]=row
        result[name]=r
        print(name,[(k,round(s['lpips'],4)) for k,s in r['quality'].items()],flush=True)
    if gated:
        path=Path('benchmarks/gated19.json')
        data=read(path)
        data['quality']={k:v['quality']['gated'] for k,v in result.items()}
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        return
    times=[t for name in CASES for t in read(ROOT/name/'decode.json')[1:]]
    stages=[s for name in CASES for s in read(ROOT/name/'hybrid.json')['stages'][1:]]
    def pct(xs):return np.percentile(xs,[50,95]).tolist()
    perf={k:pct([1000*t[k] for t in times]) for k in ('core','single','dual')}
    for k in ('single','dual'):
        perf[k+'_sum']=pct([1000*(t['core']+t[k]) for t in times])
    out=dict(scenes=result,decode_ms=perf,paired_calls=len(times),
             v18_ms={k:pct([s[k] for s in stages]) for k in stages[0]})
    Path('benchmarks/official18.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(perf)


if __name__=='__main__':
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--gated',action='store_true')
    run(parser.parse_args().gated)
