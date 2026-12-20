"""Compare V18 inference variants with current-only scores on the exact V16 split."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch

from rvr.evaluation.edge_check import counts,metrics
from rvr.evaluation.eval_drive import Scorers
from rvr.live.guard_v14 import guard
from rvr.experiments.paired_v16 import load
from rvr.evaluation.v16_eval import errors
from rvr.evaluation.v16_objects import detections,matches,SHA
from rvr.training.v16_pairs import CACHE,clips
from rvr.live.v18_neural import ROOT
from rvr.live.v18_detail import restore,combine,hybrid,mix_visible


def array_eval(x,y,m,lp):
    row=errors(x,y,lp,m)
    row['edge']=metrics(np.sum([counts(a,b) for a,b in zip(x,y,strict=True)],axis=0))['f1']
    return row


def counts_by_frame(boxes,pred):
    rows=[matches(r,p) for r,p in zip(boxes,pred,strict=True)]
    return {k:sum(r[k] for r in rows) for k in rows[0]}


@torch.inference_mode()
def run():
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
    path=Path('tmp/base15/maskrcnn.pth')
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unexpected detector')
    net=maskrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=384,max_size=672)
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    net.cuda().eval()
    lp=Scorers(None,True).lp
    result={}
    times=[]
    for name,*_ in clips('valid'):
        y,v,a,b=load(name)
        dest=ROOT/name
        with np.load(CACHE/'valid'/name/'inputs.npz') as d:
            warp,valid,motion=(d[k][::4] for k in ('warp','valid','motion'))
        base=dict(v14=v,endpoint=a,dmd=b)
        for arm in ('zero','same_fresh','zero_fresh'):
            base[arm]=np.load(dest/(arm+'.npy'))
        base['dual']=np.stack([combine(*row) for row in zip(a,base['same_fresh'],strict=True)])
        base['hybrid']=np.stack([hybrid(*row) for row in zip(a,base['same_fresh'],warp,valid,motion,strict=True)])
        for arm in ['dual','hybrid']:np.save(dest/(arm+'.npy'),base[arm])
        for arm in ('endpoint','zero'):
            fixed=[]
            for pred,w,m,dyn in zip(base[arm],warp,valid,motion,strict=True):
                t=perf_counter()
                x,alpha=restore(pred,w,m,dyn)
                times.append((perf_counter()-t)*1000)
                if np.any(x[~m]!=pred[~m]):raise ValueError('Hole changed')
                fixed.append(x)
            base[arm+'_detail']=np.stack(fixed)
            np.save(dest/(arm+'_detail.npy'),base[arm+'_detail'])
        base['guard']=np.stack([guard(*row)[0] for row in zip(a,warp,valid,motion,strict=True)])
        base['blend']=np.stack([mix_visible(*row) for row in zip(a,warp,valid,strict=True)])
        boxes=detections(net,y) if name.startswith('jp') else None
        rows={}
        for key,x in base.items():
            row=array_eval(x,y,motion,lp)
            if boxes is not None:
                row['boxes']=counts_by_frame(boxes,detections(net,x))
            rows[key]=row
            print(name,key,round(row['lpips'],4),round(row['mae'],2),round(row['delta'],2),round(row['edge'],3),row.get('boxes',''),flush=True)
        result[name]=rows
    stats=dict(scenes=result,detail_ms=np.percentile(times,[50,95,100]).tolist())
    Path('benchmarks/v18.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    run()
