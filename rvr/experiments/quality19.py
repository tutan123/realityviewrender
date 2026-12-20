"""Check cached layouts reproduce every V18 frame, then reweight unsupported textures."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from rvr.experiments.compare_official18 import ROOT,CASES,case,conditions,TINY,RUN,Session,Predictor,attach,prefix
from rvr.experiments.v17_profile import measured


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    session=Session(2,TINY,True)
    attach(session,RUN/'endpoint.safetensors')
    times=[]
    checks={}
    for name in CASES:
        path,seed=case(name)
        _,data=conditions(path)
        dest=ROOT/name
        y=np.load(dest/'hybrid.npy')
        model=Predictor(session,seed)
        frames=[]
        err=0
        for i in range(len(y)):
            x=prefix(data,i)
            # Record wall and device events with actual V19 postprocessing.
            rgb,stats=measured(model,x,i,dual=True,gated=True)
            if i:times.append(stats)
            frames.append(rgb)
        # Exact V18 output check under the cached layout with the same observation prefix.
        model=Predictor(session,seed)
        for i in range(len(y)):
            x=prefix(data,i)
            rgb,_=measured(model,x,i,dual=True)
            err=max(err,int(np.abs(y[i].astype('i')-rgb).max()))
        checks[name]=err
        if err:raise ValueError(f'V18 output changed by {err}')
        np.save(dest/'gated.npy',frames)
        print(name,len(frames),err,flush=True)
    Path('benchmarks/gated19.json').write_text(json.dumps(dict(checks=checks,n=len(times),
        ms={k:np.percentile([r[k] for r in times],[50,95,100]).tolist() for k in times[0]}),indent=2)+'\n')


if __name__=='__main__':
    run()
