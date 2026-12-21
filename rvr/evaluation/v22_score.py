"""Report teacher agreement separately from held-out-camera fidelity."""
import json
from pathlib import Path
import cv2
import numpy as np
from rvr.evaluation.v21_score import measure, SITES
from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers

OUT=Path("output/v22")
KEYS=("plain","teacher","raw1","v21","v22")

def analyze(site,front,lp):
    tag=site+'-front' if front else site
    def load(key):
        a=np.load(OUT/tag/(key+'.npy'),mmap_mode='r')
        if a.shape!=(37,192,320,3):raise ValueError(tag)
        return a
    ref=np.load(Path('tmp/cross/scenes')/tag/'reference.npy') if front else load("teacher")
    result={}
    for key in KEYS:
        x=load(key)
        item=measure(x,ref)
        if front:
            item.update(score(x,ref,lp))
        else:
            item['vs_plain']=measure(x,load('plain'))
            if site=='jp1341':
                roi=np.s_[17:25,120:,210:]
                item['right']=measure(x[roi],ref[roi])
        result[key]=item
    return result

def main():
    cv2.setNumThreads(1)
    lp=Scorers(None,True).lp
    data=dict(follow={s:analyze(s,False,None) for s in SITES},
              front={s:analyze(s,True,lp) for s in SITES[1:]})
    Path('benchmarks/v22.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for tag,group in data.items():
        for key in KEYS:
            print(tag,key,{k:round(float(np.mean([x[key][k] for x in group.values()])),5)
                  for k in ('mae','edge','delta')+(('lpips','corners','boundary') if tag=='front' else ())})
if __name__=='__main__':
    main()
