"""Evaluate contrast on the real held-out camera's edges; a secondary sharpness diagnostic."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np

SITES=['15367','1341','2144']
STD=Path('output/jp14/standard')
PROBE=Path('output/jp14/steps_probe')
V15=Path('output/v15')
NEW=Path('output/base15/small')


def edges(rgb):
    x=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    return cv2.Canny(x,60,150,L2gradient=True)>0


def counts(x,y):
    if x.dtype!=np.uint8 or y.shape!=x.shape or y.dtype!=x.dtype:
        raise ValueError('Expected matched RGB frames')
    def expanded(e):
        return cv2.dilate(e.astype('uint8'),np.ones((3,3),np.uint8))>0
    a,b=edges(x),edges(y)
    return np.array([(a&expanded(b)).sum(),a.sum(),(b&expanded(a)).sum(),b.sum()])


def metrics(values):
    correct,total,recovered,real=values
    p=correct/max(1,int(total))
    r=recovered/max(1,int(real))
    return dict(precision=float(p),recall=float(r),f1=float(2*p*r/max(1e-9,p+r)),density=float(total/max(1,int(real))))


def assess(extra):
    arms={a:(root,a) for root,names in [(STD,['official2','own2','refs','v9']),
        (PROBE,['v10','v10_decoder','v10_wan','v10_dense','v10_two','dmd']),
        (V15,['fixed_base_one','fixed_base_two','fixed_base_refs'])] for a in names}
    arms['lidar']=(V15/'geometry-fixed','front')
    for variant in extra:arms[variant]=(NEW/variant,'front')
    rows={}
    for arm,(root,name) in arms.items():
        total=np.zeros(4,np.int64)
        by_site={}
        for site in SITES:
            tag='jp'+site
            y=np.load(Path('tmp/cross/scenes')/(tag+'-front')/'reference.npy',mmap_mode='r')
            x=np.load(root/(tag if name=='front' else tag+'-front')/(name+'.npy'),mmap_mode='r')
            if x.shape!=y.shape or len(x)!=37:raise ValueError('Incomplete comparison')
            s=np.sum([counts(i,j) for i,j in zip(x,y)],axis=0)
            by_site[tag]=metrics(s)
            total+=s
        rows[arm]=dict(all=metrics(total),sites=by_site)
        print(arm,rows[arm]['all'],flush=True)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extra',nargs='*',default=[])
    p.add_argument('--out',type=Path,default=Path('tmp/base15/edges.json'))
    a=p.parse_args()
    cv2.setNumThreads(1)
    a.out.write_text(json.dumps(assess(a.extra),indent=2,allow_nan=False))
