"""Temporal screen-space diagnostics on the saved V14 causal replay, not ego pose error."""
import argparse,json
from pathlib import Path

import cv2
import numpy as np


def flow(a,b,p):
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(15,15),maxLevel=2)
    back,yes,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(15,15),maxLevel=2)
    h,w=a.shape
    safe=((ok[:,0]>0)&(yes[:,0]>0)&(np.linalg.norm(p-back,axis=1)<1.)
          &(q[:,0]>=6)&(q[:,0]<w-6)&(q[:,1]>=6)&(q[:,1]<h-6))
    return q,safe


def pair(scene,out,t):
    def gray(x):return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)
    a,b,c,d=map(gray,[scene[t],scene[t+1],out[t],out[t+1]])
    h,w=a.shape
    masks=[cv2.erode(np.uint8(im>4),np.ones((11,11),'uint8')) for im in (a,b)]
    for m in masks:
        m[int(.55*h):,int(.32*w):int(.68*w)]=0
    p=cv2.goodFeaturesToTrack(a,300,.01,6,mask=masks[0])
    if p is None:return 0,[]
    p=p[:,0,:]
    q,valid=flow(a,b,p)
    src,aligned=flow(a,c,p)
    dst,stable=flow(c,d,src)
    x,y=np.rint(q).astype(int).T
    keep=(valid&aligned&stable&(np.linalg.norm(p-src,axis=1)<=4.)&
          (masks[1][np.clip(y,0,h-1),np.clip(x,0,w-1)]>0))
    err=np.linalg.norm((q-p)-(dst-src),axis=1)
    return len(p),err[keep].tolist()


def audit(scene,out,ts):
    if not (scene.shape==out.shape and len(ts)==len(out) and np.all(np.diff(ts)>0)):
        raise ValueError('Mismatched causal observations')
    groups=[(0.,20.),(20.,40.),(40.,float(ts[-1])+1e-4)]
    result=[]
    for lo,hi in groups:
        total=skipped=pairs=0
        errors=[]
        for i,dt in enumerate(np.diff(ts)):
            if not lo<=ts[i]<hi:continue
            if dt>.6:
                skipped+=1
                continue
            n,vals=pair(scene,out,i)
            total+=n
            pairs+=1
            errors.extend(vals)
        if not errors:raise ValueError('No common observable tracks')
        result.append(dict(start=lo,end=round(hi,2),pairs=pairs,excluded_gaps=skipped,
                           corners=total,matched=len(errors),median_px=float(np.median(errors)),
                           p90_px=float(np.percentile(errors,90))))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src',type=Path,default=Path('output/v14/paced'))
    p.add_argument('--out',type=Path,default=Path('tmp/base15/motion.json'))
    a=p.parse_args()
    cv2.setNumThreads(1)
    ts=np.array([r['due'] for r in json.loads((a.src/'trace.json').read_text())])
    values=audit(np.load(a.src/'projection.npy'),np.load(a.src/'current.npy'),ts)
    print(values)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(values,indent=2,allow_nan=False))
