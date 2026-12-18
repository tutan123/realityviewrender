"""Causal, confidence-weighted corrections to decoded RGB. No changes to DiT history."""
import cv2
import numpy as np


def camera(K,i):
    return K[i] if K.ndim==3 else K


def gray(rgb):
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)


def blend(a,b,alpha):
    # Use a single weight for all colour channels.
    return cv2.blendLinear(a,b,1-alpha,alpha)


def direct(d,i,raw,transform,grid):
    """Almost co-located cameras: inverse project into the live source, never a reference."""
    k=camera(d['K'],i)
    tk=camera(d['target_K'],i)
    matrix=k@transform[:3,:3]@np.linalg.inv(tk)
    rays=cv2.transform(grid,matrix)
    if 'target_depth' in d:
        z=d['target_depth'][i]
        # Use the rotation-only map where the z-buffer has no returns.
        rays+=(k@transform[:3,3])/np.maximum(z[:,:,None],1.)*(z[:,:,None]>1)
    xy=rays[:,:,:2]/np.maximum(rays[:,:,2:],1e-5)
    h,w=raw.shape[:2]
    margin=np.minimum(np.minimum(xy[:,:,0],w-1-xy[:,:,0]),np.minimum(xy[:,:,1],h-1-xy[:,:,1]))
    alpha=np.clip(margin/3,0,1)*(rays[:,:,2]>0)
    # Leave a small allowance for residual parallax and exposure differences.
    weight=1-min(.16,float(np.linalg.norm(transform[:3,3]))*.8)
    source=cv2.remap(d['rgb'][i],xy,None,cv2.INTER_LINEAR)
    return blend(raw,source,alpha*weight)


class Refiner:
    """One instance per scene. Keep one frame, reset on discontinuities."""
    def __init__(self):
        self.end=None
        self.grid=None
        self.prev=None
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def process(self,d,first,raw):
        n,h,w=raw.shape[:3]
        if not n or raw.dtype!=np.uint8 or raw.shape!=d['warp'][first:first+n].shape or first<0:
            raise ValueError('Expected a matching uint8 RGB window')
        if 'target_depth' in d and d['target_depth'].shape!=d['valid'].shape:
            raise ValueError('Expected target_depth to be on the same grid as valid')
        if self.grid is None or first!=self.end or self.grid.shape[:2]!=(h,w):
            self.prev=None
            self.grid=np.dstack((np.indices((h,w),dtype='f')[::-1].transpose(1,2,0),np.ones((h,w),'f')))
        result=[]
        for i,x in enumerate(raw,first):
            rel=np.linalg.solve(d['c2w'][i],d['target_c2w'][i]).astype('f')
            if np.linalg.norm(rel[:3,3])<.2:
                self.prev=None
                y=direct(d,i,x,rel,self.grid)
            else:
                y=self.chase(d,i,x)
            result.append(y)
        self.end=first+n
        return np.stack(result)

    def chase(self,d,i,x):
        warp=d['warp'][i]
        h,w=x.shape[:2]
        safe=np.logical_and(d['valid'][i],np.logical_not(d['motion'][i])).astype('uint8')
        if 'target_depth' in d:
            z=d['target_depth'][i]
            low=cv2.erode(z,None)
            depth_ok=(low>1)&(cv2.dilate(z,None)<1.18*low)
        safe=cv2.erode(safe,None,iterations=2)
        lum=gray(x)
        obs=gray(warp)
        # A disagreement across the neighbourhood often indicates a second
        # edge, or bad projection. Taper the weight rather than hard pasting.
        residual=cv2.blur(cv2.absdiff(x,warp),(5,5))
        err=np.maximum(np.maximum(residual[:,:,0],residual[:,:,1]),residual[:,:,2])
        trust=np.clip(1-err.astype('f')/60,0,1)*safe
        if 'target_depth' in d:
            trust*=.45+.55*depth_ok
        y=blend(x,warp,.76*trust)
        small=cv2.resize(lum,(w//2,h//2),interpolation=cv2.INTER_AREA)
        if self.prev is not None and min(small.shape)>=16:
            last,old,prior,prior_safe=self.prev
            flow=self.flow.calc(small,last,None)
            xy=self.grid[:,:,:2]+cv2.resize(flow,(w,h))*2
            prev_obs=cv2.remap(old,xy,None,cv2.INTER_LINEAR)
            consistency=cv2.blur(cv2.absdiff(prev_obs,obs),(3,3))
            support=cv2.remap(prior_safe,xy,None,cv2.INTER_LINEAR)>.999
            hist=cv2.remap(prior,xy,None,cv2.INTER_LINEAR)
            diff=cv2.absdiff(gray(hist),gray(y))
            weight=np.clip(1-consistency.astype('f')/28-diff.astype('f')/50,0,1)
            y=blend(y,hist,.32*weight*support*trust)
        self.prev=small,obs,y,safe.astype('f')
        return y
