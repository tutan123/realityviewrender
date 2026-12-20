"""V19: separate decoder texture confidence from observed surface confidence."""
import cv2
import numpy as np
from rvr.live.v18_detail import combine


def gated(stream,fresh,warp,valid,motion,*,texture=.35,static=.62):
    if valid.dtype!=bool or motion.dtype!=bool or stream.shape!=warp.shape or valid.shape!=motion.shape or valid.shape!=stream.shape[:2]:
        raise ValueError('Misaligned projection')
    if warp.dtype!=np.uint8 or not 0<=texture<=1 or not 0<=static<=1:raise ValueError('Invalid fusion')
    full=combine(stream,fresh)
    density=cv2.GaussianBlur(valid.astype('f'),(9,9),1.6)
    move=cv2.blur(motion.astype('f'),(5,5))
    boundary=2*np.minimum(move,1-move)
    support=np.clip((density-.54)/.38,0,1)*valid
    # A reset decoder can invent bright edges in holes and near moving silhouettes.
    detail=texture+(1-texture)*support*(1-boundary)
    x=stream+detail[...,None]*(full.astype('f')-stream)
    # Only damp outliers on sparse support. A persistent high-contrast stripe can be real.
    delta=warp.astype('f')-x
    error=np.max(np.abs(delta),axis=-1)
    outlier=np.clip((error-55)/80,0,1)
    trust=1-outlier*np.maximum(boundary,1-support)
    alpha=support*trust*(1-.8*boundary)*np.where(motion,.48,static).astype('f')
    return (x+alpha[...,None]*delta).round().clip(0,255).astype('uint8')
