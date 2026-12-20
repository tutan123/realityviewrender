"""Reliability-weighted current-frame correction for projected RGB. No label or history input."""
import cv2
import numpy as np


def mix_visible(prediction,warp,valid):
    """Equal weights only at measured pixels. Never darken holes with invalid samples."""
    if prediction.shape!=warp.shape or prediction.shape!=(*valid.shape,3) or valid.dtype!=bool:
        raise ValueError('Expected two aligned RGB arrays and boolean support')
    return np.where(valid[...,None],np.round(.5*warp+.5*prediction),prediction).astype('uint8')


def missing_surface(live,valid):
    """Feather a low-resolution background estimate into unobserved regions only."""
    h,w=valid.shape
    if not valid.any() or valid.all():return live.copy()
    size=(max(1,w//8),max(1,h//8))
    mask=cv2.resize(valid.astype('f'),size,interpolation=cv2.INTER_AREA)
    pixels=cv2.resize(live*valid[...,None].astype('f'),size,interpolation=cv2.INTER_AREA)
    estimate=np.clip(pixels/np.maximum(.001,mask[:,:,None]),0,255).astype('uint8')
    # Low-frequency fallback conveys missing coverage without extending sharp edges.
    small=cv2.inpaint(estimate,(mask<.01).astype('uint8'),2,cv2.INPAINT_NS)
    filled=cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)
    return np.where(valid[:,:,None],live,filled)


def combine(stream,fresh):
    """Preserve streaming colors. Take moderate luminance detail from the same latent decoded alone."""
    if stream.shape!=fresh.shape or stream.dtype!=np.uint8 or fresh.dtype!=np.uint8:
        raise ValueError('Need two aligned RGB decodes')
    y=lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('f')
    diff=y(fresh)-y(stream)
    detail=diff-cv2.GaussianBlur(diff,(15,15),3.)
    # Keep cache-dependent chroma. Clip enhancement to avoid fresh-decoder highlights.
    return (stream+.62*np.clip(detail,-48,48)[:,:,None]).round().clip(0,255).astype('uint8')


def hybrid(stream,fresh,warp,valid,motion):
    """Mix only dense observed surfaces. Unobserved pixels retain the dual decode."""
    return fuse_current(combine(stream,fresh),warp,valid,motion)


def fuse_current(x,warp,valid,motion):
    """Use identical observation weights with either one or two decodes."""
    support=cv2.GaussianBlur(valid.astype('f'),(9,9),1.6)
    alpha=np.clip((support-.54)/.38,0,1)*valid*.48
    # Taper moving boundaries without extending a silhouette into the background.
    m=cv2.blur(motion.astype('f'),(5,5))
    alpha*=1.-np.minimum(m,1-m)
    return np.clip(x+alpha[:,:,None]*(warp.astype('f')-x),0,255).round().astype('uint8')


def restore(prediction,warp,valid,motion,*,strength=1.):
    """Keep the diffusion reconstruction in holes. Taper at silhouettes and sparse surfaces."""
    if prediction.shape!=warp.shape or prediction.shape!=(*valid.shape,3) or valid.shape!=motion.shape:
        raise ValueError('Expect matching RGB, validity and motion')
    if valid.dtype!=bool or motion.dtype!=bool or warp.dtype!=np.uint8 or prediction.dtype!=np.uint8:
        raise ValueError('Use boolean masks and RGB uint8')
    if not 0<=strength<=1:raise ValueError('Bad correction strength')
    def smooth(x):return cv2.GaussianBlur(x,(9,9),1.65)
    # Estimate the two classes separately. No texture propagates through missing pixels.
    result=prediction.astype('f')
    weight=np.zeros(valid.shape,'f')
    for moving in [False,True]:
        supported=valid&(motion==moving)
        if not supported.any():continue
        m=supported.astype('f')
        density=smooth(m)
        local=smooth(warp*m[:,:,None])/np.maximum(.001,density[:,:,None])
        generated=smooth(prediction*m[:,:,None])/np.maximum(.001,density[:,:,None])
        confidence=np.clip((density-.50)/.42,0.,1.)*m
        # Disagreement at coarse scale often marks occlusion, color bleed or bad calibration.
        disagreement=abs(generated-local).mean(-1)
        confidence*=np.clip((90.-disagreement)/58.,0.,1.)
        # Suppress isolated point splats even on otherwise densely projected surfaces.
        near=cv2.blur(m,(3,3))
        confidence*=np.clip((near-.40)/.40,0.,1.)
        confidence*=strength
        alpha=confidence*(.85 if moving else .75)
        residual=(warp.astype('f')-local)-(prediction.astype('f')-generated)
        update=alpha[:,:,None]*np.clip(residual,-100,100)
        update+=(.43*confidence)[:,:,None]*np.clip(local-generated,-36,36)
        result+=update
        weight+=alpha
    return np.clip(result,0,255).round().astype('uint8'),weight
