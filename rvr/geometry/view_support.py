"""Visibility-aware distant fill and MoGe-3 geometry for the 640x480 road fixture."""
import cv2
import numpy as np
from rvr.geometry.road_motion import metric_depth

def distant_fill(image,valid,rays,frame,depth,dynamic,focal):
    """Only use rotation-only samples where the source actually saw a distant point.

    Require the whole bilinear footprint to lie on measured far background.
    Outside the camera's sensor we keep a hole in the conditioning mask.
    """
    h,w=depth.shape
    z=np.maximum(rays[...,2],1.e-6)
    x=320+focal*rays[...,0]/z
    y=240+focal*rays[...,1]/z
    visible=(rays[...,2]>0)&(x>=0)&(x<w-1)&(y>=0)&(y<h-1)
    distant=np.isfinite(depth)&(depth>120)&~dynamic
    support=cv2.remap(distant.astype('f'),x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    take=(~valid)&visible&(support>.999)
    rgb=cv2.remap(frame,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    image[take]=rgb[take]
    valid[take]=True
    return int(take.sum()),int((~visible).sum())

def load_moge(path,count):
    """Reject missing or reordered frame IDs. Missing pixels must not become near points."""
    with np.load(path,allow_pickle=False) as data:
        idx=data['indices']
        if not np.array_equal(idx[:count],np.arange(count)):
            raise ValueError('MoGe needs consecutive frames including the 18-frame pre-roll')
        z=data['depth'][:count,:440]
        if z.shape!=(count,440,640):raise ValueError('Expected 640x480 MoGe depth maps')
    return np.divide(1.,z,out=np.zeros_like(z,dtype='f'),where=np.isfinite(z)&(z>0))

def moge_geometry(inv,fallback,dyn,K):
    """Normalize depth to the same road plane as DA3, keeping VDA at masked pixels."""
    good=np.isfinite(inv)&(inv>0)
    depth=metric_depth(inv,dyn,K)
    depth[~good]=fallback[~good]
    return depth,float(good.mean())

def refine_boundaries(base,detail,measured,dynamic):
    """Transfer local depth changes near MoGe contours, not its global scale.

    Subtract a local log-scale offset on valid, static samples, reject large
    disagreements, and taper the correction above the pavement. Keep existing
    DA3 values wherever MoGe was masked or the foreground could move.
    """
    if not (base.shape==detail.shape==measured.shape==dynamic.shape):
        raise ValueError('Depth and masks must have the same shape')
    good=measured&~dynamic&np.isfinite(detail)&(detail>0)&np.isfinite(base)&(base>0)
    log_z=np.log(np.where(good,detail,1.)).astype('f')
    delta=log_z-np.log(np.where(good,base,1.)).astype('f')
    def avg(x):return cv2.GaussianBlur(x,(21,21),4.)
    support=avg(good.astype('f'))
    bias=avg(delta.clip(-.6,.6))/np.maximum(.001,support)
    kernel=np.ones((5,5),'uint8')
    high=cv2.dilate(np.where(good,log_z,-100.),kernel)
    low=cv2.erode(np.where(good,log_z,100.),kernel)
    step=np.maximum(0.,high-low)
    weight=cv2.GaussianBlur(np.clip((step-.13)/.24,0,1),(7,7),1.5)
    weight*=np.clip((support-.25)/.35,0,1)
    weight*=np.clip((318-np.arange(len(base),dtype='f')[:,None])/80,0,1)
    weight*=np.clip((.95-np.abs(delta-bias))/.45,0,1)
    weight[~good]=0
    return base*np.exp(.72*weight*np.clip(delta-bias,-.36,.36))

def locked_motion(folder,clip,video):
    """Reuse a previous experiment's camera trajectory for controlled comparisons."""
    import json
    cfg=json.loads((folder/'stats.json').read_text())
    if cfg['clip']!=clip:raise ValueError('Reference is from a different clip')
    n=len(video)
    with np.load(folder/'poses.npz') as ref:
        world=ref['world'][:n]
        pnp=ref['pnp'][:n-1]
        local=ref['local'][:n-18]
    if len(world)!=n or len(pnp)!=n-1 or len(local)!=n-18:
        raise ValueError('Reference is too short')
    with np.load(folder/'scene.npz') as source:
        reference=source['rgb'][:n-18]
        if not np.array_equal(reference,video[18:,56:424,:,::-1]):
            raise ValueError('Reference and input frames differ')
    return world,pnp,local,cfg
