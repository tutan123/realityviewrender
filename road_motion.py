"""Metric road scale, robust visual odometry and synchronized ego poses (OpenCV axes)."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d,median_filter

def intrinsic(f,cy=240):
    return np.array([[f,0,320],[0,f,cy],[0,0,1]],np.float32)

def fit_scale(visual_steps,metres,min_pairs=10):
    """Robust conversion from reconstruction units to odometry metres on a warm-up interval."""
    v=np.asarray(visual_steps)
    d=np.asarray(metres)
    if v.shape!=d.shape:raise ValueError('Unmatched odometry')
    usable=np.isfinite(v)&np.isfinite(d)&(v>.25)&(d>.25)
    ratios=d[usable]/v[usable]
    if len(ratios)<min_pairs:raise ValueError('Insufficient warm-up parallax')
    median=np.median(ratios)
    if not .35<median<3.5 or np.median(np.abs(ratios-median))>.28*median:
        raise ValueError('Inconsistent warm-up scale')
    return float(median)

def rolling_scale(visual,metres,warmup=17,window=25):
    """Metres per scene unit for each displacement. Never fit on the step being predicted."""
    visual=np.asarray(visual,dtype=float)
    metres=np.asarray(metres,dtype=float)
    if visual.shape!=metres.shape or visual.ndim!=1 or window<10 or warmup<10:
        raise ValueError('Expected paired steps and at least 10 samples')
    scale=fit_scale(visual[:warmup],metres[:warmup])
    out=np.full(len(visual),scale)
    for i in range(warmup,len(visual)):
        v=visual[max(0,i-window):i]
        d=metres[max(0,i-window):i]
        try:
            center=fit_scale(v,d)
        except ValueError:
            out[i]=scale
            continue
        good=(v>.25)&(d>.25)&(np.abs(v*center-d)<.28*d)
        if good.sum()>=10:
            ratio=d[good].sum()/v[good].sum()
            scale+=np.clip(.25*(ratio-scale),-.02*scale,.02*scale)
        out[i]=scale
    return out

def history_poses(world,scales,anchor=18):
    """Rescale increments only. A changing scale must never multiply an absolute position."""
    if len(scales)!=len(world)-1 or np.any(np.asarray(scales)<=0) or not np.isfinite(scales).all():
        raise ValueError('Invalid translation scales')
    out=world.copy()
    deltas=np.diff(world[:,:3,3],axis=0)/np.asarray(scales)[:,None]
    out[0,:3,3]=0
    out[1:,:3,3]=np.cumsum(deltas,axis=0)
    out[:,:3,3]-=out[anchor,:3,3].copy()
    return out

def vehicle_poses(steps,heading):
    """steps[k] covers k-1 -> k. Rotation about downward Y; right turn is positive."""
    steps=np.asarray(steps,dtype=np.float64)
    heading=np.asarray(heading,dtype=np.float64)
    if steps.ndim!=1 or steps.shape!=heading.shape or not np.isfinite([steps,heading]).all():
        raise ValueError('Bad trajectory')
    out=np.tile(np.eye(4,dtype='f'),(len(steps),1,1))
    mid=.5*(heading[1:]+heading[:-1])
    out[1:,0,3]=np.cumsum(steps[1:]*np.sin(mid))
    out[1:,2,3]=np.cumsum(steps[1:]*np.cos(mid))
    out[:,0,0]=out[:,2,2]=np.cos(heading)
    out[:,0,2]=np.sin(heading)
    out[:,2,0]=-np.sin(heading)
    return out

def metric_depth(inv,objects,K,height=1.37):
    """Fix multiplicative ambiguity on nearby unobstructed pavement. Returns z, in estimated metres."""
    f=K[0,0];cy=K[1,2]
    y,x=np.mgrid[:440,:640].astype('f')
    surface=(y>cy+76)&(y<413)&(abs(x-320)<(y-cy)*.91)
    est=[]
    for i,a in enumerate(inv):
        good=surface&(~objects[i])&np.isfinite(a)&(a>0)
        est.append(np.median(a[good]/(y[good]-cy)) if good.sum()>800 else np.nan)
    good=np.flatnonzero(np.isfinite(est))
    if not len(good):raise ValueError('Need unobstructed pavement or metric depth')
    factors=np.interp(np.arange(len(inv)),good,np.asarray(est)[good])
    smooth=gaussian_filter1d(factors,1.2)
    # Preserve per-window scale adjustments, particularly for multi-view networks.
    scaled=inv/np.maximum(.000001,(.72*factors+.28*smooth).astype('f')[:,None,None])
    surface=(y>cy+18)&(abs(x-320)<3.6*(y-cy))
    for i,a in enumerate(scaled):
        road=surface&(~objects[i])&(abs(a-(y-cy))<np.maximum(6,(y-cy)*.13))
        a[road]=y[road]-cy
    return np.clip((height*f)/np.maximum(scaled,1),1,260).astype('f')

def vo_pair(a,b,depth,K,old_mask,new_mask):
    keep=(~old_mask).astype('uint8')
    keep[:35]=0;keep[417:]=0
    pts=cv2.goodFeaturesToTrack(a,1300,.004,7,mask=keep)
    bad=(np.nan,np.nan,0)
    if pts is None or len(pts)<24:return bad
    cfg=dict(winSize=(23,23),maxLevel=4)
    nxt,s1,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**cfg)
    back,s2,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**cfg)
    x,y=pts[:,0].T;u,v=nxt[:,0].T
    zz=depth[y.astype(int),x.astype(int)]
    ok=(s1[:,0]>0)&(s2[:,0]>0)&(u>=3)&(u<637)&(v>=3)&(v<430)&(zz>3)&(zz<140)
    ok&=(np.linalg.norm(back-pts,axis=-1)[:,0]<.9)
    ok&=~new_mask[v.clip(0,439).astype(int),u.clip(0,639).astype(int)]
    if ok.sum()<24:return bad
    xyz=(np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T)*zz[:,None]
    success,r,t,ids=cv2.solvePnPRansac(xyz[ok],nxt[ok,0],K,None,iterationsCount=120,
                     reprojectionError=2.1,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not success or ids is None or len(ids)<20:return bad
    R=cv2.Rodrigues(r)[0].T
    dist=(-R@t)[2,0]
    yaw=np.arctan2(R[0,2],R[2,2])
    if abs(yaw)>.06 or not .01<dist<5:return bad
    return dist,yaw,len(ids)

def estimate(video,z,K,dyn,src):
    gray=[cv2.cvtColor(f[:440],cv2.COLOR_BGR2GRAY) for f in video]
    mask=[cv2.dilate(f.astype('uint8'),np.ones((11,11),'uint8')).astype(bool) for f in dyn]
    tracks=np.array([vo_pair(gray[i-1],gray[i],z[i-1],K,mask[i-1],mask[i]) for i in range(1,len(video))])
    have_speed=src.name in ('public','express')
    have_heading=src.name=='public'
    good=np.flatnonzero(np.isfinite(tracks[:,0]))
    if len(good)<8 and not have_speed:raise ValueError('Insufficient evidence for VO')
    def clean(col):
        if not len(good):return np.zeros(len(tracks))
        filled=np.interp(np.arange(len(tracks)),good,tracks[good,col])
        return gaussian_filter1d(median_filter(filled,5),2)
    visual=clean(0)
    turn=clean(1)
    if have_speed:
        # Speed controls the metric scale. VO supplies heading and bounded short-term residuals.
        speed=np.diff(np.load(src/'travel2.npy')[:len(video)])
        w=np.minimum(1,tracks[:,2]/120)
        correction=(visual-gaussian_filter1d(visual,7)).clip(-.06,.06)
        ds=speed+.12*w*correction
        ds*=speed.sum()/ds.sum()
    else:
        ds=visual
    yaw=np.r_[0,turn].cumsum()
    if have_heading:
        compass=np.load(src/'yaw.npy')[:len(video)]
        yaw=compass+(yaw-gaussian_filter1d(yaw,4))*.30
    yaw-=yaw[18]
    steps=np.r_[0,ds]
    world=vehicle_poses(steps,yaw)
    world=np.linalg.inv(world[18])@world
    stats=dict(speed=have_speed,heading=have_heading,vo_pairs=len(good),
               pnp_median_inliers=int(np.median(tracks[:,2])),vo_step=float(np.median(visual)),
               distance_m=float(steps[19:].sum()),turn_deg=float(np.rad2deg(yaw[-1])))
    return world,stats,tracks
