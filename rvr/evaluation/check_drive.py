"""Check yellow-line alignment and window jumps on the public divided-highway clip.

No target-camera ground truth. The two proxies isolate the renderer's deviation
from its input and the scale/heading drift of a visual-only dead reckoner.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from rvr.geometry.road_motion import fit_scale,rolling_scale

def yellow(im):
    # Fixed ROI in the uncomposited 640x368 BGR follow view.
    if im.shape!=(368,640,3):raise ValueError('Expected raw 640x368 frames')
    px=im[180:242:2,:330].astype('f')
    # Turning pockets move the stripe toward the left edge of the image.
    # Prefer narrow yellow paint over wide grass or a white lane divider.
    hue=np.minimum(px[:,:,2],px[:,:,1]*1.18)-px[:,:,0]
    contrast=hue-.72*cv2.GaussianBlur(hue,(45,1),10)
    score=cv2.GaussianBlur(contrast,(5,3),1.)
    a=np.arange(score.shape[1])
    peak=score.max(1)
    w=np.maximum(0,score-.5*peak[:,None])*(abs(a[None]-score.argmax(1)[:,None])<10)
    return (w@a)/np.maximum(1,w.sum(1)),peak

def offset(reference,rendered):
    x,a=yellow(reference)
    y,b=yellow(rendered)
    rows=(a>22)&(b>18)
    # Fit neither the offset nor its drift over time. Reject scattered maxima
    # within each image (grass, signs) by checking local line continuity.
    for z,score,limit in [(x,a,22),(y,b,18)]:
        ok=score>limit
        ix=np.flatnonzero(ok)
        if len(ix)<12:return np.nan
        slope=np.median(np.diff(z[ok])/np.diff(ix))
        center=z-slope*np.arange(len(z))
        rows&=abs(center-np.median(center[ok]))<4.
    return float(np.median((y-x)[rows])) if rows.sum()>=12 else np.nan

def summary(values):
    a=np.asarray(values)
    v=a[np.isfinite(a)]
    out=dict(valid=len(v),count=len(a))
    if len(v):
        out.update(signed_median=float(np.median(v)),abs_median=float(np.median(abs(v))),
                   abs_p90=float(np.percentile(abs(v),90)),abs_max=float(max(abs(v))))
    return out

def metrics(values):
    values=np.asarray(values)
    change=np.diff(values)
    boundary=np.arange(1,len(values))%20==17
    return dict(offset_px=summary(values),intervals_10s=[summary(values[i:i+100]) for i in range(0,len(values),100)],
                window_change_px=summary(change[boundary]),interior_change_px=summary(change[~boundary]),
                adjacent_change_px=summary(change))

def odometry(folder,src):
    pnp=np.load(folder/'poses.npz')['pnp']
    travel=np.load(src/'travel2.npy')
    yaw=np.load(src/'yaw.npy')
    scale=fit_scale(pnp[:17,0],np.diff(travel)[:17])
    if not np.isfinite(pnp[18:,:2]).all():
        return dict(available=False,reason='Missing PnP pairs')
    ds=np.r_[0,pnp[18:,0]*scale].cumsum()
    rolling=rolling_scale(pnp[:,0],np.diff(travel))
    corrected=np.r_[0,pnp[18:,0]*rolling[18:]].cumsum()
    angle=np.r_[0,pnp[18:,1]].cumsum()
    d=travel[18:]-travel[18]
    theta=yaw[18:]-yaw[18]
    return [dict(seconds=i/10,telemetry_m=float(d[i]),visual_minus_speed_m=float(ds[i]-d[i]),
                 rolling_minus_speed_m=float(corrected[i]-d[i]),
                 visual_minus_heading_deg=float(np.rad2deg(angle[i]-theta[i])))
            for i in sorted({*range(100,len(ds),100),len(ds)-1})]

def offsets(folder,video):
    with np.load(folder/'scene.npz') as scene:warp=scene['warp']
    cap=cv2.VideoCapture(str(video))
    values=[]
    try:
        for ref in warp:
            ok,im=cap.read()
            if not ok:raise ValueError('Missing output frame')
            values.append(offset(ref[...,::-1],im))
        if cap.grab():raise ValueError('Extra output frame')
    finally:cap.release()
    return np.asarray(values)

def evaluate(folder,video,src=None,compare=None):
    values=offsets(folder,video)
    result=metrics(values)
    result['first57']=metrics(values[:57])
    if src:result['odometry_only']=odometry(folder,src)
    if compare:
        other=offsets(compare,compare/'scene_stream.mp4')
        if len(other)!=len(values):raise ValueError('A/B test needs aligned clips')
        valid=np.isfinite(values)&np.isfinite(other)
        result['same_frames']={key:metrics(np.where(valid,arr,np.nan))
                               for key,arr in [('reference',other),('candidate',values)]}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--src',type=Path,help='Directory containing travel2.npy and yaw.npy')
    p.add_argument('--video',type=Path)
    p.add_argument('--compare',type=Path,help='Reference scene folder for paired valid-frame metrics')
    a=p.parse_args()
    stats=evaluate(a.folder,a.video or a.folder/'scene_stream.mp4',a.src,a.compare)
    print(json.dumps(stats,indent=2,allow_nan=False))
