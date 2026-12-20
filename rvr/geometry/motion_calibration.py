"""Offline ground-plane calibration check for road_view's resized pinhole cameras.

Metric motion, mount position and principal point are fixed. The pitch includes
road grade. This produces candidates for review, never a replacement rig file.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from rvr.geometry.road_cameras import radial_grid


@dataclass(frozen=True)
class Camera:
    focal: float
    cy: float
    yaw: float
    mount: tuple


def rig(focal):
    return {'front':Camera(focal,240,0,(0,-1.37,.7)),
            'left_pillar':Camera(342,194,-1.23,(-.91,-1.28,0)),
            'right_pillar':Camera(342,194,1.23,(.91,-1.28,0))}


def project(points,relative,cam,adjustment):
    """Backproject at road height, then predict pixels in the next frame."""
    scale,dyaw,pitch=adjustment
    f=cam.focal*(1+scale)
    yaw=cam.yaw+dyaw
    a,b=np.cos(yaw),np.sin(yaw)
    c,s=np.cos(pitch),np.sin(pitch)
    R=np.array([[a,-b*s,b*c],[0,c,s],[-b,-a*s,a*c]])
    center=[320,cam.cy]
    directions=np.column_stack((points-center,np.full(len(points),f)))@R.T
    p=cam.mount-directions*(cam.mount[1]/np.maximum(1.,directions[:,1:2]))
    q=(np.einsum('nij,nj->ni',relative[:,:3,:3],p)+relative[:,:3,3]-cam.mount)@R
    return center+f*q[:,:2]/np.maximum(.1,q[:,2:])


def features(frame,labels,cam,maps,sift):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    mask=cv2.dilate((labels>0).astype('uint8'),np.ones((17,17),np.uint8))
    if maps:
        gray=cv2.remap(gray,*maps,cv2.INTER_LINEAR)
        mask=cv2.remap(mask,*maps,cv2.INTER_NEAREST)
    y,x=np.indices(gray.shape)
    ok=(y>cam.cy+38)&(y<410)&(x>30)&(x<610)
    if cam.yaw==0:ok&=abs(x-320)<2.4*(y-cam.cy)
    return sift.detectAndCompute(gray,(ok&(mask==0)).astype('uint8'))


def matches(a,b):
    """Mutual nearest neighbors with a descriptor ratio test in each direction."""
    p,x=a
    q,y=b
    if x is None or y is None or min(len(x),len(y))<2:return []
    bf=cv2.BFMatcher()
    def good(src,dst):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(src,dst,k=2) if m.distance<.78*n.distance}
    reverse=good(y,x)
    return [(p[i].pt,q[j].pt) for i,j in good(x,y).items() if reverse.get(j)==i]


def collect(video,labels,poses,cam,maps=None):
    sift=cv2.SIFT_create(contrastThreshold=.012)
    samples=[]
    # Independent descriptors in both views. No optimization-dependent inlier mask.
    for i in range(0,len(poses)-1,2):
        rel=np.linalg.inv(poses[i+1].astype(float))@poses[i]
        if np.linalg.norm(rel[:3,3])<.25:continue
        pair=matches(*(features(video[j],labels[j],cam,maps,sift) for j in (i,i+1)))
        for u,v in pair:
            samples.append((i,u,v,rel))
    return samples


def fit(samples,cam,split):
    """Keep complete frame pairs on opposite sides of the time split."""
    groups=[[row for row in samples if (row[0]<split)==train] for train in (True,False)]
    counts=[len(g) for g in groups]
    pairs=[len(set(row[0] for row in g)) for g in groups]
    out=dict(matches=counts,frame_pairs=pairs,accepted=False)
    if counts[0]<60 or counts[1]<30 or min(pairs)<6:
        return dict(out,reason='insufficient tracks')
    train,valid=[tuple(np.asarray(x) for x in zip(*g)) for g in groups]
    def errors(params,rows):
        _,p,q,rel=rows
        return project(p,rel,cam,params)-q
    limit=np.array([.18,.10,.065])
    sol=least_squares(lambda x: errors(x,train).ravel(),np.zeros(3),bounds=(-limit,limit),
                      loss='cauchy',f_scale=2,x_scale=limit,max_nfev=90)
    value=sol.x
    def stats(params,rows):
        dist=np.linalg.norm(errors(params,rows),axis=1)
        return np.round(np.percentile(dist,[50,90]),4).tolist()
    before,after=[stats(x,valid) for x in (np.zeros(3),value)]
    # Check sensitivity in normalized parameter units on well-fit tracks.
    inliers=np.linalg.norm(errors(value,train),axis=1)<4
    jac=sol.jac[np.repeat(inliers,2)]*limit
    cond=float(np.linalg.cond(jac)) if len(jac)>=3 else np.inf
    out.update(initial_focal_px=round(cam.focal,3),candidate_focal_px=round(cam.focal*(1+value[0]),3),
               yaw_delta_deg=round(float(np.degrees(value[1])),4),
               effective_pitch_deg=round(float(np.degrees(value[2])),4),
               train_inliers=int(inliers.sum()),condition=round(cond,2) if np.isfinite(cond) else None,
               validation_p50_p90_px_before=before,validation_p50_p90_px_after=after)
    if not sol.success or np.any(np.abs(value)>.97*limit):
        return dict(out,reason='solver limit')
    if inliers.mean()<.5 or not np.isfinite(cond) or cond>100:
        return dict(out,reason='weak support or ambiguous motion')
    if after[0]>.9*before[0] or before[0]-after[0]<.25 or after[1]>before[1] or after[0]>4:
        return dict(out,reason='insufficient held-out improvement')
    return dict(out,accepted=True,reason='candidate for independent review')


def calibrate(folder,cameras=None):
    work=folder.parent
    source=work.parent.parent/'v2'/work.name
    info=json.loads((folder/'stats.json').read_text())
    if not info['speed']:raise ValueError('Requires a speed-constrained trajectory')
    with np.load(folder/'poses.npz') as p:
        world=p['world']
    results={}
    for name,cam in rig(info['focal']).items():
        if cameras and name not in cameras:continue
        if name not in info.get('cameras',[name]):continue
        if not (source/(name+'.npy')).exists():
            if cameras or name=='front':raise FileNotFoundError(name)
            continue
        video=np.load(source/(name+'.npy'),mmap_mode='r')
        labels=np.load(work/(name+'_tracks.npy'),mmap_mode='r')
        if min(len(video),len(labels))<len(world):raise ValueError('Missing synced frames')
        radial=info['radial']
        maps=radial_grid(radial['k']) if name=='front' and radial['accepted'] else None
        samples=collect(video,labels,world,cam,maps)
        results[name]=fit(samples,cam,2*(len(world)//3))
    return dict(frames=len(world),split=2*(len(world)//3),cameras=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('--cameras',nargs='+',choices=list(rig(1)))
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    cv2.setNumThreads(3)
    cv2.setRNGSeed(43)
    result=calibrate(args.scene,args.cameras)
    path=args.out or args.scene/'calibration.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(path)
