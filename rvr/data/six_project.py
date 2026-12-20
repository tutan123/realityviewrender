"""DriveRender streaming geometry on Japan cameras, plus controlled segmentation and history variants."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from rvr.data.cross_scenes import Index,JP,WIDE,japan_groups
from rvr.data.japan_geometry_v15 import calibration,read_rgb,NATIVE
from rvr.data.nuscenes_mini import pose
from rvr.official.official_checkout import upstream
from rvr.data.pcd_xyz import load_xyz
from rvr.data.six_depth import sources,check,STARTS,EXTRA


def scan(db,row,path):
    """The upstream nuScenes adapter expects four floats per point."""
    xyz=load_xyz(db.path(row))
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        data=np.zeros((len(xyz),4),np.float32)
        data[:,:3]=xyz
        temp=path.with_suffix('.partial')
        data.tofile(temp)
        temp.replace(path)
    if path.stat().st_size!=len(xyz)*16:raise ValueError('Incomplete LiDAR scan')


def load_frame(db,rows,poses,path,mask_path=None):
    with np.load(path) as raw:
        check(raw,rows)
        z,conf=raw['depth'],raw['confidence']
        ok=np.isfinite(z)&(z>0)&np.isfinite(conf)&(conf>0)
        data=dict(depth=np.where(ok,z,0).astype('float16'),intrinsics=raw['intrinsics'],
                  confidence=np.where(ok,conf,0),camera_to_world=poses,
                  images=[read_rgb(db,r,(r['width'],r['height'])) for r in rows[:-1]])
    masks=np.zeros_like(ok)
    if mask_path is not None:
        for c,r in enumerate(rows[:-1]):
            with np.load(mask_path/(r['token']+'.npz')) as f:
                if f['id'].item()!=r['token']:raise ValueError('Wrong mask')
                masks[c]=np.unpackbits(f['mask'],count=masks[c].size).reshape(masks[c].shape)
    return data,masks


def prepare(db,site,mode,args):
    from realityview import render,trajectory,vehicle
    from realityview.preprocessing import exposure
    from realityview.preprocessing.cloud import build_cloud
    from realityview.streaming.reconstruction import Projector
    groups=japan_groups(db,site,STARTS[site],args.frames)
    front=mode=='front'
    # Reuse the held-out front experiment's six sources and calibration for a follow target.
    wide=mode=='follow_wide'
    if wide and site not in EXTRA:raise ValueError('Wide follow uses the extra validation trips')
    rows=[sources(g,front or wide) for g in groups]
    depth_mode='front' if wide else mode
    site_key='jp'+site
    work=args.cache/'rig'/site_key
    for i,group in enumerate(rows):
        scan(db,group[-1],work/'lidar'/f'{i:03d}.bin')
    origin=np.linalg.inv(pose(db.ego[groups[0][0]['ego_pose_token']]))
    cams=np.stack([[origin@db.sensor(r) for r in g[:-1]] for g in rows])
    lidars=np.stack([origin@db.sensor(g[-1]) for g in rows])
    rig=pose(db.cal[rows[0][0]['calibrated_sensor_token']])
    n=len(rows)
    if front:
        target=np.stack([origin@db.sensor(g[0]) for g in groups])
        ks=np.stack([calibration(db,g[0],NATIVE) for g in groups])
    else:
        mounts,ks,_=trajectory.follow(0,n)
        target=cams[:,0]@np.linalg.inv(rig)@mounts
        mesh=vehicle.layer(vehicle.load_black_car(args.asset),mounts[0],ks[0][[0,1,0,1],[0,1,2,2]])
    tags=['stream'] if not args.segment else ['seg','seg_history']
    store={tag:[] for tag in tags}
    times=[]
    scores={tag:[] for tag in tags}
    cloud_cache={}
    mask_store={}
    maps=[dict(k=calibration(db,r,NATIVE),valid=np.ones((294,504),bool),
               min_depth_confidence=.1,motion_frames=mask_store) for r in rows[0][:-1]]
    oracle=None
    if not front and not args.segment:
        cfg=dict(num_frames=n,trajectory='follow',dataset='nuscenes',vehicle=args.asset,
                 ground_m=0.,align_lidar=True,filter_flying_points=True,match_exposure=True,
                 reduce_road_cast=True,coverage_warping=False,temporal_mode='causal',history_frames=0)
        oracle=Projector(cfg,(work,rig,cams,lidars,maps))
        np.testing.assert_allclose(oracle.targets,np.linalg.inv(target[0])@target,atol=1e-5)
    for i,g in enumerate(rows):
        start=time.perf_counter()
        data,mask=load_frame(db,g,cams[i],args.cache/'depth'/depth_mode/site_key/f'{i:03d}.npz',
                             args.cache/'masks' if args.segment else None)
        mask_store[i]=mask
        cache={i:data}
        gains=exposure.estimate(cache,work,maps,cams,start=i,stop=i+1)[0]
        points,_=build_cloud(cache,work,i,maps,cams[i],lidars[i],True,'nuscenes',
                             filter_flying_points=True,gains=gains,road_frame=(rig@np.linalg.inv(cams[i,0]),0.))
        cloud_cache[i]=points
        for tag in tags:
            hist=10 if tag=='seg_history' else 0
            view,cov=render.project(cloud_cache,i,target[i],ks[i],history_frames=hist,
                                    coverage_warping=bool(hist))
            result=(view[0],view[2],view[3]) if front else render.composite(view,mesh)
            store[tag].append(result)
            scores[tag].append([cov['current_pixels'],cov['covered_pixels'],int(result[2].sum())])
        times.append(time.perf_counter()-start)
        if i==0 and oracle is not None:
            reference=oracle.project(i,data)
            for a,b in zip(result,reference,strict=True):np.testing.assert_array_equal(a,b)
            print(site_key,'identical to upstream Projector.project at t=0',flush=True)
        cloud_cache.pop(i-(10 if args.segment else 0),None)
        mask_store.pop(i)
        if i%5==0:print(site_key,mode,tags,i,round(times[-1],2),flush=True)
    # Ref frames are copied verbatim from the previous protocol, never from held-out targets.
    if site in EXTRA:
        reference=dict(rgb=np.stack([read_rgb(db,g[0],NATIVE) for g in rows]),
                       K=np.stack([calibration(db,g[0],NATIVE) for g in rows]).astype('f'),
                       c2w=cams[:,0].astype('f'))
    else:
        with np.load(args.geometry/mode/site_key/'scene.npz') as prior:
            reference={k:prior[k][:n] for k in ('rgb','K','c2w')}
            np.testing.assert_allclose(target,prior['target_c2w'][:n],atol=2e-5)
            np.testing.assert_allclose(ks,prior['target_K'][:n],atol=2e-5)
            np.testing.assert_allclose(cams[:,0],reference['c2w'],atol=2e-5)
    for tag,values in store.items():
        out=args.out/tag/mode/site_key
        out.mkdir(parents=True,exist_ok=True)
        rgb,valid,motion=map(np.stack,zip(*values))
        np.savez(out/'scene.npz',**reference,target_c2w=target.astype('f'),target_K=ks.astype('f'),
                 warp=rgb,valid=valid,motion=motion)
        current,filled,moving=np.mean(scores[tag],axis=0)/np.prod(NATIVE)
        stats=dict(site=site,mode=mode,variant=tag,frames=n,source='Pi3X + LiDAR',
                   first_frame_matches_projector=True if oracle is not None else None,
                   current=float(current),filled=float(filled),with_mesh=float(valid.mean()),
                   motion=float(moving),median_cpu_seconds_for_variants=float(np.median(times)),
                   shared_variants=tags)
        print(stats,flush=True)
        (out/'info.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--asset',type=Path,default=Path('tmp/wan15/sedan.glb'))
    p.add_argument('--geometry',type=Path,default=Path('tmp/geo15'))
    p.add_argument('--cache',type=Path,default=Path('tmp/base15'))
    p.add_argument('--out',type=Path,default=Path('tmp/base15/scenes'))
    p.add_argument('--segment',action='store_true')
    p.add_argument('--frames',type=int,choices=range(17,38),default=37)
    p.add_argument('--sites',nargs='+',default=['15367','1341','2144'],choices=STARTS)
    p.add_argument('--modes',nargs='+',default=['follow','front'],choices=['follow','front','follow_wide'])
    a=p.parse_args()
    upstream(a.official)
    cv2.setNumThreads(1)
    index=Index(a.data,'v2.X-train',(WIDE,))
    for site in a.sites:
        for mode in a.modes:prepare(index,site,mode,a)
