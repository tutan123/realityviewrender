"""Small camera-transfer benchmark for Japan Open Driving Dataset and 51WORLD."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from rvr.data.nuscenes_mini import Index,CHANNELS,VALID,frame,history_ground,sync
from rvr.data.pcd_xyz import load_xyz

# Categories were selected by heading change and distance, never by model outputs.
JP={'15367':127,'2144':163,'1341':84}
WIDE='CAM_FRONT_WIDE'
W,H=320,192


def japan_groups(db,name,start,n):
    scene=db.scenes[name]['token']
    keys=sorted(db.keys[scene],key=lambda r:r['timestamp'])[start:start+n]
    if len(keys)!=n:raise ValueError('Not enough timestamps')
    frames=defaultdict(dict)
    for cam in (*CHANNELS,WIDE):
        for row in db.frames[scene,cam]:
            if not row['is_key_frame'] or not row['filename'].startswith('samples/'):continue
            by_cam=frames[row['sample_token']]
            if cam in by_cam:raise ValueError('Duplicate camera in keyframe')
            by_cam[cam]=row
    return [[frames[k['token']][c] for c in (*CHANNELS,WIDE)] for k in keys]


def scaled_intrinsics(db,r):
    cal=db.cal[r['calibrated_sensor_token']]
    if any((cal.get('distortion') or {}).values()):raise ValueError('Undistort first')
    return np.diag([W/r['width'],H/r['height'],1.])@np.asarray(cal['camera_intrinsic'])


def prepare_case(db,groups,folder,scene,heldout=False,pcd=False):
    stamps=np.array([[r['timestamp'] for r in g] for g in groups],np.int64)
    skew=abs(stamps-stamps[:,:1]).max()
    if skew>50000 or not (np.diff(stamps,axis=0)>0).all():
        raise ValueError('Mismatched timestamps')
    if heldout and stamps.shape[1]!=8:raise ValueError('Need a distinct front wide source')
    gt=[]
    outputs=[]
    for g in groups:
        ref=g[0]
        sources=g[:7]
        TK=np.array([[221.,0,W/2],[0,221.,H/2],[0,0,1]])
        target=None
        if heldout:
            # No pixels of CAM_FRONT are provided to the renderer. Only its pose and K.
            sources=[g[-1],*g[1:7]]
            target=db.sensor(ref)
            TK=scaled_intrinsics(db,ref)
            if ref['filename'] in {s['filename'] for s in sources}:raise ValueError('Reference leakage')
            im=cv2.imread(str(db.path(ref)),cv2.IMREAD_REDUCED_COLOR_4)
            gt.append(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)[...,::-1])
        points=None
        if pcd:
            pts=load_xyz(db.path(sources[-1]))
            # Dense 460800-return scans, pool a deterministic subset at the evaluation resolution.
            points=np.ascontiguousarray(pts[::3])
        outputs.append(frame(db,scene,sources,W,H,TK,points=points,target_pose=target))
    rgb,K,src,dst,warp,valid,motion,counts,depth=map(np.stack,zip(*outputs))
    initial=float(valid.mean())
    if not heldout:
        history_ground(warp,valid,motion,depth,dst,TK,stamps[:,0])
    base=np.linalg.inv(src[0])
    folder.mkdir(exist_ok=True,parents=True)
    np.savez(folder/'scene.npz',rgb=rgb,K=K.astype('f'),c2w=(base@src).astype('f'),
             target_K=TK.astype('f'),target_c2w=(base@dst).astype('f'),warp=warp,
             valid=valid,motion=motion)
    if heldout:np.save(folder/'reference.npy',np.stack(gt))
    names=[WIDE if heldout else CHANNELS[0],*CHANNELS[1:6]]
    stats=dict(scene=scene,mode='front' if heldout else 'chase',frames=len(groups),
               max_skew_ms=float(skew/1000),initial_coverage=initial,coverage=float(valid.mean()),
               duration_s=float((stamps[-1,0]-stamps[0,0])/1e6),
               sensor_pixels=dict(zip(names,counts.sum(0).tolist())),motion=float(motion.mean()))
    print(folder,stats,flush=True)
    (folder/'info.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--japan',type=Path)
    parser.add_argument('--synthetic',type=Path)
    parser.add_argument('--mini',type=Path,help='Sample each side of the existing 117-frame mini validation intervals')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--japan-ids',nargs='+',choices=list(JP),default=list(JP))
    a=parser.parse_args()
    if not (a.japan or a.synthetic or a.mini):parser.error('Supply a local dataset')
    cv2.setNumThreads(1)
    if a.japan:
        db=Index(a.japan,'v2.X-train',(WIDE,))
        for name in a.japan_ids:
            groups=japan_groups(db,name,JP[name],37)
            for heldout in [False,True]:
                folder=a.out/('jp'+name+('-front' if heldout else ''))
                prepare_case(db,groups,folder,name,heldout,True)
    if a.synthetic:
        db=Index(a.synthetic)
        prepare_case(db,db.bundle('018',37),a.out/'sim018','018')
    if a.mini:
        db=Index(a.mini)
        for name in VALID:
            middle=db.bundle(name,117)
            channels=[db.frames[db.scenes[name]['token'],k] for k in CHANNELS]
            for side in ('start','end'):
                streams=[]
                for i,rows in enumerate(channels):
                    if side=='start':
                        streams.append([r for r in rows if r['timestamp']<middle[0][i]['timestamp']])
                    else:
                        streams.append([r for r in rows if r['timestamp']>middle[-1][i]['timestamp']])
                prepare_case(db,sync(streams,37),a.out/('nu'+name+'-'+side),name)
