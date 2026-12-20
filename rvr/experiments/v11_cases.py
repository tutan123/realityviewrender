"""Build disjoint time-shifted camera checks. Only the reference poses/K enter rendering."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from rvr.data.cross_scenes import H, W, JP, WIDE, japan_groups, scaled_intrinsics
from rvr.data.nuscenes_mini import Index, frame, CHANNELS, VALID, sync
from rvr.data.pcd_xyz import load_xyz


def separate(pairs):
    images={r['filename'] for g in pairs[1] for r in g}
    if any(ref['filename'] in images for ref in pairs[0]):
        raise ValueError('A reference frame also occurs in the inputs')


def build(db, name, groups, folder, japan=False, near=False):
    # Same-time wide-to-normal camera transfer or delayed sensing after the car
    # has moved. No tracking or motion labels from the withheld RGB frames.
    if near:
        refs=[g[0] for g in groups]
        sources=[[g[-1],*g[1:7]] for g in groups]
    else:
        refs=[g[0] for g in groups[:17]]
        sources=[g[:7] for g in groups[20:37]]
    separate((refs,sources))
    rows=[]
    gt=[]
    for g,r in zip(sources,refs,strict=True):
        K=scaled_intrinsics(db,r)
        pts=np.ascontiguousarray(load_xyz(db.path(g[-1]))[::3]) if japan else None
        rows.append(frame(db,name,g,W,H,K,points=pts,target_pose=db.sensor(r)))
        im=cv2.imread(str(db.path(r)),cv2.IMREAD_REDUCED_COLOR_4)
        gt.append(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)[...,::-1])
    rgb,K,src,dst,warp,valid,motion,_,depth=map(np.stack,zip(*rows))
    base=np.linalg.inv(src[0])
    folder.mkdir(exist_ok=True,parents=True)
    np.savez(folder/'scene.npz',rgb=rgb,K=K.astype('f'),c2w=(base@src).astype('f'),
             target_K=np.stack([scaled_intrinsics(db,r) for r in refs]).astype('f'),
             target_c2w=(base@dst).astype('f'),warp=warp,valid=valid,motion=motion,
             target_depth=np.where(depth<1e5,depth,0))
    np.save(folder/'reference.npy',np.stack(gt))
    print(folder,len(gt),round(valid.mean(),3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--japan',type=Path)
    p.add_argument('--mini',type=Path)
    p.add_argument('--synthetic',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(2)
    if a.japan:
        db=Index(a.japan,'v2.X-train',(WIDE,))
        for key,start in JP.items():
            groups=japan_groups(db,key,start,37)
            build(db,key,groups,a.out/('jp'+key+'-front'),True,True)
            build(db,key,groups,a.out/('jp'+key+'-shift'),True)
    if a.mini:
        db=Index(a.mini)
        for key in VALID:
            mid=db.bundle(key,117)
            streams=[db.frames[db.scenes[key]['token'],k] for k in CHANNELS]
            for side in ('start','end'):
                selected=[]
                for i,stream in enumerate(streams):
                    if side=='start':
                        selected.append([r for r in stream if r['timestamp']<mid[0][i]['timestamp']])
                    else:
                        selected.append([r for r in stream if r['timestamp']>mid[-1][i]['timestamp']])
                build(db,key,sync(selected,37),a.out/('nu'+key+'-'+side+'-shift'))
    if a.synthetic:
        db=Index(a.synthetic)
        build(db,'018',db.bundle('018',37),a.out/'sim018-shift')
