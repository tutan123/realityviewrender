"""Compare depth on the same observed front image and the same held-out laser cells.

This depth task includes the front image. The novel-view task in six_project
instead withholds that image entirely and substitutes the wide-front camera.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from rvr.data.cross_scenes import Index, JP, WIDE, japan_groups
from rvr.geometry.depth_v12 import SIZE,lidar_grid
from rvr.data.pcd_xyz import load_xyz
from rvr.data.six_depth import check,inputs,sources


def prepare(db,root):
    out=root/'probe'
    out.mkdir(parents=True,exist_ok=True)
    for site in JP:
        groups=japan_groups(db,site,JP[site],37)
        for idx in [1,12,19,32]:
            rows=sources(groups[idx],False)
            data=inputs(db,rows[:-1])
            front=db.sensor(rows[0])
            with np.load(root/'depth'/'follow'/('jp'+site)/f'{idx:03d}.npz') as f:
                check(f,rows)
                z=f['depth'][0]
                pi=np.where(f['confidence'][0]>.1,z,0)
                k=f['intrinsics']
            x=load_xyz(db.path(rows[-1]))
            laser=lidar_grid(x,np.linalg.inv(front)@db.sensor(rows[-1]),k[0],SIZE[::-1])
            motion=db.motion(site,rows[0]['timestamp'],front,k[0],*SIZE)
            static=(laser>0)&(cv2.dilate(motion.astype('uint8'),None,iterations=2)==0)
            y,u=np.indices(static.shape)
            test=((u//16+3*(y//16)+idx)%5==0)&static
            images=np.stack([cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA) for im in data['rgb']])
            name=f'{site}-{idx:03d}'
            np.savez(out/('case-'+name+'.npz'),rgb=images,K=k,poses=data['poses'],lidar=laser,
                     train=static&~test,test=test)
            np.save(out/('pi3x-'+name+'.npy'),pi)
            print(name,'holdout',test.sum(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--cache',type=Path,default=Path('tmp/base15'))
    a=p.parse_args()
    cv2.setNumThreads(1)
    prepare(Index(a.data,'v2.X-train',(WIDE,)),a.cache)
