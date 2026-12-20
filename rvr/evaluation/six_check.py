"""Verify cached wide-source reference pixels and depth input IDs on every scored frame."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from rvr.data.cross_scenes import Index,WIDE,japan_groups
from rvr.data.japan_geometry_v15 import read_rgb,calibration,NATIVE
from rvr.data.nuscenes_mini import pose
from rvr.data.six_depth import STARTS,check,sources


def verify(db,site,cache,variants):
    groups=japan_groups(db,site,STARTS[site],37)
    origin=np.linalg.inv(pose(db.ego[groups[0][0]['ego_pose_token']]))
    ref=[]
    poses=[]
    intrinsics=[]
    for t,g in enumerate(groups):
        wide=g[-1]
        rows=sources(g,True)
        if any(db.path(g[0])==db.path(r) for r in rows):
            raise ValueError('Held-out path used in input')
        with np.load(cache/'depth/front'/('jp'+site)/f'{t:03d}.npz') as d:check(d,rows)
        ref.append(read_rgb(db,wide,NATIVE))
        poses.append(origin@db.sensor(wide))
        intrinsics.append(calibration(db,wide,NATIVE))
    ref=np.stack(ref)
    for variant in variants:
        with np.load(cache/'scenes'/variant/'front'/('jp'+site)/'scene.npz') as d:
            if not np.array_equal(ref,d['rgb']):raise ValueError(f'Wrong image source in {variant} {site}')
            np.testing.assert_allclose(d['K'],intrinsics,rtol=1e-6,atol=2e-5)
            np.testing.assert_allclose(d['c2w'],poses,rtol=1e-6,atol=2e-5)
    print(site,len(groups),'verified wide camera image, pose, intrinsics and six depth inputs',variants)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--cache',type=Path,default=Path('tmp/base15'))
    p.add_argument('--sites',nargs='+',choices=STARTS,default=list(STARTS))
    p.add_argument('--variants',nargs='+',choices=['stream','seg','seg_history'],default=['stream','seg','seg_history'])
    a=p.parse_args()
    cv2.setNumThreads(1)
    db=Index(a.data,'v2.X-train',(WIDE,))
    for site in a.sites:verify(db,site,a.cache,a.variants)
