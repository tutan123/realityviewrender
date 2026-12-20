"""Generate six-view Pi3X caches for real Japan exposures and the front holdout."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rvr.data.cross_scenes import Index, WIDE, JP, japan_groups
from rvr.data.japan_geometry_v15 import calibration, read_rgb
from rvr.official.official_checkout import upstream

EXTRA={'3525':80,'18277':80}
STARTS={**JP,**EXTRA}


def sources(group,front):
    chosen=[group[-1],*group[1:7]] if front else group[:7]
    ids=[r['token'] for r in chosen]
    if len(set(ids))!=7 or (front and group[0]['token'] in ids):
        raise ValueError('Duplicate input or leaked held-out camera')
    return chosen


def inputs(db,rows):
    shapes={(r['width'],r['height']) for r in rows}
    if len(shapes)!=1:raise ValueError('Expected the same source size across cameras')
    size=shapes.pop()
    images=np.stack([read_rgb(db,r,size) for r in rows])
    poses=np.stack([db.sensor(r) for r in rows])
    return dict(rgb=images,K=np.stack([calibration(db,r,size) for r in rows]),
                poses=(np.linalg.inv(poses[0])@poses).astype('f'))


def check(data,rows):
    if not np.array_equal(data['ids'],[r['token'] for r in rows]):
        raise ValueError('Depth inputs do not match the requested exposures')
    if data['depth'].shape!=(6,294,504) or data['confidence'].shape!=data['depth'].shape:
        raise ValueError('Expected 6 depth maps at Pi3X resolution')
    if data['intrinsics'].shape!=(6,3,3) or not np.isfinite(data['intrinsics']).all():
        raise ValueError('Invalid calibration')


def record(path,rows,predict,db):
    import torch
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        with np.load(path) as d:check(d,rows)
        return
    d=inputs(db,rows[:-1])
    torch.cuda.synchronize()
    start=perf_counter()
    z,conf,k=predict(d)
    torch.cuda.synchronize()
    row=dict(ids=[r['token'] for r in rows],depth=z,confidence=conf,intrinsics=k,
             seconds=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    check(row,rows)
    tmp=path.with_suffix('.partial.npz')
    np.savez(tmp,**row)
    tmp.replace(path)
    print(path,round(row['seconds'],3),round(row['peak_mib']),flush=True)


def run(a):
    import torch
    from rvr.geometry.depth_v12 import load
    upstream(a.official)
    db=Index(a.data,'v2.X-train',(WIDE,))
    torch.manual_seed(42)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model=load(a,all_views=True)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for site in a.sites:
            groups=japan_groups(db,site,STARTS[site],37)
            for mode in a.modes:
                for idx,g in enumerate(groups):
                    if idx not in a.frames:continue
                    path=a.out/mode/('jp'+site)/f'{idx:03d}.npz'
                    record(path,sources(g,mode=='front'),model,db)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official',required=True,type=Path)
    p.add_argument('--pi3-root',type=Path,default=Path('tmp/v12/Pi3'))
    p.add_argument('--pi3-weights',type=Path,default=Path('tmp/v12/Pi3X'))
    p.add_argument('--data',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--out',type=Path,default=Path('tmp/base15/depth'))
    p.add_argument('--sites',nargs='+',default=['15367','1341','2144'],choices=STARTS)
    p.add_argument('--frames',type=int,nargs='+',choices=range(37),default=list(range(37)))
    p.add_argument('--modes',nargs='+',default=['follow','front'],choices=['follow','front'])
    p.set_defaults(compact=True,mode='pi3x')
    run(p.parse_args())
