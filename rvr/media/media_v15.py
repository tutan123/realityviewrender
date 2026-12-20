"""Render labeled local-only RGB comparisons with identical frames and playback clocks."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from rvr.evaluation.eval_v15 import OUT,SITES,read
from rvr.media.japan_media import label,movie

STEPS=[
    ('v10','V10 / 1 step'),('v10_two','V10 / 2 steps'),('v10_mix','V10 + original step 2'),
    ('dmd','V13 / 1 step'),('dmd_two','V13 / 2 steps'),('dmd_mix','V13 + original step 2')]
QUALITY=[
    ('official2','Upstream / empty / 2'),('v10','V10 / tiny / 1'),('v10_decoder','V10 / Wan decode / 1'),
    ('fixed_base_two','V15 / sedan / 2'),('fixed_base_one','V15 / sedan / 1'),('fixed_base_refs','V15 / sedan + refs / 2')]
ALIGNED=[
    ('empty_base_one','Base / 1'),('empty_v10_one','V10 weights / 1'),('empty_dmd_one','V13 weights / 1'),
    ('empty_base_two','Base / 2'),('empty_v10_two','V10 weights / 2'),('empty_dmd_two','V13 weights / 2')]


def jpg(path,frame):
    if not cv2.imwrite(str(path),frame[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,98]):
        raise IOError(path)


def grid(arms,front=False,cols=3):
    for site in SITES:
        tag='jp'+site+('-front' if front else '')
        arrays=[(np.load(Path('tmp/cross/scenes')/tag/'reference.npy') if arm=='truth'
                 else read(arm,tag)) for arm,_ in arms]
        for i,frames in enumerate(zip(*arrays,strict=True)):
            tiles=[label(f,title) for f,(_,title) in zip(frames,arms)]
            rows=[np.hstack(tiles[k:k+cols]) for k in range(0,len(tiles),cols)]
            yield label(np.vstack(rows),f'{tag}   |   frame {i+1:02d} / {len(arrays[0])}')


def geometry():
    # Use the original 832x480 output, without rescaling to the small test grid.
    for site in ['15367']:
        tag='jp'+site
        with np.load(Path('tmp/geo15/follow')/tag/'scene.npz') as d:
            warp=d['warp']
        y=np.load(OUT/'geometry'/tag/'follow.npy')
        jpg(OUT/'native20.jpg',y[19])
        for i,(rgb,x) in enumerate(zip(warp,y,strict=True)):
            yield label(np.hstack([label(rgb,'Six cameras + LiDAR + sedan'),
                                   label(x,'V15 / fixed prompt / 2')]),f'{tag}   |   frame {i+1:02d}')


def follow():
    for site in SITES:
        tag='jp'+site
        variants=[('geometry-empty','Plain resize / empty'),
                  ('geometry-masked','Valid pixels only / empty'),('geometry-fixed','Valid pixels only / sedan')]
        arrays=[np.load(OUT/base/tag/'follow.npy') for base,_ in variants]
        for i,rgb in enumerate(zip(*arrays,strict=True)):
            tiles=[label(x,title) for x,(_,title) in zip(rgb,variants)]
            yield label(np.hstack(tiles),f'{tag}   |   frame {i+1:02d}')


def additional():
    for site in ['4651','1987']:
        tag='jp'+site
        x,y=[np.load(OUT/base/tag/'follow.npy') for base in ('geometry-masked','geometry-fixed')]
        for i,(a,b) in enumerate(zip(x,y,strict=True)):
            yield label(np.hstack([label(a,'Empty / 2'),label(b,'Sedan / 2')]),f'{tag}   |   frame {i+1:02d}')


def export(name,frames):
    def stream():
        for i,frame in enumerate(frames):
            if i==19:jpg(OUT/(name+'20.jpg'),frame)
            yield frame
    movie(OUT/(name+'.mp4'),stream(),10)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('groups',nargs='+',choices=['steps','quality','aligned','geometry','front','follow','additional'])
    args=p.parse_args()
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    for group in args.groups:
        if group=='geometry':export(group,geometry())
        elif group=='follow':export(group,follow())
        elif group=='additional':export(group,additional())
        elif group=='front':
            export(group,grid([('truth','Held-out front'),*QUALITY[1:]],True))
        else:export(group,grid(dict(steps=STEPS,quality=QUALITY,aligned=ALIGNED)[group]))
