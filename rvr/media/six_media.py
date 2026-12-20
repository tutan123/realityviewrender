"""Create local-only evidence reels for the study. All arrays are RGB at 10 Hz."""
from pathlib import Path

import cv2
import numpy as np

from rvr.media.japan_media import label,movie

OUT=Path('output/base15')
NATIVE=OUT/'native'
SITES=['15367','1341','2144']


def grid(sources,cols):
    if len(sources)%cols:raise ValueError('Incomplete row')
    if len({x.shape for title,x in sources})!=1 or len(sources[0][1])!=37:
        raise ValueError('Inconsistent frame sizes')
    for i in range(37):
        cells=[label(x[i],title) for title,x in sources]
        yield np.vstack([np.hstack(cells[j:j+cols]) for j in range(0,len(cells),cols)])


def native():
    tag='jp15367'
    with np.load(Path('tmp/base15/scenes/stream/follow')/tag/'scene.npz') as f:
        warp=f['warp']
    yield from grid([
        ('Pi3X + LiDAR / projection',warp),
        ('V15 / LiDAR interpolation',np.load(Path('output/v15/geometry')/tag/'follow.npy')),
        ('Pi3X / current',np.load(NATIVE/'stream'/tag/'follow.npy')),
        ('Pi3X / masks + history',np.load(NATIVE/'seg_history'/tag/'follow.npy'))],2)


def conditions():
    for site in SITES:
        tag='jp'+site
        arms=[('stream','Current'),('seg','+ masks'),('seg_history','+ masks + history'),
              ('lidar','V15 / LiDAR'),('stream_refs','Current + refs'),('seg_history_refs','Masks + history + refs')]
        def load(key):
            d=Path('output/v15/geometry-fixed') if key=='lidar' else OUT/'small'/key
            return np.load(d/tag/'follow.npy',mmap_mode='r')
        yield from grid([(tag+' / '+name,load(key)) for key,name in arms],3)


if __name__=='__main__':
    cv2.setNumThreads(1)
    for name,frames in [('conditions',conditions),('native',native)]:
        movie(OUT/(name+'.mp4'),frames(),10)
        shot=next(x for i,x in enumerate(frames()) if i==19)
        if not cv2.imwrite(str(OUT/(name+'20.jpg')),shot[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96]):
            raise OSError('Frame capture failed')
