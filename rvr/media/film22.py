"""Local-only two-step comparison. 5 fps for inspection and 10 fps for playback."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw

from rvr.media.film19 import panel,movie
from rvr.media.film_official18 import BG,INK,TEAL,font
from rvr.evaluation.v21_score import SITES

OUT=Path('output/v22')
LABELS={'plain':'官方 · 两步无额外源图','teacher':'V15 · 两步加参考','v21':'V21 · 一步加参考','v22':'V22 · 两步加参考 · 首步保留 V21 修正','raw1':'原始权重 · 直接一步加参考','truth':'实拍 · 留出前摄'}

def frames(kind):
    front=kind=='front'
    keys=('truth' if front else 'raw1' if kind=='steps' else 'plain','teacher','v21','v22')
    for site in SITES[1:] if front else SITES:
        tag=site+('-front' if front else '')
        arrays=[np.load((Path('tmp/cross/scenes')/tag/'reference.npy' if k=='truth' else OUT/tag/(k+'.npy')),mmap_mode='r') for k in keys]
        for i,row in enumerate(zip(*arrays,strict=True),1):
            stamp=f"{tag}   /   "+("首窗" if i<=17 else "续窗")+"   /   5 帧每秒慢放"
            if kind=='duel':
                canvas=Image.new('RGB',(1312,458),BG)
                draw=ImageDraw.Draw(canvas)
                for j,x in enumerate(row[2:]):
                    pos=10+652*j
                    draw.text((pos,9),LABELS[keys[j+2]],font=font(22,True),fill=TEAL if j else INK)
                    canvas.paste(Image.fromarray(cv2.resize(x,(640,384),interpolation=cv2.INTER_CUBIC)),(pos,44))
                draw.text((12,430),stamp+f'   /   第 {i} 帧',font=font(17),fill=INK)
                rgb=np.asarray(canvas)
            else:
                rgb=panel(row,[LABELS[k] for k in keys],stamp,i)
            if i in (10,18,21,24,34):
                cv2.imwrite(str(OUT/f'{kind}-{site}-{i}.png'),rgb[:,:,::-1])
            yield rgb

def clean(arm):
    for site in SITES:
        yield from np.load(OUT/site/(arm+'.npy'),mmap_mode='r')

if __name__=='__main__':
    for key in ('v22','teacher'):
        movie(OUT/(key+'.mp4'),clean(key),10)
    for kind in ('duel','compare','steps','front'):
        movie(OUT/(kind+'.mp4'),frames(kind),5)
