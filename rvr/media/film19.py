"""Private follow-up. PSR and causal fusion are separate experiments."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from rvr.media.film_official18 import ROOT,CUTS,font,BG,TEAL,INK,GOLD,MUTED,movie,picture

OUT=Path('output/v19')


def panel(images,labels,title,count):
    canvas=Image.new('RGB',(1328,912),BG)
    draw=ImageDraw.Draw(canvas)
    draw.text((16,10),title,font=font(25,True),fill=INK)
    draw.text((1312,11),f'原片第 {count:03} 帧',font=font(23),fill=MUTED,anchor='ra')
    for j,(im,label) in enumerate(zip(images,labels,strict=True)):
        x,y=16+(j%2)*656,53+(j//2)*427
        draw.text((x,y),label,font=font(21,True),fill=TEAL if j==3 else GOLD if j==1 else INK)
        canvas.paste(Image.fromarray(picture(im,640,384)),(x,y+34))
    return np.asarray(canvas)


def frames():
    for name,_,city,*_ in CUTS[5:7]:
        truth=np.load(Path('tmp/cross/scenes')/name/'reference.npy')[17:]
        clips=[np.load(OUT/'psr'/(name+'-'+key+'.npy')) for key in ('teacher','raw','psr')]
        for i,row in enumerate(zip(truth,*clips,strict=True)):
            yield panel(row,['前摄实拍','官方两步 · 加源参考','直接一步','V19 · 同条件 PSR 一步'],
                        city+'   /   真实历史 · 离线 20 帧窗口 · 5 帧/秒慢放',i+18)
    for name,_,city,setup,*_ in CUTS[2:]:
        f=ROOT/name
        a=np.load(f/'base.npy')[::4]
        other=[np.load(f/(k+'.npy')) for k in ('single','hybrid','gated')]
        for i,row in enumerate(zip(a,*other,strict=True)):
            yield panel(row,['官方组件 · 两步','单解码融合','V18 · 双解码融合','V19 · 按可见度调节细节'],
                        city+'   /   '+setup+'   /   每四帧取一张 · 5 张/秒',i*4+1)


if __name__=='__main__':
    movie(OUT/'compare.mp4',frames(),5)
