"""Offline side-by-side films. Only the layout is drawn. Pictures are saved renderer outputs."""
from pathlib import Path
from functools import lru_cache
import os
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from rvr.media.japan_media import movie

ROOT=Path('output/compare18')
CUTS=[
    ('jp15367-stream','native','台场转弯','原生机位 · 当前点云','斑马线、左上树木与后保险杠',(.51,.56)),
    ('jp15367-history','native','台场转弯','原生 · 分割与静态历史','车后路面和左侧路沿',(.34,.70)),
    ('jp15367-stream','base','台场转弯','同尺寸 · 当前点云','路面网纹和车尾轮廓',(.53,.66)),
    ('jp15367-history','base','台场转弯','同尺寸 · 加分割与静态历史','留意左侧路沿与车后区域',(.29,.67)),
    ('jp1341-stream','base','品川直行','同尺寸 · 当前点云','右侧车形是否保持连续',(.78,.49)),
    ('jp3525-front','base','日本 3525','留出前摄 · 白天','楼宇竖线与右侧出租车',(.77,.53)),
    ('jp18277-front','base','日本 18277','留出前摄 · 夜间','高光溢出与路口车辆',(.73,.45)),
    ('mini0103','base','nuScenes 0103','跟车视角 · 同尺寸','道路黄线与左侧车辆',(.24,.47)),
    ('mini0916','base','nuScenes 0916','跟车视角 · 同尺寸','树下路面和两侧停放的车',(.76,.48)),
]
BG=(11,26,34)
INK='#eef6f8'
MUTED='#a6bec4'
TEAL='#84e6cc'
GOLD='#ffc285'


@lru_cache
def font(size,bold=False):
    env='DR_FONT_BOLD' if bold else 'DR_FONT'
    path=os.getenv(env,'C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc')
    return ImageFont.truetype(path,size)


def picture(frame,w,h):
    return cv2.resize(frame,(w,h),interpolation=cv2.INTER_LINEAR)


def panel(cut,i,left,right):
    name,k,city,setup,what,(u,v)=CUTS[cut]
    u=max(.25,min(.75,u))
    n=len(right)
    canvas=Image.new('RGB',(1728,912),BG)
    draw=ImageDraw.Draw(canvas)
    def text(x,y,msg,sz,color=INK,bold=False,anchor='la'):
        draw.text((x,y),msg,fill=color,font=font(sz,bold),anchor=anchor)
    text(24,16,f'{cut+1:02}  /  09',25,TEAL,True)
    text(181,10,city,32,INK,True)
    text(864,17,setup,24,MUTED,False,'ma')
    text(1704,17,f'原片第 {i*4+1:03} 帧    /    {len(left):03}',23,INK,False,'ra')
    draw.line((24,68,1704,68),fill='#35505a',width=2)
    for j,(im,x,c) in enumerate([(left[i*4],24,GOLD),(right[i],872,TEAL)]):
        native=im.shape[:2]==(480,832)
        title=('官方原生  ·  1.3B 两步' if native else '官方组件  ·  1.3B 两步') if not j else 'V18  ·  一步双解码融合'
        text(x,83,title,26,c,True)
        text(x+832,87,'832 × 480' if native else '320 × 192',22,MUTED,False,'ra')
        # No stretching: leave 10px bars on native and use the same normalized field of view.
        canvas.paste(Image.fromarray(im if native else picture(im,832,500)),(x,138 if native else 128))
        canvas.paste(Image.fromarray(picture(im,1664,960 if native else 1000)).crop(
            (int(1664*u)-416,int((960 if native else 1000)*v)-88,
             int(1664*u)+416,int((960 if native else 1000)*v)+88)),(x,644))
    text(24,844,'局部  2×',22,TEAL,True)
    text(163,844,what,22)
    text(1704,844,'同一时刻   ·   每 4 帧取 1 张   ·   2.5 张/秒回看',22,MUTED,False,'ra')
    draw.rectangle((24,893,1704,897),fill='#243e47')
    draw.rectangle((24,893,24+int(1680*(i+1)/n),897),fill=TEAL)
    return np.asarray(canvas)


def pairs():
    for cut,(name,k,*_) in enumerate(CUTS):
        folder=ROOT/name
        left=np.load(folder/(k+'.npy'))
        right=np.load(folder/'hybrid.npy')
        if len(left)!=4*len(right)-3:raise ValueError(name)
        for i in range(len(right)):
            frame=panel(cut,i,left,right)
            if (cut,i) in ((0,5),(1,5),(4,5),(8,15)):
                cv2.imwrite(str(ROOT/f'cut{cut}.png'),frame[:,:,::-1])
            yield frame


if __name__=='__main__':
    cv2.setNumThreads(1)
    movie(ROOT/'official-v18.mp4',pairs(),2.5)
