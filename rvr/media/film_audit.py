"""Equal timestamps and resolution. No interpolation or frame skipping."""
import cv2
import numpy as np
from PIL import Image,ImageDraw
from rvr.experiments.audit_replay import ROOT,SITES,controls
from rvr.media.film_official18 import INK,TEAL,MUTED,GOLD,BG,font,picture,movie


def frames(noise=False):
    for site,city in SITES.items():
        _,pair=controls(site)
        dense=np.load(ROOT/(site+'.npy'))
        labels=['官方组件  ·  两步','V15  ·  两步加源参考','V18  ·  一步双解码融合']
        if noise:
            pair=[dense,np.load(ROOT/(site+'-shift.npy'))]
            dense=np.load(ROOT/(site+'-fixed.npy'))
            labels=['V18  ·  五片轮换','V18  ·  起点提前两片','V18  ·  固定第一片']
        for i,images in enumerate(zip(*pair,dense,strict=True)):
            canvas=Image.new('RGB',(1488,408),BG)
            draw=ImageDraw.Draw(canvas)
            draw.text((12,6),city+'   /   '+site,fill=INK,font=font(23,True))
            draw.text((1476,9),f'第 {i+1:02d} / 37 帧       320 × 192       10 Hz 回放',anchor='ra',fill=MUTED,font=font(19))
            for j,(image,title,color) in enumerate(zip(images,labels,[GOLD,INK,TEAL],strict=True)):
                x=12+j*492
                draw.text((x,44),title,fill=color,font=font(20,True))
                canvas.paste(Image.fromarray(picture(image,480,288)),(x,79))
            draw.text((12,373),'相同六路投影与跟车机位     /     每个观测单独请求 V18     /     无插帧，非实时测速',fill=MUTED,font=font(17))
            frame=np.asarray(canvas)
            if not noise and i in (11,20,28):
                cv2.imwrite(str(ROOT/f'{site}-{i+1}.png'),frame[:,:,::-1])
            yield frame


if __name__=='__main__':
    cv2.setNumThreads(1)
    movie(ROOT/'three.mp4',frames(),10)
    movie(ROOT/'noise.mp4',frames(True),10)
