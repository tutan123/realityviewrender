"""Make a local synchronized four-panel H.264 comparison. Inputs are never uploaded."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np


def compare(sources,out,fps=10):
    if len(sources)!=4:raise ValueError('Expected two-step, V8, V9 and V10')
    out.parent.mkdir(exist_ok=True,parents=True)
    caps=[cv2.VideoCapture(str(p)) for p in sources]
    try:
        dims={(int(c.get(3)),int(c.get(4)),int(c.get(7))) for c in caps}
        if len(dims)!=1 or not all(c.isOpened() for c in caps):raise ValueError('Unmatched sources')
        w,h,n=dims.pop()
        if n<1 or fps<=0:raise ValueError('Empty movie or invalid playback rate')
        scale=max(1,640//w)
        W,H=w*scale,h*scale
        height,width=(H+44)*2+4,W*2+4
        labels=['2 STEP   /   REFERENCE','V8   /   OUTPUT HEAD','V9   /   ONE STEP','V10   /   COMPACT']
        palette=[(216,211,197),(232,198,149),(184,227,95),(53,180,251)]
        canvas=np.full((height,width,3),(27,23,18),np.uint8)
        cmd=['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}',
             '-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-threads','4',
             '-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
            for frame in range(n):
                for j,c in enumerate(caps):
                    ok,img=c.read()
                    if not ok:raise ValueError(f'Input {j} stopped at frame {frame}')
                    x=(j%2)*(W+4)
                    y=(j//2)*(H+48)
                    bar=canvas[y:y+44,x:x+W]
                    bar[:]=(27,23,18)
                    cv2.rectangle(bar,(16,14),(20,30),palette[j],-1)
                    cv2.putText(bar,labels[j],(32,28),cv2.FONT_HERSHEY_SIMPLEX,.59,
                                palette[j],1,cv2.LINE_AA)
                    cv2.putText(bar,f'{frame+1:03d} / {n:03d}',(W-114,28),cv2.FONT_HERSHEY_SIMPLEX,
                                .51,(200,192,177),1,cv2.LINE_AA)
                    canvas[y+44:y+44+H,x:x+W]=cv2.resize(img,(W,H),interpolation=cv2.INTER_CUBIC)
                writer.stdin.write(canvas.tobytes())
        if writer.returncode:raise RuntimeError('FFmpeg failed')
        result=cv2.VideoCapture(str(out))
        try:
            if sum(result.grab() for _ in range(n+1))!=n:raise IOError('Frame count mismatch')
        finally:result.release()
    finally:
        for cap in caps:cap.release()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('movies',nargs=4,type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fps',type=float,default=10)
    args=p.parse_args()
    compare(args.movies,args.out,args.fps)
