"""Embed locally generated footage in an OFFLINE, PRIVATE copy of the V12 report."""
from argparse import ArgumentParser
from pathlib import Path
import base64
import html
import subprocess

import cv2
import numpy as np


def clip(out, tag, frames, caption, fps=10):
    n,h,w,c=frames.shape
    if c!=3 or frames.dtype!=np.uint8:raise ValueError(tag)
    path=out/(tag+'.mp4')
    subprocess.run(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
                    '-s',f'{w}x{h}','-framerate',str(fps),'-i','pipe:0','-an','-vcodec','libx264',
                    '-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',
                    str(path)],input=np.ascontiguousarray(frames).tobytes(),check=True)
    cap=cv2.VideoCapture(str(path))
    dec=0
    while cap.read()[0]:dec+=1
    cap.release()
    if dec!=n:raise ValueError(f'Failed to decode {path} at frame {dec}')
    print(path,n,w,h)
    data=base64.b64encode(path.read_bytes()).decode('ascii')
    still=frames[n//2,:,:,::-1]
    jpg=base64.b64encode(cv2.imencode('.jpg',still)[1]).decode('ascii')
    return (f'<figure><video controls muted playsinline loop preload="none" '
            f'poster="data:image/jpeg;base64,{jpg}" src="data:video/mp4;base64,{data}"></video>'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def build(out,scenes):
    cv2.setNumThreads(2)
    def read(k):return np.load(out/(k+'.npy'))
    def pair(left,right):return np.concatenate((left,right),axis=2)
    def grid(a,b,c,d):return np.concatenate((pair(a,b),pair(c,d)),axis=1)
    report=(Path(__file__).resolve().parents[2]/'reports/archive/05-v12.html').read_text('utf8')
    def insert(slot,content):
        nonlocal report
        tag=f'<!--{slot}-->'
        if report.count(tag)!=1:raise ValueError(slot)
        report=report.replace(tag,content)
    insert('PRIVATE','<div class="notice">本机私有预览，含行车录像与估算车身。请勿上传或据此驾驶。视频按原时序 10 FPS 回放。</div>')
    best=read('local-proxy-seed0')
    insert('DEMO',clip(out,'white-car',best,'四路快速路 · 种子 0。左侧浅色车尾由程序模型引导生成，未被摄像头完整拍到。'))
    compare=grid(read('local-full'),read('local-proxy'),read('local-full-seed0'),best)
    cv2.imwrite(str(out/'preview.jpg'),compare[26,:,:,::-1])
    insert('SIDE',clip(out,'comparison',compare,'左列不估车尾，右列开启估算。上排种子 42，下排种子 0。请同时看右边缘和左上角。'))
    folder=scenes/'local-proxy'
    with np.load(folder/'scene.npz') as f:warp=f['warp']
    with np.load(folder/'support.npz') as f:
        warp[f['proxy']]=[255,72,106]
        warp[f['withheld']]=[255,206,80]
    small=np.stack([cv2.resize(x,(320,192),interpolation=cv2.INTER_AREA) for x in warp])
    insert('MASK',clip(out,'regions',pair(small,best),'左为生成前的投影，粉红是估算车身，黄色是撤回的背景，黑色是缺失区。右为原始生成结果。标色只用于展示。'))
    others=grid(read('passing-ego'),read('passing-full'),read('dawn-baseline'),read('dawn-all'))
    insert('OTHER',clip(out,'others',others,'上排六路，左侧仅加入自车，右侧再做过滤、历史筛选和曝光调整。下排四路晨间，左侧原始条件，右侧加入自车、过滤、历史筛选、曝光和背景撤回。'))
    insert('MOGE',clip(out,'depth',pair(read('local-all'),read('local-moge')),'左 DA3，右 MoGe-3。保持相机、种子和遮挡策略，均不使用估算车身。'))
    japan=[]
    for key in ('jp4651-front','jp1987-front'):
        gt=np.load(scenes/key/'reference.npy')
        japan.append(grid(gt,read(key+'-old'),read(key+'-base'),read(key)))
    insert('JAPAN',clip(out,'tokyo',np.concatenate(japan),'左上实拍，右上旧教师，左下 V12 无额外参考，右下 V12 加参考。每段 3.7 秒，先夜后昼。'))
    insert('LONG',clip(out,'long',read('route'),'六路连续 31.7 秒，沿用原始投影，未合成自车。重点看边缘伪影与右侧车辆交接。'))
    (out/'review.html').write_text(report,encoding='utf8')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('output/v12/next'))
    p.add_argument('--scenes',type=Path,default=Path('tmp/v12/scenes'))
    a=p.parse_args()
    build(a.output,a.scenes)
