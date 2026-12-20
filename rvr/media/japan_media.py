"""Local-only comparison videos. No camera files or derived footage in Git."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from rvr.data.cross_scenes import Index, JP, WIDE, japan_groups

OUT=Path('output/jp14')
STANDARD=OUT/'standard'
NATIVE=OUT/'native'
TAGS=['jp1341','jp15367','jp2144']
NAMES={'warp':'Six-view projection','truth':'Held-out front','official2':'Official 2-step',
       'official4':'Original 4-step','own2':'Local 2-step','own4':'Local 4-step',
       'refs':'Official + input refs','fast2':'Tiny + thin / 2-step','raw1':'No training / 1-step',
       'v9':'V9 / quality','v10':'V10 / speed','v10_plus':'V10 + refinement',
       'endpoint':'Endpoint only','dmd':'V13 / DMD','v14':'V14 / current only',
       'refs_plus':'Refs + refinement'}
CLIPS={
    'compare':('跟车视角 · 三条路线',['official2','refs','v10','dmd']),
    'inference':('只改推理与训练的区别',['own2','fast2','raw1','v10']),
    'steps':('两步与四步 · 两套推理实现',['official2','official4','own2','own4']),
    'front':('留出实拍 · 看车道线和路牌',['truth','official2','v10','v10_plus']),
    'quality':('画质与细节保护',['warp','refs_plus','v9','v10_plus']),
    'short':('相同观测时刻 · 只显示最新帧',['official2','v10','dmd','v14']),
    'native':('品川 · 原生分辨率跟车',['warp','official2','refs','v10']),
    'native_front':('品川 · 原生分辨率前摄',['truth','official2','refs','v10']),
}


def label(x,title):
    h,w,_=x.shape
    scale=.47 if w<=320 else .86
    strip=np.full((28 if w<=320 else 46,w,3),[11,22,30],np.uint8)
    cv2.putText(strip,title,(8,strip.shape[0]-9),cv2.FONT_HERSHEY_SIMPLEX,scale,
                (211,238,232),1 if w<=320 else 2,cv2.LINE_AA)
    return np.vstack([strip,x])


def movie(target,frames,fps):
    proc=None
    count=0
    try:
        for x in frames:
            if proc is None:
                h,w,_=x.shape
                proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                    '-s',f'{w}x{h}','-framerate',str(fps),'-i','pipe:0','-an','-vcodec','libx264',
                    '-crf','16','-threads','3','-preset','veryfast','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
            if x.shape!=(h,w,3) or x.dtype!=np.uint8:raise ValueError('Invalid frame')
            proc.stdin.write(x.tobytes())
            count+=1
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():raise RuntimeError('Video export failed')
    video=cv2.VideoCapture(str(target))
    try:
        if not count or sum(video.grab() for _ in range(count+1))!=count:
            raise RuntimeError('Bad frame count')
    finally:
        video.release()
    print(target,w,h,count,flush=True)


def grid(name,arms):
    native=name.startswith('native')
    root=NATIVE if native else STANDARD
    data=Path('tmp/jp14/native' if native else 'tmp/cross/scenes')
    step=4 if name=='short' else 1
    for tag in TAGS[:1] if native else TAGS:
        if name.endswith('front'):tag+='-front'
        frames=[]
        for arm in arms:
            if arm=='warp':
                with np.load(data/tag/'scene.npz') as f:x=f['warp']
            elif arm=='truth':
                x=np.load(data/tag/'reference.npy',mmap_mode='r')
            else:
                x=np.load(root/tag/(arm+'.npy'),mmap_mode='r')
            frames.append(x if arm=='v14' else x[::step])
        if len(set(x.shape for x in frames))!=1:raise ValueError('Unpaired samples')
        for i,images in enumerate(zip(*frames)):
            a,b,c,d=[label(x,NAMES[k]) for k,x in zip(arms,images)]
            rows=np.vstack([np.hstack([a,b]),np.hstack([c,d])])
            yield label(rows,f'{tag}   |   frame {i*step+1:02d} / 37')


def six_views():
    db=Index(Path('tmp/cross/japan'),'v2.X-train',(WIDE,))
    for tag in TAGS:
        groups=japan_groups(db,tag[2:],JP[tag[2:]],37)
        with np.load(Path('tmp/cross/scenes')/tag/'scene.npz') as f:warp=f['warp']
        original,tuned=[np.load(STANDARD/tag/(arm+'.npy')) for arm in ('official2','v10_plus')]
        for i,g in enumerate(groups):
            cells=[]
            for j,cap in zip([1,0,2,3,5,4],['Front left','Front','Front right','Back left','Back','Back right']):
                im=cv2.imread(str(db.path(g[j])),cv2.IMREAD_REDUCED_COLOR_4)
                cells.append(label(cv2.resize(im,(320,192),interpolation=cv2.INTER_AREA)[:,:,::-1],cap))
            cells.extend([label(warp[i],NAMES['warp']),label(original[i],NAMES['official2']),
                          label(tuned[i],NAMES['v10_plus'])])
            yield np.vstack([np.hstack(cells[k:k+3]) for k in (0,3,6)])


def embed(out):
    media={}
    for tag,title in [('six','六路输入与投影')]+[(k,v[0]) for k,v in CLIPS.items()]:
        path=out/(tag+'.mp4')
        if not path.is_file():continue
        media[tag]=dict(title=title,src=base64.b64encode(path.read_bytes()).decode('ascii'))
    return media


def page(private=False):
    template=Path('reports/archive/08-japan.html').read_text('utf8')
    data={k:json.loads((OUT/k/'scores.json').read_text()) for k in ('standard','native')}
    media=embed(OUT) if private else {}
    for key,obj in [('measurements',data),('movies',media)]:
        start=template.index('>',template.index('<script type="application/json" id="'+key+'"'))+1
        end=template.index('</script>',start)
        encoded=json.dumps(obj,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
        template=template[:start]+encoded+template[end:]
    if not private:
        (OUT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    (OUT/('review.html' if private else 'numbers.html')).write_text(template,encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--films',nargs='+',choices=list(CLIPS)+['six'])
    p.add_argument('--page',action='store_true')
    p.add_argument('--private',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    for k in args.films or []:
        movie(OUT/(k+'.mp4'),six_views() if k=='six' else grid(k,CLIPS[k][1]),2.5 if k=='short' else 10)
    if args.page:page(args.private)
