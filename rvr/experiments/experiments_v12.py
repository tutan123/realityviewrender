"""Reproduce V12 condition, teacher and sampler comparisons. Use one phase per process."""
from argparse import ArgumentParser,Namespace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from rvr.official import official_v12 as bridge
from infer import ROOT
from rvr.core.stream_render import Session

JAPAN={'4651':129,'1987':75}
GEOMETRY={
    'baseline':(), 'ego':('ego',), 'clean':('filter','gaps','gains'),
    'filter':('filter',), 'gaps':('gaps',), 'gains':('gains',),
    'full':('filter','gaps','gains','ego'),
    'all':('filter','gaps','gains','ego','guard'),
    'moge':('filter','gaps','gains','ego','guard'),
    'proxy':('filter','gaps','gains','ego','proxy'),
}
ROAD={'local':('baseline','filter','gaps','gains','ego','clean','full','all','moge','proxy'),
      'passing':('ego','full'),'dawn':('baseline','all')}


def geometry(a):
    from rvr.geometry.road_view import prepare
    for key in a.clips:
        six=key=='passing'
        clip={'passing':'public','local':'express','dawn':'dawn'}[key]
        root=a.tesla/'long' if six else a.tesla
        lock='da3_aligned_v4_rolling_both' if six else 'da3' if key=='dawn' else 'da3_aligned_v4_rolling'
        for variant in ROAD[key]:
            prepare(root/'v3',clip,'moge' if variant=='moge' else 'da3',
                    align=key!='dawn',v4=True,rolling=key!='dawn',complementary=six,
                    frames_out=57,lock_to=lock,edge_history=True,handoff=six,
                    side_depth_fill=six,single_surface=six,wide_history=six,
                    v12=GEOMETRY[variant],out=a.scenes/(key+'-'+variant))


def japan(a):
    from rvr.experiments.v11_cases import Index,WIDE,build,japan_groups
    db=Index(a.japan,'v2.X-train',(WIDE,))
    for name,start in JAPAN.items():
        groups=japan_groups(db,name,start,37)
        for near,tag in [(True,'front'),(False,'shift')]:
            build(db,name,groups,a.scenes/f'jp{name}-{tag}',True,near)


def old(a):
    net=Session(2)
    for name in JAPAN:
        for tag in ('front','shift'):
            key=f'jp{name}-{tag}'
            out=a.output/(key+'-old')
            frames=[]
            net.render(a.scenes/key/'scene.npz',out.with_suffix('.mp4'),57000+int(name),
                       on_chunk=lambda i,x:frames.append(x))
            np.save(out.with_suffix('.npy'),np.concatenate(frames))


def generate(a):
    # Retain weights across clips. Bridge.run resets codec, text and motion state.
    bridge.load_pipe=lru_cache(maxsize=1)(bridge.load_pipe)
    bridge.load_vae=lru_cache(maxsize=1)(bridge.load_vae)
    def run(folder,key,seed=42,refs=True,sampler='euler'):
        bridge.run(Namespace(official=a.official,case=None,scene=folder/'scene.npz',
                   size=[320,192],frames=0,text=ROOT/'assets/empty_umt5.npy',seed=seed,
                   out=a.output/key,fps=10,audit=False,front_references=refs,sampler=sampler))
    if a.phase=='teachers':
        for name in JAPAN:
            for tag in ('front','shift'):
                key=f'jp{name}-{tag}'
                run(a.scenes/key,key,57000+int(name))
                run(a.scenes/key,key+'-base',57000+int(name),refs=False)
    elif a.phase=='sampler':
        for name in ('1341','15367','2144'):
            key=f'jp{name}-front'
            run(a.cross/key,key+'-dmd',57000+int(name),sampler='dmd')
    elif a.phase=='long':
        run(a.tesla/'long/v3/public/da3_aligned_v4_rolling_both','route')
    else:
        for key in a.clips:
            for variant in ROAD[key]:
                name=key+'-'+variant
                run(a.scenes/name,name)
                if name in ('local-full','local-proxy'):
                    run(a.scenes/name,name+'-seed0',seed=0)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['geometry','japan','old','teachers','sampler','cars','long'])
    p.add_argument('--official',type=Path)
    p.add_argument('--scenes',type=Path,default=Path('tmp/v12/scenes'))
    p.add_argument('--cross',type=Path,default=Path('tmp/cross/scenes'))
    p.add_argument('--output',type=Path,default=Path('output/v12/next'))
    p.add_argument('--tesla',type=Path,default=Path('tmp/tesla'))
    p.add_argument('--japan',type=Path,default=Path('tmp/cross/japan'))
    p.add_argument('--clips',choices=list(ROAD),nargs='+',default=list(ROAD))
    a=p.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    a.output.mkdir(exist_ok=True,parents=True)
    if a.phase=='geometry':geometry(a)
    elif a.phase=='japan':japan(a)
    elif a.phase=='old':old(a)
    elif a.official:generate(a)
    else:p.error('Use --official with a trusted upstream checkout')
