"""Paired throughput and pre-compression RGB comparisons on an existing scene."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from rvr.core.stream_render import Session


def compare(reference, candidate):
    """Agreement with the same-size teacher, never a ground-truth quality score."""
    if reference.shape!=candidate.shape:
        raise ValueError('Expected aligned videos with identical shapes')
    error=candidate.astype('f')-reference
    mean=np.abs(error).mean(axis=(1,2,3))
    mse=float(np.square(error).mean())
    return dict(mae=round(float(mean.mean()),4), max_frame_mae=round(float(mean.max()),4),
                psnr_db=round(10*np.log10(255**2/mse),3) if mse else None,
                exact=bool(mse==0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--sizes',nargs='+',default=['640x368','448x256','320x192'])
    p.add_argument('--modes',nargs='+',choices=['baseline','last','thin','thin-all','direct','direct-thin','direct-thin-all'],
                   default=['baseline','direct'])
    p.add_argument('--steps',type=int,choices=(2,4),default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--window-latents',type=int,choices=[1,3,5],default=5)
    p.add_argument('--tiny-root',type=Path)
    p.add_argument('--codecs',nargs='+',choices=['wan','decode','tiny'],default=['wan'])
    a=p.parse_args()
    if a.repeat<1 or a.modes[0]!='baseline':
        p.error('start with baseline for paired comparison and use positive repeats')
    if any(c!='wan' for c in a.codecs) and not a.tiny_root:
        p.error('--tiny-root is required with decode/tiny')
    session=Session(a.steps,a.tiny_root,set(a.codecs)=={'tiny'})
    rows=[]
    for spec in a.sizes:
        size=tuple(map(int,spec.split('x')))
        ref=None
        for r in range(a.repeat):
            for codec,mode in product(a.codecs,a.modes):
                suffix='' if codec=='wan' else '_'+codec
                if a.window_latents!=5:
                    suffix+=f'_w{a.window_latents}'
                path=a.out/f'{spec}_{mode}{suffix}_{r}.mp4'
                variant='baseline' if mode=='direct' else mode.removeprefix('direct-')
                chunks=[]
                print(path)
                row=session.render(a.scene,path,a.seed,size=size,profile=True,
                                   one_pass=mode.startswith('direct'),variant=variant,codec_mode=codec,
                                   length=a.window_latents,
                                   on_chunk=lambda first,x:chunks.append(x))
                raw=np.concatenate(chunks)
                if ref is None:
                    ref=raw
                row.update(file=path.name,reference_codec=a.codecs[0],against_first_baseline=compare(ref,raw))
                print(row['against_first_baseline'])
                rows.append(row)
                (a.out/'report.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
