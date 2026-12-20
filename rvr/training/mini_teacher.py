"""Prepare the mini scenes, then export a consistent frozen teacher target per window."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
from rvr.data.nuscenes_mini import Index,TRAIN,VALID,prepare,unpack
from rvr.training.fit_endpoint import check_pairs


def main(args):
    from rvr.core.stream_render import Session
    cv2.setNumThreads(1)
    if args.archive:unpack(args.archive,args.data)
    db=Index(args.data)
    names=TRAIN+VALID

    def build(name):
        folder=args.out/('train' if name in TRAIN else 'valid')/name
        if not (folder/'info.json').exists():
            prepare(db,name,args.out,args.frames)
        info=json.loads((folder/'info.json').read_text())
        if (info['frames']!=args.frames or info['scene']!=name or info['split']!=folder.parent.name
                or not (folder/'scene.npz').is_file()):
            raise ValueError('Incompatible inputs. Choose a new output directory.')
        return folder

    with ThreadPoolExecutor(1) as pool:
        # Each job produces distinct files. Consume them in split order.
        work=[pool.submit(build,name) for name in names]
        session=Session(2)
        for i,pending in enumerate(work):
            folder=pending.result()
            target=folder/'teacher.mp4'
            seed=17001+i
            if not target.with_suffix('.json').exists():
                print('export',names[i],seed,flush=True)
                session.render(folder/'scene.npz',target,seed,profile=True,teacher_out=folder/'pairs')
            stats=json.loads(target.with_suffix('.json').read_text())
            if (not stats['teacher_export'] or stats['seed']!=seed or stats['frames']!=args.frames
                    or not target.is_file() or check_pairs(folder/'pairs')*20-3!=args.frames):
                raise ValueError('Incomplete export. Use a fresh output directory.')
            print('ready',names[i],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',type=Path)
    cli.add_argument('--data',type=Path,default=Path('tmp/v9/mini'))
    cli.add_argument('--out',type=Path,default=Path('tmp/v9/data'))
    cli.add_argument('--frames',type=int,default=117)
    main(cli.parse_args())
