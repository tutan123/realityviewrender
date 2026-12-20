"""Paired two-step selection. Targets are used only by score(), never as input."""
import argparse
import json
from pathlib import Path

import numpy as np

from rvr.evaluation.cross_eval import align_wide, score
from rvr.evaluation.eval_drive import Scorers
from rvr.live.refine_v11 import Refiner


def compare(lp=None):
    rows = {}
    for lens, sites in [('front', [1341,15367,2144,1987,4651]), ('shift',[1987,4651])]:
        for site in sites:
            tag = f'jp{site}-{lens}'
            if site in (1987,4651):
                folder = Path('tmp/v12/scenes')/tag
                old = Path('output/v12/next')/(tag+'-old.npy')
                hybrid = old.with_name(tag+'.npy')
            else:
                folder = Path('tmp/cross/scenes')/tag
                old = Path('output/cross/japan')/(tag+'-teacher.npy')
                hybrid = Path('output/v12')/(tag+'-hybrid.npy')
            with np.load(folder/'scene.npz') as file:
                d = dict(file)
            ref = np.load(folder/'reference.npy')
            arms = dict(old=np.load(old), hybrid=np.load(hybrid))
            for key,x in list(arms.items()):
                arms[key+'_refined'] = Refiner().process(d,0,x)
            if lens=='front':
                arms['rotation'] = align_wide(d)
            rows[tag] = {k:score(x,ref,lp) for k,x in arms.items()}
    means = {}
    for lens in ['front','shift']:
        subset = [v for k,v in rows.items() if k.endswith(lens)]
        means[lens] = {arm:{m:float(np.mean([s[arm][m] for s in subset]))
                            for m,v in metrics.items() if v is not None}
                       for arm,metrics in subset[0].items()}
    return dict(route_means=means, rows=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('output/v14/teachers.json'))
    parser.add_argument('--lpips',action='store_true')
    a=parser.parse_args()
    results=compare(Scorers(None,True).lp if a.lpips else None)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(results,indent=2,allow_nan=False))
    print(results['route_means'])
