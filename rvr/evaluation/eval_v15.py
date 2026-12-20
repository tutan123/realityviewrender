"""Paired Tokyo checks. Only the excluded camera has real ground truth."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers
from rvr.official.japan_official import cases
from rvr.evaluation.japan_scores import evaluate_chase, means

OUT=Path('output/v15')
DATA=Path('tmp/cross/scenes')
SITES=['15367','1341','2144']
PRIOR=['official2','refs','own2','v9']
PROBE=['base_full_one','v10','v10_two','v10_mix','v10_decoder','v10_wan','v10_dense',
       'dmd','dmd_two','dmd_mix']


def folder(arm,tag):
    if arm in PRIOR:return Path('output/jp14/standard')/tag
    if arm in PROBE:return Path('output/jp14/steps_probe')/tag
    return OUT/tag


def read(arm,tag):
    return np.load(folder(arm,tag)/(arm+'.npy'),allow_pickle=False)


@torch.inference_mode()
def evaluate(extra):
    lp=Scorers(None,True).lp
    rows={}
    for tag,seed in cases(SITES):
        front=tag.endswith('-front')
        truth=np.load(DATA/tag/'reference.npy') if front else read('official2',tag)
        with np.load(DATA/tag/'scene.npz') as f:
            scene={k:f[k] for k in ('valid','motion','warp')}
        rows[tag]={}
        for arm in PRIOR+PROBE+extra:
            x=read(arm,tag)
            stat=json.loads((folder(arm,tag)/(arm+'.json')).read_text())
            if stat['seed']!=seed or x.shape!=truth.shape or stat['frames']!=len(truth):
                raise ValueError((arm,tag))
            metric=score(x,truth,lp) if front else evaluate_chase(x,scene,truth,lp)
            if arm!='v10_decoder':
                metric['seconds']=stat['seconds']
            for k in ('baseline_mae','max_error','oracle_mae','different_values'):
                if k in stat:metric[k]=stat[k]
            rows[tag][arm]=metric
    table={}
    for arm in PRIOR+PROBE+extra:
        pairs=[(tag,data[arm]) for tag,data in rows.items()]
        entry=dict(front=means([r for t,r in pairs if t.endswith('-front')]),
                   chase=means([r for t,r in pairs if not t.endswith('-front')]))
        if arm!='v10_decoder':
            entry['fps']=37*len(pairs)/sum(r['seconds'] for _,r in pairs)
        table[arm]=entry
        v=entry['front']
        print(f"{arm:18s} lpips={v['lpips']:.4f} mae={v['mae']:.2f} corners={v['corners']:.2f} "
              f"delta={v['delta']:.2f} fps={entry.get('fps',float('nan')):.2f} "
              f"chase_vs_empty2={entry['chase']['to_official_lpips']:.4f}")
    return dict(resolution=[320,192],frames_per_clip=37,front_truth='excluded camera',
                chase_reference='upstream with empty prompt, not ground truth',
                fps_scope='222 output frames / rendering seconds, projected inputs, warm weights, no video IO',
                mean=table,rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extra',nargs='*',default=[])
    parser.add_argument('--out',type=Path,default=Path('benchmarks/v15.json'))
    args=parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    result=evaluate(args.extra)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
