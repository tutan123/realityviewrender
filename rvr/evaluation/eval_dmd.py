"""Paired free-running evaluation after V13 training, without any denoisers at inference."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers
from rvr.evaluation.eval_students import measure
from rvr.training.fit_endpoint import check_pairs
from rvr.core.model import Renderer
from rvr.data.nuscenes_mini import VALID
from rvr.core.stream_render import Session
from rvr.core.student import attach, metadata


@torch.no_grad()
def fresh_view(base):
    """Share immutable weights. install() mutates exactly the two copied linears."""
    with torch.device('meta'):
        net = Renderer()
    net.load_state_dict(base.state_dict(), strict=True, assign=True)
    net.blocks[-1].ffn[2] = deepcopy(base.blocks[-1].ffn[2])
    net.head.head = deepcopy(base.head.head)
    return net.eval().requires_grad_(False)


def render(session, folder, target, seed, latent_dir=None):
    frames, latents, mse = [], [], []
    stats = session.render(folder/'scene.npz', target, seed, size=(320,192),
                           one_pass=True, codec_mode='tiny', variant='thin',
                           on_chunk=lambda start,rgb: frames.append(rgb),
                           on_latent=latents.append if latent_dir else None)
    if stats['nfe'] != 1:
        raise ValueError('Expected one network evaluation per window')
    for i,x in enumerate(latents):
        teacher = load_file(str(latent_dir / f'window_{i:05d}.safetensors'))['terminal']
        mse.append((x.float().cpu() - teacher.float()).square().mean().item())
    rgb = np.concatenate(frames)
    np.save(target.with_suffix('.npy'), rgb)
    timing = dict(frames=len(rgb), seconds=stats['seconds'], fps=stats['generated_fps'],
                  first_window=stats['chunk_ready_seconds'][0], nfe=stats['nfe'])
    return rgb, mse, timing


def summary(rows):
    # Give every (scene, seed) the same weight in each task.
    return {k:float(np.mean([row[k] for row in rows])) for k in rows[0]
            if all(row[k] is not None for row in rows)}


def evaluate(a):
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    arms = dict(v10=a.student, endpoint=a.run/'endpoint.safetensors', dmd=a.run/'dmd.safetensors')
    for path in arms.values():
        if metadata(path)['version'] != 'v10':
            raise ValueError('Expected V10-compatible adapters')
    a.out.mkdir(parents=True, exist_ok=False)
    session = Session(2, a.tiny_root, True)
    base = session.net.requires_grad_(False)
    lp = Scorers(None, True).lp if a.lpips else None
    results = {}
    for label, path in arms.items():
        session.net = fresh_view(base)
        attach(session, path)
        row = results[label] = {'mini':{}, 'tokyo':{}, 'timings':{}}
        for scene in VALID:
            folder = a.data/'valid'/scene
            info = json.loads((folder/'info.json').read_text())
            if info['split'] != 'valid' or info['scene'] != scene:
                raise ValueError('Validation split mismatch')
            pairs = folder/'pairs'
            count = check_pairs(pairs)
            with safe_open(str(pairs/'window_00000.safetensors'), framework='pt') as f:
                seed = int(f.metadata()['seed'])
            target = a.out/f'{scene}-{label}.mp4'
            rgb, mse, timing = render(session, folder, target, seed, pairs)
            if len(mse) != count or len(rgb) != info['frames']:
                raise ValueError('Incomplete mini scene')
            row['timings'][scene] = timing
            quality = measure(target, folder/'teacher.mp4', len(rgb), lp)
            row['mini'][scene] = dict(latent_mse=float(np.mean(mse)), **quality)
        row['mini_mean'] = summary(list(row['mini'].values()))
        print(label, row['mini_mean'], flush=True)
        if a.tokyo:
            for name in (1341,15367,2144,4651,1987):
                key = f'jp{name}-front'
                folder = (a.new if name in (4651,1987) else a.cross)/key
                gt = np.load(folder/'reference.npy')
                for j in range(a.seeds):
                    seed = 57000 + name + 100000*j
                    tag = f'{key}-{seed}'
                    rgb, _, timing = render(session, folder, a.out/f'{tag}-{label}.mp4', seed)
                    row['timings'][tag] = timing
                    row['tokyo'][tag] = score(rgb, gt, lp)
            row['tokyo_mean'] = summary(list(row['tokyo'].values()))
            print(label, row['tokyo_mean'], flush=True)
        if a.tesla:
            for tag in ('local-full','passing-full'):
                _, _, timing = render(session, a.new/tag, a.out/f'{tag}-{label}.mp4', 42)
                row['timings'][tag] = timing
        (a.out/'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', type=Path, default=Path('output/v10/v10.safetensors'))
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tiny-root', type=Path, default=Path('tmp/bench6/taehv'))
    p.add_argument('--data', type=Path, default=Path('tmp/v9/six'))
    p.add_argument('--cross', type=Path, default=Path('tmp/cross/scenes'))
    p.add_argument('--new', type=Path, default=Path('tmp/v12/scenes'))
    p.add_argument('--lpips', action='store_true')
    p.add_argument('--tokyo', action='store_true')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--tesla', action='store_true', help='Also replay the two local V12 Tesla scenes')
    args = p.parse_args()
    if args.seeds < 1:
        p.error('At least one seed required')
    evaluate(args)
