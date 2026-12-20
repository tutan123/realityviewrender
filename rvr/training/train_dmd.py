"""V13: single-window, single-noise-level DMD experiment on the V10 student.

The released few-step model is a proxy for the unavailable training teacher.
Only the auxiliary velocity residual and two V10 tails are optimized. The
endpoint-only control and DMD arm each roll out their own detached histories.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from rvr.training.fit_endpoint import pack_output
from rvr.core.student import metadata, prepare, write_adapter
from rvr.training.teacher_pairs import load_pair
from rvr.training.train_student import Tail, capture, training_set, unpatchify


@torch.no_grad()
def flow_sample(clean, noise, sigma):
    if clean.shape != noise.shape or not 0 < sigma < 1:
        raise ValueError('Expected matching latents and an interior noise level')
    return torch.lerp(clean.float(), noise.float(), sigma), noise.float() - clean.float()


@torch.no_grad()
def direction(sample, teacher_clean, auxiliary_clean):
    """DriveRender Eq. 10. Normalize per example, detach all score paths."""
    if teacher_clean.shape != sample.shape or auxiliary_clean.shape != sample.shape:
        raise ValueError('Unmatched DMD targets')
    dims = tuple(range(1, sample.ndim))
    norm = (sample.float() - teacher_clean.float()).abs().mean(dims, keepdim=True)
    return (auxiliary_clean.float() - teacher_clean.float()) / norm.clamp_min(1e-6)


def surrogate(sample, update):
    if sample.shape != update.shape:
        raise ValueError('Unmatched update')
    return F.mse_loss(sample, (sample - update).detach())


def step(module, optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


@torch.no_grad()
def student_view(teacher, cfg):
    # Assign shared frozen storage to a distinct module tree. Folding replaces
    # modules in that tree only. Never merge LoRA into shared tensors.
    from rvr.core.model import Renderer
    with torch.device('meta'):
        net = Renderer()
    net.load_state_dict(teacher.state_dict(), strict=True, assign=True)
    net.eval().requires_grad_(False)
    prepare(net, cfg)
    if (net.blocks[0].self_attn.q.weight.data_ptr() != teacher.blocks[0].self_attn.q.weight.data_ptr()
            or hasattr(teacher, 'fixed_e') or not hasattr(net, 'fixed_e')):
        raise RuntimeError('Unexpected sharing or timestep configuration')
    return net


@torch.no_grad()
def denoise(teacher, pair, history, noisy, sigma):
    """One frozen full-context pass provides both denoisers' features."""
    inputs = []
    layer = teacher.head.head
    hook = layer.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
    try:
        clean = teacher.sample(history, noisy, pair['geometry'], pair['mask'],
                               pair['refs'], pair['text'], pair['rays'],
                               [sigma, 0.], 'post', False, 'last')
    finally:
        hook.remove()
    if len(inputs) != 1:
        raise RuntimeError('Expected one denoising forward')
    return clean, inputs[0].flatten(0, 1).float()


def fit_auxiliary(teacher, aux, optimizer, pair, history, sample, sigma, rng):
    # Independent noise on each visit. No gradients reach the student.
    eps = torch.randn(sample.shape, device=sample.device, generator=rng)
    noisy, target = flow_sample(sample, eps, sigma)
    clean, h = denoise(teacher, pair, history.detach(), noisy, sigma)
    base_v = pack_output((noisy - clean) / sigma)
    target_v = pack_output(target)
    loss = F.mse_loss(base_v + aux(h), target_v)
    step(aux, optimizer, loss)
    return loss.item()


@torch.no_grad()
def score_update(teacher, aux, pair, history, sample, sigma, rng):
    eps = torch.randn(sample.shape, device=sample.device, generator=rng)
    noisy, target = flow_sample(sample, eps, sigma)
    real, h = denoise(teacher, pair, history, noisy, sigma)
    fake = real - sigma * unpatchify(aux(h), real)
    g = direction(sample, real, fake)
    # This fresh draw was not seen in fit_auxiliary.
    base = F.mse_loss((noisy - real) / sigma, target).item()
    adapted = F.mse_loss((noisy - fake) / sigma, target).item()
    return g, base, adapted


def optimizer(tail, lr):
    return torch.optim.AdamW([{'params': [tail.a, tail.b], 'lr': lr},
                              {'params': [tail.weight, tail.bias], 'lr': .05 * lr}],
                             weight_decay=.01)


def generate(net, tail, cond, history):
    h, ff, _ = capture(net, cond, history, 'thin')
    v = unpatchify(tail(h, ff), cond['noise'])
    return cond['noise'].float() - v


@torch.no_grad()
def batches(clip, tiny):
    from rvr.core.stream_render import windows, resize_scene
    from rvr.core.tiny_wan import TinyVideo
    label, scene, folder, count = clip
    with np.load(scene) as data:
        d = resize_scene(dict(data), (320, 192))
    segments = list(windows(len(d['warp']), 5))
    if len(segments) != count:
        raise ValueError(f'Length mismatch in {label}')
    encoder = TinyVideo(tiny)
    for i, (_, start, end) in enumerate(segments):
        p = load_pair(folder, i, 'cuda')
        cond = dict(p, geometry=encoder.push(d['warp'][start:end]),
                    refs=encoder.reference(d['rgb'][[start, end - 1]]))
        if cond['geometry'].shape != p['noise'].shape:
            raise ValueError('Student and teacher grids differ')
        yield i, p, cond


def run(a):
    from infer import ROOT, Renderer
    from rvr.core.tiny_wan import load_tiny
    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = torch.Generator(device='cuda').manual_seed(a.seed + 1)
    cfg = metadata(a.student)
    if cfg['version'] != 'v10':
        raise ValueError('Use a V10 adapter, not a packed model')
    clips = training_set(a.data, None)
    random.Random(a.seed).shuffle(clips)
    clips = clips[:a.scenes]
    a.out.mkdir(parents=True, exist_ok=False)
    teacher = Renderer.load(ROOT/'1.3b_2step.safetensors').requires_grad_(False)
    net = student_view(teacher, cfg)
    tiny = load_tiny(a.tiny_root).requires_grad_(False)
    init = load_file(str(a.student), device='cuda')
    tail = Tail(net, len(init['a']))
    if set(init) != set(dict(tail.named_parameters())):
        raise ValueError('Incomplete V10 adapter')
    tail.load_state_dict({**tail.state_dict(), **init}, strict=True)
    control = deepcopy(tail)
    opt, ctrl_opt = optimizer(tail, a.lr), optimizer(control, a.lr)
    aux = nn.Linear(tail.weight.shape[1], tail.weight.shape[0], device='cuda')
    nn.init.zeros_(aux.weight)
    nn.init.zeros_(aux.bias)
    aux_opt = torch.optim.AdamW(aux.parameters(), lr=a.aux_lr)
    records, warm = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for clip in clips[:a.warmup]:
        _, p, cond = next(batches(clip, tiny))
        with torch.no_grad():
            sample = generate(net, tail, cond, p['history'])
        warm.append(fit_auxiliary(teacher, aux, aux_opt, p, p['history'], sample, a.sigma, rng))
        print('aux warmup', clip[0], warm[-1], flush=True)
    for clip in clips:
        history = ctrl_hist = None
        for i, p, cond in batches(clip, tiny):
            if i == 0:
                history = ctrl_hist = p['history']
            sample = generate(net, tail, cond, history)
            plain = generate(net, control, cond, ctrl_hist)
            if not records:
                torch.testing.assert_close(sample, plain, rtol=0, atol=0)
            aux_losses = [fit_auxiliary(teacher, aux, aux_opt, p, history, sample.detach(),
                                        a.sigma, rng) for _ in range(a.ratio)]
            g, base, adapted = score_update(teacher, aux, p, history, sample.detach(), a.sigma, rng)
            anchor = F.mse_loss(sample, p['terminal'])
            match = surrogate(sample, g)
            ctrl_loss = F.mse_loss(plain, p['terminal'])
            history = sample.detach()[:, :, -3:].contiguous()
            ctrl_hist = plain.detach()[:, :, -3:].contiguous()
            step(control, ctrl_opt, ctrl_loss)
            step(tail, opt, anchor + a.weight * match)
            row = dict(scene=clip[0], window=i, endpoint=anchor.item(), control=ctrl_loss.item(),
                       auxiliary=aux_losses, base_flow=base, learned_flow=adapted,
                       dmd_rms=g.square().mean().sqrt().item())
            records.append(row)
            print('trained', len(records), row, flush=True)
            if a.limit and len(records) >= a.limit:
                break
        if a.limit and len(records) >= a.limit:
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError('Unexpected teacher gradient')
    distance = sum((p.detach() - q.detach()).square().sum().item()
                   for p, q in zip(tail.parameters(), control.parameters())) ** .5
    if not distance > 0 or not all(torch.isfinite(p).all() for model in (tail, control, aux)
                                   for p in model.parameters()):
        raise FloatingPointError('Missing DMD effect or non-finite weights')
    result = dict(method='single-window single-sigma proxy DMD + endpoint', seed=a.seed,
                  generator_steps=len(records), control_steps=len(records),
                  auxiliary_steps=len(warm) + len(records)*a.ratio, warmup=warm,
                  sigma=a.sigma, weight=a.weight, ratio=a.ratio, lr=a.lr, aux_lr=a.aux_lr,
                  student_parameters=sum(p.numel() for p in tail.parameters()),
                  auxiliary_parameters=sum(p.numel() for p in aux.parameters()),
                  teacher_parameters=sum(p.numel() for p in teacher.parameters()),
                  device=torch.cuda.get_device_name(), seconds=elapsed,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  adapter_l2_vs_control=distance, records=records)
    for name, model in [('dmd', tail), ('endpoint', control)]:
        write_adapter(a.out/(name+'.safetensors'), cfg, dict(model.named_parameters()))
    save_file({k:v.detach().cpu() for k,v in aux.named_parameters()}, a.out/'aux.safetensors')
    (a.out/'train.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k!='records'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', type=Path, default=Path('output/v10/v10.safetensors'))
    p.add_argument('--tiny-root', type=Path, default=Path('tmp/bench6/taehv'))
    p.add_argument('--data', type=Path, default=Path('tmp/v9/six'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scenes', type=int, default=8)
    p.add_argument('--warmup', type=int, default=8, help='One first window per selected train scene')
    p.add_argument('--limit', type=int, default=0, help='Cap student updates for smoke tests')
    p.add_argument('--ratio', type=int, default=5)
    p.add_argument('--weight', type=float, default=.25)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--aux-lr', type=float, default=1e-4)
    p.add_argument('--sigma', type=float, default=5/6)
    p.add_argument('--seed', type=int, default=1729)
    args = p.parse_args()
    if (not 0 < args.sigma < 1 or not 1 <= args.scenes <= 8 or args.warmup < 0 or
            args.limit < 0 or args.ratio < 1 or not 0 < min(args.weight, args.lr, args.aux_lr)):
        p.error('Invalid training settings')
    run(args)
