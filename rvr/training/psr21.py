"""Two separate PSR residuals for the first and continuation follow windows.
Keep the teacher's VAE, C2W, masks, seed and source references. No test trip enters fit.
"""

import os
from pathlib import Path
from unittest.mock import patch

import cv2
import torch
from safetensors.torch import save_file

from rvr.official.japan_official import front_refs
from rvr.official.official_checkout import upstream
from rvr.official.v15 import load_aligned, prepared
from rvr.training.fit_endpoint import pack_output
from rvr.training.psr19 import fit, velocity
from rvr.training.v16_pairs import conditions

TRAIN = ("jp15367", "jp2144")
VALID = ("jp1341", "jp3525", "jp18277")
OUT = Path("output/v21")
CACHE = Path("tmp/v21")
OFFSETS = (0, 100000, 200000, 300000, 500000, 600000)


def source(name):
    if name in ("jp3525", "jp18277"):
        return CACHE / "scenes/stream/follow_wide" / name / "scene.npz"
    return Path("tmp/base15/scenes/stream/follow") / name / "scene.npz"


def seed_for(name):
    return 57000 + int(name[2:])


def windows(pipe, prompt, path):
    from driverender.rollout import camera_tokens, prepared_window
    from driverender.streaming import video_tensor

    d, src = conditions(path)
    if d["valid"].shape != (37, 192, 320):
        raise ValueError("Expected 37 320x192 frames")
    obs = prepared(d)
    vae = pipe.vae
    plan = ((0, 17), (17, 37))
    refs = [front_refs(pipe, src, a, b) for a, b in plan]
    kv = pipe.dit.prepare_text(pipe.encode_prompt(prompt))
    vae.clear_cache()
    result = []
    try:
        for (lo, hi), (ref, rays) in zip(plan, refs, strict=True):
            rgb, alpha, motion, k, poses = prepared_window(obs, lo, hi)
            z = vae.streaming_encode(video_tensor(rgb, pipe), include_head=lo == 0)
            ix = slice(0 if lo == 0 else 3, None, 4)
            cam = camera_tokens(pipe, k[ix], poses[ix], 192, 320, pipe.device)
            result.append(
                dict(
                    points=z,
                    alpha=alpha,
                    motion=motion,
                    camera=cam,
                    references=ref,
                    reference_camera=rays,
                    text_kv=kv,
                    sampler="euler",
                )
            )
    finally:
        vae.clear_cache()
    return result


def one_step(pipe, kw, delta):
    calls = []

    def correct(mod, args, out):
        calls.append(1)
        return (out.float() + torch.nn.functional.linear(args[0].float(), delta)).to(out)

    hook = pipe.dit.head.head.register_forward_hook(correct)
    try:
        pred = pipe(**kw, steps=1)
    finally:
        hook.remove()
    if len(calls) != 1:
        raise ValueError("Wrong evaluation count")
    return pred


def target_pair(pipe, kw):
    """Use the first denoising evaluation's features and the matched two-step endpoint."""
    dit = pipe.dit
    first = []
    inputs = []
    denoise = dit.denoise

    def tap(z, t, *a):
        v = denoise(z, t, *a)
        if not first:
            first.extend([z.clone(), v.clone()])
        return v

    def features(mod, args):
        if not inputs:
            inputs.append(args[0].clone())

    hook = dit.head.head.register_forward_pre_hook(features)
    try:
        with patch.object(dit, "denoise", tap):
            target = pipe(**kw, steps=2)
    finally:
        hook.remove()
    if len(pipe.scheduler.timesteps) != 2 or float(pipe.scheduler.timesteps[0]) != 1000:
        raise ValueError("Expected two-step teacher")
    x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
    noise, v = first
    y = pack_output(velocity(noise, target) - v.float())
    if len(x) != 1200 or len(y) != 1200:
        raise ValueError("Wrong training grid")
    return target, (x, y)


def state(z):
    if z.ndim != 5 or z.shape[2] != 5:
        raise ValueError("Need five latents")
    return z[:, :, -3:]


def solve(pairs):
    return fit(pairs).T.contiguous()


@torch.inference_mode()
def train():
    if set(TRAIN) & set(VALID):
        raise ValueError("Overlapping sites")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    pipe, prompt = load_aligned(Path(os.environ["DR_OFFICIAL"]), stream_weights=True)
    cases = []
    first = []
    for name in TRAIN:
        a, b = windows(pipe, prompt, source(name))
        for offset in OFFSETS:
            seed = seed_for(name) + offset
            kw = dict(a, seed=seed, history=None)
            t, pair = target_pair(pipe, kw)
            first.append(pair)
            cases.append((name, kw, b, t))
            print("first", name, seed, flush=True)
    initial = solve(first)
    continuation = []
    teacher_hist = []
    for name, kw, b, t in cases:
        pred = one_step(pipe, kw, initial)
        _, pair = target_pair(pipe, dict(b, history=state(pred), seed=kw["seed"]))
        continuation.append(pair)
        _, pair = target_pair(pipe, dict(b, history=state(t), seed=kw["seed"]))
        teacher_hist.append(pair)
        print("continue", name, kw["seed"], flush=True)
    weights = dict(first=initial, self_history=solve(continuation), teacher_history=solve(teacher_hist))
    save_file(
        {k: v.cpu() for k, v in weights.items()},
        str(OUT / "follow.safetensors"),
        metadata=dict(protocol="psr21", sites=",".join(TRAIN)),
    )
    print("trained", len(cases), flush=True)


if __name__ == "__main__":
    upstream(Path(os.environ["DR_OFFICIAL"]))
    train()
