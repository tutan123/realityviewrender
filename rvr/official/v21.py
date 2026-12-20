"""Follow-view experiments on two consecutive windows of a prepared 37-frame scene."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from rvr.official.japan_official import save
from rvr.official.v15 import load_aligned, render
from rvr.training.psr21 import OUT
from rvr.training.v16_pairs import conditions

MODES = {
    "teacher": ("teacher", "teacher"),
    "v20": ("old", "old"),
    "v21": ("first", "self_history"),
    "teacher_then_v21": ("teacher", "teacher_history"),
    "v21_then_teacher": ("first", "teacher"),
}


@torch.inference_mode()
def generate(pipe, prompt, target, src, seed, weights, mode):
    """Keep the V15 encoder/decoder loop intact. Select the residual by window, never by frame ID."""
    if target["valid"].shape != (37, 192, 320):
        raise ValueError("Only 37 compact frames tested")
    plan = MODES[mode]
    applied = []
    calls = []

    def select(mod, args, kwargs):
        window = len(applied)
        if window >= 2 or (kwargs["history"] is None) != (window == 0):
            raise ValueError("Unexpected history or window count")
        key = plan[window]
        applied.append(key)
        return args, dict(kwargs, steps=2 if key == "teacher" else 1)

    def add(mod, args, out):
        key = applied[-1]
        calls.append(key)
        if key != "teacher":
            return (out.float() + torch.nn.functional.linear(args[0].float(), weights[key])).to(out)

    pre = pipe.register_forward_pre_hook(select, with_kwargs=True)
    post = pipe.dit.head.head.register_forward_hook(add)
    try:
        x, stats = render(pipe, prompt, target, seed, refs=src)
    finally:
        post.remove()
        pre.remove()
    nfe = [2 if k == "teacher" else 1 for k in plan]
    if applied != list(plan) or len(calls) != sum(nfe):
        raise RuntimeError("Window plan not followed")
    stats.update(
        steps=nfe,
        sigmas=[[1.0, 5 / 6, 0.0] if n == 2 else [1.0, 0.0] for n in nfe],
        heads=plan,
        mode=mode,
    )
    return x, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=tuple(MODES), required=True)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    d, src = conditions(args.scene)
    pipe, prompt = load_aligned(args.official, stream_weights=True)
    weights = {}
    if args.mode == "v20":
        path = args.weights or Path("output/v20/psr/head.safetensors")
        weights["old"] = load_file(str(path), device="cuda")["delta_weight"]
    elif args.mode != "teacher":
        weights = load_file(str(args.weights or OUT / "follow.safetensors"), device="cuda")
    x, s = generate(pipe, prompt, d, src, args.seed, weights, args.mode)
    save(args.out.parent, args.out.name, args.mode, x, s)
    from rvr.media.japan_media import movie

    movie(args.out / (args.mode + ".mp4"), iter(x), 10)


if __name__ == "__main__":
    main()
