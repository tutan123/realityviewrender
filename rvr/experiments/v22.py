"""Controlled V22 two-step inference, with and without V21's first-sigma residual."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from rvr.official.v15 import load_aligned, render
from rvr.official.v21 import generate
from rvr.training.psr21 import OUT as OLD
from rvr.training.psr21 import VALID, seed_for, source
from rvr.training.v16_pairs import conditions

OUT = Path("output/v22")
ARMS = ("plain", "teacher", "v21", "v22")
FRONT = Path("tmp/base15/scenes/stream/front")


def residual_key(call):
    """Only the first evaluation of each window has the trained noise level."""
    return ("first", None, "self_history", None)[call]


@torch.inference_mode()
def run_arm(pipe, prompt, d, src, seed, weights, arm):
    if arm == "v21":
        return generate(pipe, prompt, d, src, seed, weights, arm)
    if arm in ("plain", "teacher", "raw1"):
        return render(
            pipe, prompt, d, seed, steps=1 if arm == "raw1" else 2, refs=None if arm == "plain" else src
        )
    if arm != "v22" or d["valid"].shape != (37, 192, 320):
        raise ValueError("Expected v22 with 37 320x192 frames")
    calls = []

    def correct(mod, args, out):
        k = residual_key(len(calls))
        calls.append(k)
        if k:
            return (out.float() + torch.nn.functional.linear(args[0].float(), weights[k])).to(out)

    hook = pipe.dit.head.head.register_forward_hook(correct)
    try:
        frames, stats = render(pipe, prompt, d, seed, steps=2, refs=src)
    finally:
        hook.remove()
    if len(calls) != 4:
        raise RuntimeError("Expected two calls per window")
    stats["residuals"] = calls
    return frames, stats


def verify_pixels(x,path):
    old = np.load(path, mmap_mode="r")
    if x.shape != old.shape or x.dtype != old.dtype or any(
            not np.array_equal(a,b) for a,b in zip(x,old,strict=True)):
        raise ValueError(f"Pixel mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", action="store_true", help="Run held-out real front view controls")
    parser.add_argument("--official", type=Path, default=os.getenv("DR_OFFICIAL"))
    parser.add_argument("--scene", type=Path, help="Instead render one prepared follow scene")
    parser.add_argument("--arm", choices=ARMS + ("raw1",), default="v22")
    parser.add_argument("--seed", type=int, default=58341)
    parser.add_argument("--out", type=Path, default=OUT / "demo.mp4")
    a = parser.parse_args()
    if not a.official:
        parser.error("Set DR_OFFICIAL or supply --official")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    # Prepare the larger native projection arrays before allocating the GPU model.
    sites = VALID[1:] if a.front else VALID
    prepared = {site:conditions(FRONT/site/'scene.npz' if a.front else source(site)) for site in sites} if not a.scene else {}
    pipe, prompt = load_aligned(a.official, stream_weights=True)
    weights = (
        load_file(str(OLD / "follow.safetensors"), device="cuda")
        if not a.scene or a.arm in ("v21", "v22")
        else {}
    )
    if a.scene:
        from rvr.media.japan_media import movie

        x, m = run_arm(pipe, prompt, *conditions(a.scene), a.seed, weights, a.arm)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        movie(a.out, iter(x), 10)
        print(m)
        return
    for site in sites:
        folder = OUT / (site + "-front" if a.front else site)
        folder.mkdir(parents=True, exist_ok=True)
        d, src = prepared.pop(site)
        if a.front:
            truth = np.load(Path("tmp/cross/scenes") / (site + "-front") / "reference.npy")
            if np.array_equal(truth, src["rgb"]):
                raise ValueError("Reference leakage")

        def replay(key, check=False):
            x, stats = run_arm(pipe, prompt, d, src, seed_for(site), weights, key)
            file = folder / (key + ".npy")
            if check:
                verify_pixels(x,file)
            else:
                if not a.front and key in ("plain", "v21", "teacher"):
                    verify_pixels(x,OLD/site/(key+".npy"))
                np.save(file, x)
            print(folder.name, key, round(stats["seconds"], 3), flush=True)
            return {k: stats[k] for k in ("first", "seconds", "peak_mib", "sigmas")}

        first = {key: replay(key) for key in ARMS + ("raw1",)}
        (folder / "first.json").write_text(json.dumps(first, indent=2))
        if not a.front and site == VALID[0]:
            times = {k: [] for k in ARMS}
            order = []
            for i in (0, 1, 2, 3):
                order.append(ARMS[i:] + ARMS[:i])
                for k in order[-1]:
                    times[k].append(replay(k, True))
            report = dict(
                site=site,
                seed=seed_for(site),
                frames=37,
                resolution=[320, 192],
                device=torch.cuda.get_device_name(0),
                order=order,
                times=times,
            )
            Path("benchmarks/compare22.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
