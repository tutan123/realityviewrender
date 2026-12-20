"""Timed comparison on the exact same input. Three rotated rounds after warmup."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from rvr.official.v15 import load_aligned, render
from rvr.official.v21 import generate
from rvr.training.psr21 import OUT, seed_for, source
from rvr.training.v16_pairs import conditions


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    site = "jp1341"
    pipe, prompt = load_aligned(Path(os.environ["DR_OFFICIAL"]), stream_weights=True)
    weights = load_file(str(OUT / "follow.safetensors"), device="cuda")
    weights["old"] = load_file("output/v20/psr/head.safetensors", device="cuda")["delta_weight"]
    target, src = conditions(source(site))
    seed = seed_for(site)
    keys = ["plain", "teacher", "v20", "v21", "v21_then_teacher"]
    timing = {key: [] for key in keys}

    def replay(key):
        if key == "plain":
            x, m = render(pipe, prompt, target, seed)
        else:
            x, m = generate(pipe, prompt, target, src, seed, weights, key)
        np.testing.assert_array_equal(x, np.load(OUT / site / (key + ".npy")))
        return {k: m[k] for k in ("seconds", "first", "peak_mib")}

    replay("teacher")
    order = []
    for i in (0, 2, 4):
        order.append(keys[i:] + keys[:i])
        for key in order[-1]:
            sample = replay(key)
            timing[key].append(sample)
            print(i, key, round(sample["seconds"], 3), flush=True)
    report = dict(
        site=site,
        seed=seed,
        frames=37,
        resolution=[320, 192],
        order=order,
        device=torch.cuda.get_device_name(0),
        times=timing,
    )
    Path("benchmarks/compare21.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
