"""Replay the same change twice, holding each generator and its seed fixed."""

import os
import sys
from pathlib import Path

import numpy as np
import torch

from rvr.experiments.audit_replay import controls
from rvr.experiments.v20_ablate import OUT, inputs, player, session
from rvr.geometry.v20_projection import apply_patch
from rvr.official.v15 import load_aligned, render
from rvr.training.v16_pairs import conditions


@torch.inference_mode()
def run(teacher):
    torch.set_num_threads(3)
    if teacher:
        pipe, prompt = load_aligned(Path(os.environ["DR_OFFICIAL"]))
    else:
        s = session()
    for site in ("jp1341", "jp15367", "jp2144"):
        seed, original = controls(site)
        folder = OUT / site
        if teacher:
            data, _ = conditions(Path("tmp/base15/scenes/stream/follow") / site / "scene.npz")
            if site == "jp1341":
                check, _ = render(pipe, prompt, data, seed)
                np.testing.assert_array_equal(check, original[0])
            fixed = apply_patch(data, folder)
            rgb, stats = render(pipe, prompt, fixed, seed)
            np.save(folder / "teacher.npy", rgb)
            print(site, stats["seconds"], flush=True)
        else:
            key, d, ts = inputs(site)
            if seed != key:
                raise ValueError("Unmatched seed")
            rgb, t = player(s, key, apply_patch(d, folder), ts, "repair")
            np.save(folder / "repair.npy", rgb["repair"])
            print(site, len(ts), np.median(t), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] not in (["teacher"], ["student"]):
        raise ValueError("Choose teacher or student")
    run(sys.argv[1] == "teacher")
