"""Cross the first and continuation generators with fixed conditions, including the V20 replay."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from rvr.experiments.audit_replay import controls
from rvr.official.official_checkout import upstream
from rvr.official.v15 import load_aligned
from rvr.official.v21 import MODES, generate
from rvr.training.psr21 import OUT, VALID, one_step, seed_for, source, state, windows
from rvr.training.v16_pairs import conditions


def decode(pipe, first, second):
    from driverender.streaming import video_frames

    vae = pipe.vae
    vae.clear_cache()
    try:
        frames = [video_frames(vae.streaming_decode(z)) for z in (first, second)]
        if [len(a) for a in frames] != [17, 20]:
            raise ValueError("Unexpected decoded window lengths")
        return np.concatenate(frames)
    finally:
        vae.clear_cache()


def compare(pipe, prompt, site, w, prev):
    dest = OUT / site
    dest.mkdir(exist_ok=True, parents=True)
    seed = seed_for(site)
    a, b = windows(pipe, prompt, source(site))
    firsts = {}
    seconds = {}
    rows = {}

    def infer(kw, delta, prev_z=None, refs=True):
        opts = dict(kw, seed=seed, history=None if prev_z is None else state(prev_z))
        if not refs:
            opts.update(references=None, reference_camera=None)
        return pipe(**opts, steps=2) if delta is None else one_step(pipe, opts, delta)

    for key, delta in [("teacher", None), ("v20", prev), ("v21", w["first"]), ("no_ref", prev)]:
        firsts[key] = infer(a, delta, refs=key != "no_ref")
    t = firsts["teacher"]
    h = firsts["v20"]
    q = firsts["v21"]
    for key, z, delta in [
        ("teacher", t, None),
        ("v20", h, prev),
        ("v21", q, w["self_history"]),
        ("no_ref", firsts["no_ref"], prev),
        ("teacher_then_v20", t, prev),
        ("v20_then_teacher", h, None),
        ("teacher_then_v21", t, w["teacher_history"]),
        ("v21_then_teacher", q, None),
        ("v21_teacher_fit", q, w["teacher_history"]),
    ]:
        seconds[key] = infer(b, delta, z, refs=key != "no_ref")
        x = decode(pipe, z, seconds[key])
        if site == "jp1341" and key in ("teacher", "v20"):
            archive = "teacher" if key == "teacher" else "new"
            np.testing.assert_array_equal(x, np.load(f"output/v20/psr/{site}-closed-{archive}.npy"))

        def mse(x, y):
            return float((x.float() - y.float()).square().mean())

        rows[key] = [mse(z, t), mse(seconds[key], seconds["teacher"])]
        np.save(dest / (key + ".npy"), x)
        print(site, key, rows[key], flush=True)
    # Reuse identical decoder state from V20. Change only the three history latents in the DiT.
    swapped = decode(pipe, h, seconds["teacher_then_v20"])
    np.save(dest / "v20_history_only.npy", swapped)
    rows["v20_history_only"] = [rows["v20"][0], rows["teacher_then_v20"][1]]
    # Direct no-reference V15 control, from the same prepared geometry.
    if site == "jp1341":
        np.save(dest / "plain.npy", controls(site)[1][0])
    else:
        first = infer(a, None, refs=False)
        base = decode(pipe, first, infer(b, None, first, False))
        np.save(dest / "plain.npy", base)
    (dest / "mse.json").write_text(json.dumps(rows, indent=2))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    pipe, prompt = load_aligned(Path(os.environ["DR_OFFICIAL"]), stream_weights=True)
    prev = load_file("output/v20/psr/head.safetensors", device="cuda")["delta_weight"]
    w = load_file(str(OUT / "follow.safetensors"), device="cuda")
    for site in VALID:
        compare(pipe, prompt, site, w, prev)
        torch.cuda.empty_cache()
    # Time actual deployment via V15's original streaming VAE, excluding preprojection and I/O.
    site = VALID[0]
    d, src = conditions(source(site))
    weights = dict(w, old=prev)
    record = {}
    for arm in MODES:
        x, s = generate(pipe, prompt, d, src, seed_for(site), weights, arm)
        np.testing.assert_array_equal(x, np.load(OUT / site / (arm + ".npy")))
        record[arm] = {k: s[k] for k in ("steps", "seconds", "first", "peak_mib")}
        print("timed", arm, record[arm], flush=True)
    (OUT / "time.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    upstream(Path(os.environ["DR_OFFICIAL"]))
    main()
