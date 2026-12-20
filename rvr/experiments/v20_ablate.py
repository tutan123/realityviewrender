"""Matched, offline V18 controls. Separate the DiT, VAE and RGB changes."""

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from infer import load_vae, scale_params
from rvr.core.short_window import encode, last_three
from rvr.core.stream_render import CausalVideo
from rvr.core.tiny_wan import TinyVideo
from rvr.experiments.audit_replay import ROOT as AUDIT
from rvr.experiments.audit_replay import context
from rvr.experiments.compare_official18 import (
    RUN,
    TINY,
    Predictor,
    Session,
    attach,
    conditions,
)
from rvr.live.v18_detail import fuse_current, hybrid
from rvr.training.v16_pairs import clips

OUT = Path("output/v20")
SITES = ("jp1341", "jp15367", "jp2144", "jp3525-front", "jp18277-front")


def inputs(name):
    if name.endswith("-front"):
        _, path, seed, _ = next(r for r in clips("valid") if r[0] == name)
    else:
        path = Path("tmp/base15/scenes/stream/follow") / name / "scene.npz"
        seed = 57000 + int(name[2:])
    _, d = conditions(path)
    times = list(range(37)) if name == "jp1341" else list(range(0, 37, 4))
    return seed, d, times


class WanStills:
    def __init__(self, vae):
        self.vae = vae
        self.mean, self.std = scale_params(vae)

    def reference(self, images):
        x = torch.from_numpy(np.ascontiguousarray(images)).cuda().permute(0, 3, 1, 2)[:, :, None]
        dist = self.vae.encode((x.float() / 127.5 - 1).to(torch.bfloat16)).latent_dist
        return ((dist.mode().float() - self.mean) / self.std).squeeze(2).transpose(0, 1)[None]


def player(session, seed, data, times, arm, vae=None):
    if arm not in ("base", "zero", "history", "rollzero", "full", "wan_enc", "both", "repair"):
        raise ValueError(arm)
    state = Predictor(session, seed)
    codec = WanStills(vae) if arm in ("wan_enc", "both") else state.codec
    dec = CausalVideo(vae) if arm in ("base", "both") and vae is not None else None
    frames = {arm: []}
    if dec and arm == "base":
        frames.update(tiny=[], wan=[])
    times_ms = []
    for i, t in enumerate(times):
        d = context(data, t)
        obs = [d[k][-1] for k in ("warp", "valid", "motion")]
        z = state.template[:, :, i % 5 : i % 5 + 1].contiguous()
        torch.cuda.synchronize()
        start = perf_counter()
        p = encode(codec, d, 3, z, session.text, True)
        if arm in ("zero", "rollzero"):
            p["rays"][:, : 3 * (z.shape[-1] // 2) * (z.shape[-2] // 2)] = 0
        pred = session.net.sample(
            state.history,
            z,
            p["geometry"],
            p["mask"],
            p["refs"],
            p["text"],
            p["rays"],
            [1.0, 0.0],
            "post",
            False,
            "last" if arm == "full" else "thin",
        )
        if arm in ("history", "rollzero"):
            state.history = last_three(state.history, pred.to(z))
        if arm == "both":
            rgb = fuse_current(dec.pull(pred)[-1], *obs)
        else:
            x = state.codec.pull(pred)[-1]
            fresh = TinyVideo(session.tiny).pull(pred)[-1]
            rgb = hybrid(x, fresh, *obs)
        frames[arm].append(rgb)
        torch.cuda.synchronize()
        times_ms.append((perf_counter() - start) * 1000)
        if dec and arm == "base":
            # Same latent tensor, causal caches maintained independently. No high-pass on either arm.
            frames["tiny"].append(fuse_current(x, *obs))
            frames["wan"].append(fuse_current(dec.pull(pred)[-1], *obs))
    return {k: np.stack(v) for k, v in frames.items()}, times_ms


def session():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    s = Session(2, TINY, True)
    attach(s, RUN / "endpoint.safetensors")
    return s


@torch.inference_mode()
def run():
    s = session()
    vae = load_vae()
    for name in SITES:
        dest = OUT / name
        dest.mkdir(parents=True, exist_ok=True)
        seed, d, ts = inputs(name)
        stats = {}
        for arm in ("base", "history", "zero", "rollzero", "full", "wan_enc", "both"):
            result, ms = player(s, seed, d, ts, arm, vae)
            if arm == "base":
                old = (
                    AUDIT / (name + ".npy")
                    if name == "jp1341"
                    else Path("output/compare18") / name / "hybrid.npy"
                )
                if old.exists():
                    np.testing.assert_array_equal(np.load(old), result[arm])
            for k, a in result.items():
                np.save(dest / (k + ".npy"), a)
            stats[arm] = ms
            print(name, arm, len(ts), round(float(np.median(ms[1:])), 1), flush=True)
        (dest / "timing.json").write_text(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    run()
