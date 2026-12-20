"""Fit and replay 2->1 PSR heads through the official pipeline, with a real 17-frame prefix."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from rvr.official.official_checkout import upstream
from rvr.official.v15 import load_aligned
from rvr.training.psr19 import capture, fit
from rvr.training.v16_pairs import clips

OUT = Path("output/v20/psr")


def replay(pipe, kwargs, delta, noise):
    """One physical evaluation. Apply the learned residual at the output projection."""
    import torch.nn.functional as F

    seen = []

    def add(_, args, out):
        if delta is None:
            return out
        return (out.float() + F.linear(args[0].float(), delta.T)).to(out)

    # The output linear is called exactly once on every DiT evaluation.
    hook = pipe.dit.head.head.register_forward_hook(add)
    orig = pipe.dit.denoise

    def counted(x, *args, **kw):
        seen.append(x.clone())
        return orig(x, *args, **kw)

    from unittest.mock import patch

    try:
        torch.cuda.synchronize()
        t = perf_counter()
        with patch.object(pipe.dit, "denoise", counted):
            pred = pipe(**dict(kwargs, steps=1))
        torch.cuda.synchronize()
        ms = (perf_counter() - t) * 1000
        if len(seen) != 1 or not torch.equal(seen[0], noise):
            raise RuntimeError("Unmatched starting noise or denoise count")
        return pred, ms
    finally:
        hook.remove()


@torch.inference_mode()
def run():
    from driverender.streaming import video_frames, video_tensor

    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    pipe, prompt = load_aligned(Path(os.environ["DR_OFFICIAL"]))
    train = [r for r in clips("train") if r[0].endswith("-front")]
    val = [r for r in clips("valid") if r[0].endswith("-front")]
    if len(train) != 3 or len(val) != 2 or set(r[0] for r in train) & set(r[0] for r in val):
        raise ValueError("Unexpected scene split")
    pairs = []
    for offset in (0, 100000, 200000, 300000):
        for name, path, seed, _ in train:
            x, y = capture(pipe, prompt, path, name, seed + offset)[:2]
            pairs.append((x, y))
            print("fit", name, seed + offset, len(x), flush=True)
    heads = {"raw": None, "old": fit(pairs[:3]), "new": fit(pairs)}
    save_file({"delta_weight": heads["new"].T.cpu().contiguous()}, str(OUT / "head.safetensors"))
    result = {}
    for offset in (0, 400000):
        for name, path, seed, _ in val:
            kw = {}

            def tap(mod, args, kwargs):
                kw.update(kwargs)

            hook = pipe.register_forward_pre_hook(tap, with_kwargs=True)
            try:
                _, _, noise, v, teacher, gt = capture(pipe, prompt, path, name, seed + offset)
            finally:
                hook.remove()
            predictions = {"teacher": (teacher, None)}
            for k, a in heads.items():
                predictions[k] = replay(pipe, kw, a, noise)
            key = name + "-" + str(offset)
            row = {}
            vae = pipe.vae
            vae.clear_cache()
            prefix = vae.streaming_encode(video_tensor(gt[:17], pipe), include_head=True)
            for k, (pred, ms) in predictions.items():
                vae.clear_cache()
                vae.streaming_decode(prefix)
                video = video_frames(vae.streaming_decode(pred.to(teacher)))
                if video.shape != gt[17:].shape:
                    raise ValueError("Wrong video length")
                np.save(OUT / (key + "-" + k + ".npy"), video)
                row[k] = dict(
                    mse=float((pred.float() - teacher.float()).square().mean()),
                    mae=float(np.abs(video.astype("f") - gt[17:]).mean()),
                    ms=ms,
                )
                vae.clear_cache()
            print(key, row, flush=True)
            result[key] = row
            (OUT / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    upstream(Path(os.environ["DR_OFFICIAL"]))
    run()
