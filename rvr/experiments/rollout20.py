"""Closed-loop 37-frame rollouts. Both windows use the selected sampler, no GT prefix."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from rvr.experiments.audit_replay import controls
from rvr.official.official_checkout import upstream
from rvr.official.v15 import load_aligned, render
from rvr.training.psr20 import OUT
from rvr.training.v16_pairs import clips, conditions


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    pipe, prompt = load_aligned(Path(os.environ["DR_OFFICIAL"]))
    delta = load_file(str(OUT / "head.safetensors"), device="cuda")["delta_weight"]
    cases = [r for r in clips("valid") if r[0].endswith("-front")]
    cases.append(
        ("jp1341", Path("tmp/base15/scenes/stream/follow/jp1341/scene.npz"), controls("jp1341")[0], 2)
    )
    results = {}
    for name, path, seed, _ in cases:
        target, src = conditions(path)
        stats = {}
        for k in ("teacher", "raw", "new"):
            calls = []

            def count(mod, args, out):
                calls.append(1)
                if k == "new":
                    return (out.float() + torch.nn.functional.linear(args[0].float(), delta)).to(out)

            hook = pipe.dit.head.head.register_forward_hook(count)
            n = 2 if k == "teacher" else 1
            try:
                x, s = render(pipe, prompt, target, seed, steps=n, refs=src)
            finally:
                hook.remove()
            if len(calls) != 2 * n or len(x) != 37:
                raise ValueError("Wrong window plan")
            if name == "jp1341" and k == "teacher":
                np.testing.assert_array_equal(x, controls(name)[1][1])
            np.save(OUT / (name + "-closed-" + k + ".npy"), x)
            stats[k] = dict(seconds=s["seconds"], first=s["first"], calls=len(calls))
            print(name, k, stats[k], flush=True)
        results[name] = stats
    (OUT / "closed.json").write_text(json.dumps(results))


if __name__ == "__main__":
    upstream(Path(os.environ["DR_OFFICIAL"]))
    run()
