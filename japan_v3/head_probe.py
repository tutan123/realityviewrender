"""Paired Pi3X forward benchmark on one real six-camera window."""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from realityview.preprocessing import cameras, pi3x

from .data import read, write
from .geometry import configure_depth, register, settings


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--larger", type=int, default=12)
    opt = parser.parse_args()
    a = SimpleNamespace(**read(opt.run / "experiment.json")["options"])
    for name in ("out", "data", "pi3x"):
        setattr(a, name, Path(getattr(a, name)))
    if (
        opt.run.resolve() != a.out
        or opt.out.exists()
        or not a.head_batch < opt.larger <= a.window * 6
    ):
        parser.error(
            "Check run location and select a new output and larger batch <= views"
        )
    with ExitStack() as stack:
        register(stack)
        configure_depth(a, stack)
        scene, _, poses, _, maps = cameras.scene_cameras(settings(a), a.scene, False)
        n = a.window
        k = np.tile(np.stack([m["k"] for m in maps]).astype(np.float32), (n, 1, 1))
        rgb = [
            cameras.read_rgb(scene, t, c, m)
            for t in range(n)
            for c, m in enumerate(maps)
        ]
        model = pi3x.load_model(a.pi3x, "cuda")

        def forward():
            return pi3x.predict(model, rgb, poses[:n].reshape(-1, 4, 4), k)

        small, large = a.head_batch, opt.larger
        ref = None
        rows = []
        for size in (small, large, large, small):
            a.head_batch = size
            torch.cuda.empty_cache()
            forward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = forward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if ref is None:
                ref = result
            delta = [np.abs(x - y) for x, y in zip(ref, result, strict=True)]
            row = {
                "batch": size,
                "seconds": elapsed,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
                "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "depth_mae": float(delta[0].mean()),
                "depth_max": float(delta[0].max()),
                "confidence_mae": float(delta[1].mean()),
                "intrinsics_max": float(delta[2].max()),
            }
            rows.append(row)
            print(row, flush=True)
        write(opt.out, {"scene": a.scene, "views": len(rgb), "rows": rows})


if __name__ == "__main__":
    main()
