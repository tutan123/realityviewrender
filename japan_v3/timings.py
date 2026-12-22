"""Report generation-only delivery separately from loading, geometry and encoding."""

import argparse
from pathlib import Path

import numpy as np

from .data import read


def summarize(info):
    times = np.asarray(info.get("available", info.get("times")), dtype=float)
    n = info["frames"]
    elapsed = info["seconds"]
    if (
        times.shape != (n,)
        or n < 2
        or not np.isfinite(times).all()
        or not np.isfinite(elapsed)
        or elapsed <= 0
        or times[0] < 0
        or times[-1] > elapsed
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError("Invalid delivery timestamps")
    gaps = np.diff(times) * 1000
    return {
        "frames": n,
        "seconds": elapsed,
        "fps": n / elapsed,
        "first_s": float(times[0]),
        "p50_ms": float(np.median(gaps)),
        "p95_ms": float(np.percentile(gaps, 95)),
        "max_ms": float(gaps.max()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    for root in p.parse_args().runs:
        print(
            root,
            {k: round(v, 4) for k, v in summarize(read(root / "run.json")).items()},
        )
