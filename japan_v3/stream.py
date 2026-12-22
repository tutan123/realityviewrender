"""Low-memory Japan stream benchmark, serial reconstruction then cache-only playback.

Splitting the upstream projector and generator into different processes avoids
two simultaneous GPU models. This does not measure overlapped throughput.
"""

import argparse
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .data import read, write


def rebuild(a, plan, cfg):
    from realityview.preprocessing import pi3x
    from realityview.streaming import reconstruction

    from .geometry import configure_depth, register

    class Received:
        def __init__(self):
            self.ids = []

        def put(self, start):
            self.ids.append(start)

    if len(plan.missing) != len(plan.windows):
        raise ValueError("Cold test requires a new empty cache directory")
    notifications = Received()
    plan.folder.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        register(stack)
        configure_depth(a, stack)

        # Same independent rig inference and projector, no graph capture.
        def load(cfg, device):
            return pi3x.load_model(cfg["pi3x_model"], device)

        stack.enter_context(patch.object(reconstruction, "load_model", load))
        reconstruction.reconstruct(
            cfg, a.scene, plan.missing.values(), "cuda:0", 2, notifications
        )
    if notifications.ids != list(plan.missing):
        raise RuntimeError("Incomplete reconstruction")


def replay(a, plan, out):
    import torch

    from driverender.rollout import generate_windows
    from new_v1 import Capture, write_video
    from realityview import PROMPT
    from realityview.streaming.pipeline import ProjectedWindows

    from .evaluate import load_generator

    if plan.missing:
        raise ValueError("Incomplete projection cache")
    pipe = load_generator(a)
    torch.manual_seed(a.seed)
    cap = Capture()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        context = pipe.encode_prompt(PROMPT)
        stats = generate_windows(
            pipe,
            a.frames,
            plan.windows,
            ProjectedWindows(plan),
            context,
            2,
            "euler",
            a.seed,
            cap,
            prefetch=True,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    stats.update(
        seconds=elapsed,
        first=cap.times[0] - start,
        fps=len(cap.times) / elapsed,
        times=[t - start for t in cap.times],
        seed=a.seed,
        reference_indices=[[] for _ in plan.windows],
        checkpoint=str(a.checkpoint),
        prompt=PROMPT,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    frames = np.stack(cap.frames)
    if frames.shape != (a.frames, 480, 832, 3):
        raise ValueError("Invalid streaming output length or dimensions")
    np.save(out / "frames.npy", frames)
    write_video(out / "generated.mp4", frames)
    write(out / "run.json", stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", choices=["build", "replay"], help=argparse.SUPPRESS)
    opt = p.parse_args()
    out = opt.out.resolve()
    if not opt.worker:
        out.mkdir(parents=True, exist_ok=False)
        t0 = time.perf_counter()
        times = {}
        for task in ["build", "replay"]:
            t = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    "-s",
                    "-u",
                    "-X",
                    "utf8",
                    "-m",
                    "japan_v3.stream",
                    *sys.argv[1:],
                    "--worker",
                    task,
                ],
                check=True,
            )
            times[task] = time.perf_counter() - t
        times["serial_wall_seconds"] = time.perf_counter() - t0
        times["source"] = str(opt.run.resolve())
        write(out / "timings.json", times)
        print(times)
        return
    from realityview.streaming.plan import StreamPlan

    from .geometry import settings

    a = SimpleNamespace(**read(opt.run / "experiment.json")["options"])
    a.out = Path(a.out)
    if a.view != "follow" or a.out != opt.run.resolve():
        raise ValueError("Use the original follow run")
    for k in (
        "data",
        "cache",
        "checkpoint",
        "wan_dir",
        "pi3x",
        "vehicle",
        "gmos_repo",
        "gmos_weights",
    ):
        setattr(a, k, Path(getattr(a, k)))
    cfg = settings(a)
    cfg.update(coverage_warping=False, history_frames=0)
    plan = StreamPlan(
        SimpleNamespace(
            scene=[a.scene], sampler="euler", output=out, cache_dir=out / "windows"
        ),
        cfg,
        a.scene,
    )
    if opt.worker == "build":
        rebuild(a, plan, cfg)
    else:
        replay(a, plan, out)


if __name__ == "__main__":
    main()
