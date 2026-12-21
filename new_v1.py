"""DriveRender New V1. Official RealityView pipeline with early causal delivery."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from driverender.assets import DEFAULT_WAN_DIR
from driverender.cli import DEFAULT_MODEL_CONFIG
from driverender.dataset import inspect_input, load_sample
from driverender.loading import load_pipeline
from driverender.rollout import generate
from prepare_v1 import prepare
from realityview import PROMPT


class Capture:
    def __init__(self, preview=None):
        self.preview = preview
        self.times = []
        self.frames = []

    def append_data(self, frame):
        self.times.append(time.perf_counter())
        self.frames.append(frame)
        if self.preview is not None and len(self.frames) == 1:
            from PIL import Image

            Image.fromarray(frame).save(self.preview)
            print("First RGB ready:", self.preview.resolve(), flush=True)


def render(pipe, sample, seed, early, preview=None):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    cap = Capture(preview)
    start = time.perf_counter()
    info = generate(pipe, sample, PROMPT, 2, "euler", seed, cap, early_frames=early)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    frames = np.stack(cap.frames)
    times = [v - start for v in cap.times]
    info.update(
        mode="new-v1" if early else "official",
        seconds=seconds,
        first=times[0],
        fps=len(times) / seconds,
        available=times,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        rgb_sha256=hashlib.sha256(frames).hexdigest(),
    )
    print(
        info["mode"],
        f"first {times[0]:.3f}s  total {seconds:.3f}s  {info['fps']:.3f} fps",
        flush=True,
    )
    return frames, info


def write_video(path, frames):
    import subprocess

    h, w = frames.shape[1:3]
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        "10",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    subprocess.run(command, input=frames.tobytes(), check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("realityview/examples/pandaset/001"))
    p.add_argument("--wan-dir", type=Path, default=os.getenv("WAN_DIR", DEFAULT_WAN_DIR))
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=os.getenv("DR_CKPT", "checkpoints/1.3b_2step.safetensors"),
    )
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/driverender"))
    p.add_argument("--max-frames", type=int, default=37)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("output/new-v1"))
    p.add_argument(
        "--pairs",
        type=int,
        default=0,
        help="Warm up, then run this many alternating official/V1 pairs",
    )
    p.add_argument("--official", action="store_true", help="Use the original whole-window writer")
    p.add_argument(
        "--point-cache", action="store_true", help="Official repeated-scene VAE latent cache"
    )
    a = p.parse_args()
    if a.pairs < 0 or a.max_frames < 0 or a.official and a.pairs:
        p.error("Invalid comparison or frame count")
    info = inspect_input(a.input, a.max_frames)
    sample = load_sample(info)
    if info["prompt"] != PROMPT or sample["history_video"] is not None:
        p.error("Expected a prepared RealityView scene")
    a.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    start = time.perf_counter()
    prepare(a.wan_dir, a.cache_dir)
    torch.cuda.empty_cache()
    pipe = load_pipeline(
        a.checkpoint,
        a.wan_dir,
        yaml.safe_load(DEFAULT_MODEL_CONFIG.read_text()),
        device="cuda:0",
        model_size="1.3b",
        attention_backend="sdpa",
        fused_rope=False,
        compile_dit=False,
        dit_cuda_graph=False,
        vae_cuda_graph=False,
        vae_channels_last=True,
        vae_backend="wan",
        fixed_prompt=PROMPT,
        cache_dir=a.cache_dir,
    )
    if not a.point_cache:
        pipe.point_cache = None
    report = dict(
        official="1179cbdd0229e3dc89946d66f1fa25508086a627",
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        scene=a.input.name,
        seed=a.seed,
        checkpoint=a.checkpoint.name,
        resolution=[832, 480],
        point_cache=a.point_cache,
        load_seconds=time.perf_counter() - start,
        runs=[],
    )

    def record():
        (a.output / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    reference = None
    if a.pairs:
        reference, report["warmup"] = render(pipe, sample, a.seed, False)
        write_video(a.output / "official.mp4", reference)
        record()
    schedule = (
        [not a.official]
        if not a.pairs
        else [x for i in range(a.pairs) for x in ((True, False) if i % 2 == 0 else (False, True))]
    )
    saved = set()
    for early in schedule:
        frames, stats = render(
            pipe, sample, a.seed, early, None if a.pairs else a.output / "first.png"
        )
        report["runs"].append(stats)
        if reference is not None:
            stats["different_rgb_values"] = int(np.count_nonzero(frames != reference))
            stats["max_abs_error"] = max(
                int(np.abs(x.astype("int16") - y).max())
                for x, y in zip(frames, reference, strict=True)
            )
        record()
        if early not in saved:
            write_video(a.output / (stats["mode"] + ".mp4"), frames)
            saved.add(early)
        if stats.get("different_rgb_values"):
            raise RuntimeError("Output differs from the original run, inspect results.json")
    print(a.output.resolve())


if __name__ == "__main__":
    main()
