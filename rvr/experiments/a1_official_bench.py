"""A1: benchmark the official 1179cbd runtime against our historical adapter.

Run one variant per process so CUDA memory/compile state is clean:

  python -m rvr.experiments.a1_official_bench --variant native_official_default
  python -m rvr.experiments.a1_official_bench --variant native_official_noaccel
  python -m rvr.experiments.a1_official_bench --variant native_old_wrapper
  python -m rvr.experiments.a1_official_bench --variant compact_official_default
  python -m rvr.experiments.a1_official_bench --variant compact_official_noaccel
  python -m rvr.experiments.a1_official_bench --variant compact_old_wrapper

All variants render 37 frames with the same weights, two Euler steps and the same
seed.  Native variants use official prepared example 161 (480x832); compact
variants use our jp1341 follow scene at 320x192 with the same two window-end
front references as the V15/V21 teacher.  The old wrapper is the historical
`rvr.official.v15.load_aligned` path; it is not the official full runtime.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _configure_path(official: Path):
    # Our package and torch environment come from the configured echoavatar Python.
    for extra in (
        ROOT / "tmp/v7/deps",                 # ftfy/regex for official text imports
        ROOT / "tmp/tesla/v4/moge/deps",      # vendored triton-windows (patched; optional)
        ROOT / "tmp/a1/deps",                 # isolated imageio_ffmpeg (not used in this harness)
    ):
        if extra.exists() and str(extra) not in sys.path:
            sys.path.append(str(extra))
    if str(official) not in sys.path:
        sys.path.insert(0, str(official))


class Frames:
    """Minimal writer used by both official generate and our adapted loop."""

    def __init__(self):
        self.images = []
        self.first = None

    def append_data(self, frame):
        if self.first is None:
            self.first = time.perf_counter()
        self.images.append(frame)


PROFILES = {
    "default": dict(attention_backend="auto", fused_rope=True, compile_dit=True,
                    dit_cuda_graph=True, vae_cuda_graph=True, vae_channels_last=True),
    "noaccel": dict(attention_backend="sdpa", fused_rope=False, compile_dit=False,
                    dit_cuda_graph=False, vae_cuda_graph=False, vae_channels_last=False),
    "opt_sdpa_nofuse": dict(attention_backend="sdpa", fused_rope=False, compile_dit=True,
                           dit_cuda_graph=True, vae_cuda_graph=True, vae_channels_last=True),
    # On this Windows/torch2.8/triton-windows stack the Inductor-generated kernel
    # could not launch (32-bit C long overflow).  Keep the official fused RoPE +
    # CUDA Graph + VAE graph path but leave the DiT blocks eager: this is the
    # strongest *executable* official configuration we can measure on this box.
    "eager_graph": dict(attention_backend="auto", fused_rope=True, compile_dit=False,
                        dit_cuda_graph=True, vae_cuda_graph=True, vae_channels_last=True),
    "eager_fused": dict(attention_backend="auto", fused_rope=True, compile_dit=False,
                        dit_cuda_graph=False, vae_cuda_graph=True, vae_channels_last=True),
    "eager_nofuse": dict(attention_backend="sdpa", fused_rope=False, compile_dit=False,
                         dit_cuda_graph=False, vae_cuda_graph=True, vae_channels_last=True),
    "eager_graph_novae": dict(attention_backend="auto", fused_rope=True, compile_dit=False,
                              dit_cuda_graph=True, vae_cuda_graph=False, vae_channels_last=True),
    "eager_fused_novae": dict(attention_backend="auto", fused_rope=True, compile_dit=False,
                              dit_cuda_graph=False, vae_cuda_graph=False, vae_channels_last=True),
    "eager_fused_nocao": dict(attention_backend="auto", fused_rope=True, compile_dit=False,
                               dit_cuda_graph=False, vae_cuda_graph=False, vae_channels_last=False),
}


def install_prompt_cache(cache_dir: Path):
    src = ROOT / "tmp/a1/inference-cache/prompt"
    dst = cache_dir / "prompt"
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.glob("*.safetensors"):
        target = dst / p.name
        if not target.exists():
            os.link(p, target)


def load_native_input(official: Path, nframes: int = 17):
    from driverender.dataset import inspect_input, load_sample

    folder = official / "realityview/examples/argoverse2/161"
    info = inspect_input(folder, max_frames=nframes)
    if info["num_frames"] != nframes:
        raise ValueError(info["num_frames"])
    return load_sample(info), info["prompt"], str(folder)


def load_official_pipe(official: Path, profile: str, cache_dir: Path, prompt: str):
    from driverender.loading import load_pipeline
    import yaml

    install_prompt_cache(cache_dir)
    config = yaml.safe_load((official / "driverender/configs/driverender.yaml").read_text())
    opts = PROFILES[profile]
    pipe = load_pipeline(
        ROOT / "1.3b_2step.safetensors",
        ROOT / "tmp/wan15_official",
        config,
        device="cuda:0",
        fixed_prompt=prompt,
        cache_dir=cache_dir,
        **opts,
    )
    return pipe


def load_old_pipe(official: Path):
    from rvr.official.v15 import load_aligned
    return load_aligned(official, stream_weights=True)


def run_native(variant: str, profile: str, official: Path, repeats: int, seed: int, nframes: int = 17):
    import numpy as np
    import torch
    from driverender.rollout import generate

    sample, prompt, folder = load_native_input(official, nframes)
    t0 = time.perf_counter()
    if variant == "native_old_wrapper":
        pipe, prompt = load_old_pipe(official)
        # old pipe has cached prompt from load_aligned; official generate calls encode_prompt(prompt).
    else:
        cache_dir = ROOT / "tmp/a1/bench-cache" / variant
        pipe = load_official_pipe(official, profile, cache_dir, prompt)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    rows = []
    first_frames = None
    torch.cuda.empty_cache()
    for i in range(repeats + 1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        writer = Frames()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        meta = generate(pipe, sample, prompt, 2, "euler", seed, writer)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        frames = np.stack(writer.images)
        if frames.shape != (nframes, 480, 832, 3) or frames.dtype != np.uint8:
            raise ValueError(f"Unexpected native frames {frames.shape} {frames.dtype}")
        if i == 0:
            first_frames = frames
        rows.append(dict(index=i, seconds=elapsed,
                         first_seconds=(writer.first - start),
                         peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                         sha256=__import__("hashlib").sha256(frames.tobytes()).hexdigest()))
        print(variant, "call", i, f"{elapsed:.3f}s", flush=True)
    return dict(variant=variant, family="native", input=folder, resolution=[832, 480],
                frames=nframes, steps=2, seed=seed, profile=profile, load_seconds=load_s,
                backend=getattr(pipe, "attention_backend", "manual"),
                calls=rows, metadata=meta,
                frames_values=first_frames.tolist() if False else None), first_frames


def run_compact(variant: str, profile: str, official: Path, repeats: int, seed: int):
    import numpy as np
    import torch
    from rvr.official.japan_official import adapted
    from rvr.official.v15 import prepared
    from rvr.training.v16_pairs import conditions
    from rvr.training.psr21 import source

    d, src = conditions(source("jp1341"))
    prompt = (
        "A photorealistic shot of a black sedan driving along a road. "
        "The camera moves smoothly while the car and surroundings remain visually consistent."
    )
    t0 = time.perf_counter()
    if variant == "compact_old_wrapper":
        pipe, prompt = load_old_pipe(official)
    else:
        cache_dir = ROOT / "tmp/a1/bench-cache" / variant
        pipe = load_official_pipe(official, profile, cache_dir, prompt)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    rows = []
    first_frames = None
    for i in range(repeats + 1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        writer = Frames()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        adapted(pipe, prepared(d), src, 2, seed, writer, True, prompt=prompt)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        frames = np.stack(writer.images)
        if frames.shape != (37, 192, 320, 3) or frames.dtype != np.uint8:
            raise ValueError(f"Unexpected compact frames {frames.shape} {frames.dtype}")
        if i == 0:
            first_frames = frames
        rows.append(dict(index=i, seconds=elapsed,
                         first_seconds=(writer.first - start),
                         peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                         sha256=__import__("hashlib").sha256(frames.tobytes()).hexdigest()))
        print(variant, "call", i, f"{elapsed:.3f}s", flush=True)
    return dict(variant=variant, family="compact", input=str(source("jp1341")),
                resolution=[320, 192], frames=37, steps=2, seed=seed, profile=profile,
                load_seconds=load_s, backend=getattr(pipe, "attention_backend", "manual"),
                calls=rows, references="two window-end front references, same as V15/v21 teacher"), first_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    parser.add_argument("--variant", required=True,
                        choices=["native_official_default", "native_official_noaccel", "native_old_wrapper",
                                 "compact_official_default", "compact_official_noaccel", "compact_old_wrapper",
                                 "native_official_opt_sdpa_nofuse", "native_official_eager_graph",
                                 "compact_official_eager_graph", "native_official_eager_fused",
                                 "compact_official_eager_fused", "native_official_eager_nofuse",
                                 "compact_official_eager_nofuse", "native_official_eager_graph_novae",
                                 "compact_official_eager_graph_novae", "native_official_eager_fused_novae",
                                 "compact_official_eager_fused_novae", "native_official_eager_fused_nocao",
                                 "compact_official_eager_fused_nocao"])
    parser.add_argument("--profile", help="override profile selection (for diagnostics)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=58341)
    parser.add_argument("--native-frames", type=int, default=17,
                        help="official prepared preview length (17 fits 12GB; 37 previously OOMs)")
    args = parser.parse_args()
    official = args.official.resolve()
    if not (official / "driverender/configs/driverender.yaml").is_file():
        parser.error("official must be the nested package root containing driverender/ and realityview/")
    _configure_path(official)
    profile = args.profile
    if profile is None:
        if args.variant.endswith("_default"):
            profile = "default"
        elif args.variant.endswith("_eager_graph"):
            profile = "eager_graph"
        elif args.variant.endswith("_eager_fused"):
            profile = "eager_fused"
        elif args.variant.endswith("_eager_nofuse"):
            profile = "eager_nofuse"
        elif args.variant.endswith("_eager_graph_novae"):
            profile = "eager_graph_novae"
        elif args.variant.endswith("_eager_fused_novae"):
            profile = "eager_fused_novae"
        elif args.variant.endswith("_eager_fused_nocao"):
            profile = "eager_fused_nocao"
        else:
            profile = "noaccel"
        if args.variant == "native_official_opt_sdpa_nofuse":
            profile = "opt_sdpa_nofuse"
    torch = __import__("torch")
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    outdir = ROOT / "output/a1" / args.variant
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        if args.variant.startswith("native_"):
            result, frames = run_native(args.variant, profile, official, args.repeats, args.seed,
                                        args.native_frames)
        else:
            result, frames = run_compact(args.variant, profile, official, args.repeats, args.seed)
        np = __import__("numpy")
        np.save(outdir / "first_frames.npy", frames)
        (outdir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("WROTE", outdir / "metrics.json", flush=True)
    except Exception as exc:
        import traceback
        (outdir / "error.json").write_text(json.dumps(dict(variant=args.variant, profile=profile,
                                                            error=repr(exc), traceback=traceback.format_exc()), indent=2) + "\n")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
