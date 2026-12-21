#!/usr/bin/env python3
"""Phase profile for the compact V15 prompt/reference/follow path (no math changes)."""
from __future__ import annotations
import argparse, json, sys, time
import hashlib
from pathlib import Path
from collections import defaultdict
import torch

ROOT = Path(__file__).resolve().parents[2]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--site", default="jp1341")
    p.add_argument("--out", type=Path, default=ROOT / "benchmarks/profile_infer.json")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--channels-last", action="store_true", help="convert Wan VAE conv weights to channels_last (official option)")
    p.add_argument("--cudnn-benchmark", action="store_true", help="enable cuDNN algorithm benchmark for convolution timing")
    p.add_argument("--frames-out", type=Path, help="optionally save the last rep frames for numeric output parity check")
    p.add_argument("--chunked-decode", action="store_true", help="append frames per VAE latent group instead of waiting for all groups")
    p.add_argument("--condition-cache", action="store_true", help="reuse static point/ref/text latents across repetitions")
    args = p.parse_args()
    official = args.official.resolve()
    for extra in (ROOT / "tmp/v7/deps", ROOT / "tmp/tesla/v4/moge/deps"):
        if extra.exists(): sys.path.append(str(extra))
    sys.path.insert(0, str(official))
    torch.set_num_threads(3)
    from rvr.official.v15 import load_aligned, prepared
    from rvr.official.japan_official import Frames, adapted
    from rvr.training.v16_pairs import conditions
    from rvr.training.psr21 import source
    pipe, prompt = load_aligned(official, stream_weights=True)
    pipe.eval().requires_grad_(False)
    if args.channels_last:
        from driverender.acceleration import configure_vae
        configure_vae(pipe.vae, cuda_graph=False, channels_last=True)
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    path = source(args.site)
    t0 = time.perf_counter(); d, src = conditions(path); data_seconds = time.perf_counter() - t0
    sample = prepared(d); seed = 57000 + int(args.site[2:])
    rows = []
    condition_cache = {}
    for rep in range(args.reps + 1):
        timing = []; writer = Frames(); torch.manual_seed(seed)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            adapted(pipe, sample, src, 2, seed, writer, True, prompt=prompt, timing=timing,
                    chunked_decode=args.chunked_decode,
                    cache=condition_cache if args.condition_cache else None)
        torch.cuda.synchronize(); elapsed = time.perf_counter() - start
        row = dict(rep=rep, warmup=rep == 0, seconds=elapsed, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                   first=(writer.first - start if writer.first is not None else None), timing=timing)
        arr = __import__("numpy").stack(writer.images)
        row["frames_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
        row["frames_shape"] = list(arr.shape)
        rows.append(row)
        if args.frames_out:
            import numpy as np
            args.frames_out.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.frames_out, arr)
        by = defaultdict(float)
        for x in timing: by[x["phase"]] += x["seconds"]
        print(rep, "warmup" if rep == 0 else "timed", f"{elapsed:.3f}s", {k: round(v, 3) for k, v in by.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(site=args.site, data_seconds=data_seconds, steps=2,
                                        channels_last=args.channels_last, cudnn_benchmark=args.cudnn_benchmark,
                                        chunked_decode=args.chunked_decode,
                                        condition_cache=args.condition_cache,
                                        rows=rows), indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
