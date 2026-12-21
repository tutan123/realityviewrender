"""Evaluate a Q adapter by actually generating two-step, full-Wan videos.

Front targets are compared to real held-out camera RGB (LPIPS, pixel, edge,
corner); follow targets have no real target view and are only compared to the
frozen V15 no-fuse teacher as a regression check.  This script does not train.
"""
from __future__ import annotations
import argparse
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
FRONT_TRAINVAL = ROOT / "tmp/base15/scenes/seg_history/front"
FRONT_TEST = ROOT / "tmp/base15/scenes/stream/front"


def front_scene(site):
    if site == "jp1341":
        return FRONT_TRAINVAL / site / "scene.npz"  # validation only
    return FRONT_TEST / site / "scene.npz"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path,
                   default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--name", required=True, help="baseline or an output/q adapter directory name")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--sites", default="jp1341-front,jp3525-front,jp18277-front,jp1341,jp3525,jp18277")
    p.add_argument("--out", type=Path, default=ROOT / "output/q/eval")
    p.add_argument("--skip-lpips", action="store_true")
    p.add_argument("--steps", type=int, default=2,
                   help="2 for Q/V15 teacher; 1 for S student generation")
    p.add_argument("--seed-offset", type=int, default=0,
                   help="offset (avoid 178=57000+site base collision); tests noise-seed robustness")
    p.add_argument("--adapter-scale", type=float, default=1.0,
                   help="multiply LoRA delta scale at inference; sweeps quality/drift Pareto")
    args = p.parse_args()
    official = args.official.resolve()
    for extra in (ROOT / "tmp/v7/deps", ROOT / "tmp/tesla/v4/moge/deps"):
        if extra.exists():
            sys.path.append(str(extra))
    sys.path.insert(0, str(official))
    torch.set_num_threads(3)
    from rvr.official.v15 import load_aligned, render
    from rvr.training.v16_pairs import conditions
    from rvr.training.psr21 import source, seed_for
    from rvr.training.q_lora import load_lora
    from rvr.evaluation.v21_score import measure
    from rvr.evaluation.cross_eval import score
    from rvr.evaluation.eval_drive import Scorers

    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)
    pipe, prompt = load_aligned(official, stream_weights=True)
    adapter_meta = None
    if args.adapter:
        with safe_open(str(args.adapter), framework="pt") as f:
            adapter_meta = json.loads((f.metadata() or {})["config"])
        modules, _ = load_lora(pipe.dit, args.adapter, blocks=adapter_meta["blocks"], rank=adapter_meta["rank"],
                               alpha=adapter_meta["alpha"])
        if args.adapter_scale != 1.0:
            for m in modules.values():
                m.scale *= args.adapter_scale
        print("loaded adapter", args.adapter, "blocks", adapter_meta["blocks"], flush=True)
    generated = {}
    timings = {}
    for tag in args.sites.split(","):
        front = tag.endswith("-front")
        site = tag.removesuffix("-front")
        path = front_scene(site) if front else source(site)
        d, src = conditions(path)
        seed = 57000 + int(site[2:]) + args.seed_offset
        torch.manual_seed(seed)
        start = time.perf_counter()
        frames, stats = render(pipe, prompt, d, seed, steps=args.steps, refs=src)
        elapsed = time.perf_counter() - start
        if frames.shape != (37, 192, 320, 3):
            raise ValueError((tag, frames.shape))
        np.save(out / (tag + ".npy"), frames)
        generated[tag] = frames
        timings[tag] = dict(seconds=elapsed, first=stats.get("first"), peak_mib=stats.get("peak_mib"),
                            seed=seed, scene=str(path))
        print("generated", tag, frames.shape, f"{elapsed:.3f}s", flush=True)
    del pipe
    gc.collect(); torch.cuda.empty_cache()

    lp = None if args.skip_lpips else Scorers(None, True).lp
    results = {}
    for tag, frames in generated.items():
        front = tag.endswith("-front")
        if front:
            truth = np.load(ROOT / "tmp/cross/scenes" / tag / "reference.npy")
            row = measure(frames, truth)
            if lp is not None:
                row.update(score(frames, truth, lp))
            results[tag] = dict(reference="real held-out front RGB", metrics=row)
            print("score", tag, {k: round(float(v), 5) for k, v in row.items() if v is not None}, flush=True)
        else:
            base = np.load(ROOT / "output/q/eval/baseline" / (tag + ".npy"))
            row = measure(frames, base)
            if tag == "jp1341":
                roi = np.s_[17:25, 120:, 210:]
                row["right_mae_vs_teacher"] = measure(frames[roi], base[roi])["mae"]
            results[tag] = dict(reference="frozen V15 no-fuse teacher (agreement, not real truth)", metrics=row)
            print("agreement", tag, {k: round(float(v), 5) for k, v in row.items()}, flush=True)
    result = dict(name=args.name, adapter=str(args.adapter) if args.adapter else None,
                  adapter_meta=adapter_meta, timings=timings, results=results)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("WROTE", out / "metrics.json")


if __name__ == "__main__":
    main()
