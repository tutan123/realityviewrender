#!/usr/bin/env python3
"""Run current main V15 native path on New V1's original prepared PandaSet 001 scene.

This is a temporary comparison harness, not a new default.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
import cv2, numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--official", type=Path, default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--case", type=Path, default=Path(r"F:\AgenticRobot\DriveRender-NewV1\realityview\examples\pandaset\001"))
    p.add_argument("--frames", type=int, default=37)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT/"output/new_v1_compare")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--channels-last", action="store_true", help="use official VAE channels_last weight layout (changes numerics)")
    p.add_argument("--tag", default="main_latest")
    args = p.parse_args()
    official = args.official.resolve(); args.out.mkdir(parents=True, exist_ok=True)
    for x in (ROOT/"tmp/v7/deps", ROOT/"tmp/tesla/v4/moge/deps"):
        if x.exists(): sys.path.append(str(x))
    sys.path.insert(0, str(official))
    torch.set_num_threads(3); cv2.setNumThreads(1)
    from rvr.official.v15 import load_aligned, render
    from rvr.official.official_v12 import load_case
    t0 = time.perf_counter()
    pipe, prompt = load_aligned(official, stream_weights=True)
    if args.channels_last:
        from driverender.acceleration import configure_vae
        configure_vae(pipe.vae, cuda_graph=False, channels_last=True)
    load_s = time.perf_counter() - t0
    d = load_case(args.case, args.frames)
    print("d", {k: getattr(v,"shape",None) for k,v in d.items()}, "load", load_s, flush=True)
    rows = []
    for rep in range(args.reps):
        frames, stats = render(pipe, prompt, d, args.seed, steps=2, refs=None)
        arr = np.ascontiguousarray(frames)
        h = hashlib.sha256(arr.tobytes()).hexdigest()
        row = dict(rep=rep, seconds=stats.get("seconds"), first=stats.get("first"), peak_mib=stats.get("peak_mib"),
                   frames=int(arr.shape[0]), shape=list(arr.shape), rgb_sha256=h)
        rows.append(row)
        print("run", row, flush=True)
        if rep == args.reps - 1:
            np.save(args.out / f"{args.tag}.npy", arr)
    (args.out / f"{args.tag}.json").write_text(json.dumps(dict(commit=__import__("subprocess").check_output(["git","rev-parse","HEAD"],text=True).strip(),
        branch="main", load_seconds=load_s, rows=rows, prompt=prompt, scene=str(args.case), frames=args.frames, seed=args.seed,
        channels_last=args.channels_last), indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
