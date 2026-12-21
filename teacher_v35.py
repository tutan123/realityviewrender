"""Run matched official RealityView teacher candidates. Default is CPU-only validation."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "driverender/configs/models.json").read_text())["models"]
CANDIDATES = {"small": ("1.3b", 2), "large": ("14b", 4), "cost": ("14b", 2)}


def jobs(args):
    for name in args.models:
        model, steps = CANDIDATES[name]
        config = MODELS[model]
        checkpoint = args.checkpoints / config["checkpoints"][str(steps)]
        for seed in args.seeds:
            output = args.output / name / f"seed-{seed}"
            cmd = [
                sys.executable,
                "-m",
                "realityview.inference",
                "--input-dir",
                *map(str, args.inputs),
                "--model",
                model,
                "--steps",
                str(steps),
                "--sampler",
                config["sampler"],
                "--checkpoint",
                str(checkpoint),
                "--wan-dir",
                str(args.wan_dir),
                "--seed",
                str(seed),
                "--max-frames",
                str(args.frames),
                "--output",
                str(output),
                "--attention-backend",
                "sdpa",
                "--vae",
                "wan",
                "--vae-channels-last",
                "--no-fused-rope",
                "--no-compile-dit",
                "--no-dit-cuda-graph",
                "--no-vae-cuda-graph",
                "--inference-cache-dir",
                str(output / "cache"),
            ]
            yield output, checkpoint, cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs", nargs="+", type=Path, default=[Path("realityview/examples/pandaset/001")]
    )
    p.add_argument("--models", choices=tuple(CANDIDATES), nargs="+", default=["small", "large"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--frames", type=int, default=37)
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--wan-dir", type=Path, default=Path("checkpoints/Wan2.1"))
    p.add_argument("--output", type=Path, default=Path("output/v35"))
    p.add_argument(
        "--execute", action="store_true", help="Load models and render after validation"
    )
    args = p.parse_args()
    if Path.cwd().resolve() != ROOT:
        p.error("Run from the repository root")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        p.error("Model and seed lists must contain unique values")
    plan = list(jobs(args))
    for output, checkpoint, cmd in plan:
        subprocess.run([*cmd, "--dry-run"], check=True)
        if args.execute:
            if not checkpoint.is_file():
                p.error(f"Missing checkpoint: {checkpoint}")
            if output.exists():
                p.error(f"Choose a fresh --output directory, already present: {output}")
    if not args.execute:
        print(f"Validated {len(plan)} jobs. No weights checked or loaded.")
        return
    shared = Path(".cache/driverender")
    subprocess.run(
        [
            sys.executable,
            "prepare_v1.py",
            "--wan-dir",
            str(args.wan_dir),
            "--cache-dir",
            str(shared),
        ],
        check=True,
    )
    for output, checkpoint, cmd in plan:
        output.mkdir(parents=True, exist_ok=False)
        # Each job has the same text cache but starts with no point latents.
        shutil.copytree(shared / "prompt", output / "cache" / "prompt")
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        elapsed = time.perf_counter() - start
        movies = list(output.glob("*/generated.mp4"))
        if len(movies) != len(args.inputs) or any(not f.stat().st_size for f in movies):
            raise RuntimeError(f"Missing video under {output}")
        data = dict(
            argv=cmd[1:],
            checkpoint_bytes=checkpoint.stat().st_size,
            render_process_seconds=elapsed,
            movies=sorted(str(f.relative_to(output)) for f in movies),
        )
        (output / "run.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
