"""Run one immutable Japan experiment. Workers release GPU memory between stages."""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .data import Japan, read, write

STAGES = ("convert", "motion", "depth", "project", "generate", "score")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--inventory", action="store_true")
    p.add_argument("--scene")
    p.add_argument("--start", type=int)
    p.add_argument("--frames", type=int, default=17)
    p.add_argument("--out", type=Path)
    p.add_argument("--context", choices=["extend", "clip", "past"], default="extend")
    p.add_argument("--view", choices=["follow", "front"], default="follow")
    p.add_argument("--history", type=int, default=10)
    p.add_argument("--no-lidar", action="store_true")
    p.add_argument(
        "--guard-px",
        type=int,
        default=0,
        choices=range(65),
        metavar="0..64",
        help="Exclude holes near moving pixels from static history",
    )
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--overlap", type=int, default=2)
    p.add_argument("--head-batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=72367)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/1.3b_2step.safetensors")
    )
    p.add_argument("--wan-dir", type=Path, default=Path("checkpoints/Wan2.1"))
    p.add_argument("--cache", type=Path, default=Path(".cache/driverender"))
    p.add_argument("--pi3x", type=Path, default=Path("checkpoints/Pi3X"))
    p.add_argument(
        "--vehicle", type=Path, default=Path("checkpoints/realityview/sedan.glb")
    )
    p.add_argument("--gmos-repo", type=Path, default=Path("3rdparty/gmos"))
    p.add_argument("--gmos-weights", type=Path, default=Path("checkpoints/gmos"))
    p.add_argument("--through", choices=STAGES, default="score")
    p.add_argument("--worker", choices=STAGES, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if not a.inventory:
        if (
            not a.scene
            or not a.scene.isascii()
            or not a.scene.isdigit()
            or f"{int(a.scene):03d}" != a.scene
        ):
            p.error("Provide --scene as a canonical numeric Japan scene ID")
        if a.out is None or a.start is None or a.start < 0 or a.frames < 17:
            p.error("Require --out, --start >= 0 and --frames >= 17")
        if not 0 <= a.overlap < a.window or a.history < 0 or a.head_batch < 1:
            p.error("Invalid window, overlap, history or head batch")
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.resolve())
    return a


def worker(a):
    stage = a.worker
    ts = datetime.now().astimezone().isoformat(timespec="seconds")
    t = time.perf_counter()
    if stage == "convert":
        from .data import convert

        convert(a)
    elif stage == "motion":
        from .motion import segment

        segment(a)
    elif stage in ("depth", "project"):
        from .geometry import reconstruct

        reconstruct(a)
    else:
        from .evaluate import generate, score

        (generate if stage == "generate" else score)(a)
    info = {"started": ts, "elapsed": time.perf_counter() - t}
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_initialized():
            info.update(
                allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            )
    write(a.out / (stage + ".json"), info)
    print(stage, info, flush=True)


def main():
    a = parse()
    if a.inventory:
        print(json.dumps(Japan(a.data).inventory(), indent=2))
        return
    if a.worker:
        worker(a)
        return
    a.out.mkdir(exist_ok=True, parents=True)
    manifest = a.out / "experiment.json"
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(a).items()
        if k not in ("worker", "through")
    }
    if manifest.exists():
        previous = read(manifest)["options"]
        previous.setdefault("guard_px", 0)
        if previous != options:
            raise SystemExit("Configuration changed. Choose a new --out.")
    else:
        if any(a.out.iterdir()):
            raise SystemExit("Refusing a non-empty output directory")
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        write(
            manifest,
            {"options": options, "commit": rev.stdout.strip(), "command": sys.argv},
        )
    for stage in STAGES[: STAGES.index(a.through) + 1]:
        if (a.out / (stage + ".json")).exists():
            print("Reuse completed", stage)
            continue
        print(
            "Running",
            stage,
            datetime.now().astimezone().isoformat(timespec="seconds"),
            flush=True,
        )
        log = a.out / (stage + ".log")
        with log.open("w", encoding="utf8") as stream:
            result = subprocess.run(
                [
                    sys.executable,
                    "-s",
                    "-u",
                    "-X",
                    "utf8",
                    "-m",
                    "japan_v3",
                    *sys.argv[1:],
                    "--worker",
                    stage,
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            print(log.read_text(encoding="utf8", errors="replace")[-2000:])
            raise SystemExit(f"{stage} failed ({result.returncode:#x}). See {log}")
        print(read(a.out / (stage + ".json")), flush=True)


if __name__ == "__main__":
    main()
