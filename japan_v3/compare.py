"""Compare matched follow-view experiments, including the first two local baselines."""

import argparse
import subprocess
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from .data import read, write
from .evaluate import masks, panel, projection


def signature(path):
    from .reuse import identity

    if (path / "timings.json").is_file():
        path = Path(read(path / "timings.json")["source"])
    processed = path / "processed"
    if not processed.exists():
        processed = Path(read(path / "project.json")["config"]["processed_root"])
    if (path / "experiment.json").is_file():
        opts = read(path / "experiment.json")["options"]
        if opts["view"] != "follow":
            raise ValueError("Comparison requires a follow view")
        scene = opts["scene"]
    else:
        scene = projection(path).name
    source = processed / scene / "source.json"
    return identity(read(source))


def geometry(path, n):
    """Align both layouts to the target camera at the first exposure."""
    if not (path / "timings.json").is_file():
        folder = projection(path)
        with np.load(folder / "camera_pose.npz") as f:
            raw = f["cam_c2w_world"].astype(np.float64)
            target = (np.linalg.inv(raw[0]) @ raw).astype(np.float32)
            intr = f["intrinsics"].astype(np.float32)
        alpha, _ = masks(folder)
        return target, intr, alpha.mean(axis=(1, 2))
    from realityview.streaming.cache import read_window

    poses, ks, coverage = [], [], []
    cursor = 0
    for file in sorted((path / "windows").rglob("*.npz")):
        start, stop = map(int, file.stem.split("-"))
        if start != cursor or stop > n:
            raise ValueError("Missing, overlapping or unordered streaming windows")
        _, alpha, _, intr, targets = read_window(file, start, stop, n)
        poses.append(targets)
        ks.append(intr)
        coverage.append(alpha.mean(axis=(1, 2)))
        cursor = stop
    if cursor != n:
        raise ValueError("Incomplete stream")
    return np.concatenate(poses), np.concatenate(ks), np.concatenate(coverage)


def compare(dirs, labels, out):
    if not 2 <= len(dirs) <= 3 or len(labels) != len(dirs):
        raise ValueError("Provide 2-3 labeled experiments")
    out.mkdir(exist_ok=True, parents=True)
    tokens = signature(dirs[0])
    n = len(tokens[2])
    base = read(dirs[0] / "run.json")
    info = []
    captures = []
    with ExitStack() as stack:
        for path, label in zip(dirs, labels, strict=True):
            if signature(path) != tokens:
                raise ValueError("Different source tokens")
            cfg = read(path / "run.json")
            if cfg["frames"] != n or any(
                cfg[k] != base[k]
                for k in ("seed", "scheduler_timesteps", "reference_indices", "prompt")
            ):
                raise ValueError("Different seed, length, steps, references or prompt")
            if (
                Path(cfg.get("model", cfg.get("checkpoint", ""))).name.lower()
                != Path(base.get("model", base.get("checkpoint", ""))).name.lower()
            ):
                raise ValueError("Different model names")
            pose, k, coverage = geometry(path, n)
            if not captures:
                targets, intr = pose, k
            np.testing.assert_allclose(targets, pose, atol=1e-5)
            np.testing.assert_allclose(intr, k, atol=1e-5)
            if len(coverage) != n:
                raise ValueError("Wrong projection frame count")
            video = path / "generated.mp4"
            if not video.exists():
                [video] = list(path.glob("Japan-*-follow.mp4"))
            reader = cv2.VideoCapture(str(video))
            stack.callback(reader.release)
            captures.append(reader)
            info.append(
                {
                    "label": label,
                    "path": str(path),
                    "coverage": float(coverage.mean()),
                    "per_frame": coverage.tolist(),
                    "seconds": cfg["seconds"],
                    "first": cfg.get("first", cfg.get("times", [None])[0]),
                    "fps": n / cfg["seconds"],
                }
            )
        args = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{832 * len(dirs)}x516",
            "-r",
            "10",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "compare.mp4"),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for i in range(n):
                decoded = [reader.read() for reader in captures]
                if not all(ok for ok, _ in decoded):
                    raise ValueError("Missing output frame")
                img = panel([f[:, :, ::-1] for _, f in decoded], labels, i)
                proc.stdin.write(img.tobytes())
                if i in (0, n // 2, 19, 28, n - 1):
                    cv2.imwrite(
                        str(out / f"frame-{i + 1}.jpg"),
                        img[:, :, ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    )
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
        if any(r.read()[0] for r in captures):
            raise ValueError("Extra frames")
        write(out / "comparison.json", info)
        for r in info:
            print(
                r["label"],
                round(r["coverage"], 4),
                round(r["fps"], 3),
                round(r["first"], 2),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    compare(a.runs, a.labels, a.out)
