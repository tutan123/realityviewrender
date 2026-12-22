"""Explicitly import frozen geometry for a matched ablation, never overwrite an experiment."""

import argparse
import hashlib
import shutil
from pathlib import Path

from .data import read, write


def identity(meta):
    names = meta.get(
        "cameras",
        [
            "CAM_FRONT",
            "CAM_FRONT_LEFT",
            "CAM_FRONT_RIGHT",
            "CAM_BACK_LEFT",
            "CAM_BACK_RIGHT",
            "CAM_BACK",
        ],
    )
    return (
        meta["scene"],
        meta["times"],
        [
            (r["token"], *[r["data"][k] for k in (*names, "LIDAR_TOP")])
            for r in meta["samples"]
        ],
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(src, dest, depth_from=None):
    from realityview.config import depth_root

    a = read(dest / "experiment.json")["options"]
    scene, n = a["scene"], a["frames"]
    if (
        (dest / "geometry").exists()
        or (dest / "motion.json").exists()
        or (dest / "depth.json").exists()
    ):
        raise FileExistsError("Import only after a fresh --through convert")
    if src == dest or not (dest / "convert.json").is_file():
        raise ValueError("Invalid import destination")
    old, new = (d / "processed" / scene for d in (src, dest))
    before, after = read(old / "source.json"), read(new / "source.json")
    if identity(before) != identity(after):
        raise ValueError("Source tokens, channels or timestamps changed")
    if (
        before.get("mode", "clip") != after["mode"]
        or before.get("support_tokens", [r["token"] for r in before["samples"]])
        != after["support_tokens"]
    ):
        raise ValueError("Different mask context")
    paths = sorted(
        p.relative_to(new)
        for p in new.rglob("*")
        if p.is_file() and p.name != "source.json"
    )
    if not paths or any(digest(old / p) != digest(new / p) for p in paths):
        raise ValueError("Converted sensor data changed")
    if (src / "experiment.json").exists():
        previous = read(src / "experiment.json")["options"]
        if any(previous[k] != a[k] for k in ("gmos_repo", "gmos_weights")):
            raise ValueError("Different GMOS implementation or weight directory")
    depth_from = depth_from or src
    if depth_from != src:
        base = depth_from / "processed" / scene
        if identity(read(base / "source.json")) != identity(after) or any(
            digest(base / p) != digest(new / p) for p in paths
        ):
            raise ValueError("Depth input changed")
    src_depth = (
        depth_root({"output_root": str(depth_from / "geometry"), "num_frames": n})
        / scene
    )
    dc = read(src_depth / "complete.json")
    if (dc["window"], dc["overlap"], Path(dc["model"]).resolve()) != (
        a["window"],
        a["overlap"],
        Path(a["pi3x"]),
    ):
        raise ValueError("Depth settings changed")
    src_masks = src / "geometry/gmos_s" / str(n) / scene
    mc = read(src_masks / "complete.json")
    if (
        mc["source"] != "gmos_s"
        or Path(mc["images"]).resolve() != (old / "images").resolve()
    ):
        raise ValueError("Mismatched GMOS inputs")
    for t in range(n):
        if not (src_depth / f"depths/{t:03}.npz").is_file():
            raise FileNotFoundError("Missing depth")
        for c in range(6):
            if not (src_masks / f"{t:03}_{c}.png").is_file():
                raise FileNotFoundError("Missing GMOS-S mask")
    folder = dest / "geometry"
    mc["images"] = str(new / "images")
    target = folder / src_masks.relative_to(src / "geometry")
    shutil.copytree(src_masks, target)
    shutil.copytree(src_depth, folder / src_depth.relative_to(depth_from / "geometry"))
    write(target / "complete.json", mc)
    provenance = {
        "cache_from": str(src),
        "identical_sensor_files": len(paths),
        "scene": scene,
        "frames": n,
        "context": after["mode"],
        "elapsed": None,
    }
    write(dest / "motion.json", provenance)
    write(dest / "depth.json", {**provenance, "cache_from": str(depth_from)})
    print(provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True)
    parser.add_argument("--to-run", type=Path, required=True)
    parser.add_argument(
        "--depth-from",
        type=Path,
        help="Use this run's fixed depth with the --from-run masks",
    )
    args = parser.parse_args()
    freeze(
        args.from_run.resolve(),
        args.to_run.resolve(),
        args.depth_from.resolve() if args.depth_from else None,
    )
