"""Use official projection, depth and LiDAR code with the Japan camera rig."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from realityview import config, prepare
from realityview.preprocessing import alignment, cameras, datasets
from realityview.preprocessing.datasets import nuscenes
from realityview.preprocessing.datasets.poses import camera_poses, poses

from .data import read, write


def settings(a):
    cfg = yaml.safe_load((config.HERE / "config/nuscenes.yaml").read_text())
    cfg.update(
        dataset="japan",
        split="v2.X-train",
        processed_root=str(a.out / "processed"),
        raw_root=str(a.data / "v2.X-train"),
        output_root=str(a.out / "geometry"),
        num_frames=a.frames,
        trajectory="follow",
        depth_window=a.window,
        depth_overlap=a.overlap,
        align_lidar=not a.no_lidar,
        history_frames=a.history,
        vehicle=str(a.vehicle),
        pi3x_model=str(a.pi3x),
        gmos_batch_size=1,
        gmos_repo=str(a.gmos_repo),
        gmos_weights=str(a.gmos_weights),
    )
    return cfg


def calibrate(scene, raw, count, align=True):
    rig = np.loadtxt(scene / "front_rig.txt")
    cams = camera_poses(scene, count, 6)
    origin = rig @ np.linalg.inv(cams[0, 0])
    scans = origin @ poses(scene / "lidar_pose", count) if align else [None] * count
    return rig, origin @ cams, scans


def validate(cfg):
    if (
        cfg.get("dataset") != "japan"
        or cfg.get("split") != "v2.X-train"
        or cfg.get("motion_source") != "gmos_s"
    ):
        raise ValueError("Unexpected Japan configuration")


def front_mounts(rig, world, targets):
    # Official target = normalized_source @ inv(rig) @ mount.
    # Use relative poses at each exposure, including the actual sensor time offset.
    return rig @ np.linalg.inv(world) @ targets


def held_out(stack, scene, n):
    from realityview import vehicle

    rig = np.loadtxt(scene / "front_rig.txt")
    inputs = camera_poses(scene, n, 6)[:, 0]
    with np.load(scene / "target.npz") as f:
        cams = front_mounts(rig, inputs, f["poses"])
        intr = f["K"]

    def follow(ground, count):
        if count != n:
            raise ValueError("Mismatched target length")
        return cams, intr, np.zeros(count)

    def empty_layer(*args):
        z = np.zeros((480, 832), np.float32)
        return np.zeros((480, 832, 3), np.uint8), z, z, z

    stack.enter_context(patch.object(prepare.trajectory, "follow", follow))
    stack.enter_context(patch.object(vehicle, "load_black_car", lambda path: None))
    stack.enter_context(patch.object(vehicle, "layer", empty_layer))


def configure_depth(a, stack):
    from .device import configure

    configure()
    import torch
    from pi3.models.pi3x import Pi3X

    original = Pi3X._chunked_conv_head

    def small_head(self, head, feat, patch_h, patch_w, chunk_size=64):
        return original(
            self, head, feat, patch_h, patch_w, chunk_size=min(chunk_size, a.head_batch)
        )

    stack.enter_context(patch.object(Pi3X, "_chunked_conv_head", small_head))
    torch.set_autocast_cache_enabled(False)

    import sys

    if sys.platform == "win32":
        from pathlib import Path

        from safetensors import safe_open

        from realityview.preprocessing import pi3x

        def load_local(path, device):
            # Avoid the Windows torch storage mapping crash with >4 GiB Pi3X.
            # Read one FP32 tensor at a time, matching all keys and shapes.
            root = Path(path)
            print("Constructing Pi3X directly on", device, flush=True)
            with torch.device(device):
                model = Pi3X(
                    use_multimodal=read(root / "config.json")["use_multimodal"]
                )
            state = model.state_dict()
            with safe_open(root / "model.safetensors", framework="numpy") as f:
                if set(f.keys()) != set(state):
                    raise ValueError("Pi3X checkpoint keys mismatch")
                for pos, key in enumerate(f.offset_keys()):
                    if pos % 400 == 0:
                        print(f"Pi3X tensor {pos}/{len(state)}", flush=True)
                    x = torch.from_numpy(f.get_tensor(key))
                    if x.shape != state[key].shape or x.dtype != state[key].dtype:
                        raise ValueError(f"Pi3X tensor mismatch at {key}")
                    state[key].copy_(x)
                    del x
            return model.to(device).eval()

        stack.enter_context(patch.object(pi3x, "load_model", load_local))


def register(stack):
    adapter = SimpleNamespace(
        CAMERA_COUNT=6, calibration=calibrate, lidar_points=nuscenes.lidar_points
    )
    stack.enter_context(patch.dict(datasets._DATASETS, japan=adapter))
    stack.enter_context(patch.object(cameras, "validate_dataset", validate))


def guard_history(base, combined, radius):
    """Keep every current pixel. Drop only history behind a moving silhouette."""
    _, _, observed, dynamic = base
    rgb, z, ok, moving = combined
    if not radius or not dynamic.any():
        return 0
    distances = cv2.distanceTransform((~dynamic).astype(np.uint8), cv2.DIST_L2, 5)
    remove = ok & ~observed & (distances <= radius)
    rgb[remove] = 0
    z[remove] = np.inf
    ok[remove] = False
    moving[remove] = False
    return int(remove.sum())


def install_guard(stack, radius, records):
    from realityview import render

    project = render.project

    def guarded(clouds, t, target, k, **kwargs):
        view, stats = project(clouds, t, target, k, **kwargs)
        if stats["covered_pixels"] > stats["current_pixels"]:
            base, _ = project(clouds, t, target, k, coverage_warping=False)
            records[t] = guard_history(base, view, radius)
            stats["covered_pixels"] -= records[t]
        return view, stats

    stack.enter_context(patch.object(render, "project", guarded))


def reconstruct(a):
    cv2.setNumThreads(1)
    cfg = settings(a)
    scene = a.out / "processed" / a.scene
    source = read(scene / "source.json")
    if source["scene"] != "scene-" + a.scene or len(source["samples"]) != a.frames:
        raise ValueError("Source mismatches experiment")
    with ExitStack() as stack:
        register(stack)
        if a.worker == "depth":
            configure_depth(a, stack)
            prepare.prepare_scene(cfg, a.scene, depth_only=True)
            return
        if a.view == "front":
            held_out(stack, scene, a.frames)
        masks = a.out / "geometry" / "gmos_s" / str(a.frames) / a.scene
        if not (masks / "complete.json").is_file():
            raise FileNotFoundError(masks)
        removed = [0] * a.frames
        if a.guard_px:
            install_guard(stack, a.guard_px, removed)
        stats = []
        original = alignment.correct

        def trace(*args, **kw):
            result, rows = original(*args, **kw)
            stats.append(rows)
            return result, rows

        stack.enter_context(patch.object(alignment, "correct", trace))
        prepare.prepare_scene(
            cfg, a.scene, depth_cache=config.depth_root(cfg) / a.scene
        )
        if cfg["align_lidar"] and (
            len(stats) != a.frames or any(len(row) != 6 for row in stats)
        ):
            raise ValueError("Missing LiDAR alignment")
        if a.guard_px:
            write(a.out / "guard.json", {"radius": a.guard_px, "removed": removed})
        write(a.out / "lidar.json", stats)
        write(a.out / "config.json", cfg)
        (a.out / "projection.txt").write_text(
            str(config.input_root(cfg) / a.scene), encoding="utf8"
        )
