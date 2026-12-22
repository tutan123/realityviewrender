"""Official 1.3B two-step generation, lossless frame metrics and synchronized panels."""

from pathlib import Path

import cv2
import numpy as np

from .data import write


def projection(out):
    return Path((out / "projection.txt").read_text(encoding="utf8").strip())


def load_generator(a):
    import torch
    import yaml

    from driverender.cli import DEFAULT_MODEL_CONFIG
    from driverender.loading import load_pipeline
    from prepare_v1 import prepare
    from realityview import PROMPT

    torch.set_num_threads(4)
    prepare(a.wan_dir, a.cache)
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
        cache_dir=a.cache,
    )
    pipe.point_cache = None
    return pipe


def generate(a):
    from driverender.dataset import inspect_input, load_sample
    from new_v1 import render, write_video
    from realityview import PROMPT

    info = inspect_input(projection(a.out), a.frames)
    sample = load_sample(info)
    if sample["history_video"] is not None or info["prompt"] != PROMPT:
        raise ValueError("Unexpected reference or prompt")
    pipe = load_generator(a)
    frames, report = render(pipe, sample, a.seed, False)
    if frames.shape != (a.frames, 480, 832, 3):
        raise ValueError("Unexpected output size")
    np.save(a.out / "frames.npy", frames)
    write_video(a.out / "generated.mp4", frames)
    write(
        a.out / "run.json",
        dict(report, seed=a.seed, prompt=PROMPT, checkpoint=str(a.checkpoint)),
    )


def masks(folder):
    with np.load(folder / "masks.npz") as pack:
        shape = tuple(pack["shape"])
        alpha, dynamic = (
            np.unpackbits(pack[k]).reshape(shape).astype(bool)
            for k in ("alpha", "dynamic")
        )
    if (dynamic & ~alpha).any():
        raise ValueError("Motion outside geometry")
    return alpha, dynamic


def errors(pred, gt, alpha):
    """All pixels, projected pixels and holes are reported separately on [0,1]."""
    diff = (
        np.mean(np.abs(pred.astype(np.float32) - gt.astype(np.float32)), axis=-1)
        / 255.0
    )
    return {
        "mae": float(diff.mean()),
        "seen_mae": float(diff[alpha].mean()) if alpha.any() else None,
        "holes_mae": float(diff[~alpha].mean()) if (~alpha).any() else None,
    }


def image(path):
    data = cv2.imread(str(path))
    if data is None:
        raise FileNotFoundError(path)
    return data[:, :, ::-1]


def panel(images, labels, t):
    views = []
    for img, label in zip(images, labels, strict=True):
        tile = np.zeros((516, 832, 3), np.uint8)
        tile[:36] = [15, 25, 32]
        tile[36:] = img
        cv2.putText(tile, label, (12, 24), 0, 0.63, (158, 243, 202), 1, cv2.LINE_AA)
        cv2.putText(
            tile, f"{t + 1:03d}", (770, 24), 0, 0.6, (225, 236, 248), 1, cv2.LINE_AA
        )
        views.append(tile)
    return np.hstack(views)


def score(a):
    from new_v1 import write_video

    folder = projection(a.out)
    alpha, dynamic = masks(folder)
    generated = np.load(a.out / "frames.npy", mmap_mode="r")
    if len(alpha) != len(generated) or len(alpha) != a.frames:
        raise ValueError("Frame count mismatch")
    rows = []
    panels = []
    for t, frame in enumerate(generated):
        rgb = image(folder / f"frames_pc/{t:04}.png")
        row = {
            "frame": t + 1,
            "coverage": float(alpha[t].mean()),
            "motion": float(dynamic[t].mean()),
        }
        imgs = [rgb, frame]
        labels = ["Projection", "DriveRender 1.3B / 2-step"]
        if a.view == "front":
            target = image(a.out / f"reference/rgb/{t:04}.png")
            row.update(errors(frame, target, alpha[t]))
            row["projection_seen_mae"] = errors(rgb, target, alpha[t])["seen_mae"]
            imgs.append(target)
            labels.append("Held-out / CAM_FRONT")
        panels.append(panel(imgs, labels, t))
        rows.append(row)
    means = {
        k: float(np.mean([r[k] for r in rows if r[k] is not None]))
        for k in rows[0]
        if k != "frame" and any(r[k] is not None for r in rows)
    }
    write(a.out / "metrics.json", {"mean": means, "frames": rows})
    print(means)
    write_video(a.out / "comparison.mp4", np.stack(panels))
