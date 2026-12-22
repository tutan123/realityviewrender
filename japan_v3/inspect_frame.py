"""Locate a follow-view artifact by projecting each source camera separately."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import yaml

from realityview import config, render
from realityview.preprocessing import cameras, cloud

from .data import read, write
from .evaluate import image, masks, projection
from .geometry import register


def overlay(rgb, moving):
    rgb = rgb.copy()
    rgb[moving] = rgb[moving] * 0.45 + np.array([255, 64, 18]) * 0.55
    return rgb


def tile(frame, text):
    a = np.full((290, 448, 3), [18, 26, 32], np.uint8)
    a[31:] = cv2.resize(frame, (448, 259), interpolation=cv2.INTER_AREA)
    cv2.putText(a, text, (9, 21), 0, 0.5, (180, 244, 222), 1, cv2.LINE_AA)
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frame", type=int, required=True)
    p.add_argument(
        "--roi",
        type=int,
        nargs=4,
        required=True,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
    )
    a = p.parse_args()
    cv2.setNumThreads(1)
    root = a.run
    folder = projection(root)
    s = folder.name
    t = a.frame - 1
    x, y, r, b = a.roi
    cfg = (
        read(root / "config.json")
        if (root / "config.json").exists()
        else yaml.safe_load((root / "config.yaml").read_text())
    )
    if not (0 <= x < r <= 832 and 0 <= y < b <= 480 and 0 <= t < cfg["num_frames"]):
        p.error("Invalid frame or rectangle")
    if (root / "experiment.json").exists() and read(root / "experiment.json")[
        "options"
    ]["view"] != "follow":
        p.error("Choose a follow experiment")
    cache = config.depth_root(cfg) / s
    with ExitStack() as stack:
        register(stack)
        scene, _, poses, scans, maps = cloud.scene_inputs(
            cfg, s, cache, cfg["align_lidar"]
        )
        data = cloud.read_frame(
            cache, scene, t, maps, poses[t], scans[t], cfg["align_lidar"], "japan"
        )
    imgs = [cameras.read_rgb(scene, t, c, m) for c, m in enumerate(maps)]
    xyz, colors, valid = render.unproject(
        data, imgs, filter_flying_points=cfg["filter_flying_points"]
    )
    with np.load(folder / "camera_pose.npz") as pack:
        target = pack["cam_c2w_world"][t]
        k = pack["intrinsics"][t]
    if k.shape == (4,):
        fx, fy, cx, cy = k
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)

    def project(mask):
        pts = (xyz[mask], colors[mask], data["moving"][mask])
        return render.project({t: pts}, t, target, k, coverage_warping=False)[0]

    region = np.s_[y:b, x:r]

    def share(mask):
        return float(mask[region].mean())

    current, _, ok, moving = project(valid)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    results = []
    for i, name in enumerate(
        ("Front", "Front left", "Front right", "Rear left", "Rear right", "Rear")
    ):
        use = np.zeros_like(valid)
        use[i] = valid[i]
        rgb, _, seen, dyn = project(use)
        results.append({"camera": name, "covered": share(seen), "dynamic": share(dyn)})
        z = data["depth"][i]
        heat = np.uint8(np.clip(240 - 65 * np.log1p(np.maximum(z, 0)), 0, 255))
        heat = cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)[:, :, ::-1]
        heat[~valid[i]] = 0
        source = overlay(cv2.resize(imgs[i], z.shape[::-1]), data["moving"][i])
        rows.append(
            np.hstack(
                [
                    tile(source, name + " / GMOS-S"),
                    tile(heat, "Depth / filtered"),
                    tile(overlay(rgb, dyn), "Single view / moving in orange"),
                ]
            )
        )
    alpha, dyn = masks(folder)
    final = image(folder / f"frames_pc/{t:04}.png")
    output = (
        np.load(root / "frames.npy", mmap_mode="r")[t]
        if (root / "frames.npy").exists()
        else image(root / f"frame{a.frame:02}.png")
    )

    def crop(frame):
        crop = frame[region]
        return cv2.copyMakeBorder(
            crop,
            0,
            0,
            0,
            max(0, int(crop.shape[0] * 832 / 480) - crop.shape[1]),
            cv2.BORDER_CONSTANT,
        )

    last = [
        tile(current, "All / current only"),
        tile(final, "Actual projection + ego"),
        tile(output, "DriveRender 1.3B"),
    ]
    for view in last:
        cv2.rectangle(
            view,
            (round(x * 448 / 832), 31 + round(y * 259 / 480)),
            (round(r * 448 / 832), 31 + round(b * 259 / 480)),
            (255, 197, 65),
            1,
        )
    rows.append(np.hstack(last))
    rows.append(
        np.hstack(
            [
                tile(crop(overlay(current, moving)), "Moving / current"),
                tile(crop(overlay(final, alpha[t] & ~ok)), "Added history or ego"),
                tile(crop(output), "Output detail"),
            ]
        )
    )
    name = a.out / f"frame-{a.frame}"
    if not cv2.imwrite(
        str(name.with_suffix(".jpg")),
        np.vstack(rows)[:, :, ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    ):
        raise OSError("Cannot write diagnostic")
    stats = {
        "frame": a.frame,
        "roi": a.roi,
        "current": share(ok),
        "moving": share(moving),
        "final": share(alpha[t]),
        "added": share(alpha[t] & ~ok),
        "uncovered": share(~alpha[t]),
        "individual": results,
    }
    write(name.with_suffix(".json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
