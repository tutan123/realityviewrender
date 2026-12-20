"""Reinstate measured surfaces in empty target pixels, using only current LiDAR and source masks."""

import json
from pathlib import Path

import cv2
import numpy as np

from rvr.data.cross_scenes import JP, WIDE, Index, japan_groups
from rvr.data.japan_geometry_v15 import calibration, read_rgb
from rvr.data.nuscenes_mini import pose

ROOT = Path("tmp/base15")
OUT = Path("output/v20")


def project(xyz, mat, k, size):
    """Return point numbers, integer pixel centers and positive camera depths."""
    cam = xyz @ mat[:3, :3].T + mat[:3, 3]
    ids = np.flatnonzero((cam[:, 2] > 0.3) & np.isfinite(cam).all(1))
    uvz = cam[ids] @ k.T
    uv = np.floor(uvz[:, :2] / uvz[:, 2:] + 0.5).astype(np.int32)
    keep = ((uv >= 0) & (uv < size)).all(1)
    return ids[keep], *uv[keep].T, uvz[keep, 2]


def splat(shape, x, y, z, colors, valid):
    # No extrapolation to a bounding box. At least three neighboring returns
    # must support a 3x3 footprint. A nearer point wins an overlap.
    h, w = shape
    count = np.zeros(shape, np.float32)
    np.add.at(count, (y, x), 1)
    n = cv2.boxFilter(count, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    fill = (n >= 3) & ~valid
    result = np.zeros((h * w, 3), np.uint8)
    if len(z):
        start = np.argsort(z, kind="stable")
        xy = np.indices((3, 3)).reshape(2, -1) - 1
        xx = x[start, None] + xy[0]
        yy = y[start, None] + xy[1]
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        dst, idx = np.unique((xx + w * yy)[ok], return_index=True)
        result[dst] = colors[start[np.nonzero(ok)[0][idx]]]
    return result.reshape(h, w, 3), fill


def reconstruct(db, rows, pts, target, k, valid):
    h, w = valid.shape
    ego = pose(db.ego[rows[0]["ego_pose_token"]])
    lidar = db.sensor(rows[-1])
    local = np.linalg.inv(ego) @ lidar
    body = pts @ local[:3, :3].T + local[:3, 3]
    use = (np.abs(body[:, :2]) < [12, 8]).all(1) & (body[:, 2] > 0.18) & (body[:, 2] < 3.8)
    use &= (np.abs(body[:, :2]) > [2.5, 1.04]).any(1)
    pts = pts[use]
    ids, x, y, z = project(pts, np.linalg.inv(target) @ lidar, k, (w, h))
    raw = int(((x >= 210) & (y >= 120)).sum())
    colors = np.zeros((len(pts), 3), np.uint8)
    confidence = np.zeros(len(pts))
    for r in rows[:-1]:
        size = (504, 294)
        mat = np.linalg.inv(db.sensor(r)) @ lidar
        j, u, v, d = project(pts, mat, calibration(db, r, size), size)
        if not len(j):
            continue
        with np.load(ROOT / "masks" / (r["token"] + ".npz")) as f:
            if f["id"].item() != r["token"]:
                raise ValueError("Mask token mismatch")
            mask = np.unpackbits(f["mask"], count=np.prod(size)).reshape(size[::-1])
        nearest = np.full(mask.shape, np.inf)
        np.minimum.at(nearest, (v, u), d)
        # Prefer the least oblique available source. Reject occluded samples.
        score = d / np.linalg.norm(pts[j] @ mat[:3, :3].T + mat[:3, 3], axis=1)
        sel = (mask[v, u] != 0) & (d <= nearest[v, u] + 0.15) & (score > confidence[j])
        if not sel.any():
            continue
        colors[j[sel]] = read_rgb(db, r, size)[v[sel], u[sel]]
        confidence[j[sel]] = score[sel]
    good = confidence[ids] > 0
    rgb, added = splat((h, w), x[good], y[good], z[good], colors[ids[good]], valid)
    return rgb, added, raw, int(((x >= 210) & (y >= 120) & good).sum())


def apply_patch(data, folder):
    with np.load(folder / "surfaces.npz") as f:
        rgb, add = f["rgb"], f["add"]
    if add.shape != data["valid"].shape or np.any(add & data["valid"]):
        raise ValueError("Existing surface conflict")
    out = dict(data)
    out.update(
        valid=data["valid"] | add,
        motion=data["motion"] | add,
        warp=np.where(add[..., None], rgb, data["warp"]),
    )
    return out


def run():
    cv2.setNumThreads(1)
    db = Index(Path("tmp/cross/japan"), "v2.X-train", (WIDE,))
    for site in ("1341", "15367", "2144"):
        name = "jp" + site
        groups = japan_groups(db, site, JP[site], 37)
        origin = pose(db.ego[groups[0][0]["ego_pose_token"]])
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        with np.load(ROOT / "scenes/stream/follow" / name / "scene.npz") as data:
            target = origin @ data["target_c2w"]
            K = np.diag([320 / 832, 192 / 480, 1]) @ np.broadcast_to(data["target_K"], (37, 3, 3))
            mask = data["valid"]
            warp = data["warp"]
        colors, added, stats = [], [], []
        roi = np.s_[120:, 210:]
        for i, g in enumerate(groups):
            pts = np.fromfile(ROOT / "rig" / name / "lidar" / f"{i:03d}.bin", np.float32).reshape(
                -1, 4
            )[:, :3]
            valid = cv2.resize(mask[i].astype("f"), (320, 192), interpolation=cv2.INTER_AREA) >= 0.1
            rgb, extra, n, m = reconstruct(db, g[:7], pts, target[i], K[i], valid)
            colors.append(rgb)
            added.append(extra)
            stats.append([i + 1, n, m, int(valid[roi].sum()), int(extra[roi].sum()), int(extra.sum())])
            if i in (11, 16, 20, 24, 28):
                print(name, stats[-1], flush=True)
                preview = cv2.resize(warp[i], (320, 192), interpolation=cv2.INTER_AREA)
                preview[extra] = rgb[extra]
                cv2.imwrite(str(folder / f"preview{i + 1}.png"), preview[:, :, ::-1])
        np.savez(folder / "surfaces.npz", rgb=colors, add=added)
        (folder / "projection.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    run()
