"""Index native 10 Hz Japan samples and bridge the official nuScenes exporters."""

import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from preprocess.nuscenes import CAMERAS

LIDAR = "LIDAR_TOP"
WIDE = "CAM_FRONT_WIDE"
FRONT = CAMERAS[0]


def channels(view):
    return (WIDE if view == "front" else FRONT, *CAMERAS[1:])


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, default=str, allow_nan=False), encoding="utf8"
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def windows(n, before, after, mode):
    """Indices into a contiguous image directory, one 5-frame group per target."""
    lo, hi = (
        (0, n + before + after - 1) if mode == "extend" else (before, before + n - 1)
    )
    if mode not in ("extend", "clip", "past") or min(n - 1, before, after) < 0:
        raise ValueError("Invalid temporal context")
    return [
        [min(i if mode == "past" else hi, max(lo, i + j)) for j in range(-2, 3)]
        for i in range(before, before + n)
    ]


def validate_times(times):
    t = np.asarray(times, dtype=np.int64)
    if t.ndim != 2 or not t.size or np.abs(t - t[:, :1]).max() > 50000:
        raise ValueError("Sensor skew exceeds 50 ms or no complete samples")
    if np.any(np.diff(t, axis=0) <= 0) or np.any(np.diff(t[:, 0]) > 150000):
        raise ValueError("Missing, repeated or unordered 10 Hz exposures")
    return t


class Japan:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.dataroot = str(self.root)

        def rows(key):
            return read(self.root / "v2.X-train" / (key + ".json"))

        self.tables = {
            k: {r["token"]: r for r in rows(k)}
            for k in (
                "sensor",
                "calibrated_sensor",
                "ego_pose",
                "sample",
                "sample_data",
            )
        }
        scenes = {s["token"]: s["name"].removeprefix("scene-") for s in rows("scene")}
        self.clips = {}
        for r in self.tables["sample"].values():
            r["data"] = {}
            self.clips.setdefault(scenes[r["scene_token"]], []).append(r)
        for seq in self.clips.values():
            seq.sort(key=lambda r: r["timestamp"])
        for row in self.tables["sample_data"].values():
            if not row["is_key_frame"] or not row["filename"].startswith("samples/"):
                continue
            cal = self.get("calibrated_sensor", row["calibrated_sensor_token"])
            name = self.get("sensor", cal["sensor_token"])["channel"]
            if name not in (*CAMERAS, WIDE, LIDAR):
                continue
            by_camera = self.get("sample", row["sample_token"])["data"]
            if name in by_camera:
                raise ValueError("Duplicate camera in sample")
            by_camera[name] = row["token"]

    def get(self, table, token):
        return self.tables[table][token]

    def row(self, sample, ch):
        return self.get("sample_data", sample["data"][ch])

    def file(self, row):
        path = (self.root / row["filename"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Sensor path outside dataset")
        return path

    def has(self, r, names):
        return all(
            ch in r["data"] and self.file(self.row(r, ch)).is_file() for ch in names
        )

    def inventory(self):
        result = []
        for site, seq in self.clips.items():
            start = None
            for i, r in enumerate(seq + [None]):
                present = r is not None and self.has(r, (*CAMERAS, LIDAR))
                if start is not None and (
                    not present
                    or seq[i - 1]["next"] != r["token"]
                    or not 0 < r["timestamp"] - seq[i - 1]["timestamp"] <= 150000
                ):
                    result.append(
                        {
                            "scene": site,
                            "start": start,
                            "frames": i - start,
                            "wide": all(self.has(x, [WIDE]) for x in seq[start:i]),
                            "span_s": (
                                seq[i - 1]["timestamp"] - seq[start]["timestamp"]
                            )
                            / 1e6,
                        }
                    )
                    start = None
                if present and start is None:
                    start = i
        return result

    def select(self, site, start, count, view, mode):
        seq = self.clips[site]
        stop = start + count
        cams = channels(view)
        req = (*cams, LIDAR) if view == "follow" else (*cams, LIDAR, FRONT)
        if start < 0 or count < 17 or stop > len(seq):
            raise ValueError("Invalid scene range")
        target = seq[start:stop]
        for i, r in enumerate(target, start):
            if not self.has(r, req):
                raise FileNotFoundError(f"{site} missing sensor at {i}")
        lo, hi = start, stop
        if mode == "extend":
            for _ in range(2):
                if lo and self.has(seq[lo - 1], cams):
                    lo -= 1
                if hi < len(seq) and self.has(seq[hi], cams):
                    hi += 1
        support = seq[lo:hi]
        if any(a["next"] != b["token"] for a, b in itertools.pairwise(support)):
            raise ValueError("Discontinuous source tokens")
        for ch in cams:
            cal = {self.row(r, ch)["calibrated_sensor_token"] for r in support}
            if len(cal) != 1 or any(
                (
                    self.get("calibrated_sensor", cal.pop()).get("distortion") or {}
                ).values()
            ):
                raise ValueError("Expected a fixed rectified rig")
        validate_times([[self.row(r, ch)["timestamp"] for ch in cams] for r in support])
        times = validate_times(
            [[self.row(r, ch)["timestamp"] for ch in req] for r in target]
        )
        if view == "front":
            for r in target:
                if self.file(self.row(r, FRONT)) in {
                    self.file(self.row(r, ch)) for ch in cams
                }:
                    raise ValueError("Target camera leaked into inputs")
        return target, {
            "scene": "scene-" + site,
            "start": start,
            "times": times.tolist(),
            "samples": target,
            "cameras": cams,
            "context": [start - lo, hi - stop],
            "mode": mode,
            "sources": [[self.row(r, ch)["filename"] for ch in cams] for r in support],
            "support_tokens": [r["token"] for r in support],
        }


def convert(args):
    from preprocess.nuscenes import nuscenes_preprocess as ns

    from .pcd import load_xyz

    db = Japan(args.data)
    samples, meta = db.select(
        args.scene, args.start, args.frames, args.view, args.context
    )
    s = args.out / "processed" / args.scene
    for d in ("lidar", "images", "extrinsics", "intrinsics", "lidar_pose"):
        (s / d).mkdir(exist_ok=True, parents=True)

    class PointCloud:
        @classmethod
        def from_file(cls, path):
            xyz = load_xyz(path)
            obj = cls()
            obj.points = np.vstack([xyz.T, np.zeros(len(xyz), np.float32)])
            return obj

    processor = ns.NuScenesProcessor.__new__(ns.NuScenesProcessor)
    processor.nusc = db
    processor.save_dir = str(s.parent)
    processor.lidar_list = [LIDAR]
    processor.cam_list = meta["cameras"]
    clip = {
        "first_sample_token": samples[0]["token"],
        "last_sample_token": samples[-1]["token"],
    }
    processor.save_image(clip, int(args.scene))
    processor.save_calib(clip, int(args.scene))
    with patch.object(ns, "LidarPointCloud", PointCloud):
        processor.save_lidar(clip, int(args.scene))
    meta["rig"] = db.get(
        "calibrated_sensor",
        db.row(samples[0], meta["cameras"][0])["calibrated_sensor_token"],
    )
    np.savetxt(s / "front_rig.txt", processor._transform(meta["rig"]))
    if args.view == "front":
        # Store RGB outside the input tree. Only poses and intrinsics enter projection.
        import cv2

        from realityview.preprocessing.cameras import camera_maps, read_rgb

        ref = args.out / "reference"
        for d in ("images", "intrinsics", "rgb"):
            (ref / d).mkdir(parents=True, exist_ok=True)
        import shutil

        target = []
        for t, sample in enumerate(samples):
            row = db.row(sample, FRONT)
            pose, cal = processor._sensor_pose(row)
            if any((cal.get("distortion") or {}).values()):
                raise ValueError("Unrectified target")
            K = np.asarray(cal["camera_intrinsic"])
            np.savetxt(ref / "intrinsics/0.txt", [K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
            shutil.copyfile(db.file(row), ref / f"images/{t:03}_0.jpg")
            m = camera_maps(ref, 0, t)
            target.append((pose, m["k"]))
            if not cv2.imwrite(
                str(ref / f"rgb/{t:04}.png"), read_rgb(ref, t, 0, m)[:, :, ::-1]
            ):
                raise OSError("Cannot save reference")
        np.savez(
            s / "target.npz",
            poses=np.stack([x[0] for x in target]),
            K=np.stack([x[1] for x in target]),
        )
    write(s / "source.json", meta)
    print(
        "Converted",
        args.scene,
        args.frames,
        meta["cameras"],
        "extra context",
        meta["context"],
    )
