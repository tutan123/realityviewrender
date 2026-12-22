"""CPU tests for dataset isolation, streaming boundaries and paired measurements."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from japan_v3.data import FRONT, WIDE, Japan, channels, validate_times, windows
from japan_v3.evaluate import errors, masks
from japan_v3.geometry import front_mounts


class JapanTests(unittest.TestCase):
    def test_clip_and_extended_last_center(self):
        self.assertEqual(windows(17, 0, 0, "clip")[-1], [14, 15, 16, 16, 16])
        self.assertEqual(windows(17, 0, 2, "extend")[-1], [14, 15, 16, 17, 18])
        self.assertEqual(windows(17, 1, 0, "extend")[0], [0, 0, 1, 2, 3])
        self.assertEqual(windows(17, 2, 2, "extend")[0], [0, 1, 2, 3, 4])
        self.assertEqual(
            [row[2] for row in windows(17, 2, 2, "extend")], list(range(2, 19))
        )

    def test_past_mask_context(self):
        groups = windows(17, 0, 0, "past")
        self.assertTrue(all(max(g) == g[2] == t for t, g in enumerate(groups)))
        self.assertEqual(groups[8], [6, 7, 8, 8, 8])

    def test_heldout_never_in_source(self):
        self.assertNotIn(FRONT, channels("front"))
        self.assertIn(WIDE, channels("front"))
        self.assertNotIn(WIDE, channels("follow"))
        self.assertEqual(len(set(channels("front"))), 6)

    def test_timing(self):
        validate_times([[0, 100], [100000, 100100]])
        for bad in ([[0, 70000]], [[0, 0], [0, 0]], [[0, 0], [200000, 200000]]):
            with self.assertRaises(ValueError):
                validate_times(bad)

    def test_missing_frame_splits_inventory(self):
        db = Japan.__new__(Japan)
        db.clips = {
            "3525": [
                {"token": i, "timestamp": i * 100000, "next": i + 1} for i in range(7)
            ]
        }
        db.has = lambda r, chs: r["token"] != 3
        self.assertEqual(
            [(r["start"], r["frames"]) for r in db.inventory()], [(0, 3), (4, 3)]
        )

    def test_camera_change(self):
        rig = np.eye(4)
        rig[2, 3] = 1.3
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 0, 3] = [0, 2, 4]
        targets = poses.copy()
        targets[:, 1, 3] = [0.1, 0.11, 0.12]
        cams = front_mounts(rig, poses, targets)
        np.testing.assert_allclose(poses @ np.linalg.inv(rig) @ cams, targets)

    def test_mask_domain(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(
                path / "masks.npz",
                shape=[1, 1, 8],
                alpha=np.uint8([0]),
                dynamic=np.uint8([128]),
            )
            with self.assertRaises(ValueError):
                masks(path)

    def test_source_equality_includes_lidar_and_timing(self):
        from copy import deepcopy

        from japan_v3.reuse import identity

        names = channels("follow")
        meta = {
            "scene": "scene-3525",
            "times": [[10] * 7],
            "cameras": names,
            "samples": [{"token": "t", "data": {k: k for k in (*names, "LIDAR_TOP")}}],
        }
        changed = deepcopy(meta)
        self.assertEqual(identity(meta), identity(changed))
        changed["samples"][0]["data"]["LIDAR_TOP"] = "other"
        self.assertNotEqual(identity(meta), identity(changed))
        shifted = deepcopy(meta)
        shifted["times"][0][2] += 1
        self.assertNotEqual(identity(meta), identity(shifted))

    def test_invalid_arguments(self):
        import contextlib
        import io

        from japan_v3.__main__ import parse

        args = ["--data", ".", "--start", "0", "--out", "here", "--scene"]
        for invalid in [
            ["../abc"],
            ["3525", "--overlap", "4"],
            ["3525", "--frames", "0"],
        ]:
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(args + invalid)

    def test_guard_only_affects_new_pixels_near_motion(self):
        from japan_v3.geometry import guard_history

        seen = np.array([[True, True, False, False, False]])
        motion = np.array([[False, True, False, False, False]])
        base = (None, None, seen, motion)
        mixed = (
            np.ones((1, 5, 3), np.uint8),
            np.ones((1, 5)),
            np.ones_like(seen),
            motion.copy(),
        )
        self.assertEqual(guard_history(base, mixed, 0), 0)
        self.assertEqual(guard_history(base, mixed, 1), 1)
        np.testing.assert_equal(mixed[2], [[True, True, False, True, True]])
        np.testing.assert_equal(mixed[3], motion)
        self.assertTrue(np.all(mixed[0][0, 2] == 0))
        self.assertTrue(np.isinf(mixed[1][0, 2]))

    def test_burst_delivery(self):
        from japan_v3.timings import summarize

        info = {"frames": 3, "seconds": 6, "available": [4, 4, 5]}
        report = summarize(info)
        self.assertEqual(report["fps"], 0.5)
        self.assertEqual(report["max_ms"], 1000)
        self.assertEqual(report["p50_ms"], 500)
        with self.assertRaises(ValueError):
            summarize({**info, "available": [1, 4, 3]})

    def test_stream_projection_alignment(self):
        from japan_v3.compare import geometry
        from realityview.streaming.cache import write_window

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "windows"
            out.mkdir()
            (root / "timings.json").write_text("{}", encoding="utf8")
            view = np.zeros((480, 832, 3), np.uint8)
            dark = np.zeros(view.shape[:2], bool)
            poses = np.stack([np.eye(4)] * 2)
            poses[1, 0, 3] = 1.0
            k = np.ones((2, 4), np.float32)
            write_window(
                out / "000001-000002.npz", [(view, ~dark, dark)], k[1:], poses[1:]
            )
            with self.assertRaises(ValueError):
                geometry(root, 2)
            write_window(
                out / "000000-000001.npz", [(view, dark, dark)], k[:1], poses[:1]
            )
            target, intr, coverage = geometry(root, 2)
            np.testing.assert_array_equal(target, poses)
            np.testing.assert_array_equal(intr, k)
            np.testing.assert_array_equal(coverage, [0.0, 1.0])
            with self.assertRaises(ValueError):
                geometry(root, 3)

    def test_eight_second_boundaries(self):
        extended = windows(80, 2, 2, "extend")
        clip = windows(80, 2, 2, "clip")
        self.assertEqual(
            [i for i in range(80) if extended[i] != clip[i]], [0, 1, 78, 79]
        )
        self.assertEqual([60 + i for i in range(80) if i in (28, 36)], [88, 96])

    def test_error_domain(self):
        rgb = np.zeros((1, 2, 3), np.uint8)
        gt = rgb.copy()
        gt[0, 1] = 255
        self.assertEqual(
            errors(rgb, gt, np.array([[True, False]])),
            {"mae": 0.5, "seen_mae": 0.0, "holes_mae": 1.0},
        )
        self.assertIsNone(errors(rgb, gt, np.ones((1, 2), bool))["holes_mae"])


if __name__ == "__main__":
    unittest.main()
