"""Checks for foreground projection, experiment controls and the moved entry points."""

import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from run import scripts
from rvr.geometry.v20_projection import apply_patch, project, splat


class ProjectionTests(unittest.TestCase):
    def test_project_visibility(self):
        p = np.array([[1, 2, 1], [0, 0, -2], [8, 1, 2], [1, 1, 0], [4, 2, 2]])
        ids, x, y, z = project(p, np.eye(4), np.eye(3), (4, 3))
        np.testing.assert_array_equal([ids, x, y, z], [[0, 4], [1, 2], [2, 1], [1, 2]])

    def test_nearest_does_not_spill_or_overwrite(self):
        valid = np.zeros((5, 5), bool)
        valid[0, 0] = True
        colors = np.array([[55, 0, 0], [0, 77, 0], [0, 0, 99], [0, 0, 66]], np.uint8)
        xy = np.array([0, 0, 1, 4])
        rgb, add = splat(valid.shape, xy, xy, np.array([3, 1, 2, 2]), colors, valid)
        self.assertEqual(int(add.sum()), 3)
        self.assertFalse(add[0, 0] or add[4, 4])
        np.testing.assert_array_equal(rgb[1, 1], colors[1])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "surfaces.npz", add=add, rgb=rgb)
            orig = dict(valid=valid, motion=valid.copy(), warp=np.full_like(rgb, 33))
            fixed = apply_patch(orig, folder)
            self.assertTrue(fixed["motion"][1, 1])
            np.testing.assert_array_equal(fixed["warp"][~add], orig["warp"][~add])
            with self.assertRaises(ValueError):
                apply_patch(fixed, folder)

    def test_measurements_and_protocol(self):
        d = json.loads(Path("benchmarks/v20.json").read_text())
        self.assertEqual(len(d["psr"]), 4)
        self.assertEqual(len(d["closed"]), 3)
        for case in d["closed"].values():
            self.assertEqual([case[a]["calls"] for a in ("teacher", "raw", "new")], [4, 2, 2])
        for group in d["follow"].values():
            self.assertEqual(len(group["added"]), 37)
            for i, near, accepted, old, new, total in group["added"]:
                self.assertLessEqual(accepted, near)
                self.assertLessEqual(old + new, 7920)
                self.assertLessEqual(new, total)


class RepositoryTests(unittest.TestCase):
    def test_entry_points(self):
        index = scripts()
        self.assertEqual(index["v15"], "rvr.official.v15")
        self.assertEqual(index["psr20"], "rvr.training.psr20")
        self.assertNotIn("model", index)
        for folder in ["docs", "reports", "rvr", "examples"]:
            for f in Path(folder).rglob("*.md"):
                if "sources" in f.parts:
                    continue  # mirrored external README/source snapshots keep upstream-relative links
                self.check_page(f, index)
        for f in [Path("README.md"), Path("TODO.md")]:
            self.check_page(f, index)

    def check_page(self, f, index):
        text = f.read_text(encoding="utf-8-sig")
        for link in re.findall(r"\]\(([^ )]+)\)", text):
            link = link.strip("<>")  # Markdown permits <destination with spaces>
            if ":" not in link and not link.startswith("#"):
                self.assertTrue((f.parent / link.split("#")[0]).exists(), (f, link))
        for name in re.findall(r"python run\.py ([a-z][a-z_0-9]*)", text):
            self.assertIn(name, index, (f, name))
