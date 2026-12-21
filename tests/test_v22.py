"""Guards for the V22 first-sigma residual experiment.

V22 keeps the author's two-evaluation Euler sampler.  It adds a V21 residual
only to the first evaluation of each of the two windows, leaving each second
evaluation untouched.  These tests pin that budget: two windows and two
evaluations per window are not silently changed into a one-step run.
"""

import json
import unittest
from pathlib import Path

from rvr.experiments.v22 import ARMS, residual_key


class V22Tests(unittest.TestCase):
    def test_residual_only_on_first_evaluation_of_each_window(self):
        self.assertEqual(
            [residual_key(i) for i in range(4)],
            ["first", None, "self_history", None],
        )
        self.assertEqual(ARMS, ("plain", "teacher", "v21", "v22"))

    def test_four_rotations_cover_every_arm_once_per_round(self):
        order = [ARMS[i:] + ARMS[:i] for i in range(len(ARMS))]
        for row in order:
            self.assertEqual(set(row), set(ARMS))
            self.assertEqual(len(row), len(ARMS))
        for arm in ARMS:
            self.assertEqual(sum(row.count(arm) for row in order), len(ARMS))

    @unittest.skipUnless(Path("benchmarks/v22.json").exists(), "V22 result not produced yet")
    def test_matched_results_have_the_expected_shape(self):
        benchmark = json.loads(Path("benchmarks/v22.json").read_text(encoding="utf-8"))
        self.assertEqual(set(benchmark), {"follow", "front"})
        self.assertEqual(set(benchmark["follow"]), {"jp1341", "jp3525", "jp18277"})
        self.assertEqual(set(benchmark["front"]), {"jp3525", "jp18277"})
        for group in benchmark.values():
            for result in group.values():
                for arm in ("plain", "teacher", "raw1", "v21", "v22"):
                    self.assertIn(arm, result)
                    self.assertIn("mae", result[arm])
        for site in benchmark["follow"].values():
            self.assertEqual(site["teacher"]["mae"], 0.0)
        for site in benchmark["front"].values():
            # The real held-out camera is not supposed to be a relocated teacher.
            self.assertGreater(site["teacher"]["mae"], 0.0)


if __name__ == "__main__":
    unittest.main()
