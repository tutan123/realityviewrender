"""Regression constraints for the matched-window comparisons."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from rvr.evaluation.v21_score import measure
from rvr.official.official_v12 import read_bf16
from rvr.official.v21 import MODES
from rvr.training.psr21 import TRAIN, VALID, seed_for, state


class V21Tests(unittest.TestCase):
    def test_staged_loader_matches_bf16_exactly(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.safetensors"
            values = dict(b=torch.randn(3, 7).bfloat16(), a=torch.arange(22).bfloat16())
            save_file(values, str(path))
            read = read_bf16(path, "cpu")
            for k, x in values.items():
                self.assertTrue(torch.equal(read[k], x))
            save_file(dict(w=torch.ones(1)), str(path))
            with self.assertRaises(ValueError):
                read_bf16(path, "cpu")

    def test_continuation(self):
        z = torch.arange(5).view(1, 1, 5, 1, 1)
        self.assertEqual(state(z).flatten().tolist(), [2, 3, 4])
        with self.assertRaises(ValueError):
            state(z[:, :, :4])
        self.assertFalse(set(TRAIN).intersection(VALID))
        self.assertEqual(seed_for("jp1341"), 58341)
        self.assertEqual(MODES["v21"], ("first", "self_history"))
        self.assertEqual(MODES["teacher_then_v21"], ("teacher", "teacher_history"))

    def test_measure_alignment(self):
        x = np.zeros((4, 32, 32, 3), np.uint8)
        self.assertEqual(measure(x, x)["mae"], 0)
        self.assertEqual(measure(x, x + 2)["delta"], 0)
        with self.assertRaises(ValueError):
            measure(x, x[:-1])

    def test_matched_results(self):
        d = json.loads(Path("benchmarks/v21.json").read_text())
        self.assertEqual(tuple(d["cases"]), VALID)
        self.assertEqual(tuple(d["train"]), TRAIN)
        for r in d["cases"].values():
            self.assertEqual(r["v20"]["first"], r["v20_history_only"]["first"])
            self.assertEqual(r["teacher_then_v21"]["first"]["mae"], 0)
            self.assertEqual(r["v21"]["first"], r["v21_teacher_fit"]["first"])
        for key, plan in MODES.items():
            self.assertEqual(
                d["speed_jp1341"][key]["steps"], [2 if h == "teacher" else 1 for h in plan]
            )
