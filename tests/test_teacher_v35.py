"""Exercise the teacher matrix without torch, model downloads or a GPU."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import teacher_v35 as runner


class TeacherTests(unittest.TestCase):
    def test_default_runs_official_cpu_checks(self):
        with patch.object(sys, "argv", ["teacher_v35.py", "--models", "small", "large", "cost"]):
            runner.main()

    def test_execution_layout_and_reuse_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            out = folder / "out"
            for name in ("1.3b_2step.safetensors", "14b_4step.safetensors"):
                (folder / name).write_bytes(b"test")
            calls = []

            def simulate(cmd, check):
                self.assertTrue(check)
                if "--dry-run" in cmd or "prepare_v1.py" in cmd:
                    return
                dest = Path(cmd[cmd.index("--output") + 1])
                calls.append(
                    (
                        cmd[cmd.index("--model") + 1],
                        cmd[cmd.index("--steps") + 1],
                        cmd[cmd.index("--sampler") + 1],
                    )
                )
                path = dest / "pandaset_001" / "generated.mp4"
                path.parent.mkdir()
                path.write_bytes(b"test")

            argv = [
                "teacher_v35.py",
                "--execute",
                "--checkpoints",
                str(folder),
                "--output",
                str(out),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(runner.subprocess, "run", side_effect=simulate),
                patch.object(runner.shutil, "copytree"),
            ):
                runner.main()
                self.assertEqual(calls, [("1.3b", "2", "euler"), ("14b", "4", "dmd")])
                manifest = json.loads((out / "large" / "seed-0" / "run.json").read_text())
                self.assertEqual(manifest["movies"], [str(Path("pandaset_001/generated.mp4"))])
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    runner.main()
                self.assertEqual(len(calls), 2)
