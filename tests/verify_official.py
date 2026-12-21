"""Independent optional GPU replay. Import an unmodified official commit from Git."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
import yaml

REV = "1179cbdd0229e3dc89946d66f1fa25508086a627"


def replay(root, args):
    sys.path.insert(0, str(root))
    from driverender import rollout
    from driverender.dataset import inspect_input, load_sample
    from driverender.loading import load_pipeline
    from realityview import PROMPT

    assert Path(rollout.__file__).resolve().is_relative_to(root.resolve())
    measured = json.loads((args.output / "results.json").read_text())
    case = inspect_input(args.input, measured["warmup"]["frames"])
    pipe = load_pipeline(
        args.checkpoint,
        args.wan_dir,
        yaml.safe_load((root / "driverender/configs/driverender.yaml").read_text()),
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
        cache_dir=args.cache_dir,
    )
    pipe.point_cache = None
    digest = hashlib.sha256()

    class Writer:
        def append_data(self, frame):
            digest.update(frame.tobytes())

    seed = measured["seed"]
    torch.manual_seed(seed)
    result = rollout.generate(pipe, load_sample(case), PROMPT, 2, "euler", seed, Writer())
    result.update(official=REV, rgb_sha256=digest.hexdigest())
    if not measured["runs"] or any(
        r["rgb_sha256"] != digest.hexdigest() for r in [measured["warmup"], *measured["runs"]]
    ):
        raise ValueError("Upstream RGB differs")
    (args.output / "upstream.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Pristine upstream RGB matches", digest.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("realityview/examples/pandaset/001"))
    p.add_argument("--wan-dir", type=Path, default=os.getenv("WAN_DIR", "checkpoints/Wan2.1"))
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=os.getenv("DR_CKPT", "checkpoints/1.3b_2step.safetensors"),
    )
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/driverender"))
    p.add_argument("--output", type=Path, default=Path("output/new-v1"))
    a = p.parse_args()
    torch.set_num_threads(4)
    files = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=zip",
            REV,
            "driverender",
            "realityview/__init__.py",
            "realityview/config.py",
        ]
    )
    with TemporaryDirectory() as temp, ZipFile(io.BytesIO(files)) as archive:
        archive.extractall(temp)
        replay(Path(temp), a)
