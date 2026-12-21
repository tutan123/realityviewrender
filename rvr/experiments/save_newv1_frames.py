"""Run the new-v1 worktree's own CLI once and save its raw uint8 frames for parity metrics."""
import os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NV = ROOT.parent / "DriveRender-NewV1"
os.chdir(NV)
sys.path.insert(0, str(NV))
for p in [ROOT / "tmp/v7/deps"]:
    if p.exists(): sys.path.append(str(p))
import new_v1

orig = new_v1.write_video
def save(path, frames):
    if Path(path).name == "new-v1.mp4":
        np.save(ROOT / "output/new_v1_compare/newv1_raw.npy", np.ascontiguousarray(frames))
    return orig(path, frames)

new_v1.write_video = save
sys.argv = ["new_v1.py", "--max-frames", "37", "--seed", "0",
            "--wan-dir", str(ROOT / "tmp/wan15_official"),
            "--checkpoint", str(ROOT / "1.3b_2step.safetensors"),
            "--input", "realityview/examples/pandaset/001",
            "--output", str(ROOT / "output/new_v1_compare/newv1_recheck")]
new_v1.main()
