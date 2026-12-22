"""Probe GMOS-S temporal sensitivity without changing the full run."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from .data import read, windows, write
from .device import configure
from .motion import Images, models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--camera", type=int, default=0, choices=range(6))
    p.add_argument("--frames", type=int, nargs="+", required=True, help="1-based")
    args = p.parse_args()
    a = read(args.run / "experiment.json")["options"]
    n = a["frames"]
    if min(args.frames) < 1 or max(args.frames) > n or a["context"] != "extend":
        p.error("Select valid 1-based frames in an extend experiment")
    meta = read(args.run / "processed" / a["scene"] / "source.json")
    c = args.camera
    name = meta["cameras"][c]
    root = Path(a["data"])
    paths = [(root / r[c]).resolve() for r in meta["sources"]]
    if not all(path.is_relative_to(root) for path in paths):
        raise ValueError("Invalid camera path")
    video = Images(paths)
    args.out.mkdir(parents=True, exist_ok=False)
    configure()
    import torch

    sys.path.insert(0, a["gmos_repo"])
    import inference_gmos_s as mod

    models_in = models(mod, Path(a["gmos_weights"]))
    sheet = Image.new("RGB", (3 * 480, 340 * len(args.frames)), (15, 25, 32))
    draw = ImageDraw.Draw(sheet)
    results = []
    for col, mode in enumerate(("clip", "extend", "past")):
        dest = args.out / mode
        ds = mod.video_dataset(
            video_path=None,
            video=video,
            seq_name=name,
            strides=[1],
            num_objs=20,
            sam_version="v2",
        )
        groups = windows(n, *meta["context"], mode)
        ds.samples = [groups[t - 1] for t in args.frames]
        loader = torch.utils.data.DataLoader(
            ds, num_workers=0, batch_size=1, pin_memory=False, shuffle=False
        )
        mod.inference(
            SimpleNamespace(save_base_dir=str(dest)),
            *models_in,
            loader,
            torch.device("cuda"),
            save_mode="mask",
            stride=1,
            offload_cpu=True,
            use_dino_cache=True,
        )
        for i, t in enumerate(args.frames):
            with Image.open(dest / "frame" / name / f"{i:05}.png") as m:
                mask = np.asarray(m) > 0
            frame = video[[groups[t - 1][2]]][0]
            frame[mask] = frame[mask] * 0.4 + np.array([255, 42, 0]) * 0.6
            share = float(mask.mean())
            results.append(
                {
                    "frame": t,
                    "camera": name,
                    "mode": mode,
                    "indices": groups[t - 1],
                    "foreground": share,
                }
            )
            sheet.paste(
                Image.fromarray(frame).resize((480, 310)), (col * 480, i * 340 + 30)
            )
            draw.text(
                (col * 480 + 12, i * 340 + 8),
                f"Frame {t}    {mode}    {share:.2%}",
                fill=(180, 248, 220),
            )
    sheet.save(args.out / "context.jpg", quality=95)
    write(args.out / "results.json", results)


if __name__ == "__main__":
    main()
