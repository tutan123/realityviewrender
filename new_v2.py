"""New V2 diagnostic runner.

Same official 1.3B two-step model and scene as New V1.  This CLI adds opt-in
phase timing, a bounded live preview, and post-run diagnostic panels; it does
not change the generation configuration or the New V1 default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from driverender.assets import DEFAULT_WAN_DIR
from driverender.cli import DEFAULT_MODEL_CONFIG
from driverender.dataset import inspect_input, load_sample
from driverender.diagnostics import PhaseTrace, cuda_synchronizer
from driverender.loading import load_pipeline
from driverender.rollout import generate
from driverender.streaming import video_frames, video_tensor
from prepare_v1 import prepare
from realityview import PROMPT


class Capture:
    def __init__(self, trace=None, display=None):
        self.trace = trace
        self.display = display
        self.frames = []
        self.times = []

    def append_data(self, frame):
        now = time.perf_counter()
        index = len(self.frames)
        self.times.append(now)
        self.frames.append(frame)
        if self.trace is not None:
            self.trace.note("rgb_to_caller", frame=index)
        if self.display is not None:
            self.display.submit(frame, index)


def _relative(trace, t):
    return round(t - trace.start, 6)


def write_video(path, frames, fps=10):
    import subprocess
    h, w = frames.shape[1:3]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Video export failed")


def _panel_frame(texts, tiles, width=416, height=240):
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (width * 3, (height + 25) * 2 + 30), (14, 20, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), texts["title"], fill=(245, 240, 220))
    for slot, name in enumerate(("source", "projection", "mask", "vae_recon", "generated")):
        x = (slot % 3) * width
        y = 30 + (slot // 3) * (height + 25)
        tile = tiles.get(name)
        if tile is not None:
            image = Image.fromarray(tile)
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y))
        draw.text((x + 5, y + 3), texts.get(name, name), fill=(255, 225, 150))
    return canvas


def _projection_vae_recon(pipe, frame):
    with torch.inference_mode():
        pipe.vae.clear_cache()
        latents = pipe.vae.encode(video_tensor(frame[None], pipe))
        decoded = pipe.vae.streaming_decode(latents)
        return video_frames(decoded)[0].copy()


def write_panels(pipe, sample, frames, outdir, selected):
    from PIL import Image
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(frames)
    alpha = sample["point_cloud_alpha_mask"]
    motion = sample["point_cloud_motion_mask"]
    coverage = alpha.reshape(n, -1).mean(axis=1)
    moving = motion.reshape(n, -1).mean(axis=1)
    hist = sample.get("history_video")
    made = []
    for index in selected:
        if not 0 <= index < n:
            continue
        projection = np.asarray(sample["point_cloud_video"][index])
        try:
            recon = _projection_vae_recon(pipe, projection)
        except Exception as error:  # panels are diagnostic, never abort generation
            recon = None
            print("VAE panel failed:", error, flush=True)
        greymask = (alpha[index].astype(np.uint8) * 255)
        mask_rgb = np.repeat(greymask[..., None], 3, axis=2)
        moving_rgb = motion[index].astype(np.uint8) * 255
        mask_rgb[motion[index]] = np.stack(
            [np.maximum(mask_rgb[motion[index]][:, 0], moving_rgb[motion[index]]),
             mask_rgb[motion[index]][:, 1],
             mask_rgb[motion[index]][:, 2]], axis=1
        )
        source = np.asarray(hist[index]) if hist is not None else None
        tiles = dict(source=source, projection=projection, mask=mask_rgb,
                     vae_recon=recon, generated=frames[index])
        texts = dict(title=f"New V2 diagnostic · frame {index} · alpha {coverage[index]:.1%} · motion {moving[index]:.1%}",
                     source="source camera" if source is not None else "source camera N/A",
                     projection="projection input", mask="valid mask (grey), motion (red)",
                     vae_recon="VAE recon of projection", generated="generated frame")
        canvas = _panel_frame(texts, tiles)
        png = out / f"frame_{index:04d}.png"
        canvas.save(png)
        made.append(str(png))
    return dict(alpha_fraction=coverage.tolist(), motion_fraction=moving.tolist(),
                panels=made, source_camera_available=hist is not None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("realityview/examples/pandaset/001"))
    parser.add_argument("--wan-dir", type=Path, default=DEFAULT_WAN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/1.3b_2step.safetensors"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/driverender"))
    parser.add_argument("--max-frames", type=int, default=37)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("output/new-v2/pandaset001"))
    parser.add_argument("--whole-window", action="store_true", help="use the official whole-window writer instead of early frames")
    parser.add_argument("--point-cache", action="store_true", help="keep official whole-point-cloud latent cache")
    parser.add_argument("--display", action="store_true", help="open a bounded live OpenCV preview")
    parser.add_argument("--display-scale", type=float, default=1.0)
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    parser.add_argument("--panels", action="store_true", help="write per-frame diagnostic panels")
    parser.add_argument("--panel-frames", default="0,16,20,21,28,36")
    parser.add_argument("--no-frames", action="store_true", help="do not save frames.npy/mp4")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    started = time.perf_counter()
    prepare(args.wan_dir, args.cache_dir)
    torch.cuda.empty_cache()
    pipe = load_pipeline(
        args.checkpoint, args.wan_dir, yaml.safe_load(DEFAULT_MODEL_CONFIG.read_text()),
        device="cuda:0", model_size="1.3b", attention_backend="sdpa",
        fused_rope=False, compile_dit=False, dit_cuda_graph=False,
        vae_cuda_graph=False, vae_channels_last=True, vae_backend="wan",
        fixed_prompt=PROMPT, cache_dir=args.cache_dir,
    )
    if not args.point_cache:
        pipe.point_cache = None
    load_seconds = time.perf_counter() - started
    trace = PhaseTrace(sync=cuda_synchronizer("cuda:0"))
    with trace.span("input_inspect"):
        info = inspect_input(args.input, args.max_frames)
    with trace.span("input_load"):
        sample = load_sample(info)
    display = None
    if args.display:
        from driverender.live_display import LiveWindow
        with trace.span("live_display_init"):
            display = LiveWindow("DriveRender New V2", scale=args.display_scale)
    torch.manual_seed(args.seed)
    capture = Capture(trace=trace, display=display)
    with torch.inference_mode():
        run = generate(pipe, sample, PROMPT, 2, "euler", args.seed, capture,
                       early_frames=not args.whole_window, trace=trace)
    generation_end = time.perf_counter()
    display_result = None
    if display is not None:
        display_result = display.finish(wait_for_last=True, hold_seconds=args.hold_seconds)
        display_result["shown_relative"] = [
            _relative(trace, t) for t in display_result.pop("shown_times")
        ]
    trace.note("capture_complete", frames=len(capture.frames))
    frames = np.stack(capture.frames)
    if not args.no_frames:
        np.save(args.output / "frames.npy", frames)
        write_video(args.output / "generated.mp4", frames)
    panels = None
    if args.panels:
        selected = [int(x) for x in args.panel_frames.split(",") if x.strip()]
        with trace.span("panels_after_run"):
            panels = write_panels(pipe, sample, frames, args.output / "panels", selected)
    events = list(trace.events)
    report = dict(
        mode="new-v2-diagnostic", official="1179cbd", base="new-v1 cd38513",
        input=str(args.input), frames=len(frames), max_frames=args.max_frames,
        seed=args.seed, checkpoint=str(args.checkpoint), resolution=[832, 480],
        load_seconds=load_seconds, total_seconds=generation_end - trace.start,
        script_seconds=time.perf_counter() - trace.start,
        run=run, times_to_caller=[_relative(trace, t) for t in capture.times],
        display=display_result, panels=panels,
        rgb_sha256=hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest(),
        trace=dict(start=0.0, events=events, summary=trace.summary()),
    )
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"frames={len(frames)} total={report['total_seconds']:.3f}s "
          f"first={report['times_to_caller'][0]:.3f}s", flush=True)
    print(json.dumps(trace.summary(), indent=2), flush=True)


if __name__ == "__main__":
    main()
