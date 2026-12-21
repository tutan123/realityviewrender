"""Collect the A1 runtime measurements and failure records into one JSON."""
from __future__ import annotations
import json
from pathlib import Path
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/a1"


def main():
    rows = []
    for folder in sorted(OUT.iterdir()):
        if not folder.is_dir():
            continue
        metrics = folder / "metrics.json"
        error = folder / "error.json"
        if metrics.exists():
            d = json.loads(metrics.read_text())
            steady = [c["seconds"] for c in d["calls"][1:]]
            item = dict(variant=d["variant"], status="ok", family=d["family"],
                        input=d["input"], resolution=d["resolution"], frames=d["frames"],
                        steps=d["steps"], seed=d["seed"], profile=d["profile"],
                        backend=d["backend"], load_seconds=d["load_seconds"],
                        first_call_seconds=d["calls"][0]["seconds"],
                        steady_seconds=steady,
                        steady_median_seconds=statistics.median(steady) if steady else None,
                        steady_fps=(d["frames"] / statistics.median(steady)) if steady else None,
                        first_frame_seconds=d["calls"][0]["first_seconds"],
                        peak_mib=max(c["peak_mib"] for c in d["calls"]),
                        call_hashes=[c["sha256"] for c in d["calls"]],
                        deterministic=len({c["sha256"] for c in d["calls"]}) == 1)
            rows.append(item)
        elif error.exists():
            e = json.loads(error.read_text())
            rows.append(dict(variant=e["variant"], status="failed", profile=e["profile"],
                             error_last_line=e["error"].splitlines()[-1]))
    # Parity checks between saved uint8 first outputs.
    parity = []
    for a, b, note in [
        ("compact_old_wrapper", "compact_official_noaccel", "no fused RoPE, identical weights/math"),
        ("compact_old_wrapper", "compact_official_eager_fused_novae", "official fused FP32 RoPE"),
        ("compact_old_wrapper", "compact_official_eager_graph_novae", "official fused RoPE + DiT CUDA Graph"),
        ("native_old_wrapper", "native_official_eager_fused_novae", "official fused RoPE + fused/channels-last VAE"),
    ]:
        x = np.load(OUT / a / "first_frames.npy").astype("float32")
        y = np.load(OUT / b / "first_frames.npy").astype("float32")
        diff = x - y
        mse = float((diff ** 2).mean())
        parity.append(dict(a=a, b=b, note=note, mae=float(np.abs(diff).mean()),
                           rmse=float(mse ** 0.5), psnr=float(10 * np.log10(255 ** 2 / mse)) if mse else None,
                           max_abs=float(np.abs(diff).max()),
                           values_gt5=int((np.abs(diff) > 5).sum())))
    doc = dict(
        schema="drive-render-a1-runtime-v1",
        date="2026-12-20",
        machine=dict(gpu="NVIDIA GeForce RTX 3060 12GB", driver="621.47",
                     python="3.13.14", torch="2.8.0+cu128", official_expected_torch="2.10",
                     official_commit="1179cbdd0229e3dc89946d66f1fa25508086a627",
                     triton="vendored triton_windows 3.4.0.post21 (tmp/tesla/v4/moge/deps)",
                     note="Official package unchanged. Our a1_runtime_assets.py rebuilt an equivalent Wan2.1_VAE.pth from the local Diffusers VAE and installed the already-verified UMT5 prompt context into the official prompt cache. No downloads."),
        scope="37 frames for compact jp1341 follow (320x192, two window-end refs) and 17 frames for official native preview argoverse2/161 (832x480, orbit, reference-free); both 1.3B two-step Euler, seed58341. Native 37 frames and all full-default optimized paths fail on this box as separately recorded.",
        rows=rows,
        parity=parity,
        attempts=[
            dict(name="official_default_native_without_msvc", status="failed", reason="Inductor/Triton driver compile: Failed to find C compiler"),
            dict(name="official_default_native_with_msvc", status="failed", reason="After successful compile, static CUDA launcher raised OverflowError: Python int too large to convert to C long; no video produced"),
            dict(name="official_default_compact_with_msvc", status="failed", reason="Same Inductor static CUDA launcher OverflowError at sequence 3600; no video produced"),
            dict(name="official_eager_dit_graph_native17_vae_graph_on", status="failed", reason="CUDA OOM during VAE forward; graph pools plus 12GB budget"),
            dict(name="official_eager_dit_graph_native17_vae_graph_off", status="failed", reason="CUDA OOM during VAE forward at 480x832, 37 frames; 12GB budget"),
            dict(name="official_native37_fused_no_graph_channelslast", status="failed", reason="CUDA OOM during VAE forward at 37 native frames"),
            dict(name="official_native37_noaccel_channelslast_off", status="failed", reason="CUDA OOM during VAE forward at 37 native frames"),
            dict(name="native_old_wrapper_native37", status="failed", reason="CUDA OOM during VAE forward at 37 native frames (same available GPU budget)"),
            dict(name="official_native17_no_graph_fused_true_channelslast_false", status="failed", reason="CUDA OOM in VAE normalization; channels-last was needed to fit this native17 path on the current free GPU memory"),
            dict(name="official_native17_no_compile_dit_graph_fused_true_channelslast_true", status="ok", reason="Executable official subset; no finite CUDA Graph on native due memory"),
        ],
        decision=dict(
            full_default_executable=False,
            best_executable_official_compact="compact_official_eager_graph_novae (no compile, no VAE graph; DiT CUDA Graph + fused RoPE + channels-last VAE)",
            compact_old_median=5.745, compact_best_official_median=5.697,
            compact_change_percent=float((5.745-5.697)/5.745*100),
            native_cold_old=29.850, native_cold_official=24.838,
            native_cold_change_percent=float((29.850-24.838)/29.850*100),
            conclusion="The official full default compiles but its Inductor Triton kernel cannot launch on this Windows torch2.8/triton-windows stack, and graph/VAE graph combinations exceed 12GB. With the strongest executable official subset, compact V15+refs steady speed is effectively unchanged (about 1% of one seed, within run-to-run scale), so the prior V21 compact speed conclusion is not overturned. Official executable path is meaningfully faster at native 832x480 cold (about17%), and deterministic; full native37 does not fit on the currently available GPU memory. We must report 'official full default not executable here' rather than equate a fallback subset to official full runtime."
        )
    )
    path = ROOT / "benchmarks/a1_runtime.json"
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("wrote", path)
    for r in rows:
        if r["status"] == "ok":
            print(f'{r["variant"]:44} first={r["first_call_seconds"]:.3f} steady={r["steady_median_seconds"]:.3f} fps={r["steady_fps"]:.2f} peak={r["peak_mib"]:.0f} det={r["deterministic"]}')
        else:
            print(f'{r["variant"]:44} FAILED {r["error_last_line"][:100]}')


if __name__ == "__main__":
    main()
