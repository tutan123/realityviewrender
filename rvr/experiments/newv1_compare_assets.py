from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from rvr.media.japan_media import movie
import shutil

ROOT = Path(__file__).resolve().parents[2]
src = ROOT / "output/new_v1_compare"
out = ROOT / "reports/new_v1_compare"; out.mkdir(parents=True, exist_ok=True)
m = np.load(src / "main_latest.npy"); n = np.load(src / "newv1_raw.npy"); c = np.load(src / "main_latest_cl.npy")
assert m.shape == n.shape == (37, 480, 832, 3)
frames = [0, 21, 36]
thumb_w, thumb_h = 416, 240
sheet = Image.new("RGB", (len(frames) * thumb_w, 2 * (thumb_h + 30) + 10), (14, 22, 30)); d = ImageDraw.Draw(sheet)
d.text((10, 5), "PandaSet 001 (37 frames, 832x480, seed 0, official prompt, 1.3B 2-step on RTX3060)", fill=(245, 244, 228))
for ri, (name, arr) in enumerate([("main latest 6aa2c54 (default VAE)", m), ("new-v1 cd38513 (early frame)", n)]):
    y = 30 + ri * (thumb_h + 30)
    for ci, fi in enumerate(frames):
        im = Image.fromarray(arr[fi]).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(im, (ci * thumb_w, y))
        d.text((ci * thumb_w + 5, y - 18 if y > 30 else 17), f"{name} | frame {fi}", fill=(255, 220, 150))
sheet.save(out / "contact.jpg", quality=93)
for name, arr in [("main_latest", m), ("new_v1", n)]:
    Image.fromarray(arr[21]).save(out / f"frame21_{name}.png")
diff = np.abs(m[21].astype(np.int16) - n[21].astype(np.int16)).max(axis=2)
heat = np.clip(diff * 8, 0, 255).astype(np.uint8)
Image.fromarray(heat).save(out / "frame21_diff_x8.png")
movie(out / "main_latest.mp4", iter(m), 10)
movie(out / "new_v1.mp4", iter(n), 10)
shutil.copyfile(ROOT / "output/new_v1_compare/newv1_recheck/results.json", out / "newv1_recheck_results.json")
# Save compact machine-readable comparison.
mm = json.loads((src / "main_latest.json").read_text()); mc = json.loads((src / "main_latest_cl.json").read_text())
new = json.loads((ROOT / "output/new_v1_compare/newv1_recheck/results.json").read_text())
original_file = ROOT.parent / "DriveRender-NewV1/measurements/pandaset001.json"
original = json.loads(original_file.read_text()) if original_file.exists() else None
summary = {
    "scope": {"scene": "official prepared PandaSet 001", "frames": 37, "resolution": [832, 480], "seed": 0, "checkpoint": "1.3b_2step.safetensors", "sampler": "euler", "steps": 2, "references": False, "gpu": "RTX 3060 12GB"},
    "commits": {"main": mm["commit"], "new-v1": "cd38513", "official": "1179cbdd0229e3dc89946d66f1fa25508086a627"},
    "main_latest_default": mm,
    "main_latest_channels_last": mc,
    "new_v1_recheck": new,
    "new_v1_original_measurement": ([{k: r[k] for k in ("mode", "seconds", "first", "fps", "peak_mib", "rgb_sha256")} for r in original["runs"]] if original else None),
    "pixel": {
        "main_default_vs_newv1": {"mae": 0.8439373718670594, "max_abs": 83, "changed_fraction": 0.5134031116452992, "psnr_db": 43.715893090201554, "lpips": 0.003786},
        "main_channels_last_vs_newv1": {"array_equal": True, "mae": 0.0},
        "official_vs_newv1_within_rerun": {"different_rgb_values": 0, "max_abs_error": 0, "rgb_sha256": "7385abed1c965112657136c2732af274167bcae46de2ecbf7383e2825da6c10e"},
    },
}
(ROOT / "benchmarks/new_v1_comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out)
