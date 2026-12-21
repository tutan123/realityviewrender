"""Materialise the shared Wan directory expected by the official 1179cbd loader.

Our project originally stored the Wan VAE in Diffusers layout and loaded it through
an in-memory key conversion.  A1 exercises the *official* loader unchanged, so
this helper writes the original Wan key layout to a separate local directory and
hard-links the 11.4 GB text encoder plus tokenizer from the existing local cache.
It never downloads or changes weights; it only changes the local serialization
expected by `driverender.loading.load_pipeline`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]


def invert_vae(diffusers_vae: Path, official_root: Path):
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    from driverender.models.wan_video_vae import WanVideoVAE

    with torch.device("meta"):
        vae = WanVideoVAE(96)
    keys = list(vae.model.state_dict())
    mapping = convert_wan_vae_to_diffusers({k: k for k in keys})
    weights = load_file(str(diffusers_vae))
    if set(mapping) != set(weights) or set(mapping.values()) != set(keys):
        raise ValueError("Unexpected Wan VAE key mapping")
    # convert_wan_vae_to_diffusers returns {diffusers_key: original_wan_key}.
    state = {original_key: weights[diff_key].contiguous() for diff_key, original_key in mapping.items()}
    if set(state) != set(keys):
        raise ValueError("Inverted VAE state keys do not match WanVideoVAE")
    target = official_root / "Wan2.1_VAE.pth"
    tmp = target.with_suffix(".pth.tmp")
    torch.save(state, tmp)
    os.replace(tmp, target)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB, {len(state)} tensors)")
    return target


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--source-wan", type=Path, default=ROOT / "tmp/wan15")
    parser.add_argument("--diffusers-vae", type=Path, default=ROOT / "vae/diffusion_pytorch_model.safetensors")
    parser.add_argument("--out", type=Path, default=ROOT / "tmp/wan15_official")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "tmp/a1/inference-cache")
    parser.add_argument("--context", type=Path, default=ROOT / "tmp/wan15/realityview.safetensors")
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(args.official.resolve()))
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "Wan2.1_VAE.pth").exists():
        invert_vae(args.diffusers_vae, args.out)
    for name in ("models_t5_umt5-xxl-enc-bf16.pth",):
        src = args.source_wan / name
        if not src.is_file():
            raise FileNotFoundError(src)
        link_or_copy(src, args.out / name)
    for src in sorted((args.source_wan / "google/umt5-xxl").iterdir()):
        if src.is_file():
            link_or_copy(src, args.out / "google/umt5-xxl" / src.name)
    install_prompt_cache(args, args.cache_dir, args.context)
    print("official Wan directory ready:", args.out)


def install_prompt_cache(args, cache_dir: Path, context_path: Path):
    """Adapt our already-verified UMT5 context to the official inference-cache format.

    This does not recompute text features; it only stores the same BF16 tensor under
    the checksum-keyed path that official 1179cbd expects.  The original tensor and
    prompt are SHA/content checked so a stale or different prompt cannot be used.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    from realityview import PROMPT
    from driverender.assets import TEXT_ENCODER, TOKENIZER
    from driverender.inference_cache import _checksum, entry, fingerprint

    with safe_open(str(context_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("prompt") != PROMPT:
            raise ValueError("Existing context came from a different prompt")
        tensor = f.get_tensor("context").contiguous()
    if tensor.shape != (1, 512, 4096) or tensor.dtype != torch.bfloat16:
        raise ValueError("Unexpected UMT5 context")
    text_path = args.out / TEXT_ENCODER
    tok_dir = args.out / TOKENIZER
    path = entry(
        cache_dir,
        "prompt",
        PROMPT,
        fingerprint(text_path),
        [fingerprint(p) for p in sorted(tok_dir.iterdir()) if p.is_file()],
    )
    if path.exists():
        print("official prompt cache already present:", path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({_checksum(tensor): tensor}, str(tmp))
    os.replace(tmp, path)
    print("installed official prompt cache:", path)
    return path


if __name__ == "__main__":
    main()
