"""Stage the official RealityView fixed prompt in its normal cache before loading the DiT."""

import argparse
import os
import time
from pathlib import Path

import torch

from driverender.assets import DEFAULT_WAN_DIR, TEXT_ENCODER, TOKENIZER
from driverender.inference_cache import entry, fingerprint, read_tensor, write_tensor
from realityview import PROMPT


def prompt_path(wan_dir, cache_dir):
    files = [fingerprint(p) for p in sorted((wan_dir / TOKENIZER).iterdir()) if p.is_file()]
    return entry(cache_dir, "prompt", PROMPT, fingerprint(wan_dir / TEXT_ENCODER), files)


@torch.inference_mode()
def prepare(wan_dir, cache_dir, device="cuda"):
    dest = prompt_path(wan_dir, cache_dir)
    hit = read_tensor(dest, (1, 512, 4096))
    if hit is not None:
        return dest
    from driverender.models.wan_video_text_encoder import (
        HuggingfaceTokenizer,
        WanTextEncoder,
    )

    ids, mask = HuggingfaceTokenizer(wan_dir / TOKENIZER)(PROMPT)
    mask = mask.to(device)
    with torch.device("meta"):
        model = WanTextEncoder()
    state = torch.load(wan_dir / TEXT_ENCODER, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().requires_grad_(False)
    del state
    x = encode_staged(model, ids, mask, device)
    if x.shape != (1, 512, 4096) or not torch.isfinite(x).all():
        raise RuntimeError("Invalid prompt")
    write_tensor(dest, x)
    cached = read_tensor(dest, x.shape)
    if cached is None or not torch.equal(x.cpu(), cached):
        raise RuntimeError("Cannot persist the prompt")
    return dest


@torch.inference_mode()
def encode_staged(model, ids, mask, device):
    """Consume a one-use UMT5 model, dropping each block after its last use."""
    # Only copy the active vocabulary rows. Embedding is a lookup without arithmetic.
    x = model.token_embedding(ids.cpu()).to(device=device, dtype=torch.bfloat16)
    del model.token_embedding
    for i, block in enumerate(model.blocks):
        block.to(device=device, dtype=torch.bfloat16)
        x = block(x, mask)
        block.to_empty(device="meta")
        if (i + 1) % 4 == 0:
            print(f"T5 {i + 1}/{len(model.blocks)}", flush=True)
    x = model.norm.to(device=device, dtype=torch.bfloat16)(x)
    x.masked_fill_(mask[:, :, None] == 0, 0)
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wan-dir", type=Path, default=os.environ.get("WAN_DIR", DEFAULT_WAN_DIR))
    p.add_argument("--cache-dir", type=Path, default=Path(".cache/driverender"))
    args = p.parse_args()
    t = time.perf_counter()
    print(prepare(args.wan_dir, args.cache_dir))
    print(
        "Prompt seconds",
        round(time.perf_counter() - t, 2),
        "peak allocated MiB",
        round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )
