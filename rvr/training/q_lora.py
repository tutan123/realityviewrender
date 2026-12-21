"""Minimal explicit LoRA for the Wan DiT used by Q (no external peft dependency).

The official V15 weights stay frozen.  Only the selected q/k/v/o and FFN
projections of the selected DiT blocks carry trainable low-rank deltas.  The
wrappers are intentionally plain PyTorch so training and evaluation use the
same forward math and a small, auditable adapter file.
"""
from __future__ import annotations
import math
from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank < 1 or rank > 256:
            raise ValueError(rank)
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        # FP32 master weights make the tiny trainable tensors stable with BF16
        # inputs.  Each forward casts only the small LoRA factors to x.dtype.
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32,
                                               device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32,
                                               device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        # BF16 intermediate / FP32 parameter autocast-like path. Gradients reach
        # the FP32 master copies through the dtype casts.
        delta = F.linear(F.linear(x.to(torch.bfloat16), self.lora_a.to(torch.bfloat16)),
                         self.lora_b.to(torch.bfloat16)).float() * self.scale
        return out + delta.to(out.dtype)


def _target_names(block: nn.Module):
    # cross_attn.k/v are bypassed when official prepare_text gives cached KV;
    # adapting them would have no gradient in this training protocol.
    return ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
            "cross_attn.q", "cross_attn.o", "ffn.0", "ffn.2")


def apply_lora(dit: nn.Module, *, blocks: list[int] | range, rank: int = 16,
               alpha: float = 32.0):
    """Replace selected nn.Linear modules by LoRALinear wrappers in-place."""
    blocks = list(blocks)
    if not blocks or len(set(blocks)) != len(blocks) or any(i < 0 or i >= len(dit.blocks) for i in blocks):
        raise ValueError(f"bad blocks {blocks}")
    if any(isinstance(m, LoRALinear) for m in dit.modules()):
        raise ValueError("LoRA already applied")
    modules = {}
    for i in blocks:
        block = dit.blocks[i]
        for rel in _target_names(block):
            parts = rel.split(".")
            parent = block
            for part in parts[:-1]:
                parent = getattr(parent, part)
            name = parts[-1]
            base = getattr(parent, name)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"blocks.{i}.{rel} is {type(base)}")
            wrapped = LoRALinear(base, rank, alpha)
            setattr(parent, name, wrapped)
            modules[f"blocks.{i}.{rel}"] = wrapped
    for p in dit.parameters():
        p.requires_grad_(False)
    trainable = []
    for m in modules.values():
        m.lora_a.requires_grad_(True)
        m.lora_b.requires_grad_(True)
        trainable += [m.lora_a, m.lora_b]
    return modules, trainable


def lora_tensors(modules: dict[str, LoRALinear]):
    return {f"{name}.{which}": getattr(m, which).detach().cpu().float().contiguous()
            for name, m in modules.items() for which in ("lora_a", "lora_b")}


def save_lora(path: Path, modules: dict[str, LoRALinear], metadata: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file(lora_tensors(modules), str(tmp),
              metadata=dict(schema="drive-render-q-lora-v1",
                            config=json.dumps(metadata, sort_keys=True)))
    tmp.replace(path)


def load_lora(dit, path: Path, *, blocks: list[int], rank: int, alpha: float):
    modules, trainable = apply_lora(dit, blocks=blocks, rank=rank, alpha=alpha)
    data = load_file(str(path))
    expected = set(lora_tensors(modules))
    if set(data) != expected:
        raise ValueError(f"LoRA keys mismatch: {len(data)} vs {len(expected)}")
    with torch.no_grad():
        for name, m in modules.items():
            for which in ("lora_a", "lora_b"):
                dst = getattr(m, which)
                src = data[f"{name}.{which}"].to(device=dst.device, dtype=dst.dtype)
                if src.shape != dst.shape:
                    raise ValueError(f"rank/shape mismatch {name} {src.shape} {dst.shape}")
                dst.copy_(src)
    return modules, trainable


def parameter_report(modules: dict[str, LoRALinear]):
    total = sum(m.lora_a.numel() + m.lora_b.numel() for m in modules.values())
    by_kind = {"self_attn": 0, "cross_attn": 0, "ffn": 0}
    for name, m in modules.items():
        for kind in by_kind:
            if f".{kind}." in name:
                by_kind[kind] += m.lora_a.numel() + m.lora_b.numel()
    return dict(total=total, by_kind=by_kind, modules=len(modules))
