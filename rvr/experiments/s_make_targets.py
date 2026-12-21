"""Freeze the V15 two-step endpoints for S (2->1 endpoint/PSR distillation).

The V16 cache stores the initial noise and only the second-step velocity.  We
re-evaluate the frozen teacher's first step to rebuild x_{5/6}, then use the
cached terminal velocity to get the clean two-step endpoint. This is exactly
the V15 Euler path; no generation or training happens here.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path,
                   default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--adapter", type=Path, help="optional LoRA teacher adapter (e.g. Q6-80); default V15")
    p.add_argument("--out-root", type=Path, default=ROOT / "tmp/s/targets",
                   help="target cache root; use a new root for adapted teachers")
    args = p.parse_args()
    official = args.official.resolve()
    for extra in (ROOT / "tmp/v7/deps", ROOT / "tmp/tesla/v4/moge/deps"):
        if extra.exists(): sys.path.append(str(extra))
    sys.path.insert(0, str(official))
    torch.set_num_threads(3)
    from rvr.official.v15 import load_aligned
    from rvr.training.v16_pairs import clips
    from driverender.diffusion.flow_match import FlowMatchScheduler
    pipe, prompt = load_aligned(official, stream_weights=True)
    pipe.eval().requires_grad_(False)
    if args.adapter:
        from rvr.training.q_lora import load_lora
        with safe_open(str(args.adapter), framework="pt") as f:
            meta = json.loads((f.metadata() or {})["config"])
        load_lora(pipe.dit, args.adapter, blocks=meta["blocks"], rank=meta["rank"], alpha=meta["alpha"])
        print("ADAPTER teacher", args.adapter, meta["blocks"], meta["rank"], flush=True)
    text = load_file(str(ROOT / "tmp/v16/pairs/text.safetensors"), device="cuda")["kv"].contiguous()
    out = args.out_root; out.mkdir(parents=True, exist_ok=True)
    summary = []
    with torch.inference_mode():
        for split in ("train", "valid"):
            for label, path, seed, nwin in clips(split):
                folder = out / split / label
                if (folder / "complete.json").exists():
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                for wi in range(nwin):
                    c = load_file(str(ROOT / "tmp/v16/pairs" / split / label / f"{wi:02d}.safetensors"), device="cuda")
                    noise = c["noise"].contiguous()
                    if split == "valid":
                        # Valid caches intentionally contain only noise + final
                        # pipeline latent (no training conditions).
                        clean = c["terminal"].contiguous()
                        save_file(dict(endpoint=clean.cpu(),
                                       target_velocity=(noise.float() - clean.float()).to(torch.bfloat16).cpu()),
                                  str(folder / f"{wi:02d}.safetensors"))
                        summary.append(dict(split=split, label=label, window=wi, seed=seed,
                                            terminal_cache_max_abs=None,
                                            endpoint_mean_abs=float(clean.float().abs().mean())))
                        print(split, label, wi, "cached endpoint", float(clean.float().abs().mean()), flush=True)
                        continue
                    t = torch.tensor([1000.0], device="cuda", dtype=torch.bfloat16)
                    v1 = pipe.dit.denoise(noise, t, text, c["history"], c["points"], c["camera"], c["ref"])
                    sched = FlowMatchScheduler(2, "euler", seed)
                    xmid = sched.step(v1, 0, noise)
                    # Re-evaluate v2 rather than trusting an old cache, and verify it.
                    t2 = torch.tensor([float(sched.timesteps[1])], device="cuda", dtype=torch.bfloat16)
                    v2 = pipe.dit.denoise(xmid, t2, text, c["history"], c["points"], c["camera"], c["ref"])
                    clean = sched.step(v2, 1, xmid)
                    # The V16 capture hook receives the pipeline's final latent
                    # (not the second velocity): verify it equals our endpoint.
                    delta = None if args.adapter else float((clean.float() - c["terminal"].float()).abs().max())
                    if delta is not None and delta > 0.02:
                        raise ValueError(f"cached endpoint mismatch {label} {wi}: {delta}")
                    save_file(dict(endpoint=clean.contiguous().cpu(),
                                   target_velocity=(noise.float() - clean.float()).to(torch.bfloat16).cpu(),
                                   first_velocity=v1.contiguous().cpu(), second_velocity=v2.contiguous().cpu()),
                              str(folder / f"{wi:02d}.safetensors"))
                    summary.append(dict(split=split, label=label, window=wi, seed=seed,
                                        terminal_cache_max_abs=delta,
                                        endpoint_mean_abs=float(clean.float().abs().mean())))
                    print(split, label, wi, "cached_delta", delta, "clean_abs", float(clean.float().abs().mean()), flush=True)
                (folder / "complete.json").write_text(json.dumps(dict(label=label, split=split,
                                                                       windows=nwin, seed=seed), indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("complete", len(summary))


if __name__ == "__main__":
    main()
