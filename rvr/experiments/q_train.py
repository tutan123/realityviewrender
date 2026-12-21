"""Q pilot: continued supervised flow-matching LoRA from the V15 two-step weights.

Only real front-camera targets (`tmp/cross/scenes/*-front/reference.npy`) are
supervised. Their clean latents were encoded with the same V15 Wan codec by the
previous inspection step.  Cached V15 window conditions come from the V16
teacher-pair export; no V21 linear/ridge head participates.

Example smoke:
  python -m rvr.experiments.q_train --name smoke --steps 8 --blocks 22:30 --rank 8
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]


def parse_blocks(spec):
    if ":" in spec:
        a, b = (int(x) for x in spec.split(":", 1))
        return list(range(a, b))
    return [int(x) for x in spec.split(",")]


def item_from(label, wi, target_latent, split):
    folder = ROOT / "tmp/v16/pairs" / split / (label + "-front")
    cached = load_file(str(folder / f"{wi:02d}.safetensors"))
    z0 = target_latent[:, :, wi * 5:(wi + 1) * 5].contiguous()
    if tuple(z0.shape) != (1, 16, 5, 24, 40):
        raise ValueError((label, wi, z0.shape))
    return dict(label=label, window=wi, x0=z0, **{k: cached[k] for k in ("history", "points", "camera", "ref")})


def load_items(train_sites, val_sites):
    cache = ROOT / "tmp/q/latents"
    train, val = [], []
    for label in train_sites:
        z = torch.load(cache / (label + ".pt"), map_location="cpu", weights_only=True)
        for wi in (0, 1):
            train.append(item_from(label, wi, z, "train"))
    for label in val_sites:
        z = torch.load(cache / (label + ".pt"), map_location="cpu", weights_only=True)
        for wi in (0, 1):
            val.append(item_from(label, wi, z, "train"))
    for group in (train, val):
        for item in group:
            for k in ("x0", "history", "points", "camera", "ref"):
                item[k] = item[k].to("cuda", non_blocking=False).contiguous()
                if k != "camera":
                    item[k] = item[k].to(torch.bfloat16)
    return train, val


def flow_batch(dit, item, text, sigma, noise):
    x0, eps = item["x0"], noise
    xin = ((1.0 - sigma) * x0.float() + sigma * eps.float()).to(torch.bfloat16).contiguous()
    target = eps.float() - x0.float()
    t = torch.tensor([sigma * 1000.0], device=x0.device, dtype=torch.bfloat16)
    pred = dit.denoise(xin, t, text, item["history"], item["points"], item["camera"], item["ref"])
    return F.mse_loss(pred.float(), target), pred


def validation(dit, items, text, gen):
    """Fixed noise set at both V15 Euler evaluation times; no gradient.

    The loss is on velocity, not on pixel quality. It is an early-warning
    diagnostic only; a candidate still needs two-step generation and blind
    camera/pixel metrics before promotion.
    """
    rows = []
    with torch.no_grad():
        for sigma in (1.0, 5.0 / 6.0):
            losses = []
            for item in items:
                noise = torch.randn(item["x0"].shape, generator=gen, dtype=torch.float32).to("cuda", torch.bfloat16)
                loss, _ = flow_batch(dit, item, text, sigma, noise)
                losses.append(float(loss))
            rows.append(dict(sigma=sigma, loss=sum(losses) / len(losses), per_item=losses))
    return dict(mean=sum(r["loss"] for r in rows) / len(rows), by_sigma=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path,
                   default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--name", default="pilot")
    p.add_argument("--out", type=Path, default=ROOT / "output/q")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--blocks", default="20:30")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=23001)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--train-sites", default="jp15367,jp2144")
    p.add_argument("--val-sites", default="jp1341")
    p.add_argument("--init-adapter", type=Path, help="resume weights only for continued training")
    p.add_argument("--smoke", action="store_true", help="short diagnostic; do not save as a candidate")
    args = p.parse_args()
    official = args.official.resolve()
    for extra in (ROOT / "tmp/v7/deps", ROOT / "tmp/tesla/v4/moge/deps"):
        if extra.exists():
            sys.path.append(str(extra))
    sys.path.insert(0, str(official))
    torch.set_num_threads(3)
    outdir = args.out / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    args.out = None
    from rvr.official.v15 import load_aligned
    from rvr.training.q_lora import apply_lora, load_lora, parameter_report, save_lora

    blocks = parse_blocks(args.blocks)
    train_sites = args.train_sites.split(",")
    val_sites = args.val_sites.split(",")
    if set(train_sites) & set(val_sites):
        raise ValueError("train/val overlap")
    if any(x in ("jp3525", "jp18277") for x in train_sites + val_sites):
        raise ValueError("Held-out front sites may not be used for Q training or model selection")
    torch.manual_seed(args.seed)
    train, val = load_items(train_sites, val_sites)
    text = load_file(str(ROOT / "tmp/v16/pairs/text.safetensors"), device="cuda")["kv"].contiguous()
    t0 = time.perf_counter()
    pipe, prompt = load_aligned(official, stream_weights=True)
    pipe.eval().requires_grad_(False)
    modules, params = apply_lora(pipe.dit, blocks=blocks, rank=args.rank, alpha=args.alpha)
    if args.init_adapter:
        # Loading weights only; wrappers must match the original config.
        data = load_file(str(args.init_adapter))
        with torch.no_grad():
            for name, m in modules.items():
                for w in ("lora_a", "lora_b"):
                    m._parameters[w].copy_(data[f"{name}.{w}"].to(m.lora_a.device))
    for m in modules.values():
        m.lora_a.requires_grad_(True)
        m.lora_b.requires_grad_(True)
    rep = parameter_report(modules)
    print("Q", args.name, "blocks", blocks, "rank", args.rank, "params", rep, flush=True)
    opt = torch.optim.AdamW([p for p in params if p.requires_grad], lr=args.lr,
                            betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay)

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        return 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_at)
    val_gen = torch.Generator().manual_seed(77001)
    training_gen = torch.Generator().manual_seed(args.seed + 1)
    val0 = validation(pipe.dit, val, text, val_gen)
    val_gen = torch.Generator().manual_seed(77001)  # identical fixed noise for every check
    val_rows = [dict(step=0, **val0)]
    print("val initial", {k: round(v, 6) for k, v in val0.items() if k != "by_sigma"}, flush=True)
    log_path = outdir / "train.jsonl"
    log_path.write_text("", encoding="utf-8")
    best = float("inf")
    best_step = 0
    t_train = time.perf_counter()
    start_peak = torch.cuda.max_memory_allocated() / 2**20
    for step in range(1, args.steps + 1):
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        item = train[int(torch.randint(len(train), (1,), generator=training_gen))]
        sigma = 1.0 if float(torch.rand((), generator=training_gen)) < 0.65 else 5.0 / 6.0
        noise = torch.randn(item["x0"].shape, generator=training_gen, dtype=torch.float32).to("cuda", torch.bfloat16)
        t1 = time.perf_counter()
        loss, pred = flow_batch(pipe.dit, item, text, sigma, noise)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {loss}")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], 1.0)
        if not torch.isfinite(gn):
            raise FloatingPointError(f"non-finite grad norm at step {step}: {gn}")
        opt.step(); sched.step()
        torch.cuda.synchronize()
        row = dict(step=step, loss=float(loss.detach()), grad_norm=float(gn), sigma=sigma,
                   label=item["label"], window=item["window"], lr=opt.param_groups[0]["lr"],
                   seconds=time.perf_counter() - t1, peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print("step", step, "loss", f"{row['loss']:.5f}", "g", f"{row['grad_norm']:.3f}",
              "t", f"{row['seconds']:.3f}", "peak", f"{row['peak_mib']:.0f}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            val_gen = torch.Generator().manual_seed(77001)
            vr = validation(pipe.dit, val, text, val_gen)
            val_rows.append(dict(step=step, **vr))
            print("val", step, f"{vr['mean']:.6f}", flush=True)
            if vr["mean"] < best:
                best = float(vr["mean"]); best_step = step
                meta = dict(runner="q_train", adapter="flow-matching LoRA", blocks=blocks, rank=args.rank,
                            alpha=args.alpha, step=step, best_val=best, train_sites=train_sites,
                            val_sites=val_sites, seed=args.seed, optimizer=dict(lr=args.lr, weight_decay=args.weight_decay, warmup=args.warmup),
                            trainable=rep, baseline="1.3b_2step official V15, VAE/text frozen",
                            precision="base BF16, LoRA masters FP32", note="pilot; must pass held-out generation before any promotion")
                if not args.smoke:
                    save_lora(outdir / f"best-step{step:04d}.safetensors", modules, meta)
    meta = dict(runner="q_train", blocks=blocks, rank=args.rank, alpha=args.alpha,
                steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                warmup=args.warmup, seed=args.seed, train_sites=train_sites, val_sites=val_sites,
                trainable=rep, baseline="1.3b_2step official V15, VAE/text frozen",
                precision="base BF16, LoRA masters FP32", best_step=best_step, best_val=best,
                smoke=args.smoke, initial_val=val0["mean"], final_val=val_rows[-1]["mean"],
                load_seconds=time.perf_counter() - t0 - (time.perf_counter() - t_train),
                train_seconds=time.perf_counter() - t_train,
                initial_peak_mib=start_peak,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                note="pilot; must pass held-out generation before any promotion")
    if not args.smoke:
        save_lora(outdir / "last.safetensors", modules, meta)
    (outdir / "metrics.json").write_text(json.dumps(dict(meta=meta, validation=val_rows), indent=2, allow_nan=False) + "\n")
    (outdir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    print("DONE", outdir, "best_step", best_step, "best_val", best, flush=True)


if __name__ == "__main__":
    main()
