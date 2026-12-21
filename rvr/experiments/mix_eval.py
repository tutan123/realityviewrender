#!/usr/bin/env python3
"""Evaluate per-window adapter schedules (S4 one-step / Q6 two-step mixes).

The union LoRA wrapper has S4's blocks20:30 rank16 shape. Q6 (blocks26:30 rank8)
is embedded zero-padded into the same wrapper with its original alpha/rank scale.
Only the adapter projections and their scales are switched between windows;
the VAE stream cache, output frames, references and seed stay unchanged.
"""
from __future__ import annotations
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]


def meta(path):
    with safe_open(str(path), framework="pt") as f:
        return json.loads((f.metadata() or {})["config"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--s-adapter", type=Path, default=ROOT / "output/s/s4-q6teacher-r16-b20-29/best-step0200.safetensors")
    p.add_argument("--q-adapter", type=Path, default=ROOT / "output/q/q6-r8-b26-29-s80/best-step0080.safetensors")
    p.add_argument("--sites", default="jp1341-front,jp3525-front,jp18277-front,jp1341,jp3525,jp18277")
    p.add_argument("--schedules", nargs="+", default=["s4_then_q6", "q6_then_s4"])
    p.add_argument("--out", type=Path, default=ROOT / "output/s/eval_mix")
    p.add_argument("--seed-offset", type=int, default=0)
    args = p.parse_args()
    official = args.official.resolve()
    for extra in (ROOT / "tmp/v7/deps", ROOT / "tmp/tesla/v4/moge/deps"):
        if extra.exists(): sys.path.append(str(extra))
    sys.path.insert(0, str(official))
    torch.set_num_threads(3)

    from rvr.official.v15 import load_aligned, prepared
    from rvr.experiments.q_eval import front_scene
    from rvr.official.japan_official import adapted, Frames
    from rvr.training.v16_pairs import conditions
    from rvr.training.psr21 import source
    from rvr.training.q_lora import apply_lora
    from rvr.evaluation.v21_score import measure
    from rvr.evaluation.cross_eval import score
    from rvr.evaluation.eval_drive import Scorers

    sm = meta(args.s_adapter); qm = meta(args.q_adapter)
    assert sm["blocks"] == list(range(20, 30)) and sm["rank"] == 16, sm
    assert qm["blocks"] == [26, 27, 28, 29] and qm["rank"] == 8, qm
    assert np.isclose(sm["alpha"], 32) and np.isclose(qm["alpha"], 32)
    pipe, prompt = load_aligned(official, stream_weights=True)
    pipe.eval().requires_grad_(False)
    modules, trainable = apply_lora(pipe.dit, blocks=sm["blocks"], rank=sm["rank"], alpha=sm["alpha"])
    sd, qd = load_file(str(args.s_adapter)), load_file(str(args.q_adapter))
    device = next(iter(modules.values())).lora_a.device
    s_state, q_state = {}, {}
    for name, m in modules.items():
        for which in ("lora_a", "lora_b"):
            key = f"{name}.{which}"
            s_state[key] = sd[key].to(device=device, dtype=torch.float32).contiguous()
            dense = torch.zeros_like(getattr(m, which))
            if key in qd:
                src = qd[key].to(device=device, dtype=torch.float32)
                if which == "lora_a": dense[: src.shape[0], :] = src
                else: dense[:, : src.shape[1]] = src
            q_state[key] = dense.contiguous()
    s_scale, q_scale = sm["alpha"] / sm["rank"], qm["alpha"] / qm["rank"]
    del sd, qd, trainable
    gc.collect(); torch.cuda.empty_cache()

    def set_state(which):
        state, scale = (s_state, s_scale) if which == "s4" else (q_state, q_scale)
        with torch.no_grad():
            for name, m in modules.items():
                m.lora_a.copy_(state[f"{name}.lora_a"]); m.lora_b.copy_(state[f"{name}.lora_b"]); m.scale = scale

    schedule_def = {
        "s4_then_q6": (["s4", "q6"], [1, 2]),
        "q6_then_s4": (["q6", "s4"], [2, 1]),
        "s4_all": (["s4", "s4"], [1, 1]),
        "q6_all": (["q6", "q6"], [2, 2]),
    }
    lp = Scorers(None, True).lp
    site_cache = {}
    for sched in args.schedules:
        if sched not in schedule_def:
            raise ValueError(sched)
        states, steps = schedule_def[sched]
        out = args.out / sched; out.mkdir(parents=True, exist_ok=True)
        results, timings, generated = {}, {}, {}
        for tag in args.sites.split(","):
            front = tag.endswith("-front"); site = tag.removesuffix("-front")
            if tag not in site_cache:
                path = front_scene(site) if front else source(site)
                d, src = conditions(path)
                site_cache[tag] = dict(path=path, d=d, src=src, sample=prepared(d),
                                       seed=57000 + int(site[2:]) + args.seed_offset, cache={})
            data = site_cache[tag]; d, src, sample, seed = data["d"], data["src"], data["sample"], data["seed"]
            torch.manual_seed(seed)
            writer = Frames()
            def hook(i): set_state(states[i])
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            # q_eval's render() is decorated with inference_mode; adapted() is
            # called directly here, so without this the two windows build a
            # full autograd graph and OOM on the 12GB card.
            with torch.inference_mode():
                adapted(pipe, sample, src, steps[0], seed, writer, True, prompt=prompt,
                        window_steps=steps, window_hook=hook, cache=data["cache"])
            torch.cuda.synchronize(); elapsed = time.perf_counter() - start
            frames = np.stack(writer.images)
            if frames.shape != d["warp"].shape: raise ValueError((tag, frames.shape))
            np.save(out / (tag + ".npy"), frames); generated[tag] = frames
            timings[tag] = dict(seconds=elapsed, first=writer.first - start, seed=seed,
                                peak_mib=torch.cuda.max_memory_allocated() / 2**20, states=states, steps=steps)
            print(sched, "generated", tag, f"{elapsed:.3f}s", flush=True)
        for tag, frames in generated.items():
            if tag.endswith("-front"):
                truth = np.load(ROOT / "tmp/cross/scenes" / tag / "reference.npy")
                row = measure(frames, truth); row.update(score(frames, truth, lp))
                results[tag] = dict(reference="real held-out front RGB", metrics=row)
                print(sched, tag, {k: round(float(row[k]), 5) for k in ("mae", "lpips", "edge") if row.get(k) is not None}, flush=True)
            else:
                base = np.load(ROOT / "output/q/eval/baseline" / (tag + ".npy"))
                row = measure(frames, base)
                if tag == "jp1341":
                    roi = np.s_[17:25, 120:, 210:]
                    row["right_mae_vs_teacher"] = measure(frames[roi], base[roi])["mae"]
                results[tag] = dict(reference="frozen V15 no-fuse teacher (agreement)", metrics=row)
                print(sched, tag, {k: round(float(row[k]), 5) for k in ("mae", "edge") if row.get(k) is not None}, flush=True)
        (out / "metrics.json").write_text(json.dumps(dict(schedule=sched, states=states, steps=steps,
            s_adapter=str(args.s_adapter), q_adapter=str(args.q_adapter), timings=timings, results=results),
            indent=2, allow_nan=False) + "\n")
        for k in list(generated): generated[k] = None
        gc.collect(); torch.cuda.empty_cache()
    print("DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
