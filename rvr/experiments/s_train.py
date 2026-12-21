"""S pilot: full-network 2->1 endpoint (PSR last interval) distillation LoRA.

Teacher = frozen V15 two-step endpoint (exact Euler reconstruction cached by
s_make_targets.py).  Student = same Wan DiT + trainable low-rank deltas on
selected layers, one evaluation at sigma=1, predicting the average velocity
from initial noise directly to the teacher clean latent:
    v* = (noise - clean_endpoint) / 1.0.
This is Eq.9's last 2->1 interval, not a ridge/readout and not DMD.  The first
run uses teacher-forced histories; a later explicit self-history stage should
replace second-window histories with student rollouts.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]


def parse_blocks(spec):
    if ":" in spec:
        a, b = (int(x) for x in spec.split(":", 1))
        return list(range(a,b))
    return [int(x) for x in spec.split(",")]


def load_items(labels, split, targets_root):
    items = []
    for label in labels:
        folder = ROOT / "tmp/v16/pairs" / split / label
        target_folder = targets_root / split / label
        files = sorted(folder.glob("[0-9][0-9].safetensors"))
        for f in files:
            wi = int(f.stem)
            c = load_file(str(f))
            if "history" not in c:
                raise KeyError(f"{f} has no training conditions")
            t = load_file(str(target_folder / f.name))
            # Keep the 56 training windows on CPU: keeping all of them in VRAM
            # alongside activations exceeded the 12GB budget in the first smoke.
            item = dict(label=label, window=wi, noise=c["noise"].to(torch.bfloat16),
                        history=c["history"].to(torch.bfloat16),
                        points=c["points"].to(torch.bfloat16),
                        camera=c["camera"].to(torch.bfloat16),
                        ref=c["ref"].to(torch.bfloat16),
                        target=t["target_velocity"].to(torch.bfloat16))
            items.append(item)
    return items


def pred_velocity(dit, item, text):
    t = torch.tensor([1000.0], device="cuda", dtype=torch.bfloat16)
    return dit.denoise(item["noise"], t, text, item["history"], item["points"],
                        item["camera"], item["ref"])


def to_gpu(item):
    moved = {k: (v.to("cuda", non_blocking=True) if torch.is_tensor(v) else v)
             for k, v in item.items()}
    return moved


@torch.no_grad()
def validate(dit, items, text):
    rows = []
    for it in items:
        it = to_gpu(it)
        p = pred_velocity(dit, it, text)
        d = p.float() - it["target"].float()
        rows.append(dict(label=it["label"], window=it["window"], mse=float((d*d).mean()),
                         mae=float(d.abs().mean())))
    return dict(mean_mse=sum(r["mse"] for r in rows)/len(rows),
                mean_mae=sum(r["mae"] for r in rows)/len(rows), rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path,
                   default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--name", default="s1")
    p.add_argument("--out", type=Path, default=ROOT/"output/s")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--blocks", default="15:30")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=31001)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--valid-max", type=int, default=16)
    p.add_argument("--val-labels", default="jp2144-front,jp2144-follow",
                   help="internal route holdout among V16 training caches; used only for early-stop monitoring")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--init-adapter", type=Path)
    p.add_argument("--targets-root", type=Path, default=ROOT / "tmp/s/targets",
                   help="endpoint cache root; adapted teacher targets must use their own root")
    args = p.parse_args()
    official=args.official.resolve()
    for extra in (ROOT/"tmp/v7/deps", ROOT/"tmp/tesla/v4/moge/deps"):
        if extra.exists(): sys.path.append(str(extra))
    sys.path.insert(0,str(official))
    torch.set_num_threads(3)
    out = args.out / args.name; out.mkdir(parents=True, exist_ok=True)
    from rvr.training.v16_pairs import clips
    from rvr.official.v15 import load_aligned
    from rvr.training.q_lora import apply_lora, parameter_report, save_lora
    train_labels = [label for label,_,_,_ in clips("train")]
    valid_labels = args.val_labels.split(",")
    train_labels = [x for x in train_labels if x not in valid_labels]
    if set(train_labels)&set(valid_labels): raise ValueError("split overlap")
    train=load_items(train_labels,"train",args.targets_root)
    valid=load_items(valid_labels,"train",args.targets_root)[:args.valid_max]
    print("S",args.name,"train",len(train),"valid",len(valid),"labels",len(train_labels),flush=True)
    text=load_file(str(ROOT/"tmp/v16/pairs/text.safetensors"),device="cuda")["kv"].contiguous()
    t0=time.perf_counter()
    pipe,prompt=load_aligned(official,stream_weights=True)
    pipe.eval().requires_grad_(False)
    modules,params=apply_lora(pipe.dit,blocks=parse_blocks(args.blocks),rank=args.rank,alpha=args.alpha)
    if args.init_adapter:
        data=load_file(str(args.init_adapter))
        with torch.no_grad():
            for name,m in modules.items():
                for w in ("lora_a","lora_b"):
                    m._parameters[w].copy_(data[f"{name}.{w}"].to(m.lora_a.device))
    for m in modules.values():
        m.lora_a.requires_grad_(True); m.lora_b.requires_grad_(True)
    rep=parameter_report(modules)
    print("params",rep,flush=True)
    opt=torch.optim.AdamW(params,lr=args.lr,betas=(0.9,0.95),eps=1e-8,weight_decay=args.weight_decay)
    def lr_at(step):
        return (step+1)/max(1,args.warmup) if step<args.warmup else 1.0
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lr_at)
    val0=validate(pipe.dit,valid,text)
    val_rows=[dict(step=0,**val0)]
    print("val initial",val0["mean_mse"],val0["mean_mae"],flush=True)
    gen=torch.Generator().manual_seed(args.seed+1)
    log=out/"train.jsonl"; log.write_text("",encoding="utf-8")
    best=float("inf"); best_step=0; tt=time.perf_counter()
    for step in range(1,args.steps+1):
        torch.cuda.reset_peak_memory_stats(); opt.zero_grad(set_to_none=True)
        item=train[int(torch.randint(len(train),(1,),generator=gen))]
        item=to_gpu(item)
        t1=time.perf_counter()
        pred=pred_velocity(pipe.dit,item,text)
        loss=F.mse_loss(pred.float(),item["target"].float())
        if not torch.isfinite(loss): raise FloatingPointError(loss)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(params,1.0)
        if not torch.isfinite(gn): raise FloatingPointError(gn)
        opt.step(); sched.step(); torch.cuda.synchronize()
        row=dict(step=step,loss=float(loss.detach()),grad_norm=float(gn),label=item["label"],window=item["window"],
                 lr=opt.param_groups[0]["lr"],seconds=time.perf_counter()-t1,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        with log.open("a",encoding="utf-8") as f: f.write(json.dumps(row)+"\n")
        print("step",step,"loss",f"{row['loss']:.5f}","g",f"{row['grad_norm']:.3f}","t",f"{row['seconds']:.3f}","peak",f"{row['peak_mib']:.0f}",flush=True)
        if step%args.eval_every==0 or step==args.steps:
            vr=validate(pipe.dit,valid,text); val_rows.append(dict(step=step,**vr))
            print("val",step,f"{vr['mean_mse']:.6f}",f"{vr['mean_mae']:.5f}",flush=True)
            if vr["mean_mse"]<best:
                best=float(vr["mean_mse"]); best_step=step
                meta=dict(runner="s_train",teacher="frozen V15 two-step clean endpoint",objective="2->1 endpoint velocity MSE; PSR last interval teacher-forced history",
                          blocks=parse_blocks(args.blocks),rank=args.rank,alpha=args.alpha,step=step,best_val_mse=best,
                          train_labels=train_labels,valid_labels=valid_labels,seed=args.seed,lr=args.lr,weight_decay=args.weight_decay,
                          trainable=rep,initial_val=val0["mean_mse"],final_val=vr["mean_mse"],note="pilot; generation quality still must be evaluated; no DMD/aux denoiser")
                if not args.smoke: save_lora(out/f"best-step{step:04d}.safetensors",modules,meta)
    meta=dict(runner="s_train",teacher="frozen V15 two-step clean endpoint",objective="2->1 endpoint velocity MSE; PSR last interval teacher-forced history",
              blocks=parse_blocks(args.blocks),rank=args.rank,alpha=args.alpha,steps=args.steps,lr=args.lr,
              seed=args.seed,weight_decay=args.weight_decay,trainable=rep,best_step=best_step,best_val_mse=best,
              initial_val=val0["mean_mse"],final_val=val_rows[-1]["mean_mse"],smoke=args.smoke,
              train_seconds=time.perf_counter()-tt,peak_mib=torch.cuda.max_memory_allocated()/2**20,
              note="pilot; teacher-forced histories; no DMD/aux denoiser")
    if not args.smoke: save_lora(out/"last.safetensors",modules,meta)
    (out/"metrics.json").write_text(json.dumps(dict(meta=meta,validation=val_rows),indent=2,allow_nan=False)+"\n")
    (out/"config.json").write_text(json.dumps(vars(args),indent=2,default=str)+"\n")
    print("DONE",out,"best",best_step,best,flush=True)


if __name__=="__main__": main()
