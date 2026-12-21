"""S pilot stage 2: short on-policy self-history training from the S1 adapter.

For each training route/seed, roll out the *current* one-step student on
window 0, keep its last three clean latents as window-1 history, and ask the
frozen V15 two-step teacher (LoRA deltas disabled) for the corresponding
two-step endpoint.  The student is trained to match that on-policy endpoint.
The model is refreshed (new student histories + new teacher targets) every
few steps. This is a bounded supervised self-rollout pilot, not Eq.10 DMD.
"""
from __future__ import annotations
import argparse, gc, json, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parents[2]


def set_scale(modules, value):
    for m in modules.values():
        m.scale = value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official",type=Path,default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    p.add_argument("--init-adapter",type=Path,required=True)
    p.add_argument("--name",default="s2-self")
    p.add_argument("--out",type=Path,default=ROOT/"output/s")
    p.add_argument("--steps",type=int,default=60)
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--blocks",default="20:30")
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--alpha",type=float,default=32.0)
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--seed",type=int,default=32001)
    p.add_argument("--refresh-every",type=int,default=20)
    p.add_argument("--eval-every",type=int,default=20)
    p.add_argument("--train-routes",default="jp15367,jp1341")
    p.add_argument("--val-route",default="jp2144")
    p.add_argument("--offsets",default="0,100000")
    args=p.parse_args()
    official=args.official.resolve()
    for extra in (ROOT/"tmp/v7/deps",ROOT/"tmp/tesla/v4/moge/deps"):
        if extra.exists(): sys.path.append(str(extra))
    sys.path.insert(0,str(official)); torch.set_num_threads(3)
    from rvr.official.v15 import load_aligned
    from rvr.training.psr21 import windows,source,seed_for
    from rvr.training.q_lora import load_lora,parameter_report,save_lora
    out=args.out/args.name; out.mkdir(parents=True,exist_ok=True)
    pipe,prompt=load_aligned(official,stream_weights=True)
    pipe.eval().requires_grad_(False)
    blocks=list(range(*[int(x) for x in args.blocks.split(":")])) if ":" in args.blocks else [int(x) for x in args.blocks.split(",")]
    modules,params=load_lora(pipe.dit,args.init_adapter,blocks=blocks,rank=args.rank,alpha=args.alpha)
    rep=parameter_report(modules)
    offsets=[int(x) for x in args.offsets.split(",")]
    cases=[]
    for route in args.train_routes.split(","):
        a,b=windows(pipe,prompt,source(route))
        cases.append(dict(route=route,base=seed_for(route),a=a,b=b))
    val_a,val_b=windows(pipe,prompt,source(args.val_route))
    vbase=seed_for(args.val_route)
    print("self stage train routes",[c["route"] for c in cases],"params",rep,flush=True)
    train_items=[]; val_items=[]
    gen=torch.Generator().manual_seed(args.seed+11)
    opt=torch.optim.AdamW(params,lr=args.lr,betas=(0.9,0.95),eps=1e-8,weight_decay=0.01)
    def lr_at(step):
        return (step+1)/max(1,args.warmup) if step<args.warmup else 1.0
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lr_at)
    log=out/"train.jsonl"; log.write_text("",encoding="utf-8")
    best=float("inf"); best_step=0
    alpha_scale=args.alpha/args.rank
    def student(kw,seed,history=None,grad=False):
        if grad: return pipe(**kw,seed=seed,history=history,steps=1)
        with torch.no_grad(): return pipe(**kw,seed=seed,history=history,steps=1)
    def teacher(kw,seed,history=None):
        old=[m.scale for m in modules.values()]
        set_scale(modules,0.0)
        try:
            with torch.no_grad(): return pipe(**kw,seed=seed,history=history,steps=2)
        finally:
            for m,s in zip(modules.values(),old): m.scale=s
    def refresh():
        gc.collect()
        torch.cuda.empty_cache()
        train_items.clear(); val_items.clear()
        with torch.no_grad():
            for c in cases:
                route=c["route"]
                for off in offsets:
                    seed=c["base"]+off
                    z1=student(c["a"],seed)             # current student, own history
                    h=z1[:,:,-3:].contiguous()
                    # teacher target conditioned on current student history
                    t1=teacher(c["a"],seed)
                    t2=teacher(c["b"],seed,h)
                    train_items.append(dict(route=route,window=0,seed=seed,seed_off=off,kw=c["a"],history=None,target=t1))
                    train_items.append(dict(route=route,window=1,seed=seed,seed_off=off,kw=c["b"],history=h,target=t2,
                                            student_mse=float(F.mse_loss(z1.float(),t1.float()))))
            # on-policy validation: same procedure on the excluded route.
            for off in offsets:
                seed=vbase+off
                z1=student(val_a,seed); h=z1[:,:,-3:]
                t1=teacher(val_a,seed); t2=teacher(val_b,seed,h)
                z2=student(val_b,seed,h)
                val_items.append(dict(window=0,mse=float(F.mse_loss(z1.float(),t1.float()))))
                val_items.append(dict(window=1,mse=float(F.mse_loss(z2.float(),t2.float()))))
    def val_summary():
        return dict(mean_mse=sum(x["mse"] for x in val_items)/len(val_items),
                    first_mse=sum(x["mse"] for x in val_items if x["window"]==0)/max(1,sum(x["window"]==0 for x in val_items)),
                    second_mse=sum(x["mse"] for x in val_items if x["window"]==1)/max(1,sum(x["window"]==1 for x in val_items)),
                    rows=list(val_items))
    refresh(); val0=val_summary(); val_rows=[dict(step=0,**val0)]
    print("val initial",val0["mean_mse"],"first",val0["first_mse"],"second",val0["second_mse"],flush=True)
    tt=time.perf_counter()
    last_refresh=0
    for step in range(1,args.steps+1):
        if step>1 and (step-1)%args.refresh_every==0 and last_refresh!=step-1:
            refresh()
            last_refresh=step-1
            print("refresh",step,"val",val_summary()["mean_mse"],flush=True)
        opt.zero_grad(set_to_none=True)
        it=train_items[int(torch.randint(len(train_items),(1,),generator=gen))]
        t1=time.perf_counter()
        pred=student(it["kw"],it["seed"],it["history"],grad=True)
        loss=F.mse_loss(pred.float(),it["target"].float())
        if not torch.isfinite(loss): raise FloatingPointError(loss)
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(params,1.0)
        if not torch.isfinite(gn): raise FloatingPointError(gn)
        opt.step(); sched.step(); torch.cuda.synchronize()
        row=dict(step=step,loss=float(loss.detach()),grad_norm=float(gn),route=it["route"],window=it["window"],off=it["seed_off"],
                 seconds=time.perf_counter()-t1,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        with log.open("a",encoding="utf-8") as f: f.write(json.dumps(row)+"\n")
        print("step",step,"loss",f"{row['loss']:.5f}","g",f"{row['grad_norm']:.3f}","route",it["route"],"w",it["window"],"t",f"{row['seconds']:.3f}",flush=True)
        del pred, loss, gn
        if step % 5 == 0:
            gc.collect()
        if step%args.eval_every==0 or step==args.steps:
            refresh(); vr=val_summary(); val_rows.append(dict(step=step,**vr))
            last_refresh=step
            print("val",step,f"{vr['mean_mse']:.6f}","first",f"{vr['first_mse']:.6f}","second",f"{vr['second_mse']:.6f}",flush=True)
            if vr["mean_mse"]<best:
                best=float(vr["mean_mse"]); best_step=step
                meta=dict(runner="s_self_train",base_adapter=str(args.init_adapter),teacher="V15 two-step on current student history",
                          objective="one-step on-policy endpoint MSE; LoRA deltas disabled for teacher",
                          blocks=blocks,rank=args.rank,alpha=args.alpha,step=step,best_val_mse=best,
                          train_routes=args.train_routes.split(","),val_route=args.val_route,offsets=offsets,seed=args.seed,
                          note="pilot; not DMD; do not promote on training loss alone")
                save_lora(out/f"best-step{step:04d}.safetensors",modules,meta)
        # release any autograd graph held by this scope before the next refresh
        gc.collect()
    meta=dict(runner="s_self_train",base_adapter=str(args.init_adapter),steps=args.steps,lr=args.lr,seed=args.seed,
              blocks=blocks,rank=args.rank,alpha=args.alpha,train_routes=args.train_routes.split(","),val_route=args.val_route,
              offsets=offsets,best_step=best_step,best_val_mse=best,initial_val=val0["mean_mse"],
              final_val=val_rows[-1]["mean_mse"],trainable=rep,peak_mib=torch.cuda.max_memory_allocated()/2**20,
              train_seconds=time.perf_counter()-tt,note="pilot; supervised on-policy self-history; not DMD")
    save_lora(out/"last.safetensors",modules,meta)
    (out/"metrics.json").write_text(json.dumps(dict(meta=meta,validation=val_rows),indent=2,allow_nan=False)+"\n")
    (out/"config.json").write_text(json.dumps(vars(args),indent=2,default=str)+"\n")
    print("DONE",out,"best",best_step,best,flush=True)

if __name__=="__main__": main()
