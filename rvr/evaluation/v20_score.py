"""Record front-camera accuracy separately from follow-view diagnostic changes."""

import json
from pathlib import Path

import numpy as np
import torch

from rvr.evaluation.cross_eval import score
from rvr.evaluation.eval_drive import Scorers
from rvr.evaluation.v18_eval import array_eval
from rvr.experiments.audit_replay import controls
from rvr.experiments.v20_ablate import OUT, SITES, inputs

ARMS = ("base", "zero", "history", "rollzero", "full", "tiny", "wan", "wan_enc", "both")


def load(path):
    return json.loads(path.read_text())


def temporal(a):
    d = np.diff(a.astype("f"), axis=0)
    return [float(np.abs(d).mean()), float(np.abs(np.diff(d, axis=0)).mean())]


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    lp = Scorers(None, True).lp
    scores = {"front": {}, "follow": {}, "timing": {}, "psr": {}}
    for name in SITES:
        folder = OUT / name
        timing = load(folder / "timing.json")
        scores["timing"][name] = {
            k: np.percentile(v[1:], [50, 95, 100]).round(2).tolist() for k, v in timing.items()
        }
        seed, d, ts = inputs(name)
        if name.endswith("front"):
            ref = np.load(Path("tmp/cross/scenes") / name / "reference.npy")[ts]
            group = scores["front"][name] = {}
            for k in (*ARMS, "teacher"):
                x = (
                    np.load(folder / (k + ".npy"))
                    if k != "teacher"
                    else np.load(Path("output/compare18") / name / "base.npy")[ts]
                )
                group[k] = array_eval(x, ref, d["motion"][ts], lp)
                print(name, k, round(group[k]["lpips"], 4), flush=True)
        else:
            seed2, orig = controls(name)
            if seed2 != seed:
                raise ValueError("Unmatched controls")
            group = scores["follow"][name] = dict(added=load(folder / "projection.json"), change={})
            for k in (*ARMS, "repair"):
                a = np.load(folder / (k + ".npy"))
                group["change"][k] = temporal(a)
            b = np.load(folder / "teacher.npy")
            group["change"].update(teacher=temporal(orig[0]), teacher_repaired=temporal(b))
    for key, row in load(OUT / "psr/scores.json").items():
        name = key.rsplit("-", 1)[0]
        gt = np.load(Path("tmp/cross/scenes") / name / "reference.npy")[17:]
        for k, r in row.items():
            r.update(score(np.load(OUT / "psr" / (key + "-" + k + ".npy")), gt, lp))
            r.pop("boundary")
        scores["psr"][key] = row
        print(key, [(k, round(r["lpips"], 4)) for k, r in row.items()], flush=True)
    if (OUT / "psr/closed.json").exists():
        data = load(OUT / "psr/closed.json")
        for name, results in data.items():
            if not name.endswith("front"):
                continue
            gt = np.load(Path("tmp/cross/scenes") / name / "reference.npy")
            for k, r in results.items():
                pred = np.load(OUT / "psr" / (name + "-closed-" + k + ".npy"))
                r["entire"] = score(pred, gt, lp)
                r["second"] = score(pred[17:], gt[17:], lp)
        scores["closed"] = data
    Path("benchmarks/v20.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
