"""Measure agreement to the matched two-step teacher, never treat the teacher as real RGB."""

import json
from pathlib import Path

import cv2
import numpy as np

from rvr.evaluation.edge_check import counts, metrics

OUT = Path("output/v21")
SITES = ("jp1341", "jp3525", "jp18277")


def measure(x, reference):
    if x.shape != reference.shape or len(reference) < 2 or x.dtype != np.uint8:
        raise ValueError("Misaligned RGB")
    err = x.astype(np.float32) - reference
    edges = metrics(np.sum([counts(a, b) for a, b in zip(x, reference, strict=True)], axis=0))
    return dict(
        mae=float(abs(err).mean()), delta=float(abs(np.diff(err, axis=0)).mean()), edge=edges["f1"]
    )


def score(folder):
    mse = json.loads((folder / "mse.json").read_text())

    def load(key):
        x = np.load(folder / (key + ".npy"))
        if x.shape != (37, 192, 320, 3):
            raise ValueError("Incorrect grid")
        return x

    t = load("teacher")
    result = {}
    for key, v in mse.items():
        x = load(key)
        row = dict(
            first=measure(x[:17], t[:17]),
            second=measure(x[17:], t[17:]),
            all=measure(x, t),
            latent_mse=v,
        )
        if folder.name == "jp1341":
            roi = np.s_[17:25, 120:, 210:]
            row["right"] = measure(x[roi], t[roi])
        result[key] = row
    for name, base in [
        ("v20_history_only", "v20"),
        ("teacher_then_v20", "teacher"),
        ("v20_then_teacher", "v20"),
        ("teacher_then_v21", "teacher"),
        ("v21_then_teacher", "v21"),
        ("v21_teacher_fit", "v21"),
    ]:
        np.testing.assert_array_equal(load(name)[:17], load(base)[:17])
    plain = load("plain")
    for arm in ("teacher", "v20", "v21", "v21_then_teacher"):
        result[arm]["vs_plain"] = measure(load(arm), plain)
    return result


def run():
    cv2.setNumThreads(1)
    cases = {name: score(OUT / name) for name in SITES}
    speed = json.loads((OUT / "time.json").read_text())
    for key in cases[SITES[0]]:
        print(
            key,
            *[
                round(float(np.mean([v[key][phase]["mae"] for v in cases.values()])), 3)
                for phase in ["first", "second", "all"]
            ],
            round(cases["jp1341"][key]["right"]["mae"], 2),
            flush=True,
        )
    result = dict(
        reference="two-step with identical source references, not GT",
        train=["jp15367", "jp2144"],
        speed_jp1341=speed,
        cases=cases,
    )
    Path("benchmarks/v21.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    run()
