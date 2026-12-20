"""Private-only matched V20 comparison reels. No interpolation or score overlays."""

from pathlib import Path

import cv2
import numpy as np

from rvr.experiments.audit_replay import controls
from rvr.media.film19 import movie, panel

OUT = Path("output/v20")


def timeline(name, labels, title, frames, data):
    if not all(len(v) == len(frames) for v in data):
        raise ValueError("Frame mismatch")
    for i, row in zip(frames, zip(*data, strict=True), strict=True):
        frame = panel(row, labels, title, i)
        if i == 21:
            cv2.imwrite(str(OUT / (name + ".png")), frame[:, :, ::-1])
        yield frame


def compare():
    p = OUT / "jp1341"
    _, pair = controls("jp1341")

    def get(*arms):
        return [np.load(p / (k + ".npy")) for k in arms]

    seq = range(1, 38)
    yield from timeline(
        "handoff",
        ["V15 · 官方组件两步", "两步 + 激光补点", "V18 · 一步", "一步 + 激光补点"],
        "品川   /   只改几何输入   /   请看右侧旁车",
        seq,
        [pair[0], *get("teacher", "base", "repair")],
    )
    yield from timeline(
        "history",
        ["V18 · 固定历史噪声", "滚动生成历史", "固定噪声 · 历史射线归零", "滚动历史 · 历史射线归零"],
        "品川   /   固定双解码与稀疏条件",
        seq,
        get("base", "history", "zero", "rollzero"),
    )
    yield from timeline(
        "vae",
        ["Tiny 编码 + Tiny 解码", "Tiny 编码 + Wan 解码", "Wan 编码 + Wan 解码", "V18 · 双 Tiny 解码"],
        "品川   /   看车身、路沿和闪烁   /   左上与右上共用潜变量",
        seq,
        get("tiny", "wan", "both", "base"),
    )
    yield from timeline(
        "tokens",
        ["V15 · 官方组件两步", "V18 · 稀疏条件", "V18 · 全量条件", "Wan 编码 + 双 Tiny 解码"],
        "品川   /   条件采样与编码   /   左上为独立画质参照",
        seq,
        [pair[0], *get("base", "full", "wan_enc")],
    )


def distill():
    for n, scene in [("3525", "白天"), ("18277", "夜间")]:
        name = "jp" + n + "-front"
        gt = np.load(Path("tmp/cross/scenes") / name / "reference.npy")[17:]
        for offset in (0, 400000):
            key = name + "-" + str(offset)
            data = [np.load(OUT / "psr" / (key + "-" + k + ".npy")) for k in ("teacher", "raw", "new")]
            yield from timeline(
                key,
                ["留出前摄实拍", "官方组件两步", "直接一步", "12 组 PSR · 一步实跑"],
                scene + "   /   " + n + "   /   种子偏移 " + str(offset) + "   /   前 17 帧实拍作历史",
                range(18, 38),
                [gt, *data],
            )


def closed():
    for site in ("jp1341", "jp3525-front", "jp18277-front"):
        ref = (
            controls(site)[1][0]
            if site == "jp1341"
            else np.load(Path("tmp/cross/scenes") / site / "reference.npy")
        )
        data = [
            np.load(OUT / "psr" / (site + "-closed-" + k + ".npy")) for k in ("teacher", "raw", "new")
        ]
        yield from timeline(
            site + "-closed",
            [
                "V15 · 两步无参考" if site == "jp1341" else "留出前摄实拍",
                "两步 + 源参考",
                "直接一步 + 源参考",
                "PSR 一步 + 源参考",
            ],
            site + "   /   两窗连续生成   /   不提供实拍历史",
            range(1, 38),
            [ref, *data],
        )


if __name__ == "__main__":
    import sys

    if "psr" in sys.argv:
        movie(OUT / "psr.mp4", distill(), 5)
    elif "closed" in sys.argv:
        movie(OUT / "closed.mp4", closed(), 5)
    else:
        movie(OUT / "compare.mp4", compare(), 5)
