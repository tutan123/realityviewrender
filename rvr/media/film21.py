"""Generate only local side-by-side reels from the aligned output arrays."""

import cv2
import numpy as np

from rvr.evaluation.v21_score import OUT, SITES
from rvr.media.film19 import movie, panel


def show(site, tag, title, keys, labels):
    arrays = [np.load(OUT / site / (key + ".npy")) for key in keys]
    for i, row in enumerate(zip(*arrays, strict=True), 1):
        caption = f"{site}    /    {title}    /    " + ("首窗" if i <= 17 else "续窗")
        rgb = panel(row, labels, caption, i)
        if i == 21:
            cv2.imwrite(str(OUT / (site + "-" + tag + ".png")), rgb[:, :, ::-1])
        yield rgb


def frames(history):
    for site in SITES:
        if history:
            yield from show(
                site,
                "history",
                "V20 · 比较源图、生成历史和续窗步数",
                ("v20", "no_ref", "v20_history_only", "v20_then_teacher"),
                (
                    "V20 · 有源参考和生成历史",
                    "去掉两窗源参考 · 保留自身历史",
                    "只换续窗去噪历史 · 来自两步",
                    "首窗 V20 · 续窗改为两步",
                ),
            )
        else:
            yield from show(
                site,
                "quality",
                "相同投影、参考、种子与完整 Wan",
                ("teacher", "v20", "v21", "teacher_then_v21"),
                (
                    "V15 · 两步 + 两步",
                    "V20 · 一步 + 一步",
                    "V21 · 一步 + 一步 · 自生成历史训练",
                    "V21 · 两步 + 一步 · 教师历史训练",
                ),
            )


def mixed():
    for site in SITES:
        yield from show(
            site,
            "mixed",
            "给哪个窗口多一次去噪",
            ("teacher", "teacher_then_v21", "v21_then_teacher", "v21"),
            ("V15 · 两步 + 两步", "V21 · 两步 + 一步", "V21 · 一步 + 两步", "V21 · 一步 + 一步"),
        )


def official():
    for site in SITES:
        yield from show(
            site,
            "official",
            "官方、上一版与本版 · 320 × 192",
            ("plain", "teacher", "v20", "v21"),
            (
                "官方两步 · 无源参考 · 尺寸适配",
                "V15 两步 · 加源参考",
                "V20 一步 · 前摄续窗训练",
                "V21 一步 · 跟车分窗训练",
            ),
        )


if __name__ == "__main__":
    movie(OUT / "official.mp4", official(), 5)
    movie(OUT / "quality.mp4", frames(False), 5)
    movie(OUT / "history.mp4", frames(True), 5)
    movie(OUT / "mixed.mp4", mixed(), 5)
