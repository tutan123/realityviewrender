#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the DriveRender V1-V21 video/screenshot evidence atlas.

This script only reads historic material from examples/, output/, reports/ and
docs/.  It writes exclusively below reports/atlas_media/ and never touches
output/ or examples/.

Usage (from any directory):
    python -X utf8 reports/src/collect_atlas_media.py
    python -X utf8 reports/src/collect_atlas_media.py --force   # rebuild clips
    python -X utf8 reports/src/collect_atlas_media.py --verify-only

Deliverables:
    reports/atlas_media/manifest.json          machine-readable catalogue
    reports/atlas_media/clips/vNN.mp4          web-friendly H.264 copies
    reports/atlas_media/shots/vNN.jpg          poster frames taken from clips
    reports/atlas_media/audit/embedded_scan.json
    reports/atlas_media/audit/verification.json
    reports/atlas_media/README.md              written separately

No network or cloud API is used.  ffmpeg/ffprobe are required; numpy and
Pillow are only used for the V11 frame-array transcode and poster QA.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "atlas_media"
CLIPS = OUT / "clips"
SHOTS = OUT / "shots"
AUDIT = OUT / "audit"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

MAX_SIDE = 960
CRF = 24
PRESET = "slow"
X264_PROFILE = "high"
ENCODE_REVISION = "atlas-web-v1-crf24-slow-max960"


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


# ---------------------------------------------------------------------------
# Curated selections (all facts checked against docs/, source JSON and video
# labels on 2026-12-20).  The script re-probes all technical fields.
# ---------------------------------------------------------------------------
SELECTIONS = [
    dict(
        version="V1", id="v01",
        title="V1 · 单图原地右转 5°：几何输入、两步与四步",
        source_video="output/compare.mp4",
        secondary_sources=["output/yaw2.mp4", "output/yaw4.mp4", "output/yaw2.json", "output/yaw4.json",
                           "output/yaw2_warp.mp4", "output/yaw4_warp.mp4"],
        poster_time_s=1.8, is_comparison=True, provenance_status="historic_existing",
        fps_note="原片与成品均为 5 fps（17 帧 / 3.4 秒），非 10 fps；这是对同一旋转过程的三栏帧序列。",
        description=(
            "三栏从左到右分别是原地右转 5° 的几何输入（右侧留白）、DriveRender 1.3B 两步成片和四步成片。"
            "看右侧树木、路牌与旁车在纯旋转视角下如何被补全。局限：素材是论文示例图 sample.jpg 的单帧测试，"
            "只有虚拟原地旋转，无真实平移视差、遮挡或跟车真值，画面几乎静止；原片为 5 fps 并排对照，非 10 fps。"),
        attribution="本项目 V1 初始验证（RTX 3060 12 GB，sample.jpg，seed 42，832×480、17 帧，10 fps 源输出）；output/compare.mp4 是 yaw2/yaw4 的并排对照。",
        why_selected=(
            "唯一同时呈现几何输入、两步与四步的 V1 总结片；output/yaw2.json 与 yaw4.json 的 21.57 s、42.41 s 去噪耗时、"
            "832×480 / 17 帧 / yaw 5.0 与 docs/legacy.md 的 V1 表逐项吻合，compare.mp4 中/右栏与 yaw2/yaw4 帧的 MAE≈5/255。"),
        evidence_refs=["docs/legacy.md（RTX 3060 12 GB 实测 / 单相机推理）", "git b0cec28:README.md",
                       "output/yaw2.json", "output/yaw4.json", "output/compare.mp4 画面标签（几何输入 / 2 步 / 4 步）"],
    ),
    dict(
        version="V2", id="v02",
        title="V2 · 四路与六路同屏：增加左右 B 柱相机",
        source_video="output/TeslaCam/V2/Four-vs-Six.mp4",
        secondary_sources=["output/TeslaCam/V2/说明.md", "output/TeslaCam/V2/four.mp4", "output/TeslaCam/V2/six.mp4",
                           "output/TeslaCam/V2/coverage.jpg", "output/TeslaCam/说明.md"],
        poster_time_s=2.6, is_comparison=True, provenance_status="historic_existing",
        fps_note="原片与成品均为 30 fps（171 帧 / 5.7 秒）；V2 展示版由 10 fps、640×368 的 57 帧模型输出经光流插帧与三维车身合成，非 10 fps。",
        description=(
            "上排左为四路（前、后、左右后侧摄）、右为六路（增加左右 B 柱）的同一时刻跟车目标视图，下方六格是同步输入。"
            "对比两侧树线、左侧路面和右侧银车的补全差异，可见投影空洞、接缝与程序化自车。局限：相机参数、深度和运动轨迹均为近似估计，"
            "自车为示意模型；30 fps 是光流插帧后的展示版，模型原始输出为 640×368@10 fps、57 帧，非 10 fps；"
            "黄线偏移几乎未变（四路 1.69 px、六路 1.68 px），且无真实车外机位真值。"),
        attribution="公开素材 cfahlgren1 / Tesla FSD Drive 5 min clip_02（CC BY 4.0）；本项目裁切、重投影、生成、合成与排版；片内只有公开六路素材。",
        why_selected=(
            "V2 的主题就是从四路扩展到六路；Four-vs-Six.mp4 直接同屏两版并列出六个输入，"
            "V2/说明.md 记录的覆盖率（82.3%→98.5%）与黄线数字见于 history.md 的 V2 节。"),
        evidence_refs=["output/TeslaCam/V2/说明.md", "output/TeslaCam/说明.md", "reports/src/history.md（V2）",
                       "mtime 2026-12-17 23:25（早于 V3 提交 cd51d4e 00:27）"],
    ),
    dict(
        version="V3", id="v03",
        title="V3 · 路面尺度与车速校正历史帧尺度对照",
        source_video="examples/v3-scale.mp4",
        secondary_sources=["examples/v3-scale.jpg", "output/TeslaCam/V3/public-scale.mp4",
                           "reports/02-progress.html（内嵌副本）"],
        poster_time_s=2.8, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "左右两栏同为公开六路、同运镜、同种子、DA3 与两步模型：左为“V3 / 路面尺度”，右为“V3 / 车速校正历史帧尺度”。"
            "看左侧黄线、车道线、前方银车轮廓与远处路面在哪一栏更稳。局限：静态点更对齐不等于生成车道线绝对正确"
            "（黄线绝对偏移仍约 1.7 px，相邻帧变化 0.20→0.13 px）；缺少绝对深度与车外真值。"),
        attribution="公开素材 cfahlgren1 / Tesla FSD Drive 5 min（CC BY 4.0），clip_02 同步片段；本项目 V3 处理。",
        why_selected="V3 的主改动（车速与深度同一尺度）正体现在这两栏对照中；这是 examples/ 的公开样片，reports/02-progress.html 也内嵌同一片。",
        evidence_refs=["examples/README.md", "reports/src/media.py（v3-scale cue 2.8）", "reports/02-progress.html",
                       "docs/legacy.md（V3 多相机实验）"],
    ),
    dict(
        version="V4", id="v04",
        title="V4 · 31.7 秒长片：固定尺度与滚动尺度",
        source_video="examples/v4-rolling.mp4",
        secondary_sources=["examples/v4-rolling.jpg", "output/TeslaCam/V4/public-rolling-compare.mp4",
                           "output/TeslaCam/V4/public-31s.mp4", "reports/02-progress.html（内嵌副本）"],
        poster_time_s=12.0, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "左栏为固定尺度、右栏为逐段滚动更新；同一段约 891 米、317 帧、15 个窗口边界连续生成。"
            "看车辆交织处、路口和左侧白车是否随窗口漂移。局限：路段以直路为主；滚动尺度对静态点略好，"
            "但黄线帧间波动略增（0.13→0.16 px），检测不出投影与生成一起漂移的情况，滚动更新仅保留为可选项。"),
        attribution="公开素材 cfahlgren1 / Tesla FSD Drive 5 min（CC BY 4.0）；本项目 V4 长片生成与并排排版。",
        why_selected="V4 的代表性长片，也是 V3–V8 公开样片中最长的一条；完整保留 31.7 秒、15 个窗口边界，不截断。",
        evidence_refs=["examples/README.md", "reports/src/media.py（v4-rolling cue 12.0）", "reports/src/history.md（V4）"],
    ),
    dict(
        version="V5", id="v05",
        title="V5 · 上角修复：原始镜像补图 vs 静态历史投影+可见性检查",
        source_video="examples/v5-corners.mp4",
        secondary_sources=["examples/v5-corners.jpg", "examples/v5-da3.mp4", "examples/v5-models.mp4",
                           "examples/v5-hybrid-compare.mp4", "reports/02-progress.html（内嵌副本）"],
        poster_time_s=2.8, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "上排左为旧版 V4 原始上角补图，右为 V5“静态历史投影 + 可见性检查”；下排四格分别放大两版左上/右上角。"
            "看旧版把树木、路牌重复到画面上角的问题在 V5 是否消失，以及仍残留的形变。局限：修复只让可信静态深度进入投影，"
            "空白仍交给生成器；侧向观测与真实位置仍缺，画面可能漏车/变窄。V5.1 的 MoGe-3/深度对照不在本条，另见 examples/v5-models.mp4、v5-hybrid-compare.mp4。"),
        attribution="公开素材 cfahlgren1 / Tesla FSD Drive 5 min（CC BY 4.0）；本项目 V5 处理。",
        why_selected="V5 的主结论是上角镜像伪影修复；v5-corners 直接同帧对照旧版与修复版并放大两个上角，而 hero 片 v5-da3 只是单版展示。",
        evidence_refs=["examples/README.md", "reports/src/media.py（v5-corners cue 2.8）", "reports/src/history.md（V5）"],
    ),
    dict(
        version="V6", id="v06",
        title="V6 · 速度与画质取舍：640×368 四格提速对照",
        source_video="examples/v6-speed.mp4",
        secondary_sources=["examples/v6-speed.jpg", "examples/v6-window.mp4", "reports/02-progress.html（内嵌副本）",
                           "reports/archive/01-realtime.html（内嵌副本）"],
        poster_time_s=4.8, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "四格为同一 640×368 公开六路片段的不同提速与失败对照：左上原始两步 1.24 FPS；右上轻量编解码、历史与参考隔点采样的两步优化版 2.43 FPS；"
            "左下几何减半的失败案例 1.77 FPS；右下直接跳步 1.85 FPS。看右侧车道、近车与路沿是否在提速后丢失或变形。"
            "局限：FPS 为 RTX 3060 上模型常驻的生成吞吐，不含加载/深度/投影/显示；跳步与短窗是负面对照，未训练新权重。"),
        attribution="公开素材 cfahlgren1 / Tesla FSD Drive 5 min（CC BY 4.0）；本项目 V6 测速与对照排版。",
        why_selected="V6 的核心是测速而非画质提升；此片集中展示原始两步、优化两步与两类失败对照，4.8 秒看右侧车道。",
        evidence_refs=["examples/README.md", "reports/src/media.py（v6-speed cue 4.8）", "reports/src/history.md（V6）"],
    ),
    dict(
        version="V7", id="v07",
        title="V7 · 旁车从前摄进入右侧 B 柱视野：生成与投影对照",
        source_video="examples/v7-handoff.mp4",
        secondary_sources=["examples/v7-handoff.mp4", "examples/README.md", "reports/02-progress.html（内嵌副本）"],
        poster_time_s=4.2, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "三列从左到右：四路对照（关闭 B 柱）、六路基线（V5）、六路实验（V7，运动补偿）；上排为生成画面，下排为几何投影，黑色为缺观测。"
            "看同一辆旁车进入右侧 B 柱时，四路版轨迹变细/消失、六路基线出现重影、V7 是否接得上车头和车尾。"
            "局限：把旧图直接随自车补偿会把移动旁车留成残影；V7 补偿只是实验选项，仍可能出现双影或形体变形。"),
        attribution="公开素材 cfahlgren1 / Tesla FSD Drive 5 min（CC BY 4.0）；本项目 V7 运动补偿与对照。",
        why_selected="V7 的主题即旁车交接；此片把四路、V5 六路基线与 V7 三列同屏，并生成/投影上下对照，4.2 秒正处交接。",
        evidence_refs=["examples/README.md", "reports/src/media.py（v7-handoff cue 4.2）", "reports/src/history.md（V7–V8）"],
    ),
    dict(
        version="V8", id="v08",
        title="V8 · 路边/近车几何改进与一步输出层拟合对照",
        source_video="examples/v8-compare.mp4",
        secondary_sources=["examples/v8-compare.mp4", "examples/README.md", "reports/02-progress.html（内嵌副本）",
                           "docs/versions/V8.md"],
        poster_time_s=7.4, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "11.4 秒分两段：前半段比较 V7 底板与 V8 的几何改动（看路边与近车侧边是否更完整）；"
            "后半段三栏对照“原始两步 / 直接跳到一步 / 一步·拟合输出层”，上排全图、下排放大右侧车道。"
            "局限：V8 是从两步教师学终点的一步学生；直接跳步会让路边纹理和近车变形，拟合输出层只挽回部分；"
            "无新机位真值，也不是实时系统。"),
        attribution="公开素材 cfahlgren1 / Tesla FSD Drive 5 min（CC BY 4.0）；本项目 V8 几何实验与输出层训练。",
        why_selected="V8 同时覆盖本版几何改动与一步后训练的起点，是 examples 和 V8 文档的正式对照片。",
        evidence_refs=["examples/README.md", "reports/src/media.py（v8-compare cue 7.4）", "docs/versions/V8.md"],
    ),
    dict(
        version="V9", id="v09",
        title="V9 · 留出场景 0103：两步教师、V8、V9、V10 同屏",
        source_video="output/v10/0103.mp4",
        secondary_sources=["output/v10/README.md", "output/v10/heldout/0103-v9.mp4", "output/v10/heldout/0103-v9.json",
                           "output/v10/review.html", "docs/versions/V9-V10.md"],
        poster_time_s=4.0, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "2×2 四格：左上“2 STEP / REFERENCE”两步教师、右上 V8、左下“V9 / ONE STEP”、右下“V10 / COMPACT”。"
            "nuScenes mini 留出场景 0103，每版 117 帧、6 窗、各用自身历史连续生成，帧号同步。"
            "看 V9 对车道线、路口车辆与树影的保真度是否更接近教师。局限：参照是模型教师而非真车外视角，"
            "LPIPS 改善不代表几何/漂移被消除；这是 V10 目录内的离线固定窗口评估片，不是实时系统。"),
        attribution="nuScenes mini 留出场景 0103（非商业研究）；两步教师为公开 DriveRender 1.3B；V8/V9/V10 为本项目训练/回放。",
        why_selected="V9 的主要证据是留出画质；0103 是 V9/V10 评估的四格对照之一，左下格即 V9，同屏有教师与 V8 作参照。",
        evidence_refs=["output/v10/README.md（左上是两步参考，右上 V8，左下 V9，右下 V10）", "output/v10/heldout/metrics.json",
                       "docs/versions/V9-V10.md", "output/v10/0103.mp4 画面标签"],
    ),
    dict(
        version="V10", id="v10",
        title="V10 · 公开路线高分辨率对照：教师、V8、V9 与紧凑 V10",
        source_video="output/v10/public-640.mp4",
        secondary_sources=["output/v10/README.md", "output/v10/public-320.mp4", "output/v10/public-v10-view.mp4",
                           "output/v10/long.mp4", "docs/versions/V9-V10.md"],
        poster_time_s=2.8, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "2×2 四格：左上“2 STEP / REFERENCE”，右上 V8，左下“V9 / ONE STEP”，右下“V10 / COMPACT”；"
            "同一公开六路路线、前 57 帧，每格 640×368。看 V10 的轻量编解码与稀疏条件在提速（24.16 FPS，历史口径）的同时，"
            "是否让侧边树冠、路面箭头与远车变软。局限：V10 训练只用 320×192，640 是越分辨率回归；"
            "离线生成 FPS 不能推断端到端实时；与教师的一致性不是真实车外真值。"),
        attribution="公开 Tesla FSD Drive 5 min 六路（cfahlgren1，CC BY 4.0）；本项目 V10 自训练/打包学生与 V8/V9 回放。",
        why_selected="output/v10/README.md 指定 public-640.mp4 为公开路线的高分辨率对照；四格完整覆盖 V10 与三个参照，直观呈现速度换来的画质取舍。",
        evidence_refs=["output/v10/README.md", "output/v10/public-640.mp4 画面标签", "docs/versions/V9-V10.md",
                       "reports/src/history.md（V9–V10）"],
    ),
    dict(
        version="V11", id="v11",
        title="V11 · 本车四路输出端保真增强（local 案例）",
        source_video="output/v11/local-v11.npy",
        source_video_kind="npy_frame_stack",
        secondary_sources=["output/v11/raw/local.mp4", "output/v11/raw/local.npy", "output/v11/local-v11.npy",
                           "output/v11/metrics.json", "rvr/evaluation/eval_v11.py", "rvr/live/refine_v11.py"],
        poster_time_s=2.8, is_comparison=False, provenance_status="derived_web_copy",
        fps_note="",
        description=(
            "画面是 V11 只作用于已解码 RGB 的因果保真增强输出（本车四路 local 段，57 帧，320×192@10 fps），"
            "不是新训练的一步模型，也不修改 DiT 历史。静态高可信区域更贴近源相机几何，动态区域与投影无效区逐像素不变"
            "（见 output/v11/metrics.json 的 static / dynamic / holes 分组）；增强幅度克制，旁车与远车仍可能缺失或变形。"
            "局限：原 V11 成片没有单独编码成 MP4，此处由历史增强帧阵列 output/v11/local-v11.npy 按 10 fps 重新编码；"
            "同目录 raw/local.mp4 是未增强的 V10 基线，不可当作 V11 结果。"),
        attribution="本机私有四路录像（仅本地研究，不公开发布）；V10 生成结果与 V11 Refiner 后处理帧由本项目产出。",
        why_selected=(
            "V11 没有既有成片文件，但 output/v11/*-v11.npy 是 eval_v11.py 实际保存的 V11 增强 RGB 帧；"
            "local 为最完整的 57 帧四路跟车案例，忠实编码即可代表 V11；raw/local.mp4 为 V10 对照。"),
        evidence_refs=["rvr/evaluation/eval_v11.py（保存 output/v11/<key>-v11.npy）", "output/v11/metrics.json",
                       "output/v11/raw/local.json", "docs/versions/V11-V12.md"],
    ),
    dict(
        version="V12", id="v12",
        title="V12 · 留出机位：实拍、旧教师、V12 无参考与加参考",
        source_video="output/v12/next/tokyo.mp4",
        secondary_sources=["output/v12/next/review.html", "output/v12/next/comparison.mp4", "output/v12/next/white-car.mp4",
                           "output/v12/next/depth.mp4", "output/v12/next/regions.mp4", "rvr/media/review_v12.py"],
        poster_time_s=4.2, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "7.4 秒分两段（先夜间、后白天），每段 2×2：左上留出实拍前摄、右上旧两步教师、左下 V12（作者两步实现，无额外参考）、"
            "右下 V12 加前摄首尾参考。看作者代码接入后的车道线、车辆与像素细节是否更接近实拍，以及加参考的收益。"
            "局限：V12 用了作者 DiT、相机处理、掩码与两步 Euler，但仍沿用本地 Wan VAE、空提示与 320×192 比例，"
            "不等同原生 832×480 完整 RealityView；两段留出路线后来参与选型，非全新盲测；作者版本未训练新权重。"),
        attribution="Turing Motors Japan-Open-Driving-Dataset-Sample 两段（jp4651 / jp1987 留出前摄）；DriveRender 官方代码 5606c4d 对照，本地回放。",
        why_selected="V12 的核心是接入作者实现并做消融；tokyo.mp4 同屏实拍、旧教师与 V12 两种参考策略，含夜/昼两段，是 review.html 的 JAPAN 对照片。",
        evidence_refs=["rvr/media/review_v12.py（tokyo 四格说明与文件映射）", "output/v12/next/review.html",
                       "docs/versions/V12.md", "reports/src/history.md（V11–V12）"],
    ),
    dict(
        version="V13", id="v13",
        title="V13 · DMD 小规模后训练：V10、仅终点与加入 DMD",
        source_video="output/v13/heldout/v13-cars.mp4",
        secondary_sources=["output/v13/heldout/review.html", "output/v13/heldout/v13-front.mp4",
                           "output/v13/heldout/metrics.json", "rvr/media/review_dmd.py", "docs/versions/V13.md"],
        poster_time_s=2.8, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "三列从左到右：V10、仅继续拟合两步终点（endpoint）、终点 + DMD 蒸馏；前 5.7 秒为本车四路 local-full，"
            "后 5.7 秒为公开六路 passing-full，三列同种子。看 DMD 是否让车辆轮廓、路沿与纹理更接近或更抖动。"
            "局限：仅一次训练随机种子、48 次学生更新的小规模可行性实验；DMD 在 15/15 组降低 LPIPS、14/15 降低跨窗帧差，"
            "但 15/15 组像素 MAE 均升高，未替换默认模型；不是完整论文 DMD，辅助网络只拟合速度残差。"),
        attribution="本机四路录像 + 公开 Tesla FSD Drive 六路（cfahlgren1，CC BY 4.0）；V13 DMD 学生与 V10 适配器为本项目产物。",
        why_selected="V13 的主要结论来自三臂对照；v13-cars.mp4 同屏 V10 / 仅终点 / +DMD 并覆盖四路与六路两段，是 review_dmd.py 给出的第一段 DMD 对照。",
        evidence_refs=["rvr/media/review_dmd.py（v13-cars 三列说明）", "output/v13/heldout/review.html", "docs/versions/V13.md",
                       "reports/src/history.md（V13–V14）"],
    ),
    dict(
        version="V14", id="v14",
        title="V14 · 浏览器逐帧回执节奏的四路跟车实测",
        source_video="output/v14/chase.mp4",
        secondary_sources=["output/v14/review.html", "output/v14/current.mp4", "output/v14/guard.mp4",
                           "output/v14/students.mp4", "output/v14/paced/trace.json", "rvr/media/review_v14.py"],
        poster_time_s=31.0, is_comparison=False, provenance_status="historic_existing",
        fps_note="原片/成品均为 VFR：151 帧 / 62.19 秒，平均约 2.43 fps，非 10 fps；成品保留原逐帧时间戳与全部 151 帧，未等间隔重采样。",
        description=(
            "V14 四路在线回放的跟车视角，以浏览器逐帧回执（requestAnimationFrame 确认）的时间戳重建；画面取自 JPEG 传输前 RGB，"
            "包含源录像间断，程序化自车为模拟绘制。看画面刷新跟随真实回执节奏（平均约 2.43 次/秒），而不是 10 fps 源速度，"
            "并注意长停顿与跳跃。局限：只运行平面投影与车速积分，未跑深度/分割/完整在线位姿；车外视角为合成，不能当实拍真值或驾驶依据；"
            "原片为 VFR 约 2.43 fps，非 10 fps，成品保留原时间戳。"),
        attribution="本机四路行车录像（仅本地研究）与 V14 训练/回放；车身为程序化模型。",
        why_selected="V14 的独特证据是“收到最新观测后按真实节奏交付当前画面”；chase.mp4 就是这份端到端浏览器回执时间线，其余 current/guard/students 是对照或分解。",
        evidence_refs=["rvr/media/review_v14.py（chase 以浏览器回执时间重建，VFR）", "output/v14/review.html",
                       "output/v14/paced/stats.json", "docs/versions/V14.md"],
    ),
    dict(
        version="V15", id="v15",
        title="V15 · 两步画质基线：原权重、解码器、黑车提示与源参考对照",
        source_video="output/v15/quality.mp4",
        secondary_sources=["output/v15/index.html", "output/v15/quality20.jpg", "output/v15/aligned.mp4",
                           "output/v15/steps.mp4", "output/v15/geometry.mp4", "rvr/media/review_v15.py"],
        poster_time_s=5.5, is_comparison=True, provenance_status="historic_existing",
        fps_note="",
        description=(
            "6 格两排（三个日本站点依次播放）：上排为旧图空提示两步（Upstream / empty / 2）、V10 tiny 一步（V10 / tiny / 1）、"
            "V10 同一潜变量改用完整 Wan 解码；下排固定黑车提示后依次为 V15 原始权重两步、原始权重一步、两步加输入参考。"
            "看完整 Wan、固定提示与每窗源参考分别把车道线、车辆与视觉伪影改成什么样。局限：320×192 适配回放，非原生 832×480 全链路；"
            "作者样例只验证接口与数值一致，不是实拍真值；V15 仍很慢（台场原生 37 帧约 69.75 秒），V14 仍承担实时实验。"),
        attribution="Turing Motors 日本开放驾驶数据集样本（台场 / 品川 / 涩谷三组）；DriveRender 作者权重与本地 V10/V15 复现。",
        why_selected="V15 把两步画质固定为基线；quality.mp4 同时对照旧空提示、V10、完整 Wan、黑车提示和源参考，是 V15 review 页的第一条片。",
        evidence_refs=["rvr/media/review_v15.py（quality 六格说明）", "rvr/media/media_v15.py（QUALITY 臂定义）",
                       "output/v15/index.html", "docs/versions/V15.md"],
    ),
    dict(
        version="V16", id="v16",
        title="V16 · 日本留出前摄：V14、仅终点与终点+DMD 四格配对",
        source_video="output/v16/japan.mp4",
        secondary_sources=["output/v16/index.html", "output/v16/mini.mp4", "output/v16/decoder.mp4",
                           "output/v16/road.mp4", "rvr/media/v16_report.py", "docs/versions/V16.md"],
        poster_time_s=1.2, is_comparison=True, provenance_status="historic_existing",
        fps_note="原片与成品均为 2.5 fps（5/2，20 帧 / 8 秒慢放），非 10 fps。",
        description=(
            "8 秒（20 个当前时刻，2.5 fps 慢放）含两段日本留出前摄，每段 2×2：左上留出实拍前摄、右上 V14（匹配噪声）、"
            "左下 V16 仅拟合终点、右下 V16 终点+DMD。看车道线、车辆与轮廓谁更接近实拍，同时留意像素误差可能变大。"
            "局限：仅显示当前时刻前缀结果；单噪声级、单窗代理 DMD，非完整论文蒸馏；部分车辆/感知指标改善但像素 MAE 增加、"
            "nuScenes 跟车无一致收益，故保留 V15 两步为基线；原片 2.5 fps 非 10 fps。"),
        attribution="Turing Motors 日本数据（3525 / 18277 留出前摄）；V14/V16 权重与回放为本项目训练。",
        why_selected="V16 的核心对照是仅终点 vs 终点+DMD；japan.mp4 同屏实拍与 V14，再加入两臂 V16，是最直接的依据。",
        evidence_refs=["rvr/media/v16_report.py（japan 四格说明）", "output/v16/index.html", "docs/versions/V16.md",
                       "reports/src/history.md（V15–V16）"],
    ),
    dict(
        version="V17", id="v17",
        title="V17 · 调度与预览对照：最新输入、几何预览（与 V18 同片）",
        source_video="output/v18/replay.mp4",
        secondary_sources=["output/v18/index.html", "output/v17/latest/stats.json", "output/v17/preview/stats.json",
                           "output/v17/hybrid/stats.json", "output/v17/filled/stats.json", "reports/src/update18.py"],
        poster_time_s=32.0, is_comparison=True, provenance_status="historic_existing",
        shared_source_with=["V18"],
        fps_note="原片与成品均为 10 fps（按浏览器回执 10 Hz 采样），非模型生成帧率；V17 的实际生成约每秒 2 张多，不要把 10 fps 当作实时吞吐。",
        description=(
            "四格画面：上排左“V17 / latest”最新输入调度、右“V18 / hybrid”双解码融合；下排左“V17 / projection”几何预览、"
            "右“V18 / fill preview”补洞预览。格顶时间与相机观测编号按各自浏览器回执对时，10 Hz 采样，四轮使用同一段 62 秒、601 个观测的四路录像。"
            "看 V17 的最新输入如何跳过积压、几何预览能多快刷新但同时带错误投影/模糊边缘。局限：本片是 V18 报告中的共享四格回放，"
            "V18 两格与 V17 并排，不是 V17 单独成片；10 fps 为回执采样帧率，真实生成仅约每秒 2 张多，不等于实时扩散；"
            "含源录像断档，不能验证世界坐标漂移。"),
        attribution="本机四路录像（仅本地研究）；V17 调度回放与 V18 对照同片。",
        why_selected=(
            "output/v17 只有指标与 trace，没有单独成片；V17 的真实画面证据在 output/v18/replay.mp4"
            "（update18.py 的第三部片，四格含 V17 的 latest 与 projection）。这是可归属 V17 的唯一成片，明确标注与 V18 共用。"),
        evidence_refs=["reports/src/update18.py（replay 四格与文件来源）", "output/v18/index.html",
                       "docs/versions/V17-V18.md", "output/v17/*/stats.json"],
    ),
    dict(
        version="V18", id="v18",
        title="V18 · 双解码与投影融合：nuScenes 两段留出跟车",
        source_video="output/v18/mini.mp4",
        secondary_sources=["output/v18/index.html", "output/v18/japan.mp4", "output/v18/replay.mp4",
                           "output/compare18/official-v18.mp4", "reports/src/update18.py"],
        poster_time_s=2.8, is_comparison=True, provenance_status="historic_existing",
        fps_note="原片与成品均为 2.5 fps（5/2，60 帧 / 24 秒），非 10 fps；每秒播放 2.5 个当前时刻，是离线逐时刻对照而非实时速度。",
        description=(
            "24 秒、60 个当前时刻（2.5 fps 慢放），两段 nuScenes mini 留出跟车：每段 2×2 左上 V15 离线两步教师、右上 V16 仅终点、"
            "左下 V18 双解码、右下 V18 再融合投影。看双解码是否带回更清楚的细节、投影融合是否稳定；也注意 0916 等失败时刻里路面/车辆被抹平或画成碎块。"
            "局限：无跟车目标视角实拍真值；双解码/融合为可选实验，未替换默认，日本额外检测框从 8 增到 18，收益不一致；原片 2.5 fps 非 10 fps。"),
        attribution="nuScenes mini 两段留出场景 0103 / 0916（非商业研究）；V18 双解码与投影融合实验，V15 教师与 V16 权重同屏。",
        why_selected="V18 的核心是双解码+投影融合；output/v18/mini.mp4 是 report 的默认片（60 个时刻，覆盖两条路线及 0916 典型失败段），比 japan 的 20 时刻更完整。",
        evidence_refs=["reports/src/update18.py（下拉默认选中 mini）", "output/v18/index.html", "docs/versions/V17-V18.md",
                       "reports/src/history.md（V17–V18）"],
    ),
    dict(
        version="V19", id="v19",
        title="V19 · PSR 一步蒸馏与按可见度调节细节（合辑）",
        source_video="output/v19/compare.mp4",
        secondary_sources=["output/v19/preview.jpg", "rvr/media/film19.py", "rvr/media/film_official18.py",
                           "docs/versions/V19.md", "reports/src/trial19.py"],
        poster_time_s=3.6, is_comparison=True, provenance_status="historic_existing",
        fps_note="原片与成品均为 5 fps（150 帧 / 30 秒慢放），非 10 fps。",
        description=(
            "30 秒合辑分两段：前 8 秒为留出路线真实历史下的离线 20 帧窗口（5 fps 慢放），2×2 为前摄实拍、官方两步+源参考、直接一步、V19 同条件 PSR 一步；"
            "后 22 秒为官方组件两步、单解码融合、V18 双解码融合、V19 按可见度调节细节的同场景对照。看 PSR 是否把续窗去噪从 2 次推向 1 次，"
            "以及可见度加权对实拍感知与动态区的取舍。局限：PSR 只在冻结特征上训练线性输出层增量，未训练整网、未测部署速度，与因果学生适配器不兼容；"
            "可见度加权是可选后处理，动态区 MAE 略升、跟车与官方感知距离均增大；部分站点曾用于选型，非全新盲测；原片 5 fps 非 10 fps。"),
        attribution="Turing Motors 日本留出前摄（3525 / 18277）及本机日本站点；官方组件与本地 V18/V19 回放；仅研究。",
        why_selected="V19 的主要新增是 PSR 与可见度加权；compare.mp4 是 output/v19 唯一成片，涵盖两者，开头 PSR 段有实拍参照。",
        evidence_refs=["rvr/media/film19.py（PSR 段 CUTS[5:7] 与可见度段）", "docs/versions/V19.md", "reports/src/trial19.py",
                       "output/v19/preview.jpg"],
    ),
    dict(
        version="V20", id="v20",
        title="V20 · 两窗连续生成：从首帧开始的一步 PSR 与两步+源参考对照",
        source_video="output/v20/closed.mp4",
        secondary_sources=["output/v20/compare.mp4", "output/v20/psr.mp4", "output/v20/jp1341-closed.png",
                           "rvr/media/film20.py", "docs/versions/V20.md", "reports/src/history.md（V20）"],
        poster_time_s=4.0, is_comparison=True, provenance_status="historic_existing",
        fps_note="原片与成品均为 5 fps（111 帧 / 22.2 秒慢放），非 10 fps。",
        description=(
            "22.2 秒、5 fps 慢放，3 个站点依次为品川 1341、留出 3525 白天、18277 夜间；每段 2×2：左上为基线（品川为 V15 两步无参考，另两段为留出实拍）、"
            "右上“两步 + 源参考”、左下“直接一步 + 源参考”、右下“PSR 一步 + 源参考”。看从噪声开始连跑两窗时，PSR 一步能否保住车道结构与右侧旁车，"
            "同时留意白车缩小、发紫拖影、轮廓融化。局限：无跟车真值；品川为训练路线，另两段曾多轮选型；两窗连续仅 37 帧，未验证 60 秒滚动；"
            "原片 5 fps 非 10 fps，慢放会改变时间观感。"),
        attribution="Turing Motors 日本行程（品川 1341、3525、18277）；V20 PSR 输出层增量与 V15 官方组件/本地回放；仅研究。",
        why_selected=(
            "V20 的核心是从首帧开始连续两窗使用同一 PSR 输出头；closed.mp4 是这条主线的完整片（3 站点 × 4 种配置），"
            "直接呈现首窗/续窗的实际部署形态，也是 history.md 中 V20 的首个播放链接。"),
        evidence_refs=["rvr/media/film20.py（closed 四臂标签）", "docs/versions/V20.md", "reports/11-official.html#watch-v20-closed",
                       "reports/src/history.md（V20）"],
    ),
    dict(
        version="V21", id="v21",
        title="V21 · 分窗输出头对照：V15、V20、V21 一步与两步续窗",
        source_video="output/v21/quality.mp4",
        secondary_sources=["output/v21/official.mp4", "output/v21/mixed.mp4", "output/v21/history.mp4",
                           "output/v21/jp1341-quality.png", "rvr/media/film21.py", "docs/versions/V21.md",
                           "reports/src/progress21.py"],
        poster_time_s=4.0, is_comparison=True, provenance_status="historic_existing",
        fps_note="原片与成品均为 5 fps（111 帧 / 22.2 秒慢放），非 10 fps。",
        description=(
            "22.2 秒、5 fps 慢放，依次为品川、留出 3525、留出 18277；四格：左上 V15 两步+两步（加参考）、右上 V20 一步+一步、"
            "左下 V21 一步+一步（自生成历史训练）、右下 V21 两步+一步（教师历史训练）。重点看品川第 18–24 帧（约 3.4–4.6 秒）"
            "右侧白车的车顶横纹、车门与车窗轮廓，比较只把第二窗加回两步 vs 全部一步。局限：三条行程包含训练路线；"
            "全一步平均差仅从 16.06 降到 15.46、边缘 F1 几乎不变、首窗误差略升；无真实车外跟车真值；两窗 37 帧，未验证 60 秒滚动；原片 5 fps 非 10 fps。"),
        attribution="Turing Motors 日本行程（品川 / 3525 / 18277）；V21 三个输出层增量（首窗 / 教师历史续窗 / 学生历史续窗）冻结主干训练、完整 Wan；仅研究。",
        why_selected=(
            "V21 的核心结论是分窗训练与第二窗多一次去噪；quality.mp4 同屏 V15 基线、V20 与 V21 一步/两步续窗四臂，"
            "画面逐帧标注首窗/续窗，可直接核对 3.4–4.6 秒白车；也是 history.md 的总结入口之一。"),
        evidence_refs=["rvr/media/film21.py（quality 四臂标签）", "docs/versions/V21.md", "reports/src/history.md（V21）",
                       "output/v21/jp1341-quality.png（第 21 帧）"],
    ),
]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def run(cmd, text=True, **kw):
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text, **kw)


def run_ffmpeg(cmd, **kw):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
    except OSError as exc:
        raise RuntimeError(f"Could not start ffmpeg: {exc}") from exc
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace") if isinstance(p.stderr, (bytes, bytearray)) else p.stderr
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(map(str, cmd))}\n{err[-3000:]}")
    return p


def rational_float(value):
    if value is None:
        return None
    try:
        return round(float(Fraction(str(value))), 4)
    except Exception:
        try:
            return round(float(value), 4)
        except Exception:
            return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe(path: Path, count_frames: bool = False) -> dict:
    cmd = [FFPROBE, "-v", "error", "-select_streams", "v:0"]
    if count_frames:
        cmd.append("-count_frames")
    cmd += ["-show_entries",
            "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,duration,time_base:format=duration,size,nb_streams",
            "-of", "json", str(path)]
    j = json.loads(run(cmd).stdout)
    if not j.get("streams"):
        raise RuntimeError(f"No video stream in {path}")
    s = j["streams"][0]
    f = j.get("format", {})
    frames = s.get("nb_frames") or s.get("nb_read_frames")
    try:
        frames = int(frames) if frames is not None else None
    except Exception:
        frames = None
    dur = s.get("duration") or f.get("duration")
    return {
        "codec": s.get("codec_name"),
        "profile": s.get("profile"),
        "width": int(s["width"]),
        "height": int(s["height"]),
        "pix_fmt": s.get("pix_fmt"),
        "r_frame_rate": s.get("r_frame_rate"),
        "avg_frame_rate": s.get("avg_frame_rate"),
        "fps": rational_float(s.get("avg_frame_rate")),
        "r_fps": rational_float(s.get("r_frame_rate")),
        "frames": frames,
        "duration_s": round(float(dur), 3) if dur is not None else None,
        "bytes": int(f.get("size") or path.stat().st_size),
        "nb_streams": f.get("nb_streams"),
    }


def read_exact_frames(path: Path) -> int:
    j = json.loads(run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)]).stdout)
    return int(j["streams"][0]["nb_read_frames"])


def target_size(w: int, h: int, limit: int = MAX_SIDE) -> tuple[int, int]:
    if max(w, h) <= limit:
        return w, h
    s = limit / max(w, h)
    if w >= h:
        tw = limit
        th = int(round(h * s / 2)) * 2
    else:
        th = limit
        tw = int(round(w * s / 2)) * 2
    return max(2, tw), max(2, th)


def faststart_ok(path: Path) -> bool:
    data = path.read_bytes()
    a, b = data.find(b"moov"), data.find(b"mdat")
    return a >= 0 and b >= 0 and a < b


def x264_args() -> list[str]:
    return ["-an", "-sn", "-dn", "-map_metadata", "-1", "-c:v", "libx264", "-preset", PRESET,
            "-crf", str(CRF), "-pix_fmt", "yuv420p", "-profile:v", X264_PROFILE,
            "-movflags", "+faststart", "-g", "50"]


def encode_mp4(src: Path, dst: Path, tw: int, th: int, src_meta: dict, vfr: bool) -> None:
    tmp = dst.with_name(dst.stem + ".part.mp4")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0"]
    if (tw, th) != (src_meta["width"], src_meta["height"]):
        cmd += ["-vf", f"scale={tw}:{th}:flags=lanczos"]
    cmd += x264_args() + ["-fps_mode", "passthrough"]
    if vfr:
        cmd += ["-enc_time_base", "1:1000"]
    cmd += [str(tmp)]
    run_ffmpeg(cmd)
    tmp.replace(dst)


def encode_npy_stack(src: Path, dst: Path, fps: float) -> dict:
    """Encode a saved (T,H,W,3) uint8 RGB frame array from V11 evaluation."""
    import numpy as np
    arr = np.load(src, mmap_mode="r")
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Unexpected frame array {src}: shape={arr.shape} dtype={arr.dtype}")
    n, h, w, _ = arr.shape
    tw, th = target_size(w, h)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-map", "0:v:0"]
    if (tw, th) != (w, h):
        cmd += ["-vf", f"scale={tw}:{th}:flags=lanczos"]
    cmd += x264_args() + [str(tmp)]
    run_ffmpeg(cmd, input=np.ascontiguousarray(arr).tobytes())
    tmp.replace(dst)
    return {"kind": "npy_frame_stack", "shape": [int(x) for x in arr.shape], "dtype": "uint8",
            "width": w, "height": h, "frames": n, "fps": float(fps), "duration_s": round(n / fps, 3),
            "bytes": src.stat().st_size, "codec": "raw RGB uint8 (numpy .npy)"}


def extract_shot(clip: Path, t: float, dst: Path) -> None:
    tmp = dst.with_name(dst.stem + ".part.jpg")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(clip),
           "-frames:v", "1", "-q:v", "2", "-update", "1", str(tmp)]
    run_ffmpeg(cmd)
    if not tmp.exists() or tmp.stat().st_size < 1000:
        raise RuntimeError(f"Poster extraction produced no usable frame: {dst}")
    tmp.replace(dst)


def image_stats(path: Path) -> dict:
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype("float32")
    luma = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    return {
        "width": im.width, "height": im.height,
        "mean_luma": round(float(luma.mean()), 3),
        "std_luma": round(float(luma.std()), 3),
        "min_luma": round(float(luma.min()), 2),
        "max_luma": round(float(luma.max()), 2),
        "dark_fraction": round(float((luma < 8).mean()), 4),
        "bytes": path.stat().st_size,
    }


def sample_motion(clip: Path, duration: float, tmpdir: Path) -> dict:
    """Decode three frames from the delivered clip and compare them (anti-frozen check)."""
    import numpy as np
    from PIL import Image
    vals = []
    for k, frac in enumerate((0.1, 0.5, 0.9)):
        t = min(max(duration * frac, 0.0), max(duration - 0.04, 0.0))
        p = tmpdir / f"motion_{clip.stem}_{k}.png"
        p2 = tmpdir / f"motion_{clip.stem}_{k}_l.png"
        run_ffmpeg([FFMPEG, "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(clip), "-frames:v", "1",
                    "-vf", "scale=160:-2", "-update", "1", str(p)])
        im = Image.open(p).convert("L")
        vals.append(np.asarray(im).astype("float32"))
    diffs = [round(float(np.abs(vals[i + 1] - vals[i]).mean()), 3) for i in range(2)]
    return {"sample_fractions": [0.1, 0.5, 0.9], "mean_abs_diff_adjacent_samples": diffs,
            "max_sample_diff": max(diffs)}


# ---------------------------------------------------------------------------
# Embedded media audit
# ---------------------------------------------------------------------------
def scan_embedded_reports() -> dict:
    report_files = sorted((ROOT / "reports").rglob("*.html"))
    report_files = [p for p in report_files if "atlas_media" not in p.parts]
    per_report = []
    videos = []
    image_payloads = 0
    video_re = re.compile(r'<video\b[^>]*?\bsrc="data:video/([a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=]+)"[^>]*>', re.I)
    img_re = re.compile(r'data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+')
    cap_re = re.compile(r'<figcaption[^>]*>(.*?)</figcaption>', re.I | re.S)
    for rp in report_files:
        raw = rp.read_bytes()
        s = raw.decode("utf-8", "replace")
        vid_matches = list(video_re.finditer(s))
        img_matches = img_re.findall(s)
        image_payloads += len(img_matches)
        vinfo = []
        for m in vid_matches:
            b64 = re.sub(r"\s+", "", m.group(2))
            try:
                blob = base64.b64decode(b64, validate=False)
                blob_ok = len(blob) > 100 and blob[4:8] == b"ftyp"
            except Exception:
                blob, blob_ok = b"", False
            cap_m = cap_re.search(s, m.end())
            caption = re.sub(r"<[^>]+>", " ", cap_m.group(1)) if cap_m else ""
            caption = re.sub(r"\s+", " ", caption).strip()
            vm = re.search(r"V(\d+(?:\.\d+)?)", caption)
            version = ("V" + vm.group(1).split(".")[0]) if vm else None
            rec = {
                "report": rel(rp), "selector": f'{rel(rp)}\\u003cvideo src="data:video/{m.group(1)};base64,..."\\u003e',
                "base64_chars": len(b64), "payload_bytes": len(blob), "payload_is_mp4": bool(blob_ok),
                "payload_sha256": hashlib.sha256(blob).hexdigest() if blob else None,
                "caption": caption[:260], "caption_version": version,
            }
            videos.append(rec)
            vinfo.append(rec)
        per_report.append({"report": rel(rp), "bytes": len(raw), "embedded_videos": len(vid_matches),
                           "embedded_image_payloads": len(img_matches),
                           "video_payload_bytes": sum(v["payload_bytes"] for v in vinfo)})
    # Which examples/ files are the originals of the 02-progress embedded copies?
    example_files = sorted(p for p in (ROOT / "examples").glob("*.mp4"))
    by_caption_version = {}
    for v in videos:
        k = v["caption_version"] or "unlabelled"
        by_caption_version[k] = by_caption_version.get(k, 0) + 1
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reports_scanned": [rel(p) for p in report_files],
        "totals": {"embedded_videos": len(videos), "embedded_image_payloads": image_payloads,
                   "embedded_video_payload_bytes": sum(v["payload_bytes"] for v in videos)},
        "embedded_videos_by_caption_version": by_caption_version,
        "examples_mp4_count": len(example_files),
        "examples_mp4": [rel(p) for p in example_files],
        "videos": videos,
        "per_report": per_report,
        "interpretation": (
            "Only reports/02-progress.html (12 clips) and reports/archive/01-realtime.html (2 V6 clips) "
            "contain actual embedded video payloads; the 12 in 02-progress match the 12 examples/*.mp4 "
            "public V3-V8 samples by caption. No embedded video for V1, V2 or V9-V21 was found in reports/."),
    }


# ---------------------------------------------------------------------------
# Build one version entry
# ---------------------------------------------------------------------------
def fps_is_variable(meta: dict) -> bool:
    if meta.get("r_fps") is None or meta.get("fps") is None:
        return False
    return abs(meta["r_fps"] - meta["fps"]) > 0.05


def build_entry(sel: dict, args, state: dict) -> tuple[dict, dict]:
    version, vid = sel["version"], sel["id"]
    src = ROOT / sel["source_video"]
    clip = CLIPS / f"{vid}.mp4"
    shot = SHOTS / f"{vid}.jpg"
    is_npy = sel.get("source_video_kind", "mp4") == "npy_frame_stack"
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": str(detail)})
        return bool(ok)

    if not src.exists():
        return ({
            "version": version, "id": vid, "title": sel["title"],
            "source_video": sel["source_video"], "delivered_video": None, "delivered_shot": None,
            "provenance_status": "missing", "status": "missing",
            "available_closest_evidence": sel.get("closest_evidence", []),
            "is_comparison": sel["is_comparison"], "description": sel["description"],
            "attribution": sel["attribution"], "why_selected": sel["why_selected"],
        }, {"checks": checks})

    # --- original metadata -------------------------------------------------
    if is_npy:
        import numpy as np
        arr = np.load(src, mmap_mode="r")
        n, h, w, c = arr.shape
        orig = {"kind": "npy_frame_stack", "shape": [int(x) for x in arr.shape], "dtype": str(arr.dtype),
                "width": int(w), "height": int(h), "frames": int(n), "fps": 10.0, "r_fps": 10.0,
                "duration_s": round(n / 10.0, 3), "bytes": src.stat().st_size, "codec": "raw RGB uint8 (.npy)"}
        add("v11_npy_shape", (tuple(arr.shape) == (57, 192, 320, 3) and arr.dtype == np.uint8),
            f"shape={arr.shape} dtype={arr.dtype}")
        if sel.get("baseline_video"):
            pass
        vfr = False
        tw, th = target_size(w, h)
    else:
        orig = ffprobe(src)
        orig["kind"] = "mp4"
        vfr = fps_is_variable(orig)
        tw, th = target_size(orig["width"], orig["height"])
    src_sha = sha256_file(src)
    sig = hashlib.sha256("|".join([ENCODE_REVISION, src_sha, f"{tw}x{th}", str(sel["poster_time_s"])]).encode()).hexdigest()
    rebuild = bool(args.force) or not (clip.exists() and shot.exists() and state.get(vid, {}).get("sig") == sig)
    if args.verify_only:
        rebuild = False
        if not (clip.exists() and shot.exists()):
            raise RuntimeError(f"--verify-only: missing deliverables for {version}: {clip} / {shot}")

    # --- build --------------------------------------------------------------
    if rebuild:
        t0 = time.time()
        if is_npy:
            encode_npy_stack(src, clip, fps=10.0)
        else:
            encode_mp4(src, clip, tw, th, orig, vfr=vfr)
        extract_shot(clip, sel["poster_time_s"], shot)
        state[vid] = {"sig": sig, "encoded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "encode_seconds": round(time.time() - t0, 2)}
        print(f"[built] {version}: {sel['source_video']} -> {rel(clip)} + {rel(shot)} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"[reuse] {version}: {rel(clip)} + {rel(shot)}", flush=True)

    # --- verify -------------------------------------------------------------
    delivered = ffprobe(clip)
    decoded_frames = read_exact_frames(clip)
    delivered["decoded_frames"] = decoded_frames
    if not is_npy and orig.get("duration_s") is not None and delivered.get("duration_s") is not None:
        dur_delta = round(abs(delivered["duration_s"] - orig["duration_s"]), 3)
    else:
        dur_delta = round(abs((delivered.get("duration_s") or 0) - orig["duration_s"]), 3)
    fs = faststart_ok(clip)
    shot_stats = image_stats(shot)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        motion = sample_motion(clip, delivered["duration_s"], Path(td))
    decode_proc = subprocess.run([FFMPEG, "-v", "error", "-xerror", "-i", str(clip), "-f", "null", "-"],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    full_decode_ok = decode_proc.returncode == 0

    add("delivered_exists", clip.exists() and shot.exists())
    add("codec_h264", delivered["codec"] == "h264", delivered["codec"])
    add("pix_fmt_yuv420p", delivered["pix_fmt"] == "yuv420p", delivered["pix_fmt"])
    add("resolution_even_nonempty", delivered["width"] > 0 and delivered["height"] > 0 and
        delivered["width"] % 2 == 0 and delivered["height"] % 2 == 0, f"{delivered['width']}x{delivered['height']}")
    add("longest_side_le_960", max(delivered["width"], delivered["height"]) <= MAX_SIDE,
        max(delivered["width"], delivered["height"]))
    add("resolution_as_planned", (delivered["width"], delivered["height"]) == (tw, th), f"planned {tw}x{th}")
    add("duration_nonempty", (delivered.get("duration_s") or 0) > 0, delivered.get("duration_s"))
    add("duration_matches_source", dur_delta <= 0.15, f"delta={dur_delta}s")
    exp_frames = orig.get("frames")
    add("frame_count_matches_source", exp_frames is None or decoded_frames == int(exp_frames),
        f"source={exp_frames} decoded={decoded_frames}")
    add("full_decode_no_error", full_decode_ok, decode_proc.stderr.decode("utf-8", "replace")[-300:])
    add("faststart_moov_before_mdat", fs)
    add("shot_matches_delivered_resolution",
        (shot_stats["width"], shot_stats["height"]) == (delivered["width"], delivered["height"]),
        f"{shot_stats['width']}x{shot_stats['height']}")
    add("shot_not_black", shot_stats["mean_luma"] >= 12 and shot_stats["std_luma"] >= 6 and
        shot_stats["dark_fraction"] <= 0.9,
        f"mean={shot_stats['mean_luma']} std={shot_stats['std_luma']} dark={shot_stats['dark_fraction']}")
    add("has_motion_between_samples", motion["max_sample_diff"] > 0.05,
        f"diffs={motion['mean_abs_diff_adjacent_samples']}")
    add("poster_time_inside_clip", 0 < sel["poster_time_s"] < (delivered.get("duration_s") or 0),
        f"poster={sel['poster_time_s']} dur={delivered.get('duration_s')}")

    fps_note = sel.get("fps_note", "")
    item = {
        "version": version,
        "id": vid,
        "title": sel["title"],
        "source_video": sel["source_video"],
        "source_video_kind": sel.get("source_video_kind", "mp4"),
        "secondary_sources": sel.get("secondary_sources", []),
        "delivered_video": rel(clip),
        "delivered_shot": rel(shot),
        "poster_time_s": sel["poster_time_s"],
        "duration_s": delivered["duration_s"],
        "resolution": f"{delivered['width']}x{delivered['height']}",
        "fps_orig_or_delivered": delivered["fps"],
        "has_fps_notes": bool(fps_note.strip()),
        "fps_note": fps_note,
        "is_comparison": bool(sel["is_comparison"]),
        "description": sel["description"],
        "provenance_status": sel["provenance_status"],
        "attribution": sel["attribution"],
        "why_selected": sel["why_selected"],
        "status": "available",
        "original": {k: orig.get(k) for k in ("kind", "codec", "width", "height", "fps", "r_frame_rate",
                                               "avg_frame_rate", "frames", "duration_s", "bytes", "pix_fmt", "shape", "dtype") if k in orig},
        "delivered": {**{k: delivered.get(k) for k in ("codec", "profile", "width", "height", "pix_fmt", "fps",
                                                        "r_frame_rate", "avg_frame_rate", "frames", "decoded_frames",
                                                        "duration_s", "bytes")}, "faststart": fs},
        "shot_check": shot_stats,
        "motion_check": motion,
        "evidence_refs": sel.get("evidence_refs", []),
        "qa_passed": all(c["passed"] for c in checks),
    }
    if "shared_source_with" in sel:
        item["shared_source_with"] = sel["shared_source_with"]
    if sel["provenance_status"] == "derived_web_copy":
        item["derivation_note"] = (
            "Delivered clip is an H.264 transcode of the saved historic V11 enhanced frames "
            "(output/v11/local-v11.npy, uint8 RGB 57x192x320x3, 10 fps). No video file for this "
            "V11 result existed; output/v11/raw/local.mp4 is the unenhanced V10 baseline and was not used.")
    fail = [c for c in checks if not c["passed"]]
    if fail:
        raise RuntimeError(f"QA failed for {version}: {fail}")
    return item, {"checks": checks, "encode": {"crf": CRF, "preset": PRESET, "max_side": MAX_SIDE,
                                               "x264_profile": X264_PROFILE, "fps_mode": "passthrough",
                                               "faststart": True, "audio": False}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-encode every clip even if cached")
    ap.add_argument("--verify-only", action="store_true", help="do not encode, only probe/verify existing outputs")
    args = ap.parse_args()
    for d in (OUT, CLIPS, SHOTS, AUDIT):
        d.mkdir(parents=True, exist_ok=True)
    state_path = AUDIT / "build_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    if len(SELECTIONS) != 21 or [s["id"] for s in SELECTIONS] != [f"v{i:02d}" for i in range(1, 22)]:
        raise RuntimeError("Curated selections must cover v01..v21 exactly once")
    if [s["version"] for s in SELECTIONS] != [f"V{i}" for i in range(1, 22)]:
        raise RuntimeError("Curated selections must cover V1..V21 in order")

    print("Scanning embedded media in reports/*.html ...", flush=True)
    embedded = scan_embedded_reports()
    (AUDIT / "embedded_scan.json").write_text(json.dumps(embedded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Embedded videos:", embedded["totals"]["embedded_videos"], "image payloads:",
          embedded["totals"]["embedded_image_payloads"], flush=True)

    items, qa_items = [], {}
    for sel in SELECTIONS:
        item, qa = build_entry(sel, args, state)
        items.append(item)
        qa_items[sel["id"]] = qa
        # persist cache state after each clip so interruption is resumable
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # Cross-item checks -----------------------------------------------------
    missing = [it["version"] for it in items if it.get("status") == "missing" or it.get("provenance_status") == "missing"]
    ids = [it["id"] for it in items]
    assert ids == [f"v{i:02d}" for i in range(1, 22)]
    assert [it["version"] for it in items] == [f"V{i}" for i in range(1, 22)]
    # every delivered path exists and lives inside reports/atlas_media
    for it in items:
        if it.get("status") == "missing":
            continue
        for k in ("delivered_video", "delivered_shot"):
            p = ROOT / it[k]
            assert p.exists(), f"{it['version']} missing {it[k]}"
            assert (OUT / "clips" in p.parents) or (OUT / "shots" in p.parents)
        assert it["source_video"] and (ROOT / it["source_video"]).exists()
        assert it["provenance_status"] in {"historic_existing", "embedded_extracted", "derived_web_copy", "missing"}
        assert isinstance(it["is_comparison"], bool) and isinstance(it["has_fps_notes"], bool)
        for req in ("version", "title", "source_video", "delivered_video", "delivered_shot", "poster_time_s",
                    "duration_s", "resolution", "fps_orig_or_delivered", "has_fps_notes", "is_comparison",
                    "description", "provenance_status", "attribution", "why_selected"):
            assert req in it, f"{it['version']} missing field {req}"

    # totals ----------------------------------------------------------------
    clip_bytes = sum((ROOT / it["delivered_video"]).stat().st_size for it in items if it.get("delivered_video"))
    shot_bytes = sum((ROOT / it["delivered_shot"]).stat().st_size for it in items if it.get("delivered_shot"))
    scan_bytes = (AUDIT / "embedded_scan.json").stat().st_size
    counts = {"total": len(items), "available": sum(it.get("status") == "available" for it in items),
              "missing": len(missing)}
    for key in ("historic_existing", "embedded_extracted", "derived_web_copy"):
        counts[key] = sum(it["provenance_status"] == key for it in items)
    manifest = {
        "schema": "drive-render-atlas-media/1",
        "generated_by": "reports/src/collect_atlas_media.py",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "paths_relative_to": "repository root",
        "format": "mp4",
        "encoding": {"video_codec": "libx264", "profile": X264_PROFILE, "pix_fmt": "yuv420p", "crf": CRF,
                     "preset": PRESET, "max_side_px": MAX_SIDE, "upscale": False, "faststart": True,
                     "audio": None, "fps_and_duration": "preserved (passthrough timestamps; VFR kept for V14)",
                     "shot_format": "JPEG q=2, one frame extracted from delivered clip at poster_time_s"},
        "provenance_status_values": {
            "historic_existing": "existing historic artifact in examples/ or output/ (delivered clip is a web transcode)",
            "embedded_extracted": "source recovered by decoding a data URI embedded in a report HTML (unused: no selected source needed this)",
            "derived_web_copy": "delivered clip derived from a saved historic frame artifact rather than an existing video (V11 only)",
            "missing": "no attributable historic video; available_closest_evidence would list the nearest honest evidence",
        },
        "summary": {
            "versions": [it["version"] for it in items],
            "counts": counts,
            "missing_versions": missing,
            "comparison_clips": sum(it["is_comparison"] for it in items),
            "fps_note_clips": sum(it["has_fps_notes"] for it in items),
            "bytes": {"clips": clip_bytes, "shots": shot_bytes, "embedded_scan": scan_bytes,
                      "delivered_total": clip_bytes + shot_bytes},
            "qa_all_passed": all(it["qa_passed"] for it in items),
            "embedded_audit": {
                "reports_scanned": len(embedded["reports_scanned"]),
                "embedded_videos": embedded["totals"]["embedded_videos"],
                "embedded_image_payloads": embedded["totals"]["embedded_image_payloads"],
                "by_caption_version": embedded["embedded_videos_by_caption_version"],
                "file": "reports/atlas_media/audit/embedded_scan.json",
            },
            "attribution_note": (
                "Public Tesla FSD Drive 5 min clips (cfahlgren1, CC BY 4.0) appear in V2-V8, V10 and V13; "
                "nuScenes mini (non-commercial research) in V9 and V18; Turing Motors Japan Open Driving Dataset "
                "Sample in V12, V15, V16 and V19-V21; private local drives in V11, V14 and V17 only for local "
                "research. See per-item attribution. The atlas is for offline research evidence only, not for "
                "driving decisions."),
            "caveats": [
                "V11: no previously encoded V11 video existed; clips/v11.mp4 is H.264-encoded from the saved V11 enhanced frames output/v11/local-v11.npy (marked derived_web_copy).",
                "V17: no V17-only encoded video exists; clips/v17.mp4 is the shared four-panel V17/V18 replay output/v18/replay.mp4 from the V18 report (marked is_comparison and shared_source_with V18).",
                "V1/V2 have no embedded copies in reports/; their evidence are real local output files from the V1/V2 period (see original JSONs / V2 notes and per-item evidence_refs).",
                "FPS is not uniformly 10 fps: V1=5, V2=30 (interpolated display), V14=VFR~2.43, V16=2.5, V18=2.5, V19/V20/V21=5; see fps_note and has_fps_notes.",
                "No official stand-alone baseline was added as a separate clip; an official two-step panel appears in V15 quality.mp4, and output/v21/official.mp4 or output/compare18/official-v18.mp4 can be used if a separate baseline is wanted.",
            ],
        },
        "versions": items,
    }

    verification = {
        "schema": "drive-render-atlas-media-verification/1",
        "generated_at": manifest["generated_at"],
        "generator": "reports/src/collect_atlas_media.py",
        "encode_revision": ENCODE_REVISION,
        "checks": qa_items,
        "all_passed": all(it["qa_passed"] for it in items),
        "encoding": {"crf": CRF, "preset": PRESET, "max_side": MAX_SIDE, "x264_profile": X264_PROFILE,
                     "fps_mode": "passthrough", "faststart": True, "audio": False},
    }
    (AUDIT / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    man_bytes = (OUT / "manifest.json").stat().st_size
    print("\n=== DONE ===")
    print("versions:", len(items), "| available:", counts["available"], "| missing:", missing)
    print("provenance:", {k: counts[k] for k in ("historic_existing", "embedded_extracted", "derived_web_copy")})
    print(f"clips: {clip_bytes/1e6:.2f} MB | shots: {shot_bytes/1e6:.2f} MB | manifest: {man_bytes/1e3:.1f} KB")
    print("all QA passed:", manifest["summary"]["qa_all_passed"])
    for it in items:
        print(f"  {it['version']:>3} {it['id']} {it['delivered_video']} | {it['source_video']} | "
              f"{it['resolution']} {it['duration_s']}s {it['fps_orig_or_delivered']}fps | {it['provenance_status']}")
    return 0 if manifest["summary"]["qa_all_passed"] and not missing else 2


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
