#!/usr/bin/env python3
r"""Build reports/13-paper-code.html — a source-grounded close reading of DriveRender.

The report separates three evidence layers: the paper in F:\AgenticRobot\driverender_github,
the official released code at commit 1179cbd, and our own F:\AgenticRobot\DriveRender
experiments V1–V22. It is a static, offline document; diagrams are external local SVGs.
"""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/13-paper-code.html"
SRC = ROOT / "reports/src"
SVG = ROOT / "reports/paper_code/svg"


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def anchors(*items) -> str:
    kinds = {"paper": "", "code": " code", "verify": " verify", "gap": " gap"}
    out = []
    for item in items:
        kind = "paper"
        if isinstance(item, tuple):
            kind, label, cite = item
        else:
            label = cite = item
        out.append(
            f'<a class="anchor{kinds[kind]}" href="#sources" data-cite="{esc(cite)}">{esc(label)}</a>'
        )
    return '<div class="anchors">' + "".join(out) + "</div>"


def figure(slug, title, desc, anchor_html="", dark=False):
    path = SVG / f"{slug}.svg"
    if path.exists():
        root = ET.parse(path).getroot()
        vb = root.attrib.get("viewBox", "0 0 1280 720").split()
        ratio = f"{vb[2]} / {vb[3]}" if len(vb) == 4 else "16 / 9"
        obj = (
            f'<object data="paper_code/svg/{slug}.svg" type="image/svg+xml" style="aspect-ratio:{ratio}" '
            f'aria-label="{esc(title)}"><p>无法加载动态图，请<a href="paper_code/svg/{slug}.svg">直接打开 {esc(slug)}.svg</a>。</p></object>'
        )
    else:
        obj = (
            '<div style="padding:28px;color:#ffd0b2;font:13px/1.8 var(--mono)">'
            f"DIAGRAM PENDING · reports/paper_code/svg/{slug}.svg</div>"
        )
    return f"""
    <figure class="diagram{' night' if dark else ''}" id="fig-{slug}">
      {obj}
      <figcaption class="diagram-meta"><div><h3>{esc(title)}</h3><p>{esc(desc)}</p>{anchor_html}</div><a href="paper_code/svg/{slug}.svg" target="_blank" rel="noopener">打开 SVG ↗</a></figcaption>
    </figure>"""


def eq(tag, source, formula, note):
    return f"""
    <div class="eq"><div class="eq-top"><b>{tag}</b><span>{source}</span></div>
      <div class="eq-formula">{formula}</div><small>{note}</small></div>"""


def section_head(index, kicker, title, dek):
    return f"""
    <header class="chapter-head">
      <div class="chapter-index">{index}</div>
      <div><div class="pc-kicker">{kicker}</div><h2>{title}</h2></div>
      <p class="dek">{dek}</p>
    </header>"""


def build_body():
    diagrams = {
        "01-reading-map": figure(
            "01-reading-map",
            "FIG 01 · 四份材料、三种证据、一条问题链",
            "论文、官方仓库、本团队自研工程与它们各自能回答的问题；先分清“作者声称”“开源代码可执行”“我们实测过”再开始精读。",
            anchors(("paper", "论文 v3", "paper.txt (arXiv:2611.40556v3)"), ("code", "官方 1179cbd", "git:1179cbdd0229e3dc89946d66f1fa25508086a627"), ("verify", "自研 V1–V22", "F:/AgenticRobot/DriveRender")),
        ),
        "02-pipeline-overview": figure(
            "02-pipeline-overview",
            "FIG 02 · 从行车录像到新轨迹视频：推理主线与训练三阶段",
            "上半是发布代码可运行的几何锚定自回归渲染；下半是论文 Sec.3.3–3.4 的三阶段蒸馏。两者不是同一件可执行的东西。",
            anchors(("paper", "Fig.2 / Sec.3", "paper.txt:L253-L272, L400-L468"), ("code", "prepare.py + rollout.py", "realityview/prepare.py; driverender/rollout.py")),
        ),
        "03-geometry-cameras": figure(
            "03-geometry-cameras",
            "FIG 03 · 坐标、相机与点云：虚拟跟车机位的几何账本",
            "多相机深度反投影到共享世界系，再变换到目标相机；follow 的 7.6 m / 6.1 m / 27° / f=488 px 是代码常数，orbit 按 Slerp 与余弦缓动绕行。",
            anchors(("paper", "Eq.1–2 / Sec.3.1–3.2", "paper.txt:L238-L275, L281-L371"), ("code", "render.py + trajectory.py", "realityview/render.py:L46-L61; realityview/trajectory.py:L18-L53")),
        ),
        "04-coverage-warping": figure(
            "04-coverage-warping",
            "FIG 04 · Coverage-aware warping：当前帧先占位，其他帧只补经过筛选的洞",
            "Eq.2 不是“把多帧点云混在一起”。代码先由当前帧产生有效掩码，冻结大洞的资格，再让历史静态点按来源依次补空白；物体只在当前帧为动态。",
            anchors(("paper", "Eq.2 / Fig.3", "paper.txt:L281-L371"), ("code", "render.py project/fill_static", "realityview/render.py:L11-L162; realityview/config.py:L14,L46-L66,L89-L99")),
        ),
        "05-training-data": figure(
            "05-training-data",
            "FIG 05 · 训练数据不是“更多视频”：深度/LiDAR、双重重投影与文本扩充",
            "1595 条原始序列如何变成 78,876 条增强训练序列：8 个横向偏移、两次重投影、前 3 相机互投、Qwen 描述与独立 dropout 条件。",
            anchors(("paper", "Appendix C", "paper.txt:L1286-L1349"), ("code", "官方发布无训练数据构建器", "README.md:L32-L35; grep optimizer/backward returns none")),
        ),
        "06-four-stream-dit": figure(
            "06-four-stream-dit",
            "FIG 06 · 四流 DiT：H / Z / G / R 如何共用一次自注意力",
            "从张量形状到模块：分流的 patch embedding、512 通道几何掩码、文本 cross-attention 与相机逐层加法；最后一步只让目标视频 token 贡献输出。",
            anchors(("paper", "Appendix B.1 Eq.4", "paper.txt:L1120-L1143"), ("code", "latent_encoder.py + wan_video_dit.py", "driverender/models/latent_encoder.py:L28-L84; driverender/models/wan_video_dit.py:L177-L228,L390-L459")),
        ),
        "07-rope-plucker": figure(
            "07-rope-plucker",
            "FIG 07 · RoPE 位置与 Plücker 射线：为什么目标与几何“同格对齐”",
            "目标流和几何流共用 (H+j,u,v)，参考图在 H+L+8+4m；相机按每个 DiT patch 中心生成世界系 Plücker 六维向量并逐块注入。",
            anchors(("paper", "Eq.6–8 / Sec.3.2", "paper.txt:L389-L397, L1170-L1201"), ("code", "get_freqs + camera.py", "driverender/models/wan_video_dit.py:L231-L261,L344-L388; driverender/utils/geometry/camera.py:L6-L22")),
        ),
        "08-autoregressive-window": figure(
            "08-autoregressive-window",
            "FIG 08 · 自回归窗口：17 帧首窗、20 帧续窗与两套 VAE 缓存",
            "首个潜帧 1 帧、其后每个潜帧 4 帧：4Lz−3=17 与 4Lz=20；生成历史只取末 3 潜帧，直接回灌不重新编解码。",
            anchors(("paper", "Eq.5 / Appendix B.1", "paper.txt:L1144-L1169"), ("code", "rollout.py + wan_video_vae.py", "driverender/rollout.py:L16-L29,L124-L227; driverender/models/wan_video_vae.py:L271-L328")),
        ),
        "13-inference-runtime": figure(
            "13-inference-runtime",
            "FIG 13 · 发布代码的真实调用链：推理、缓存、编译/图捕获与流式调度",
            "从 inference.py/README 入口到生成 MP4 的实际函数流；同时标出代码默认启用的工程优化，它们不属于论文公式。",
            anchors(("code", "cli.py / loading.py / rollout.py", "driverender/cli.py:L131-L148; driverender/loading.py:L64-L165; realityview/streaming/pipeline.py:L112-L155"), ("gap", "不是视频实时系统", "README.md:L210-L229; realityview/streaming/reconstruction.py:L79-L121")),
        ),
        "09-joint-guidance": figure(
            "09-joint-guidance",
            "FIG 09 · 训练阶段①：把文本 CFG 与几何 CFG 蒸进一个学生",
            "Eq.3 的三种教师条件（全条件、去文本、去几何）与 v_base 的加权；一次学生前向匹配 guided velocity，训练 800 步、w 文本=2.0、w 几何=1.5。",
            anchors(("paper", "Eq.3 / Appendix B.2 / C", "paper.txt:L407-L422, L1208-L1221, L1350-L1361"), ("gap", "官方发布无训练实现", "grep optimizer/backward: none; README.md:L32-L35")),
        ),
        "10-psr": figure(
            "10-psr",
            "FIG 10 · 训练阶段②：Progressive Step Reduction，32 → 16 → 8 → 4 → 2 → 1",
            "每一步把 2M 步教师压成 M 步学生：同一个 [τ_j, τ_{j+1}] 区间，学生一步要匹配教师两步净位移，目标速度为 Eq.9。",
            anchors(("paper", "PSR / Eq.9", "paper.txt:L423-L433, L1223-L1248"), ("gap", "训练量报告边界", "paper.txt:L1354-L1359 (2→1 未单列)")),
        ),
        "11-rollout-dmd": figure(
            "11-rollout-dmd",
            "FIG 11 · 训练阶段③：Geometry-Anchored Rollout Distillation",
            "不是只对首段加 DMD：从学生自回归 rollout 抽连续 S=3 个窗（15 个潜帧），双向教师与辅助去噪器用 Eq.10 的方向更新学生；跨窗历史 detach。",
            anchors(("paper", "Sec.3.4 / Eq.10 / B.2", "paper.txt:L434-L468, L1249-L1285"), ("gap", "发布仓库无 teacher/aux 训练代码", "driverender/diffusion/flow_match.py 仅推理采样器")),
        ),
        "12-training-recipe": figure(
            "12-training-recipe",
            "FIG 12 · 论文训练配方全表：数据、dropout、学习率、步数与冻结范围",
            "把分散在 Sec.4.1 与 Appendix C 的配置合成一张可核对清单：哪些参数在训练，哪些只在推理。",
            anchors(("paper", "Sec.4.1 / Appendix C", "paper.txt:L471-L479, L1286-L1385"), ("verify", "严格按论文而非发布代码", "README.md:L32-L35")),
        ),
        "14-experiments": figure(
            "14-experiments",
            "FIG 14 · 论文实验地图：质量—效率—长时—消融，哪些结论有条件",
            "Table 2 的 NFE/时延/FID/FVD 权衡，Table 3–5 的长时与消融，以及正文承认的例外；同时标注每个数字的硬件、帧数与 VAE 排除边界。",
            anchors(("paper", "Sec.4 / Appendix D–E", "paper.txt:L469-L774, L1386-L1542"), ("gap", "不是本机实测", "RTX 3060 结果见 reports/12-atlas.html；H20 表只作论文证据")),
        ),
        "15-paper-code-gaps": figure(
            "15-paper-code-gaps",
            "FIG 15 · 论文 ↔ 官方发布代码 ↔ 自研 V1–V22：边界与下一步",
            "绿色是发布代码已验证存在的推理能力，玫红是训练/参考条件/实时性边界；右侧把差距收敛成我们当前应做的事。",
            anchors(("code", "官方 1179cbd", "driverender/models/wan_video_dit.py; realityview/streaming/*"), ("verify", "自研 V1–V22", "docs/atlas/timeline.md; docs/atlas/V22-experiment.md"), ("gap", "当前行动", "docs/official/our-improvement-plan.md")),
        ),
    }

    hero = r"""
    <section class="pc-hero" id="top">
      <div class="paper-wrap grid">
        <div class="pc-hero-copy">
          <div class="pc-kicker">DRIVERENDER · PAPER v3 × RELEASED CODE · DEEP READING</div>
          <h1>把几何写进注意力，<br>把 32 步压成 <em>1–4 步</em></h1>
          <p class="lede">一份从 Eq.1 一路读到 <code>rollout.py</code> 的中文精读：官方论文提出了什么、作者开源的代码真正交付了什么、两者之间还隔着哪些尚未发布的训练步骤，以及我们自己的 DriveRender 工程下一步最该补哪里。</p>
          <p class="scope">OBJECT OF STUDY　官方论文 arXiv:2611.40556v3 · 官方代码 1179cbd · 自研工程 F:\\AgenticRobot\\DriveRender（V1–V22）<br>READING MODE　论文原文 ↔ 官方源码 ↔ 我们做过的实验，三者严格分开举证</p>
          <div class="pc-btnrow"><a class="pc-btn solid" href="#scope">先看阅读边界 ↓</a><a class="pc-btn" href="#plan">直接看对自研工程的结论 ↓</a></div>
        </div>
        <div class="paper-stack" aria-label="四个核心公式与代码事实">
          <div class="proof-slip"><span class="tag">PAPER<br>EQ.2</span><div><div class="formula">G<sub>t</sub> ← M<sub>t</sub> ⊙ G<sub>t</sub> + (1−M<sub>t</sub>) ⊙ W<sub>i→t</sub></div><small>coverage-aware：当前证据先占位，只填尚未覆盖的洞</small></div></div>
          <div class="proof-slip"><span class="tag">PAPER<br>EQ.10</span><div><div class="formula">g<sub>DMD</sub> = (ẽ<sub>φ</sub> − ẽ<sub>ψ</sub>) / mean(|ẑ − ẽ<sub>ψ</sub>|)</div><small>几何锚定的自回归 rollout 蒸馏，只对短窗联合监督</small></div></div>
          <div class="proof-slip code"><span class="tag">CODE<br>WINDOW</span><div><div class="formula">latent_count = ⌈(num_frames + 3) / 4⌉</div><small>rollout.py:16-29 · 5 latent/window → 首窗 17 帧、续窗 20 帧</small></div></div>
          <div class="proof-slip code"><span class="tag">CODE<br>REALITYVIEW</span><div><div class="formula">history_video = None → 无参考图分支</div><small>dataset.py:161-195 · 发布的 RealityView 预览只走几何条件</small></div></div>
        </div>
      </div>
      <div class="pc-ticker"><div class="paper-wrap inner"><span><b>PAPER</b> 10 个编号公式 · 5 张主表 · Appendix A–F</span><span><b>OFFICIAL CODE</b> 推理 / 几何 / 流式编排 / 运行时优化</span><span><b>TRAINING</b> 联合 guidance → PSR → rollout DMD（仓库未发布）</span><span><b>THIS REPORT</b> 15 张动态 SVG · 全部可离线打开</span></div></div>
    </section>
    """

    scope = r"""
    <section class="chapter" id="scope">
      <div class="paper-wrap">
        __SCOPE_HEAD__
        <div class="scope-grid">
          <div class="domain-card paper"><small>PAPER / 纸面主张</small><b>DriveRender v3</b><span>F:\\AgenticRobot\\driverender_github\\DriveRender.pdf，与自研根下的 paper.pdf 字节相同（SHA-256 53A4E6F9…08119）。理论、训练目标、实验表都在这里。</span></div>
          <div class="domain-card code"><small>OFFICIAL CODE / 官方参考</small><b>commit 1179cbd</b><span>F:\\AgenticRobot\\driverender_github\\DriveRender-official。发布的是推理、RealityView 几何/预处理、流式编排和运行时优化；README 明说训练代码待发布。</span></div>
          <div class="domain-card ours"><small>OURS / 我们自己的工程</small><b>F:\\AgenticRobot\\DriveRender</b><span>V1–V21 实验、V22 阴性实验、自己的几何适配、评测、训练小适配器与报告。它不是官方仓库；它的成绩与失败都只属于我们。</span></div>
          <div class="domain-card never"><small>NEVER MIX / 不能混用</small><b>三种数字，三种口径</b><span>论文 H20/121 帧表、官方 3060 适配测量、自研 V21 的 37 帧三轮中位数，场景/分辨率/计时边界均不同，不能拼成同一张排行榜。</span></div>
        </div>
        <div class="tree">
          <div class="treebox"><h4>OFFICIAL REFERENCE · 权威源码位置</h4><pre><i>DriveRender-official/</i>
├─ README.md / inference.py      # 推理入口、权重表、限制
├─ realityview/                  # 数据→相机→预处理的几何层
│  ├─ render.py / prepare.py     # 反投影、warp、Eq.2、车辆合成
│  ├─ vehicle.py / trajectory.py # 网格栅格化、follow/orbit
│  ├─ streaming/                 # Pi3X worker + 投影缓存 + 生成
│  └─ preprocessing/             # Pi3X, GMOS, LiDAR, exposure…
└─ DriveRender/                  # 包根；driverender/ 为模型与推理
   ├─ <b>driverender/</b>rollout.py, dataset.py, loading.py, cli.py
   ├─ <b>driverender/</b>models/wan_video_dit.py, wan_video_vae.py
   ├─ <b>driverender/</b>pipelines/wan_video_driverender.py
   └─ <b>driverender/</b>diffusion/flow_match.py</pre></div>
          <div class="treebox"><h4>OUR PROJECT · 只引用自己的证据</h4><pre><i>F:\\AgenticRobot\\DriveRender/</i>
├─ rvr/official/                 # 我们接作者组件的适配层
├─ rvr/experiments, training/    # V1–V22 的适配、头拟合、代理实验
├─ docs/versions/                # V1–V21 当时实验记录
├─ docs/atlas/                   # V1–V22 全脉络与 V22 阴性实验
├─ benchmarks/                   # compare21/v21/v22 原始数字
├─ reports/12-atlas.html         # 自研版本通史
└─ <b>docs/official/</b>            # 本次论文×官方代码笔记（本报告依据）</pre></div>
        </div>
        <p class="footnote"><b>本地副本说明：</b>Windows 大小写不敏感，使官方 outer repo 的 <code>driverender/</code> 与嵌套 clone 的 <code>DriveRender/</code> 目录在这台机器上合并；已逐文件比对两份 <code>rollout.py / cli.py / loading.py / wan_video_dit.py / ...</code> SHA-256 一致。这是本地 checkout 布局，不是上游问题；本报告引用时前者写 <code>realityview/...</code>，包内模块写 <code>driverender/...</code>。</p>
        __FIG01__
        <div class="lede-grid">
          <div><h3>先记住三个判断</h3><ol class="claim-list">
            <li data-n="01"><b>几何不是“参考一下”。</b> 投影 G 是与目标 Z、历史 H、参考 R 同级的潜帧流；G 与 Z 共享 RoPE 位置 (H+j,u,v)，相机 Plücker 特征还被逐块加进每个 self-attention 前。去掉它，模型就不是同一个条件分布。</li>
            <li data-n="02"><b>训练才是把 32 步压成 1–4 步的主角。</b> 论文的三段训练——联合 guidance、PSR、rollout DMD——没有任何一段随开源仓库发布；发布权重是这些过程的结果，<code>inference_mode</code> 的推理脚本不是训练实现。</li>
            <li data-n="03"><b>官方 RealityView 预览 <span class="highlight">不等于</span>论文完整系统。</b> 它没有在 RealityView 上大规模训练；当前 <code>dataset.py</code> 对 RealityView 类型把 <code>history_video</code> 置空，因此发布的流式预览走的是无参考图分支。这既限制官方预览，也正是我们能用自研参考条件/侧图做差异化的入口。</li>
          </ol></div>
          <div class="read-grid">
            <div class="read-card"><small>READ / 读论文时</small><h4>先找“条件从哪里来”</h4><p>每个公式先分清：是输入条件、训练目标、还是推理采样器。Eq.3/9/10 属于训练，Eq.1/2 是任务与几何，Eq.4–8 是网络结构，不能混着实现。</p></div>
            <div class="read-card"><small>READ / 读代码时</small><h4>先找“哪个副本在用”</h4><p>官方 <code>realityview.streaming</code> 实际会调 <code>driverender.rollout.generate_windows</code>；我们的 <code>rvr/official/v15.py</code> 走自己的适配器。同名函数不等于同一条运行路径。</p></div>
            <div class="read-card"><small>READ / 做改进时</small><h4>先找“最便宜的验证”</h4><p>先验证官方完整运行时到底多快，再决定要不要加 LoRA、加参考或换架构。不要在没对齐基线和数据口径前追加第 23 个输出头。</p></div>
          </div>
        </div>
      </div>
    </section>
    """.replace("__SCOPE_HEAD__", section_head("00", "READING CONTRACT / 先分清谁是谁", "先把三类证据分开：论文主张、官方代码、我们的工程", "这三者互相引用，但不是同一层证据。论文的 WOD 数字来自作者完整训练系统；官方仓库只发布其中一部分；我们 V1–V22 的结果只能说明我们在这台 3060 上的实现与选择。")).replace("__FIG01__", diagrams["01-reading-map"])

    architecture = f"""
    <section class="chapter alt" id="architecture">
      <div class="paper-wrap">
        {section_head("01", "SYSTEM / 从问题到全貌", "一张图看懂：几何是硬约束，扩散负责补，历史负责连", "论文要同时解决场景保真、长时一致和渲染昂贵三件事。它没有只在“采样快一点”上做文章，而是重做了几何条件、参考条件、训练蒸馏与自回归历史四条线。")}
        <div class="lede-grid">
          <div>
            <p class="lead">DriveRender 把新视角渲染写成一个条件生成问题：给定录制行车视频 <span class="formula-inline">I</span>、一条目标相机轨迹 <span class="formula-inline">P<sup>tar</sup></span> 与全局文本 <span class="formula-inline">c<sub>text</sub></span>，学习一个渲染器输出沿新轨迹的视频。它没有逐场景优化 NeRF/3DGS 参数，而是用预训练 Wan 2.1 作为生成先验，让“已观测到的几何”约束“生成的内容”。</p>
            <p>三个挑战分别对应三项设计：<b>场景保真</b> → coverage-aware 几何投影 + 带相机射线的参考图；<b>长时一致</b> → 几何锚定的自回归 rollout DMD；<b>渲染效率</b> → 联合 text/geometry guidance 蒸馏 + 逐步减半 PSR。前者是输入，后两者是训练；推理代码只能执行已经蒸馏好的结果。</p>
            <div class="callout"><b>核心洞见：</b>显式点云投影给出严格的场景结构，因此可以比通用视频扩散更激进地减少去噪步数；几何保持逐窗来自录像，不靠滚雪球般生成历史保存场景身份。</div>
          </div>
          <div class="eq-board" style="grid-template-columns:1fr;margin-top:0">
            {eq("EQ.1 · TASK", "paper.txt:L238-L249", "V̂ = R<sub>θ</sub>(I, P<sup>tar</sup>, c<sub>text</sub>)", "输入是整段录制视频与一条目标轨迹；c_text 是全局文本条件。输出不是只重排已有像素，而是在遮挡/新视角区域由扩散先验补全。")}
            {eq("EQ.4 · STREAMS", "paper.txt:L1120-L1143", "X<sup>τ</sup><sub>k</sub> = [ H<sub>k</sub> ; Z<sup>τ</sup><sub>k</sub> ; G<sub>k</sub> ; R<sub>k</sub> ]", "历史、加噪目标、投影几何、参考图四条流拼接后一起自注意力；只有 Z 被逐次更新，其余是固定条件。")}
          </div>
        </div>
        {diagrams["02-pipeline-overview"]}
        <div class="duo">
          <article class="side-card paper-side"><h4>论文的因果链</h4>
            <p><b>观察：</b>多相机录像 → 预测深度对齐 LiDAR → 彩色点云；<b>几何条件：</b>当前帧占位、历史静态补洞，动态点只保留当前；<b>外观条件：</b>稀疏参考图各自带世界系 Plücker 射线；<b>生成：</b>Wan DiT 以 H/Z/G/R 自注意力预测目标速度。</p>
            <p><b>训练：</b>监督流匹配先学基础渲染器；Eq.3 将双 guidance 蒸进单次学生；Eq.9 逐级减半 NFE；Eq.10 用 bidir teacher 做几何锚定的 rollout DMD。<span class="source-ref">paper.txt:L253-L272, L400-L468, L1120-L1285</span></p>
          </article>
          <article class="side-card code-side"><h4>发布代码能直接跑的两条路径</h4>
            <ul>
              <li><b>Lane-change / Waymo shifts：</b>准备输入含 <code>frames_src</code>、<code>frames_pc</code>、两套相机位姿、mask 与 prompt，走 <code>driverender.rollout.generate</code> 的带参考图分支。</li>
              <li><b>RealityView：</b><code>realityview.inference</code> 用预制输入；<code>realityview.streaming</code> 把 Pi3X 重建 worker、投影缓存与生成调度串起来；当前类型无 <code>frames_src</code>，走无参考分支。</li>
              <li><b>运行时：</b>官方加载默认启用 fused RoPE、compile DiT、CUDA Graph；RealityView 还默认 VAE graph 与 channels-last。论文没有这些实现细节。</li>
            </ul><span class="source-ref">driverender/dataset.py:L13-L195; driverender/cli.py:L66-L148; driverender/rollout.py:L81-L227; realityview/streaming/pipeline.py:L112-L155</span>
          </article>
        </div>
      </div>
    </section>
    """

    geometry = f"""
    <section class="chapter" id="geometry">
      <div class="paper-wrap">
        {section_head("02", "GEOMETRY / 条件是怎样投出来的", "几何条件：先把三维世界投到虚拟相机，再让扩散只补没证据的地方", "这一层决定模型看到的空间位置是否可信。论文给的是 Eq.2 的覆盖感知策略；官方代码多给了洞筛选、最近深度、车辆网格、相机轨迹与流式时间模式。")}
        <div class="duo">
          <article class="side-card paper-side"><h4>论文怎样写</h4>
            <p>先用 Pi3X 从源视频估计彩色三维点云作为几何脚手架。把时间上最近的源帧先投到目标视角，得到初始 warped image G<sub>t</sub> 与 valid mask M<sub>t</sub>；再逐步纳入其他源帧，但<b>只填尚未覆盖的像素</b>（Eq.2）。为避免运动重影，动态点只来自时间对应的当前帧；其他帧只贡献静态点。</p>
            <p>投影不完整且有碎片，因此另加参考帧，并为每张参考图按自己的内参/位姿计算 Plücker 射线。论文训练时在共享世界系中聚合当前帧与最多 5 个前序帧的静态观测。<span class="source-ref">paper.txt:L250-L275, L281-L371, L1291-L1296; Eq.2 L363-L367</span></p>
          </article>
          <article class="side-card code-side"><h4>官方代码怎样做</h4>
            <ul>
              <li><code>prepare.py</code> 把每帧目标位姿写成 <code>poses[:,0] @ inv(rig) @ cams</code>；<code>follow</code> 是车体系固定追车机位：后 7.6 m、高 6.1 m、俯 27°、f=488、主点 (416,240)、画幅 832×480。<code>orbit</code> 随帧 Slerp/绕行并混用初始与目标内参；但轨迹表的 i=2t 是固定绝对帧（<code>trajectory.py:L32-L53</code>），不随 clip 长度归一：17 帧只走一小段，80 帧约在 t=76 后停住，更长片段会长期静止——使用官方 orbit 示例时必须知道此边界。</li>
              <li><code>render.splat</code>：对当前帧每个 3D 点做 4 像素双线性 splat，先记录最近深度，再只混合深度在容差内的片段；<code>dynamic</code> 标记由动态点的 splat 权重是否超过总权重一半决定。</li>
              <li><code>project</code>：用形态学开运算与大/小洞预设冻结可补洞资格（large 1024 px/9，small 64 px/3）；当前帧/已填区先占位，其他帧的静态点只在 <code>owner</code> 为洞时写入。离线 prepare 默认 <code>temporal_mode=causal, history_frames=10</code>；<code>bidirectional</code> 才允许未来帧。<b>重要：</b><code>realityview.streaming.__main__.py:L71</code> 强制 <code>coverage_warping=False</code>，因此官方 streaming 预览每帧独立投影、不走 Eq.2 的跨帧补洞；完整 Eq.2 在离线 <code>prepare</code> 路径。</li>
              <li><code>composite</code>：黑色自车网格按深度/透明度写入图像与 valid/motion；<code>filter_flying_points</code>、LiDAR KNN 对齐、曝光匹配、路面投影抑制均是 RealityView 工程层，不是论文 Eq.2 本身。</li>
            </ul><span class="source-ref">realityview/trajectory.py:L18-L53; realityview/prepare.py:L25-L117; realityview/render.py:L11-L162; realityview/config.py:L14,L46-L99, argoverse2.yaml</span>
          </article>
        </div>
        <div class="eq-board">
          {eq("EQ.2 · COVERAGE-AWARE WARPING", "paper.txt:L357-L371", "G<sub>t</sub> ← M<sub>t</sub> ⊙ G<sub>t</sub> + (1 − M<sub>t</sub>) ⊙ W<sub>i→t</sub>", "M_t 是当前有效掩码；每一步只把 (1−M_t) 的空洞写进去并更新 M_t。代码不是权重平均，而是“先到先占 + 洞资格冻结”的等价工程实现。")}
          {eq("CODE · PINHOLE + DEPTH TEST", "realityview/render.py:L11-L43", "u = f<sub>x</sub> X/Z + c<sub>x</sub>,　v = f<sub>y</sub> Y/Z + c<sub>y</sub>", "splat 只接受最近深度的局部片段：z 必须进入最近 z 的 1.02 倍容差附近；最终 motion = weighted dynamic > 0.5。它是许多后续失败（遮挡/稀疏）的共同来源。")}
        </div>
        {diagrams["03-geometry-cameras"]}
        {diagrams["04-coverage-warping"]}
        <div class="callout good"><b>对我们最有用的细节：</b>官方实现了“当前帧先占位、只填有资格的洞”的完整工程策略，并且默认 causal（只许前 10 个时间戳提供静态点）。我们的 V3–V5 自研补洞/深度方案有独立价值，但如果生产路径继续平行于官方实现，会用重复代码维护两套几何语义；先统一，再只保留我们验证有收益的差异项（例如侧向参考、特别的路沿/旁车约束）。</div>
      </div>
    </section>
    """

    dit = f"""
    <section class="chapter alt" id="dit">
      <div class="paper-wrap">
        {section_head("03", "ARCHITECTURE / 四流 DiT 与相机几何", "四条流共享一次注意力：历史、噪声目标、投影几何、参考图", "这一节是论文 Appendix B.1 与官方 WanModel 的最佳互证处：论文给出张量流、位置与条件；代码能告诉你谁先谁后、哪些 mask 打开、相机加在哪个位置。")}
        <div class="eq-board">
          {eq("EQ.4–5 · TOKENS & HISTORY", "paper.txt:L1124-L1157", "X<sup>τ</sup><sub>k</sub> = [H<sub>k</sub>; Z<sup>τ</sup><sub>k</sub>; G<sub>k</sub>; R<sub>k</sub>]<br>h<sub>k+1</sub> = Tail<sub>L<sub>h</sub></sub>([h<sub>k</sub>; ẑ<sub>k</sub>])", "历史/目标/几何/参考分别 patchify；参考图与历史共用一个 source patch embedding；送入后只更新目标噪声 Z，采样器不更新条件。续窗历史取最近 Lh 个生成 latent，不重新解码编码。")}
          {eq("EQ.6–8 · FRAME-ALIGNED ROPE", "paper.txt:L1170-L1201", "p<sup>hist</sup>(i,u,v) = (i,u,v)<br>p<sup>tgt</sup>=p<sup>geo</sup>=(H<sub>k</sub>+j,u,v)<br>p<sup>ref</sup>(m,u,v) = (H<sub>k</sub>+L<sub>z</sub>+8+4m,u,v)", "目标与几何在相同潜帧共用同一空间位置，RoPE 相对位移为 0，给模型强对齐线索；参考图用伪时间坐标 H+L+8+4m，不是真实采集时刻。Lz=5,H=3 时参考坐标从 16、20 开始。")}
        </div>
        {diagrams["06-four-stream-dit"]}
        {diagrams["07-rope-plucker"]}
        <div class="duo">
          <article class="side-card paper-side"><h4>论文给出的网络结构</h4>
            <p>冻结的因果视频 VAE、文本编码器、预训练视频 DiT 三件套。四流 patchify 后拼接，自注意力负责跨流混合，文本经 cross-attention 进入；几何的有效/运动 mask 嵌入后加在几何 token；参考图各编码成一个潜帧。DiT 只预测目标潜帧速度，条件在整个去噪过程固定。</p>
            <p>每张参考图按自己的相机内参与位姿生成世界系 Plücker 射线，在各自 transformer block 的 self-attention 前加入。<span class="source-ref">paper.txt:L372-L397, L1120-L1143</span></p>
          </article>
          <article class="side-card code-side"><h4>源码里能逐行确认的实现</h4>
            <ul>
              <li><code>LatentEncoder</code> 的 <code>point_cloud_patch_embedding</code>：将 alpha/motion 排成 512 通道的 4×8×8 mask，再用 Conv3d patchify 加到几何 RGB 投影 token；配置 <code>driverender.yaml</code> 显示 <code>use_point_cloud_masks:true</code>, <code>use_motion_mask:true</code>, <code>use_source_masks:false</code>。</li>
              <li><code>rollout.generate_windows</code> 组织输入：首窗 history=None → 同一个 seed 抽 2 份噪声，第 1 份是目标、第 2 份前三个 latent 作历史噪声；后续窗 history 是上一次生成的末 3 个潜帧。</li>
              <li><code>WanModel.denoise</code> 的 token 拼接顺序（默认 history_cross_attn=False）：<code>[history?] → [x target] → [points geometry] → [refs?]</code>；<code>get_freqs</code> 同序生成时间块 <code>[history, current, current, ref positions]</code>；相机张量同序 <code>[zero-for-history, target ray, target ray, reference ray]</code>。</li>
              <li><code>DiTBlock.forward</code>：<code>tokens = modulate(norm(x),shift,scale) + cam_encoder(camera)</code> 在每层 self-attention 前相加；因此“相机射线”不是只输入一次，而是每块都参与的逐 token 条件。末尾 <code>output_slice</code> 只把最后一块的查询限制为目标视频 token，K/V 仍来自全部流。</li>
            </ul><span class="source-ref">driverender/models/latent_encoder.py:L28-L84; driverender/pipelines/wan_video_driverender.py:L11-L17; driverender/models/wan_video_dit.py:L197-L214,L231-L261,L344-L388,L418-L459</span>
          </article>
        </div>
        <div class="numbergrid">
          <div class="numcell"><small>1.3B DiT · config</small><b>1536 · 30层 · 12头</b><span>FFN 8960，patch (1,2,2)，16 通道；参数名 1.3B 为标称，生成网络实际 1,493,491,264 参数（此前自研核查）。</span></div>
          <div class="numcell o"><small>默认 1.3B 2-step · 832×480</small><b>20,280 → 23,400</b><span>每窗无参考/有 2 参考的视觉 token 总数：H 3×1560 + Z 5×1560 + G 5×1560，再加 2×1560。代码按 H/16 × W/16 的 patch 网格计算。</span></div>
          <div class="numcell g"><small>窗口 · VAE 压缩</small><b>17 / 20 帧</b><span>首窗 1+4×4 帧，续窗 5×4 帧；首窗有 1 个 head latent，其后每个 latent 撑 4 个 RGB 帧。</span></div>
          <div class="numcell r"><small>关键边界</small><b>2 refs 不是默认 RealityView</b><span>参考流只在有 <code>frames_src</code>/<code>history_video</code> 时存在；RealityView 类型当前 <code>history_video=None</code>，故论文的 reference-conditioning 主张不在该预览路径上。</span></div>
        </div>
        <p class="footnote">token 数来自 <code>height//16 × width//16 = 30×52 = 1560</code>（<code>rollout.py:L54-L62</code>，<code>wan_video_dit.py:L344-L388</code>）。参考图在代码中若有，是每个 window 从当前 causal window 的 frame span 随机抽 2 个（<code>rollout.py:L32-L34,L93-L104</code>），与训练时的 reference dropout 是两个不同阶段的行为。</p>
      </div>
    </section>
    """

    inference = f"""
    <section class="chapter night" id="inference">
      <div class="paper-wrap">
        {section_head("04", "INFERENCE / 发布代码真正在做什么", "自回归窗口：17 帧开局，之后每次 20 帧；VAE 状态跨窗延续", "论文给出的是 Lz=5、Lh=3 的窗口与因果 VAE 语义；发布代码把这些落实成 window_plan、随机参考索引、生成历史回灌、两套 VAE cache 和可选的编译/图捕获运行时。")}
        <div class="eq-board">
          {eq("EQ.5 · HISTORY UPDATE", "paper.txt:L1144-L1157", "h<sub>k+1</sub> = Tail<sub>L<sub>h</sub></sub>([h<sub>k</sub>; ẑ<sub>k</sub>])", "生成窗口更新后直接把新生成的 clean latents 拼入历史，只保留最近 Lh 帧；不需要解码 → 重新编码，避免信息损失与额外成本。")}
          {eq("CODE · FRAMES PER WINDOW", "driverender/rollout.py:L16-L29", "latent_count = ⌈(N + 3)/4⌉<br>first: 1 + 4(L<sub>z</sub>−1) = 17<br>next: 4L<sub>z</sub> = 20", "window_plan(start,end) 给出每窗的潜帧范围；pixels 范围是 max(0,4·start−3)..4·end−3。Euler 且无 reference 时 pad_last_window=True，对短尾复制最后一帧；有参考或 dmd 时不同。")}
        </div>
        {diagrams["08-autoregressive-window"]}
        {diagrams["13-inference-runtime"]}
        <div class="duo">
          <article class="side-card paper-side"><h4>论文的精确说法（Appendix B.1）</h4>
            <ul>
              <li>每个生成窗口 k 的设计：L<sub>z</sub>=5 个 latent 帧，最多 L<sub>h</sub>=3 个历史 latent 帧；首窗历史是噪声，后续是上次生成。</li>
              <li>解码第一帧是 1 个 head latent；其后每 4 帧为一组，每组 1 latent。首个 chunk 从空 decoder cache 解出 4L<sub>z</sub>−3=17 帧；带 cache 的后续完整 chunk 解出 4L<sub>z</sub>=20 帧。</li>
              <li>流式执行分别维护编码几何与解码成片的因果 VAE cache；生成历史保存的是 latent，不是解码后的 RGB。</li>
            </ul><span class="source-ref">paper.txt:L1122-L1143, L1144-L1169; Eq.5 L1148-L1152</span>
          </article>
          <article class="side-card code-side"><h4>代码里的完整循环（rollout.py）</h4>
            <ol>
              <li><code>generate</code> 计算 windows，随机种子建立 reference_indices；有 refs 时为每窗抽至多 2 个源帧；分别 VAE encode 成单帧 latent，并用 <code>source_cam_c2w</code> + target intrinsics 生成期望的 Plücker rays。</li>
              <li><code>generate_windows</code> 初始化 text K/V、可选 PointCache、清空 VAE cache，可选线程预取下一窗。</li>
              <li>逐窗：取 prepared_window 的 rgb/alpha/motion/intrinsics/targets → streaming_encode（首窗 include_head=True）→ camera_tokens → pipeline.forward：首窗从同一 seed 抽 x 与历史噪声，后续历史 = 上窗输出末 3 latent。</li>
              <li>每窗 denoise 完成后，只保留 <code>output[:,:,-3:]</code> 当作下一窗 history；解码时<code>groups=(valid+head+3)//4</code>，跳过纯 padding 组，<code>streaming_decode</code> 后只写回真实 <code>valid</code> 帧，累计到原 N 帧。</li>
            </ol><span class="source-ref">driverender/rollout.py:L32-L121,L124-L227; driverender/pipelines/wan_video_driverender.py:L61-L131</span>
          </article>
        </div>
        <div class="callout warn"><b>一个容易漏看的代码事实：</b><code>dataset.py:L161-L195</code> 对 RealityView（含 follow/orbit/realityview）把 <code>history_video=None</code>，于是 <code>rollout.generate</code> 的 <code>reference_indices</code> 全为空，<code>references=[]</code>，<code>DriveRenderPipeline</code> 里没有 R 流。官方论文最大的消融之一（Table 4：关参考 FVD 669→377）在这一发布路径上<b>并未被启用</b>。它对自研工程的启示是：不是“我们已经学完参考条件”，而是官方 RealityView 预览留出了明确可做的差异点。</div>
        <div class="read-grid">
          <div class="read-card"><small>CODE / 运行时优化</small><h4>默认不是裸 PyTorch 推理</h4><p><code>cli.py:L66-L99</code> 默认 <code>compile_dit=True, dit_cuda_graph=True, fused_rope=True, attention_backend=auto</code>；RealityView 默认 VAE CUDA Graph 与 channels-last。<code>rollout.generate_windows</code> 预取下一窗；<code>loading.py</code> 缓存固定 prompt、VAE 潜帧与 text K/V。我们在自研适配层中没有接入这套默认优化（搜索 <code>configure_dit/configure_vae</code> 仅见外部导入），所以“官方适配版”的旧数字不能当官方完整运行时。</p></div>
          <div class="read-card"><small>CODE / 流式路径（realityview.streaming）</small><h4>并非逐帧实时，而是窗口流水线</h4><p><code>StreamPlan</code> 先算全部窗口并复用磁盘缓存；若无缓存，spawn 一个 Pi3X worker 逐时间戳预测/投影/写 window，再通知主进程 <code>generate_windows</code>。队列容量 2，最多保持两个未完成窗口，保证 FFmpeg writer 按序。cache 以设置 SHA 分区；<code>streaming/__main__.py:L71</code> 关闭 <code>coverage_warping</code>，<code>reconstruction.Projector</code> 还把全部帧的 <code>motion_frames</code> 置 False（仅可见车体由 composite 变运动），所以该流式预览既没有 Eq.2 历史补洞，也没有 GMOS-S 动态掩码，与离线 prepare 不是同一条件。</p></div>
          <div class="read-card"><small>GAP / 实时性</small><h4>论文没给端到端 P50/P95</h4><p>Table 2 是 H20 121 帧、排除 VAE 的生成耗时；官方 streaming README 只演示能生成完整 159 帧视频。没有报告从采集到显示、排队、丢帧、长期漂移；<code>fps=10</code> 是写出视频的播放帧率，不是推理服务的有保证时延。我们自己的实时指标也应独立测量。</p></div>
        </div>
      </div>
    </section>
    """

    training = f"""
    <section class="chapter" id="training">
      <div class="paper-wrap">
        {section_head("05", "TRAINING / 论文真正的加速来自这里", "三阶段蒸馏：联合 guidance → 逐步减半 → 几何锚定 rollout DMD", "这一段主要来自论文 Sec.3.3–3.4 与 Appendix B.2/C。官方发布仓库按 README 明确说明训练代码与数据构建工具尚未发布；读这部分时必须把“论文做了”与“代码可运行”分开。")}
        <div class="callout risk"><b>先摆边界：</b>在官方 <code>DriveRender/</code> 中检索 <code>optimizer / backward / AdamW / train loop / auxiliary denoiser</code>，只看到推理 <code>@torch.inference_mode()</code>、<code>eval().requires_grad_(False)</code> 与 <code>flow_match.py</code> 的推理采样器 <code>dmd</code> 分支；没有训练脚本、双向教师、辅助去噪器或 DMD/PSR 损失。下面三阶段是论文方法与结果，不是发布仓库可直接复现的实验。</div>
        {diagrams["05-training-data"]}
        <div class="steps">
          <div class="step"><small>STAGE 1 · 800 steps</small><h4>Joint Guidance Distillation</h4><p>Eq.3：把文本 guidance 与几何 guidance 的共同教师预测蒸进一个单次前向学生；w_text=2.0, w_g=1.5，学习率 5×10⁻⁶，保留真实历史与 dropout。</p></div>
          <div class="step"><small>STAGE 2 · 32→16→8→4→2→1</small><h4>Progressive Step Reduction</h4><p>Eq.9：每个 M 步学生由 2M 步教师初始化，在同一嵌套噪声区间一次匹配教师两次更新；公开附录列出 32/16/8/4 每阶段 1000 步。</p></div>
          <div class="step"><small>STAGE 3 · 400 steps</small><h4>Rollout Distillation</h4><p>Eq.10：学生自回归滚出历史，抽 S=3 连续窗口共 15 latent；bidirectional teacher 与 auxiliary denoiser 给归一化 DMD 方向；辅助网络先热身 200 步，再 5:1 更新。</p></div>
          <div class="step"><small>WHY IT MATTERS</small><h4>先保真，再减步，再长时</h4><p>Table 5：仅 PSR 的 FVD 在 190 帧为 528.63；完整 rollout DMD 420.15。Stage 3 的收益不是替代 PSR，而是在强初始化上减少自生成历史的累积误差。</p></div>
        </div>
        <div class="eq-board" style="grid-template-columns:1fr">
          {eq("EQ.3 · JOINT TEXT–GEOMETRY GUIDANCE", "paper.txt:L407-L422", "v̂<sub>ψ</sub> = v<sub>base</sub> + w<sub>text</sub>[v<sub>ψ</sub>(c<sub>text</sub>,c<sub>g</sub>) − v<sub>ψ</sub>(∅,c<sub>g</sub>)] + w<sub>g</sub>[v<sub>ψ</sub>(c<sub>text</sub>,c<sub>g</sub>) − v<sub>ψ</sub>(c<sub>text</sub>,∅)]<br>v<sub>base</sub> = α v<sub>ψ</sub>(∅,c<sub>g</sub>) + (1−α) v<sub>ψ</sub>(c<sub>text</sub>,∅),　α = w<sub>text</sub>/(w<sub>text</sub>+w<sub>g</sub>)", "学生只做一次全条件前向，学习匹配这个三路教师预测。B.2 明确 c_g 包括 projected geometry、camera information 与 reference images；历史上下文在三个教师评估中保留。")}
        </div>
        {diagrams["09-joint-guidance"]}
        {diagrams["10-psr"]}
        <div class="duo">
          <article class="side-card paper-side"><h4>PSR（Eq.9）为什么不是普通“跳步”</h4>
            <p>直接少用一步会落在训练分布外。PSR 在每个阶段先让学生初始化为上一阶段教师权重，再采样学生采样表中的一个嵌套区间 [τ<sub>j</sub>,τ<sub>j+1</sub>]；教师在同一噪声输入上做两次更新到 z<sup>T</sup><sub>j,2</sub>，学生一次预测速度要等于 <span class="formula-inline">(z<sub>τj</sub> − z<sup>T</sup><sub>j,2</sub>)/(σ<sub>τj</sub> − σ<sub>τj+1</sub>)</span>。教师与学生的区间端点须重合，所以这条链从 32 初始模型一路可以到 1。</p>
            <p>注意公开附录只明确写了 32、16、8、4 每阶段 1,000 步；2→1 的训练量没有单列（paper.txt:L1350-L1359），不能擅自把它说成“每段都一千步”。<span class="source-ref">paper.txt:L1223-L1248; Eq.9 L1229-L1248</span></p>
          </article>
          <article class="side-card code-side"><h4>推理里的 <code>dmd</code> 名字不等于训练 Stage 3</h4>
            <p><code>driverender/diffusion/flow_match.py</code> 只有两种推理采样器：<br><code>euler</code>：sample + v·(σ_next−σ)；<br><code>dmd</code>：先 clean=sample−σv；若不是最后一步，以独立随机噪声按 (1−σ_next)·clean + σ_next·noise 重新加噪；最后返回 clean。</p>
            <p><code>configs/models.json</code> 把 1.3b 配 euler、14b 配 dmd；这个选择反映已发布模型采用的采样器，不包含 teacher、辅助网络、score 或梯度更新。训练 Stage 3 必须另有论文未发的训练代码与权重状态。<span class="source-ref">driverender/diffusion/flow_match.py:L5-L26; driverender/configs/models.json:L1-L20</span></p>
          </article>
        </div>
        {diagrams["11-rollout-dmd"]}
        <div class="eq-board" style="grid-template-columns:1fr">
          {eq("EQ.10 · NORMALIZED DMD DIRECTION", "paper.txt:L1249-L1285", "g<sub>DMD</sub> = (ẽ<sub>φ</sub> − ẽ<sub>ψ</sub>) / mean (|ẑ − ẽ<sub>ψ</sub>|)", "ẽψ 是冻结双向教师对加噪 segment 的 clean 估计，ẽφ 是辅助去噪器的 clean 估计；分母为该样本 latent 元素的均值。学生用 detached target ẑ − g_DMD 的 MSE 代理更新；辅助去噪器另用 flow matching 在 detached 学生输出上训练。")}
        </div>
        {diagrams["12-training-recipe"]}
        <div class="duo">
          <article class="side-card paper-side"><h4>训练数据与条件 dropout（Appendix C 的完整配方）</h4>
            <ul>
              <li><b>数据：</b>798 Waymo + 700 nuScenes + 97 PandaSet = 1,595 原始序列；全部相机（Waymo 5、nuScenes/PandaSet 6）。深度先与 LiDAR 对齐后重建密点云并共享世界系；静态聚合当前+最多前 5 帧，动态只当前。经 Qwen3-VL-8B-Instruct 给每条源相机序列生成短/长描述，共 78,876 条增强训练视频。</li>
              <li><b>两种配对：</b>① 横向平移目标相机轨迹，从 ±1,±2,±3,±4 m 八个偏移采样；先从偏移视角渲染再反投影回原机位→产生带视角相关洞/伪影的几何视频，原 RGB 是对齐监督。② 三路前向相机之间互投，目标相机 RGB 是监督（跨相机）。</li>
              <li><b>窗口：</b>每段三连续 autoregressive 窗口，每窗 5 latent，条件 3 history latent +2 reference images；监督用 clean ground-truth history 的 teacher forcing，三个窗口平均 flow-matching loss。</li>
              <li><b>优化：</b>Wan2.1-T2V-1.3B/14B 预训练；VAE 与 text encoder 冻结；AdamW lr1e-5 weight decay0.01；384×672 20k steps→480×832 额外10k steps。条件 drop：text/geometry/camera 各0.2；两张参考图联合丢弃0.15/窗；首窗历史先复制第一帧，再以 0.8 概率替换为高斯噪声（论文原文，未给方差细节）；点云 latent 50% 概率加噪、系数0.1。发布推理的首窗历史直接用种子噪声切片，属于已蒸馏模型的推理阶段，不能当作训练采样器说明。</li>
            </ul><span class="source-ref">paper.txt:L471-L479, L1286-L1361, L1362-L1385</span>
          </article>
          <article class="side-card gap-side"><h4>哪些是论文主张，哪些不能直接搬成“已开源”</h4>
            <ul>
              <li><b>官方 README 自己声明：</b>训练代码与数据集构建工具将在以后发布；当前权重/RealityView 结果是 early preview，并非大规模 RealityView 训练结果。<span class="source-ref">official README.md:L32-L35, L82-L89</span></li>
              <li><b>发布包存在不等于训练实现：</b><code>preprocess/</code> 有各数据集的原始数据适配、Pi3X/GMOS 等预处理，但无 Stage1–3 目标与优化器；我们 grep 到的全是 inference。不要看到目录名就把预处理当作训练代码。</li>
              <li><b>我们自己的 V13/V16 “DMD”是代理实验：</b>它们只在最后读出/小适配器、单窗、少量步数上试验；与论文“3 连续窗、15 latent、full bidirectional teacher、辅助去噪器、5:1 更新”的 Stage3 不同，报告/README不可写成复现论文 DMD。</li>
            </ul></article>
        </div>
      </div>
    </section>
    """

    experiments = f"""
    <section class="chapter alt" id="experiments">
      <div class="paper-wrap">
        {section_head("06", "EVIDENCE / 读实验，不只看最大号字", "论文数字讲了一个什么故事：质量、效率、长时与消融", "以下都是论文报告值（不是我们 3060 的实测）。注意每张表的场景、帧数、H20/内部数据、是否排除 VAE 与 NFE 计数口径；这些限定决定它能否拿来给我们的工程定验收线。")}
        {diagrams["14-experiments"]}
        <h3>Table 2 · 质量—效率是同一模型族内的真实权衡</h3>
        <div class="wide-table"><table><thead><tr><th>方法</th><th>Params(B)</th><th>NFE</th><th>121帧耗时</th><th>FID ↓</th><th>FVD ↓</th><th>说明</th></tr></thead><tbody>
          <tr><td>FreeVS</td><td>1.5</td><td>50</td><td>188.42 s</td><td>56.12</td><td>168.74</td><td>基线方法</td></tr>
          <tr><td>StreetCrafter</td><td>1.5</td><td>100</td><td>824.61 s</td><td>24.57</td><td>153.34</td><td>比 Ours-1.3B×2 慢约33×</td></tr>
          <tr><td>GEN3C</td><td>7.0</td><td>70</td><td>1122 s</td><td>36.72</td><td>434.47</td><td>点云 cache</td></tr>
          <tr><td>ReCamDriving</td><td>1.3</td><td>50</td><td>1576.58 s</td><td>18.64</td><td>164.39</td><td>慢基线</td></tr>
          <tr class="ours"><td>DriveRender-1.3B</td><td>1.3</td><td>1</td><td>14.35 s</td><td>25.16</td><td>222.01</td><td>1步，最少计算</td></tr>
          <tr class="ours best"><td>DriveRender-1.3B</td><td>1.3</td><td>2</td><td>25.00 s</td><td>16.84</td><td>159.86</td><td>2步，质量/速度折中</td></tr>
          <tr class="ours"><td>DriveRender-1.3B</td><td>1.3</td><td>4</td><td>46.74 s</td><td>15.78</td><td>147.46</td><td>4步，质量更好</td></tr>
          <tr class="ours"><td>DriveRender-14B</td><td>14</td><td>1</td><td>70.71 s</td><td>23.72</td><td>219.28</td><td>大模型1步</td></tr>
          <tr class="ours"><td>DriveRender-14B</td><td>14</td><td>2</td><td>137.37 s</td><td>18.61</td><td>183.70</td><td>大模型2步</td></tr>
          <tr class="ours best"><td>DriveRender-14B</td><td>14</td><td>4</td><td>269.94 s</td><td>14.88</td><td>135.89</td><td>论文最好 FID/FVD</td></tr>
        </tbody></table></div>
        <p class="table-note">论文 Table 2：NVIDIA H20，121 帧，排除 VAE encoding/decoding；NFE 按 generation window 计算，且 classifier-free guidance 的每个分支都单独计数。1.3B 2step 相对 4step FVD 159.86 vs 147.46、耗时约减半；1step FVD 222.01，省时但质量下降——与我们 V21 的实测现象方向一致，只是设备和数据不同。</p>
        <div class="duo">
          <article class="side-card verify-side"><h4>Table 1 · WOD 新视角质量</h4>
            <p>20 个 WOD test 场景，短序列 50 帧/长序列 152 帧，横向 ±1 m/±3 m。完整基线包括 EmerNeRF、Street Gaussians、FreeVS、StreetCrafter、Difix3D+、GEN3C、ReCamDriving。</p>
            <ul>
              <li><b>短 ±1m Ours：</b>FID 23.85，FVD 230.74，IQ 70.25，NTA-IoU 0.562，NTL-IoU 52.88，CLIP-V 94.73。综合领先，但并非全格最佳：Difix3D+ 的 NTL 52.92 略高。</li>
              <li><b>短 ±3m Ours：</b>FID 35.84，FVD 466.40，IQ 70.27，NTA 0.526，NTL 52.84，CLIP-V 92.58；论文明确承认 ReCamDriving 的 FVD 374.28 更低。Ours 在其余多数列领先，但不是全列通吃。</li>
              <li><b>长 ±1m / ±3m Ours：</b>FID 13.56/20.17，FVD 129.08/227.25，IQ 69.69/69.70，NTA 0.594/0.563，NTL 51.25/51.32，CLIP-V 94.76/92.78。长序列不含 ReCamDriving，因为其固定时间位置编码超出支持窗口；长 ±3m 的 NTL 51.32、NTA 0.563 也落后于 Difix3D+ 的 51.40/0.571。</li>
            </ul><span class="source-ref">paper.txt:L495-L554, Table 1 L502-L531</span></article>
          <article class="side-card paper-side"><h4>Table 3–5 & 附录 · 长时与关键消融</h4>
            <ul>
              <li><b>55 秒、15 条内部前视序列、±2m 去再回：</b>Ours-14B 左 FID/FVD 23.08/112.74，右 24.67/125.97；Epona 214.97/2267.75、170.93/1392.92；HorizonDrive 92.29/616.03、100.33/545.58。内部数据上优势大，但这是内部集和作者完整训练模型。</li>
              <li><b>Table 4 参考条件：</b>禁用→启用：FID 68.32→32.23，FVD 669.03→377.57，CLIP-V 83.59→91.23，NTL 63.72→73.75。这是论文为参考图背书的最强证据；官方 RealityView 当前未启用 R 流。</li>
              <li><b>Table 5 rollout DMD（17 难度场景，3–4m shifts，114/190帧）：</b>PSR only FVD 656.08/528.63；完整方法 595.76/420.15。NTA 并非单调：window-wise DMD 在114帧 NTA 0.415 低于 PSR only 0.418；joint supervision 修复到 0.430，论文自己也承认指标分歧。</li>
              <li><b>附录：</b>S1 相机轨迹误差（MegaSaM 估生成视频位姿）、S2 14B 采样预算 150→4 NFE、S3 XLD 合成集 PSNR/LPIPS、S4 nuScenes 18秒20场景46轨迹、S5 guidance 权重 (2.0,1.5)。</li>
            </ul><span class="source-ref">paper.txt:L606-L750, L1367-L1542</span></article>
        </div>
        <details class="details-paper"><summary>展开 · Table 5 完整消融与实验的定义备忘</summary>
          <div class="wide-table"><table><thead><tr><th>Setting</th><th>Init</th><th>Rollout sampling</th><th>DMD supervision</th><th>114·FVD↓</th><th>114·CLIP-V↑</th><th>114·NTA↑</th><th>190·FVD↓</th><th>190·CLIP-V↑</th><th>190·NTA↑</th></tr></thead><tbody>
            <tr><td>CD Init + DMD</td><td>CD</td><td>Extended</td><td>Joint</td><td>684.49</td><td>83.92</td><td>0.423</td><td>523.42</td><td>83.80</td><td>0.471</td></tr>
            <tr><td>After PSR</td><td>PSR</td><td>–</td><td>–</td><td>656.08</td><td>85.21</td><td>0.418</td><td>528.63</td><td>81.45</td><td>0.470</td></tr>
            <tr><td>Prefix-only DMD</td><td>PSR</td><td>Prefix</td><td>Joint</td><td>619.80</td><td>87.66</td><td>0.422</td><td>489.12</td><td>86.89</td><td>0.477</td></tr>
            <tr><td>Window-wise DMD</td><td>PSR</td><td>Extended</td><td>Window-wise</td><td>601.44</td><td>87.93</td><td>0.415</td><td>461.13</td><td>87.01</td><td>0.473</td></tr>
            <tr class="ours best"><td>Ours</td><td>PSR</td><td>Extended</td><td>Joint</td><td>595.76</td><td>88.09</td><td>0.430</td><td>420.15</td><td>87.16</td><td>0.478</td></tr>
          </tbody></table></div>
          <p class="footnote">脚注口径：FVD/FID 越低越好，CLIP-V/NTA 越高越好；不能只挑单一指标宣称全胜。Table 2 H20 数据与 RTX3060 自研结果不可直接换算；Table 3 使用作者内部数据与训练权重；Table 1 的 “Ours” 是作者完整训练模型（1.3B/14B），不是我们自研的 V15–V22。</p>
        </details>
        <div class="callout risk"><b>对我们数字观的三条约束：</b>① 不做 FID/FVD 的小样本跨表比较（我们本地常只有 37/111 帧）；② “一步相对两步”的 FID/FVD 变化必须在同数据、同分辨率、同样本量复测，不能抄论文比例推给 3060；③ 所有官方基线先写清是“作者发布的完整训练模型推理”，还是我们自己的适配版，后者不能署名官方性能。另：Table 1 只标 “Ours”，其数值与 S2 的 14B·4NFE 匹配（推断），论文未在表注逐字写明模型/步数；全篇无多种子误差条/显著性检验，60 秒仅内部四场景定性（附录 F），不能写成公开 60 秒定量 SOTA。</div>
      </div>
    </section>
    """

    gaps = rf"""
    <section class="chapter" id="gaps">
      <div class="paper-wrap">
        {section_head("07", "BOUNDARY / 论文与代码的接缝", "哪些能跑，哪些只是结果，哪些是工程加分项", "把“论文声称”与“仓库可执行”画在一张图上，不等于贬低论文，而是知道复现边界：训练结果已经藏在权重里，能不能继续往前推取决于你自己补的训练骨架。")}
        {diagrams["15-paper-code-gaps"]}
        <div class="boundary-list">
          <div class="boundary"><b>可运行 · 推理</b><span>README 发布 4 个权重组合：1.3B 2-step；14B 1/2/4-step（<code>configs/models.json</code> 另登记 1.3b_4step 文件，README 未把它列入下载表，本地自研目录中的 1.3b_4step 不能作为官方已支持证据）。<code>driverender.cli</code> 支持 lane-change 与 RealityView；推理 dtype BF16，核心依赖 strict load。source: README.md:L82-L98, configs/models.json:L1-L20, loading.py:L64-L165。</span></div>
          <div class="boundary code"><b>可运行 · 几何与流式</b><span>离线 <code>realityview.prepare/render</code> 实现 Eq.2 coverage-aware 补洞、GMOS-S/LiDAR/exposure 与车辆合成；<code>realityview.streaming</code> 是真实可运行的窗口流水线（<code>StreamPlan</code> → Pi3X worker → 投影缓存 → <code>generate_windows</code>），但 <code>streaming/__main__.py:L71</code> 强制 <code>coverage_warping=False</code>，<code>reconstruction.Projector</code> 把 GMOS 运动掩码全置 False（仅可见车体运动），所以预览流式是“独立逐帧重建 + 单当前帧投影 + 无参考图”的简化条件路径；不能把“离线 prepare 有 Eq.2/GMOS”误写成“streaming 也走它们”。它仍需用户准备原始数据、Pi3X、车模与 Wan 权重；README 未宣称低时延。source: README.md:L206-L318, streaming/{{plan,pipeline,reconstruction}}.py:L45-L76, streaming/__main__.py:L70-L85。</span></div>
          <div class="boundary gap"><b>仅论文 · 训练</b><span>流匹配监督、Eq.3 联合 guidance 蒸馏、Eq.9 PSR、Eq.10 rollout DMD 均没有可执行的训练入口/优化器/teacher/aux denoiser。README:L32-L35 明说训练代码与数据集构建工具 future update。全部训练数字（Table 1–5 等）属于作者系统，不属于本仓库能复跑的实验。</span></div>
          <div class="boundary gap"><b>边界 · 参考条件</b><span>论文强调 posed reference frames，Table 4 评估其大幅收益；但 <code>driverender/dataset.py:L161-L195</code> 把 RealityView 类型的 <code>history_video</code> 设为 None，<code>rollout.generate:L91-L104</code> 的 reference_indices 因而为空；<code>realityview.streaming.pipeline.generate</code> 传 fixed_prompt=PROMPT 并走这条路径。因此官方 RealityView 预览没有论文中的 R 流；lane-change 输入若提供 frames_src/source_cam_c2w 才有 R 流。<b></b></span></div>
          <div class="boundary code"><b>工程加分 · 非论文公式</b><span>官方 README 还明确列出：自动 attention 选择（FA3→FA2→SDPA）、fused RoPE、torch.compile+CUDA Graph 默认、缓存 text K/V 与点云/history/ref embedding、末层只算目标 video 查询、下一窗预取、跨窗 VAE cache、可选 LightVAE 2.1、投影 cache 与并行投影、Pi3X RoPE cache。这些不在论文的架构/公式里，但直接影响实际速度/显存。source: README.md:L286-L317, acceleration.py, streaming/rope.py。</span></div>
          <div class="boundary"><b>本地副本 · 非上游缺陷</b><span>本机 outer repository 与内层嵌套 clone 因 Windows 大小写不敏感导致路径合并；逐文件 SHA 比对显示根层重复文件与包内副本一致。报告统一引用 canonical package 路径 <code>...\DriveRender\driverender\...</code> 和 outer <code>...\DriveRender-official\realityview\...</code>。不要把这也当作论文/代码 discrepancy。</span></div>
        </div>
        <div class="callout"><b>一句话总结官方发布边界：</b>代码给你“完整模型的推理 + 强大的几何/预览工程”，但没有给你“重新训练出这个模型的训练器”。因此任何想超过官方预览质量的路线，要么补训练代码/数据配方，要么先找到官方未启用的条件入口（如参考图）做受控增量；仅靠推理层小技巧，上限已被我们 V19–V22 的实测反复撞到。</div>
      </div>
    </section>
    """

    plan = f"""
    <section class="chapter alt" id="plan">
      <div class="paper-wrap">
        {section_head("08", "OUR MOVE / 回到自己的工程", "现在最该补的不是第 23 个输出头", "读透官方之后，我们的工程问题变得具体：先校准比较基线，再统一几何与参考入口，然后才值得投入可训练核心与真实评估。以下排序按“先排除错误结论，再做高杠杆工作”的依赖关系给出。")}
        <div class="plan-intro">
          <div>
            <p class="lead">我们的 V1–V22 已经把一条很长的路走过：逆向单图、几何修正、官方对齐、一步 LoRA、短窗因果、在线调度、PSR 输出层头。但对照官方可见，最大的差距不再是某个层能不能省，而是<b>系统级训练与条件使用</b>：官方用全量监督流匹配 + 三阶段蒸馏训练出 1.3B/14B 权重；我们的 V20 只有一个 <code>64×1536=98,304</code> 参数的输出矩阵，V21 三头合计也只有 <code>294,912</code> 个可训练参数（约占 1.493B 主干的 0.02%），主干全冻结；V22 又证明把它塞回两步首步并不划算。</p>
            <p>同时，<b>我们之前跟“官方适配版”的赛跑并不完全公平</b>：<code>rvr/official/v15.py</code> 到 <code>official_v12.load_pipe</code> 直接构建自己的 DiT/VAE 推理路径，没有调用官方 <code>driverender.loading.load_pipeline</code> 的 <code>configure_dit/configure_vae</code>，因此没有继承 fused RoPE、compile、CUDA Graph、channels-last、text KV/point cache 等默认优化。下一步继续优化模型之前，先把参照系校准。</p>
          </div>
          <aside class="plan-rule"><h4>本轮读完之后的工作规则</h4><ol>
            <li><b>先验基线，后谈加速</b>：任何“我们更快/更接近官方”的结论必须先列清楚运行的是谁的代码、有哪些优化开关。</li>
            <li><b>先统一，不平行造轮子</b>：官方 RealityView 的几何/流式是可复用地基，我们的自定义路径只保留经对照证明必要的差异。</li>
            <li><b>先补条件，再堆头</b>：R 流和侧向参考有论文与自研证据支持；线性输出层不是替代训练。</li>
            <li><b>先建训练/评测闭环，再宣布进步</b>：没有独立路线、真实前摄、长时和多指标前，任何数字不能默认进 README。</li>
            <li><b>实时另算账</b>：离线 FPS、写出播放 fps、端到端 P95 是三件事。</li>
          </ol></aside>
        </div>
        <div class="action-grid">
          <article class="action p0"><div class="action-top"><span class="action-id">A1</span><span class="prio">P0 · 先做，立刻</span></div><h3>重新校准基线：跑官方完整运行时，不再只跑旧适配器</h3>
            <p>把官方 canonical 包按 README 的默认参数跑一轮，和我们的 320×192 适配层分开报告。此任务不改模型，只消除错误比较。</p>
            <ul><li>用 commit 1179cbd 的 <code>driverender.loading.load_pipeline</code>/<code>driverender.cli</code>，记录 compile/fused RoPE/CUDA Graph/attention backend/VAE 选项。先分别测“冷启动编译开销”和“预热稳态”。</li>
            <li>官方原生 832×480（如 3060 能承受）单列；我们的 320×192 适配版若沿用官方组件，称“自研紧凑适配”，不要称官方性能。</li>
            <li>同一品川/同种子/三轮轮换，报告总秒数、首帧、峰值显存、是否启用优化。能额外跑 <code>realityview.streaming --dry-run</code> 或 17 帧 fast case，记录预处理与生成分段。</li></ul>
            <div class="gate"><b>GATE</b>　产出一张可复现的官方完整运行时 vs 自研适配表；若 V21 一步的“18.5% 更快”消失，立即更新 README/atlas 的结论和标题，不能保留旧口号。</div></article>
          <article class="action p0"><div class="action-top"><span class="action-id">A2</span><span class="prio">P0 · 先做，立刻</span></div><h3>统一到官方几何/流式引擎，收缩自研重复代码</h3>
            <p>官方离线 <code>prepare/render</code> 已实现 Eq.2、洞筛选、车辆合成、Pi3X/GMOS-S/LiDAR/exposure；官方 <code>streaming</code> 另有 worker/cache/prefetch 工程骨架，但它关闭 Eq.2 与 GMOS。两者都可复用，但必须分别建基线，不能再维护一套不兼容的第三条几何路径。</p>
            <ul><li><b>先决定质量基线是谁：</b>离线 <code>realityview.prepare/render</code> 默认启用完整 Eq.2 跨帧补洞；<code>realityview.streaming</code> 在 <code>streaming/__main__.py:L71</code> 强制 <code>coverage_warping=False</code>，只做逐时间戳独立投影。两者是不同条件，必须分别建立基线，不能都标“官方几何”。生产评估先采用我们真正要比较的那一条；自研研究投影只做 ablation。</li>
            <li>锁定同一 prepared scene，比较官方原始投影/掩码/相机 ray 与我们 V15 输入的差异；确认哪些损失是几何、哪些是生成。</li>
            <li>用官方 cache 配置签名的思路管理我们离线缓存；源数据/权重改动后不复用陈旧投影。</li></ul>
            <div class="gate"><b>GATE</b>　同一段已准备片段的 camera pose/intrinsics/mask/ray 逐像素/数值对齐；旧报告需要注明是否基于旧几何；新实验只用统一后的几何基线。</div></article>
          <article class="action p1"><div class="action-top"><span class="action-id">A3</span><span class="prio">P1 · 最高性价比差异化</span></div><h3>把参考条件做成因果可控的输入：侧向源图 + 各自射线，而非离线窗尾</h3>
            <p>论文 Table 4 与我们的 V15 对照都指向参考图有价值；但官方 RealityView 预览没启用 R 流，而我们的旧实验用了窗首尾未来帧，不是可部署的实时输入。</p>
            <ul><li>参考帧只取当前/过去时间戳，来自前摄与 B 柱等独立视角；按自己的 intrinsics/cam_c2w 生成 Plücker rays，用官方 <code>encode_references</code> 的“一图一 latent”语义。</li>
            <li>先离线消融：无参考 vs 因果前摄参考 vs 因果侧向参考 vs 旧离线窗尾参考；报告真实前摄留出 LPIPS/MAE/边缘与跟车旁车人工标注。</li>
            <li>若分布改变，则用这些因果参考重新训练适配/学生，而不是直接把离线 V21 头拿来硬套。</li></ul>
            <div class="gate"><b>GATE</b>　在独立真实前摄上单调改善、无未来输入；跟车验收集超车/护栏/夜间旁车失车与重影下降；同时保留无参考对照。</div></article>
          <article class="action p1"><div class="action-top"><span class="action-id">A4</span><span class="prio">P1 · 真正攻坚</span></div><h3>从输出层迈向可训练的 DiT 核心：先监督流匹配，再 PSR，最后才自回放 DMD</h3>
            <p>官方训练未开源，但论文给出了足够配方。不要一上来复刻 Eq.10；先做能稳定学到东西的最小训练闭环。</p>
            <ul><li>第一阶段：冻结 VAE 与文本编码器，只用 teacher forcing 训练一个窗口的 flow matching 残差；从冻结主干上训练 rank 较大的 LoRA / 更多层或整块，而不是只有最后线性头；用独立路线验证。</li>
            <li>第二阶段：在相同嵌套噪声区间实现 Eq.9 PSR，用 2 步教师蒸到 1 步；保存每个阶段初始化，记录 2→1 的训练量。第三阶段才实现双向教师与辅助去噪器的 3 窗 rollout DMD。</li>
            <li>数据先扩展：独立训练/验证路线、日夜/超车/转弯分层；如果拿不到成千上万条序列，就明确把目标定为有监督 LoRA 而不是复现 78,876 条训练。</li></ul>
            <div class="gate"><b>GATE</b>　训练脚本可重复、loss 在固定路线外泛化、至少三种子/独立日夜间路线；先在 2 个固定窗口上赢过 V21 线性头，再谈部署。任何代理 DMD 不冒名论文 Stage 3。</div></article>
          <article class="action p1"><div class="action-top"><span class="action-id">A5</span><span class="prio">P1 · 无它则无法判断</span></div><h3>评测升级：把“像教师/像官方”与“像真实”彻底分开</h3>
            <p>论文用的 FID/FVD/IQ/NTA/NTL/CLIP-V 与相机轨迹误差；我们现有跟车评测主要是对官方/教师的 MAE、边缘 F1、LPIPS，且路线曾参与选型。</p>
            <ul><li>建立真正的独立跟车验收集（超车、护栏、树、转弯、夜间）；逐帧人工标注失车、错误车形、重影、车道线偏移、旁车身份；像 V15 对真实前摄一样保留实拍留出。</li>
            <li>补运动/轨迹指标：MegaSaM 等估生成相机轨迹 RErr/TErr，或静态地标世界坐标漂移；补长时 50/152 帧和 60 秒滚动误差。</li>
            <li>FID/FVD 只在样本足够时报告，并注明样本量；小样本仍保留人工标注与 LPIPS/MAE/edge 分层，不用单一平均值决定上线。</li></ul>
            <div class="gate"><b>GATE</b>　每次版本提交固定 scorecard：真实前摄（LPIPS/MAE/corners）、独立跟车人工事件、时间误差、长时漂移、速度/首帧/峰值；路线泄漏一票否决。</div></article>
          <article class="action p2"><div class="action-top"><span class="action-id">A6</span><span class="prio">P1–P2 · 工程交付</span></div><h3>实时与长时：借官方流式编排，但自己测端到端账本</h3>
            <p>官方 <code>realityview.streaming</code> 给了可借鉴的工程结构：重建与生成分进程、持久化 cache、预取、VAE graph；但它仍是窗口级批处理，不能自动变成交互实时。</p>
            <ul><li>先把官方 cache/prefetch/VAE cache 的结构接进我们自己的场景；测采集→投影→生成→显示 P50/P95/最大延迟、队列深度、新图/秒、重复帧/丢弃率。</li>
            <li>再做因果短窗学生：真实采样间隔、丢帧、历史预测误差进训练；保留无未来参考、无未来几何的约束。</li>
            <li>带标定位姿连续 60 秒，统计地标重投影漂移、车辆断轨与重连；先争取稳定 5 张新图/秒，再评估 10–20 张/秒。</li></ul>
            <div class="gate"><b>GATE</b>　离线吞吐/显示刷新/端到端新图率分表；没有连续 60 秒、P95 与最长停顿，不使用“实时”二字。</div></article>
        </div>
        <div class="next-step"><div class="big">先做<br>A1→A2</div><div><h3>下一步（建议 3–5 个工作日内）</h3><p>不要立刻再开一条模型训练线。先完成 A1/A2，得到真正的官方完整运行时与统一几何的固定基线；它们会决定 A3/A4 的收益是真实还是被旧基线制造出来的错觉。</p><ul><li>把本页 A1/A2 写成 <code>TODO.md</code> 的 P0 检查项；每个结果落到 <code>benchmarks/</code> 与一张新对照表。</li><li>若官方完整运行时在 3060 上因编译/显存不可跑，保留失败记录和错误堆栈，不以旧适配数字替代官方基线。</li><li>第一阶段先跑 V15/V21 固定样例，不动模型权重；只测，不改默认。完成门槛后才允许申请/投入 GPU 天的训练任务。</li></ul></div></div>
        <div class="callout good"><b>最值得坚持的自研路线：</b>不是重新实现官方已经做好的 Pi3X 投影或 DiT，而是将我们已有的真实道路数据与评测积累，集中投入到“官方 RealityView 预览未启用的因果侧向参考 + 真正可训练的学生 + 独立评测”。这条路线既与论文的科学主张一致，又能产生区别于官方仓库的可验证增量。</div>
      </div>
    </section>
    """

    sources = r"""
    <section class="chapter" id="sources">
      <div class="paper-wrap">
        __SOURCES_HEAD__
        <div class="source-index">
          <a class="source-card" href="../docs/official/paper-reading.md"><b>论文 v3 逐章精读档</b><small>问题、方法、10 个公式、训练配置、主表与附录、数字口径与未报告项。</small><span>docs/official/paper-reading.md · paper-facts.json</span></a>
          <a class="source-card" href="../docs/official/code-geometry.md"><b>官方 RealityView 几何源码读本</b><small>render/prepare/vehicle/trajectory/streaming/preprocessing 的逐行功能、形状与约定。</small><span>docs/official/code-geometry.md · code-geometry.json</span></a>
          <a class="source-card" href="../docs/official/code-generator.md"><b>官方 DiT/VAE/rollout 源码读本</b><small>四流张量、RoPE/Plücker、window_plan、VAE cache、采样器、加载与运行时。</small><span>docs/official/code-generator.md · code-generator.json</span></a>
          <a class="source-card" href="../docs/official/release-and-gaps.md"><b>发布完整性与差异审计</b><small>论文声明↔发布代码状态、训练缺席、README 限制、评测口径与风险。</small><span>docs/official/release-and-gaps.md · release-and-gaps.json</span></a>
          <a class="source-card" href="../docs/official/our-improvement-plan.md"><b>自研工程改进计划</b><small>A1–A6 优先级、动作、验收门、依赖和本轮不做事项。</small><span>docs/official/our-improvement-plan.md</span></a>
          <a class="source-card" href="paper_code/svg/README.md"><b>15 张动态 SVG 说明</b><small>每图内容、数据来源、动画与校验规则、生成器命令。</small><span>reports/paper_code/svg/README.md</span></a>
          <a class="source-card" href="12-atlas.html"><b>自研版本通史 V1–V21 + V22</b><small>我们自己的 21 个版本、完整视频/截图、逐版 SVG 与基准数据。</small><span>reports/12-atlas.html</span></a>
          <a class="source-card" href="../TODO.md"><b>持续更新 TODO</b><small>已经完成的 V22、当前 P0/P1 清单与本报告新增动作。</small><span>../TODO.md</span></a>
          <a class="source-card" href="../paper.txt"><b>论文提取文本</b><small>由官方 DriveRender.pdf 同 SHA 拷贝提取，1642 行；本报告所有论文行号引用以它为准。</small><span>../paper.txt · paper.pdf · driverender_github/DriveRender.pdf</span></a>
        </div>
        <h3>如何引用本报告的代码出处</h3>
        <p>为了让每一段解释都可复核，本页在每张图下和章节末尾标注了 <code>paper.txt:Lx-Ly</code>、<code>driverender/...</code>、<code>realityview/...</code> 等出处。点击带虚线的出处标签会复制原始引用串到剪贴板（本地 file:// 若禁止剪贴板则显示 title 提示）。</p>
        <div class="callout"><b>声明：</b>本报告是对公开论文与公开参考仓库的独立阅读，不代表作者官方声明；对我们自研工程的建议由本团队基于证据提出，未修改或重新训练官方权重。报告中的论文实验数字是论文作者报告，不是本机实测；我们自己的实验数字在 reports/12-atlas.html 与 docs/atlas/ 中另列。</div>
      </div>
    </section>
    """.replace("__SOURCES_HEAD__", section_head("09", "SOURCES / 回到原始证据", "所有结论都能回到一行论文或一行源码", "本页将论文与官方代码的阅读笔记、图形源文件、自研工程资料分开列出。阅读任何二级总结前，先打开对应原始证据。"))

    return hero + scope + architecture + geometry + dit + inference + training + experiments + gaps + plan + sources


def build():
    css = (SRC / "paper_code.css").read_text(encoding="utf-8")
    js = (SRC / "paper_code.js").read_text(encoding="utf-8")
    body = build_body()
    nav = r"""
    <header class="paper-site-header"><div class="inner">
      <a class="paper-brand" href="#top"><span class="mark"><span class="p">PA</span><span class="c">CO</span></span><span>DRIVE RENDER<small>PAPER × CODE / CLOSE READING</small></span></a>
      <nav class="paper-nav" aria-label="本报告目录"><a href="#scope">边界</a><a href="#architecture">架构</a><a href="#geometry">几何</a><a href="#dit">DiT</a><a href="#inference">推理</a><a href="#training">训练</a><a href="#experiments">实验</a><a href="#gaps">差异</a><a href="#plan">自研行动</a><a href="#sources">出处</a></nav>
    </div></header>"""
    footer = r"""
    <footer class="paper-footer"><div class="paper-wrap inner"><div><b>DRIVE RENDER · PAPER × CODE CLOSE READING</b><br>官方论文 arXiv:2611.40556v3 · 官方参考代码 1179cbd · 自研工程 F:\\AgenticRobot\\DriveRender。离线 HTML；无外部字体、脚本、CDN 或模型调用。</div><div><a href="#top">返回顶部 ↑</a> · <a href="../README.md">README</a> · <a href="12-atlas.html">自研版本通史</a> · <a href="../TODO.md">TODO</a></div></div></footer>
    <a class="paper-top" href="#top" aria-label="返回顶部">↑</a>"""
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="DriveRender 论文 v3 与官方开源代码逐章逐行精读：几何条件、四流 DiT、自回归推理、三阶段蒸馏训练、实验证据、发布边界与自研工程改进路线。">
<title>DriveRender 论文 × 官方代码精读 · 从 Eq.1 到 rollout.py</title>
<style>{css}</style>
</head>
<body>
<a class="paper-skip" href="#scope">跳到正文</a><div id="paper-progress" aria-hidden="true"></div>
{nav}{body}{footer}<script>{js}</script>
</body></html>"""
    OUT.write_text(document, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes); diagrams found: {len(list(SVG.glob('*.svg')))}")


if __name__ == "__main__":
    build()
