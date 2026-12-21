#!/usr/bin/env python3
"""Build the durable DriveRender V1–V21 atlas without any network or model calls.

Inputs are the source-grounded timeline written by the archive pass, the
per-version media manifest and the original benchmark JSON files.  The output
is one static HTML file with relative links so that it opens directly from disk.
"""

from __future__ import annotations

import html
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/12-atlas.html"
SRC = ROOT / "reports/src"


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def numeric_id(value) -> int:
    match = re.search(r"(\d+)", str(value))
    if not match:
        raise ValueError(f"Missing version number in {value!r}")
    return int(match.group(1))


def load_timeline():
    raw = load_json(ROOT / "docs/atlas/timeline.json")
    if isinstance(raw, list):
        entries, official = raw, None
    else:
        entries = raw.get("entries") or raw.get("versions") or raw.get("items") or []
        official = raw.get("official")
    official_entry = next(
        (e for e in entries if str(e.get("id", "")).lower().startswith("official")), None
    )
    official = official or official_entry
    versions = [e for e in entries if e is not official and re.search(r"\d+", str(e.get("id", "")))]
    versions.sort(key=lambda e: numeric_id(e.get("id")))
    ids = [numeric_id(e.get("id")) for e in versions]
    if ids != list(range(1, 22)):
        raise ValueError(f"Expected V1–V21 exactly once, got {ids}")
    if not official:
        raise ValueError("Official implementation entry missing")
    return official, versions


def normalize_version(value) -> str:
    n = numeric_id(value)
    return f"V{n:02d}"


def load_media():
    raw = load_json(ROOT / "reports/atlas_media/manifest.json")
    if isinstance(raw, list):
        seq = raw
    else:
        seq = raw.get("versions") or raw.get("entries") or raw.get("items")
        if seq is None:
            seq = [
                v
                for k, v in raw.items()
                if re.fullmatch(r"[vV]\d+", str(k)) and isinstance(v, dict)
            ]
    found = {}
    for item in seq:
        key = item.get("version") or item.get("id") or item.get("v")
        if key is None:
            continue
        try:
            found[normalize_version(key)] = item
        except ValueError:
            continue
    missing = [f"V{i:02d}" for i in range(1, 22) if f"V{i:02d}" not in found]
    if missing:
        raise ValueError(f"Media manifest lacks {missing}")
    return found


def clean_title(entry) -> str:
    title = str(entry.get("title", "")).strip()
    return re.sub(r"^\s*(?:V\d+|官方(?:实现)?)\s*[·:：\-—]\s*", "", title)


def display_title(entry) -> str:
    """Keep headings readable; the full title stays available as a tooltip."""
    return re.split(r"[：（(]", clean_title(entry), maxsplit=1)[0].strip()


def text_of(value) -> str:
    if isinstance(value, dict):
        label = value.get("label") or value.get("name") or value.get("path") or ""
        detail = value.get("detail") or value.get("why") or value.get("value") or ""
        return f"{label}：{detail}".strip("：") if label or detail else json.dumps(value, ensure_ascii=False)
    return str(value)


def field(entry, *names, default=""):
    for name in names:
        if name in entry and entry[name] not in (None, "", []):
            return entry[name]
    return default


def path_link(path, label=None):
    value = str(path).strip()
    label = label or value
    if value.startswith("official:") or value.startswith("paper.txt"):
        return f"<code>{esc(label)}</code>"
    pure = value.split(":", 1)[0].strip()
    anchor = ""
    if "#" in pure:
        pure, anchor = pure.split("#", 1)
        anchor = "#" + anchor
    candidate = ROOT / pure
    if candidate.exists() and not re.search(r"[\n\r]", pure):
        return f'<a href="../{esc(pure + anchor)}">{esc(label)}</a>'
    return f"<code>{esc(label)}</code>"


def render_evidence(entry):
    rows = []
    for ev in as_list(field(entry, "evidence", "sources")):
        if isinstance(ev, dict):
            path = ev.get("path") or ev.get("file") or ev.get("source") or ""
            note = ev.get("what") or ev.get("label") or ev.get("note") or ev.get("lines") or ""
            if path:
                rows.append(path_link(path, f"{path}{(' · ' + str(note)) if note else ''}"))
            else:
                rows.append(f"<code>{esc(text_of(ev))}</code>")
        else:
            rows.append(path_link(ev))
    if not rows:
        return ""
    return (
        '<div class="evidence"><details><summary>证据与代码入口</summary>'
        f'<div class="ev-body">{"".join(rows)}</div></details></div>'
    )


def render_pipeline(entry):
    steps = []
    for i, step in enumerate(as_list(field(entry, "pipeline", "steps")), 1):
        if isinstance(step, dict):
            label = step.get("label") or step.get("name") or f"步骤 {i}"
            detail = step.get("detail") or step.get("text") or ""
            kind = step.get("kind") or ""
        else:
            label, detail, kind = f"步骤 {i}", str(step), ""
        tag = f" · {esc(kind)}" if kind else ""
        steps.append(
            '<div class="pipe-step"><span class="pn">'
            f"{i:02d}</span><div><b>{esc(label)}</b><span>{esc(detail)}{tag}</span></div></div>"
        )
    return f'<div class="pipeline">{"".join(steps)}</div>' if steps else ""


def render_metrics(entry):
    cards = []
    for m in as_list(field(entry, "key_metrics", "metrics")):
        if isinstance(m, dict):
            name = m.get("name") or m.get("metric") or m.get("label") or ""
            value = m.get("value", "")
            unit = m.get("unit", "")
            qualifier = m.get("qualifier") or m.get("note") or m.get("caveat") or ""
        else:
            name, value, unit, qualifier = "", str(m), "", ""
        value = str(value)
        unit = str(unit)
        value_html = esc(value) + (
            f'<span class="unit">{esc(unit)}</span>'
            if unit and unit.lower() not in value.lower()
            else ""
        )
        cards.append(
            f'<div class="metric"><strong>{value_html}</strong><small>{esc(name)}</small>'
            f'<span>{esc(qualifier)}</span></div>'
        )
    return f'<div class="metric-row">{"".join(cards)}</div>' if cards else ""


def render_list(values, cls="limits"):
    items = [text_of(x) for x in as_list(values)]
    if not items:
        return ""
    lis = "".join(f"<li>{esc(item)}</li>" for item in items)
    return f'<ul class="{cls}">{lis}</ul>'


def eras():
    return [
        dict(no="01", name="复现与多路", range="V1–V2", start=1, end=2,
             text="先让论文权重在单张图上跑通，再把同步的多路行车影像投到同一个虚拟跟车机位。"),
        dict(no="02", name="尺度、几何与吞吐", range="V3–V6", start=3, end=6,
             text="把车速、深度和历史放进同一尺度，去掉会复制树梢的镜像，并第一次把生成速度拆开测。"),
        dict(no="03", name="车辆交接与一步学生", range="V7–V10", start=7, end=10,
             text="尝试让旁车从前摄驶入侧摄时不丢失，同时训练能把两步教师压成一步的学生。"),
        dict(no="04", name="对齐官方、蒸馏与因果化", range="V11–V16", start=11, end=16,
             text="回到作者源码对齐几何、掩码、射线与采样；尝试 DMD 和只预测当前潜帧的短窗。"),
        dict(no="05", name="实时交付、长历史与跟车", range="V17–V21", start=17, end=21,
             text="分别统计浏览器新图、离线整窗与长停顿，并在真实跟车机位上拟合首窗和续窗的输出层。"),
    ]


def era_for(n):
    return next(e for e in eras() if e["start"] <= n <= e["end"])


def fair_benchmark():
    perf = load_json(ROOT / "benchmarks/compare21.json")
    cases = load_json(ROOT / "benchmarks/v21.json")["cases"]
    names = [
        ("plain", "官方两步 · 无额外源图", "baseline"),
        ("teacher", "V15 两步 · 加源图", ""),
        ("v20", "V20 一步", ""),
        ("v21", "V21 一步 · 跟车残差", "highlight"),
        ("v21_then_teacher", "V21 一步接两步 · 混合", ""),
    ]
    rows = {}
    for key, label, cls in names:
        group = perf["times"][key]
        total = statistics.median(r["seconds"] for r in group)
        first = statistics.median(r["first"] for r in group)
        rows[key] = dict(label=label, cls=cls, seconds=total, first=first,
                         fps=perf["frames"] / total,
                         peak=statistics.median(r["peak_mib"] for r in group),
                         mae=0.0, edge=1.0)
        if key != "plain":
            rows[key]["mae"] = statistics.mean(
                d[key]["vs_plain"]["mae"] for d in cases.values()
            )
            rows[key]["edge"] = statistics.mean(
                d[key]["vs_plain"]["edge"] for d in cases.values()
            )
    base = rows["plain"]
    for row in rows.values():
        row["time_delta"] = (row["seconds"] / base["seconds"] - 1) * 100
        row["first_delta"] = (row["first"] / base["first"] - 1) * 100
        row["fps_delta"] = (row["fps"] / base["fps"] - 1) * 100
        row["speedup"] = base["seconds"] / row["seconds"]
    return rows, perf, cases


def fmt_pct(value):
    return "基准" if abs(value) < 1e-9 else f"{value:+.1f}%"


def render_fair_table(rows):
    out = []
    for key, r in rows.items():
        if key == "plain":
            quality1, quality2, delta = "基准", "基准", "基准"
        else:
            quality1 = f'{r["mae"]:.2f}'
            quality2 = f'{r["edge"]:.4f}'
            delta = (
                f'{r["seconds"]:.3f} s'
                f'<span class="tag">{"快" if r["time_delta"] < 0 else "慢"} {abs(r["time_delta"]):.1f}%</span>'
            )
        out.append(
            f'<tr class="{r["cls"]}"><td>{esc(r["label"])}</td><td>{quality1}</td>'
            f'<td>{quality2}</td><td>{delta}</td><td>{r["seconds"]:.3f}</td>'
            f'<td>{r["fps"]:.2f}</td><td>{r["first"]:.3f}</td><td>{r["peak"]:.0f}</td></tr>'
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>同一 320 × 192 · 37 帧 · 品川</th>'
        "<th>对官方 MAE ↓</th><th>对官方边缘 F1 ↑</th><th>总耗时相对官方</th>"
        "<th>总耗时 s ↓</th><th>离线生成 FPS ↑</th><th>首帧 s ↓</th><th>峰值 MiB</th>"
        f'</tr></thead><tbody>{"".join(out)}</tbody></table></div>'
    )


def render_tradeoff_svg(rows):
    # A hand-built, labelled scatter; no external chart runtime is needed.
    w, h = 780, 370
    left, right, top, bottom = 66, 28, 42, 58
    xmin, xmax, ymin, ymax = 4.0, 6.0, 0.0, 18.0
    px = lambda x: left + (x - xmin) / (xmax - xmin) * (w - left - right)
    py = lambda y: top + (1 - (y - ymin) / (ymax - ymin)) * (h - top - bottom)
    colors = {"plain": "#738b86", "teacher": "#087d70", "v20": "#cf7b24",
              "v21": "#c8543f", "v21_then_teacher": "#6451a6"}
    labels = {"plain": "官方两步", "teacher": "V15 两步加源图", "v20": "V20 一步",
              "v21": "V21 一步", "v21_then_teacher": "V21 混合"}
    parts = [
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-labelledby="trade-title trade-desc">',
        '<title id="trade-title">37 帧总耗时与对官方输出 MAE 的权衡</title>',
        '<desc id="trade-desc">横轴为品川 37 帧总耗时秒数，纵轴为与官方两步无源图输出的 RGB 平均绝对差。'
        '越靠左下越快且越接近官方，但没有任何自研点同时在两项超过官方参考。</desc>',
    ]
    for val in (0, 5, 10, 15, 18):
        y = py(val)
        parts.append(f'<line x1="{left}" x2="{w-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#d9ded3" stroke-width="1"/>')
        parts.append(f'<text x="{left-11}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#627977">{val:.0f}</text>')
    for tick in range(5):
        val = xmin + (xmax - xmin) * tick / 4
        x = px(val)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{h-bottom}" stroke="#e5e8de" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{h-bottom+20}" text-anchor="middle" font-size="11" fill="#627977">{val:.1f}</text>')
    parts.append(f'<line x1="{left}" x2="{left}" y1="{top}" y2="{h-bottom}" stroke="#516c68" stroke-width="1.2"/>')
    parts.append(f'<line x1="{left}" x2="{w-right}" y1="{h-bottom}" y2="{h-bottom}" stroke="#516c68" stroke-width="1.2"/>')
    parts.append(f'<text x="{left}" y="15" font-size="11" fill="#627977">对官方输出 RGB MAE（0–255）↓ 越接近官方越好</text>')
    parts.append(f'<text x="{(left+w-right)/2:.1f}" y="{h-11}" text-anchor="middle" font-size="11" fill="#627977">37 帧总耗时（s）→ 右为更慢</text>')
    # The official reference sits on the MAE=0 baseline, hence its dot is at y=0.
    offset = {
        "plain": (-8, -12, "end"), "teacher": (-12, -7, "end"),
        "v20": (-11, 1, "end"), "v21": (12, -5, "start"),
        "v21_then_teacher": (0, -17, "middle"),
    }
    for key, r in rows.items():
        x, y, col = px(r["seconds"]), py(r["mae"]), colors[key]
        rad = 8 if key in ("plain", "v21") else 6
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" stroke="#fffdf7" stroke-width="2"/>')
        dx, dy, anchor = offset[key]
        parts.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="{anchor}" font-size="12" font-weight="700" fill="{col}">{esc(labels[key])}</text>')
        if key not in ("plain", "v21_then_teacher", "v20", "v21"):
            parts.append(f'<text x="{x+dx:.1f}" y="{y+dy+15:.1f}" text-anchor="{anchor}" font-size="10.5" fill="#627977">{r["seconds"]:.2f}s · MAE {r["mae"]:.2f}</text>')
    # Put the reading key in the empty lower-right corner, away from V20/V21.
    lx, ly = w - right - 224, h - bottom - 57
    parts.append(f'<rect x="{lx}" y="{ly}" width="212" height="44" rx="3" fill="#fffdf7" stroke="#d9ded3"/>')
    parts.append(f'<text x="{lx+11}" y="{ly+17}" font-size="11" fill="#254546" font-weight="700">左上更好：更快、误差更小</text>')
    parts.append(f'<text x="{lx+11}" y="{ly+33}" font-size="10" fill="#627977">V21 一步/混合离官方仍有明显距离</text>')
    parts.append("</svg>")
    return "".join(parts)


def media_rel(item, *keys):
    for key in keys:
        value = item.get(key)
        if value:
            value = str(value).replace("\\", "/")
            if value.startswith("reports/"):
                value = value[len("reports/"):]
            return value
    return ""


def badge_class(status):
    if "embedded" in status:
        return "embedded"
    if "missing" in status or "none" in status:
        return "missing"
    if "historic" in status:
        return "historic"
    return ""


def render_media(media, title):
    status = str(media.get("provenance_status") or media.get("status") or "").lower()
    video = media_rel(media, "delivered_video", "clip", "video")
    shot = media_rel(media, "delivered_shot", "shot", "poster")
    exists_video = bool(video) and (ROOT / "reports" / video).exists()
    exists_shot = bool(shot) and (ROOT / "reports" / shot).exists()
    status_label = {
        "hist_existing": "历史原始产物",
        "historic_existing": "历史原始产物",
        "embedded_extracted": "旧报告内嵌资料提取",
        "derived_web_copy": "历史产物 · 网页转码副本",
        "missing": "未找到可归属的历史视频",
    }.get(status, status or "证据副本")
    desc = media.get("description") or ""
    if exists_video:
        poster = f' poster="{esc(shot)}"' if exists_shot else ""
        video_html = (
            '<div class="video-shell"><video controls muted playsinline preload="none"'
            f'{poster} aria-label="{esc(title)} 视频证据"><source src="{esc(video)}" type="video/mp4">'
            "当前浏览器不支持 HTML5 视频，可直接打开同目录下的 MP4 文件。</video>"
            f'<div class="video-meta"><b>▶ {esc(title)}</b>　{esc(desc)}</div></div>'
        )
    else:
        video_html = (
            '<div class="media-empty"><b>历史画面缺口</b><br>'
            f"{esc(desc or '未找到能可靠归属该版本的真实视频；不以新版重跑冒充历史结果。')}"
            "</div>"
        )
    if exists_shot:
        shot_caption = media.get("shot_description") or "从对应历史视频提取的关键帧，或该版本当时保存的截图。"
        shot_html = (
            '<figure class="shot"><a href="' + esc(shot) + '" target="_blank" rel="noopener">'
            f'<img src="{esc(shot)}" alt="{esc(title)} 截图" loading="lazy"></a>'
            f"<figcaption>{esc(shot_caption)}</figcaption></figure>"
        )
    else:
        shot_html = '<div class="media-empty">未找到对应截图。</div>'
    reasons = []
    if media.get("source_video"):
        reasons.append(f'来源 <code>{esc(media["source_video"])}</code>')
    if media.get("duration_s") is not None:
        reasons.append(f'时长 {float(media["duration_s"]):.1f} s')
    if media.get("poster_time_s") is not None:
        reasons.append(f'截图时刻 {float(media["poster_time_s"]):.1f} s')
    if media.get("is_comparison") is not None:
        reasons.append("多版并排对照" if media["is_comparison"] else "该版单画面/自身对照")
    tech = " · ".join(reasons)
    fps_note = media.get("fps_note") or ""
    fps_html = f'<p class="footnote"><b>播放速度：</b>{esc(fps_note)}</p>' if fps_note else ""
    return (
        '<div class="media"><div class="media-main"><div class="media-title">'
        f'<h4>视频效果 · {esc(title)}</h4><span class="badge {badge_class(status)}">{esc(status_label)}</span>'
        f"</div>{video_html}"
        + (f'<p class="footnote">{tech}</p>' if tech else "")
        + fps_html
        + f'</div><div>{shot_html}</div></div>'
    )


def render_era_overview(versions):
    blocks = []
    for era in eras():
        chips = []
        for v in versions:
            n = numeric_id(v["id"])
            if era["start"] <= n <= era["end"]:
                chips.append(
                    f'<a href="#v{n:02d}">V{n} · {esc(clean_title(v))}</a>'
                )
        blocks.append(
            f'<article class="era"><div class="n">{era["no"]}</div>'
            f'<div><h3>{esc(era["name"])}</h3><div class="years">{era["range"]}</div></div>'
            f'<div class="era-body"><p>{esc(era["text"])}</p><div class="era-links">{"".join(chips)}</div></div></article>'
        )
    return "".join(blocks)


def render_official(official):
    pipeline = render_pipeline(official)
    metrics = render_metrics(official)
    limits = render_list(field(official, "limits", "limitations"))
    failures = render_list(field(official, "failure_modes"))
    evidence = render_evidence(official)
    changes = render_list(field(official, "changes", "principles"), "change-list")
    thesis = official.get("thesis") or ""
    problem = official.get("problem") or ""
    inherited = official.get("inherited") or ""
    lead = ""
    if problem:
        lead += f'<p class="quote">{esc(problem)}</p>'
    if thesis:
        lead += f"<p>{esc(thesis)}</p>"
    return f"""
    <div class="official-lead">
      <div>{lead or '<p>DriveRender 把同步行车影像、相机位姿与深度先投到虚拟机位，再用视频扩散模型补全新视角的空白。</p>'}</div>
      <div class="official-callout">
        <div><small>RUNS IN THE PUBLIC REPO</small><b>可运行的推理侧</b><span>RealityView 投影与预处理、流式窗口、作者 DiT、Wan VAE、Euler / dmd 采样分支与深度锚点评测。</span></div>
        <div><small>PAPER ONLY, NOT RELEASED</small><b>论文训练框架</b><span>监督流匹配、联合引导与逐级减步蒸馏、几何锚定自回放 DMD、双向教师。公开仓库没有完整训练脚本与状态。</span></div>
        <div><small>WHAT THIS REPO BUILT</small><b>我们的复现与后训练</b><span>逆向单图入口 → 多路投影与几何修正 → 对齐作者推理 → 小规模 LoRA / 输出层残差；从未替换官方 1.3B 主干。</span></div>
      </div>
    </div>
    <figure class="plate-wrap"><object data="svg/official.svg" type="image/svg+xml" aria-label="官方 DriveRender 实现动态架构图"><p>无法显示动态 SVG，请<a href="svg/official.svg">直接打开官方架构图</a>。</p></object>
      <figcaption class="plate-cap"><span>FIG 00 · 官方链路：多相机几何 → 条件打包 → 流匹配 DiT → 采样/蒸馏</span><a href="svg/official.svg" target="_blank">全屏打开 ↗</a></figcaption></figure>
    <div class="flow-rail">
      <article><small>01 / OBSERVE</small><h3>多相机与雷达</h3><p>按数据集约定做时间同步、去畸变、位姿与传感器对齐。公开推理仓库面向 Argoverse 2、nuScenes、PandaSet，Waymo 另有预处理与变道案例。</p></article>
      <article><small>02 / PROJECT</small><h3>投到虚拟跟车机位</h3><p>用目标相机内外参重投影点云，按深度决定遮挡，区分静态历史与动态掩码；当前看不到的高位路面自然会露出空洞。</p></article>
      <article><small>03 / CONDITION</small><h3>Wan 潜空间里的多流条件</h3><p>目标潜帧、点云投影、有效/运动掩码、相机 Plücker 射线、文本与可选源参考进入同一个 DiT；提示固定为平稳行驶的黑色轿车。</p></article>
      <article><small>04 / GENERATE</small><h3>少步 Euler 与蒸馏</h3><p>首窗 17 帧、续窗 20 帧，步长用 1 → 5/6 → 0 或论文的逐级减半/一步蒸馏。论文的 DMD 是训练方法，不能用推理开关替代。</p></article>
    </div>
    {pipeline}
    <div class="side-label">官方方法与工程要点 · 哪些来自源码，哪些只来自论文</div>
    <div class="official-points">{changes}</div>
    <div class="side-label">实测与论文读数 · 保留原口径</div>
    {metrics}
    <div class="side-label">适用边界</div>
    {limits}
    {'<div class="side-label">代表性失败模式</div>' + failures if failures else ''}
    {evidence}
    """


def render_version(entry, media):
    n = numeric_id(entry["id"])
    era = era_for(n)
    title = clean_title(entry)
    short = display_title(entry)
    thesis = entry.get("thesis") or ""
    inherited = field(entry, "inherited", default="")
    changes = render_list(field(entry, "changes", "what_changed"), "change-list")
    problems = entry.get("problem") or ""
    pipeline = render_pipeline(entry)
    metrics = render_metrics(entry)
    limits = render_list(field(entry, "limits", "limitations"))
    failures = render_list(field(entry, "failure_modes"))
    evidence = render_evidence(entry)
    media_html = render_media(media, title)
    inherited_block = (
        f'<div class="inherited"><b>继承：</b>{esc(inherited)}</div>' if inherited else ""
    )
    problem_block = (
        f'<p class="footnote" style="font-size:13.5px;margin:0 0 12px"><b>要解决的问题：</b>{esc(problems)}</p>'
        if problems else ""
    )
    return f"""
    <article class="version" id="v{n:02d}" data-version="{n}">
      <header class="version-head">
        <div class="vnum">V{n:02d}</div>
        <div><div class="eyebrow">{esc(era["no"])} / {esc(era["name"])}</div><h3 title="{esc(title)}">{esc(short)}</h3><p class="thesis">{esc(thesis)}</p></div>
        <div class="veratag"><b>ARCHITECTURE PLATE</b>V{n:02d} · 动态 SVG<br>回链 <a href="#timeline">阶段总览 ↑</a></div>
      </header>
      <figure class="plate-wrap version-plate"><object data="svg/V{n:02d}.svg" type="image/svg+xml" aria-label="V{n} 动态架构图"><p>无法显示动态 SVG，请<a href="svg/V{n:02d}.svg">直接打开 V{n} 架构图</a>。</p></object>
        <figcaption class="plate-cap"><span>FIG V{n:02d} · 数据流、条件与反馈环；动效用于强调路径，不表示实测速度</span><a href="svg/V{n:02d}.svg" target="_blank">全屏打开 ↗</a></figcaption></figure>
      <div class="version-body">
        <div>
          {pipeline}
        </div>
        <aside>
          {problem_block}{inherited_block}
          <div class="side-label">相对上一版 · 关键改动</div>
          {changes or '<p class="footnote">见上方技术链路与证据文件。</p>'}
          <div class="side-label">实测读数 · 保留原口径</div>
          {metrics or '<p class="footnote">该阶段未留下可直接复用的单一数值，请以原始证据为准。</p>'}
          <div class="side-label">边界与失败模式</div>
          {limits or '<p class="footnote">没有额外记录，不代表已验证通过。</p>'}
          {failures or ''}
          {evidence}
        </aside>
      </div>
      {media_html}
    </article>"""


def v22_section():
    # Filled with measured output after the local run.  Keeping it explicit here
    # makes the build fail closed rather than showing speculative V22 numbers.
    path = ROOT / "docs/atlas/v22-section.html"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return """
    <div class="v22-panel"><h3>V22 · 首步残差注入实验正在运行</h3>
    <p>本页其余部分只引用已经落盘的历史证据。V22 的代码、GPU 实测、评分和失败/通过结论将在实验完成并核验后填入；在此之前不报告推测数字。</p></div>
    """


def build():
    official, versions = load_timeline()
    media = load_media()
    rows, perf, cases = fair_benchmark()
    base = rows["plain"]
    v21 = rows["v21"]
    teacher = rows["teacher"]
    mixed = rows["v21_then_teacher"]

    nav = [
        ("verdict", "结论"), ("timeline", "时间线"), ("official", "官方实现"),
        ("versions", "逐版图谱"), ("v22", "V22 实验"), ("roadmap", "V22+ 路线"),
    ]
    nav_html = "".join(f'<a href="#{k}">{esc(v)}</a>' for k, v in nav)
    timeline_html = render_era_overview(versions)
    official_html = render_official(official)
    versions_html = "".join(
        render_version(v, media[normalize_version(v["id"])]) for v in versions
    )
    table_html = render_fair_table(rows)
    chart_html = render_tradeoff_svg(rows)
    css = (SRC / "atlas.css").read_text(encoding="utf-8")
    js = (SRC / "atlas.js").read_text(encoding="utf-8")
    generated = "2026-12-20 · Asia/Shanghai"
    html_out = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="DriveRender 官方实现到 V1–V21 的全脉络技术档案：逐版动态 SVG 架构图、视频与截图、速度与画质实测、V22+ 路线图。">
<title>DriveRender 全脉络档案 · 官方到 V1–V21</title>
<style>{css}</style>
</head>
<body>
<a class="skip" href="#verdict">跳到结论</a><div id="progress" aria-hidden="true"></div>
<header class="site-header"><div class="inner">
  <a class="brand" href="#top" aria-label="回到顶部"><span class="mark">DR</span><span>DRIVE RENDER<small>FIELD ATLAS / 01</small></span></a>
  <nav class="topnav" aria-label="页内导航">{nav_html}<a class="ext" href="../TODO.md">TODO ↗</a><a class="ext" href="02-progress.html">原进展页 ↗</a></nav>
</div></header>
<main>
<section class="hero" id="top" aria-labelledby="hero-title">
  <div class="hero-grid">
    <div class="hero-copy">
      <div class="eyebrow">DRIVERENDER · 官方实现 → V1–V21 · 全脉络审计</div>
      <h1 id="hero-title">从一张旋转图，<br>到<em>两秒</em>等待后<br>才开始的跟拍</h1>
      <p class="lede">二十二个技术节点，一条从“把论文权重跑起来”到“在 320×192 跟车窗口上追速度”的长路。每一版都配有可重放的动态架构图、真实视频、截图和带口径的实测数字。</p>
      <p class="meta">LOCAL EVIDENCE ONLY · NO GPT CALLS · RTX 3060 12 GB · 本页不把预览刷新率当成扩散生成率</p>
      <div class="hero-actions"><a class="btn solid" href="#verdict">先看实测结论 ↓</a><a class="btn" href="#versions">进入 21 版图谱</a></div>
    </div>
    <div class="hero-visual">
      <img src="../examples/chase.jpg" alt="公开六路行车样片的虚拟跟车画面：道路、车辆与叠加的自车模型">
      <div class="hero-stamp">OFFLINE<br>RESEARCH<br>REPLAY</div>
      <div class="hero-plate"><b>21<span style="color:#8fe3ca">+1</span></b><span>21 个自研节点<br>1 套官方实现基线<br>22 张动态 SVG<br>22 份视频 / 截图证据</span></div>
    </div>
  </div>
  <div class="ticker"><div class="wrap inner"><span><b>V15</b> 两步加源图：跟车画质基线</span><span><b>V21</b> 一步：品川 37 帧 {v21["seconds"]:.3f} s · {v21["fps"]:.2f} FPS · 对官方 MAE {v21["mae"]:.2f}</span><span><b>官方基线</b> {base["seconds"]:.3f} s · {base["fps"]:.2f} FPS</span><span><b>边界</b> 首窗 17 帧需收齐 · 10 Hz 下另等 1.6 s</span></div></div>
</section>

<section class="block verdict" id="verdict">
  <div class="wrap">
    <div class="section-head"><div><div class="eyebrow">EXECUTIVE READOUT / 同输入 · 同种子 · 同机 · 预热轮换</div><h2>快了多少，差在哪里？</h2></div><p>可公平比较的只有同一 320×192、37 帧、同一投影/种子下的五组。所有数字都是离线生成阶段；不同版本的其他读数单独列在各自章节，不能混成一张排行榜。</p></div>
    <div class="kpi-grid">
      <div class="kpi"><small>V21 一步 vs 官方两步</small><b class="good">{abs(v21["time_delta"]):.1f}% 更快</b><span>37 帧总耗时 {v21["seconds"]:.3f} s vs {base["seconds"]:.3f} s；离线 {v21["fps"]:.2f} vs {base["fps"]:.2f} FPS，约 {v21["speedup"]:.2f}× 吞吐。首帧 {v21["first"]:.3f} s（{fmt_pct(v21["first_delta"])}）。</span></div>
      <div class="kpi"><small>同一次 V21 一步的代价</small><b class="bad">MAE {v21["mae"]:.2f}</b><span>对官方无参考两步输出 RGB MAE（0–255，越低越接近）。边缘 F1 {v21["edge"]:.4f}，官方自比基准为 1.0000；这是相似度差距，不是实拍真值分数。</span></div>
      <div class="kpi"><small>自研画质基线 · V15 两步加源图</small><b class="warn">MAE {teacher["mae"]:.2f}</b><span>是最接近官方的自研路线，但总耗时 {teacher["seconds"]:.3f} s（{fmt_pct(teacher["time_delta"])}），离线 {teacher["fps"]:.2f} FPS；额外编码每窗首尾源图。</span></div>
      <div class="kpi"><small>折中路线 · V21 一步接两步</small><b>MAE {mixed["mae"]:.2f}</b><span>总耗时 {mixed["seconds"]:.3f} s（{fmt_pct(mixed["time_delta"])}），比官方略快；比纯一步更接近官方，但仍落后 V15 加源图两步。</span></div>
    </div>
    <div class="insight-grid">
      <div class="insight"><h3>不是全面超越，而是清晰的速度—保真取舍</h3><p>V21 一步确实把生成阶段缩短约 0.94 秒；代价是对官方输出仍有约 16 个灰度级的平均差、边缘 F1 下降约 20 个百分点。现阶段不能宣称“又快又一样好”。</p></div>
      <div class="insight"><h3>“更接近官方”不等于“更接近真实”</h3><p>跟车视角没有同机位实拍，MAE/F1/LPIPS 衡量与教师或官方输出的距离。V15 两步加源图只是跟车画质基线，官方基线也只是参照输出，不是 GT。</p></div>
      <div class="insight"><h3>它仍不是实时系统</h3><p>37 帧被拆成 17 + 20 两窗，首窗用第 17 帧作参考。10 Hz 输入时还要等约 1.6 秒收齐；离线吞吐不能代表采集到显示的 P95 时延。</p></div>
    </div>
    <div class="chart-layout">
      <div class="chart-box"><h3>速度—保真权衡图 · 同一次 37 帧计时</h3><p>每个点都来自同一品川场景、同一 320×192 网格和同一随机种子；左上角意味着更快且更接近官方。数字由 compare21.json 与 v21.json 复算。</p>{chart_html}</div>
      <div class="side-notes"><h3>读这张表前必须知道</h3><dl>
        <dt>计时边界</dt><dd>含条件读取、VAE 编解码、去噪与回 GPU 内存；不含模型加载、采集、几何投影、写盘和浏览器。RTX 3060 12 GB 上预热后三轮轮换取中位数。</dd>
        <dt>同一官方基线</dt><dd>使用作者的 1.3B 两步权重、Euler 调度与完整组件，并适配 320×192；不是原生 832×480 的性能。</dd>
        <dt>两个不同参照</dt><dd>“对官方 MAE”对照无额外源图的官方两步；“对加参考教师 MAE”对照 V15 两步加源图。V21 的 {cases["jp1341"]["v21"]["all"]["mae"]:.2f} 与 V15 的 0 是后者口径。</dd>
        <dt>结论</dt><dd>V21 比 V20 总耗时只少约 0.012 s、首帧多约 0.005 s，不能认定稳定提速。最大的收益来自步数和窗口条件，不是某个魔法开关。</dd>
      </dl></div>
    </div>
    <div class="evidence-card"><h3 style="margin:0 0 2px;font-size:15px">同条件实测主表</h3>{table_html}<p class="footnote">MAE / 边缘 F1 为三条行程（品川日间、白天 3525、夜间 18277）等权平均；耗时、FPS、首帧只用品川 37 帧，以便逐像素核验。时间相对值由复算所得；平均峰值显存保留在表中作辅助信息。原始数据：<a href="../benchmarks/compare21.json">compare21.json</a> · <a href="../benchmarks/v21.json">v21.json</a>。</p></div>
  </div>
</section>

<section class="block alt" id="timeline">
  <div class="wrap">
    <div class="section-head"><div><div class="eyebrow">01 / CHRONOLOGY</div><h2>五个阶段，二十一次改道</h2></div><p>版本号是实验阶段，不是 Git 提交一一对应。V1 从论文与公开权重逆推，V12 才系统性地回到作者源码逐项核对；V19 之后的主线变成跟车画质、窗口职责与实测口径。</p></div>
    <div class="eras">{timeline_html}</div>
  </div>
</section>

<section class="block" id="official">
  <div class="wrap">
    <div class="section-head"><div><div class="eyebrow">02 / REFERENCE IMPLEMENTATION</div><h2>官方实现：一条完整链路在解决什么</h2></div><p>按作者仓库 1179cbd（推理侧）与论文/公开报告梳理。官方同时拥有训练、多种数据集预处理和 14B 一步权重；本仓库主要是推理复现、评测与输出层小规模后训练。不能把两者成熟度混为一谈。</p></div>
    {official_html}
  </div>
</section>

<section class="block alt" id="versions">
  <div class="wrap">
    <div class="section-head"><div><div class="eyebrow">03 / THE 21 PLATES</div><h2>逐版图谱 · 技术、动图、视频、截图</h2></div><p>每版先给架构动图和有序技术链路，再给相对上一版的关键改动、带口径的指标与失败边界，最后放真实视频与关键截图。点击任一 SVG 可全屏观看；媒体是离线研究回放。</p></div>
    {versions_html}
  </div>
</section>

<section class="block v22" id="v22">
  <div class="wrap">
    <div class="section-head"><div><div class="eyebrow">04 / NEW WORK · LOCAL GPU · NO GPT</div><h2>V22：把 V21 残差放回两步采样</h2></div><p>这不是重新训练大模型，而是检验 V21 输出层在另一种采样预算下的行为。所有运行都在本机 PyTorch + RTX 3060 上完成。</p></div>
    {v22_section()}
  </div>
</section>

<section class="block" id="roadmap">
  <div class="wrap">
    <div class="section-head"><div><div class="eyebrow">05 / WHAT NEXT</div><h2>V23、V24 与更远：<br>先修可信度，再谈实时</h2></div><p>路线从 TODO.md 的 P0/P1 和 V21 的实测缺口推出。每一版只回答一个问题，验收必须先于“换默认模型”。</p></div>
    <div class="roadmap">
      <article class="road current"><div class="rv">V22</div><div class="status">本轮已执行 · 见上节</div><h3>两步内首步残差注入</h3><p>只改采样：在 V21 两步的每窗第一次速度评估上，加回已训练的首窗/续窗残差，第二次评估保持原样。</p><ul><li>控制变量：同权重、同噪声、同参考、同 4 次 NFE。</li><li>同时看教师一致性（三条跟车）与实拍留出（两条前摄）。</li><li>失败即回退，不把“想法”写成“改进”。</li></ul><div class="accept"><b>验收线</b><br>若对教师 MAE 与真实前摄 LPIPS/MAE 不能一致改善，保留 V21 混合步数为现有最优折中，V22 仅作为阴性/阳性实验记录。</div></article>
      <article class="road"><div class="rv">V23</div><div class="status">P0 · FOLLOW-VIEW TRUST · 待开始</div><h3>侧方源图与旁车交接</h3><p>修“右侧白车变窄、发紫、融进路面”，而不是只提高全画面平均分。引入侧方相机的源图与各自相机射线，并把遮挡/过期历史分开。</p><ul><li>建立不参与训练和选型的跟车验收集：超车、护栏、树、转弯、夜间；逐帧标失车/重形/重影。</li><li>用实例关联、运动补偿比较当前与历史点云，限制过期车轨与错误车顶颜色。</li><li>先做单变量消融：仅侧图参考 vs 仅遮挡清理 vs 两者；再训练更多行程与第三窗以后滚动误差。</li></ul><div class="accept"><b>验收线</b><br>独立跟车片上旁车消失时长、错误车形、重影下降，同时静态边角不退化；报告实拍/教师/真值三种证据级别。</div></article>
      <article class="road"><div class="rv">V24</div><div class="status">P0→P1 · CAUSAL DELIVERY · 待开始</div><h3>因果短窗与真实时延</h3><p>把“多快生成一窗”推进成“多快交付最新观测”。训练只用过去和当前输入，去掉段首尾的未来参考，混合真实丢帧与历史预测误差。</p><ul><li>查清去噪长停顿：分离 CPU 提交、GPU 内核、显存压力与队列等待；同机交替全量/稀疏条件并报 P50/P95/最大与 &gt;1 s 事件。</li><li>带标定位姿连续回放 60 秒，按静态地标重投影统计漂移及车辆断轨/重连。</li><li>记录采集→显示的延迟、新图/秒、丢弃率；先争取稳定 5 张新图/秒，再验证 10–20 张/秒。</li></ul><div class="accept"><b>验收线</b><br>端到端 P50/P95、最长停顿、丢帧与漂移分别达标；不再把缓存的几何预览刷新率或整窗离线 FPS 当实时 FPS。</div></article>
    </div>
    <article class="road later" style="margin-top:18px"><div class="rv">V25+</div><div class="status">RESEARCH BACKLOG · 在证据出现后才立项</div>
      <p><b>目标不是再加一个 LoRA，而是让监督本身可信：</b>用独立标定的留出相机、可控仿真或真正的高位目标视频建立少量真实跟车真值；将现有 1.3B 两步教师的部分能力蒸馏到带因果历史编码的轻量学生；把 DMD/均值流类训练只用于有可靠连续教师与独立盲测之后。任何新指标都要按日/夜、遮挡、弯道、近车和上角分层，且保留官方两步、V15、V21 三个锚点。</p></article>
  </div>
</section>

<section class="block alt" id="sources">
  <div class="wrap">
    <div class="section-head"><div><div class="eyebrow">06 / EVIDENCE & REPRODUCE</div><h2>这不是一张宣传页：每个结论都能回到文件</h2></div><p>主报告是这份全脉络档案；原有三份报告不改写，作为更细的原始记录与源码索引。动态 SVG 可以独立打开；媒体清单逐条注明来源、选择理由和缺失项。</p></div>
    <div class="evidence-index">
      <a class="evlink" href="../docs/atlas/timeline.md"><b>技术脉络原始长文</b><span>官方 + V1–V21 的理念、改动、技术链路、指标与限制；与页面同源的结构化数据在 timeline.json。</span><code>docs/atlas/timeline.md</code></a>
      <a class="evlink" href="../docs/atlas/benchmark-synthesis.md"><b>独立基准核算</b><span>复算 V21 五组、相邻版本配对和早期里程碑，解释哪些速度数字不可排名。</span><code>docs/atlas/benchmark-synthesis.md</code></a>
      <a class="evlink" href="svg/README.md"><b>动态 SVG 架构图说明</b><span>22 张图的生成方法、节点约定与校验。每张图内联动画，无外部脚本或字体依赖。</span><code>reports/svg/README.md</code></a>
      <a class="evlink" href="atlas_media/README.md"><b>逐版视频与截图索引</b><span>每版一个网页可播副本和关键截图；标明历史原始、旧报告提取、转码副本或缺失。</span><code>reports/atlas_media/README.md</code></a>
      <a class="evlink" href="11-official.html"><b>作者技术链路与源码地图</b><span>86 个 Python 文件的符号索引与论文对照，适合想读官方实现细节的读者。</span><code>reports/11-official.html</code></a>
      <a class="evlink" href="09-base.html"><b>逐项基础对照与 V21 三方比较</b><span>官方 vs V15/V18/V21 的原始对照表、权重/流程审计与测量边界。</span><code>reports/09-base.html</code></a>
      <a class="evlink" href="../benchmarks/compare21.json"><b>V21 原始轮换计时</b><span>五组、三轮的逐次秒数、首帧、峰值显存与随机顺序；本页所有同条件速度数由此复算。</span><code>benchmarks/compare21.json</code></a>
      <a class="evlink" href="../TODO.md"><b>当前 To-do 与 V22+ 任务</b><span>P0/P1 清单、已做项与本轮实验状态；后续版本在这里接着推进。</span><code>TODO.md</code></a>
      <a class="evlink" href="../docs/versions/V21.md"><b>最新已发布版本 V21 的复现实验</b><span>三组残差头拟合、窗口划分、混合步数、限制和逐条命令。</span><code>docs/versions/V21.md</code></a>
    </div>
    <p class="disclaimer"><b>使用边界：</b>DriveRender/RealityView 的输出是生成补全，可能补出不存在的车辆、路牌或结构；所有影片都是离线研究回放，不能用于驾驶决策、安全判断或作为真实世界证据。私有行车影像、模型权重和训练缓存仅存本机，不在公开仓库或本报告中分发；本页只引用本地证据的路径与统计，不嵌入私人录像本身。</p>
  </div>
</section>
</main>
<a class="totop" href="#top" aria-label="返回顶部">↑</a>
<footer><div class="wrap"><div><b>DRIVE RENDER · FIELD ATLAS / 01</b><br>官方实现 → V1–V21 → V22 实验。Built {generated} from local files; no GPT or external model calls.</div><div><a href="#top">返回顶部 ↑</a> · <a href="../README.md">项目 README</a> · <a href="../TODO.md">TODO</a></div></div></footer>
<script>{js}</script>
</body></html>
"""
    REPORT.write_text(html_out, encoding="utf-8")
    print(f"wrote {REPORT} ({REPORT.stat().st_size:,} bytes); official + {len(versions)} versions")


if __name__ == "__main__":
    build()
