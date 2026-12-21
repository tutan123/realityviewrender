#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DriveRender 全脉络档案 · 22 张动态 SVG 架构图生成器（只用 Python 标准库）。

用法（在仓库根目录执行）::

    python -X utf8 reports/src/atlas_diagrams.py            # 生成 22 张图 + README
    python -X utf8 reports/src/atlas_diagrams.py --check    # 只解析并校验已有文件
    python -X utf8 reports/src/atlas_diagrams.py --list     # 列出图版与核心改动

设计约定
--------
* 每张图 1280×720，完全自包含：无外链字体、图片、脚本或 CSS；不使用 foreignObject。
* 中文正文 13.5–18px，标题 31.5px；所有文字在生成时按字形估算宽度并自动折行，
  同时登记包围盒，``Plate.audit_layout`` 会检查卡片溢出、文字重叠与越界。
* 动效分三层：① 虚线数据流（CSS stroke-dashoffset）；② 沿着反馈/主链运动的
  SMIL 光点；③ 顺序高亮的 ``.seq`` 描边。``prefers-reduced-motion: reduce``
  下停用全部 CSS 动画并隐藏 SMIL 光点。
* 依据：README.md、docs/versions/*.md、reports/src/history.md、docs/roadmap-v19.md、
  reports/11-official.html 与 docs/architecture.html；必要事实回查源码/benchmark。
  图是机制示意，不按比例；所有数字的口径写在图内脚注。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as _xml_escape

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "svg"
W, H = 1280, 720
STAGE = (40, 128, 1200, 424)          # x, y, w, h
INNER = (64, 152, 1216, 528)           # 内容安全区 x0, y0, x1, y1
TITLE_SIZE = 31.5


# ---------------------------------------------------------------------------
# 主题
# ---------------------------------------------------------------------------
THEMES = {
    "light": {
        "bg": "#f3f0e6", "bg2": "#e9e5d8", "stage": "#fbfaf4", "stage_border": "#cfd5c7",
        "grid": "#bfc8b8", "ink": "#122d34", "muted": "#54696d", "faint": "#7f9294",
        "line": "#d3dacd", "chip": "#ecefe6", "soft": "#e7eae1",
        "accent": "#0b7d71", "amber": "#b45f12", "rose": "#a33f56", "violet": "#6250a8",
        "blue": "#286b90", "green": "#2d7749", "navy": "#123a45",
        "shade": "#123a43", "shadow_op": "0.11", "dot_op": "0.5", "on_accent": "#ffffff",
        "headline": "#122d34",
    },
    "dark": {
        "bg": "#061920", "bg2": "#0d2a34", "stage": "#0a232c", "stage_border": "#29535e",
        "grid": "#5f9ca3", "ink": "#e9f7f3", "muted": "#a6c4c5", "faint": "#7ea4a9",
        "line": "#28505a", "chip": "#12333e", "soft": "#0f2c36",
        "accent": "#70e6c5", "amber": "#ffbe70", "rose": "#ff93a6", "violet": "#c2a6ff",
        "blue": "#7dccff", "green": "#93e6a0", "navy": "#9ddff0",
        "shade": "#000000", "shadow_op": "0.34", "dot_op": "0.42", "on_accent": "#062029",
        "headline": "#f2fbf8",
    },
}

LIGHT_KINDS = {
    "input":    {"accent": "#286b90", "fill": "#edf4f8", "border": "#b7d1de", "title": "#122d34", "body": "#415d66"},
    "process":  {"accent": "#0b7d71", "fill": "#ffffff", "border": "#c9d8d2", "title": "#122d34", "body": "#4a6166"},
    "core":     {"accent": "#b45f12", "fill": "#fff2df", "border": "#cf8742", "title": "#4c2b0f", "body": "#674a31"},
    "model":    {"accent": "#7deac8", "fill": "#113945", "border": "#113945", "title": "#f2fbf8", "body": "#cfe4e0"},
    "train":    {"accent": "#6250a8", "fill": "#f3effb", "border": "#c9bde8", "title": "#2e2552", "body": "#524874"},
    "diag":     {"accent": "#a33f56", "fill": "#fdf0f2", "border": "#e2bac4", "title": "#59212f", "body": "#744d58"},
    "evidence": {"accent": "#2d7749", "fill": "#eef7f0", "border": "#b6d6c2", "title": "#1c472c", "body": "#43604d"},
    "output":   {"accent": "#123a45", "fill": "#e9f3f0", "border": "#a7c8c2", "title": "#113740", "body": "#476469"},
    "neutral":  {"accent": "#64787b", "fill": "#f7f6ef", "border": "#d5d8cb", "title": "#122d34", "body": "#54696d"},
    "ghost":    {"accent": "#7f9294", "fill": "#f7f5ed", "border": "#b9c3bb", "title": "#54696d", "body": "#6d8083"},
}

DARK_KINDS = {
    "input":    {"accent": "#7dccff", "fill": "#0c2b37", "border": "#2a5b6e", "title": "#eefaf6", "body": "#b8d5da"},
    "process":  {"accent": "#70e6c5", "fill": "#0f2c36", "border": "#2d5b65", "title": "#eefaf6", "body": "#b7d3d5"},
    "core":     {"accent": "#ffbe70", "fill": "#2c2b21", "border": "#a9723e", "title": "#fff1dd", "body": "#ecd4b5"},
    "model":    {"accent": "#70e6c5", "fill": "#071e27", "border": "#3b737c", "title": "#f2fbf8", "body": "#c4dddd"},
    "train":    {"accent": "#c2a6ff", "fill": "#1a2742", "border": "#455a87", "title": "#f0ebff", "body": "#c8c1e8"},
    "diag":     {"accent": "#ff93a6", "fill": "#2b202b", "border": "#7c4b58", "title": "#ffedf0", "body": "#e4c4cb"},
    "evidence": {"accent": "#93e6a0", "fill": "#102d2b", "border": "#346c56", "title": "#eafbef", "body": "#b8dcc4"},
    "output":   {"accent": "#9ddff0", "fill": "#0c2832", "border": "#3d6471", "title": "#effbfa", "body": "#b9d6da"},
    "neutral":  {"accent": "#a5bfc2", "fill": "#102b34", "border": "#305862", "title": "#eefaf6", "body": "#b4d0d2"},
    "ghost":    {"accent": "#7ea4a9", "fill": "#0d2730", "border": "#3a5e67", "title": "#b4d0d2", "body": "#8eb0b4"},
}


# ---------------------------------------------------------------------------
# 文本度量与折行（保守估算，中文按 1em，西文按较宽字宽）
# ---------------------------------------------------------------------------
def _char_units(ch: str) -> float:
    o = ord(ch)
    if ch == " ":
        return 0.30
    if ch in "il.,:;|!'`":
        return 0.30
    if ch in "·•":
        return 0.50
    if ch in "()[]/-":
        return 0.42
    if ch in "→←↔⇒":
        return 1.0
    if ch in "×÷≈≤≥±−":
        return 0.74
    if "0" <= ch <= "9":
        return 0.61
    if "A" <= ch <= "Z":
        return 0.72
    if "a" <= ch <= "z":
        return 0.60
    if o >= 0x2E80:
        return 1.0
    if o >= 0x0370:
        return 0.68
    return 0.62


def est_w(s: str, size: float, weight: int = 400) -> float:
    factor = 1.04 if weight >= 600 else 1.025
    return sum(_char_units(c) for c in s) * size * factor + 0.6


_TOKEN_RE = re.compile(r"[A-Za-z0-9_][^\s\u2E80-\uFFFF]*|[ \t]+|.", re.S)
_NO_LINE_START = set("，。；：、）》」』】！？")


def wrap_text(s: str, maxw: float, size: float, weight: int = 400) -> list[str]:
    """按字宽折行，英文/数字串不拆开；超长串硬切。返回不含空白的行。"""
    lines: list[str] = []
    for para in s.split("\n"):
        if not para.strip():
            lines.append("")
            continue
        toks = _TOKEN_RE.findall(para)
        cur = ""
        for tok in toks:
            if tok.isspace():
                if cur and not cur.endswith(" "):
                    cur += " "
                continue
            cand = cur + tok
            if est_w(cand.rstrip(), size, weight) <= maxw:
                cur = cand
                continue
            if tok in _NO_LINE_START and cur.strip():
                # 行首禁则：标点允许极小的悬挂，避免下一行以标点开头
                cur = cand
                continue
            if cur.strip():
                lines.append(cur.rstrip())
                cur = ""
            tok = tok.lstrip()
            if est_w(tok, size, weight) <= maxw:
                cur = tok
            else:
                piece = ""
                for ch in tok:
                    if piece and est_w(piece + ch, size, weight) > maxw:
                        lines.append(piece)
                        piece = ""
                    piece += ch
                cur = piece
        if cur.strip():
            lines.append(cur.rstrip())
    return lines


def _attr(v) -> str:
    return _xml_escape(str(v), {'"': "&quot;"})


class LayoutError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 图版
# ---------------------------------------------------------------------------
class Plate:
    def __init__(self, meta: dict, theme: str = "light"):
        self.meta = meta
        self.theme_name = theme
        self.t = THEMES[theme]
        self.kinds = DARK_KINDS if theme == "dark" else LIGHT_KINDS
        self.parts: list[str] = []
        self.texts: list[dict] = []
        self.cards: list[dict] = []
        self.arrow_colors: set[str] = set()
        self._seq = 0

    # -- low level ---------------------------------------------------------
    def add(self, s: str) -> None:
        self.parts.append(s)

    def _id(self, prefix: str, color: str) -> str:
        return f"{prefix}-{re.sub(r'[^0-9A-Za-z]', '', color)}"

    def marker(self, color: str) -> str:
        self.arrow_colors.add(color)
        return self._id("ah", color)

    def rect(self, x, y, w, h, fill, stroke=None, sw=1.2, rx=12, opacity=None,
             shadow=False, dash=None, extra="") -> None:
        a = (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" '
             f'fill="{fill}"')
        if stroke and stroke != "none":
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        if opacity is not None:
            a += f' opacity="{opacity:g}"'
        if shadow:
            a += ' filter="url(#soft)"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        a += extra
        self.add(a + "/>")

    def circle(self, cx, cy, r, fill, stroke=None, sw=1.2, opacity=None, extra="") -> None:
        a = f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{fill}"'
        if stroke and stroke != "none":
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        if opacity is not None:
            a += f' opacity="{opacity:g}"'
        self.add(a + extra + "/>")

    def line(self, x1, y1, x2, y2, stroke, sw=1.2, dash=None, opacity=1.0) -> None:
        a = (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
             f'stroke="{stroke}" stroke-width="{sw:g}" stroke-linecap="round" opacity="{opacity:g}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        self.add(a + "/>")

    def path(self, d, stroke=None, sw=2.0, fill="none", dash=None, opacity=1.0,
             marker_end=None, marker_start=None, extra="") -> None:
        a = (f'<path d="{d}" fill="{fill}" stroke="{stroke or self.t["accent"]}" '
             f'stroke-width="{sw:g}" stroke-linecap="round" stroke-linejoin="round" opacity="{opacity:g}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if marker_end:
            a += f' marker-end="url(#{self.marker(marker_end)})"'
        if marker_start:
            a += f' marker-start="url(#{self.marker(marker_start)})"'
        self.add(a + extra + "/>")

    # -- arrows ------------------------------------------------------------
    def arrow(self, pts=None, *, d=None, color=None, sw=2.0, dashed=False, flow=True,
              end=True, start=False, dur=3.2, opacity=0.92, reverse=False, dash="5 6",
              flow_sw=None, extra="") -> str:
        color = color or self.t["accent"]
        if d is None:
            d = "M " + " L ".join(f"{x:g} {y:g}" for x, y in pts)
        self.marker(color)
        a = (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:g}" '
             f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity:g}"')
        if dashed:
            a += f' stroke-dasharray="{dash}"'
        if end:
            a += f' marker-end="url(#{self._id("ah", color)})"'
        if start:
            a += f' marker-start="url(#{self._id("ah", color)})"'
        self.add(a + extra + "/>")
        if flow:
            rev = " rev" if reverse else ""
            self.add(f'<path class="flow{rev}" d="{d}" stroke="{color}" '
                     f'stroke-width="{(flow_sw or sw + 0.9):g}" style="--dur:{dur:g}s"/>')
        return d

    def motion_dot(self, d, color=None, dur=5.0, r=3.6, begin=0.0) -> None:
        color = color or self.t["accent"]
        self.add(
            f'<circle class="motion-dot" r="{r:g}" fill="{color}" stroke="{self.t["stage"]}" stroke-width="1.1">'
            f'<animateMotion dur="{dur:g}s" begin="{begin:g}s" repeatCount="indefinite" path="{_attr(d)}"/>'
            f'</circle>'
        )

    def beacon(self, cx, cy, color=None, r=4.0, dur=2.6) -> None:
        """SMIL 呼吸光点：prefers-reduced-motion 下随 .motion-dot 一起隐藏。"""
        color = color or self.t["amber"]
        self.add(
            f'<circle class="motion-dot" cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{color}" opacity=".9">'
            f'<animate attributeName="opacity" values="0.3;1;0.3" dur="{dur:g}s" repeatCount="indefinite"/>'
            f'<animate attributeName="r" values="{r * 0.72:g};{r * 1.25:g};{r * 0.72:g}" dur="{dur:g}s" repeatCount="indefinite"/>'
            f'</circle>'
        )

    def seq_ring(self, x, y, w, h, rx, d, color=None, seqdur=8.0) -> None:
        self.add(
            f'<rect class="seq" x="{x - 2:g}" y="{y - 2:g}" width="{w + 4:g}" height="{h + 4:g}" '
            f'rx="{rx + 2:g}" stroke="{color or self.t["amber"]}" stroke-width="2.6" '
            f'style="--d:{d:g}s;--seqdur:{seqdur:g}s"/>'
        )

    def sequencer(self, boxes, *, color=None, start=0.15, step=0.85, seqdur=8.0, rx=13) -> None:
        for i, (x, y, w, h) in enumerate(boxes):
            self.seq_ring(x, y, w, h, rx, round(start + i * step, 2), color=color, seqdur=seqdur)

    # -- text --------------------------------------------------------------
    def text(self, x, y, s, size=14.0, fill=None, weight=400, anchor="start", maxw=None,
             spacing=None, opacity=None, mono=False, cls=None, extra="", check=True,
             family=None) -> float:
        fill = fill or self.t["ink"]
        def _measure(sz):
            ww = est_w(s, sz, weight) * 0.56 if mono else est_w(s, sz, weight)
            if spacing:
                ww += max(0, len(s) - 1) * spacing
            return ww
        w = _measure(size)
        if maxw is not None and w > maxw + 0.75 and check:
            # 辅助标签允许在 12% 内自动收紧字号，避免中文行宽估算造成的毛边；再窄则报错。
            scale = (maxw - 0.3) / w
            if scale >= 0.86:
                size = round(size * scale, 2)
                w = _measure(size)
            else:
                raise LayoutError(f"[{self.meta['file']}] 单行文本过宽 ({w:.1f}>{maxw:.1f}, {size}px): {s!r}")
        if anchor == "middle":
            x0 = x - w / 2
        elif anchor == "end":
            x0 = x - w
        else:
            x0 = x
        if check and (x0 < -1 or x0 + w > W + 1 or y - size * 0.9 < 0 or y + size * 0.3 > H + 1):
            raise LayoutError(f"[{self.meta['file']}] 文本越界: {s!r} x0={x0:.1f} x1={x0 + w:.1f} y={y:.1f}")
        self.texts.append({
            "x0": x0, "y0": y - size * 0.80, "x1": x0 + w, "y1": y + size * 0.21,
            "size": size, "s": s, "weight": weight,
        })
        attrs = (f'x="{x:g}" y="{y:g}" font-size="{size:g}" font-weight="{weight}" '
                 f'fill="{fill}" text-anchor="{anchor}"')
        if spacing:
            attrs += f' letter-spacing="{spacing:g}"'
        if opacity is not None:
            attrs += f' opacity="{opacity:g}"'
        if family:
            attrs += f' font-family="{family}"'
        classes = []
        if mono:
            classes.append("mono")
        if cls:
            classes.append(cls)
        if classes:
            attrs += f' class="{" ".join(classes)}"'
        self.add(f'<text {attrs}{extra}>{_xml_escape(s)}</text>')
        return w

    def block(self, x, y, s, maxw, size=14.0, lh=None, fill=None, weight=400, anchor="start",
              first_baseline=None, max_lines=None, tag="block") -> float:
        """折行并返回最后一行的基线 y。"""
        lh = lh or size * 1.48
        lines = wrap_text(s, maxw, size, weight)
        if max_lines is not None and len(lines) > max_lines:
            raise LayoutError(f"[{self.meta['file']}] {tag} 行数超限 {len(lines)}>{max_lines}: {s[:50]!r}")
        by = y if first_baseline is None else first_baseline
        for i, ln in enumerate(lines):
            if ln:
                self.text(x, by + i * lh, ln, size=size, fill=fill, weight=weight, anchor=anchor,
                          maxw=maxw, check=False)
        return by + max(0, len(lines) - 1) * lh

    def text_w(self, s, size, weight=400) -> float:
        return est_w(s, size, weight)

    # -- components --------------------------------------------------------
    def tag(self, x, y, s, kind="process", *, size=12.4, h=21, pad=8, fill=None, fg=None,
            stroke=None, weight=700, anchor="start", rx=10.5, check=True, sw=1.0) -> float:
        k = self.kinds[kind] if kind in self.kinds else None
        fill = fill or (k["fill"] if k else self.t["chip"])
        fg = fg or (k["accent"] if k else self.t["muted"])
        stroke = stroke or (k["border"] if k else self.t["line"])
        w = est_w(s, size, weight) + 2 * pad
        x0 = x
        if anchor == "middle":
            x0 = x - w / 2
        elif anchor == "end":
            x0 = x - w
        if check and (x0 < -1 or x0 + w > W + 1 or y < -1 or y + h > H + 1):
            raise LayoutError(f"[{self.meta['file']}] tag 越界: {s!r}")
        self.rect(x0, y, w, h, fill, stroke, sw, rx=rx)
        self.text(x0 + w / 2, y + h / 2 + size * 0.34, s, size=size, fill=fg, weight=weight,
                  anchor="middle", check=False)
        return w

    def tag_w(self, s, size=12.4, pad=8, weight=700) -> float:
        return est_w(s, size, weight) + 2 * pad

    def panel(self, x, y, w, h, fill=None, stroke=None, rx=14, sw=1.1, dashed=False,
              shadow=False, opacity=None, check=True, extra="") -> None:
        if check:
            self._check_inner(x, y, w, h, "panel")
        self.rect(x, y, w, h, fill or self.t["stage"], stroke or self.t["line"], sw, rx,
                  opacity=opacity, shadow=shadow, dash="6 6" if dashed else None, extra=extra)

    def kpanel(self, x, y, w, h, kind="neutral", rx=12, shadow=False, sw=1.15, dashed=False,
               check=True) -> None:
        k = self.kinds[kind]
        self.panel(x, y, w, h, fill=k["fill"], stroke=k["border"], rx=rx, sw=sw, shadow=shadow,
                   dashed=dashed, check=check)

    def _check_inner(self, x, y, w, h, what) -> None:
        if x < INNER[0] - 1 or y < INNER[1] - 1 or x + w > INNER[2] + 1 or y + h > INNER[3] + 1:
            raise LayoutError(
                f"[{self.meta['file']}] {what} 越出内容安全区: ({x},{y},{w},{h}) "
                f"安全区={INNER}"
            )

    def card(self, x, y, w, h, title=None, body=None, *, kind="process", accent=None,
             fill=None, border=None, title_color=None, body_color=None, title_size=15.6,
             body_size=13.8, pad=13, rx=12, shadow=True, sw=None, border_dash=None,
             num=None, kicker=None, kicker_color=None, align="left", valign="top",
             bar=True, lh=None, check=True, title_maxw=None) -> tuple:
        """画一张节点卡：左对齐标题+自动折行正文。返回 (x,y,w,h)。"""
        k = self.kinds[kind]
        accent = accent or k["accent"]
        fill = fill or k["fill"]
        border = border or k["border"]
        title_color = title_color or k["title"]
        body_color = body_color or k["body"]
        if sw is None:
            sw = 1.8 if kind == "core" else 1.15
        if check:
            self._check_inner(x, y, w, h, "card")
        self.rect(x, y, w, h, fill, border, sw, rx, shadow=shadow, dash=border_dash)
        if kind == "core" and bar:
            self.rect(x, y + 12, 4, h - 24, accent, rx=2, shadow=False)
        self.cards.append({"x": x, "y": y, "w": w, "h": h, "title": title, "kind": kind})

        inner_pad_l = pad + (5 if kind == "core" and bar else 0)
        num_off = 0
        if num is not None:
            self.circle(x + inner_pad_l + 10, y + pad + 11, 11.5, accent)
            self.text(x + inner_pad_l + 10, y + pad + 15.4, str(num), size=12.2,
                      fill=self.t["on_accent"] if self.theme_name == "light" or kind != "model" else "#08222b",
                      weight=800, anchor="middle", check=False)
            num_off = 29
        tx = x + inner_pad_l + num_off
        maxw = max(20.0, w - (inner_pad_l - pad) - pad - num_off)
        if title_maxw is not None:
            maxw = min(maxw, title_maxw)
        anchor = "middle" if align == "center" else "start"
        ax = x + w / 2 if align == "center" else tx

        lh = lh or body_size * 1.52
        title_lines: list[str] = []
        body_lines: list[str] = []
        if kicker:
            kicker_h = 12.0 * 1.2 + 3
        else:
            kicker_h = 0
        if title:
            title_lines = wrap_text(title, maxw, title_size, 700)
        if body:
            body_lines = wrap_text(body, maxw, body_size, 400)
        total = kicker_h
        total += len(title_lines) * title_size * 1.22
        if body_lines:
            total += 4 if title_lines else 0
            total += (len(body_lines) - 1) * lh + body_size * 1.08
        if valign == "center":
            top = y + max(pad - 2, (h - total) / 2)
        else:
            top = y + pad
        cursor = top
        if kicker:
            self.text(ax, cursor + 10.0, kicker, size=11.6, fill=kicker_color or accent,
                      weight=800, anchor=anchor, spacing=0.6, check=False)
            cursor += kicker_h
        for i, ln in enumerate(title_lines):
            self.text(ax, cursor + title_size * 0.91, ln, size=title_size, fill=title_color,
                      weight=700, anchor=anchor, check=False)
            cursor += title_size * 1.22
        if body_lines:
            cursor += 4 if title_lines else 0
            for i, ln in enumerate(body_lines):
                self.text(ax, cursor + body_size * 0.92, ln, size=body_size, fill=body_color,
                          weight=400, anchor=anchor, check=False, maxw=maxw)
                cursor += lh if i < len(body_lines) - 1 else body_size * 1.08
        if check and cursor > y + h - pad + 2.5:
            raise LayoutError(
                f"[{self.meta['file']}] 卡片文字溢出: {title!r} 需高 {cursor - (y + pad):.1f} > {h - 2 * pad} "
                f"(x={x},y={y},w={w},h={h})"
            )
        return x, y, w, h

    def arrow_label(self, x, y, s, *, size=12.6, fill=None, weight=700, bg=None, pad=5,
                    h=20, check=True, maxw=None) -> float:
        """压在箭头/空白上的短标签（有底色遮挡线条）。返回宽度。"""
        w = est_w(s, size, weight) + 2 * pad
        if maxw is not None and w > maxw:
            raise LayoutError(f"[{self.meta['file']}] arrow_label 过宽: {s!r} {w:.1f}>{maxw}")
        self.rect(x - w / 2, y - size * 0.92, w, h, bg or self.t["stage"], rx=6, opacity=0.94,
                  shadow=False)
        self.text(x, y, s, size=size, fill=fill or self.t["muted"], weight=weight, anchor="middle",
                  check=check, maxw=maxw)
        return w

    # -- audit -------------------------------------------------------------
    def audit_layout(self) -> list[str]:
        issues: list[str] = []
        f = self.meta["file"]
        for i, a in enumerate(self.texts):
            if a["x0"] < 4 or a["x1"] > W - 4 or a["y0"] < 2 or a["y1"] > H - 2:
                issues.append(f"{f}: 越界文字 {a['s']!r} bbox=({a['x0']:.1f},{a['y0']:.1f},{a['x1']:.1f},{a['y1']:.1f})")
            for b in self.texts[i + 1:]:
                ox = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                oy = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
                if ox > 1.4 and oy > 1.4:
                    issues.append(
                        f"{f}: 文字重叠 {ox:.1f}×{oy:.1f}px  {a['s']!r}  <->  {b['s']!r}"
                    )
        return issues

    # -- final assembly ----------------------------------------------------
    def _chrome(self) -> tuple[str, str]:
        t = self.t
        meta = self.meta
        head: list[str] = []
        head.append(f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>')
        head.append(f'<rect width="{W}" height="130" fill="url(#headGrad)"/>')
        head.append(f'<rect x="0" y="0" width="{W}" height="5" fill="url(#topRule)"/>')
        # decorative blueprint arcs (very light)
        head.append(f'<circle cx="1128" cy="62" r="104" fill="none" stroke="{t["line"]}" stroke-width="1" opacity=".5"/>')
        head.append(f'<circle cx="1128" cy="62" r="66" fill="none" stroke="{t["line"]}" stroke-width="1" opacity=".4" stroke-dasharray="3 7"/>')

        # header texts
        self.text(48, 35, meta["kicker"], size=12.6, fill=t["accent"], weight=800, spacing=1.25,
                  maxw=1030)
        tw = self.text(48, 75, meta["title"], size=TITLE_SIZE, fill=t["headline"], weight=800,
                       maxw=1050)
        self.text(48, 102, meta["subtitle"], size=14.8, fill=t["muted"], weight=400, maxw=1050)
        # version badge
        badge = meta["badge"]
        bw = 86 if len(badge) <= 3 else 94
        bx = 1232 - bw
        head.append(
            f'<rect x="{bx}" y="22" width="{bw}" height="50" rx="12" fill="{t["navy"] if self.theme_name == "light" else "#0d3741"}" '
            f'stroke="{t["accent"] if self.theme_name == "dark" else t["navy"]}" stroke-width="1.4"/>'
        )
        self.text(bx + bw / 2, 57.5, badge, size=25.5 if len(badge) <= 3 else 23.0,
                  fill=t["accent"] if self.theme_name == "dark" else "#f3fbf8", weight=800,
                  anchor="middle", check=False)
        self.text(1232, 91, meta["phase"], size=12.2, fill=t["muted"], weight=700, anchor="end",
                  maxw=190)
        head.append(f'<line x1="48" y1="118" x2="1232" y2="118" stroke="{t["line"]}" stroke-width="1.1"/>')

        # stage
        sx, sy, sw, sh = STAGE
        head.append(
            f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="18" fill="{t["stage"]}" '
            f'stroke="{t["stage_border"]}" stroke-width="1.2"/>'
        )
        head.append(f'<rect x="{sx + 1}" y="{sy + 1}" width="{sw - 2}" height="{sh - 2}" rx="17" fill="url(#dotgrid)" opacity="{t["dot_op"]}"/>')
        # corner brackets
        c = t["line"]
        for (cx, cy, dx, dy) in [(sx + 16, sy + 16, 1, 1), (sx + sw - 16, sy + 16, -1, 1),
                                 (sx + 16, sy + sh - 16, 1, -1), (sx + sw - 16, sy + sh - 16, -1, -1)]:
            head.append(f'<path d="M {cx} {cy + 10 * dy} V {cy} H {cx + 10 * dx}" fill="none" stroke="{c}" stroke-width="1.4" opacity=".8"/>')

        # metrics band
        metrics = meta["metrics"]
        band_y, band_h = 558, 47
        head.append(f'<rect x="48" y="{band_y}" width="1184" height="{band_h}" rx="12" fill="{t["chip"]}" stroke="{t["line"]}" stroke-width="1"/>')
        cw = 1184 / len(metrics)
        for i, (label, value) in enumerate(metrics):
            cx = 48 + i * cw
            if i:
                head.append(f'<line x1="{cx:.1f}" y1="{band_y + 9}" x2="{cx:.1f}" y2="{band_y + band_h - 9}" stroke="{t["line"]}" stroke-width="1"/>')
            self.text(cx + 16, band_y + 17.5, label, size=12.2, fill=t["muted"], weight=700,
                      maxw=cw - 28)
            vs = 16.8
            avail = cw - 30
            while est_w(value, vs, 750) > avail and vs > 14.0:
                vs -= 0.4
            if est_w(value, vs, 750) > avail:
                raise LayoutError(f"[{meta['file']}] 指标过宽: {label} / {value}")
            self.text(cx + 16, band_y + 38.3, value, size=round(vs, 1), fill=t["ink"], weight=750,
                      maxw=avail)

        # footer
        fy = 616
        head.append(f'<line x1="48" y1="{fy}" x2="1232" y2="{fy}" stroke="{t["line"]}" stroke-width="1"/>')
        # column 1 legend（三行固定布局，避免任何列间越界）
        x1 = 48
        self.text(x1, 633, "图例 · LEGEND", size=12.2, fill=t["muted"], weight=800, spacing=0.9)
        rows = [
            (652, [("input", "输入 / 约束"), ("process", "处理 / 模型"), ("core", "核心改动")]),
            (671, [("train", "训练"), ("diag", "诊断 / 风险"), ("evidence", "证据")]),
        ]
        for yy, items in rows:
            lx = x1
            for kind, lab in items:
                self.circle(lx + 5, yy - 4.2, 4.6, self.kinds[kind]["accent"])
                lx += 14
                lx += self.text(lx, yy, lab, size=12.6, fill=t["ink"], weight=600) + 17
        ly = 691
        head.append(f'<line x1="{x1}" y1="{ly - 4}" x2="{x1 + 28}" y2="{ly - 4}" stroke="{t["muted"]}" stroke-width="2"/>')
        head.append(f'<path d="M {x1 + 28} {ly - 8.3} L {x1 + 37} {ly - 4} L {x1 + 28} {ly + 0.3} Z" fill="{t["muted"]}"/>')
        self.text(x1 + 44, ly, "数据流", size=12.6, fill=t["ink"], weight=600)
        head.append(f'<line x1="{x1 + 102}" y1="{ly - 4}" x2="{x1 + 130}" y2="{ly - 4}" stroke="{t["amber"]}" stroke-width="2" stroke-dasharray="4 4"/>')
        self.text(x1 + 137, ly, "反馈 / 可选 · 光点 = 流动", size=12.6, fill=t["ink"], weight=600)

        # column 2 & 3: wrapped notes
        cols = [(420, 366, "读图要点 · HOW TO READ", meta["reading"]),
                (824, 408, "证据边界 · EVIDENCE", meta["boundary"])]
        for cx, cw2, title, body in cols:
            self.text(cx, 633, title, size=12.2, fill=t["muted"], weight=800, spacing=0.9)
            lines = wrap_text(body, cw2, 13.6, 400)
            if len(lines) > 3:
                raise LayoutError(f"[{meta['file']}] 脚注 {title} 超过 3 行：{len(lines)} 行；请压缩文案")
            for i, ln in enumerate(lines):
                self.text(cx, 652 + i * 18.2, ln, size=13.6, fill=t["ink"], weight=400,
                          maxw=cw2, check=False)
        # source line
        self.text(48, 707, "依据：" + meta["sources"], size=11.4, fill=t["faint"], weight=500,
                  maxw=960)
        self.text(1232, 707, "DriveRender 全脉络档案 · 机制示意，非等比工程图", size=11.4,
                  fill=t["faint"], weight=500, anchor="end")
        return "".join(head), ""

    def render(self) -> str:
        t = self.t
        chrome, _ = self._chrome()
        accent = t["accent"]
        amber = t["amber"]
        css = f"""
text{{font-family:"Microsoft YaHei","Noto Sans SC","Segoe UI",system-ui,sans-serif;}}
.mono{{font-family:Consolas,"SFMono-Regular",Menlo,monospace;}}
.flow{{fill:none;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:.5 12.5;animation:dr-flow var(--dur,3.2s) linear infinite;}}
.flow.rev{{animation-direction:reverse;}}
.seq{{fill:none;opacity:0;animation:dr-seq var(--seqdur,8s) ease-in-out infinite;animation-delay:var(--d,0s);}}
.halo{{fill:none;opacity:0;animation:dr-halo 4.8s ease-out infinite;animation-delay:var(--d,0s);}}
.breathe{{animation:dr-breathe 3.4s ease-in-out infinite;animation-delay:var(--d,0s);}}
.dot-pulse{{animation:dr-dot 2.6s ease-in-out infinite;transform-box:fill-box;transform-origin:center;}}
@keyframes dr-flow{{to{{stroke-dashoffset:-28;}}}}
@keyframes dr-seq{{0%,100%{{opacity:0;}} 6%,22%{{opacity:1;}} 33%{{opacity:0;}}}}
@keyframes dr-halo{{0%{{opacity:.62;}} 70%,100%{{opacity:0;}}}}
@keyframes dr-breathe{{0%,100%{{opacity:.38;}} 50%{{opacity:1;}}}}
@keyframes dr-dot{{0%,100%{{transform:scale(.72);opacity:.55;}} 50%{{transform:scale(1.22);opacity:1;}}}}
@media (prefers-reduced-motion: reduce){{
  .flow,.seq,.halo,.breathe,.dot-pulse{{animation:none !important;}}
  .halo,.seq{{opacity:0 !important;}}
  .motion-dot{{display:none !important;}}
}}
"""
        markers = []
        for col in sorted(self.arrow_colors):
            markers.append(
                f'<marker id="{self._id("ah", col)}" viewBox="0 0 8 8" refX="6.6" refY="4" '
                f'markerWidth="6.2" markerHeight="6.2" orient="auto" markerUnits="strokeWidth">'
                f'<path d="M 0.5 0.8 L 7.4 4 L 0.5 7.2 Z" fill="{col}"/></marker>'
            )
        defs = (
            f'<defs>'
            f'<linearGradient id="headGrad" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{t["bg2"]}"/><stop offset="1" stop-color="{t["bg"]}"/></linearGradient>'
            f'<linearGradient id="topRule" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0" stop-color="{accent}"/><stop offset=".62" stop-color="{amber}"/>'
            f'<stop offset="1" stop-color="{t["blue"]}"/></linearGradient>'
            f'<pattern id="dotgrid" width="24" height="24" patternUnits="userSpaceOnUse">'
            f'<circle cx="2" cy="2" r="0.95" fill="{t["grid"]}" opacity=".5"/></pattern>'
            f'<filter id="soft" x="-12%" y="-12%" width="124%" height="134%" color-interpolation-filters="sRGB">'
            f'<feDropShadow dx="0" dy="2" stdDeviation="2.2" flood-color="{t["shade"]}" flood-opacity="{t["shadow_op"]}"/>'
            f'</filter>'
            + "".join(markers) + "</defs>"
        )
        title = _xml_escape(self.meta["title"])
        desc = _xml_escape(self.meta["desc"])
        svg = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!-- Generated by reports/src/atlas_diagrams.py. Facts: README.md, docs/versions/*.md, reports/src/history.md. -->\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'role="img" aria-labelledby="plate-title plate-desc" lang="zh-CN">\n'
            f'<title id="plate-title">{title}</title>\n'
            f'<desc id="plate-desc">{desc}</desc>\n'
            f'<style><![CDATA[{css}]]></style>\n'
            f'{defs}\n'
            f'{chrome}\n'
            + "\n".join(self.parts) + "\n</svg>\n"
        )
        return svg


# ---------------------------------------------------------------------------
# META（每个版本的标题、脚注、指标与证据边界）
# ---------------------------------------------------------------------------
META: dict[str, dict] = {}


def register(key: str, **kw) -> None:
    META[key] = kw


register(
    "official",
    file="official.svg", badge="官方", theme="dark",
    kicker="DRIVERENDER ATLAS　·　00 / 21　·　SOURCE BLUEPRINT",
    title="官方实现：一条车外视角的完整生成链",
    subtitle="RealityView / 论文 v3 · 1.3B 两步 · 从多路观测、目标视角投影到虚拟跟车视频的参考通路",
    phase="官方源码蓝图 · 1179cbd",
    desc="暗色蓝图风格的官方 DriveRender 推理架构图：六路相机与雷达锚点经 Pi3X 深度和局部校正反投影成带颜色与动态标签的点云；在自车坐标系 follow 机位（后 7.6 米、高 6.1 米、俯角 27 度）泼溅投影，历史静态点只填未占用处，自车网格进入条件；H/Z/G/R 四流加 Plücker 射线和固定黑车提示送入 1.3B DiT（30 层、宽 1536、12 头），两步 Euler 从 sigma 1 经 5/6 到 0，每窗 5 个潜帧，首窗 17 帧、续窗 20 帧，完整 Wan 编解码，末 3 个生成潜帧回灌为下一窗历史。",
    metrics=[
        ("模型与采样 · 1.3B 常规路径", "30 层 · 宽 1536 · 12 头 · 两步 Euler"),
        ("满窗视觉 token（无参考 / 加两参考）", "20,280 → 23,400"),
        ("窗口计划 · 5 个潜帧 / 窗", "首窗 17 帧 · 续窗 20 帧"),
        ("V19 同尺寸官方组件 · 预投影回放", "7.62 FPS · 首张中位 2.40 s"),
    ],
    reading="从左上角观测一路读到解码与反馈：核心在③四流条件与④联合去噪，⑤决定窗口与两步时间表；橙色为定义性机制，虚线是可选参考流与跨窗回灌。",
    boundary="按作者仓库 1179cbd 的 1.3B 常规路径整理；速度是 320×192 预投影回放，不含采集、重建与显示；FID/FVD 不与本机小图吞吐横比，论文训练/蒸馏未随仓库发布。",
    sources="reports/11-official.html · docs/versions/V15.md · docs/versions/V19.md · docs/legacy.md",
    core="官方参考：六路重建 → follow 投影 → H/Z/G/R 四流 → 两步 Euler → Wan 解码",
)


# ---------------------------------------------------------------------------
# 构建函数：official
# ---------------------------------------------------------------------------
def build_official() -> Plate:
    p = Plate(META["official"], theme="dark")
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # 六列流水线：列更窄，所以正文只保留短句；数字/公式放到小标签。
    cols = [(64, 174, "01 · 观测与几何"), (252, 170, "02 · 虚拟跟车投影"),
            (438, 186, "03 · 四流条件"), (640, 212, "04 · 联合 DiT · 1.3B"),
            (868, 172, "05 · 窗口与两步 Euler"), (1056, 160, "06 · 解码与反馈")]
    for x, w, label in cols:
        p.text(x, 158, label, size=12.4, fill=acc if "04" not in label else amb, weight=800, spacing=0.6)

    # ---- 01 observations & geometry
    c1a = p.card(64, 172, 174, 86, "多路观测", "6 路同步 RGB\n位姿 · 激光雷达锚点", kind="input",
                 title_size=15.6, body_size=13.2)
    c1b = p.card(64, 272, 174, 108, "深度与点云", "Pi3X 深度 → 尺度恢复\nLiDAR 局部逆深度校正\n反投影：带颜色/动态标签",
                 kind="process", title_size=15.6, body_size=13.2)
    c1c = p.card(64, 394, 174, 86, "动态权重", "历史只取静态点\n可动物体不参与补洞",
                 kind="process", title_size=15.6, body_size=13.0)
    p.arrow([(151, 258), (151, 270)], sw=1.8, flow=True, dur=2.2)
    p.arrow([(151, 380), (151, 392)], sw=1.8, flow=True, dur=2.2)
    p.text(64, 505, "Xw = R·dK⁻¹u + t（反投影）", size=12.1, fill=mut, weight=500, maxw=174)

    # ---- 02 follow projection
    c2a = p.card(252, 172, 170, 122, "follow 机位", "后 7.6 m · 高 6.1 m\n俯角 27° · f 488 px\n画幅 832×480",
                 kind="core", title_size=15.6, body_size=13.2, kicker="固定目标相机 · 主点 416,240")
    c2b = p.card(252, 308, 170, 84, "当前点泼溅", "近深先胜 · 锁住已覆盖\n动态过半标为移动",
                 kind="process", title_size=15.4, body_size=13.0)
    c2c = p.card(252, 406, 170, 84, "填洞 + 合入自车", "静态点只填未占用\n车身/阴影先进入条件",
                 kind="process", title_size=15.4, body_size=13.0)
    p.arrow([(337, 294), (337, 306)], sw=1.8, flow=True, dur=2.0)
    p.arrow([(337, 392), (337, 404)], sw=1.8, flow=True, dur=2.0)
    p.arrow([(238, 208), (250, 208)], sw=1.8, flow=False)
    p.arrow([(422, 350), (436, 350)], sw=1.8, flow=False)
    p.text(252, 510, "自车条件：z ≤ 背景 +0.1 m", size=12.0, fill=mut, weight=500, maxw=170)
    p.text(252, 525, "α > 0.05 车层 → 运动掩码", size=12.0, fill=mut, weight=500, maxw=170)

    # ---- 03 four visual streams
    streams = [
        ("H", "历史", "3 个生成潜帧\n首窗取噪声历史", "#8fd4ff"),
        ("Z", "目标", "5 个噪声潜帧\n采样唯一改写", "#ffce8a"),
        ("G", "几何", "5 个投影潜帧\n有效 / 动态掩码", "#86e7c9"),
        ("R", "可选参考", "源相机潜帧\n官方常规入口省略", "#c4afff"),
    ]
    for (code, name, body, col), yy in zip(streams, [172, 238, 304, 370]):
        p.rect(438, yy, 186, 58, "#0e2a34" if code != "R" else "#0b232c", t["line"], 1.15, 10,
               shadow=False, dash=None if code != "R" else "4 5")
        p.circle(458, yy + 29, 13, col, opacity=0.16)
        p.text(458, yy + 33.2, code, size=14.2, fill=col, weight=800, anchor="middle", check=False)
        p.text(478, yy + 20.5, name, size=14.0, fill=ink, weight=700, check=False)
        bl = wrap_text(body, 138, 12.1, 400)
        if len(bl) > 2:
            raise LayoutError(f"[official.svg] stream {code} 文本超过 2 行: {bl}")
        for i, ln in enumerate(bl):
            p.text(478, yy + 37.2 + i * 15.4, ln, size=12.1, fill=mut, weight=500, check=False)
        p.arrow([(624, yy + 29), (638, yy + 29)], sw=1.7, flow=False, color=acc)
    p.text(438, 448, "Plücker 射线：目标 / 几何共用", size=12.0, fill=acc, weight=700, maxw=186)
    p.text(438, 466, "历史相机项 = 0；首帧掩码 ×3", size=12.1, fill=mut, weight=500, maxw=186)
    p.text(438, 484, "掩码 4×8×8：有效 → 动态", size=12.1, fill=mut, weight=500, maxw=186)
    p.text(438, 502, "UMT5 文本 → 黑车固定提示", size=12.1, fill=mut, weight=500, maxw=186)
    p.text(438, 520, "参考流：H+L+8+4m", size=12.0, fill=mut, weight=500, maxw=186)

    # ---- 04 DiT
    dt = p.card(640, 172, 212, 238, "联合 DiT · 1.3B", kind="model", kicker="H / Z / G / R 自注意力",
                title_size=18.0, body_size=13.1,
                body="30 层 · 宽 1536 · 12 头 · FFN 8960\nUMT5 黑车提示 → 交叉注意力\n末层：全部 K/V，只算目标查询\n输出头只读目标位置的速度 v\n视觉 token：无参考 20,280\n加两张参考：23,400")
    p.arrow([(852, 232), (866, 232)], sw=1.9, flow=True, dur=2.4)
    p.arrow_label(859, 220, "v", size=12.6, fill=amb, bg=t["stage"], h=17)
    p.rect(640, 420, 212, 34, "#0e2a34", t["line"], 1.0, 9)
    p.text(651, 441.5, "v 只改写 Z 流；文本 K/V 可缓存", size=12.0, fill=mut, weight=500, maxw=192)
    p.card(640, 458, 212, 66, None, "论文训练：3 连续窗 · 真实历史 · 2 参考\n另含联合引导 / PSR / DMD 蒸馏", kind="neutral",
           body_size=12.0, pad=8, shadow=False)

    # ---- 05 sampling & windows
    sam = p.card(868, 172, 172, 140, "两步 Euler", "σ：1 → 5/6 → 0\nσ = 5s/(1+4s)\n每窗重设 CPU 种子\nz ← z + Δσ·v",
                 kind="core", title_size=15.8, body_size=13.0, kicker="时间表与步数")
    p.rect(868, 324, 172, 120, "#0e2a34", t["line"], 1.1, 12)
    p.text(880, 343, "窗口 = 5 个潜帧", size=13.4, fill=ink, weight=700)
    for i, lab in enumerate(["1", "4", "4", "4", "4"]):
        bx = 880 + i * 29.5
        p.rect(bx, 352, 26, 26 if i else 22, acc if i else amb, rx=3, opacity=0.9 if i == 0 else 0.36)
        p.text(bx + 13, 370 if i else 367.5, lab, size=11.4, fill="#062029", weight=800, anchor="middle", check=False)
    p.text(880, 400, "首窗 1+4×4 = 17 帧", size=12.4, fill=ink, weight=600)
    p.text(880, 418, "续窗 5×4 = 20 帧", size=12.4, fill=ink, weight=600)
    p.text(880, 436, "只解码有贡献的 4 帧组", size=11.9, fill=mut, weight=500)
    p.card(868, 454, 172, 72, "窗口尾张补齐", "整窗含后半段观测\n短尾补尾帧后裁回有效组", kind="process",
           title_size=13.2, body_size=11.8, pad=8)
    p.arrow([(1040, 228), (1054, 228)], sw=1.9, flow=True, dur=2.2)

    # ---- 06 decode & feedback
    p.card(1056, 172, 160, 112, "Wan 因果 VAE", "完整变分编解码\n编码 / 解码缓存独立\n10 fps 回放输出", kind="process",
           title_size=15.6, body_size=13.0)
    p.card(1056, 300, 160, 84, "车外跟车视频", "832×480 原生 · 10 fps", kind="output",
           title_size=15.4, body_size=13.0, valign="center")
    p.arrow([(1136, 284), (1136, 298)], sw=1.9, flow=True, dur=2.0)
    p.card(1056, 398, 160, 122, "缓存能隐藏什么", "文本 K/V 按片复用\n点云/参考嵌入按窗备\n投影缓存可跳过 Pi3X\n缓存不消除未来帧等待", kind="neutral",
           title_size=14.0, body_size=12.2)

    # feedback loop along the bottom, back to H
    fb = "M 1136 520 V 540 H 430 V 202 H 436"
    p.path(fb, stroke=amb, sw=1.9, dash="5 6", opacity=0.8, marker_end=amb)
    p.add(f'<path class="flow rev" d="{fb}" stroke="{amb}" stroke-width="2.4" style="--dur:4.4s"/>')
    p.motion_dot(fb, color=amb, dur=6.8, r=3.4)
    p.arrow_label(815, 540, "跨窗反馈：末 3 个生成潜帧 → 下一窗 H ｜ VAE 编解码缓存随窗延续", size=12.3,
                  fill=amb, bg=t["stage"], weight=700, h=19)
    p.text(64, 523, "10 Hz：首窗收集 ≈ 1.6 s", size=12.0, fill=mut, weight=600, maxw=174)

    # sequence: 观测 → follow → 四流 → DiT → 采样 → 解码
    p.sequencer([(64, 172, 174, 86), (252, 172, 170, 146), (640, 172, 212, 238),
                 (868, 172, 172, 132), (1056, 172, 160, 112)], color=amb, start=0.3, step=0.95, seqdur=9.2)
    return p


# ===========================================================================
# V01 – V05
# ===========================================================================
register(
    "V01", file="V01.svg", badge="V01",
    kicker="DRIVERENDER ATLAS　·　01 / 21　·　单图纯旋转",
    title="V1　让公开权重先跑起来：单图、射线与 Wan",
    subtitle="首个非官方单相机推理 · 论文示例图原地右转 5° · 832×480 × 17 帧 · 2 步 / 4 步权重各加载 951 个张量",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V1 架构图：一张源图经虚拟相机原地右转 5 度得到覆盖率 94.25% 的投影，右侧留白交给生成器；条件窗含 5 个目标潜帧（噪声）、3 帧噪声历史、5 帧投影几何和 2 张参考图；30 层 DiT 在自注意力前加入射线编码并在输出端投影；2 步或 4 步采样后 Wan VAE 解码 17 帧 832×480 视频。底部标出当时尚未与官方核对的射线顺序、掩码打包、采样时间表与相机注入位置。",
    metrics=[
        ("投影覆盖 · 原地右转 5°", "94.25% · 右侧留白交生成器"),
        ("输入 → 输出", "1 张源图 → 17 帧 · 832×480"),
        ("RTX 3060 · 纯去噪（2 步 / 4 步）", "21.57 s / 42.41 s"),
        ("权重加载 / 峰值分配", "951 张量 ×2 · 4,632 MiB"),
    ],
    reading="V1 的核心改动在最左端：用 1 张图 + 原地旋转取代真实行车输入；③–⑤ 都是通用扩散先验，只验证公开权重能跑通与旋转后的视角补全。",
    boundary="单帧纯旋转没有平移视差与遮挡真值；射线顺序、掩码打包、采样时间表、相机注入位置当时尚未与官方核对；耗时为早期含加载开销的测量，不可与 V6 常驻吞吐横比。",
    sources="reports/src/history.md · docs/legacy.md · docs/one_step.md · docs/architecture.html",
    core="单图 + 虚拟旋转 + Wan 编解码",
)


def build_v01() -> Plate:
    p = Plate(META["V01"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    row = [
        p.card(64, 172, 196, 168, "① 单张源图", "论文示例图 S3\n源 1 帧 · 832×480\n固定虚拟相机内参", kind="input",
               title_size=17.0, body_size=13.6, valign="center"),
        p.card(294, 172, 222, 168, "② 原地右转 5°", "虚拟相机绕光心旋转\n单应 / 射线生成投影\n覆盖 94.25% · 右侧留白", kind="core",
               kicker="本版核心改动", title_size=17.0, body_size=13.6, valign="center"),
        p.card(550, 172, 270, 168, "③ 条件窗口 · 17 帧", "5 个目标潜帧（初始噪声）\n3 帧历史：噪声\n5 帧投影几何 + 掩码\n2 张参考图（源帧单独编码）", kind="process",
               title_size=17.0, body_size=13.6, valign="center"),
        p.card(854, 172, 190, 168, "④ DiT · 30 层", "宽 1536 · 12 头\n射线编码 → 自注意力\n输出端再做投影\n2 步 / 4 步 Euler", kind="model",
               kicker="post 相机注入", title_size=17.0, body_size=13.2, valign="center"),
        p.card(1078, 172, 138, 168, "⑤ Wan 解码", "因果 VAE\n17 帧 · 832×480\n10 fps 回放", kind="output",
               title_size=16.4, body_size=13.0, valign="center"),
    ]
    for x1, x2 in [(260, 292), (516, 548), (820, 852), (1044, 1076)]:
        p.arrow([(x1, 256), (x2, 256)], sw=2.0, flow=True, dur=2.8)
    p.sequencer([(64, 172, 196, 168), (294, 172, 222, 168), (550, 172, 270, 168), (854, 172, 190, 168),
                 (1078, 172, 138, 168)], color=amb, start=0.2, step=0.9, seqdur=8.2)
    p.beacon(508, 190, amb, r=3.6, dur=2.4)

    # coverage bar
    p.kpanel(64, 356, 466, 78, "input")
    p.text(82, 376, "投影有效区域", size=14.2, fill=ink, weight=800)
    full = 430
    p.rect(82, 385, full, 22, "#dbe7ee", rx=6)
    p.rect(82, 385, full * 0.9425, 22, acc, rx=6, opacity=0.9)
    p.rect(82 + full * 0.9425, 385, full * 0.0575, 22, "#ffe6be", rx=5)
    p.text(92, 400.8, "有效投影 94.25%", size=12.6, fill="#ffffff", weight=700)
    p.text(82, 425, "右侧 ~5.75% 空白：不伪造几何，交给生成器补全", size=12.8, fill=mut, weight=500, maxw=430)

    # what was validated
    p.kpanel(546, 356, 380, 78, "neutral")
    p.text(564, 376, "验证范围", size=14.2, fill=ink, weight=800)
    p.text(564, 397, "✓ 跑通：公开权重、虚拟旋转 5°、旋转补全", size=12.9, fill=p.kinds["evidence"]["accent"], weight=600, maxw=346)
    p.text(564, 417, "✗ 未验证：平移视差、遮挡真值；非官方复现", size=12.9, fill=p.kinds["diag"]["accent"], weight=600, maxw=346)

    # checkpoints
    p.kpanel(942, 356, 274, 78, "neutral")
    p.text(960, 376, "检查点", size=14.2, fill=ink, weight=800)
    p.text(960, 397, "两个检查点各加载 951 个张量", size=12.9, fill=mut, weight=500, maxw=240)
    p.text(960, 417, "2 步 / 4 步权重分别跑通", size=12.9, fill=mut, weight=500, maxw=240)

    # audit caveats
    p.kpanel(64, 448, 1152, 76, "diag", sw=1.2)
    p.text(82, 478, "当时尚未与官方核对（V12 起才逐项复核）", size=15.4, fill=p.kinds["diag"]["title"], weight=800, maxw=360)
    tx = 468
    for s in ["射线顺序", "掩码打包", "采样时间表", "相机注入位置"]:
        w = p.tag(tx, 462, s, kind="diag", size=12.6, h=27, pad=11, fill="#ffffff")
        tx += w + 10
    p.text(1200, 481, "据论文附录与公开权重反推", size=12.3, fill=p.kinds["diag"]["accent"], weight=700, anchor="end")
    p.text(82, 510, "本版是依据论文与 Wan2.1 结构的非官方单相机实现；默认 post 相机注入（自注意力前加射线编码、输出端做投影）。", size=12.6, fill=p.kinds["diag"]["body"], weight=500, maxw=1110)
    return p


register(
    "V02", file="V02.svg", badge="V02",
    kicker="DRIVERENDER ATLAS　·　02 / 21　·　多相机接入",
    title="V2　四路与六路同步：把真实道路投进跟车机位",
    subtitle="同一时刻对齐多路视频 → 单帧深度 + 近似相机 → 点云 → 固定跟车 / 绕行机位 → 融合成单张目标视角条件",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V2 架构图：左侧是自车与四路基础相机、两路可选 B 柱相机的俯视布置；右侧是同一时刻对齐、单帧深度与近似参数反投影、固定跟车或绕行机位投影、DriveRender 只接收融合后的单张目标视角条件。下方对比四路 82.3% 与六路 98.5% 的投影覆盖率、黄线偏移 1.69 与 1.68 px，并用警示卡指出自车真实前进位移当时没有正确传入所有环节，导致多帧叠加时同一路面落到不同位置。",
    metrics=[
        ("同步输入", "4 路基础 · 6 路 = 加 2 路 B 柱"),
        ("投影覆盖率", "四路 82.3% → 六路 98.5%"),
        ("黄线相对投影偏移中位数", "1.69 px → 1.68 px"),
        ("回放速度", "10 fps（早期 30 fps 展示含插帧）"),
    ],
    reading="核心改动全在前端①–③：把多路同一时刻的实拍合成一张目标视角条件，模型只负责补洞；覆盖扩大是几何收益，不等于位置变准。",
    boundary="覆盖率随机位、路段、算法变化；黄线只差 0.01 px，多两路并不消除漂移；当时把虚拟镜头相对车身的运动当作主轨迹，自车前进位移未正确传入所有环节。",
    sources="reports/src/history.md · docs/architecture.html · docs/legacy.md",
    core="多路同步 + 单帧深度投影 + 单目标视角条件",
)


def build_v02() -> Plate:
    p = Plate(META["V02"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    k_in = p.kinds["input"]
    k_core = p.kinds["core"]
    k_vio = p.kinds["train"]
    # left top-down camera rig
    p.kpanel(64, 160, 314, 364, "neutral")
    p.text(80, 184, "多路同步观测（同一时刻）", size=15.6, fill=ink, weight=800)
    p.text(80, 205, "四路：前 · 后 · 左后 · 右后", size=12.9, fill=mut, weight=600)
    p.text(80, 223, "六路：再加左 / 右 B 柱（虚线）", size=12.9, fill=mut, weight=600)
    # car body
    p.rect(190, 312, 62, 92, "#16414d", rx=20)
    p.rect(198, 329, 46, 20, "#3d7987", rx=7)
    p.rect(198, 373, 46, 17, "#3d7987", rx=6)
    p.text(221, 363, "自车", size=13.2, fill="#f1fbf8", weight=700, anchor="middle", check=False)
    # connectors
    for (x1, y1, x2, y2, color, dash) in [
        (221, 274, 221, 310, k_in["accent"], None), (221, 470, 221, 406, k_in["accent"], None),
        (156, 419, 190, 386, acc, None), (286, 419, 252, 386, acc, None),
        (142, 316, 190, 334, k_vio["accent"], "4 4"), (300, 316, 252, 334, k_vio["accent"], "4 4")]:
        p.line(x1, y1, x2, y2, color, 1.6, dash=dash, opacity=0.85)
    for (x, y, w, s, col, dashed) in [
        (168, 242, 106, "前摄 · 兼参考", k_in["accent"], False),
        (168, 468, 106, "后摄", k_in["accent"], False),
        (72, 404, 86, "左后摄", acc, False), (284, 404, 86, "右后摄", acc, False),
        (68, 286, 88, "左 B 柱 ＋", k_vio["accent"], True), (286, 286, 88, "右 B 柱 ＋", k_vio["accent"], True)]:
        p.rect(x, y, w, 30, k_vio["fill"] if dashed else "#ffffff", col, 1.3, 15, dash="4 4" if dashed else None)
        p.text(x + w / 2, y + 20, s, size=12.8, fill=col, weight=700, anchor="middle", check=False)
    p.beacon(221, 360, amb, r=4.0, dur=2.8)

    # right top chain
    n1 = p.card(398, 160, 190, 128, "① 同一时刻对齐", "4 路或 6 路取同刻帧\n覆盖前 + 后 + 左后 + 右后\n六路另加两路 B 柱", kind="input",
                title_size=15.6, body_size=13.2)
    n2 = p.card(610, 160, 216, 128, "② 单帧深度 + 近似相机", "单帧深度 → 点云\n近似内参 / 外参投影\n尚无统一车速尺度", kind="process",
                title_size=15.4, body_size=13.2)
    n3 = p.card(848, 160, 180, 128, "③ 目标机位投影", "固定跟车 / 绕行试验\n当前点投影并融合\n得到一张目标视角图", kind="process",
                title_size=15.4, body_size=13.2)
    n4 = p.card(1050, 160, 160, 128, "④ DriveRender", "只吃单张目标视角条件\n前摄兼作参考图\n补洞 → 10 fps 回放", kind="output",
                title_size=15.0, body_size=13.0)
    for x1, x2 in [(588, 608), (826, 846), (1028, 1048)]:
        p.arrow([(x1, 224), (x2, 224)], sw=1.9, flow=True, dur=2.6)
    p.arrow([(370, 300), (396, 300)], sw=1.9, flow=True, dur=2.3)
    p.sequencer([(398, 160, 190, 128), (610, 160, 216, 128), (848, 160, 180, 128), (1050, 160, 160, 128)],
                color=amb, start=0.25, step=0.85, seqdur=8.0)
    p.motion_dot("M 590 224 H 608 M 828 224 H 846 M 1030 224 H 1048", color=amb, dur=4.0, r=3.0)

    # coverage panel
    p.kpanel(398, 300, 430, 112, "neutral")
    p.text(414, 321, "生成前的投影覆盖率（早期对照）", size=14.2, fill=ink, weight=800)
    for lab, frac, val, yy in [("四路", 0.823, "82.3%", 350), ("六路", 0.985, "98.5%", 384)]:
        p.text(414, yy + 4.5, lab, size=13.2, fill=ink, weight=700)
        p.rect(482, yy - 8, 270, 16, "#e4e8df", rx=5)
        p.rect(482, yy - 8, 270 * frac, 16, acc if lab == "六路" else mut, rx=5, opacity=0.9)
        p.text(762, yy + 4.5, val, size=13.2, fill=ink, weight=800)
    p.text(414, 405, "黄线相对投影偏移中位数：四路 1.69 px · 六路 1.68 px（几乎不变）", size=12.3, fill=mut, weight=500, maxw=402)

    # core change callout
    p.kpanel(848, 300, 362, 112, "core", sw=1.8)
    p.text(866, 322, "★ 核心改动在 ①–③（前端）", size=15.0, fill=k_core["accent"], weight=800)
    for i, ln in enumerate(["同步、单帧深度、机位投影融合都在这里；", "模型只吃一张融合后的目标视角图，", "前摄同时当参考——覆盖是几何收益。"]):
        p.text(866, 345 + i * 19.4, ln, size=13.0, fill=k_core["body"], weight=500, maxw=332)

    # bug callout + reading
    p.card(398, 424, 520, 100, "本版核心缺口（V3 才修）", "自车真实前进位移没有正确传入所有环节，\n虚拟镜头相对车身的运动被当成主轨迹：\n多帧叠加时，同一块路面会落到不同位置。", kind="diag",
           title_size=14.8, body_size=13.0)
    p.card(934, 424, 276, 100, "读数提醒", "覆盖 82.3% → 98.5%\n黄线 1.69 → 1.68 px\n多两路 ≠ 更准", kind="neutral",
           title_size=14.8, body_size=13.0)
    return p


register(
    "V03", file="V03.svg", badge="V03",
    kicker="DRIVERENDER ATLAS　·　03 / 21　·　尺度对齐",
    title="V3　把车速、深度与运动放进同一个世界坐标系",
    subtitle="修正自车运动输入 · 车速约束里程 + 静态特征追踪航向与位移 · DA3-Large / VDA Small / Mask R-CNN · 模型常驻与跨窗 VAE 缓存",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V3 架构图：左侧列出三件新仪器——车速与静态特征追踪给出公里尺度和航向、DA3-Large 与 Video Depth Anything Small 提供多帧深度及连续性、Mask R-CNN 产生动态掩码；中间以源相机 S 和目标相机 T 同在一条随车世界轨迹上示意统一坐标系，并标注前 18 帧估计视觉位移与车速比例、后 56 次帧间移动检验；右侧是 DriveRender 模型常驻与跨窗 VAE 缓存，以及静态特征重投影误差条形图：公开六路 V2 深度 4.16、VDA 5.30、DA3 5.18、DA3 加尺度校正 1.15 像素，快速路对应 2.55、3.13、2.81、2.09 像素。",
    metrics=[
        ("尺度校准", "前 18 帧估比例 → 检验后 56 次移动"),
        ("公开六路 · 静态重投影误差中位", "4.16 → 1.15 px（DA3+尺度）"),
        ("本车快速路 · 同口径", "2.55 → 2.09 px"),
        ("黄线相邻帧变化", "0.20 → 0.13 px（绝对偏移仍 ≈ 1.7 px）"),
    ],
    reading="核心改动在②–③几何前端：先把源相机与虚拟目标相机放进同一世界系，再用前 18 帧把视觉位移对齐到车速；深度只提供相对几何，尺度由车速给。",
    boundary="只恢复平面平移与航向，长弯、起伏路和制动俯仰仍会错；光流参照测不出绝对深度误差；生成器仍会改动车道线位置；重投影是静态点指标，不是车外真值。",
    sources="reports/src/history.md · docs/architecture.html · docs/legacy.md · README.md",
    core="统一世界系 + 车速尺度校准 + 动态掩码",
)


def build_v03() -> Plate:
    p = Plate(META["V03"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # left instruments
    p.text(64, 160, "三件新仪器 · 并行证据", size=12.8, fill=acc, weight=800, spacing=0.6)
    p.card(64, 172, 254, 106, "① 车速 + 静态特征追踪", "车速约束累计里程\n静态特征给航向与相邻位移\n前 18 帧估视觉 / 车速比例", kind="core",
           title_size=15.2, body_size=13.0)
    p.card(64, 288, 254, 96, "② DA3-Large + VDA Small", "多帧几何 / 远景与连续性\n统一尺度后再反投影", kind="process",
           title_size=15.2, body_size=13.0)
    p.card(64, 396, 254, 94, "③ Mask R-CNN 动态掩码", "车辆 / 行人 / 骑行者分割跟踪\n历史点只用静态，不复制移动目标", kind="process",
           title_size=15.2, body_size=12.8)
    p.text(64, 510, "模型常驻显存 · 跨窗 VAE 缓存", size=12.3, fill=mut, weight=600)
    p.arrow([(318, 224), (338, 224)], sw=1.7, flow=True, dur=2.4)
    p.arrow([(318, 338), (338, 338)], sw=1.7, flow=True, dur=2.4)
    p.arrow([(318, 443), (328, 443), (328, 398), (338, 398)], sw=1.7, flow=True, dur=2.4)

    # coordinate panel
    p.kpanel(340, 160, 392, 182, "core", sw=1.8)
    p.text(356, 183, "同一个世界坐标系（随车前进）", size=15.6, fill=p.kinds["core"]["title"], weight=800)
    # ground line with dashes
    p.line(366, 292, 706, 292, p.kinds["core"]["border"], 1.3, dash="3 6", opacity=0.9)
    for cx, lab in [(402, "源相机 S"), (628, "目标相机 T")]:
        p.rect(cx - 22, 222, 44, 28, "#ffffff", p.kinds["core"]["accent"], 1.6, 6)
        p.circle(cx + 12, 236, 4.2, p.kinds["core"]["accent"])
        p.line(cx - 8, 250, cx - 22, 290, acc, 1.3, dash="3 4", opacity=0.7)
        p.line(cx + 8, 250, cx + 24, 290, acc, 1.3, dash="3 4", opacity=0.7)
        p.text(cx, 272, lab, size=13.2, fill=ink, weight=700, anchor="middle")
    p.arrow([(436, 238), (590, 238)], color=p.kinds["core"]["accent"], sw=2.0, flow=True, dur=2.8)
    p.arrow_label(513, 222, "同尺度位移 = 车速 + 航向", size=12.2, fill=p.kinds["core"]["accent"], bg=p.kinds["core"]["fill"], h=19)
    p.text(356, 312, "源相机与目标相机一起随车动；反投影与投影共用同一坐标系。", size=12.2, fill=p.kinds["core"]["body"], weight=500, maxw=360)
    p.text(356, 330, "尺度：前 18 帧估比例 → 后 56 次帧间移动检验。", size=12.2, fill=p.kinds["core"]["body"], weight=500, maxw=360)
    p.motion_dot("M 408 236 H 624", color=p.kinds["core"]["accent"], dur=4.6, r=3.2)

    p.card(340, 354, 392, 84, "投影：带动态掩码的静态点云", "同一世界系反投影并投到目标机位；\n动态区域留空，历史帧只贡献静态点。", kind="process",
           title_size=14.8, body_size=12.9)
    p.card(340, 450, 392, 74, "条件窗 + VAE 缓存", "投影 / 参考 / 掩码入窗；编码与解码缓存独立。", kind="process",
           title_size=14.8, body_size=12.9)
    p.arrow([(536, 342), (536, 352)], sw=1.7, flow=True, dur=2.2)
    p.arrow([(536, 438), (536, 448)], sw=1.7, flow=True, dur=2.2)

    # right: resident model + cache
    p.card(752, 160, 464, 88, "DriveRender 常驻 + 跨窗 VAE 缓存", "会话只加载一次；首窗 17 帧，续窗 20 帧；编码 / 解码缓存延续。", kind="model",
           title_size=16.0, body_size=13.3)
    p.arrow([(732, 238), (750, 238)], sw=1.9, flow=True, dur=2.4)
    p.arrow([(984, 248), (984, 260)], sw=1.7, flow=True, dur=2.0)
    # chart panel
    p.kpanel(752, 262, 464, 172, "neutral")
    p.text(768, 284, "静态特征重投影误差中位数（px，越低越好）", size=14.2, fill=ink, weight=800)
    rows = [("V2 深度", 4.16, 230 * 4.16 / 5.3, mut), ("VDA", 5.30, 230.0, p.kinds["input"]["accent"]),
            ("DA3", 5.18, 230 * 5.18 / 5.3, p.kinds["input"]["accent"]), ("DA3 + 尺度校正", 1.15, 230 * 1.15 / 5.3, acc)]
    for i, (lab, val, bw, col) in enumerate(rows):
        yy = 309 + i * 29
        strong = lab.startswith("DA3 +")
        p.text(770, yy + 4, lab, size=12.9, fill=ink, weight=800 if strong else 600, maxw=118)
        p.rect(894, yy - 8, 230, 16, "#e5e9e0", rx=5)
        p.rect(894, yy - 8, bw, 16, col, rx=5, opacity=0.92 if strong else 0.8)
        p.text(1134, yy + 4, f"{val:.2f}", size=13.0, fill=ink, weight=800 if strong else 600)
    p.text(768, 426, "本车快速路：2.55 → 3.13 → 2.81 → 2.09 px（同顺序）", size=12.2, fill=mut, weight=600, maxw=432)
    p.card(752, 446, 464, 78, "读法 / 仍未解决", "静态点对齐明显改善；生成器仍会改动车道线位置，光流参照测不出绝对深度误差。", kind="diag",
           title_size=14.4, body_size=12.6)
    p.sequencer([(64, 172, 254, 104), (64, 288, 254, 96), (64, 396, 254, 94), (340, 160, 392, 182), (752, 160, 464, 88)],
                color=amb, start=0.25, step=0.8, seqdur=8.2)
    return p


register(
    "V04", file="V04.svg", badge="V04",
    kicker="DRIVERENDER ATLAS　·　04 / 21　·　长片与缓存",
    title="V4　31.7 秒长片：跨窗缓存、滚动校正与镜头交接",
    subtitle="317 帧 / 约 891 m / 15 个窗口边界 · VAE 缓存不重置 · 滚动尺度只改历史投影 · V4.2 后摄校色与互补交接",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V4 架构图：顶部是 16 个连续窗口的影片条——首窗 W1 为 17 帧，W2 到 W16 各 20 帧，共 317 帧、15 个边界——下方一条贯穿的 VAE 编码与解码缓存条强调不重置。中段三卡说明跨窗 VAE 缓存、可选的滚动尺度校正（只缩放历史投影相邻位移，不改车速积分轨迹）与取舍（六路静态点 1.11→1.02 像素、四路 2.18→2.10，黄线 1.95→1.90，但相邻帧波动 0.13→0.16）。底部说明 V4.2 后摄重叠区校色与渐变融和使色差 11.77→2.75，前摄与 B 柱同车重叠有时只 3 帧，短片保留双路互补，31.7 秒长片仍是旧切换。",
    metrics=[
        ("连续生成", "317 帧 · 31.7 s @10 fps · 约 891 m"),
        ("窗口计划", "首窗 17 帧 + 15 窗 ×20 帧 · 15 个边界"),
        ("六路静态点误差（固定→滚动）", "1.11 → 1.02 px（四路 2.18 → 2.10）"),
        ("V4.2 后摄重叠区色差", "11.77 → 2.75"),
    ],
    reading="核心改动在⑤跨窗状态：VAE 编码 / 解码缓存与历史点云一起跨过 15 个边界；滚动校正只缩放历史投影的相邻位移，车速积分出的相机轨迹保持原样。",
    boundary="直路为主（航向总变化约 0.66°），缺连续地标真值；测不出投影与生成一起漂移；滚动校正让黄线帧间波动 0.13→0.16，保留为可选；V4.2 新交接只在短片，31.7 s 长片仍是旧切换。",
    sources="reports/src/history.md · docs/architecture.html · docs/legacy.md",
    core="跨 15 窗 VAE 缓存 + 滚动历史缩放 + V4.2 交接",
)


def build_v04() -> Plate:
    p = Plate(META["V04"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # timeline panel
    p.kpanel(64, 160, 1152, 150, "neutral")
    p.text(82, 184, "连续 317 帧 · 16 个生成窗口 · 15 个窗口边界（缓存不重置）", size=15.6, fill=ink, weight=800)
    p.text(1198, 184, "每 5.6 s 目标机位重复一次侧移 ↺", size=12.4, fill=p.kinds["train"]["accent"], weight=700, anchor="end")
    x0, bw, gap = 82, 66, 4
    for i in range(16):
        bx = x0 + i * (bw + gap)
        is_first = i == 0
        p.rect(bx, 200, bw, 42, amb if is_first else acc, rx=6, opacity=0.92 if is_first else (0.72 if i % 2 else 0.88))
        p.text(bx + bw / 2, 219, f"W{i + 1}", size=12.2, fill="#ffffff", weight=800, anchor="middle", check=False)
        p.text(bx + bw / 2, 235, "17 帧" if is_first else "20 帧", size=11.2, fill="#ffffff", weight=600, anchor="middle", check=False)
        if i < 15:
            p.line(bx + bw + 1.5, 201, bx + bw + 1.5, 241, t["bg"], 1.2, opacity=0.8)
    p.rect(82, 256, 1116, 22, "#dcece7", acc, 1.0, 7, opacity=0.95)
    p.text(640, 271.5, "VAE 编码缓存 ＋ 解码缓存：跨 15 个边界不重置；历史点云与窗口尾巴继续滚动", size=12.4, fill=p.kinds["output"]["title"], weight=700, anchor="middle")
    p.text(82, 298, "帧 1", size=11.9, fill=mut, weight=600)
    p.text(1198, 298, "帧 317 · 10 fps 回放 31.7 秒", size=11.9, fill=mut, weight=600, anchor="end")
    p.text(640, 298, "W1 = 1 + 4×4 = 17 帧　｜　续窗 = 5×4 = 20 帧　｜　每窗共享 VAE 状态", size=12.1, fill=mut, weight=500, anchor="middle")
    # 缓存延续：放在缓存条右端的呼吸光点（不穿越字幕）
    p.beacon(1186, 266.5, amb, r=3.4, dur=2.6)

    # mid cards
    p.card(64, 324, 362, 90, "① 跨窗 VAE 缓存", "编码缓存与解码缓存各自延续；\n317 帧连续，15 个边界不重置。", kind="process",
           title_size=15.4, body_size=13.3)
    p.card(448, 324, 392, 90, "② 滚动尺度校正（可选）", "历史投影相邻位移按前 25 个步长滚动；\n只缩放历史点云，不改车速积分轨迹。", kind="core",
           title_size=15.4, body_size=13.3)
    p.card(862, 324, 354, 90, "③ 取舍：几何好一点，波动多一点", "六路静态 1.11→1.02、四路 2.18→2.10\n黄线 1.95→1.90；相邻帧波动 0.13→0.16", kind="neutral",
           title_size=14.6, body_size=13.0)
    p.arrow([(426, 369), (446, 369)], sw=1.8, flow=True, dur=2.3)
    p.arrow([(840, 369), (860, 369)], sw=1.8, flow=True, dur=2.3)

    p.card(64, 426, 1152, 98, "V4.2 · 多镜头交接（短片验证，长片未覆盖）", "后摄重叠区校色 + 渐变融合：色差 11.77 → 2.75；前摄与 B 柱同时拍到同车有时只有 3 帧，短片保留两个镜头互补的车头 + 车尾；31.7 s 长片仍是较早的单路切换。", kind="train",
           title_size=15.0, body_size=13.2)
    p.sequencer([(82, 200, 66, 42), (448, 324, 392, 90), (64, 426, 1152, 98)], color=amb, start=0.2, step=0.9, seqdur=8.4, rx=8)
    return p


register(
    "V05", file="V05.svg", badge="V05",
    kicker="DRIVERENDER ATLAS　·　05 / 21　·　上角与深度",
    title="V5　不再用画外镜像：只让可信静态证据进入投影",
    subtitle="去掉画外镜像 → 上角不再复制物体 · 画幅内可信静态深度 + 过去 0.6–1.8 s 历史静态点 · V5.1 比较 DA3 / MoGe-3 / 边缘混合",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V5 架构图：左侧旧做法把前摄画幅外的像素镜像回画面，造成上角树梢、路牌、车辆重复；中间是 V5 新规则：当前帧只在画幅内且四邻域有远处静态深度时才采样，两侧额外读取过去约 0.6 到 1.8 秒的静态观测，剩余空白交给生成器；右上角 V5.1 表格对比 DA3、MoGe-3、边缘混合的静态点误差：本车四路 2.23、2.33、2.24 像素，公开六路 1.05、1.21、1.05 像素，继续默认 DA3。底部条形图对比投影原接缝两侧 RGB 平均绝对差：六路旧 27.60 新 4.80，四路旧 38.56 新 9.56。",
    metrics=[
        ("修复动作", "去镜像；只取画幅内可信静态深度"),
        ("接缝色差 · 六路 / 四路", "27.60→4.80 / 38.56→9.56"),
        ("V5.1 静态点误差 · 公开六路", "DA3 1.05 · MoGe-3 1.21 · 混合 1.05 px"),
        ("V5.1 静态点误差 · 本车四路", "DA3 2.23 · MoGe-3 2.33 · 混合 2.24 px"),
    ],
    reading="核心改动在③投影补洞：把‘用画外像素镜像补上角’换成‘只让画幅内可信静态深度与过去 0.6–1.8 秒的静态观测进入几何’，剩余空白交给生成器。",
    boundary="接缝色差下降只说明颜色跳变变小，不证明物体位置正确；两段录像路段与运镜不同；V5.1 沿用 DA3 运动尺度，只反映现有流程的适配，不能当通用深度模型排名。",
    sources="reports/src/history.md · docs/architecture.html · docs/legacy.md",
    core="删镜像 + 可信静态历史点补投影",
)


def build_v05() -> Plate:
    p = Plate(META["V05"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    old = p.card(64, 166, 318, 160, "旧做法 · 画外镜像", "前摄画幅外的像素被镜像回画面，\n上角重复出现树梢、路牌、车辆；\n接缝处颜色跳变大。", kind="diag",
                 title_size=16.0, body_size=13.2, kicker="被删除的补图")
    p.arrow([(382, 246), (404, 246)], color=acc, sw=2.0, flow=True, dur=2.4)
    core = p.card(406, 166, 370, 160, "V5 新规则 · 只让可信静态证据进投影", "① 当前帧：画幅内 + 四邻域有远处静态深度\n② 两侧：过去约 0.6–1.8 s 的静态观测\n③ 剩余空白不伪造实拍，交给生成器", kind="core",
                  title_size=16.0, body_size=13.2, kicker="本版核心改动")
    # V5.1 table panel
    p.kpanel(804, 166, 412, 160, "neutral")
    p.text(822, 188, "V5.1 · 三种深度对照（静态点误差，px ↓）", size=14.6, fill=ink, weight=800)
    p.text(836, 214, "方法", size=12.4, fill=mut, weight=700)
    p.text(1044, 214, "本车四路", size=12.4, fill=mut, weight=700, anchor="end")
    p.text(1196, 214, "公开六路", size=12.4, fill=mut, weight=700, anchor="end")
    p.line(822, 222, 1198, 222, t["line"], 1.0)
    for i, (lab, a, b, default) in enumerate([("DA3（默认）", "2.23", "1.05", True),
                                               ("MoGe-3", "2.33", "1.21", False),
                                               ("边缘混合", "2.24", "1.05", False)]):
        yy = 245 + i * 25
        if default:
            p.rect(816, yy - 17, 388, 24, "#e8f4ee", rx=6)
        p.text(836, yy, ("● " if default else "　 ") + lab, size=13.1, fill=ink, weight=800 if default else 600)
        p.text(1044, yy, a, size=13.1, fill=ink, weight=800 if default else 600, anchor="end")
        p.text(1196, yy, b, size=13.1, fill=ink, weight=800 if default else 600, anchor="end")
    p.text(822, 314, "沿用 DA3 运动尺度与固定轨迹 / 焦距 / 种子；仍默认 DA3。", size=12.0, fill=mut, weight=500, maxw=380)

    # chart panel
    p.kpanel(64, 340, 588, 182, "neutral")
    p.text(80, 362, "投影原接缝两侧 RGB 平均绝对差（旧补图边界 75/76 行，0–255）", size=14.2, fill=ink, weight=800)
    start, unit = 150, 7.6
    for gi, (glab, oldv, newv, y_old, y_new) in enumerate([("六路", 27.60, 4.80, 386, 406), ("四路", 38.56, 9.56, 440, 460)]):
        p.text(82, (y_old + y_new) / 2 + 4.5, glab, size=13.4, fill=ink, weight=800)
        for val, yy, col, tag in [(oldv, y_old, p.kinds["diag"]["accent"], "旧"), (newv, y_new, acc, "新")]:
            p.text(128, yy + 4.5, tag, size=12.2, fill=col, weight=700)
            p.rect(start, yy - 8, val * unit, 16, col, rx=5, opacity=0.86)
            p.text(start + val * unit + 8, yy + 4.5, f"{val:.2f}", size=12.8, fill=ink, weight=700)
    p.text(80, 505, "六路 −22.80，四路 −29.00；色差低 ≠ 位置正确，树梢 / 路牌仍可能重影。", size=12.2, fill=mut, weight=500, maxw=556)
    # right conclusion
    p.card(676, 340, 540, 182, "V5.1 · MoGe-3 值得替换 DA3 吗？", "公开六路 1.05 vs 1.21、本车四路 2.23 vs 2.33（px ↓）。\nMoGe-3 是 370M 单图模型，做 3 轮细化；VDA 补缺失 / 天空；\n边缘混合只在静态深度边缘提取相对 DA3 的局部变化。\n结论：没有稳定优势 → 继续默认 DA3。", kind="process",
           title_size=15.0, body_size=13.0, kicker="深度模型对照")
    p.sequencer([(64, 166, 318, 160), (406, 166, 370, 160), (804, 166, 412, 160), (64, 340, 588, 182)],
                color=amb, start=0.25, step=0.85, seqdur=8.2)
    p.beacon(388, 188, amb, r=3.6, dur=2.4)
    return p


# ===========================================================================
# V06 – V10
# ===========================================================================
register(
    "V06", file="V06.svg", badge="V06",
    kicker="DRIVERENDER ATLAS　·　06 / 21　·　拆解测速",
    title="V6　把生成速度拆开量：末层查询、稀疏条件与 TAEW2.1",
    subtitle="同一段公开六路 57 帧 / 3 窗口 · 分开记录编码、去噪、解码与总时间 · 保留全部投影几何逐项试验捷径，并标出哪些只是诊断",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V6 测速仪表盘：左侧四行是真实改动——末层只计算目标查询（640×368 两步 1.24→1.28 FPS、像素差 0.40）；历史与参考交替棋盘采样而目标、投影全量（thin，1.50 FPS、像素差 4.35）；TAEW2.1 轻量编解码与末尾补帧消除 3 帧滞后（320×192 两步预览 12.37 FPS）；缩短窗口到 1 个潜帧只略提速却使画面崩坏。右侧红色面板列出只能作诊断的更快数字：thin-all 加一步 28.07 FPS 但近车消失，直接跳步纹理重复，1 潜帧恢复完整 Wan 仍只有 3.49 FPS。底部条是每窗潜帧 5/3/1 的窗口长度对照。",
    metrics=[
        ("原始两步 · 640×368", "1.24 FPS（45.79 s / 57 帧）"),
        ("仅末层查询 / 仅稀疏历史+参考", "1.28 / 1.50 FPS · 像素差 0.40 / 4.35"),
        ("两步预览 · 320×192", "12.37 FPS（TAEW2.1 + thin）"),
        ("最快失败对照 · 320×192", "28.07 FPS · MAE 18.24 · 近车消失"),
    ],
    reading="核心改动在②条件和③编解码：先拆开编码、去噪、解码各花多少，再缩短末层查询、稀疏历史与参考 token、换 TAEW2.1；加速是真的，但要连同画质与窗口前提一起读。",
    boundary="计时含编码、条件、DiT、解码与写 MP4；不含加载、上游与显示；行间有热身波动；thin / 跳步 / 缩窗偏离训练分布只作诊断，V6 没有可部署的一步权重。",
    sources="docs/one_step.md · reports/src/history.md · README.md",
    core="末层目标查询 + 稀疏历史/参考 + TAEW2.1 + 窗口诊断",
)


def build_v06() -> Plate:
    p = Plate(META["V06"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    p.text(64, 159, "A · 四档改动：同一段公开六路 57 帧 / 3 窗，模型常驻", size=12.8, fill=acc, weight=800, spacing=0.4)
    p.text(786, 159, "B · 诊断与正确读法", size=12.8, fill=p.kinds["diag"]["accent"], weight=800, spacing=0.4)
    rows = [
        ("① 末层查询 last", "保留全部 K/V；只缩短末层查询、交叉注意力与 FFN", "640×368 两步 1.24 → 1.28 FPS；像素差 0.40（几乎无损但省得少）", "neutral"),
        ("② 稀疏历史 / 参考", "历史与参考图交替棋盘采样；目标与投影全量；射线与 RoPE 同步", "640×368 两步 1.50 FPS；像素差 4.35；每窗 13,800 → 11,500 token", "core"),
        ("③ 轻量编解码 TAEW2.1", "替换编解码；在窗口末尾补帧，修正开头补帧的 3 帧滞后", "320×192 两步预览 12.37 FPS；相对原始 MAE 8.77", "core"),
        ("④ 缩窗 5 → 3 → 1", "每次输出变少、每窗条件开销仍在；窗口外的噪声 / 参考布局被破坏", "1 潜帧两步 7.58 FPS 但碎块狂出；恢复完整 Wan 仍崩（3.49 FPS）", "diag"),
    ]
    boxes = []
    for i, (name, mech, eff, kind) in enumerate(rows):
        y = 170 + i * 70
        p.kpanel(64, y, 704, 62, kind, sw=1.6 if kind == "core" else 1.1, shadow=(kind == "core"))
        p.rect(64, y + 9, 4, 44, p.kinds[kind]["accent"], rx=2)
        p.text(82, y + 25, name, size=13.8, fill=p.kinds[kind]["title"], weight=800, maxw=158)
        ml = wrap_text(mech, 222, 12.5, 400)
        el = wrap_text(eff, 246, 12.7, 600)
        if len(ml) > 2 or len(el) > 2:
            raise LayoutError(f"[V06.svg] 行 {i} 文案过长: mech={ml} eff={el}")
        for j, ln in enumerate(ml):
            p.text(246, y + 24 + j * 17.2, ln, size=12.5, fill=mut, weight=500, check=False)
        for j, ln in enumerate(el):
            p.text(498, y + 24 + j * 17.2, ln, size=12.7, fill=ink, weight=600, check=False)
        boxes.append((64, y, 704, 62))
    p.beacon(754, 180, amb, r=3.3, dur=2.4)
    # right top warning
    p.card(786, 170, 430, 142, "最快的数字都会失败", "thin-all + 一步 → 28.07 FPS，右侧近车几乎消失\n直接跳步 → 纹理重复、对比过强（未蒸馏）\n缩到 1 潜帧：恢复完整 Wan 仍崩（3.49 FPS）", kind="diag",
           title_size=15.8, body_size=13.2, kicker="⚠ 只能作诊断")
    p.card(786, 324, 430, 110, "V6 的正确读法", "12.37 FPS 是 320×192 两步预览的模型常驻生成吞吐；\n即使 28 FPS，模拟 24 FPS 输入首帧仍要等 1.38 s。\nV6 未训练一步权重；默认保留原始 Wan 两步。", kind="neutral",
           title_size=15.2, body_size=13.0)
    p.kpanel(786, 448, 430, 76, "neutral")
    p.text(804, 469, "计时从哪里开始、到哪里结束", size=14.0, fill=ink, weight=800)
    p.text(804, 490, "含投影 / 参考编码、掩码与射线、DiT、解码、写 MP4", size=12.3, fill=mut, weight=500, maxw=400)
    p.text(804, 508, "不含模型加载、上游几何与显示；每行 57 帧 / 3 窗口", size=12.3, fill=mut, weight=500, maxw=400)

    # bottom strip: window lengths
    p.kpanel(64, 456, 704, 68, "neutral")
    p.text(80, 475, "窗口长度对照（320×192 · TAEW2.1 + thin · 两步）", size=13.2, fill=ink, weight=800)
    wins = [("5 潜帧（17 / 20 帧）", "12.12 FPS · 远细节损失"), ("3 潜帧（9 / 12 帧）", "11.81 FPS · 后段现色斑"),
            ("1 潜帧（1 / 4 帧）", "7.58 FPS · 崩坏 / 积压")]
    for i, (a, b) in enumerate(wins):
        xx = 80 + i * 228
        p.text(xx, 496, a, size=12.7, fill=ink, weight=700, maxw=220)
        p.text(xx, 514, b, size=12.4, fill=p.kinds["diag"]["accent"] if i else acc, weight=600, maxw=220)
    p.sequencer([boxes[1], boxes[2], (786, 170, 430, 142)], color=amb, start=0.25, step=0.9, seqdur=8.0)
    return p


register(
    "V07", file="V07.svg", badge="V07",
    kicker="DRIVERENDER ATLAS　·　07 / 21　·　镜头交接",
    title="V7　旁车驶入下一镜头：先检查投影，再检查生成",
    subtitle="锁定前摄 / 内参 / 轨迹 / 机位 / 种子，四路与六路对照 · 跨镜头车尾几何 + 当前观测保护 · 640×368 · 57 帧 · 两步 Wan · 种子 42",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V7 架构图：顶部三张对照卡显示四路对照、六路基线与六路 V7——在右侧单车区的 20 帧里未检出分别为 17、8、0，多检出为 0、1、6，静态误差 4.839、4.738、4.709，相邻 LPIPS 0.09485、0.08381、0.08442。中段拆成两问：①跨镜头车尾几何——同一车 ID 串起前摄与 B 柱，由完整车尾估计宽度、深度和相对速度，近似车身平面约束侧摄并重投影历史车尾；②生成端验收——逐帧检查同一辆车有没有被画成两辆。底部解释运动补偿陷阱：自车在动旁车也在动，把旧像素随自车运动搬过去会把移动目标留在错误位置，因此只信当前观测。",
    metrics=[
        ("输入", "640×368 · 57 帧 · 种子 42 · 两步 Wan"),
        ("未检出 / 20（右侧单车区）", "四路 17 → 六路 8 → V7 0"),
        ("多检出 / 20", "四路 0 → 六路 1 → V7 6"),
        ("V7 速度 / 显存", "1.27 FPS · 首批 14.76 s · 6,354 MiB"),
    ],
    reading="核心改动在③历史补洞与④跨相机交接，分两问：先看原始投影里车头能不能接上车尾，再看生成结果有没有把同一辆车画成两辆；旧像素不能随自车运动直接搬。",
    boundary="检测框数不等于真实车辆数（6 个多检出中 3 帧框高度重叠）；仅公开六路单段离线 --handoff，默认仍原两步；离线关联可用后续帧；未测绝对位姿误差与端到端延迟。",
    sources="docs/roadmap-v19.md · reports/src/history.md · docs/architecture.html",
    core="跨镜头车尾几何 + 当前观测保护（去运动残影）",
)


def build_v07() -> Plate:
    p = Plate(META["V07"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    p.card(64, 164, 360, 122, "四路对照（关掉两路 B 柱）", "覆盖 73.31% · 未检出 17/20\n多检出 0/20 · 静态 4.839\n相邻 LPIPS 0.09485", kind="ghost",
           title_size=15.0, body_size=13.0)
    p.card(444, 164, 360, 122, "六路基线", "覆盖 83.97% · 未检出 8/20\n多检出 1/20 · 静态 4.738\n相邻 LPIPS 0.08381", kind="process",
           title_size=15.0, body_size=13.0)
    p.card(824, 164, 392, 122, "六路 V7", "覆盖 84.00% · 未检出 0/20\n多检出 6/20 · 静态 4.709\n相邻 LPIPS 0.08442", kind="core",
           kicker="本版核心改动 · 跨镜头车尾 + 当前观测保护", title_size=15.4, body_size=13.0)
    p.beacon(1176, 190, amb, r=3.6, dur=2.4)
    # middle: two questions
    p.card(64, 298, 500, 120, "跨镜头车尾几何（前摄 ↔ B 柱）", "同一车 ID 串起前摄与 B 柱；由完整车尾估计宽度 / 深度 / 相对速度；近似车身平面约束侧摄并重投影历史车尾；保护其他车辆与近处遮挡；只处理有当前观测、接近平行的超车。", kind="core",
           kicker="核心改动 ① · 投影里的交接", title_size=15.0, body_size=12.8)
    p.arrow([(566, 356), (588, 356)], sw=1.9, flow=True, dur=2.4)
    p.card(590, 298, 296, 120, "同一辆车被画成两辆？", "逐帧看右侧单车区（3.7–5.6 s）；用检测框数未检出 / 多检出，并用相邻 LPIPS 查闪烁。", kind="process",
           kicker="② 生成里的交接", title_size=15.0, body_size=12.8)
    p.arrow([(888, 356), (904, 356)], color=acc, sw=1.9, flow=True, dur=2.4)
    p.card(906, 298, 310, 120, "更连续，但会多画车", "六路把未检出从 8 降到 0；多检出却从 1 升到 6（其中 3 帧框高度重叠）。旁车更连续，接近并排仍有拉伸与重影。", kind="diag",
           kicker="结论 · 不是免费午餐", title_size=15.0, body_size=12.8)
    # bottom trap + default/cost
    p.card(64, 430, 660, 92, "运动补偿的陷阱：旧像素不能直接搬", "自车在动，旁车也在动；把上一时刻的像素随自车运动补偿过去，移动目标会被留在错误位置 → 只信当前观测，再用近似车身平面约束。", kind="diag",
           title_size=14.8, body_size=12.9)
    p.card(738, 430, 478, 92, "默认与代价", "默认仍是原两步；--handoff 只用于离线研究。RTX 3060 实测 1.27 FPS，首批 17 帧等 14.76 s，峰值 6,354 MiB。", kind="neutral",
           title_size=14.8, body_size=12.9)
    p.sequencer([(64, 164, 360, 122), (444, 164, 360, 122), (824, 164, 392, 122), (64, 298, 500, 120), (590, 298, 296, 120)],
                color=amb, start=0.25, step=0.8, seqdur=8.2)
    # motion: front → pillar handoff light
    loop = "M 318 306 C 400 270, 506 270, 586 306"
    p.path(loop, stroke=amb, sw=1.8, dash="4 6", marker_end=amb, opacity=0.7)
    p.motion_dot(loop, color=amb, dur=4.8, r=3.2)
    return p


register(
    "V08", file="V08.svg", badge="V08",
    kicker="DRIVERENDER ATLAS　·　08 / 21　·　几何与一步读出",
    title="V8　修车尾、补车侧，再用 98,368 个参数试一步",
    subtitle="几何消融四组（640×368 两步）· 只统一车尾 / 加侧摄深度 / 扩历史范围 · 另线：冻结主干，拟合两步终点到一步的线性输出层",
    phase="V1–V8 · 现场几何",
    desc="浅色纸面风格的 V8 架构图，左右两条并行改动线。左线是几何阶梯：V7 基线（覆盖 84.00%，多检出 6/20，静态误差 4.817，相邻 LPIPS 0.0844）→ 只统一车尾（83.98%，1/20，4.836，0.0847，建议先试）→ 加侧摄深度铺地（83.75%，0/20，5.153，0.0945）→ 再扩展历史范围（88.39%，0/20，5.187，0.0976）。右线是一步输出层实验：冻结两步主干，在噪声时刻 1 取最后隐藏特征，用岭回归拟合直接一步与两步终点的速度残差，折入最后 1,536 到 64 的输出读出层，共 98,368 个参数；320×192 上两步 5.74、直接跳步 7.71、拟合一步 7.89 FPS，640×368 上为 1.24、1.85、1.89，640 LPIPS 从 0.154 降到 0.112，但仍多检出 2 帧。",
    metrics=[
        ("只统一车尾 · 多检出", "6/20 → 1/20 帧（时序最稳，建议先试）"),
        ("全部开启 · 投影覆盖率", "88.39%（V7 基线 84.00%）"),
        ("一步读出头", "1,536 → 64 · 98,368 参数 · 主干不变"),
        ("640×368 拟合一步 LPIPS", "0.154 → 0.112（仍有 2 帧多检出）"),
    ],
    reading="两条改动分处两端：③投影几何（统一车尾 / 侧摄铺地 / 扩历史）与⑥输出层（用岭回归把两步终点折进最后 1,536→64 读出）；后者是后来 PSR 试验的起点。",
    boundary="四组几何在 640×368 两步公开六路单段；拟合一步训练 / 验证同路线、共享上游且只一个公开片段，拟合后仍有 2 帧多检出；默认保留两步；像素差是相对两步的 MP4 解码通道平均绝对差。",
    sources="docs/versions/V08.md · reports/src/history.md",
    core="车尾 / 车侧几何修正 + 末层输出头拟合一步",
)


def build_v08() -> Plate:
    p = Plate(META["V08"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # left panel
    p.kpanel(64, 160, 688, 364, "neutral")
    p.text(82, 183, "A · 几何阶梯：每一步修哪里（640×368 两步 · 57 帧）", size=15.2, fill=ink, weight=800)
    cols = [
        ("0 · V7 基线", "neutral", "上一版的投影与深度。", ["84.00%", "6 / 20", "4.817", "0.0844"], None),
        ("1 · 只统一车尾", "core", "同一车尾内减小深度跳变；按像素距离处理重叠足够的同 ID 残边，保护他车与近处遮挡。", ["83.98%", "1 / 20", "4.836", "0.0847"], "建议先试"),
        ("2 · ＋侧摄深度铺地", "process", "用 B 柱 VDA 逆深度、局部斜率与未遮挡近处路面判断能否铺到地面；树木按深度做 3D 投影，补较早前摄静态观测。", ["83.75%", "0 / 20", "5.153", "0.0945"], None),
        ("3 · ＋扩展历史范围", "process", "更早的前摄静态观测补两侧；右侧拉伸减轻，但树、草地、路牌仍会跳动和错位。", ["88.39%", "0 / 20", "5.187", "0.0976"], None),
    ]
    for i, (title, kind, mech, vals, tagtxt) in enumerate(cols):
        x = 80 + i * 164
        p.kpanel(x, 198, 156, 250, kind, sw=1.8 if kind == "core" else 1.1)
        p.rect(x, 208, 4, 230, p.kinds[kind]["accent"], rx=2)
        tl = wrap_text(title, 128, 14.0, 700)
        for j, ln in enumerate(tl):
            p.text(x + 14, 221 + j * 18, ln, size=14.0, fill=p.kinds[kind]["title"], weight=800, maxw=130)
        yy = 221 + len(tl) * 18 + 8
        if tagtxt:
            p.tag(x + 14, yy - 3, tagtxt, kind="core", size=11.8, h=21, pad=7, fill="#fff7e6")
            yy += 25
        ml = wrap_text(mech, 128, 12.0, 400)
        if len(ml) > 5:
            raise LayoutError(f"[V08.svg] 列 {i} 机制文过长 {len(ml)} 行")
        for j, ln in enumerate(ml):
            p.text(x + 14, yy + 14 + j * 15.4, ln, size=12.0, fill=mut, weight=500, check=False)
        p.line(x + 14, 330, x + 142, 330, p.kinds[kind]["border"], 1.0)
        for j, (lab, val) in enumerate(zip(["覆盖", "多检出", "静态误差", "相邻 LPIPS"], vals)):
            yy2 = 350 + j * 22
            p.text(x + 14, yy2, lab, size=11.7, fill=mut, weight=500)
            p.text(x + 142, yy2, val, size=13.0, fill=ink, weight=800, anchor="end")
    p.text(82, 474, "读数：四组均无未检出帧；多检出以 20 帧计，静态重映射误差与相邻 LPIPS 越低越好。", size=12.2, fill=mut, weight=500, maxw=650)
    p.text(82, 496, "只统一车尾时序最稳；全部开启可看完整两侧，但树、草地、路牌仍有跳动。", size=12.2, fill=mut, weight=500, maxw=650)

    # right panel
    p.kpanel(776, 160, 440, 364, "neutral")
    p.text(794, 183, "B · 一步试验：只训练最后的输出层", size=15.2, fill=ink, weight=800)
    p.card(794, 196, 196, 54, "冻结两步主干", "噪声时刻 1 取最后隐藏特征", kind="model",
           title_size=13.8, body_size=11.8, pad=10, shadow=False)
    p.card(1008, 196, 190, 54, "岭回归拟合速度残差", "直接一步 vs 两步终点", kind="train",
           title_size=13.6, body_size=11.8, pad=10, shadow=False)
    p.arrow([(990, 223), (1006, 223)], sw=1.7, flow=True, dur=2.4)
    p.arrow([(1103, 250), (1103, 266), (990, 266), (990, 278)], sw=1.7, flow=True, dur=2.4)
    p.card(794, 278, 404, 54, "折入最后的 1,536 → 64 读出层 · 98,368 个参数", "主干权重不变；推理只跑一次 DiT，直接输出终点速度", kind="core",
           title_size=14.0, body_size=11.9, pad=10, shadow=False)
    p.beacon(1174, 304, amb, r=3.2, dur=2.4)
    # table
    p.text(794, 356, "单轮生成 FPS（RTX 3060）", size=13.0, fill=mut, weight=700)
    for xx, s in [(1014, "两步"), (1104, "直接跳步"), (1186, "拟合一步")]:
        p.text(xx, 356, s, size=12.4, fill=mut, weight=700, anchor="end")
    p.line(794, 364, 1198, 364, t["line"], 1.0)
    for yy, lab, a, b, c in [(385, "320×192", "5.74", "7.71", "7.89"), (408, "640×368", "1.24", "1.85", "1.89")]:
        p.text(794, yy, lab, size=13.0, fill=ink, weight=700)
        p.text(1014, yy, a, size=13.4, fill=ink, weight=600, anchor="end")
        p.text(1104, yy, b, size=13.4, fill=ink, weight=600, anchor="end")
        p.text(1186, yy, c, size=13.8, fill=amb, weight=800, anchor="end")
    p.text(794, 432, "潜变量 MSE：0.09765 → 0.03838（拟合后）", size=12.3, fill=mut, weight=500, maxw=404)
    p.text(794, 451, "像素差 320：14.98 → 9.69；640 LPIPS：0.154 → 0.112", size=12.3, fill=mut, weight=500, maxw=404)
    p.kpanel(794, 464, 404, 44, "diag")
    p.text(806, 491, "拟合一步仍多检出 2 帧（两步 / 直接跳步为 0）；默认保留两步。", size=12.2, fill=p.kinds["diag"]["title"], weight=600, maxw=380)
    p.sequencer([(80, 198, 156, 250), (244, 198, 156, 250), (794, 278, 404, 54)], color=amb, start=0.25, step=0.85, seqdur=8.2)
    return p


register(
    "V09", file="V09.svg", badge="V09",
    kicker="DRIVERENDER ATLAS　·　09 / 21　·　末层 LoRA 与数据",
    title="V9　加数据、加 LoRA，再让学生用自己生成的历史回放",
    subtitle="冻结 1.3B 两步主干 · 末层 FFN 秩 16 LoRA + 读出共 266,304 参数 · 12 公开窗 + 48 nuScenes 窗 = 60 窗 · 8 轮 + 3 轮学生历史回放",
    phase="V9–V14 · 学生与对齐",
    desc="浅色纸面风格的 V9 训练架构图：左侧数据配方把 12 个公开窗与 8 个 nuScenes 训练场景各 6 窗、共 48 窗相加，得到 60 个独立窗口、72,000 个目标 token，以及两步教师保存的噪声、条件、历史与终点。中间冻结 30 层 DiT 前缀，只缓存并训练最后一层 FFN 的秩 16 LoRA 与读出层（266,304 个参数），先 8 轮用教师历史特征训练，再用学生自生成历史从原始噪声重算特征混合训练 3 轮，合计 840 次 AdamW 更新。右侧是两留出场景结果：LPIPS 0.1868 降到 0.1508，潜变量 MSE 0.06811 降到 0.05343，FPS 8.25 到 8.56，首批等待 2.38 到 2.15 秒；并注明改善是多项改动打包发生，640 回归未替换默认。",
    metrics=[
        ("训练窗口（12 公开 + 48 mini）", "60 窗 · 72,000 token"),
        ("可训练参数（秩 16）", "266,304 · 末层 FFN LoRA + 读出"),
        ("留出 LPIPS ↓（nuScenes mini）", "V8 0.1868 → V9 0.1508"),
        ("留出潜变量 MSE ↓", "0.06811 → 0.05343"),
    ],
    reading="核心改动在⑥去噪器末层与训练闭环：冻结前缀，只学末层 FFN 的低秩更新与读出；先学教师历史特征，再用学生自生成历史重算特征混合训练 3 轮。",
    boundary="nuScenes mini 两留出场景 320×192、对两步教师；无真实车外高位真值；数据、LoRA、自生成历史回放、末层查询同时改变，不能单独归因某一项；640 回归的像素与时序误差反而高于 V8。",
    sources="docs/versions/V9-V10.md · reports/src/history.md",
    core="扩教师配对 + 末层 LoRA + 学生自生成历史回放",
)


def build_v09() -> Plate:
    p = Plate(META["V09"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    vio = p.kinds["train"]["accent"]
    # left: data recipe
    p.kpanel(64, 160, 330, 364, "neutral")
    p.text(82, 183, "数据配方 · 教师配对", size=15.0, fill=ink, weight=800)
    p.card(82, 196, 294, 64, "公开车载片段", "12 个训练窗口", kind="input", title_size=15.0, body_size=12.8)
    p.card(82, 268, 294, 64, "nuScenes mini 训练集", "8 个场景 × 6 窗 = 48 窗", kind="input", title_size=15.0, body_size=12.8)
    p.arrow([(229, 260), (229, 266)], sw=1.6, flow=True, dur=1.8)
    p.kpanel(82, 338, 294, 38, "train")
    p.text(229, 363, "= 60 个独立窗口 · 72,000 个目标 token", size=13.0, fill=p.kinds["train"]["title"], weight=700, anchor="middle")
    p.arrow([(229, 376), (229, 386)], sw=1.7, flow=True, dur=2.0)
    p.kpanel(82, 388, 294, 66, "process")
    p.text(96, 410, "两步教师缓存", size=14.0, fill=ink, weight=800)
    p.text(96, 430, "初始噪声 · 条件 · 教师历史 · 两步终点", size=12.3, fill=mut, weight=500, maxw=266)
    p.text(96, 447, "1 → 0.75 → 0（旧两步教师）", size=12.3, fill=acc, weight=600, maxw=266)
    p.text(82, 480, "留出评测：nuScenes mini 的 0103 与 0916", size=12.1, fill=mut, weight=500, maxw=294)
    p.text(82, 498, "各 117 帧 / 6 窗；与训练日志无交集", size=12.1, fill=mut, weight=500, maxw=294)

    # middle: training
    p.kpanel(418, 160, 420, 364, "neutral")
    p.text(434, 183, "训练什么 · 梯度只走末层", size=15.0, fill=ink, weight=800)
    p.card(434, 196, 388, 56, "冻结前缀 · 30 层 DiT", "前缀无梯度；缓存最后一层 FFN 投影的输入与残差状态", kind="model",
           title_size=14.6, body_size=12.2, pad=11, shadow=False)
    p.arrow([(628, 252), (628, 264)], sw=1.8, flow=True, dur=2.2)
    p.card(434, 264, 388, 82, "末层 FFN 秩 16 LoRA ＋ 读出层", "每版 266,304 个可训练参数 · 岭回归初始化读出 8 轮\n输出速度 u；目标 = 初始噪声 − 两步教师终点", kind="core",
           title_size=15.0, body_size=12.8, pad=12)
    p.arrow([(628, 346), (628, 356)], sw=1.8, flow=True, dur=2.2)
    p.card(434, 356, 388, 76, "两阶段回放：先教师历史，再学生历史", "前 8 轮：教师历史特征训练\n后 3 轮：学生自生成历史从同一原始噪声重算特征、混合训练", kind="train",
           title_size=14.6, body_size=12.4, pad=12)
    p.kpanel(434, 442, 388, 34, "process")
    p.text(628, 464, "共 840 次 AdamW 更新 · 60 个独立窗口 · 72,000 目标 token", size=12.4, fill=ink, weight=700, anchor="middle", maxw=372)
    p.text(434, 496, "没有实现完整 MeanFlow 或 DMD；主干始终冻结。", size=12.3, fill=mut, weight=500, maxw=388)
    p.text(434, 514, "V9 相对 V8 的改善是数据、LoRA、回放与末层查询打包发生。", size=12.3, fill=p.kinds["diag"]["accent"], weight=600, maxw=388)
    # feedback loop: from 2-phase replay back to 冻结 prefix
    loop = "M 434 388 H 422 V 214 H 432"
    p.path(loop, stroke=amb, sw=1.7, dash="4 5", marker_end=amb, opacity=0.8)
    p.motion_dot(loop, color=amb, dur=4.8, r=3.0)

    # right: results
    p.kpanel(862, 160, 354, 364, "neutral")
    p.text(880, 183, "留出结果 · nuScenes mini · 320×192", size=14.6, fill=ink, weight=800, maxw=322)
    p.text(880, 208, "指标", size=12.2, fill=mut, weight=700)
    p.text(1018, 208, "V8", size=12.2, fill=mut, weight=700, anchor="end")
    p.text(1110, 208, "V9", size=12.2, fill=mut, weight=700, anchor="end")
    p.text(1200, 208, "变化", size=12.2, fill=mut, weight=700, anchor="end")
    p.line(880, 216, 1200, 216, t["line"], 1.0)
    rr = [("LPIPS ↓", "0.1868", "0.1508", "−19.3%"), ("潜变量 MSE ↓", "0.06811", "0.05343", "−21.6%"),
          ("像素差 ↓", "15.87", "14.23", "−10.3%"), ("上角 MAE ↓", "23.04", "20.34", "−11.7%"),
          ("生成 FPS ↑", "8.25", "8.56", "+3.8%"), ("首批等待 ↓", "2.38 s", "2.15 s", "−0.23 s")]
    for i, (lab, a, b, d) in enumerate(rr):
        yy = 238 + i * 23.5
        p.text(880, yy, lab, size=12.6, fill=ink, weight=600)
        p.text(1018, yy, a, size=12.8, fill=mut, weight=600, anchor="end")
        p.text(1030, yy, "→", size=12.5, fill=mut, weight=600)
        p.text(1110, yy, b, size=13.2, fill=ink, weight=800, anchor="end")
        p.text(1200, yy, d, size=12.4, fill=acc, weight=700, anchor="end")
    p.kpanel(880, 392, 320, 54, "diag")
    p.text(892, 412, "640 回归：V9 LPIPS 0.1094 vs V8 0.1122 略好，", size=11.9, fill=p.kinds["diag"]["title"], weight=500, maxw=298)
    p.text(892, 428, "但像素差 8.34 vs 7.58 更差 → 不替换高分辨率默认。", size=11.9, fill=p.kinds["diag"]["title"], weight=500, maxw=298)
    p.text(880, 470, "训练耗时：V9 单卡 114.4 s，峰值 3,097 MiB", size=12.1, fill=mut, weight=500, maxw=320)
    p.text(880, 488, "（含读缓存 / 特征 / 更新；不含数据与教师生成）", size=12.1, fill=mut, weight=500, maxw=320)
    p.text(880, 508, "推理只跑一次 DiT：初始噪声 − 预测残差 = 终点", size=12.1, fill=acc, weight=600, maxw=320)
    p.sequencer([(434, 264, 388, 82), (434, 356, 388, 76), (82, 196, 294, 64), (82, 268, 294, 64)],
                color=amb, start=0.25, step=0.85, seqdur=8.2)
    p.beacon(816, 302, amb, r=3.2, dur=2.4)
    return p


register(
    "V10", file="V10.svg", badge="V10",
    kicker="DRIVERENDER ATLAS　·　10 / 21　·　一步执行路径压缩",
    title="V10　一步模型的执行路径压缩：折叠提示、稀疏 token、换 TAEW2.1",
    subtitle="保留全部 30 层 · 固定空提示与单步时间点折叠成常量 · 历史 / 参考棋盘采样而几何与目标全量 · TAEW2.1 替换 Wan 编解码 · 导出独立紧凑 DiT",
    phase="V9–V14 · 学生与对齐",
    desc="浅色纸面风格的 V10 架构图：左侧三块被压掉的重复计算分别是固定空提示折叠（UMT5 仅 1 个有效 token 加 511 个相同填充，交叉注意力权重化为 sigmoid(a−b−log 511)，σ=1 的时间嵌入只算一次）、末层只算目标查询（保留全部 K/V）、历史与参考 token 棋盘采样而几何与目标全量，并注明保留 30 层、试删 11/13/16/20/24 层会变糊而弃用。中间是导出的紧凑一步学生 DiT：1,255,395,904 个 DiT 参数，加 TAEW2.1 的 11,315,539 个参数与 659,968 个常量元素，共 1,267,371,411 个标量；跳过完整底模与 Wan。右侧表对比 V8、V9、V10 的 FPS、首批、显存、LPIPS、像素差，并说明 234 帧编解码从 17.27 秒降到 1.51 秒是主要加速来源，640 回归 LPIPS 0.1361 反而差于 V8 的 0.1122。",
    metrics=[
        ("生成吞吐 ↑（nuScenes mini 留出）", "24.16 FPS（V8 8.25 · V9 8.56）"),
        ("首批等待 / 峰值显存", "0.94 s · 2,597 MiB"),
        ("234 帧编解码耗时", "17.27 s → 1.51 s（主要加速来源）"),
        ("留出 LPIPS（V9 曾 0.1508）", "0.1868（回到 V8 水平）"),
    ],
    reading="核心改动在⑤计算图与编解码：把固定空提示、σ=1 时间嵌入折进常量，末层只算目标查询，历史与参考减半，再用 TAEW2.1 替换 Wan；三项叠加得到 24.16 FPS。",
    boundary="仍用两步教师终点监督，未实现 MeanFlow / DMD；只接受固定空提示与单步时刻；训练 / 留出 320×192，640 回归 LPIPS 0.1361 差于 V8 的 0.1122；是离线整窗吞吐，不是在线刷新率。",
    sources="docs/versions/V9-V10.md · docs/one_step.md · reports/src/history.md",
    core="提示与时间折叠 + 稀疏 token + TAEW2.1 + 打包独立 DiT",
)


def build_v10() -> Plate:
    p = Plate(META["V10"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    vio = p.kinds["train"]["accent"]
    # left
    p.kpanel(64, 160, 430, 364, "neutral")
    p.text(80, 183, "被压掉的三块重复计算（仍然保留 30 层）", size=14.8, fill=ink, weight=800)
    p.card(80, 194, 398, 100, "① 固定空提示折叠", "UMT5 空提示只有 1 个有效 token，后 511 个填充相同。交叉注意力权重化为 sigmoid(a−b−log 511)，由 12 个概率直接合成输出；固定 σ=1 时时间嵌入也只算一次。", kind="core",
           title_size=14.6, body_size=12.4, pad=12)
    p.card(80, 304, 398, 92, "② 末层只算目标查询", "保留全部 K/V；只缩短最后一层的查询、交叉注意力与 FFN。数学上不改读取目标，BF16 形状变化带少量数值差。", kind="process",
           title_size=14.6, body_size=12.4, pad=12)
    p.card(80, 406, 398, 96, "③ 历史 / 参考棋盘采样，几何全量", "历史与参考 token 隔点减半；目标与投影 token 全量；索引同步作用于相机射线、RoPE 与输入 token。每窗 13,800 → 11,500 token。", kind="process",
           title_size=14.6, body_size=12.4, pad=12)
    p.text(80, 516, "保 30 层：试删部分中间层后车道线、旁车明显变糊 → 弃用。", size=12.0, fill=mut, weight=500, maxw=398)
    # middle
    p.kpanel(516, 160, 332, 364, "neutral")
    p.text(532, 183, "一次前向的紧凑学生（导出）", size=14.8, fill=ink, weight=800)
    p.card(532, 198, 300, 114, "紧凑一步学生 DiT", "1,255,395,904 个 DiT 参数\nσ=1 · 30 层 · 末层只算目标查询\n固定空提示常量（拒绝其它提示）", kind="model",
           title_size=15.6, body_size=12.6, pad=12)
    p.arrow([(682, 312), (682, 324)], sw=1.8, flow=True, dur=2.2)
    p.card(532, 326, 300, 88, "TAEW2.1 轻量编解码", "11,315,539 个参数；训练也用它编码投影与参考图，推理替换 Wan VAE。", kind="process",
           title_size=15.0, body_size=12.4, pad=12)
    p.arrow([(682, 414), (682, 426)], sw=1.8, flow=True, dur=2.2)
    p.card(532, 428, 300, 76, "打包产物", "1,267,371,411 个标量 + 659,968 个常量元素；跳过完整底模与 Wan。", kind="neutral",
           title_size=14.4, body_size=12.2, pad=10)
    p.text(532, 516, "仍依赖轻量编解码器与仓库空提示文件。", size=12.0, fill=mut, weight=500, maxw=300)
    p.beacon(812, 210, amb, r=3.3, dur=2.4)
    p.arrow([(494, 240), (514, 240)], sw=1.9, flow=True, dur=2.4)
    p.arrow([(848, 240), (868, 240)], sw=1.9, flow=True, dur=2.4)
    # right
    p.kpanel(872, 160, 344, 364, "neutral")
    p.text(888, 183, "前后对照 · nuScenes mini · 320×192", size=14.4, fill=ink, weight=800, maxw=316)
    p.text(888, 208, "留出指标", size=12.0, fill=mut, weight=700)
    for xx, s in [(1050, "V8"), (1128, "V9"), (1202, "V10")]:
        p.text(xx, 208, s, size=12.0, fill=mut, weight=700, anchor="end")
    p.line(888, 216, 1202, 216, t["line"], 1.0)
    rr = [("生成 FPS ↑", "8.25", "8.56", "24.16"), ("首批等待 s ↓", "2.38", "2.15", "0.94"),
          ("峰值 MiB ↓", "3,998", "3,997", "2,597"), ("LPIPS ↓", "0.1868", "0.1508", "0.1868"),
          ("像素差 ↓", "15.87", "14.23", "16.60")]
    for i, (lab, a, b, c) in enumerate(rr):
        yy = 236 + i * 21
        p.text(888, yy, lab, size=12.0, fill=ink, weight=600, maxw=95)
        p.text(1050, yy, a, size=12.2, fill=mut, weight=600, anchor="end")
        p.text(1128, yy, b, size=12.2, fill=mut, weight=600, anchor="end")
        p.text(1202, yy, c, size=12.7, fill=amb if i == 0 else ink, weight=800, anchor="end")
    p.line(888, 332, 1202, 332, t["line"], 1.0)
    p.text(888, 352, "234 帧计时：编解码 17.27 s → 1.51 s（V9→V10）", size=12.2, fill=ink, weight=700, maxw=316)
    p.text(888, 371, "DiT 9.94 s → 8.05 s · 加速主要来自编解码器", size=12.2, fill=mut, weight=500, maxw=316)
    p.text(888, 391, "317 帧连续：23.58 FPS · 首批 1.60 s · 2,592 MiB", size=12.0, fill=mut, weight=500, maxw=316)
    p.card(888, 404, 314, 98, "高分辨率没有一起受益", "640 回归 LPIPS 0.1361，反而差于 V8 的 0.1122；\n只宜作 320 候选；固定空提示 / 单步时刻，\n换提示或多步需重新设计。", kind="diag",
           title_size=13.8, body_size=12.0, pad=10)
    p.sequencer([(80, 194, 398, 100), (532, 198, 300, 114), (532, 326, 300, 88)], color=amb, start=0.25, step=0.85, seqdur=8.2)
    return p


# ===========================================================================
# V11 – V13
# ===========================================================================
register(
    "V11", file="V11.svg", badge="V11",
    kicker="DRIVERENDER ATLAS　·　11 / 21　·　静态增强与网页回放",
    title="V11　不回写模型：在浏览器回放上只增强高可信静态区",
    subtitle="V10 一步结果原样保留 · 解码后 RGB 后处理：高可信静态内部才增强，动态与投影无效区域逐像素不变 · 可选 target_depth · 本地网页只回放",
    phase="V9–V14 · 学生与对齐",
    desc="浅色纸面风格的 V11 架构图：顶部是一条本地网页回放链——已校准的本地场景输入 V10 一步学生与 TAEW2.1，解码后 RGB 分成高可信静态内部（送 V11 可信静态增强，可选 target_depth 须与掩码同网格、单位米、未知置 0）、动态区域（逐像素不变）、投影无效区域（逐像素不变）；增强不回写模型，带虚线绕行表示动态与无效区直通画布。输出叠加程序化自车、JPEG 传输到本地网页画布。底部三块区域卡片说明同帧处理规则；右侧列出 V11 四路 57 帧生成 22.03 FPS、含叠车与 JPEG 接收解码约 16.19 FPS，V10 六路 317 帧生成 24.3 FPS、画布 20.1 FPS；10 Hz 原片按 22 FPS 显示会加快 2.2 倍。",
    metrics=[
        ("V11 四路 57 帧 · 生成 → 含 JPEG", "22.03 → ≈16.19 FPS"),
        ("V10 · 六路 317 帧", "生成 24.3 FPS · 画布更新 20.1 FPS"),
        ("增强边界 · 不回写模型", "动态 / 无效像素逐像素不变"),
        ("节律提醒", "10 Hz 原片按 22 FPS 显示 → 加快 2.2×"),
    ],
    reading="核心改动在输出之后、浏览器显示之前：增强只读 V10 已解码的 RGB 与投影可信度（可选 target_depth 同网格、单位米、未知置 0），不回写模型、不改动态与无效像素。",
    boundary="V11 四路 57 帧与 V10 六路 317 帧场景、预热不同，不作版本排名；生成 FPS 含 VAE 与所选增强，不含叠车与 JPEG；画布更新不等于显示器真实刷新；每窗 17 / 20 帧仍需等待未来输入。",
    sources="docs/versions/V11-V12.md · reports/src/history.md",
    core="解码后 RGB 的可信静态后处理（不回写模型）",
)


def build_v11() -> Plate:
    p = Plate(META["V11"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    p.card(64, 174, 196, 142, "输入 · 本地场景", "已校准的投影片段\n采样频率 / 种子可选\n单会话 · 仅本机回环", kind="input",
           title_size=15.4, body_size=12.9)
    p.card(290, 174, 214, 142, "V10 一步学生", "TAEW2.1 解码\n固定结果进入后处理\n权重与历史都不动", kind="model",
           title_size=15.4, body_size=12.9, kicker="模型通路")
    p.card(534, 174, 242, 142, "解码后的 RGB", "按像素分流：\n高可信静态 → 增强\n动态 / 无效 → 原样透传", kind="process",
           title_size=15.4, body_size=12.9)
    p.card(806, 174, 230, 142, "V11 可信静态增强", "只读同一解码结果与投影\n可选 target_depth：同网格、米、未知置 0\n增强不回写模型", kind="core",
           title_size=15.4, body_size=12.6, kicker="本版核心改动")
    p.card(1066, 174, 150, 142, "画布 + 自车", "本地网页画布\n程序化自车叠加\nJPEG 传输 / 解码", kind="output",
           title_size=15.2, body_size=12.7)
    for x1, x2 in [(260, 288), (504, 532), (776, 804), (1036, 1064)]:
        p.arrow([(x1, 246), (x2, 246)], sw=2.0, flow=True, dur=2.8)
    # bypass: dynamic / invalid pixels go straight to canvas
    byp = [(655, 316), (655, 340), (1141, 340), (1141, 316)]
    p.arrow(byp, color=amb, sw=1.8, dashed=True, flow=True, dur=3.6)
    p.arrow_label(864, 340, "动态 / 投影无效区域：逐像素直通画布", size=12.2, fill=amb, bg=t["stage"], h=19)
    # no write-back arc
    arc = "M 921 174 C 921 151, 397 151, 397 172"
    p.path(arc, stroke=p.kinds["diag"]["accent"], sw=1.5, dash="4 5", marker_end=p.kinds["diag"]["accent"], opacity=0.75)
    p.arrow_label(660, 160, "✕ 增强不回写模型", size=12.2, fill=p.kinds["diag"]["accent"], bg=t["stage"], weight=700, h=18)
    p.beacon(1016, 194, amb, r=3.4, dur=2.4)

    # bottom-left: three regions
    p.kpanel(64, 360, 640, 164, "neutral")
    p.text(82, 382, "同一帧里的三块区域（V11 处理规则）", size=14.8, fill=ink, weight=800)
    regs = [
        ("高可信静态内部", "process", ["相机几何重采样 / 保真增强", "要求投影稠密、邻域一致", "target_depth 同网格、米"]),
        ("动态区域", "diag", ["逐像素不变", "不延用上一时刻的车", "保护前景区"]),
        ("投影无效 / 未知", "neutral", ["逐像素不变；未知不伪造", "target_depth 未知置 0", "空洞颜色过差时削弱通道差"]),
    ]
    for i, (title, kind, lines) in enumerate(regs):
        x = 82 + i * 204
        p.kpanel(x, 394, 190, 104, kind, sw=1.3)
        p.text(x + 12, 415, title, size=13.8, fill=p.kinds[kind]["title"], weight=800, maxw=166)
        for j, ln in enumerate(lines):
            p.text(x + 12, 437 + j * 16.4, ln, size=11.9, fill=p.kinds[kind]["body"], weight=500, maxw=168)
    p.text(82, 513, "可选：小于 20 cm 基线时优先用相机几何重采样；guard_v14 只处理解码后 RGB，默认关且未计入下方计时。", size=11.9, fill=mut, weight=500, maxw=604)

    # bottom-right: browser timing
    p.card(724, 360, 492, 164, "网页回放与计时边界", "· V11 四路 57 帧：模型 22.03 FPS；含叠车 + JPEG 解码 ≈16.19 FPS\n· V10 六路 317 帧：生成 24.3 FPS；画布更新 20.1 FPS\n· 10 Hz 原片按 22 FPS 显示 → 加快 2.2×；每窗 17 / 20 帧仍等未来输入", kind="neutral",
           title_size=15.2, body_size=12.8, kicker="读计时范围")
    p.sequencer([(64, 174, 196, 142), (290, 174, 214, 142), (534, 174, 242, 142), (806, 174, 230, 142), (1066, 174, 150, 142)],
                color=amb, start=0.25, step=0.82, seqdur=8.3)
    return p


register(
    "V12", file="V12.svg", badge="V12",
    kicker="DRIVERENDER ATLAS　·　12 / 21　·　官方源码对齐与校准",
    title="V12　接入作者源码：对齐掩码、射线与时间表，逐项校准几何",
    subtitle="作者 DiT · 相机处理 · 掩码 · 窗口计划 · 两步 Euler（空 UMT5 / 本地 Wan VAE / 320×192）· 未更新教师或学生权重",
    phase="V9–V14 · 学生与对齐",
    desc="浅色纸面风格的 V12 审计图：左上 2×2 卡片列出与作者源码对齐的四组事——掩码 valid 到 dynamic 顺序、各 4×8×8 打包、首帧有效掩码补三份、短尾补帧只解码有贡献组；相机与 Plücker 射线同系、历史相机项与射线原点；作者 Euler 时间表 σ=5s/(1+4s) 从 1 经 5/6 到 0，shift=5 不能单独复现全链，dmd 采样器只是推理重加噪分支；几何六项开关 filter、gaps、gains、ego、guard、proxy 默认全关。右上条形表比较官方局部深度校正前后 AbsRel：DA3-Large 9.22% 到 3.73%，MoGe-3 8.12% 到 3.81%，Pi3X 7.94% 到 3.73%。右中表对比东京留出 LPIPS 与 MAE：旧两步 0.2486/21.66，V12 无额外参考 0.2685/23.98，加首尾前摄参考 0.2319/22.36。右下标注 317 帧 48.28 秒约 6.57 FPS、峰值 4,043 MiB。",
    metrics=[
        ("317 帧六路预投影 · 官方组件", "48.28 s ≈ 6.57 FPS · 峰值 4,043 MiB"),
        ("东京留出 LPIPS ↓（旧/无/加参考）", "0.2486 / 0.2685 / 0.2319"),
        ("官方局部深度校正 · DA3", "AbsRel 9.22% → 3.73%"),
        ("四路白车估算", "57/57 帧触发 · 均约 2,050 px / 帧"),
    ],
    reading="核心改动在③–⑥：把自研近似路径逐项换为作者实现并做控制变量；收益最大的是官方采样时间表 + 前摄首尾参考，而不是更新权重。",
    boundary="未更新权重；沿用本地 Wan VAE、空 UMT5、320×192，不等同原生 832×480；窗尾参考使其只能离线；东京两段参与过选型；几何开关为可选。",
    sources="docs/versions/V12.md · docs/versions/V11-V12.md · reports/src/history.md",
    core="作者 DiT / 掩码 / 射线 / 两步 Euler 对齐 + 几何与深度校准",
)


def build_v12() -> Plate:
    p = Plate(META["V12"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    p.tag(64, 156, "已对齐 · 作者 DiT / 相机处理 / 掩码 / 窗口计划 / 两步 Euler", kind="core", size=12.2, h=24, pad=10, fill="#fff2df")
    p.tag(478, 156, "仍本地 · Diffusers Wan VAE / 空 UMT5 / 320×192", kind="neutral", size=12.2, h=24, pad=10)
    p.card(64, 190, 320, 122, "掩码打包 · 窗口计划", "valid → dynamic 顺序；各 4×8×8（每类 256 通道）；首帧有效掩码补三份；短尾补帧后只解码有贡献的组。", kind="core",
           kicker="① 掩码与窗口", title_size=15.0, body_size=12.6)
    p.card(396, 190, 320, 122, "同一坐标系 + Plücker 射线", "核对全片首目标坐标系、历史相机项与射线原点；目标 / 点云复用 (o×d, d)，配合时空 RoPE。", kind="process",
           kicker="② 相机与射线", title_size=15.0, body_size=12.6)
    p.card(64, 322, 320, 122, "作者 Euler：1 → 5/6 → 0", "σ = 5s/(1+4s)、shift = 5；只改 shift 不能复现全链；--sampler dmd 只是推理重加噪分支，不等于 DMD 后训练。", kind="process",
           kicker="③ 采样时间表", title_size=15.0, body_size=12.6)
    p.card(396, 322, 320, 122, "几何开关（默认全关）", "filter / gaps / gains / ego / guard / proxy：\n过滤、补洞筛选、重叠校色、自车入条件、车身撤回、估算旁车。", kind="train",
           kicker="④ 遮挡与校准开关", title_size=15.0, body_size=12.6)
    p.beacon(700, 184, amb, r=3.4, dur=2.4)

    # right: depth local correction chart
    p.kpanel(744, 184, 472, 146, "neutral")
    p.text(760, 205, "官方局部深度校正前后 · AbsRel（%、越低越好）", size=13.9, fill=ink, weight=800)
    p.text(760, 226, "深度输入", size=11.9, fill=mut, weight=700)
    p.text(924, 226, "仅全局尺度", size=11.9, fill=mut, weight=700, anchor="end")
    p.text(1034, 226, "官方局部校正", size=11.9, fill=mut, weight=700, anchor="end")
    p.text(1200, 226, "每组中位耗时", size=11.9, fill=mut, weight=700, anchor="end")
    p.line(760, 233, 1200, 233, t["line"], 1.0)
    for i, (lab, a, b, tm) in enumerate([("DA3-Large 六路", 9.22, 3.73, "0.60 s"), ("MoGe-3 前摄", 8.12, 3.81, "0.85 s"), ("Pi3X 六路", 7.94, 3.73, "1.13 s")]):
        yy = 253 + i * 22
        p.text(760, yy, lab, size=12.4, fill=ink, weight=600, maxw=110)
        p.text(924, yy, f"{a:.2f}%", size=12.6, fill=mut, weight=600, anchor="end")
        p.text(940, yy, "→", size=12.0, fill=mut, weight=600)
        p.text(1034, yy, f"{b:.2f}%", size=12.8, fill=acc, weight=800, anchor="end")
        p.text(1200, yy, tm, size=12.1, fill=mut, weight=500, anchor="end")
    p.text(760, 321, "22,583 个共同拟合点；按连续表面与深度边缘筛邻居，在逆深度域局部拟合。", size=11.7, fill=mut, weight=500, maxw=438)

    # right: Tokyo teacher comparison
    p.kpanel(744, 342, 472, 104, "neutral")
    p.text(760, 362, "东京留出 · 教师对照（320×192）", size=13.9, fill=ink, weight=800)
    p.text(760, 381, "方案", size=11.8, fill=mut, weight=700)
    p.text(1122, 381, "LPIPS ↓", size=11.8, fill=mut, weight=700, anchor="end")
    p.text(1198, 381, "像素 MAE ↓", size=11.8, fill=mut, weight=700, anchor="end")
    for i, (lab, a, b, hi) in enumerate([("旧两步", "0.2486", "21.66", False), ("V12 无额外参考", "0.2685", "23.98", False), ("V12 + 前摄首尾参考", "0.2319", "22.36", True)]):
        yy = 401 + i * 17.5
        if hi:
            p.rect(752, yy - 13, 456, 18, "#e8f4ee", rx=4)
        p.text(760, yy, lab, size=12.1, fill=ink, weight=800 if hi else 600)
        p.text(1122, yy, a, size=12.4, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1198, yy, b, size=12.4, fill=ink, weight=800 if hi else 600, anchor="end")

    # right bottom note strip
    p.kpanel(744, 456, 472, 68, "diag")
    p.text(760, 477, "结果与边界", size=13.6, fill=p.kinds["diag"]["title"], weight=800)
    p.text(760, 496, "317 帧 48.28 s ≈ 6.57 FPS；首窗 17 / 续窗 20 帧；窗尾参考 → 只能离线。", size=11.9, fill=p.kinds["diag"]["body"], weight=500, maxw=440)
    p.text(760, 513, "未改权重；本地 Wan / 空提示 / 320×192 ≠ 原生 832×480。", size=11.9, fill=p.kinds["diag"]["body"], weight=500, maxw=440)
    p.sequencer([(64, 190, 320, 122), (64, 322, 320, 122), (744, 184, 472, 146)], color=amb, start=0.25, step=0.85, seqdur=8.2)
    return p


register(
    "V13", file="V13.svg", badge="V13",
    kicker="DRIVERENDER ATLAS　·　13 / 21　·　DMD 后训练",
    title="V13　冻结主干上的 DMD：教师、辅助头与学生三方训练",
    subtitle="从 V10 一步适配器继续 · 两个学生各更新 48 步 · 辅助读出层预热 8 + 240 步 · 固定 σ=5/6 加噪 · 额外 DMD 损失系数 0.25 · 推理不加载辅助网络",
    phase="V9–V14 · 学生与对齐",
    desc="浅色纸面风格的 V13 DMD 训练图：左侧学生一次前向得到潜帧 z，加噪 x=(1−σ)z+σε，σ 固定为 5/6；冻结教师 T 保留原始时间条件，读取缓存的 Wan 几何与源参考以及学生相同的生成历史，对 x 去噪一次得到速度 v_T 和干净估计 ẑ_T；辅助去噪器 A 复用教师末层特征，只训练速度残差读出（98,368 参数），目标速度为 ε−z，z 完全切断梯度；DMD 方向 g=(ẑ_A−ẑ_T)/mean|z−ẑ_T|，逐样本归一化，学生标签 z−sg(g)；总损失是终点 MSE 加 0.25 倍 DMD MSE；只更新学生末层秩 16 LoRA 与读出（266,304 参数），每学生步前辅助头用独立噪声更新 5 次。右侧结果表：东京 5 段×3 种子，V10 LPIPS 0.24657 / MAE 24.387，仅终点 0.24950 / 24.222，终点+DMD 0.24550 / 24.415；DMD 相对仅终点 LPIPS 15/15 更低、跨窗帧差 14/15 更低、像素 MAE 15/15 更高；辅助头速度 MSE 0.16836 到 0.13983 不能证明画质。",
    metrics=[
        ("训练预算（学生 / 辅助 / 总耗时）", "48 步 / 8+240 步 / 326.55 s"),
        ("显存峰值", "分配 3,212 MiB · 保留 3,536 MiB"),
        ("东京 LPIPS ↓（V10 / 仅终点 / +DMD）", "0.24657 / 0.24950 / 0.24550"),
        ("东京像素 MAE ↓（仅终点 → +DMD）", "24.222 → 24.415（变差）"),
    ],
    reading="核心改动在训练阶段⑥：辅助头与冻结教师的干净预测差构造 DMD 方向；梯度只进学生末层 LoRA 与读出，推理不加载辅助网络，仍只跑一步学生。",
    boundary="教师只是公开两步模型近似，非论文双向联合教师；只覆盖 σ=5/6 单噪声、单 5 潜帧窗口，未做三窗联合；一次训练 / 遍历、小样本；LPIPS 与 MAE 方向相反，默认仍是 V10。",
    sources="docs/versions/V13.md · reports/src/history.md",
    core="冻结主干 + 辅助速度残差读出 + DMD 0.25 损失",
)


def build_v13() -> Plate:
    p = Plate(META["V13"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    p.text(64, 160, "训练图 · 只有学生末层接收 DMD 梯度", size=12.8, fill=acc, weight=800, spacing=0.4)
    p.text(850, 160, "对照结果 · 东京 5 段 × 3 种子", size=12.8, fill=acc, weight=800, spacing=0.4)
    p.card(64, 172, 192, 82, "V10 一步学生 z", "末层秩 16 LoRA + 读出\n5 个生成潜帧", kind="core",
           title_size=14.4, body_size=12.2, pad=11)
    p.card(64, 266, 192, 72, "加噪 x = (1−σ)z + σε", "σ = 5/6 固定\n每次用新抽取的噪声", kind="process",
           title_size=13.2, body_size=12.2, pad=10)
    p.arrow([(160, 254), (160, 264)], sw=1.8, flow=True, dur=2.0)
    p.card(282, 172, 244, 118, "教师 T · 1.3B", "缓存 Wan 几何与源参考；与学生相同的生成历史；对 x 一次去噪 → v_T → ẑ_T。", kind="model",
           kicker="冻结 · 原始时间条件", title_size=15.4, body_size=12.4)
    p.card(282, 298, 244, 98, "辅助去噪器 A · 只训读出", "目标 ε − z；z 完全断梯度；98,368 参数；预热 8 + 240 步。", kind="train",
           kicker="复用 T 的末层特征", title_size=14.6, body_size=12.3)
    p.arrow([(256, 300), (268, 300), (268, 230), (280, 230)], sw=1.7, flow=True, dur=2.2)
    p.arrow([(268, 300), (268, 346), (280, 346)], sw=1.7, flow=True, dur=2.2)
    p.card(554, 172, 270, 116, "构造 DMD 方向 g", "g = (ẑ_A − ẑ_T) / mean|z − ẑ_T|\n逐样本归一化（分母下限 1e−6）；学生更新标签 = z − sg(g)。", kind="core",
           kicker="辅助 − 教师 的干净预测差", title_size=15.2, body_size=12.2)
    p.card(554, 292, 270, 98, "总损失（终点 ＋ DMD）", "MSE(z, 两步终点) + 0.25 · MSE(z, sg(z − g))\n终点来自旧两步教师；DMD 项只训练期使用。", kind="process",
           title_size=14.8, body_size=12.1)
    p.arrow([(526, 214), (552, 214)], sw=1.8, flow=True, dur=2.2)
    p.arrow([(526, 330), (540, 330), (540, 246), (552, 246)], sw=1.8, flow=True, dur=2.4)
    p.arrow([(689, 288), (689, 290)], sw=1.6, flow=False)
    p.arrow([(689, 390), (689, 410)], sw=1.8, flow=True, dur=2.0)
    p.kpanel(64, 412, 760, 46, "core")
    p.text(444, 440, "只更新学生：末层 LoRA（秩 16）+ 读出（266,304 参数）｜ 每学生步前先更新辅助头 5 次", size=13.2, fill=p.kinds["core"]["title"], weight=800, anchor="middle", maxw=740)
    p.text(64, 480, "· 每个场景首窗用原始噪声，之后回灌学生自己末 3 个生成潜帧（历史 stop-grad）。", size=12.2, fill=mut, weight=500, maxw=760)
    p.text(64, 498, "· 对照组只拟合两步终点；实验组加 0.25×DMD。两组起始参数、噪声、场景顺序一致，历史与优化器独立。", size=12.2, fill=mut, weight=500, maxw=760)
    p.text(64, 516, "· 推理只加载学生一步权重，不加载辅助读出层。", size=12.2, fill=amb, weight=600, maxw=760)
    # feedback loop: update back to student z (only student)
    loop = "M 64 436 H 48 V 212 H 62"
    p.path(loop, stroke=amb, sw=1.8, dash="4 5", marker_end=amb, opacity=0.8)
    p.motion_dot(loop, color=amb, dur=4.8, r=3.1)
    p.beacon(760, 188, amb, r=3.3, dur=2.4)

    # right results
    p.kpanel(850, 160, 366, 364, "neutral")
    p.text(868, 200, "东京实测（5 段 × 37 帧 × 3 种子）", size=12.1, fill=mut, weight=700)
    p.text(1012, 222, "LPIPS ↓", size=11.9, fill=mut, weight=700, anchor="end")
    p.text(1100, 222, "像素 MAE ↓", size=11.9, fill=mut, weight=700, anchor="end")
    p.text(1194, 222, "跨窗帧差 ↓", size=11.9, fill=mut, weight=700, anchor="end")
    p.line(868, 230, 1198, 230, t["line"], 1.0)
    for i, (lab, a, b, c, hi) in enumerate([("V10 基线", "0.24657", "24.387", "18.596", False),
                                              ("仅终点训练", "0.24950", "24.222", "18.562", False),
                                              ("终点 + DMD", "0.24550", "24.415", "18.459", True)]):
        yy = 252 + i * 23
        if hi:
            p.rect(860, yy - 17, 346, 24, "#e8f4ee", rx=6)
        p.text(868, yy, lab, size=12.6, fill=ink, weight=800 if hi else 600)
        p.text(1012, yy, a, size=12.6, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1100, yy, b, size=12.6, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1194, yy, c, size=12.6, fill=ink, weight=800 if hi else 600, anchor="end")
    p.text(868, 330, "DMD vs 仅终点：LPIPS 15/15 更低，", size=12.2, fill=acc, weight=700)
    p.text(868, 348, "跨窗帧差 14/15 更低，但像素 MAE 15/15 更高。", size=12.2, fill=p.kinds["diag"]["accent"], weight=700)
    p.text(868, 374, "辅助头速度 MSE：0.16836 → 0.13983", size=12.1, fill=mut, weight=600)
    p.text(868, 392, "只说明更拟合学生样本，不等于画质更好。", size=12.0, fill=mut, weight=500)
    p.card(868, 406, 330, 102, "边界与结论", "单噪声 5/6、单 5 潜帧窗口；教师为公开两步近似，非双向联合教师；一次训练、小样本；LPIPS 与 MAE 方向相反。\n默认保留 V10。", kind="diag",
           title_size=14.0, body_size=11.9, pad=10)
    p.sequencer([(64, 172, 192, 82), (282, 172, 244, 118), (282, 298, 244, 98), (554, 172, 270, 116), (554, 292, 270, 98), (64, 412, 760, 46)],
                color=amb, start=0.25, step=0.75, seqdur=8.6)
    return p


# ===========================================================================
# V14 – V16
# ===========================================================================
register(
    "V14", file="V14.svg", badge="V14",
    kicker="DRIVERENDER ATLAS　·　14 / 21　·　因果短窗与端到端",
    title="V14　因果短窗：只预测当前 1 个潜帧，从点云一路量到浏览器回执",
    subtitle="只用 ≤ t 的观测 · 当前投影单帧独立编码 · 参考 t−4 与 t · 历史固定噪声与流式解码缓存 · 62 s 四路回放逐段计时",
    phase="V9–V14 · 学生与对齐",
    desc="浅色纸面风格的 V14 因果短窗架构图：顶部链从只用 t 及以前观测的因果输入开始——当前投影 t 单帧独立编码，参考图取 t−4 与 t（首帧重复），历史固定为初始噪声并保留历史位姿与流式解码缓存——送入每次只预测 1 个当前潜帧的 V14 短窗学生（从 V10 初始化，末层 LoRA），经 Tiny 流式解码、自车叠加与 JPEG 送入浏览器；每 4 次观测触发 1 组 4 帧输出，仅最后 1 帧为当前画面。左下条形图逐项列出端到端延迟 P50/P95：当前帧排队 7.4/15.3、四路解码缩放 23.9/27.5、车速积分与平面投影 3.7/3.9、窗口构造与编解码及网络 228.4/251.2、自车合成与 JPEG 2.0/2.2、传输与浏览器绘制回执 6.0/8.9，总计 272.3/295.4 毫秒。右下对比训练两版的配对潜变量 MSE：生成历史回灌 0.3606 到 0.1596（弃用，画面严重色块），固定噪声历史加单帧独立投影编码 0.2383 到 0.1602（still 采用）。",
    metrics=[
        ("当前画面刷新", "2.42 张/s（151 / 601 组观测）"),
        ("观测计划到达 → 浏览器回执", "P50 272.3 ms · P95 295.4 ms"),
        ("最大延迟项（P50 / P95）", "窗口/编解码/网络 228.4 / 251.2 ms"),
        ("投影独立编码 · 配对潜变量 MSE", "V10 原参数 0.2383 → 训练后 0.1602"),
    ],
    reading="核心改动在④时间轴：从‘每窗 5 潜帧、可用窗尾未来’改为‘每次只预测当前 1 潜帧、只读 ≤t 输入’；投影改单帧独立编码，历史固定噪声，解码缓存延续。",
    boundary="四路回放用逐帧平面投影与车速积分（未跑 DA3 / 分割 / 在线转弯位姿），护栏与旁车可变；62 s 离线 paced 计时，不含曝光、冷启动与扫描；guard_v14 默认关。",
    sources="docs/versions/V14.md · docs/versions/V16.md · reports/src/history.md",
    core="单潜帧因果短窗 + 单帧投影独立编码 + 端到端分段计时",
)


def build_v14() -> Plate:
    p = Plate(META["V14"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    p.card(64, 166, 232, 140, "因果输入（只用 ≤ t）", "当前投影 t：单帧独立编码\n参考图 t−4 与 t（首帧重复）\n固定噪声历史 · 历史位姿 · 解码缓存", kind="core",
           kicker="本版核心改动 · 时间轴", title_size=15.2, body_size=12.4)
    p.card(322, 166, 196, 140, "V14 短窗学生", "每次 1 个潜帧（当前帧）\n从 V10 初始化；末层 LoRA\n冻结前缀，只读前缀", kind="model",
           title_size=15.2, body_size=12.4)
    p.card(544, 166, 160, 140, "Tiny 流式解码", "缓存延续\n只取当前帧\n回顾帧不计", kind="process",
           title_size=15.0, body_size=12.4)
    p.card(730, 166, 166, 140, "自车叠加 + JPEG", "程序化车身\n当前帧编码\n发到本机网页", kind="process",
           title_size=14.8, body_size=12.4)
    p.card(922, 166, 294, 140, "浏览器画布 + 回执", "每 4 次观测 → 1 组 4 帧\n仅最后 1 帧为当前画面\n两次 requestAnimationFrame 回执", kind="output",
           title_size=15.2, body_size=12.6)
    for x1, x2 in [(296, 320), (518, 542), (704, 728), (896, 920)]:
        p.arrow([(x1, 236), (x2, 236)], sw=2.0, flow=True, dur=2.8)
    p.sequencer([(64, 166, 232, 140), (322, 166, 196, 140), (544, 166, 160, 140), (730, 166, 166, 140),
                 (922, 166, 294, 140)], color=amb, start=0.25, step=0.9, seqdur=8.4)
    p.beacon(277, 185, amb, r=3.4, dur=2.4)

    # latency chart
    p.kpanel(64, 320, 668, 202, "neutral")
    p.text(82, 344, "端到端延迟拆解（ms · 自观测计划到达至回执）", size=14.2, fill=ink, weight=800)
    p.text(716, 344, "合计 272.3 / 295.4 ms", size=12.8, fill=amb, weight=800, anchor="end")
    stages = [("当前帧排队", 7.4, 15.3), ("四路解码与缩放", 23.9, 27.5), ("车速积分 + 平面投影", 3.7, 3.9),
              ("窗口构造 + 编解码 + 网络", 228.4, 251.2), ("自车合成 + JPEG", 2.0, 2.2),
              ("传输 + 浏览器绘制 + 回执", 6.0, 8.9)]
    for i, (lab, p50, p95) in enumerate(stages):
        yy = 374 + i * 25.5
        strong = i == 3
        col = amb if strong else acc
        p.text(82, yy + 4, lab, size=12.2, fill=ink, weight=800 if strong else 600, maxw=190)
        p.rect(280, yy - 7, 250, 14, "#e3e8de", rx=4)
        p.rect(280, yy - 7, max(1.6, 250 * p95 / 251.2), 14, col, rx=4, opacity=0.28)
        p.rect(280, yy - 7, max(1.4, 250 * p50 / 251.2), 14, col, rx=4, opacity=0.92)
        p.text(714, yy + 4, f"{p50:g} / {p95:g}", size=12.4, fill=ink if strong else mut, weight=800 if strong else 600, anchor="end")
    # training comparison
    p.kpanel(752, 320, 464, 202, "neutral")
    p.text(770, 344, "训练对照：配对潜变量 MSE（越低越好）", size=14.2, fill=ink, weight=800)
    p.kpanel(770, 356, 430, 64, "diag")
    p.text(784, 376, "首版 · 生成历史回灌最近三潜帧（弃用）", size=12.8, fill=p.kinds["diag"]["title"], weight=800)
    p.text(784, 395, "配对潜变量 MSE  0.3606 → 0.1596", size=12.0, fill=p.kinds["diag"]["body"], weight=600)
    p.text(784, 412, "配对当前画面 MAE  36.19 → 24.76；仍有严重色块。", size=11.8, fill=p.kinds["diag"]["body"], weight=500)
    p.kpanel(770, 430, 430, 68, "process")
    p.text(784, 450, "still · 固定噪声历史 + 投影单帧独立编码（采用）", size=12.8, fill=ink, weight=800)
    p.text(784, 469, "配对潜变量 MSE  0.2383 → 0.1602；当前 MAE  23.38 → 22.66。", size=11.9, fill=ink, weight=600)
    p.text(784, 487, "常规 MSE 0.3581 → 0.2800；常规 MAE 26.12 → 25.77。", size=11.6, fill=mut, weight=500)
    p.text(770, 513, "训练 118.7 s → 58.7 s（still）；峰值 2,622 MiB；微调贡献较小。", size=11.6, fill=mut, weight=500, maxw=430)
    return p


register(
    "V15", file="V15.svg", badge="V15",
    kicker="DRIVERENDER ATLAS　·　15 / 21　·　全链路对齐作者",
    title="V15　全链路对齐作者：全条件两步、黑车提示、完整 Wan 与六路跟车",
    subtitle="原始 1.3b_2step + 作者固定提示 + 完整条件与 Wan VAE + 作者 follow 机位 · 日本六路 Pi3X / 雷达校正 / 三维框动态分离 / 自车网格 · 不训练新权重",
    phase="V15–V21 · 对齐与跟车",
    desc="浅色纸面风格的 V15 全链路架构图：左侧上排从六路相机与标定、Pi3X 加雷达局部校正、三维有向框动静态分离与自车网格，到作者的 follow 跟车机位（后 7.6 米、高 6.1 米、俯角 27 度、焦距 488、主点 416,240、832×480）；中排是作者完整条件的四流 H/Z/G/R、原始 1.3b_2step 与固定黑车提示、作者 Euler 两步 1 到 5/6 到 0、完整 Wan 变分编解码；下排说明窗口为 5 潜帧、首窗 17 帧、续窗 20 帧与末 3 生成潜帧回灌，另有可选 --refs 分支。右侧表对比同一旧六路投影、只改生成路径的三行：旧空提示两步 LPIPS 0.2513/MAE 23.94/7.43 FPS，V15 固定提示两步 0.2405/23.39/6.72，固定提示强行一步 0.2432/28.89/9.82；并列出新六路几何平均 0.2413、PandaSet 001 29 帧逐通道最大差 0、原生 832×480 随车 37 帧 69.75 秒约 0.53 FPS。",
    metrics=[
        ("权重 / 提示 / 采样", "1.3b_2step · 黑车提示 · 两步"),
        ("PandaSet 001 对拍", "29 帧逐通道最大差 0"),
        ("旧投影 LPIPS ↓（空→固定提示）", "0.2513 → 0.2405"),
        ("832×480 原生跟车（预投影）", "69.75 s / 37 帧 ≈ 0.53 FPS"),
    ],
    reading="核心改动贯穿①–⑥：从 V12 的‘作者组件 + 本地胶水’走到完整作者路径——原版权重、固定提示、全条件、完整 Wan、作者 Euler 两步、作者 follow 机位与六路重建。",
    boundary="V15 没有训练新权重；日本六路改用新投影，与旧几何分数分开统计；PandaSet 逐像素一致只证明接口；0.53 FPS 是预投影回放、未计重建与写盘；可选 --refs 加首尾源图另列，不是默认。",
    sources="docs/versions/V15.md · reports/src/history.md · docs/versions/V16.md",
    core="作者全条件两步 + 固定黑车提示 + 完整 Wan + follow 六路重建",
)


def build_v15() -> Plate:
    p = Plate(META["V15"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # band A
    p.card(64, 172, 168, 110, "六路相机 + 标定", "按曝光取姿态\n前 + 后 + 后视 + B 柱\n畸变 / 时间先核对", kind="input",
           title_size=14.8, body_size=12.3)
    p.card(248, 172, 196, 110, "Pi3X + 雷达校正", "带相机先验预测深度与置信度；官方局部逆深度校正得到静态点云。", kind="process",
           title_size=14.8, body_size=12.2)
    p.card(460, 172, 184, 110, "三维框动静态 + 自车", "三维有向框剔除可动物体；历史只补静态；sedan 自车网格入条件。", kind="process",
           title_size=14.8, body_size=12.2)
    p.card(660, 172, 176, 110, "作者 follow 机位", "后 7.6 m · 高 6.1 m\n俯角 27° · f 488 px\n主点 416,240 · 832×480", kind="core",
           title_size=14.8, body_size=12.2)
    for x1, x2 in [(232, 246), (444, 458), (644, 658)]:
        p.arrow([(x1, 228), (x2, 228)], sw=1.9, flow=True, dur=2.4)
    p.arrow([(748, 282), (748, 292)], sw=1.8, flow=True, dur=2.0)
    # band B
    p.card(64, 294, 240, 118, "H / Z / G / R 四流", "H 3 历史 · Z 5 噪声\nG 5 投影 + 掩码 · R 可选参考（默认关）\n首窗 0/4/8/12/16；续窗 3/7/11/15/19", kind="model",
           kicker="作者完整条件", title_size=15.4, body_size=12.1)
    p.arrow([(304, 352), (322, 352)], sw=1.9, flow=True, dur=2.4)
    p.card(324, 294, 192, 118, "原始 DiT · 1.3B", "UMT5 512 黑车提示；历史相机项置零；目标与点云共用射线；951 张量。", kind="process",
           kicker="固定黑车提示", title_size=15.0, body_size=12.1)
    p.arrow([(516, 352), (534, 352)], sw=1.9, flow=True, dur=2.4)
    p.card(536, 294, 138, 118, "Euler 两步", "1 → 5/6 → 0\n每窗重设 CPU 种子\n补尾帧 / 只解有效组", kind="core",
           kicker="作者时间表", title_size=14.8, body_size=11.9, pad=11)
    p.arrow([(674, 352), (692, 352)], sw=1.9, flow=True, dur=2.4)
    p.card(694, 294, 142, 118, "Wan 编解码", "完整变分编解码\n编码 / 解码缓存独立\n输出 10 fps 回放", kind="process",
           title_size=14.6, body_size=11.9, pad=11)
    # band C
    p.card(64, 422, 430, 100, "窗口 / 缓存 / 回传", "首窗 17 帧 = 1 + 4×4；续窗 20 帧 = 5×4；\n末 3 个生成潜帧回灌下窗 H；编码 / 解码缓存独立。", kind="process",
           title_size=14.4, body_size=12.4)
    p.card(510, 422, 326, 100, "可选 --refs 分支", "每窗加首尾源图 + 射线；不读留出实拍；\n是 V16 教师候选，不是 V15 默认。", kind="neutral",
           title_size=14.4, body_size=12.4)
    p.beacon(806, 186, amb, r=3.4, dur=2.4)
    # right panel
    p.kpanel(856, 160, 360, 364, "neutral")
    p.text(874, 183, "只改生成路径 · 同一旧六路投影（320×192）", size=13.4, fill=ink, weight=800, maxw=326)
    p.text(874, 208, "方法", size=11.6, fill=mut, weight=700)
    p.text(1082, 208, "LPIPS↓", size=11.6, fill=mut, weight=700, anchor="end")
    p.text(1140, 208, "MAE↓", size=11.6, fill=mut, weight=700, anchor="end")
    p.text(1200, 208, "FPS", size=11.6, fill=mut, weight=700, anchor="end")
    p.line(874, 216, 1200, 216, t["line"], 1.0)
    for i, (lab, a, b, c, hi) in enumerate([("旧空提示两步", "0.2513", "23.94", "7.43", False),
                                              ("V15 固定提示两步", "0.2405", "23.39", "6.72", True),
                                              ("固定提示强行一步", "0.2432", "28.89", "9.82", False)]):
        yy = 240 + i * 23
        if hi:
            p.rect(866, yy - 17, 340, 24, "#e8f4ee", rx=6)
        p.text(874, yy, lab, size=12.1, fill=ink, weight=800 if hi else 600)
        p.text(1082, yy, a, size=12.4, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1140, yy, b, size=12.4, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1200, yy, c, size=12.4, fill=ink, weight=800 if hi else 600, anchor="end")
    p.text(874, 314, "强行一步 → 两步：MAE 28.89 → 23.39（−19.0%）。", size=12.0, fill=acc, weight=700, maxw=326)
    p.text(874, 333, "但涩谷夜间 LPIPS 由 0.1987 变为 0.2250，方向相反。", size=11.6, fill=mut, weight=500, maxw=326)
    p.kpanel(870, 346, 332, 88, "neutral")
    p.text(884, 366, "新六路几何（另测）", size=13.2, fill=ink, weight=800)
    p.text(884, 385, "固定提示两步 LPIPS 均值 0.2413（旧几何 0.2405）；", size=11.5, fill=mut, weight=500, maxw=306)
    p.text(884, 402, "台场 / 品川新几何略好、涩谷较差；本轮未训练权重。", size=11.5, fill=mut, weight=500, maxw=306)
    p.text(884, 420, "原生 832×480 37 帧 69.75 s ≈ 0.53 FPS。", size=11.5, fill=ink, weight=600, maxw=306)
    p.kpanel(870, 446, 332, 78, "diag")
    p.text(884, 466, "接口对拍 / 回放证据", size=12.8, fill=p.kinds["diag"]["title"], weight=800)
    p.text(884, 485, "PandaSet 001：29 帧逐通道最大差 0（只证明接口）。", size=11.3, fill=p.kinds["diag"]["body"], weight=500, maxw=304)
    p.text(884, 501, "六段 320×192 共 222 帧数值回放最大差 0。", size=11.3, fill=p.kinds["diag"]["body"], weight=500, maxw=304)
    p.text(884, 516, "0.53 FPS 为预投影回放，未计重建与写盘。", size=11.3, fill=p.kinds["diag"]["body"], weight=500, maxw=304)
    p.sequencer([(64, 172, 168, 110), (248, 172, 196, 110), (460, 172, 184, 110), (660, 172, 176, 110),
                 (64, 294, 240, 118), (324, 294, 192, 118), (536, 294, 138, 118), (694, 294, 142, 118)],
                color=amb, start=0.25, step=0.7, seqdur=9.0)
    return p


register(
    "V16", file="V16.svg", badge="V16",
    kicker="DRIVERENDER ATLAS　·　16 / 21　·　短窗学生与 DMD 对照",
    title="V16　因果短窗学生：配 V15 教师，仅终点 vs 再加 DMD",
    subtitle="14 段 / 60 窗 / 300 潜帧（11 场景）· 学生只读 ≤t 前缀 · 末层 LoRA + 读出 266,304 参数 · 教师 1.3B 两步 + 完整 Wan + 黑车提示 + 每窗首尾源参考",
    phase="V15–V21 · 对齐与跟车",
    desc="浅色纸面风格的 V16 训练与回放架构图：上部左侧说明 V15 离线两步教师（1.3B 两步、完整 Wan、黑车提示、每窗首尾源参考）配给因果短窗学生（只编码 t 投影，读 t−4 与 t 的参考，位姿不晚于 t，固定噪声历史，Tiny 流式解码缓存）；两条损失分别是仅终点 MSE，以及把 5 张学生输出并一窗、在 σ=5/6 加噪、经作者 1.3B 与 98,368 参数辅助线性头、按两终点差归一化的 0.25 倍 DMD 代理。上部右侧表列日本前摄 LPIPS、像素 MAE、实拍车辆框匹配：V15 教师 0.2030/22.12/43/72，V14 同噪声 0.2699/27.18/27/72，V16 仅终点 0.2474/24.97/34/72，V16 加 DMD 0.2427/25.22/37/72；并注明 nuScenes 跟车对教师误差未改善。底部四路 62 秒回放说明每 4 次观测才产出一个当前画面，列出保序首测、复测与过期跳过三组结果，最长间隔 8.20 秒，长停顿未根治。",
    metrics=[
        ("短窗学生可训练参数", "266,304 · 末层 LoRA + 读出"),
        ("日本前摄 LPIPS ↓（V14→终点→+DMD）", "0.2699 → 0.2474 → 0.2427"),
        ("日本前摄 像素 MAE ↓", "仅终点 24.97 → +DMD 25.22（变差）"),
        ("四路回放 · 过期跳过", "110/151 · P95 474 ms · 最长 8.20 s"),
    ],
    reading="核心改动在④–⑥：把 V15 离线两步教师配给因果短窗学生（只读 t 与过去），再对比仅终点与额外 0.25×DMD 代理梯度；DMD 只改训练，部署仍一步、不加载辅助头。",
    boundary="日本开发行程 15367 / 1341 / 2144 参与训练，留出 3525 / 18277 只有前摄实拍；DMD 是单噪声、单窗、公开两步代理；跟车无真值；三次回放非并发，长停顿未根治。",
    sources="docs/versions/V16.md · reports/src/history.md · docs/versions/V17-V18.md",
    core="V15 教师配对的因果短窗学生 + 仅终点 vs 加 DMD",
)


def build_v16() -> Plate:
    p = Plate(META["V16"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # top-left training
    p.kpanel(64, 160, 594, 190, "neutral")
    p.text(80, 181, "训练：V15 教师配对 · 学生只读 ≤ t 前缀", size=14.6, fill=ink, weight=800)
    p.card(80, 192, 256, 70, "V15 两步教师（离线）", "1.3B 两步 + 完整 Wan + 黑车提示 + 每窗首尾源参考", kind="process",
           title_size=14.2, body_size=11.8, pad=9)
    p.card(352, 192, 286, 70, "因果短窗学生（部署同构）", "只编码 t 投影；refs t−4 / t；poses ≤t；固定噪声历史；Tiny 流式解码缓存", kind="model",
           title_size=14.2, body_size=11.8, pad=9)
    p.arrow([(208, 262), (208, 268)], sw=1.6, flow=True, dur=1.8)
    p.arrow([(495, 262), (495, 268)], sw=1.6, flow=True, dur=1.8)
    p.card(80, 270, 256, 72, "A · 仅终点（工程对照）", "MSE(z, 教师两步终点)；与 DMD 组共用起始权重、特征、120 次更新。", kind="process",
           title_size=13.8, body_size=11.8, pad=9)
    p.card(352, 270, 286, 72, "B · 再加 DMD（0.25×）", "5 张学生输出并一窗 → σ=5/6 加噪 → 教师 + 辅助线性头 → 两终点差归一化。", kind="train",
           title_size=13.8, body_size=11.8, pad=9)
    p.beacon(638, 174, amb, r=3.2, dur=2.4)

    # top-right comparison table
    p.kpanel(670, 160, 546, 190, "neutral")
    p.text(688, 181, "对照：日本前摄实拍 + nuScenes 跟车教师一致性", size=14.6, fill=ink, weight=800)
    p.text(688, 204, "方法", size=11.6, fill=mut, weight=700)
    p.text(936, 204, "LPIPS↓", size=11.6, fill=mut, weight=700, anchor="end")
    p.text(1024, 204, "像素 MAE↓", size=11.6, fill=mut, weight=700, anchor="end")
    p.text(1118, 204, "车框匹配↑", size=11.6, fill=mut, weight=700, anchor="end")
    p.text(1198, 204, "换种子↓", size=11.6, fill=mut, weight=700, anchor="end")
    p.line(688, 212, 1198, 212, t["line"], 1.0)
    rows = [("V15 教师（离线）", "0.2030", "22.12", "43/72", "—"), ("V14 同噪声", "0.2699", "27.18", "27/72", "0.2712"),
            ("V16 仅终点", "0.2474", "24.97", "34/72", "0.2506"), ("V16 + DMD", "0.2427", "25.22", "37/72", "0.2451")]
    for i, (lab, a, b, c, e) in enumerate(rows):
        yy = 232 + i * 20
        hi = i == 3
        if hi:
            p.rect(680, yy - 15, 526, 21, "#e8f4ee", rx=5)
        p.text(688, yy, lab, size=12.1, fill=ink, weight=800 if hi else 600)
        p.text(936, yy, a, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1024, yy, b, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1116, yy, c, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1198, yy, e, size=12.1, fill=mut if not hi else ink, weight=700 if hi else 600, anchor="end")
    p.text(688, 315, "DMD 只改善日本感知；nuScenes 对教师 LPIPS 0.3534 → 0.3567 未改善。", size=11.8, fill=p.kinds["diag"]["accent"], weight=600, maxw=510)
    p.text(688, 334, "换完整 Wan：日本 0.2427 → 0.2361；nuScenes 0.3567 → 0.3674。", size=11.8, fill=mut, weight=500, maxw=510)

    # bottom replay panel
    p.kpanel(64, 360, 1152, 164, "neutral")
    p.text(80, 381, "部署回放 · 四路 62 秒 · 每 4 次观测触发 1 次当前画面", size=14.6, fill=ink, weight=800)
    p.text(1200, 381, "模型 P95 ≈ 234 ms · 预投影 4.30 张/s → 10 Hz 输入理论上限 ≈ 2.5 Hz", size=11.9, fill=mut, weight=600, anchor="end")
    for i in range(16):
        cx = 90 + i * 22
        cur = i % 4 == 3
        p.circle(cx, 397, 5.6 if cur else 4.0, amb if cur else acc, opacity=0.95 if cur else 0.5)
    p.text(90 + 16 * 22 - 4, 401, "每 4 次观测 → 1 张当前画面（回顾帧不计）", size=11.6, fill=mut, weight=500, maxw=380)
    p.text(1200, 401, "10 Hz × 1/4 = 上限约 2.5 Hz", size=11.6, fill=amb, weight=700, anchor="end")
    p.card(80, 414, 350, 96, "保序首测", "151/151 交付 · 2.08 Hz\n回执 P50 10.70 s · P95 11.73 s", kind="neutral",
           title_size=13.8, body_size=12.1, pad=11)
    p.card(444, 414, 350, 96, "保序复测", "151/151 交付 · 1.84 Hz\n回执 P50 8.64 s · P95 20.58 s", kind="neutral",
           title_size=13.8, body_size=12.1, pad=11)
    p.card(808, 412, 392, 100, "过期跳过（--max-age-ms 200）", "110/151 交付 · 1.77 Hz\nP50 302 ms · P95 474 ms\n最长间隔 8.20 s；队列峰值 11.57 s", kind="diag",
           title_size=13.8, body_size=11.9, pad=10)
    p.sequencer([(80, 192, 256, 70), (352, 192, 286, 70), (352, 270, 286, 72), (808, 412, 392, 100), (670, 160, 546, 190)],
                color=amb, start=0.25, step=0.8, seqdur=8.4)
    return p


# ===========================================================================
# V17 – V19
# ===========================================================================
register(
    "V17", file="V17.svg", badge="V17",
    kicker="DRIVERENDER ATLAS　·　17 / 21　·　最新输入调度与浏览器计时",
    title="V17　最新输入优先：覆盖式等待槽、独立几何预览与浏览器计时",
    subtitle="V16 仅终点学生 · 未新增训练 · 单个 GPU 生成线程 + 仅一个可覆盖等待槽 · 62 s 四路 601 个观测 · 生成刷新与预览刷新分开计数",
    phase="V15–V21 · 对齐与跟车",
    desc="浅色纸面风格的 V17 在线调度架构图：左上以观测 t 经四路解码、车速积分与平面投影进入仅一个可覆盖的最新输入等待槽，再由单个 GPU 生成线程每次取最新一份，旧请求未开始即被替换，输出只取最新解码帧。右上三个大字对比同一段 62 秒的两种时钟：latest 新图 2.66 张每秒（170 张，431 次被替换，回执 P95 1.37 秒），几何预览显示 9.65 Hz、601 次绘制但其中神经生成只有 2.04 张每秒；补洞预览 9.59 Hz 时模型仅 2.38 次每秒。左下是浏览器计时口径：从计划观测到达经等待槽、GPU 生成到两次 requestAnimationFrame 回执；latest 分段编码 17.4/19.6 ms、去噪 214.9/1,219.1 ms、解码 10.4/12.0 ms，回执 P50 368.5 ms、P95 1,372.8 ms、最大 2,113.4 ms，长尾在去噪。右下表列 latest、preview、filled 三种模式的生成张数、生成每秒、显示每秒与显示 P50/P95。",
    metrics=[
        ("最新输入模式", "2.66 张新图/s · 170 张 · 431 次被替换"),
        ("回执 P50 / P95 / 最大", "368.5 / 1,372.8 / 2,113.4 ms"),
        ("几何预览模式", "显示 9.65 Hz · 生成仅 2.04 张/s"),
        ("去噪长尾（latest）", "去噪 P95 1,219 ms · 最大 1,980 ms"),
    ],
    reading="核心改动在⑤调度与显示：新观测先解码、车速积分和平面投影；GPU 忙碌时等待槽只留最新一份，旧任务作废；几何预览独立高频绘制，但只有神经生成才算新图。",
    boundary="同一段 62 s、601 观测的四路录像；不含曝光、索引、冷启动与屏幕扫描；输入最长断档约 1.19 s；最新策略跳过未开始任务，不消除 GPU 长尾；预览不是扩散生成。",
    sources="docs/versions/V17-V18.md · benchmarks/v17.json · reports/src/history.md",
    core="单槽最新输入调度 + 独立几何预览 + 分段计时",
)


def build_v17() -> Plate:
    p = Plate(META["V17"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # top-left: scheduler
    p.kpanel(64, 160, 600, 200, "neutral")
    p.text(80, 182, "最新输入：GPU 还没开始，旧任务就被新观测替换", size=14.4, fill=ink, weight=800)
    p.card(80, 194, 128, 50, "观测 t", "四路原始帧", kind="input", title_size=13.4, body_size=11.4, pad=8, shadow=False)
    p.arrow([(208, 219), (230, 219)], sw=1.7, flow=True, dur=2.2)
    p.card(232, 194, 188, 50, "四路解码 + 投影", "车速积分 · 平面投影", kind="process", title_size=13.2, body_size=11.4, pad=8, shadow=False)
    p.arrow([(420, 219), (442, 219)], sw=1.7, flow=True, dur=2.2)
    p.card(444, 194, 204, 50, "等待槽 · 仅存最新一份", "可覆盖；旧请求未开始即作废", kind="core", title_size=13.4, body_size=11.4, pad=8, shadow=False)
    p.arrow([(546, 244), (546, 268)], sw=1.8, flow=True, dur=2.0)
    p.card(444, 270, 204, 50, "单个 GPU 生成线程", "编码 → 去噪 → 解码；串行", kind="model", title_size=13.4, body_size=11.4, pad=8, shadow=False)
    p.arrow([(444, 295), (422, 295)], sw=1.8, flow=True, dur=2.0)
    p.card(232, 270, 188, 50, "只取最新解码帧", "当前观测 → 画布 / 回执", kind="output", title_size=13.2, body_size=11.4, pad=8, shadow=False)
    p.arrow([(326, 270), (326, 246)], sw=1.5, flow=False, dashed=True, color=mut, end=True)
    p.text(80, 342, "触发频率随负载；每次用当前 + 前 4/8/12 个观测索引；历史固定为噪声，流式解码间隔不均。", size=11.4, fill=mut, weight=500, maxw=560)
    p.beacon(648, 180, amb, r=3.3, dur=2.4)

    # top-right: two clocks
    p.kpanel(684, 160, 532, 200, "neutral")
    p.text(700, 182, "两种刷新，别混为一个数（同一段 62 s 回放）", size=14.4, fill=ink, weight=800)
    stats = [(700, 158, "2.66 张/s", "latest 新图 · 170 张", acc), (872, 158, "9.65 Hz", "预览显示 · 601 次绘制", p.kinds["train"]["accent"]),
             (1044, 156, "2.04 张/s", "预览内神经生成", amb)]
    for x, w, big, lab, col in stats:
        p.kpanel(x, 194, w, 68, "neutral", sw=1.0)
        p.text(x + 12, 227, big, size=21.5, fill=col, weight=800)
        p.text(x + 12, 248, lab, size=11.5, fill=mut, weight=600, maxw=w - 20)
    p.text(700, 284, "latest：170 / 601 张，431 被替换；回执 P50 368.5 / P95 1,372.8 ms。", size=11.6, fill=ink, weight=500, maxw=500)
    p.text(700, 303, "preview：显示 601 次、生成 127 张（2.04/s）；显示 P95 78.7 ms。", size=11.6, fill=mut, weight=500, maxw=500)
    p.text(700, 322, "filled：显示 9.59 Hz、生成 149 张（2.38/s）；367 次显示用了生成信息。", size=11.6, fill=mut, weight=500, maxw=500)
    p.text(700, 342, "→ 高刷新率可以是几何预览；只有经过扩散的帧才计入新生成图。", size=11.8, fill=amb, weight=700, maxw=500)

    # bottom-left: timing scope
    p.kpanel(64, 374, 600, 150, "neutral")
    p.text(80, 396, "浏览器计时口径：从计划观测到达 → 两次 rAF 回执", size=14.0, fill=ink, weight=800)
    phases = [(82, 118, "① 计划到达"), (216, 118, "② 等待槽 / 排队"), (350, 192, "③ GPU 生成：编码 + 去噪 + 解码"), (558, 88, "④ 回执")]
    for x, w, lab in phases:
        p.kpanel(x, 408, w, 30, "process" if x != 350 else "core", sw=1.1, rx=8)
        p.text(x + w / 2, 428, lab, size=11.8 if x != 350 else 11.9, fill=ink if x != 350 else p.kinds["core"]["title"], weight=700, anchor="middle")
    p.text(80, 461, "latest 分段（P50 / P95，ms）：编码 17.4 / 19.6 · 去噪 214.9 / 1,219.1 · 解码 10.4 / 12.0", size=11.8, fill=ink, weight=500, maxw=566)
    p.text(80, 481, "回执 P50 368.5 → P95 1,372.8 → 最大 2,113.4 ms；长尾在去噪阶段（P95 1.22 s、最大 1.98 s）。", size=11.8, fill=p.kinds["diag"]["accent"], weight=600, maxw=566)
    p.text(80, 503, "轮次跨度 62 s → 63.88 s；被替换的观测没有结果，不能算成丢帧率或显示刷新。", size=11.8, fill=mut, weight=500, maxw=566)

    # bottom-right: mode table
    p.kpanel(684, 374, 532, 150, "neutral")
    p.text(700, 396, "同段 62 s · 601 个观测（benchmarks/v17.json）", size=13.8, fill=ink, weight=800)
    p.text(700, 419, "模式", size=11.5, fill=mut, weight=700)
    p.text(820, 419, "生成张", size=11.5, fill=mut, weight=700, anchor="end")
    p.text(892, 419, "生成/s", size=11.5, fill=mut, weight=700, anchor="end")
    p.text(964, 419, "显示/s", size=11.5, fill=mut, weight=700, anchor="end")
    p.text(1200, 419, "显示 P50 / P95 (ms)", size=11.5, fill=mut, weight=700, anchor="end")
    p.line(700, 426, 1200, 426, t["line"], 1.0)
    for i, (lab, a, b, c, dd) in enumerate([("latest", "170", "2.66", "2.66", "368.5 / 1,372.8"), ("preview", "127", "2.04", "9.65", "66.9 / 78.7"), ("filled", "149", "2.38", "9.59", "73.2 / 85.8")]):
        yy = 447 + i * 21
        p.text(700, yy, lab, size=12.2, fill=ink if i == 0 else mut, weight=800 if i == 0 else 600)
        p.text(820, yy, a, size=12.2, fill=ink, weight=600, anchor="end")
        p.text(892, yy, b, size=12.2, fill=ink, weight=600, anchor="end")
        p.text(964, yy, c, size=12.2, fill=ink, weight=600, anchor="end")
        p.text(1200, yy, dd, size=12.2, fill=ink, weight=600, anchor="end")
    p.text(700, 512, "画布很密，但只有 170 / 127 / 149 张经过扩散，才算「新图」。", size=11.7, fill=amb, weight=700, maxw=500)
    p.sequencer([(444, 196, 204, 46), (444, 274, 204, 46), (700, 194, 158, 68), (872, 194, 158, 68), (1044, 194, 156, 68)],
                color=amb, start=0.25, step=0.85, seqdur=8.4)
    return p


register(
    "V18", file="V18.svg", badge="V18",
    kicker="DRIVERENDER ATLAS　·　18 / 21　·　双解码、投影融合与车辆交接",
    title="V18　同一潜帧解码两次，再把可见投影融回去；另查跨镜头车辆交接",
    subtitle="V17 latest/hybrid 调度 · 带缓存 Tiny 流式解码给色度，清缓存独立解码补亮度高频 · 融合当前有效投影 · 身份关联仅作独立验收，不进入生成条件",
    phase="V15–V21 · 对齐与跟车",
    desc="浅色纸面风格的 V18 架构图：左上是同一潜帧只做一次扩散后并行两路解码——A 路带缓存做流式 Tiny 解码，保留时间一致的色度与底色；B 路清缓存独立解码，更锐，提供亮度高频；合并时取两次解码的亮度高频差，裁至正负 48、乘 0.62 加回流式底图，再按当前有效投影的局部可见密度融合，权重最多 48% 并在动态边界减弱。右侧列出 hybrid 模式 2.61 张新图每秒、163/601、回执 P95 1.32 秒，日本前摄 LPIPS 0.2474→0.1794（含投影贡献），跟车对教师 LPIPS 0.3534→0.3175（仅双解码）。底部是独立的跨镜头车辆交接实验：六路 2 Hz 关键帧、检测框内雷达表面点三维中位数、间距小于 1.45 米合并、恒速外推与一对一最小代价，普通阈值 3.4 米、严格 1.8 米；宽松组保持 192/283 错连 147/1271，严格组 177/283、77/1084。",
    metrics=[
        ("双解码 + 投影融合 · 四路", "2.61 张新图/s · 回执 P95 1.32 s"),
        ("日本前摄 LPIPS ↓", "0.2474 → 0.1794（含投影融合贡献）"),
        ("跟车对教师 LPIPS ↓", "0.3534 → 0.3175（仅双解码，无投影）"),
        ("跨镜头交接 · 严格阈值", "保持 177/283 · 错连 77/1084"),
    ],
    reading="核心改动在⑥解码后处理与合成：同一潜帧只扩散一次，带缓存解码给色度、独立解码补亮度高频；再把当前有效投影按密度有限混回画面；身份关联并行研究但不进生成。",
    boundary="双解码融合提高感知但日本额外检测框 8→18；等权混合另有利弊；身份关联只用标注评分、不进生成；品川白车在投影稀疏时仍消失；四路用平面投影，未测六路 Pi3X 端到端。",
    sources="docs/versions/V17-V18.md · reports/src/update18.py · docs/versions/V19.md",
    core="同一潜帧双解码（色度 + 亮度高频）+ 可见投影融合",
)


def build_v18() -> Plate:
    p = Plate(META["V18"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # top-left dual decode panel
    p.kpanel(64, 160, 780, 222, "neutral")
    p.text(80, 182, "双解码 + 投影融合（同一潜帧只扩散一次）", size=14.8, fill=ink, weight=800)
    p.card(80, 198, 118, 160, "潜帧 z", "一次 DiT 前向\n一步生成\n不增加扩散调用", kind="core", title_size=15.0, body_size=12.2, pad=11)
    p.card(218, 196, 236, 74, "流式 Tiny 解码 A", "带缓存 · 保留时间状态 → 色度 / 底色", kind="model", kicker="分支 A · 时序一致", title_size=14.4, body_size=11.7, pad=10)
    p.card(218, 282, 236, 76, "独立解码 B", "清缓存 · 更锐 → 提供亮度高频细节", kind="process", kicker="分支 B · 亮度高频", title_size=14.4, body_size=11.7, pad=10)
    p.arrow([(198, 256), (208, 256), (208, 233), (216, 233)], sw=1.7, flow=True, dur=2.2)
    p.arrow([(198, 280), (208, 280), (208, 320), (216, 320)], sw=1.7, flow=True, dur=2.2)
    p.card(474, 196, 166, 162, "ΔY 限幅回加", "ΔY = 两次解码的亮度高频差，裁至 ±48，乘 0.62 后加回 A；保留 A 的色度，得到融合底图。", kind="core", kicker="补偿亮度细节", title_size=14.8, body_size=12.0, pad=11)
    p.card(656, 196, 172, 162, "按可见密度融合投影", "当前可见投影 RGB 作为第二输入：局部可见密度越高权重越大，最多 48%；动态边界减弱，无投影时不加。", kind="process", kicker="只接受当前有效投影", title_size=14.8, body_size=12.0, pad=11)
    p.arrow([(454, 233), (472, 233)], sw=1.7, flow=True, dur=2.2)
    p.arrow([(454, 320), (466, 320), (466, 300), (472, 300)], sw=1.7, flow=True, dur=2.2)
    p.arrow([(640, 278), (654, 278)], sw=1.8, flow=True, dur=2.2)
    p.text(80, 376, "成本：只多一次解码；单解码试验可省约 11.17 ms，但七组 LPIPS 均变差；双解码融合的日本额外检测框从 8 增至 18。", size=11.7, fill=mut, weight=500, maxw=748)
    p.beacon(748, 178, amb, r=3.4, dur=2.4)

    # top-right results panel
    p.kpanel(856, 160, 360, 222, "neutral")
    p.text(874, 182, "同段四路（V17 hybrid）与离线评估", size=14.2, fill=ink, weight=800)
    p.text(874, 225, "2.61", size=27, fill=acc, weight=800)
    p.text(944, 224, "张新图/s", size=14.0, fill=ink, weight=700)
    p.text(874, 248, "163 / 601 交付 · 438 被替换 · 回执 P95 1.32 s", size=11.7, fill=mut, weight=500, maxw=330)
    p.line(874, 260, 1198, 260, t["line"], 1.0)
    p.text(874, 282, "日本前摄 LPIPS  0.2474 → 0.1794", size=12.3, fill=ink, weight=700)
    p.text(874, 300, "含当前投影融合的直接贡献。", size=11.5, fill=mut, weight=500)
    p.text(874, 322, "跟车对教师 LPIPS  0.3534 → 0.3175", size=12.3, fill=ink, weight=700)
    p.text(874, 340, "仅双解码，不额外叠加原始投影；无实拍真值。", size=11.5, fill=mut, weight=500)
    p.text(874, 362, "等权混合：日本检测更稳，但跟车感知更差；", size=11.7, fill=amb, weight=600)
    p.text(874, 377, "品川白车在投影稀疏时仍被画成路面。", size=11.7, fill=p.kinds["diag"]["accent"], weight=600)

    # bottom handoff strip
    p.kpanel(64, 394, 1152, 130, "train")
    p.text(82, 416, "跨镜头车辆交接 · 独立验收实验（身份只用于评分，不进入生成条件）", size=14.2, fill=p.kinds["train"]["title"], weight=800)
    boxes = [
        ("六路 2 Hz 关键帧", "3 场景 · 122 时刻 · 732 图"),
        ("检测 + 掩码内雷达点", "表面点三维中位数 = 位置"),
        ("跨相机合并", "表面中心相距 < 1.45 m 视为同车"),
        ("恒速外推 + 一对一匹配", "普通阈值 3.4 m；严格 1.8 m + 次优 ≥0.45 m"),
        ("验收结果（3 场景）", "宽松 192/283 · 错连 147/1271\n严格 177/283 · 77/1084"),
    ]
    xs = [80, 304, 528, 752, 980]
    ws = [208, 208, 208, 212, 216]
    for i, ((title, body), x, w) in enumerate(zip(boxes, xs, ws)):
        p.kpanel(x, 426, w, 70, "process" if i < 4 else "train", sw=1.1, rx=10)
        p.text(x + 11, 448, title, size=12.4, fill=ink, weight=800, maxw=w - 18)
        bl = wrap_text(body, w - 22, 11.3, 500)
        if len(bl) > 2:
            raise LayoutError(f"[V18.svg] handoff 框 {i} 文案超过 2 行: {bl}")
        for j, ln in enumerate(bl):
            p.text(x + 11, 464 + j * 15.5, ln, size=11.3, fill=mut if i < 4 else p.kinds["train"]["body"], weight=500, check=False)
        if i < 4:
            p.arrow([(x + w + 1, 461), (xs[i + 1] - 3, 461)], sw=1.4, flow=False, color=acc)
    p.text(82, 516, "标注身份只参与验收；断一帧即终止，不凭历史在空白处继续画车；遮挡恢复与残影消失未验证。", size=11.4, fill=p.kinds["train"]["body"], weight=500, maxw=1110)
    p.sequencer([(218, 196, 236, 74), (218, 282, 236, 76), (474, 196, 166, 162), (656, 196, 172, 162)], color=amb, start=0.25, step=0.85, seqdur=8.2)
    return p


register(
    "V19", file="V19.svg", badge="V19",
    kicker="DRIVERENDER ATLAS　·　19 / 21　·　PSR 首轮与停顿复测",
    title="V19　把‘能不能一步’与‘为什么停顿’拆开量",
    subtitle="官方 1.3B 两步 / 完整 Wan / 黑车提示同尺寸对照 · PSR 只做最后一级 2→1 · 可见度加权融合 · 跨相机关联 · 固定布局缓存与分段计时",
    phase="V15–V21 · 对齐与跟车",
    desc="浅色纸面风格的 V19 双栏实验图：左栏是 PSR 首轮，只做最后一级 2 到 1。使用与官方两步相同的相机、投影、参考、文本与噪声，前 17 帧实拍历史预热解码器；取第一步官方输出层输入，用岭回归拟合两次更新总速度与第一次预测之差，得到输出层增量。两条留出路线各 20 帧：白天 MAE 21.61 到 19.02（两步 18.42），夜间 12.70 到 11.80（两步 12.70）；只保存输出层增量，不是完整模型，不可装入现有因果学生。右栏是停顿复测：沿用 V18 双解码融合与固定布局的 RoPE 和稀疏索引缓存，按提交、同步、去噪、解码分段计时；601 个观测交付 211 张新图（390 被替换），3.37 张每秒，回执 P95 从 1,318 降到 423 毫秒，最大去噪 245 毫秒，0 次超过 1 秒；最长显示间隔 1.283 秒对应输入索引 29 到 30 的 1.194 秒录制断档。底部两张卡分别记录可见度加权融合与跨摄像头关联的收益与代价。",
    metrics=[
        ("PSR 首轮 · 白天留出 MAE ↓", "21.61 → 19.02（两步 18.42）"),
        ("PSR 首轮 · 夜间留出 MAE ↓", "12.70 → 11.80（两步 12.70）"),
        ("在线复测 · 新图/秒", "2.61 → 3.37（211 / 601 张交付）"),
        ("回执 P95 / 最大去噪", "1,318 → 423 ms · 245 ms（0 次 >1 s）"),
    ],
    reading="核心改动分两处：PSR 只拟合官方两步最后一级的速度残差；在线缓存固定布局 RoPE 与稀疏索引后，按提交 / 同步 / 去噪分段重测 V18 双解码。",
    boundary="PSR 用真实前 17 帧历史、只评最后一级冻结特征，未训完整网络、未测部署；不可与因果学生横比；停顿复测只一次且负载不同，最长间隙来自 1.194 s 输入断档；默认仍双解码。",
    sources="docs/versions/V19.md · benchmarks/live19.json · reports/src/history.md",
    core="PSR 输出层首轮（2→1）+ 在线分段计时与固定布局缓存",
)


def build_v19() -> Plate:
    p = Plate(META["V19"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # left: PSR first round
    p.kpanel(64, 160, 572, 238, "neutral")
    p.text(80, 182, "PSR 首轮 · 只在最后一级做 2 → 1（不使用 DMD）", size=14.2, fill=ink, weight=800)
    p.card(80, 192, 252, 68, "输入条件（与官方两步共享）", "同相机 / 投影 / 参考 / 文本 / 噪声；\n前 17 帧实拍历史预热；2 条留出路线各 20 帧。", kind="process",
           title_size=13.4, body_size=11.3, pad=8)
    p.card(346, 192, 268, 68, "拟合目标：最后一级速度残差", "取第一步官方输出层输入（冻结特征）；\n岭回归拟合：两步总速度 − 第一步预测。", kind="core",
           title_size=13.4, body_size=11.3, pad=8)
    p.arrow([(206, 260), (206, 268)], sw=1.6, flow=True, dur=1.8)
    p.arrow([(480, 260), (480, 268)], sw=1.6, flow=True, dur=1.8)
    p.card(80, 270, 252, 68, "PSR 一步（1 → 0）", "用输出层增量替代第二步；只存末层增量，\n不能单独加载，也不兼容因果学生适配器。", kind="core",
           title_size=13.4, body_size=11.3, pad=8)
    p.card(346, 270, 268, 68, "两步教师（上限参照）", "1 → 5/6 → 0；相同条件与真实历史。\nPSR 只在冻结特征上评测，未训完整网络。", kind="process",
           title_size=13.4, body_size=11.3, pad=8)
    p.text(80, 357, "白天留出：原始一步 21.61 → PSR 19.02（两步 18.42，仍更好）", size=12.2, fill=ink, weight=700, maxw=544)
    p.text(80, 376, "夜间留出：原始一步 12.70 → PSR 11.80（两步 12.70）", size=12.2, fill=ink, weight=700, maxw=544)
    p.text(80, 392, "仅 2 → 1 最后一级、单次拟合；未测独立部署速度，不能与因果学生分数横比。", size=11.2, fill=mut, weight=500, maxw=544)
    p.beacon(600, 178, amb, r=3.2, dur=2.4)

    # right: live retest
    p.kpanel(652, 160, 564, 238, "neutral")
    p.text(670, 182, "停顿复测 · V18 双解码融合 + 固定布局缓存", size=14.2, fill=ink, weight=800)
    phases = [(670, 118, "① 提交"), (796, 132, "② 同步等待"), (936, 130, "③ 去噪"), (1074, 124, "④ 解码 / 融合")]
    for x, w, lab in phases:
        p.kpanel(x, 192, w, 34, "process" if x != 936 else "core", sw=1.1, rx=8)
        p.text(x + w / 2, 214, lab, size=12.1, fill=ink if x != 936 else p.kinds["core"]["title"], weight=700, anchor="middle")
    p.text(670, 244, "缓存：固定布局 RoPE + 稀疏索引（相机射线保持实时）；间隔 >250 ms 重置解码缓存。", size=11.4, fill=mut, weight=500, maxw=528)
    stats = [(670, 160, "3.37 张/s", "211 / 601 交付 · 替换 390", acc), (838, 156, "423 ms", "回执 P95 · 前值 1,318 ms", acc), (1002, 196, "245 ms", "最大去噪 · 0 次 >1 s", amb)]
    for x, w, big, lab, col in stats:
        p.kpanel(x, 254, w, 62, "neutral", sw=1.0)
        p.text(x + 11, 283, big, size=20.5, fill=col, weight=800)
        p.text(x + 11, 303, lab, size=11.1, fill=mut, weight=600, maxw=w - 18)
    p.text(670, 336, "601 个观测：新图 211 张（390 被替换）· 3.37 张/s（上次 2.61）。", size=11.7, fill=ink, weight=500, maxw=528)
    p.text(670, 353, "最长显示间隔 1.283 s ↔ 输入索引 29→30 的 1.194 s 录制断档，不是去噪停顿。", size=11.7, fill=ink, weight=500, maxw=528)
    p.text(670, 370, "缓存前后最大通道差 0；只提交一次复测、两次负载不同，不能断言长尾已根治。", size=11.7, fill=p.kinds["diag"]["accent"], weight=600, maxw=528)
    p.text(670, 388, "同尺寸官方组件 7.62 FPS / 首张 2.40 s（七组 110 时刻）；V18 约 4.14 张当前画面/s。", size=11.0, fill=mut, weight=500, maxw=528)

    # bottom two cards
    p.card(64, 410, 566, 114, "可见度加权融合（可选 --policy gated）", "投影后只调融合权重：空洞保留 35% 高频、静态密集区最多混入 62% 原始投影、动态边界减弱。\n实拍 LPIPS 0.1794→0.1642，边缘 F1 0.7822→0.7995，匹配车框 45→48/72、额外框 18→15；动态区 MAE 28.09→28.34、五组跟车更远 → 只保留为可选。", kind="process",
           title_size=13.8, body_size=11.9, pad=10)
    p.card(644, 410, 572, 114, "跨摄像头关联 · 几何版（身份仍不进生成）", "加入高度差与速度失配回退：交接保持 198/283、错连 84/1149；V18 宽松 192/283、错连 147/1271，严格 177/283、77/1084。外观加权无法同时改善两项；检测与标注匹配只用于评测。", kind="train",
           title_size=13.8, body_size=11.9, pad=10)
    p.sequencer([(346, 192, 268, 68), (80, 270, 252, 68), (936, 192, 130, 34), (670, 254, 160, 62)], color=amb, start=0.25, step=0.85, seqdur=8.2)
    return p


# ===========================================================================
# V20 – V21
# ===========================================================================
register(
    "V20", file="V20.svg", badge="V20",
    kicker="DRIVERENDER ATLAS　·　20 / 21　·　两窗闭环与 12 组 PSR",
    title="V20　两窗闭环的 PSR：12 组输出层，加全量条件、激光补点与编解码消融",
    subtitle="3 条行程 × 4 个种子 = 12 组输出层增量 · 仅第 2 窗拟合（真实前 17 帧历史）· 首窗 17 帧 / 续窗 20 帧共用同一头 · 另做投影补点、全量条件与 VAE 消融",
    phase="V15–V21 · 对齐与跟车",
    desc="浅色纸面风格的 V20 架构图：顶部左侧两窗闭环中，首窗第 1 到 17 帧以首尾第 1、17 帧为源参考、初始噪声为历史、17 帧投影与掩码为目标条件，一步 PSR 后用末 3 个生成潜帧作续窗历史；续窗第 18 到 37 帧以首尾第 18、37 帧为源参考、20 帧投影与掩码为目标条件，两个窗口共用同一份 PSR 输出头增量。右上 12 组输出层训练：3 条行程各 4 个种子、每组 1,200 行末层特征，只在第 2 窗用真实前 17 帧历史拟合岭回归；结果表列 3525 白天与 18277 夜间整段 LPIPS——两步 0.1964/0.2065、直接一步 0.2224/0.1941、12 组 PSR 0.1873/0.1787。底部三张消融卡：投影激光补点在品川第 21 帧右下 110×72 区域找到 2,854 个近场点、1,487 个关联前景，把原有效像素 10 补入 717；全量条件使 LPIPS 0.1794 到 0.1681，耗时 241.7 到 355.0 毫秒，历史直接回写 0.3386，完整 Wan 编码加流式解码 0.1855；并指出训练只覆盖带实拍历史的续窗，首窗与生成历史仍属分布外，旁车缩短与紫色拖影仍在。",
    metrics=[
        ("12 组 PSR · 真实历史潜 MSE ↓", "0.03922 → 0.01961（旧 0.02459）"),
        ("37 帧整段 LPIPS · 3525 白天 ↓", "两步 0.1964 → PSR 0.1873"),
        ("激光补点 · 品川第 21 帧局部", "原有效 10 px → 补入 717 px"),
        ("两窗离线计时（已备投影）", "111 帧 12.31 s · 首帧 2.06 s"),
    ],
    reading="核心改动在⑥：PSR 从 3 组扩到 12 组（3 行程×4 种子），并把同一增量头用于首窗+续窗闭环；补点、全量条件、VAE 三组控制变量定位旁车为何仍失败。",
    boundary="训练只覆盖带真实 17 帧历史的续窗；首窗、跟车与生成历史属分布外；夜间 MAE 反高于两步，旁车仍缩短、尾段发紫；前摄无跟车真值；单次计时且三段含训练路线。",
    sources="docs/versions/V20.md · benchmarks/v20.json · README.md",
    core="12 组 PSR 输出层 + 首续两窗闭环 + 补点/全量条件消融",
)


def build_v20() -> Plate:
    p = Plate(META["V20"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    # top-left: two window closed loop
    p.kpanel(64, 160, 776, 182, "neutral")
    p.text(80, 181, "A · 两窗闭环：同一份 PSR 输出头，首窗与续窗各一步", size=14.2, fill=ink, weight=800)
    p.card(80, 190, 244, 130, "从噪声开始", "源参考：第 1、17 帧\n历史：初始噪声\n目标条件：17 帧投影 + 掩码\n一步 PSR（共享头）", kind="core",
           kicker="首窗 · 帧 1–17", title_size=15.0, body_size=11.6, pad=10)
    p.card(372, 190, 244, 130, "接上首窗生成历史", "源参考：第 18、37 帧\n历史：首窗末 3 个生成潜帧\n目标条件：20 帧投影 + 掩码\n一步 PSR（同一个头）", kind="core",
           kicker="续窗 · 帧 18–37", title_size=15.0, body_size=11.6, pad=10)
    p.arrow([(326, 244), (370, 244)], sw=1.9, flow=True, dur=2.4)
    p.text(348, 224, "末 3 潜帧", size=11.2, fill=amb, weight=700, anchor="middle")
    p.text(80, 335, "W1 末 3 个生成潜帧 → W2 历史；每窗重设同一种子；两种窗共用同一输出层增量。", size=11.4, fill=amb, weight=600, maxw=530)
    # stat box
    p.kpanel(634, 190, 190, 130, "neutral", sw=1.0)
    p.text(648, 211, "两窗总调用与离线计时", size=12.8, fill=ink, weight=800)
    for i, ln in enumerate(["每方法 2 次去噪（两窗各一步）", "两步基线 4 次；3 段 111 帧", "PSR 12.31 s · 首帧 ≈2.06 s", "离线 9.02 FPS；含条件与 VAE", "不含加载 / 投影 / 写盘 / 显示"]):
        p.text(648, 232 + i * 17, ln, size=11.1, fill=mut, weight=500, maxw=164)
    p.beacon(812, 176, amb, r=3.2, dur=2.4)
    p.motion_dot("M 328 250 H 368", color=amb, dur=2.8, r=3.0)

    # top-right: 12-group PSR training + table
    p.kpanel(856, 160, 360, 182, "neutral")
    p.text(874, 181, "B · 12 组输出层：只在第 2 窗拟合", size=14.0, fill=ink, weight=800)
    for i, ln in enumerate(["3 条训练行程 × 4 个种子 = 12 组；", "每组 1,200 行末层特征；仅第 2 窗、真实前 17 帧历史。", "岭回归 λ=0.02×均值对角；另 2 条行程 × 2 偏移验证。"]):
        p.text(874, 201 + i * 16.4, ln, size=11.1, fill=mut, weight=500, maxw=324)
    p.text(874, 264, "37 帧整段 LPIPS ↓", size=11.0, fill=ink, weight=800)
    p.text(1086, 264, "3525 白天", size=11.1, fill=mut, weight=700, anchor="end")
    p.text(1200, 264, "18277 夜间", size=11.1, fill=mut, weight=700, anchor="end")
    p.line(874, 271, 1200, 271, t["line"], 1.0)
    rows = [("两步", "0.1964", "0.2065", False), ("直接一步", "0.2224", "0.1941", False), ("12 组 PSR", "0.1873", "0.1787", True)]
    for i, (lab, a, b, hi) in enumerate(rows):
        yy = 288 + i * 16.5
        p.text(874, yy, lab, size=11.8, fill=ink, weight=800 if hi else 600)
        if hi:
            p.rect(944, yy - 13, 256, 18, "#e8f4ee", rx=4)
        p.text(1086, yy, a, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1200, yy, b, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
    p.text(874, 337, "真实历史潜 MSE 0.03922→0.01961（旧 0.02459）", size=11.0, fill=acc, weight=600, maxw=324)

    # bottom three cards
    p.card(64, 356, 360, 168, "不改已有投影，只补点云空白", "品川第 21 帧右下 110×72 区：\n近场激光点 2,854 → 匹配前景 1,487；\n原有效像素 10，补入 717。\n台场无新增；品川、涩谷有；车体仍缩短、尾段发紫。", kind="core",
           kicker="① 投影激光补点", title_size=14.4, body_size=12.1, pad=12)
    p.card(438, 356, 408, 168, "全量条件 + 完整 VAE 消融", "V18 原版 LPIPS 0.1794 → 全量条件 0.1681。\n全量条件耗时 241.7 → 355.0 ms（品川中位）；\n历史直接回写 0.3386（学生未训练这种回写）；\n完整 Wan 静帧编码 + 流式解码 0.1855。\n每格 token 1,080 → 1,680（3 历史 + 2 参考恢复全量）。", kind="process",
           kicker="② 控制变量 · 两段前摄各 10 帧", title_size=14.4, body_size=12.0, pad=12)
    p.card(860, 356, 356, 168, "12 组学到什么 / 没学到什么", "真实历史潜 MSE 0.03922 → 0.01961；平均 MAE 16.07，略高于旧 3 组头 15.92。\n未用 DMD、未扩大训练行程。训练只覆盖带实拍历史的续窗：首窗、跟车与生成历史仍是分布外 → 旁车仍缩短、后段发紫；跟车基线仍 V15 两步。", kind="diag",
           kicker="③ 诊断", title_size=14.4, body_size=12.0, pad=12)
    p.sequencer([(80, 190, 244, 130), (372, 190, 244, 130), (856, 160, 360, 182), (64, 356, 360, 168)], color=amb, start=0.25, step=0.85, seqdur=8.2)
    return p


register(
    "V21", file="V21.svg", badge="V21",
    kicker="DRIVERENDER ATLAS　·　21 / 21　·　三组残差头与混合步数",
    title="V21　三组残差头分窗拟合：首窗、教师历史续窗、学生历史续窗",
    subtitle="冻结 1.3B 两步主干 · 两条跟车行程 × 6 个种子 · 首窗 12 组 + 续窗（教师历史 / 学生历史）各 12 组 = 36 组 · 每组 1,200 行特征 · 岭回归增量 · 不用 DMD",
    phase="V15–V21 · 对齐与跟车",
    desc="浅色纸面风格的 V21 架构图：上方三张卡是三组独立的线性岭回归输出层残差头，均加在冻结的 1.3B 两步主干上——头 1 首窗速度残差头用 12 组（两条跟车行程 × 六个种子，从噪声开始）；头 2 教师历史续窗头用 12 组（前窗由 V15 两步加参考生成，与教师共享相同历史）；头 3 学生历史续窗头用 12 组（前窗由已拟合的首窗头生成，学生历史与对应教师历史成对）。中段两窗流水线显示首窗用头 1 或两步；续窗按上一窗历史由教师还是学生生成选头 2 或头 3，也可以两步。右侧表列品川 37 帧五种步数组合的首窗 MAE、续窗 MAE、总耗时、首帧耗时：V15 两步加参考 0/0/5.68/2.82；V20 一步 15.28/16.72/4.24/2.14；V21 一步 15.17/15.70/4.14/2.04；两步接 V21 一步 0/13.61/5.00/2.97；V21 一步接两步 15.17/10.00/4.85/2.03。下方记录全一步对官方无参考两步 MAE 16.56 到 15.98、对加参考两步 16.06 到 15.46，耗时只差约 12 毫秒没有稳定提速；底部是历史干预诊断：固定首窗输出与解码缓存，只把续窗三个历史潜帧换成教师生成，续窗 MAE 16.72 到 13.99；两窗都去掉源图 17.39。",
    metrics=[
        ("三组头 · 训练组数（首 / 教师史 / 学生史）", "12 + 12 + 12 = 36 组"),
        ("全一步 MAE · 对官方无参考 ↓", "V20 16.56 → V21 15.98"),
        ("全一步 MAE · 对带参考 V15 两步 ↓", "V20 16.06 → V21 15.46（约 −3.8%）"),
        ("品川 37 帧总耗时（差约 12 ms）", "4.148 s → 4.136 s"),
    ],
    reading="核心改动在⑥输出层与历史条件：同一冻结主干挂三组独立残差头；首窗用头 1，续窗按上一窗历史由教师还是学生生成选头 2 或头 3；两步可以只用于其中一窗。",
    boundary="无 DMD、主干未更新；只有三块残差矩阵，不能单独用；仅 37 帧两窗试验，未测 60 秒滚动；三条行程非全新盲测；跟车无实拍真值，车顶横纹仍在；一步无稳定提速。",
    sources="docs/versions/V21.md · benchmarks/v21.json · reports/src/history.md",
    core="三组残差输出头（首窗 / 教师史 / 学生史）+ 按窗选头与混合步数",
)


def build_v21() -> Plate:
    p = Plate(META["V21"])
    t = p.t
    acc, amb, mut, ink = t["accent"], t["amber"], t["muted"], t["ink"]
    p.text(64, 160, "三组输出层残差头 · 同一冻结 1.3B 两步主干（不改权重）", size=12.8, fill=acc, weight=800, spacing=0.4)
    # heads
    p.card(64, 172, 222, 132, "首窗速度残差头 φ1", "12 组 · 首窗从噪声开始\n2 条行程 × 6 个种子\n每组 1,200 行末层特征\n岭回归 · 原始权重可加的增量", kind="core",
           kicker="头 1 · 首窗", title_size=14.0, body_size=11.3, pad=10)
    p.card(298, 172, 224, 132, "教师历史续窗头 φT", "12 组 · 前窗由 V15 两步 + 参考生成\n续窗与教师共享相同历史\n岭回归 · 原始权重可加的增量", kind="core",
           kicker="头 2 · 续窗 · 教师历史", title_size=14.0, body_size=11.3, pad=10)
    p.card(534, 172, 226, 132, "学生历史续窗头 φS", "12 组 · 前窗由已拟合首窗头生成\n学生历史与教师历史成对\n岭回归 · 原始权重可加的增量", kind="core",
           kicker="头 3 · 续窗 · 学生历史", title_size=14.0, body_size=11.3, pad=10)
    # pipeline panel
    p.kpanel(64, 316, 696, 118, "neutral")
    p.text(80, 337, "两窗流水线：按上一窗历史选头，可以混合步数", size=14.0, fill=ink, weight=800)
    p.card(80, 344, 174, 68, "首窗 · 帧 1–17", "噪声 → 头 1 一步\n或两步教师", kind="core", title_size=13.2, body_size=11.5, pad=9)
    p.arrow([(254, 378), (282, 378)], sw=1.8, flow=True, dur=2.2)
    p.card(284, 344, 236, 68, "续窗 · 帧 18–37", "教师史 → 头 2；学生史 → 头 3；\n也可两步教师。", kind="process", title_size=13.2, body_size=11.5, pad=9)
    p.arrow([(520, 378), (538, 378)], sw=1.8, flow=True, dur=2.2)
    p.card(540, 344, 204, 68, "输出 · 37 帧", "五种组合的 MAE 与耗时\n见右侧表（同源图 / 投影 / 随机数）", kind="output", title_size=13.2, body_size=11.2, pad=9)
    p.text(80, 427, "一步 → 一步：头 1 → 头 3　｜　两步 → 一步：两步 → 头 2　｜　一步 → 两步：头 1 → 两步", size=11.1, fill=amb, weight=700, maxw=664)
    # diagnostic strip
    p.kpanel(64, 442, 696, 82, "train")
    p.text(80, 461, "诊断 · 历史影响画质，但不能解释全部差距", size=12.8, fill=p.kinds["train"]["title"], weight=800)
    p.text(80, 482, "固定首窗输出与解码缓存，只把续窗 3 个历史潜帧换成教师生成：续窗 MAE 16.72 → 13.99；两窗都去掉源图 → 17.39。", size=11.4, fill=p.kinds["train"]["body"], weight=500, maxw=664)
    p.text(80, 502, "一步接两步续窗 MAE 10.00 < 两步接一步 13.61；但品川右下局部相反；两步放首窗会直接复现教师前 17 帧。", size=11.4, fill=p.kinds["train"]["body"], weight=500, maxw=664)
    p.text(80, 519, "跟车无实拍真值；品川第 18–24 帧的一步画面仍有车顶横纹与车尾融路。", size=11.0, fill=mut, weight=500, maxw=664)
    p.beacon(744, 176, amb, r=3.2, dur=2.4)

    # right panel
    p.kpanel(784, 160, 432, 364, "neutral")
    p.text(800, 181, "五种步数组合 · 品川 37 帧 · 带参考 V15 两步为对照", size=13.4, fill=ink, weight=800, maxw=404)
    p.text(800, 205, "组合", size=11.3, fill=mut, weight=700)
    p.text(988, 205, "首窗 MAE", size=11.3, fill=mut, weight=700, anchor="end")
    p.text(1064, 205, "续窗 MAE", size=11.3, fill=mut, weight=700, anchor="end")
    p.text(1128, 205, "总 s", size=11.3, fill=mut, weight=700, anchor="end")
    p.text(1200, 205, "首帧 s", size=11.3, fill=mut, weight=700, anchor="end")
    p.line(800, 212, 1200, 212, t["line"], 1.0)
    rows = [("V15 两步 + 参考", "0", "0", "5.68", "2.82", False),
            ("V20 一步", "15.28", "16.72", "4.24", "2.14", False),
            ("V21 一步", "15.17", "15.70", "4.14", "2.04", True),
            ("两步 → V21 一步", "0", "13.61", "5.00", "2.97", False),
            ("V21 一步 → 两步", "15.17", "10.00", "4.85", "2.03", False)]
    for i, (lab, a, b, c, d, hi) in enumerate(rows):
        yy = 231 + i * 19.5
        if hi:
            p.rect(792, yy - 14, 408, 20, "#e8f4ee", rx=5)
        p.text(800, yy, lab, size=12.0, fill=ink, weight=800 if hi else 600)
        p.text(988, yy, a, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1064, yy, b, size=12.2, fill=amb if i == 4 else ink, weight=800 if (hi or i == 4) else 600, anchor="end")
        p.text(1128, yy, c, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
        p.text(1200, yy, d, size=12.2, fill=ink, weight=800 if hi else 600, anchor="end")
    p.text(800, 333, "MAE 相对 V15 两步加参考；时间 320×192 热模型单次实测。", size=11.0, fill=mut, weight=500, maxw=404)
    p.text(800, 352, "全一步 MAE：对官方 16.56→15.98；对 V15 两步 16.06→15.46。", size=12.0, fill=ink, weight=600, maxw=404)
    p.text(800, 370, "边缘 F1 0.8077→0.8084；首窗 15.28→15.17，续窗 16.72→15.70。", size=11.6, fill=mut, weight=500, maxw=404)
    p.kpanel(800, 380, 400, 58, "neutral", sw=1.0)
    p.text(812, 398, "V20 4.148 s / 8.92 FPS → V21 4.136 s / 8.95 FPS（五组轮换中位）", size=11.2, fill=ink, weight=600, maxw=378)
    p.text(812, 416, "首帧 2.072→2.077 s；总耗时 −12 ms，不显著。", size=11.2, fill=p.kinds["diag"]["accent"], weight=600, maxw=378)
    p.text(812, 431, "一步接两步：4.922 s · 7.52 FPS · 首帧 2.063 s。", size=11.0, fill=mut, weight=500, maxw=378)
    p.text(800, 456, "① 一步→两步 MAE 13.43；两步→一步 5.00 s · 首帧 2.97 s。", size=11.3, fill=acc, weight=600, maxw=404)
    p.text(800, 475, "② 续窗：一步接两步 10.00 < 两步接一步 13.61（品川右下例外）。", size=11.3, fill=mut, weight=500, maxw=404)
    p.text(800, 494, "③ 边界：仅 37 帧两窗试验；三条行程非全新盲测；无跟车实拍真值。", size=11.3, fill=mut, weight=500, maxw=404)
    p.text(800, 513, "两步仍是跟车画质基线；V21 只更新三块残差矩阵，不是新主干。", size=11.0, fill=mut, weight=500, maxw=404)
    p.sequencer([(64, 172, 222, 132), (298, 172, 224, 132), (534, 172, 226, 132), (80, 344, 174, 68), (284, 344, 236, 68)], color=amb, start=0.25, step=0.8, seqdur=8.6)
    return p


# ---------------------------------------------------------------------------
# 输出顺序 / 校验 / 目录
# ---------------------------------------------------------------------------
ORDER = ["official"] + [f"V{i:02d}" for i in range(1, 22)]
BUILDERS: dict = {
    "official": build_official, "V01": build_v01, "V02": build_v02, "V03": build_v03,
    "V04": build_v04, "V05": build_v05, "V06": build_v06, "V07": build_v07, "V08": build_v08,
    "V09": build_v09, "V10": build_v10, "V11": build_v11, "V12": build_v12, "V13": build_v13,
    "V14": build_v14, "V15": build_v15, "V16": build_v16,
    "V17": build_v17, "V18": build_v18, "V19": build_v19,
    "V20": build_v20, "V21": build_v21,
}


def _validate_svg_string(raw: str, fname: str, audit: list[str]) -> dict:
    problems: list[str] = []
    byte_count = len(raw.encode("utf-8"))
    raw = raw.replace('xmlns="http://www.w3.org/2000/svg"', 'xmlns="urn:drive-render-atlas"')
    if "http" in raw.lower():
        problems.append(f"{fname}: 发现 http 外链字样")
    for needle in ("<script", "<image", "foreignObject", "href=", "<iframe", "@import", "url(http"):
        if needle.lower() in raw.lower():
            problems.append(f"{fname}: 含禁用内容 {needle}")
    if "<animate" not in raw:
        problems.append(f"{fname}: 缺少 SMIL <animate>")
    if "@keyframes" not in raw:
        problems.append(f"{fname}: 缺少 @keyframes")
    if "prefers-reduced-motion" not in raw:
        problems.append(f"{fname}: 缺少 prefers-reduced-motion")
    if "role=\"img\"" not in raw:
        problems.append(f"{fname}: 缺少 role=img")
    root = ET.fromstring(raw)
    ns = "{urn:drive-render-atlas}"
    texts = root.findall(f".//{ns}text")
    anims = root.findall(f".//{ns}animate") + root.findall(f".//{ns}animateMotion")
    if not (24 <= len(texts) <= 360):
        problems.append(f"{fname}: text 元素数异常 {len(texts)}")
    ids = [el.get("id") for el in root.iter() if el.get("id")]
    if len(ids) != len(set(ids)):
        problems.append(f"{fname}: id 重复 {sorted({i for i in ids if ids.count(i) > 1})}")
    title = root.find(f"{ns}title")
    desc = root.find(f"{ns}desc")
    if title is None or not (title.text or "").strip():
        problems.append(f"{fname}: 缺 <title>")
    if desc is None or len((desc.text or "").strip()) < 30:
        problems.append(f"{fname}: 缺 <desc>")
    if root.get("viewBox") != "0 0 1280 720":
        problems.append(f"{fname}: viewBox 非 1280×720")
    sizes = []
    for el in texts:
        fs = el.get("font-size")
        if fs is None:
            problems.append(f"{fname}: text 缺 font-size: {el.text!r}")
        else:
            sizes.append(float(fs))
    if sizes and min(sizes) < 11.0:
        problems.append(f"{fname}: 字号小于 11px: {min(sizes)}")
    body_texts = [s for s in sizes if s >= 12.0]
    if sizes and len(body_texts) / len(sizes) < 0.6:
        problems.append(f"{fname}: 大字号文本占比过低 {len(body_texts)}/{len(sizes)}")
    problems += audit
    return {
        "file": fname, "bytes": byte_count, "texts": len(texts), "anims": len(anims),
        "min_font": min(sizes) if sizes else None, "problems": problems,
    }


def build_all(verbose: bool = True) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for key in ORDER:
        if key not in BUILDERS:
            raise RuntimeError(f"missing builder for {key}")
        plate = BUILDERS[key]()
        audit = plate.audit_layout()
        svg = plate.render()
        path = OUT_DIR / META[key]["file"]
        path.write_text(svg, encoding="utf-8", newline="\n")
        rep = _validate_svg_string(svg, META[key]["file"], audit)
        reports.append(rep)
        if verbose:
            print(f"{rep['file']:14s} {rep['bytes']:>7,d} B  text={rep['texts']:>3d}  anim={rep['anims']:>2d}")
    write_readme()
    return reports


def check_existing() -> list[dict]:
    reports = []
    for key in ORDER:
        path = OUT_DIR / META[key]["file"]
        if not path.exists():
            reports.append({"file": path.name, "bytes": 0, "texts": 0, "anims": 0,
                            "min_font": None, "problems": [f"{path.name}: 文件不存在"]})
            continue
        raw = path.read_text(encoding="utf-8")
        rep = _validate_svg_string(raw, path.name, [])
        reports.append(rep)
    return reports


def print_report(reports: list[dict]) -> int:
    bad = 0
    for r in reports:
        if r["problems"]:
            bad += 1
            for pr in r["problems"]:
                print("  ✗", pr)
    total = sum(r["bytes"] for r in reports)
    print(f"files={len(reports)}  total_bytes={total:,}  problems={sum(len(r['problems']) for r in reports)}")
    return 1 if bad else 0


def write_readme() -> None:
    """README 由单独的 readme_patch 写入（占位，稍后填充）。"""
    # implemented in _readme_text below
    (OUT_DIR / "README.md").write_text(_readme_text(), encoding="utf-8", newline="\n")


def _readme_text() -> str:
    rows = []
    for k in ORDER:
        m = META[k]
        rows.append(f"| [{m['file']}]({m['file']}) | {m['badge']} | {m['title']} | {m.get('core', '')} |")
    table = "\n".join(rows)
    return ("""# DriveRender 全脉络档案 · 动态 SVG 架构图

本目录是 DriveRender 全脉络档案的“图版层”：**22 张独立、自包含的 1280×720 动态 SVG**——官方参考架构 1 张，历史版本 V01–V21 共 21 张——以及它们的唯一生成器和本说明。

| 文件 | 角色 |
| --- | --- |
| `official.svg` | 官方 RealityView / 论文 v3 的 1.3B 常规两步路径（暗色蓝图版式） |
| `V01.svg` … `V21.svg` | 逐版架构图；每张只把“本版核心改动”染成橙色并给出它在整条链路中的位置 |
| [`../src/atlas_diagrams.py`](../src/atlas_diagrams.py) | Python 标准库生成器：共享绘图/度量/校验函数 + 每版独立 `build_vXX()` 与证据脚注 |
| `README.md` | 本文件；由生成器一并写出 |

## 图版索引（每版的核心改动）

| 图版 | 标记 | 标题 | 核心改动 / 链路位置 |
| --- | --- | --- | --- |
@@TABLE@@

## 设计与信息层级

- **画布**：`viewBox="0 0 1280 720"`，`role="img"`，内带 `<title>` / `<desc>`；不使用 `foreignObject`、外部字体、图片、脚本或 CSS 链接。字体只用 `"Microsoft YaHei","Noto Sans SC","Segoe UI",system-ui,sans-serif`，数字/公式用系统等宽字体。
- **版式**：官方为深色“源码蓝图”；V01–V08 为暖纸色“现场几何”；V09–V14、V15–V21 延续纸色底，用页面右上版本牌与阶段标签区分。每张图的主结构都按该版事实重画（如 V04 的 16 个窗口影片条、V06 的速度杠杆与诊断仪表、V08 的四列几何阶梯、V14 的因果短链与延迟瀑布、V17 的覆盖式等待槽、V20 的两窗闭环、V21 的三组残差头），不是同一模板换标题。
- **卡片语义**：蓝=输入/约束；青=处理/模型；橙=本版核心改动（带左侧色条与 `本版核心改动` 小标）；紫=训练/回放；玫红=诊断/风险；绿=证据/对齐结果；深海军蓝=模型块；浅色=输出。图例在每页左下角。
- **读图顺序**：主体一律先左→右（数据流）再上→下（条件/反馈）；虚线或反向回路是反馈、可选分支或“不回写/直通”的边界。页脚固定三段：图例、`读图要点`（这版改了什么、该盯哪里）、`证据边界`（口径、未验证与反面结果），上方横条是四条关键指标。
- **输入 → 处理 → 输出/反馈**：每张图都把这条主线画出来；没有真实反馈的版（如 V01）用主链光点与顺序高亮，不硬造不存在的回路。官方图与 V09–V21 的反馈/回灌路径明确标注“末 3 潜帧 → 下一窗 H”“学生历史回放”“缓存延续”等。

## 动效与无障碍

每张 SVG 至少同时具备三类真实动效（不使用脚本）：

1. **虚线流动**：`<path class="flow" style="--dur:…s">` 上的 CSS `@keyframes dr-flow { to { stroke-dashoffset: -28 } }`，叠加在数据流 / 反馈箭头之上；
2. **SMIL 光点或呼吸点**：`<animateMotion>` 沿反馈路径移动（官方图、V07 等）或 `<animate attributeName="opacity|r">` 呼吸点（每张至少一个）；
3. **顺序高亮**：`<rect class="seq">` 按 `--d` 延迟、`--seqdur` 周期遍历主链关键节点，属于真正的顺序高亮而不是单一 blink。

`<style>` 内包含 `@media (prefers-reduced-motion: reduce)`：关闭 `.flow`、`.seq`、`.halo`、`.breathe`、`.dot-pulse` 的全部 CSS 动画，并把 `.motion-dot`（含 `<animateMotion>` 与呼吸光点）设为 `display:none`；静态布局、箭头、图例和全部文字保持可读。若阅读器不支持 SMIL/动画，也只是退回静态图。

## 生成与校验

在仓库根目录执行（只依赖 Python 3 标准库）：

```powershell
python -X utf8 reports/src/atlas_diagrams.py            # 生成 22 张 SVG、README，并解析校验
python -X utf8 reports/src/atlas_diagrams.py --check    # 不重写，只解析并校验已有文件
python -X utf8 reports/src/atlas_diagrams.py --list     # 列出版本、标题与核心改动
```

生成时对每张图做两类检查：

- **生成期几何**：所有正文先按中文字宽保守估算并自动折行；卡片逐行测高，超界直接报 `LayoutError`；全部文字登记包围盒做两两重叠与越界检查；指标条与三段脚注的行数也有硬约束。辅助小标签至多在 12% 内自动收紧字号，低于 11px 会报错。
- **落盘后的 XML 断言**：`xml.etree.ElementTree` 逐文件解析；断言 22 个 SVG 存在、`viewBox=0 0 1280 720`、`role="img"`、有非空 `<title>`/`<desc>`、含 `@keyframes` 与 SMIL `<animate*>`、含 `prefers-reduced-motion`、id 不重复、文本节点数在合理区间（24–360）、最小字号 ≥11px、移除命名空间后不含任何 `http`/`href=`/`<script>`/`<image>`/`foreignObject`/`@import`。通过时输出 `files=22 total_bytes=… problems=0`。

本次交付的实测校验结果见提交说明；目检使用本机 Chrome headless，在 1280×720、`deviceScaleFactor=1` 下对 22 张图逐张截图并抽检（未使用外网资源）。

## 证据口径与边界

1. **事实来源**：版本事实以 `README.md`、`docs/versions/*.md`、`reports/src/history.md`、`docs/roadmap-v19.md` 为准；官方链路以 `reports/11-official.html`、`docs/legacy.md`、`docs/architecture.html` 为准；V17–V21 的数值对照 `benchmarks/v17.json`、`v21.json` 与上述报告复核。每张图的页脚都给出该版主要依据路径。
2. **不做跨口径排名**：不同版本的 FPS、首帧、MAE、LPIPS、P95 来自不同分辨率、数据、预热、计时边界与硬件轮次；图内尽量在标签中写明口径，页脚注明“不可横比 / 非全新盲测 / 非实拍真值”等边界。我们只复述档案中的结论（例如“画质基线仍是 V15 两步”“一步无稳定提速”“pixel MAE 与 LPIPS 方向相反”），没有把生成视频当作实拍真值。
3. **机制是示意**：卡片大小、节点位置与箭头曲线不是按比例工程图，也不代表源码调用栈；公式仅保留帮助理解该版改动的项。若论文/作者更新了官方实现或 `docs/versions` 更新，应改 `META` 与对应 `build_vXX()` 后重新生成，不要手改 SVG。
4. **已知限制与未验证项**：文本宽度用保守字宽估算而非读取浏览器字形，Windows 上实际字体度量可能与估算有数像素差异（因此设计上留了 8–14px 余量并做了截图目检）；在缺少 `Microsoft YaHei` / `Noto Sans SC` 的非 Windows 环境会回退到系统无衬线字体，布局仍可读但字重观感会变化；`<animateMotion>` 依赖浏览器 SVG SMIL 实现（Chrome/Edge/Firefox/Safari 均支持），在仅支持 CSS 动画的阅读器里只剩虚线流动与顺序高亮；本轮未在真实屏幕阅读器、打印或移动窄屏上验收（画布固定 16:9，适合按文档内嵌或等比缩放阅读）。

## 维护清单

- 修改内容：只改 `reports/src/atlas_diagrams.py` 中对应版本的 `META["Vxx"]` 文案 / `metrics` / `reading` / `boundary`，以及 `build_vXX()` 的节点；随后重跑生成和 `--check`。
- 加新版本：在 `register("V22", …)` 中登记元数据，写 `build_v22()`，并把 `"V22"` 加进 `ORDER` 与 `BUILDERS`；若新增文件请同步更新档案页入口。
- 本目录文件：`official.svg`、`V01.svg`–`V21.svg`、`README.md`；生成器位于 `reports/src/atlas_diagrams.py`。未改动仓库其他文件。
""").replace("@@TABLE@@", table)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate DriveRender atlas SVG diagrams (stdlib only).")
    ap.add_argument("--check", action="store_true", help="只校验已有 SVG，不重新生成")
    ap.add_argument("--list", action="store_true", help="列出版本与核心改动")
    args = ap.parse_args(argv)
    if args.list:
        for k in ORDER:
            m = META[k]
            print(f"{m['badge']:>4s}  {m['file']:14s}  {m['title']}  ｜核心：{m.get('core', '')}")
        return 0
    if args.check:
        return print_report(check_existing())
    reports = build_all(verbose=True)
    return print_report(reports)


if __name__ == "__main__":
    raise SystemExit(main())
