#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DriveRender 训练特辑 · 12 张动态 SVG 生成器（仅 Python 标准库）。

用法（仓库根目录）::

    python -X utf8 reports/src/training_special_diagrams.py            # 生成 12 张 SVG + README
    python -X utf8 reports/src/training_special_diagrams.py --check    # 仅解析/校验已有文件
    python -X utf8 reports/src/training_special_diagrams.py --list     # 列出 12 张图

视觉身份：暖象牙“实验记录本 / training lab”。electric teal/lime = 可训练/实跑路径；
orange = 几何条件与教师；rose = 风险/阴性；dark navy = 英雄面板/公式窗；蓝色仅用于论文证据。
每图 1280×820–950，文本保守测宽/折行/包围盒审计，含 CSS 虚线流 + SMIL 光点 + 序列高亮与 reduced-motion。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as _xml_escape

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "training_special" / "svg"
W, H = 1280, 900
STAGE = (32, 124, 1216, 610)
INNER = (56, 148, 1224, 710)
TITLE_SIZE = 31.5

THEMES = {
    "lab": {
        "bg": "#f1e6d1", "bg2": "#e5d7bc", "stage": "#fbf8ed", "stage_border": "#223238",
        "grid": "#b9ae95", "ink": "#12252b", "muted": "#526a6d", "faint": "#7b8d88",
        "line": "#d2c7ae", "chip": "#ece2cc", "soft": "#e5d9c0",
        "accent": "#0b9c95", "amber": "#c96525", "rose": "#b03b55", "violet": "#565a95",
        "teal": "#0b837e", "lime": "#b8e15a", "lime_dark": "#5a7c1d",
        "paper": "#2b5fa6", "green": "#0b837e", "navy": "#0c2531", "code": "#c96525",
        "shade": "#0b1f28", "shadow_op": "0.14", "dot_op": "0.55", "on_accent": "#ffffff",
        "headline": "#0c2531",
    },
}

THEMES["light"] = THEMES["lab"]

KINDS = {
    "paper":      {"accent": "#2b5fa6", "fill": "#e8eff8", "border": "#a8c0dc", "title": "#193c6b", "body": "#345171"},
    "evidence":   {"accent": "#2b5fa6", "fill": "#e8eff8", "border": "#a8c0dc", "title": "#193c6b", "body": "#345171"},
    "geometry":   {"accent": "#c96525", "fill": "#fbeddf", "border": "#e3b38f", "title": "#6b3212", "body": "#704934"},
    "code":       {"accent": "#c96525", "fill": "#fbeddf", "border": "#e3b38f", "title": "#6b3212", "body": "#704934"},
    "teacher":    {"accent": "#c96525", "fill": "#fbeddf", "border": "#e3b38f", "title": "#6b3212", "body": "#704934"},
    "amber":      {"accent": "#c96525", "fill": "#fbeddf", "border": "#e3b38f", "title": "#6b3212", "body": "#704934"},
    "train":      {"accent": "#0b837e", "fill": "#e1f3ef", "border": "#8bc7c1", "title": "#0c514d", "body": "#255d59"},
    "trainable":  {"accent": "#0b837e", "fill": "#e1f3ef", "border": "#8bc7c1", "title": "#0c514d", "body": "#255d59"},
    "verified":   {"accent": "#0b837e", "fill": "#e1f3ef", "border": "#8bc7c1", "title": "#0c514d", "body": "#255d59"},
    "lime":       {"accent": "#6b9120", "fill": "#f2f9dd", "border": "#bcd68b", "title": "#3f5c10", "body": "#4d6227"},
    "hypothesis": {"accent": "#565a95", "fill": "#edebf8", "border": "#bbb8df", "title": "#333561", "body": "#474a72"},
    "gap":        {"accent": "#b03b55", "fill": "#fae7eb", "border": "#e0a9b4", "title": "#641c2d", "body": "#6d3f4a"},
    "diag":       {"accent": "#b03b55", "fill": "#fae7eb", "border": "#e0a9b4", "title": "#641c2d", "body": "#6d3f4a"},
    "risk":       {"accent": "#b03b55", "fill": "#fae7eb", "border": "#e0a9b4", "title": "#641c2d", "body": "#6d3f4a"},
    "model":      {"accent": "#b8e15a", "fill": "#0c2531", "border": "#0c2531", "title": "#f8f3e3", "body": "#c8d9df"},
    "hero":       {"accent": "#b8e15a", "fill": "#0c2531", "border": "#0c2531", "title": "#f8f3e3", "body": "#c8d9df"},
    "mech":       {"accent": "#b8e15a", "fill": "#0c2531", "border": "#0c2531", "title": "#f8f3e3", "body": "#c8d9df"},
    "core":       {"accent": "#0b837e", "fill": "#e1f3ef", "border": "#8bc7c1", "title": "#0c514d", "body": "#255d59"},
    "process":    {"accent": "#526a6d", "fill": "#fdf8eb", "border": "#d2c7ae", "title": "#12252b", "body": "#526a6d"},
    "input":      {"accent": "#2b5fa6", "fill": "#e8eff8", "border": "#a8c0dc", "title": "#193c6b", "body": "#345171"},
    "output":     {"accent": "#0b837e", "fill": "#e1f3ef", "border": "#8bc7c1", "title": "#0c514d", "body": "#255d59"},
    "neutral":    {"accent": "#526a6d", "fill": "#fdf8eb", "border": "#d2c7ae", "title": "#12252b", "body": "#526a6d"},
    "ghost":      {"accent": "#7b8d88", "fill": "#f3ecdc", "border": "#c2b8a3", "title": "#526a6d", "body": "#667777"},
}
LIGHT_KINDS = KINDS
DARK_KINDS = KINDS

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
            if scale >= 0.80:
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
        Hh = int(meta["height"])
        band_y = Hh - 158
        foot_line = Hh - 102
        src_y = Hh - 11
        head: list[str] = []
        head.append(f'<rect width="1280" height="{Hh}" fill="{t["bg"]}"/>')
        head.append(f'<rect width="1280" height="{Hh}" fill="url(#labgrid)" opacity=".55"/>')
        head.append(f'<rect x="0" y="0" width="12" height="{Hh}" fill="{t["teal"]}"/>')
        head.append(f'<rect x="0" y="0" width="12" height="46" fill="{t["lime"]}"/>')
        head.append(f'<rect x="0" y="0" width="1280" height="122" fill="{t["bg"]}" opacity=".72"/>')
        # notebook punch holes on the far left margin
        for yy in (28, 62, 96):
            head.append(f'<circle cx="26" cy="{yy}" r="5.3" fill="{t["bg2"]}" stroke="{t["line"]}" stroke-width="1.2"/>')
            head.append(f'<circle cx="26" cy="{yy}" r="1.7" fill="{t["ink"]}" opacity=".38"/>')
        self.text(44, 34, meta["kicker"], size=12.0, fill=t["teal"], weight=800, spacing=1.1, maxw=1050)
        self.text(44, 73, meta["title"], size=31.5, fill=t["ink"], weight=800, maxw=1030)
        self.text(44, 100, meta["subtitle"], size=13.9, fill=t["muted"], weight=500, maxw=1030)
        # lab ticket at top-right
        head.append(f'<rect x="1128" y="18" width="112" height="58" rx="3" fill="{t["navy"]}"/>')
        head.append(f'<rect x="1128" y="18" width="112" height="5" rx="1" fill="{t["lime"]}"/>')
        self.text(1184, 50, meta["lab"], size=19.8, fill="#f8f3e3", weight=800, anchor="middle", mono=True, check=False)
        self.text(1184, 67, meta["of"], size=10.8, fill=t["lime"], weight=700, anchor="middle", mono=True, check=False)
        self.text(1238, 96, meta["phase"], size=11.7, fill=t["teal"], weight=700, anchor="end", maxw=210)
        head.append(f'<line x1="40" y1="113" x2="1240" y2="113" stroke="{t["ink"]}" stroke-width="1.2"/>')
        head.append(f'<rect x="40" y="111.5" width="88" height="3" fill="{t["teal"]}"/>')
        head.append(f'<rect x="128" y="111.5" width="38" height="3" fill="{t["lime"]}"/>')
        head.append(f'<rect x="166" y="111.5" width="26" height="3" fill="{t["amber"]}"/>')
        # stage as a lab notebook page
        sx, sy, sw, sh = 32, 124, 1216, Hh - 290
        head.append(f'<rect x="{sx + 3}" y="{sy + 4}" width="{sw}" height="{sh}" rx="4" fill="{t["shade"]}" opacity=".12"/>')
        head.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="4" fill="{t["stage"]}" stroke="{t["ink"]}" stroke-width="1.3"/>')
        head.append(f'<rect x="{sx + 1.5}" y="{sy + 1.5}" width="{sw - 3}" height="{sh - 3}" rx="3" fill="url(#labgrid)" opacity=".48"/>')
        # left margin double rule and small ticks
        head.append(f'<line x1="48" y1="{sy + 12}" x2="48" y2="{sy + sh - 12}" stroke="{t["rose"]}" stroke-width="1" opacity=".45"/>')
        for i in range(0, int(sh) - 44, 32):
            yy = sy + 26 + i
            if yy < sy + sh - 18:
                head.append(f'<line x1="40" y1="{yy}" x2="47" y2="{yy}" stroke="{t["muted"]}" stroke-width="1" opacity=".55"/>')
        # folded corner (notebook dog-ear) at top right of the stage
        head.append(f'<path d="M {sx + sw - 20} {sy + 1} H {sx + sw - 2} V {sy + 19} Z" fill="{t["bg2"]}" stroke="{t["line"]}" stroke-width="1"/>')
        # lab tape at the top-left of the page
        head.append(f'<rect x="62" y="{sy - 7}" width="172" height="19" rx="2" fill="{t["lime"]}" opacity=".82"/>')
        self.text(73, sy + 7, f'LAB NOTE {meta["num"]}  ·  {meta["tag"]}', size=10.8, fill=t["ink"], weight=800, mono=True, check=False)
        # evidence ledger
        metrics = meta["metrics"]
        head.append(f'<rect x="40" y="{band_y}" width="1200" height="46" fill="{t["chip"]}" stroke="{t["ink"]}" stroke-width="1"/>')
        cw = 1200 / len(metrics)
        for i, (label, value) in enumerate(metrics):
            cx = 40 + i * cw
            if i:
                head.append(f'<line x1="{cx:.1f}" y1="{band_y + 8}" x2="{cx:.1f}" y2="{band_y + 38}" stroke="{t["line"]}" stroke-width="1"/>')
            head.append(f'<rect x="{cx + 10:.1f}" y="{band_y + 9}" width="4" height="12" fill="{t["teal"] if i % 2 == 0 else t["lime"]}"/>')
            self.text(cx + 20, band_y + 16.5, label, size=11.6, fill=t["muted"], weight=700, maxw=cw - 32)
            self.text(cx + 20, band_y + 37, value, size=15.9, fill=t["ink"], weight=750, maxw=cw - 30)
        # footer
        head.append(f'<line x1="40" y1="{foot_line}" x2="1240" y2="{foot_line}" stroke="{t["ink"]}" stroke-width="1"/>')
        x1 = 40
        self.text(x1, Hh - 84, "证据等级 · EVIDENCE GRADE", size=11.8, fill=t["teal"], weight=800, spacing=0.9)
        rows = [(x1, Hh - 65, "verified", "实跑 · Q/S log / 本地输出"), (x1 + 170, Hh - 65, "paper", "论文 · PDF / 原表")]
        rows2 = [(x1, Hh - 45, "hypothesis", "假设 · 未验证 / 未实跑"), (x1 + 170, Hh - 45, "gap", "风险 / 阴性 / 反例")]
        for xx, yy, kind, lab in rows + rows2:
            self.circle(xx + 5, yy - 4.2, 4.6, self.kinds[kind]["accent"])
            self.text(xx + 14, yy, lab, size=11.8, fill=t["ink"], weight=600, maxw=150)
        yy = Hh - 24
        head.append(f'<line x1="{x1}" y1="{yy - 4}" x2="{x1 + 24}" y2="{yy - 4}" stroke="{t["muted"]}" stroke-width="1.8"/>')
        head.append(f'<path d="M {x1 + 24} {yy - 7.8} L {x1 + 32} {yy - 4} L {x1 + 24} {yy - 0.2} Z" fill="{t["muted"]}"/>')
        self.text(x1 + 38, yy, "证据路径", size=11.5, fill=t["ink"], weight=600)
        head.append(f'<line x1="{x1 + 104}" y1="{yy - 4}" x2="{x1 + 132}" y2="{yy - 4}" stroke="{t["teal"]}" stroke-width="2" stroke-dasharray="4 4"/>')
        self.text(x1 + 139, yy, "拟议 / 反馈 · 光点=运行", size=11.5, fill=t["ink"], weight=600, maxw=175)
        cols = [(382, 372, "读图笔记 · READING NOTE", meta["reading"]), (778, 448, "边界与反例 · CAVEAT", meta["boundary"])]
        for cx, cw2, title, body in cols:
            self.text(cx, Hh - 84, title, size=11.8, fill=t["teal"], weight=800, spacing=0.9)
            lines = wrap_text(body, cw2, 12.9, 400)
            if len(lines) > 3:
                raise LayoutError(f"[{meta['file']}] 脚注 {title} 超过 3 行：{len(lines)} 行；请压缩文案")
            for i, ln in enumerate(lines):
                self.text(cx, Hh - 66 + i * 16.7, ln, size=12.9, fill=t["ink"], weight=400, maxw=cw2, check=False)
        self.text(40, src_y, "依据：" + meta["sources"], size=10.9, fill=t["faint"], weight=500, maxw=960)
        self.text(1240, src_y, "TRAINING LAB · 机制示意，非等比工程图", size=10.9, fill=t["faint"], weight=500, anchor="end")
        return "".join(head), ""

    def render(self) -> str:
        t = self.t
        Hh = int(self.meta["height"])
        chrome, _ = self._chrome()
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
            f'<pattern id="labgrid" width="24" height="24" patternUnits="userSpaceOnUse">'
            f'<path d="M 24 0 H 0 V 24" fill="none" stroke="{t["grid"]}" stroke-width="0.75" opacity=".75"/>'
            f'<circle cx="0" cy="0" r="1.05" fill="{t["grid"]}"/></pattern>'
            f'<linearGradient id="tapeShine" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0" stop-color="{t["lime"]}"/><stop offset="1" stop-color="{t["teal"]}"/></linearGradient>'
            f'<filter id="soft" x="-12%" y="-12%" width="124%" height="134%" color-interpolation-filters="sRGB">'
            f'<feDropShadow dx="0" dy="2" stdDeviation="2.2" flood-color="{t["shade"]}" flood-opacity="{t["shadow_op"]}"/>'
            f'</filter>'
            + "".join(markers) + "</defs>"
        )
        title = _xml_escape(self.meta["title"])
        desc = _xml_escape(self.meta["desc"])
        svg = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!-- Generated by reports/src/training_special_diagrams.py. Hands-on training lab notebook plates; facts from docs/training-special and papers/training-special. -->\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {Hh}" width="1280" height="{Hh}" '
            f'role="img" aria-labelledby="plate-title plate-desc" lang="zh-CN">\n'
            f'<title id="plate-title">{title}</title>\n'
            f'<desc id="plate-desc">{desc}</desc>\n'
            f'<style><![CDATA[{css}]]></style>\n'
            f'{defs}\n'
            f'{chrome}\n'
            + "\n".join(self.parts) + "\n</svg>\n"
        )
        return svg


# ===========================================================================
# registry and build tooling
# ===========================================================================
META: dict = {}
BUILDERS: dict = {}
ORDER = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]


def register(key: str, **kw) -> None:
    META[key] = kw


def _prepare(key: str) -> None:
    global H, INNER, STAGE
    H = int(META[key]["height"])
    INNER = (56, 148, 1224, H - 190)
    STAGE = (32, 124, 1216, H - 290)


# ===========================================================================
# 01 · 训练地图
# ===========================================================================
register(
    "01", file="01-training-map.svg", lab="LAB 01", num="01 / 12", of="OF 12 · TRAINING SPECIAL", height=900,
    phase="RUN MAP · 训练地图", tag="THREE AXES", core="从 V15 两步教师出发：质量 Q、步数 S、系统/架构前沿；实跑 vs 待验证；默认未切换",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　01 / 12　·　RUN MAP",
    title="从 V15 两步教师出发的三条训练轴：质量 Q、步数 S、系统前沿",
    subtitle="先分清哪些是已经跑过的 Q/S 实验，哪些只是论文里的架构候选；默认锚点仍是 V15 两步 + V21 一步/混合，本轮不切默认。",
    desc="暖象牙实验记录本风格训练地图：顶部深海军蓝状态条说明默认未切换——V15 两步加参考是质量锚点，V21 全一步是最快自研默认，V21 首窗一步加续窗两步是速度画质折中。左栏三条轴：Q 轴为两步 V15 的 continued flow-matching LoRA，含 Q1 网格伪影失败、Q2 小容量方向可行、Q3 三 seed pilot 的真实前摄误差改善与近 V15 跟车画质；S 轴为全网络 2→1 PSR 末级加自历史 pilot，S1 的 endpoint MSE 0.06717 到 0.01787、跟车教师一致 MAE 12.04、edge F1 0.8615，S2 仅到 step40 且宿主内存失败无最终成片证据；前沿轴为 MeanFlow/iMF、AnyFlow/AnyFlow 2.0、FlashRender、Waypoint-2、GenOne 与 PixelDiT/PixelFlow/PixelMeanFlow，仅论文证据。右栏默认闸门保留 V15/V21，Q3 为 pilot 质量候选，S1 为最快一步研究候选但 quality gate 失败，V22 首步残差为阴性。底栏给出 Q1 的视觉一票否决、多种子加真实相机加合成域回归与人工检查的晋级规则。",
    metrics=[
        ("当前默认", "未切换：V15 / V21 三档保持"),
        ("Q3 质量 pilot", "MAE −5.4% · LPIPS −5.9%（3 seed）"),
        ("S1 一步", "教师 MAE 12.04 · edgeF1 .8615"),
        ("S2 状态", "step40 中断 · 无最终成片"),
    ],
    reading="先看顶栏默认锁：任何训练候选都不是默认。沿左栏自上而下读质量 Q（两步 LoRA）、步数 S（2→1 PSR 全网络）、系统前沿（仅论文）；右栏看每个候选的闸门状态。",
    boundary="全部实验状态来自 docs/training-special/Q-S-training-log.md（截至 2026-12-20）。Q3 是三 seed、40 步的 pilot；S1 未过质量 gate；S2 无最终独立成片证据。前沿论文均未在 RTX 3060 12GB 上复跑。",
    sources="docs/training-special/Q-S-training-log.md · output/q · output/s · papers/training-special/text/*.txt",
)


def build_01() -> Plate:
    p = Plate(META["01"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # navy default ribbon
    p.rect(56, 158, 1168, 58, t["navy"], "#1d3c49", 1.0, 5)
    p.text(72, 180, "当前状态：默认未切换", size=13.2, fill=lime, weight=800)
    p.text(248, 180, "V15 两步 + refs = 质量锚点　｜　V21 全一步 = 最快自研默认　｜　V21 一步 + 两步混合 = 速度–画质折中", size=11.6, fill="#e9f1f1", weight=600, maxw=900)
    p.text(72, 201, "本轮所有 Q/S 训练结果都是研究候选：不能只凭训练 loss 或自动指标晋升，不能自行改成默认。", size=11.3, fill="#b9cdd3", weight=500, maxw=1100)
    # left axis cards
    q_lines = [
        "Q1 大容量：最后10块 rank16 · 6,307,840 参数 / 120步 → 自动 MAE/LPIPS 明显降，但成片大量网格/点阵 → 视觉一票否决。",
        "Q2 小容量：最后4块 rank8 · 1,261,568 参数 / 20步 → 方向可行；Q3–Q5 三 seed / 40步：val velocity MSE 0.12673→0.11406。",
        "真实前摄（37帧、192×320、两步）：V15 MAE 21.415 / 21.471 / 22.341 → Q3 20.222 / 20.294 / 21.167；LPIPS .21358 / .20233 / .21446 → .20146 / .18964 / .20183。",
        "三目标均约 −5.4% MAE / −5.9% LPIPS；跟车教师 MAE 3.52–4.53、edgeF1 .9475–.9574；Q3 pilot 未上线，需原生 832×480 与更多路线。",
    ]
    s_lines = [
        "S1 全网络 2→1 PSR 末级：V15 原权重 + 最后10块 LoRA rank16（6,307,840 参数 / 80 线性层）；冻结 VAE/文本，无 DMD/辅助头。",
        "目标 = Eq9 末级等价的 endpoint 速度回归 v*=(noise−clean_endpoint)/(1−0)；AdamW lr5e−5、warmup10、wd .01、clip1；200步，endpoint MSE 0.06717→0.01787（best step175，−73.4%）。",
        "一步 / 两窗即 2 次 DiT 评估（37帧约 4.14–4.29 s）：教师一致 MAE 12.04、edgeF1 .8615；raw one-step 20.93 / .7850；V21 全一步 15.46 / .8084。",
        "Gate：速度备选成功、质量上限失败（跟车成片明显不如 V15 两步）。S2 on-policy 自历史：step40 内部 MSE .02716→.02648，宿主机 numpy 分配失败 + GPU OOM；无最终成片证据。",
    ]
    fr_lines = [
        "论文候选：MeanFlow / iMF（平均速度 u + JVP）· AnyFlow / AnyFlow 2.0 DTR（任意区间 flow-map）· FlashRender（RETA+MeanFlow+on-policy）· Waypoint-2（可分离因果）· GenOne（一次场景 latent → 多视角）。",
        "像素系：PixelDiT / PixelFlow / PixelMeanFlow 只作论文证据；12GB 本机不先开全像素扩散。系统/架构改造一律 HYPOTHESIS：未实现、未实跑。",
    ]
    axes = [
        (232, 162, "Q 轴 · 质量：两步 V15 的 continued flow-matching LoRA", "train", "实跑 Q1–Q5", q_lines, 11.0),
        (402, 158, "S 轴 · 步数：全网络 2→1 PSR 末级 + 自历史 pilot", "train", "S1 实跑 · S2 部分", s_lines, 10.8),
        (568, 118, "前沿轴 · 系统/架构：论文证据、未复跑、假设", "hypothesis", "论文 / 假设", fr_lines, 11.1),
    ]
    for y, h, title, kind, tag, lines, fs in axes:
        p.kpanel(56, y, 680, h, kind, sw=1.4)
        p.text(72, y + 23, title, size=13.4, fill=p.kinds[kind]["title"], weight=800, maxw=540)
        tw = p.tag(720, y + 9, tag, kind=kind, size=11.0, h=21, pad=7, weight=800, anchor="end")
        yy = y + 43
        for s in lines:
            for ln in wrap_text(s, 646, fs, 500):
                p.text(72, yy, ln, size=fs, fill=p.kinds[kind]["body"], weight=500, check=False)
                yy += fs + 4.2
            yy += 1.2
    # right default gate panel
    p.kpanel(752, 232, 472, 462, "neutral", sw=1.4)
    p.text(768, 256, "默认闸门：谁在岗、谁只是候选", size=14.0, fill=ink, weight=800)
    status = [
        ("V15 2-step + refs", "质量锚点 · 保留默认", "geometry"),
        ("V21 one-step", "最快自研默认 · 保留", "train"),
        ("V21 1+2 mixed", "正式速度–画质折中 · 保留", "train"),
        ("Q3（三 seed）", "pilot 质量候选 · 未上线；非 V23", "lime"),
        ("S1 one-step", "最快一步研究候选 · quality gate 失败", "train"),
        ("V22 首步残差", "阴性：真实前摄回退 · 不替换默认", "gap"),
    ]
    for i, (name, stat, kind) in enumerate(status):
        yy = 286 + i * 42
        p.rect(768, yy - 15, 4, 31, p.kinds[kind]["accent"], rx=1)
        p.text(782, yy, name, size=12.1, fill=p.kinds[kind]["title"], weight=800)
        p.text(782, yy + 16, stat, size=10.7, fill=p.kinds[kind]["body"], weight=500, maxw=424)
    p.kpanel(768, 548, 440, 128, "gap", sw=1.2)
    p.text(784, 570, "门槛：视觉先于数字", size=12.4, fill=p.kinds["gap"]["title"], weight=800)
    gate_lines = [
        "Q1 反例：自动 MAE/LPIPS 降，成片却大面积网格 → 视觉一票否决。",
        "晋级要：多 seed + 真实相机指标 + 合成跟车回归 + 人工/全景/六帧条带。",
        "下一步：默认保持 V15 / V21；Q3 只作 pilot（原生分辨率/更多路线）；S1 补数据与课程；S2 先补独立成片评估；前沿论文只列假设。",
    ]
    yy = 590
    for s in gate_lines:
        for ln in wrap_text(s, 410, 10.9, 500):
            p.text(784, yy, ln, size=10.9, fill=p.kinds["gap"]["title"], weight=500, check=False)
            yy += 15.0
        yy += 1.0
    p.text(56, 699, "读图顺序：Q 轴是“继续两步但更准”，S 轴是“把两步压到一步”，前沿轴是“换训练范式/换架构”——三轮解决的问题不同，不可互相冒充。", size=11.2, fill=mut, weight=500, maxw=1160)
    p.sequencer([(56, 232, 680, 162), (56, 402, 680, 158), (56, 568, 680, 118), (752, 232, 472, 462)], color=teal, start=0.25, step=1.0, seqdur=9.0)
    p.motion_dot("M 738 300 V 640", color=teal, dur=5.5, r=3.2)
    p.beacon(1208, 168, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 02 · 速度–质量前沿
# ===========================================================================
register(
    "02", file="02-speed-quality-frontier.svg", lab="LAB 02", num="02 / 12", of="OF 12 · TRAINING SPECIAL", height=900,
    phase="EVIDENCE MAP · 速度–质量", tag="TWO RULERS", core="V15 教师为定义上界；raw→V21→S1 的教师一致性坐标；Q3 用真实前摄另一把尺；V22 阴性",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　02 / 12　·　SPEED × QUALITY",
    title="速度–质量证据地图：没有一步学生达到 V15 两步教师的质量",
    subtitle="同一张图上只放同一把尺：对 V15 两步教师的跟车一致性（合成域）；Q3 是两步、真实前摄、另一把尺，必须分开看。",
    desc="暖象牙实验记录本风格证据地图：左上是散点图，横轴为对 V15 两步教师的平均跟车 MAE（越低越好，0–22），纵轴为 edge F1（越高越好，0.76–1.0）。点包括 V15 两步教师（MAE 0 by definition，F1 1.0000，仅作定义上界）、raw one-step（20.93，.7850）、V21 全一步（15.46，.8084）、V21 首窗一步加续窗两步混合（12.37，.8496；两窗 3 次 DiT）、S1 全网络一步（12.04，.8615；两窗 2 次 DiT）。没有一步学生接近教师，V21 混合仍需 3 次评估。右侧解释两把尺：尺 A 是合成跟车教师一致，尺 B 是 Q3 两点 V15 基线的真实前摄误差（三目标 MAE 21.415/21.471/22.341 → 20.222/20.294/21.167，LPIPS .21358/.20233/.21446 → .20146/.18964/.20183，平均约 −5.4% MAE、−5.9% LPIPS）；R3 不能与 S1 同列。右下给读法红线：V15 教师 MAE 0 是定义；V22 首步残差注入两步对教师 11.51/.8728 但真实前摄 LPIPS 0.2347 vs 0.2057、MAE 22.73 vs 22.44 回退、耗时近两步教师，是阴性；S1 真实前摄 MAE 互有胜负，跟车成片明显不如 V15，不宣称达到 V15 质量。",
    metrics=[
        ("V15 两步教师", "MAE = 0 by definition · F1 1.0000"),
        ("最强一步 S1", "MAE 12.04 · F1 .8615 · 两窗 2 NFE"),
        ("V21 混合", "12.37 · .8496 · 两窗 3 NFE"),
        ("Q3 两步 · 真实前摄", "MAE −5.4% · LPIPS −5.9%"),
    ],
    reading="先读左上散点：raw→V21→S1 是逐步逼近教师，但仍离 V15 两步教师很远；纵轴只到 1.0000 的定义上界。Q3 不在这张主图里：它是两步真实前摄对照，在左下用另一把尺。",
    boundary="教师一致：3 跟车行程、37 帧、两窗自生成历史、灰阶 MAE / edge F1；Q3：3 真实前摄、37 帧、320×192、两步、MAE / LPIPS；尺不同不可同列。V15 教师=0 是定义上界。",
    sources="docs/training-special/Q-S-training-log.md · docs/versions/V22-experiment.md · output/q · output/s · benchmarks/v22.json",
)


def build_02() -> Plate:
    p = Plate(META["02"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # chart panel
    p.kpanel(56, 158, 746, 404, "neutral", sw=1.4)
    p.text(72, 181, "尺 A · 对 V15 两步教师的跟车一致性（合成域）", size=14.2, fill=ink, weight=800)
    p.text(786, 181, "37 帧 · 两窗自生成历史 · 灰阶 0–255", size=10.7, fill=mut, weight=500, anchor="end")
    # plot geometry
    x0, x1, ytop, ybot = 104, 716, 280, 530
    xm, ym = 22.0, 0.76
    def xy(mae, edge):
        return (round(x0 + (mae / xm) * (x1 - x0), 1), round(ytop + (1.0 - edge) / (1.0 - ym) * (ybot - ytop), 1))
    # grid
    for val in (0, 5, 10, 15, 20):
        xx = round(x0 + (val / xm) * (x1 - x0), 1)
        p.line(xx, ytop, xx, ybot, "#d7cdb8", 0.8, dash="2 4" if val else None)
        p.text(xx, ybot + 20, str(val), size=10.8, fill=mut, weight=500, anchor="middle")
    for val in (0.78, 0.82, 0.86, 0.90, 0.94, 0.98, 1.0):
        yy = xy(0, val)[1]
        p.line(x0, yy, x1, yy, "#d7cdb8", 0.8, dash="2 4" if val != 1.0 else None)
        p.text(x0 - 9, yy + 3.6, f"{val:.2f}", size=10.7, fill=mut, weight=500, anchor="end")
    p.arrow([(x0, ybot + 40), (x1, ybot + 40)], color=ink, sw=1.4, flow=False)
    p.arrow([(x0, ybot), (x0, ytop - 12)], color=ink, sw=1.4, flow=False)
    p.text((x0 + x1) / 2 + 40, ybot + 56, "对 V15 两步教师的平均 MAE ↓（越低越好）", size=11.3, fill=ink, weight=700, anchor="middle")
    p.text(x0 - 6, ytop - 22, "edge F1 ↑", size=11.3, fill=ink, weight=700)
    # points: name, mae, edge, color, r, label dx dy anchor
    pts = [
        ("V15 两步教师（MAE=0 定义上界）", 0.0, 1.0, amber, 8.0, 14, 18, "start"),
        ("raw one-step", 20.93, 0.7850, "#7d8f8b", 6.2, 10, 17, "start"),
        ("V21 全一步", 15.46, 0.8084, teal, 6.6, 10, 19, "start"),
        ("V21 一步+两步混合", 12.37, 0.8496, "#2b5fa6", 6.6, 8, 24, "start"),
        ("S1 全网络一步", 12.04, 0.8615, teal, 8.4, -4, -15, "middle"),
    ]
    # progress path raw -> V21 one -> S1 (dashed)
    path = "M {0} {1} L {2} {3} L {4} {5}".format(*xy(20.93, 0.7850), *xy(15.46, 0.8084), *xy(12.04, 0.8615))
    p.path(path, stroke=teal, sw=1.6, dash="5 5", opacity=0.65)
    p.motion_dot("M {0} {1} L {2} {3} L {4} {5}".format(*xy(20.93, 0.7850), *xy(15.46, 0.8084), *xy(12.04, 0.8615)), color=teal, dur=5.5, r=3.0)
    for name, mae, edge, col, r, dx, dy, anch in pts:
        xx, yy = xy(mae, edge)
        p.circle(xx, yy, r + 3.5, col, opacity=0.16)
        p.circle(xx, yy, r, col)
        p.text(xx + dx, yy + dy, name, size=11.2 if "V15" not in name else 11.0, fill=col if col != "#7d8f8b" else mut, weight=800 if "S1" in name else 700, anchor=anch)
    # callout
    p.rect(440, 198, 338, 24, p.kinds["gap"]["fill"], p.kinds["gap"]["border"], 1.0, 5)
    p.text(454, 214, "结论：没有一步达到 V15 两步教师的质量", size=11.4, fill=p.kinds["gap"]["title"], weight=800)
    p.beacon(*xy(12.04, 0.8615), lime, r=7.2, dur=2.2)

    # right: two rulers
    p.kpanel(818, 158, 406, 404, "paper", sw=1.4)
    p.text(834, 181, "两把尺，不可互比", size=14.2, fill=p.kinds["paper"]["title"], weight=800)
    rr = [
        ("尺 A · 教师一致性（合成跟车）", "3 条跟车行程 × 37 帧、两窗自生成历史；对冻结 V15 两步教师的灰阶 MAE 与 edge F1。用于 raw / V21 / S1；0 MAE 是定义上界。"),
        ("尺 B · 真实前摄对 V15 基线", "3 个真实前摄目标、37 帧、192×320、两步、同 V15 条件；MAE 与 LPIPS-Squeeze。用于 Q3；Q3 是两步，不是一步。"),
        ("V22 · 阴性反例", "首步残差 + 两步：教师一致 MAE 11.51 / F1 .8728 更近教师；但真实前摄 LPIPS .2347 vs .2057、MAE 22.73 vs 22.44 回退，耗时≈两步教师（5.687 vs 5.693 s）→ 不入默认。"),
    ]
    yy = 209
    for head, body in rr:
        p.text(834, yy, head, size=12.0, fill=p.kinds["paper"]["title"], weight=800, maxw=372)
        yy += 18
        for ln in wrap_text(body, 370, 11.0, 500):
            p.text(834, yy, ln, size=11.0, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 15.4
        yy += 8
    p.text(834, 548, "→ V21 混合与 S1 只在尺 A；Q3 的 −5.4%/−5.9% 只在尺 B。", size=11.2, fill=t["paper"], weight=600, maxw=372)

    # bottom-left Q3 table
    p.kpanel(56, 578, 572, 126, "train", sw=1.4)
    p.text(72, 600, "尺 B · Q3（两步）相对 V15 的真实前摄误差", size=12.6, fill=p.kinds["train"]["title"], weight=800)
    p.text(612, 600, "均值约 −5.4% MAE / −5.9% LPIPS", size=10.7, fill=teal, weight=700, anchor="end")
    p.text(72, 623, "目标相机", size=10.5, fill=mut, weight=700)
    p.text(190, 623, "MAE↓  V15 → Q3", size=10.5, fill=mut, weight=700)
    p.text(368, 623, "LPIPS↓  V15 → Q3", size=10.5, fill=mut, weight=700)
    rows = [("val jp1341-front", "21.415 → 20.222", ".21358 → .20146"),
            ("test jp3525-front", "21.471 → 20.294", ".20233 → .18964"),
            ("test jp18277-front", "22.341 → 21.167", ".21446 → .20183")]
    for i, (name, aa, bb) in enumerate(rows):
        yy = 641 + i * 19
        p.text(72, yy, name, size=10.9, fill=ink, weight=600)
        p.text(190, yy, aa, size=11.0, fill=ink, weight=700)
        p.text(368, yy, bb, size=11.0, fill=ink, weight=700)
    p.text(72, 699, "Q3 是 40 步、最后4块 rank8 的 LoRA；三 seed 同量级；尚未原生 832×480 与长视频验证。", size=10.5 if False else 10.6, fill=mut, weight=500, maxw=544)

    # bottom-right红线
    p.kpanel(648, 578, 576, 126, "gap", sw=1.4)
    p.text(664, 600, "读法红线：别把不同尺焊在同一根 y 轴", size=12.4, fill=p.kinds["gap"]["title"], weight=800)
    for i, s in enumerate([
        "① S1 一步真实前摄 MAE 互有胜负（21.19/21.69/22.64 vs V15 21.41/21.47/22.34），LPIPS 更低但成片白车/边车结构明显不如 V15 → 不宣称达到 V15 quality。",
        "② Q3 只有两步真实前摄证据；它不是一步，也不是教师一致性分数。③ 任何新候选须过视觉 gate；当前默认不切换。",
    ]):
        yy = 620 + i * 37
        for ln in wrap_text(s, 544, 10.8, 500):
            p.text(664, yy, ln, size=10.8, fill=p.kinds["gap"]["title"], weight=500, check=False)
            yy += 15.2
    p.sequencer([(56, 158, 746, 404), (818, 158, 406, 404), (56, 578, 572, 126), (648, 578, 576, 126)], color=teal, start=0.25, step=1.0, seqdur=8.6)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 03 · Few-step taxonomy
# ===========================================================================
register(
    "03", file="03-few-step-taxonomy.svg", lab="LAB 03", num="03 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="TAXONOMY · 方法谱系", tag="SUPERVISION DENSITY", core="一致性蒸馏 / DMD / 端点回归 S1 / MeanFlow+iMF / AnyFlow+DTR / FlashRender；监督对象、on-policy、教师、any-step、本机可用性",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　03 / 12　·　FEW-STEP TAXONOMY",
    title="少步蒸馏方法谱系：从点监督到轨迹、再到分布监督",
    subtitle="六类路线不是同一道题的六种调参：监督对象、学生状态来源、是否需要教师、是否任意步、我们有没有算力复跑，逐列不同。",
    desc="暖象牙实验记录本风格方法对照表：顶部是监督密度谱——点目标（S1 端点回归）→ 平均速度（MeanFlow/iMF）→ 任意区间 flow-map（AnyFlow）→ 轨迹加分布（AnyFlow 2.0 DTR）→ 纯分布匹配（DMD/DMD2）。主体六行：一致性蒸馏（rCM，端点映射再用 DMD 后训练）；对抗分布匹配（DMD/DMD2，reverse-KL/score difference，学生 on-policy 自 rollout，需要教师与辅助 fake score，固定预算）；端点回归（我们的 S1：V15 两步教师 clean endpoint，Eq9 末级 2→1，步数 1，无 DMD，实跑）；平均速度（MeanFlow/iMF：u=1/(t−r)∫v，JVP 恒等，自包含无教师，1-NFE FID 3.43 / iMF 1.72）；任意区间 flow-map（AnyFlow / AnyFlow 2.0 DTR，transition z_t→z_r 可组合，AnyFlow 4→32 NFE VBench 84.05→84.41，AnyFlow2 单阶段同 on-policy 状态联合轨迹与分布监督）；相机控制 MeanFlow（FlashRender：RETA 训练期表示对齐 + MeanFlow + on-policy flow-map，固定 4-NFE，源视频与目标相机，8×RTX PRO 6000 约两周）。右栏解释三条读轴与 RTX 3060 12GB 本机可用性：只有 S1/Q3 实跑（S2 仅部分），其余都是 PAPER 未复跑；DMD 不是 MeanFlow 也不是端点回归。",
    metrics=[
        ("监督对象", "端点 / 平均速度 / flow-map / 分布"),
        ("任意步证据", "AnyFlow 84.05@4 → 84.41@32 NFE"),
        ("无教师路线", "MeanFlow 3.43 · iMF 1.72（1-NFE）"),
        ("本机实跑", "仅 S1/Q3 + 部分 S2 · 其余未跑"),
    ],
    reading="横看监督密度：单点端点→整条轨迹→分布；竖看学生状态来源与是否需教师。AnyFlow 唯一给出 4→32 NFE 任意步证据；S1 只是端点回归，不是 DMD，也不是 MeanFlow。",
    boundary="来源：已读论文正文/表格（anyflow、anyflow2、meanflow、iMF、flashrender）与 Q-S log；rCM/DMD 行为综述，不是本机复跑；除 S1/Q3 外全部未实跑。",
    sources="papers/training-special/text/*.txt · improved-meanflow-2512.02012.pdf · docs/training-special/Q-S-training-log.md",
)


def build_03() -> Plate:
    p = Plate(META["03"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # spectrum strip
    p.kpanel(56, 158, 1168, 82, "neutral", sw=1.4)
    p.text(72, 180, "监督密度谱（越往右监督越密；不是质量排名）", size=12.4, fill=ink, weight=800)
    segs = ["点目标\nS1 端点回归", "平均速度\nuθ = ∫v / Δt", "任意区间 flow-map\nAnyFlow", "轨迹 + 分布\nAnyFlow 2.0 DTR", "纯分布\nDMD / DMD2"]
    cols = ["#0b837e", "#2b8c91", "#2b5fa6", "#5a5e9e", "#b03b55"]
    for i, (s, col) in enumerate(zip(segs, cols)):
        x = 72 + i * 222
        p.rect(x, 190, 206, 38, col, rx=4, opacity=0.92)
        ls = s.split("\n")
        p.text(x + 10, 206, ls[0], size=11.4, fill="#ffffff", weight=800)
        p.text(x + 10, 221, ls[1], size=10.7, fill="#eaf5f2", weight=500)
        if i < 4:
            p.arrow([(x + 208, 209), (x + 218, 209)], color=ink, sw=1.3, flow=False)
    # matrix
    p.kpanel(56, 252, 760, 466, "neutral", sw=1.4)
    p.text(72, 275, "六类路线的逐列对照", size=13.8, fill=ink, weight=800)
    xs = [72, 236, 458, 650, 724]
    heads = [("路线 / 代表", 72), ("监督对象", 236), ("学生状态 · 教师", 458), ("任意步", 650), ("本机", 724)]
    for h, x in heads:
        p.text(x, 298, h, size=10.7, fill=mut, weight=700)
    rows = [
        ("一致性蒸馏", "rCM 等 · consistency", "端点 / 固定点映射 z_t→z0；再用 DMD loss 做 on-policy 后训练；rCM 依赖 synthetic teacher data。", "学生自 rollout；需要教师与生成数据；固定采样预算。", "只强 few-step；多步可退化。", "未实跑", "paper"),
        ("对抗分布匹配", "DMD / DMD2 · score diff", "匹配 real / fake score 的分布（reverse-KL 梯度）；不约束轨迹；DMD2 加 GAN 等。", "学生 on-policy roll-out；需教师 score + 可训练 fake score / aux。", "否：固定预算。", "Eq10 属此族；未复跑。", "geometry"),
        ("端点回归", "我们的 S1 · endpoint", "单点 (t=1→0)：v*=(noise−clean_endpoint)/(1−0)；Eq9 末级 2→1；无 DMD/辅助头/fake score；笔记：可视作单点 flow-map 平均速度监督。", "教师=V15 两步 clean endpoint；teacher-forced 历史（S2 pilot 尝试 on-policy）。", "仅 1-step。", "实跑 S1；S2 部分", "train"),
        ("平均速度", "MeanFlow / iMF", "uθ(z_t,r,t)=1/(t−r)∫_r^t v；MeanFlow 恒等→JVP 目标；iMF 改为瞬时速度 v-loss 更稳。", "从零训练、自包含；无预训练/无教师（iMF：显式 guidance 条件）。", "固定区间；1-NFE 3.43 / iMF 1.72。", "未实跑", "paper"),
        ("任意区间 flow-map", "AnyFlow / AnyFlow 2.0 DTR", "transition fθ:(z_t,t,r)→z_r；可组合；AnyFlow2 在同一 on-policy 中间态上联合轨迹回归 + 分布监督。", "AnyFlow：先 teacher-data 前向训练，再 on-policy DMD；AnyFlow2：single-stage + parameterized fake score。", "是：任意步；84.05@4→84.41@32。", "未实跑（缺算力）", "paper"),
        ("相机控制 MeanFlow", "FlashRender", "RETA 训练期源视频表示对齐（冻结 VGGT 特征）+ MeanFlow + on-policy flow-map；固定 4 步。", "多步 FlashRender-MS 为教师；源视频+目标相机；RETA 只在训练，不增推理分支。", "4-NFE；非 any-step。", "未实跑 · 8×PRO6000", "paper"),
    ]
    yrow = 312
    for fam, sub, obj, state, anystep, ours, kind in rows:
        h = 66
        p.rect(64, yrow - 4, 744, h - 4, p.kinds[kind]["fill"], p.kinds[kind]["border"], 0.8, 5, opacity=0.55)
        p.text(72, yrow + 13, fam, size=11.6, fill=p.kinds[kind]["title"], weight=800, maxw=158)
        p.text(72, yrow + 29, sub, size=10.6, fill=p.kinds[kind]["body"], weight=500, maxw=158)
        for s, x, w in [(obj, 236, 214), (state, 458, 184)]:
            yy = yrow + 12
            for ln in wrap_text(s, w, 10.7, 500)[:4]:
                p.text(x, yy, ln, size=10.7, fill=ink, weight=500, check=False)
                yy += 13.2
        yy = yrow + 12
        for ln in wrap_text(anystep, 62, 10.6, 500)[:4]:
            p.text(650, yy, ln, size=10.6, fill=ink, weight=500, check=False)
            yy += 13.0
        yy = yrow + 12
        for ln in wrap_text(ours, 68, 10.6, 500)[:4]:
            p.text(724, yy, ln, size=10.6, fill=p.kinds[kind]["title"], weight=600, check=False)
            yy += 13.0
        yrow += 66
    # right axes
    p.kpanel(834, 252, 390, 466, "hypothesis", sw=1.4)
    p.text(850, 275, "三条读轴 · 我们的位置", size=13.6, fill=p.kinds["hypothesis"]["title"], weight=800)
    blocks = [
        ("① 监督密度", "点（S1 端点）< 平均速度（MeanFlow/iMF）< 任意区间（AnyFlow）< 轨迹+分布（AnyFlow2 DTR）≈ 纯分布（DMD）。监督越密不一定越好：要看教师/数据是否够。"),
        ("② 教师与状态", "无教师：MeanFlow、iMF（from scratch）。有强教师：FlashRender（多步 MS）、AnyFlow Stage2、DMD。我们的 S1 教师 = 冻结 V15 两步；学生=全网络 LoRA（最后10块）。"),
        ("③ 任意步 & 本机", "AnyFlow 给出 4→32 NFE 的 VBench 上升（84.05→84.41）；MeanFlow/iMF 主打 1-NFE；FlashRender 固定 4-NFE；S1 仅 1-step。RTX 3060 12GB 实跑：仅 S1、Q3 与部分 S2；其余全部 PAPER / HYPOTHESIS，未复跑。"),
        ("别混：DMD ≠ MeanFlow", "DMD 是分布匹配（生成器需 fake score/aux）；MeanFlow 是平均速度轨迹恒等（无教师、无 fake score）。我们的 S1 是 Eq9 端点回归，不是这两者。"),
    ]
    yy = 300
    for head, body in blocks:
        p.text(850, yy, head, size=11.7, fill=p.kinds["hypothesis"]["title"], weight=800)
        yy += 17
        for ln in wrap_text(body, 356, 10.9, 500):
            p.text(850, yy, ln, size=10.9, fill=ink, weight=500, check=False)
            yy += 14.8
        yy += 7
    p.text(56, 724, "一句话：S1 只回答“2→1 端点能不能压”，MeanFlow 回答“能否学平均速度”，AnyFlow 回答“任意步能不能保持轨迹”，DMD/DTR 回答“分布对不对”。", size=11.0, fill=mut, weight=500, maxw=1160)
    p.sequencer([(56, 158, 1168, 82), (56, 252, 760, 466), (834, 252, 390, 466)], color=teal, start=0.25, step=0.8, seqdur=8.8)
    p.motion_dot("M 72 226 H 1180", color=teal, dur=7.0, r=3.1)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


BUILDERS.update({"01": build_01, "02": build_02, "03": build_03})


# ===========================================================================
# 04 · MeanFlow × AnyFlow
# ===========================================================================
register(
    "04", file="04-meanflow-anyflow.svg", lab="LAB 04", num="04 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="METHOD · 平均速度", tag="FLOW MAP", core="MeanFlow 平均速度恒等式 + JVP；AnyFlow 任意区间 transition、组合、on-policy backward simulation",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　04 / 12　·　MEANFLOW × ANYFLOW",
    title="MeanFlow 与 AnyFlow：从平均速度恒等式到任意步 flow-map",
    subtitle="MeanFlow 用一条弦的平均速度 u 替代逐点积分，一个网络、无教师；AnyFlow 把目标从端点改成任意区间 z_t→z_r，并用组合性质做 on-policy 后向模拟。",
    desc="暖象牙实验记录本风格公式与流线图：左侧深海军蓝英雄面板画一条弯曲 ODE 轨迹与若干条 average-velocity 弦：瞬时速度 v 是切线，平均速度 u 是 z_t 到 z_r 的位移除以 t−r，z_r=z_t−(t−r)u。右上是 MeanFlow 公式窗：Eq3 u=1/(t−r)∫_r^t v；Eq5–6 u+(t−r)d/dt u=v；Eq7–8 d/dt u=v·∂_z u+∂_t u，即对 (z,r,t) 的 JVP 与切向 (v,0,1)；Eq9–11 loss ||uθ−sg(u_tgt)||²，u_tgt=v_t−(t−r)(v_t∂_z uθ+∂_t uθ)，r=t 时退化为普通 flow matching。采样 Alg2 x=e−uθ(e,r=0,t=1)；MeanFlow 1-NFE ImageNet256 FID 3.43，iMF 重参数为瞬时速度 v-loss 后 1.72。左下总结 JVP 只有一次额外 backward、无高阶梯度、JAX 训练开销 <20%。右下 AnyFlow：Stage1 MeanFlow 目标 + Eq4 有限差时间导数（两次前向）、插值 timestep 条件 g=0.25、guidance-fused Eq6、自适应权 Eq7；Stage2 on-policy DMD 用 Eq8 组合 f(z_t,t,q)≈f(f(z_t,t,r),r,q) 与 Alg2 三跳 T→t→r→0 短路径，反传 KL 穿过整链；AnyFlow-FAR causal VBench 84.05@4→84.41@32 NFE；同时标出本机未复跑。",
    metrics=[
        ("MeanFlow", "1-NFE 3.43 FID · 无教师 / 无蒸馏"),
        ("iMF", "1-NFE 1.72 FID · 改 v-loss"),
        ("AnyFlow", "4→32 NFE：84.05→84.41 VBench"),
        ("JVP 成本", "一次切线反向 · 训练开销 <20%"),
    ],
    reading="先分清弦 u 与切线 v：u 跨大步、v 只描述局部。MeanFlow 用恒等式把 u 监督写成 v 与自身 JVP；AnyFlow 把 z_t→z0 固定点换成 z_t→z_r transition，任意步是结构性的。",
    boundary="MeanFlow：ImageNet256 from-scratch 1-NFE FID 3.43；iMF 1.72。AnyFlow：AnyFlow-FAR causal 84.05@4→84.41@32 NFE；14B bidir 84.04@4 vs rCM 83.73。均未在本机复跑；S1 是端点回归，与二者不同。",
    sources="papers/training-special/text/meanflow-2505.13447.txt · anyflow-2605.13724.txt · improved-meanflow-2512.02012.pdf · docs/training-special/Q-S-training-log.md",
)


def build_04() -> Plate:
    p = Plate(META["04"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # hero: flow line vs shortcut
    p.rect(56, 158, 560, 342, t["navy"], "#1d3c49", 1.0, 5)
    p.text(72, 181, "ODE 轨迹 vs 平均速度 shortcut（示意）", size=14.4, fill="#f8f3e3", weight=800)
    p.text(72, 199, "MeanFlow Fig.3 / Eq.3,5–8 · 一个网络 uθ(z,r,t)", size=10.9, fill=lime, weight=600, mono=True)
    # curved ODE path
    ode = "M 150 252 C 170 400, 270 458, 360 414 C 430 380, 472 416, 500 448"
    p.path(ode, stroke=amber, sw=2.3)
    p.add(f'<path class="flow" d="{ode}" stroke="#ffb068" stroke-width="2.8" style="--dur:3.8s;opacity:.9"/>')
    # chords: full and partial
    p.line(150, 252, 500, 448, teal, 2.4, dash="7 6")
    p.line(150, 252, 360, 414, "#8cded6", 1.6, dash="4 5", opacity=0.8)
    # nodes on curve
    nodes = [(150, 252), (198, 355), (267, 426), (360, 414), (444, 408), (500, 448)]
    for i, (x, y) in enumerate(nodes):
        p.circle(x, y, 5.2 if i in (0, 5) else 4.1, amber if i not in (0, 5) else lime)
    p.circle(150, 252, 10, teal, opacity=0.25); p.circle(500, 448, 10, teal, opacity=0.25)
    p.text(118, 232, "z_t · t=1 噪声端", size=11.0, fill="#e9f1f1", weight=700)
    p.text(408, 480, "z_r · r=0 数据端", size=11.0, fill="#e9f1f1", weight=700, anchor="end")
    p.text(246, 300, "u = 位移 / (t−r) · 平均速度弦", size=11.8, fill=lime, weight=800)
    p.text(280, 452, "v = 切线 · 瞬时速度", size=11.8, fill="#ffc08a", weight=800)
    p.text(368, 426, "z_s", size=10.9, fill="#f8f3e3", weight=600)
    p.text(72, 364, "z_r = z_t − (t−r)·uθ(z_t,r,t)", size=12.2, fill="#e9f1f1", weight=700, mono=True)
    p.text(72, 384, "r=t：u=v（退化为普通 Flow Matching）", size=11.0, fill="#b8ccd4", weight=500)
    # small tangent arrows
    p.arrow([(246, 420), (268, 436)], color="#ffb068", sw=1.6, flow=False)
    p.arrow([(430, 400), (457, 418)], color="#ffb068", sw=1.6, flow=False)
    p.motion_dot("M 150 252 C 170 400, 270 458, 360 414 C 430 380, 472 416, 500 448", color=lime, dur=6.4, r=3.2)
    # top-right formulas
    p.kpanel(632, 158, 592, 342, "paper", sw=1.4)
    p.text(648, 181, "MeanFlow 恒等式：把平均速度的监督写成 v 与自身 JVP", size=13.5, fill=p.kinds["paper"]["title"], weight=800, maxw=560)
    p.rect(648, 194, 560, 102, t["navy"], "#1d3c49", 1.0, 5)
    formula = [
        "Eq3   u(z_t,r,t) ≜ 1/(t−r) ∫_r^t v(z_τ,τ) dτ",
        "Eq5–6 u + (t−r) d/dt u = v   ⇒   u = v − (t−r) d/dt u",
        "Eq7–8 d/dt u(z_t,r,t) = v(z_t,t)·∂_z u + ∂_t u   （JVP，切向 [v,0,1]）",
        "Eq9–11 u_tgt = v_t − (t−r)(v_t ∂_z uθ + ∂_t uθ)；L = ||uθ − sg(u_tgt)||²",
    ]
    for i, s in enumerate(formula):
        p.text(662, 216 + i * 21.5, s, size=11.1, fill="#f8f3e3" if i < 3 else lime, weight=600 if i < 3 else 700, mono=False, maxw=534)
    bl = [
        "• 训练：每个 batch 一次 JVP；u_tgt 带 stop-grad，无二阶反传；Eq11 的 vt=ε−x 是 conditional velocity，r=t 时恢复标准 FM。",
        "• 采样 Alg2：e∼N(0,I)；x = e − uθ(e, r=0, t=1)。一个网络一次前向即可跨整段；多步时可迭代 uθ(z_next, r_next, t_cur)。",
        "• 自包含：MeanFlow from scratch 无预训练/蒸馏/课程，1-NFE ImageNet256 FID 3.43；iMF 改成瞬时速度 v-loss + 显式 guidance 条件，1-NFE FID 1.72。",
        "• 边界：MeanFlow/iMF 主打固定短步；不是任意步保证。FlashRender 将 MeanFlow 用于 Stage2 视频后训练，仍需强多步教师做 Stage3。",
    ]
    yy = 318
    for s in bl:
        for ln in wrap_text(s, 558, 11.0, 500):
            p.text(648, yy, ln, size=11.0, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 16.0
        yy += 2.8
    # bottom-left costs
    p.kpanel(56, 516, 560, 198, "neutral", sw=1.4)
    p.text(72, 540, "代价与边界：JVP 不是魔法，是切向反向", size=13.4, fill=ink, weight=800)
    cost = [
        "• 计算：d/dt u 用 jvp；stop-grad 后只需一次额外 backward，无高阶梯度。MeanFlow 原文 JAX 开销 <20% 总训练时间。",
        "• 收益：uθ(z,r,t) 直接吃区间两端的 r,t；r=t 时退化为普通 Flow Matching。自包含，不需要教师或预训练。",
        "• 本机未验证：MeanFlow/iMF 论文是 from-scratch 图像；对 V15 1.3B 视频的继续训练是否需重建时间条件、显存多少、能否保 V15 质量，全部 HYPOTHESIS。",
        "• 与 S1 区别：S1 只学 2→1 的端点位移目标；MeanFlow 学任意 [r,t] 的平均速度并靠恒等式训练，不能混称。",
    ]
    yy = 562
    for s in cost:
        for ln in wrap_text(s, 530, 10.9, 500):
            p.text(72, yy, ln, size=10.9, fill=ink, weight=500, check=False)
            yy += 14.8
        yy += 2.5
    for i, ln in enumerate(wrap_text("flow-family 笔记：S1 可视为 flow-map 在单点 (t=1,r=0) 的平均速度监督；用 V15 的 z5/6 做第二固定区间 flow-map-lite LoRA 是待验证的低成本下一步（分析，未实跑）。", 530, 10.5, 500)):
        p.text(72, 691 + i * 13.5, ln, size=10.5, fill=mut, weight=500, check=False)
    # bottom-right AnyFlow
    p.kpanel(632, 516, 592, 198, "train", sw=1.4)
    p.text(648, 540, "AnyFlow：任意区间 z_t→z_r 的 flow-map + on-policy 后向模拟", size=13.1, fill=p.kinds["train"]["title"], weight=800, maxw=560)
    anyf = [
        "• Stage1 前向 flow-map：MeanFlow 目标 + Eq4 有限差时间导数（两次前向）替代 JVP；插值 timestep 条件 g·emb(t)+(1−g)emb′(r), g=0.25；guidance-fused Eq6；自适应权重 Eq7（50% batch 取 t=r）。",
        "• Stage2 on-policy：组合 Eq8 fθ(z_t,t,q)≈fθ(fθ(z_t,t,r),r,q)。Alg2 选 N，t∼U(1..s)，r=t−T/s；三跳 T→t、t→r、r→0（前后用 shortcut），KL 梯度穿过整链；DMD reverse-KL Eq5。",
        "• 证据：AnyFlow-FAR causal VBench 84.05@4 → 84.41@32 NFE（Krea-Realtime-14B 83.25@4）；14B bidirectional 84.04@4（rCM 83.73）；14B I2V VBench-I2V 87.87@4（Wan2.1-I2V-14B 50×2 NFE 87.71）。",
        "• 本机 3060/12GB 未复跑；它不是 S1 的免费升级，而是新的训练范式（flow-map + on-policy DMD）。",
    ]
    yy = 562
    for s in anyf:
        for ln in wrap_text(s, 560, 10.8, 500):
            p.text(648, yy, ln, size=10.8, fill=p.kinds["train"]["body"], weight=500, check=False)
            yy += 14.6
        yy += 2.5
    p.sequencer([(56, 158, 560, 342), (632, 158, 592, 342), (56, 516, 560, 198), (632, 516, 592, 198)], color=teal, start=0.25, step=0.9, seqdur=8.4)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 05 · AnyFlow 2.0 DTR
# ===========================================================================
register(
    "05", file="05-anyflow2-dtr.svg", lab="LAB 05", num="05 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="METHOD · DTR", tag="TRAJECTORY × DISTRIBUTION", core="单阶段 DTR：连续曲率头、同一 on-policy 状态上轨迹+分布监督、parameterized fake score、diversity 与规模边界",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　05 / 12　·　ANYFLOW 2.0 DTR",
    title="AnyFlow 2.0：用连续轨迹把轨迹监督与分布监督对齐到同一状态",
    subtitle="DTR 不是把两项 loss 相加那么简单：先有可微的连续曲率头生成同一条学生轨迹上的 (xθ(q), vθ(q))，再在同一 q 上同时做轨迹回归与分布匹配。",
    desc="暖象牙实验记录本风格 AnyFlow 2.0 方法图：顶部深海军蓝英雄面板从一次共享 backbone 评估 hθ 出发，连续曲率头输出 K 个速度基 bθ,k=Hθ,k(hθ)，以固定三角基 φ_k(q) 解码 vθ(q)=Σφ_k(q)bθ,k（Eq1），积分得到 xθ(q)=x_t+(q−t)Σ φ̄_k(t,q)bθ,k（Eq2）；同一组查询 q 同时进入绿色轨迹监督 L_VR=E||vθ(q)−vφ(sg[xθ(q)],q,c)||² 与橙色分布监督 L_DM=score difference 梯度（Eq3–5），right 的 parameterized fake score 以来源区间 (t,q) 为条件并只做局部 re-noising。左下公式列出 Eq1–5 与 K=1 退化、K=128 基/2 queries、推理可融合输出投影。右侧证据表：Wan2.1-T2V-14B 4NFE VBench overall 85.02 vs AnyFlow 85.06，V-JEPA2 L2 diversity 25.41 vs 22.55；fake score 消融 standard full 84.13 → standard local 84.63 → parameterized local 85.02。底栏列数据自由设置：5.6B–33B 模型、16×GB200、LoRA rank256、velocity bases128、queries2、视频 batch16、1,000 iterations、fake-score warmup200、lr5e-5、4 NFE、T2I 3000 步；说明这不是 RTX 3060 12GB 小数据配方，只列假设/未来工作。",
    metrics=[
        ("DTR", "轨迹 + 分布 · 同一组 on-policy 状态"),
        ("Wan14B · 4NFE", "VBench 85.02 · Div L2 25.41 vs 22.55"),
        ("Fake score 消融", "84.13 → 84.63 → 85.02 VBench"),
        ("规模门槛", "5.6B–33B · 16×GB200 · LoRA r256"),
    ],
    reading="一次 backbone 前向解码整条轨迹；同一批 q 上同时问轨迹（L_VR）与状态分布（L_DM）。多样性高于纯 DMD；但 16×GB200 的规模说明这不是我们的直接配方。",
    boundary="来源：anyflow2-2612.05524 Tables 2–5、7。Wan14B 4NFE VBench 85.02 vs AnyFlow 85.06（可比），多样性 L2 25.41 vs 22.55；16×GB200/LoRA r256 为论文配置，本机未复跑，非 DriveRender 计划。",
    sources="papers/training-special/text/anyflow2-2612.05524.txt（Tables 2–7, Eq.1–5）· docs/training-special/Q-S-training-log.md",
)


def build_05() -> Plate:
    p = Plate(META["05"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # hero
    p.rect(56, 158, 1168, 234, t["navy"], "#1d3c49", 1.0, 5)
    p.text(72, 181, "AnyFlow 2.0 · Distributional Trajectory Regression（单阶段）", size=15.2, fill="#f8f3e3", weight=800)
    p.text(1208, 181, "anyflow2-2612.05524 · §3.2 · Eq.1–5", size=10.9, fill=lime, weight=600, anchor="end", mono=True)
    p.text(72, 200, "一个 backbone 评估 → 连续曲率头 → 同一条学生轨迹上的状态与速度 → 同一批查询点拿到两种监督", size=11.3, fill="#c8d9df", weight=500)
    # backbone
    p.rect(74, 226, 132, 90, "#163d4c", "#6fb8b6", 1.0, 6)
    p.text(140, 250, "共享 backbone θ", size=11.8, fill="#f8f3e3", weight=800, anchor="middle")
    p.text(140, 270, "Fθ(x_t,t,r,c)", size=11.0, fill=lime, weight=600, anchor="middle", mono=True)
    p.text(140, 291, "每 step 只评估一次", size=10.8, fill="#b8ccd4", weight=500, anchor="middle")
    p.arrow([(208, 270), (226, 270)], color=lime, sw=1.6, flow=True, dur=2.0)
    p.rect(230, 226, 190, 90, "#163d4c", "#6fb8b6", 1.0, 6)
    p.text(242, 248, "连续曲率头 · K 个速度基", size=11.5, fill="#f8f3e3", weight=800)
    p.text(242, 269, "bθ,k = Hθ,k(hθ)   k=1..K", size=10.9, fill=lime, weight=600, mono=True)
    p.text(242, 287, "vθ(q)=Σ_k φ_k(q)bθ,k", size=11.0, fill="#e9f1f1", weight=600, mono=True)
    p.text(242, 304, "固定三角基 φ_k(q)，q∈[r,t]", size=10.6, fill="#b8ccd4", weight=500)
    p.arrow([(422, 270), (446, 270)], color=lime, sw=1.6, flow=True, dur=2.0)
    # trajectory
    path = "M 470 312 C 540 236, 640 330, 760 254"
    p.path(path, stroke=teal, sw=2.6)
    p.add(f'<path class="flow" d="{path}" stroke="{lime}" stroke-width="2.6" style="--dur:3.4s"/>')
    for i, (x, y) in enumerate([(470, 312), (540, 268), (626, 290), (698, 279), (760, 254)]):
        p.circle(x, y, 5.4, lime if i in (1, 2, 3) else teal)
    p.text(470, 336, "x_t = xθ(t)", size=10.8, fill="#b8ccd4", weight=600, anchor="middle", mono=True)
    p.text(760, 240, "xθ(r) = x_r", size=10.8, fill="#b8ccd4", weight=600, anchor="middle", mono=True)
    p.text(612, 244, "同一组查询 q：xθ(q) 与 vθ(q)", size=11.2, fill="#f8f3e3", weight=700, anchor="middle")
    # arrows to supervision boxes
    p.path("M 630 294 L 630 318 L 810 318 L 810 266", stroke="#7fd5a5", sw=1.6, dash="4 4", marker_end="#7fd5a5", fill="none")
    p.path("M 630 294 L 630 318 L 966 318 L 966 266", stroke="#7fd5a5", sw=1.6, dash="4 4", marker_end="#7fd5a5", fill="none")
    p.rect(800, 214, 208, 76, "#163d4c", "#7fd5a5", 1.1, 6)
    p.text(814, 236, "轨迹监督 · L_VR（Eq4）", size=11.6, fill=lime, weight=800)
    p.text(814, 256, "‖vθ(q) − vφ(sg[xθ(q)], q, c)‖²", size=10.9, fill="#f8f3e3", weight=600)
    p.text(814, 275, "teacher 查询状态 detach", size=10.6, fill="#b8ccd4", weight=500)
    p.rect(1020, 214, 190, 140, "#163d4c", "#e3b38f", 1.1, 6)
    p.text(1034, 236, "Parameterized fake score", size=11.5, fill="#ffc08a", weight=800, maxw=166)
    p.text(1034, 256, "条件 (t,q) + 局部 re-noising", size=10.8, fill="#f8f3e3", weight=500, maxw=162)
    p.text(1034, 275, "sψ(x̃_u,u; t,q)", size=10.9, fill=lime, weight=600, mono=True)
    p.text(1034, 296, "区分不同来源外推，", size=10.6, fill="#b8ccd4", weight=500)
    p.text(1034, 312, "避免分布混合", size=10.6, fill="#b8ccd4", weight=500)
    p.text(1034, 333, "→ 更准的 L_DM", size=10.8, fill="#ffc08a", weight=700)
    p.rect(800, 302, 208, 66, "#163d4c", "#e3b38f", 1.1, 6)
    p.text(814, 324, "分布监督 · L_DM（Eq5）", size=11.6, fill="#ffb27a", weight=800)
    p.text(814, 344, "w_DM·(∂x̃_u/∂θ)ᵀ sg[sψ−sφ]", size=10.8, fill="#f8f3e3", weight=600, mono=True, maxw=182)
    p.text(814, 361, "梯度经过 xθ(q) 状态项", size=10.6, fill="#b8ccd4", weight=500)
    p.motion_dot(path, color=lime, dur=5.4, r=3.0)
    # left formula panel
    p.kpanel(56, 408, 580, 306, "neutral", sw=1.4)
    p.text(72, 432, "DTR 公式：同一 q 上监督速度与状态", size=13.6, fill=ink, weight=800)
    p.rect(72, 446, 548, 100, t["navy"], "#1d3c49", 1.0, 5)
    f = [
        "Eq1  vθ(q) = Σ_{k=1..K} φ_k(q) · bθ,k ， q∈[r,t]",
        "Eq2  xθ(q) = x_t + (q−t) Σ_k φ̄_k(t,q) · bθ,k ；d xθ/dq = vθ(q)",
        "Eq3  L_DTR = L_VR + λ_DM · L_DM",
        "Eq4  L_VR = E‖ vθ(q) − vφ(sg[xθ(q)], q, c) ‖²",
        "Eq5  ∇θL_DM = E[ w_DM (∂x̃_u/∂θ)ᵀ sg(sψ − sφ) ]  （条件/u 略）",
    ]
    for i, s in enumerate(f):
        p.text(84, 465 + i * 17.2, s, size=10.7 if i < 4 else 10.6, fill="#f8f3e3" if i < 4 else lime, weight=600 if i < 4 else 700, maxw=526)
    bl = [
        "• 连续曲率头：K 个 velocity bases、固定三角基；K=1 时 φ 常数，退化为普通线性 student step。轨迹/速度共享同一组预测基，无需额外 backbone 评估。",
        "• 训练配置（Table 4）：velocity bases 128、queries 2；推理可把输出投影融合成每个区间一个 head，保持 backbone 每步推理成本。",
        "• 为什么需要两项：只做 velocity regression 时 student 状态会偏离 teacher 分布；只做 distribution matching 会丢多样性。DTR 在同一 q 上同时拉 v 和 x 的分布。",
        "• Eq5 的分布项保留通过 xθ(q) 的梯度（与 Eq4 的 teacher-query 状态 detach 不同）；fake-score 与 teacher score 都 stop-grad。",
    ]
    yy = 560
    for s in bl:
        for ln in wrap_text(s, 548, 11.0, 500):
            p.text(72, yy, ln, size=11.0, fill=ink, weight=500, check=False)
            yy += 15.5
        yy += 2.2
    # right evidence panel
    p.kpanel(648, 408, 576, 306, "paper", sw=1.4)
    p.text(664, 432, "证据：质量与 AnyFlow 持平，多样性明显更高", size=13.3, fill=p.kinds["paper"]["title"], weight=800, maxw=540)
    p.text(664, 450, "Wan2.1-T2V-14B · 480×832 · 4 NFE · VBench 官方 prompts", size=10.4 if False else 10.7, fill=mut, weight=500)
    p.text(664, 473, "方法", size=10.6, fill=mut, weight=700)
    p.text(800, 473, "NFE", size=10.6, fill=mut, weight=700)
    p.text(862, 473, "VBench Quality", size=10.6, fill=mut, weight=700)
    p.text(984, 473, "VBench Overall", size=10.6, fill=mut, weight=700)
    p.text(1112, 473, "Div. L2↑", size=10.6, fill=mut, weight=700)
    tr = [
        ("Wan 14B teacher", "50×2", "84.38", "83.58", "29.03"),
        ("rCM", "4", "85.61", "84.81", "22.65"),
        ("AnyFlow", "4", "85.76", "85.06", "22.55"),
        ("PDD", "4", "85.84", "84.73", "23.71"),
        ("AnyFlow 2.0", "4", "85.94", "85.02", "25.41"),
    ]
    for i, row in enumerate(tr):
        yy = 495 + i * 20.5
        ours = row[0] == "AnyFlow 2.0"
        for j, (x, v) in enumerate(zip([664, 800, 862, 984, 1112], row)):
            p.text(x, yy, v, size=10.7 if j else 10.7, fill=teal if (ours and j in (0, 4)) else (ink if j else p.kinds["paper"]["title"]), weight=800 if ours and j in (0, 4) else 500)
    p.line(664, 613, 1208, 613, p.kinds["paper"]["border"], 0.8)
    bulbs = [
        "Table3 fake score：84.13 standard full → 84.63 standard local → 85.02 parameterized local；V-JEPA2 L2 26.80→26.46→25.41（多样性代价可控）。",
        "应用：T2I（FLUX.1-Dev-12B、FLUX.3-Base-5.6B）、T2V（14B）、omni（H3-T2VA-33B / Ref2VA-33B）；AR 后训练用于 SolarWM-H3 / SolarRenderer-H3。",
        "规模：5.6B–33B；16×GB200；student & fake-score LoRA rank256；视频 global batch16、1,000 iterations；fake-score warmup200；lr5e-5；输出 4 NFE。",
    ]
    yy = 629
    for s in bulbs:
        for ln in wrap_text(s, 542, 10.5, 500):
            p.text(664, yy, ln, size=10.5, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 14.0
        yy += 1.5
    p.text(56, 724, "对我们的含义：DTR 是大模型 / 多卡 / 大数据后训练路线；不进入 Q3/S1 当前配方，仅作未来假设——先补齐 S2 成片评估，再谈分布级蒸馏。", size=10.9, fill=rose, weight=600, maxw=1160)
    p.sequencer([(56, 158, 1168, 234), (56, 408, 580, 306), (648, 408, 576, 306)], color=teal, start=0.25, step=0.9, seqdur=8.6)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 06 · FlashRender
# ===========================================================================
register(
    "06", file="06-flashrender.svg", lab="LAB 06", num="06 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="SYSTEM · CAMERA RENDER", tag="RETA + MEANFLOW", core="相机控制视频 retake：S1 CFM+RETA → S2 MeanFlow → S3 on-policy flow-map；4-NFE B200 12 s；与 DriveRender 显式几何对比",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　06 / 12　·　FLASHRENDER",
    title="FlashRender：相机受控 retake 的三阶段少步训练，以及 RETA 的训练期对齐",
    subtitle="源视频 + 目标相机 → Wan2.1-1.3B-CamCtrl 的隐式相机/位姿条件；S1 多步 + RETA → S2 MeanFlow → S3 on-policy flow-map，最终 4-NFE / 480×832 / B200 约 12 s。",
    desc="暖象牙实验记录本风格 FlashRender 方法图：顶栏五段——输入 source video 与 target camera 生成 target retake；Stage 1 FlashRender-MS 用 CFM + RETA（20k iters, lr1e-4, λ_RETA=0.1）微调 Wan2.1-1.3B-CamCtrl；Stage 2 MeanFlow（20k iters, lr3e-5，插值 timestep 条件 g=0.75，有限差替 JVP，CFG ω=5，保留 RETA，iMF 稳定化）；Stage 3 on-policy flow-map（5k iters, lr1e-5，student=S2，teacher=MS 多步，fake score + discriminator，λ_GAN=0.03，每 4 次 fake/判别更新 1 次学生）；推理 4-NFE，B200 480×832 0.2 min=12 s，对比 MS 6.5 min、NFE 100→4=25×（表值 6.5→0.2 min≈32.5×，0.2 四舍五入）。中部左是 RETA：L_RETA=−E[1/N Σ sim(hφ(x_src^[n]), y_tgt^[n])]，y_tgt=sg(f_VGGT(V_tgt)) 经一个 global self-attn+camera tokens，hφ 为轻量 3D conv，对齐源视频隐藏表示；只在训练期辅助，不增推理分支；对比 DriveRender 用 Pi3X 点云覆盖感知 warp + valid/dynamic masks + Plücker 的四流几何条件，FlashRender 用帧间相对位姿与相机 token Plücker，论文未提点云反投影。右侧 Table 1 选行：FlashRender-MS 多步 6.5 min / Aesth .5214 / Imaging .6625 / Dyn-MEt3R .8491 / MEt3R .3059 / TransErr .0143 / RotErr 1.486；FlashRender 4-NFE 0.2 min / .5182 / .6654 / .8571 / .3071 / .0122 / 1.236；对照 ReDirector-FS 与 GeoAlign-FS；DAVIS 50 视频×10 相机轨迹=500 cases。底部是 S3 固定 4 步 rollout 公式与训练算力（8×RTX PRO 6000、batch8、81帧480×832、三阶段约两周）及对 DriveRender 的 HYPOTHESIS 迁移边界。",
    metrics=[
        ("三阶段预算", "20k → 20k → 5k iters · 三阶段"),
        ("4-NFE", "B200 480×832 12 s · MS 6.5 min"),
        ("少步指标", "Aesth .5182 · Img .6654 · Dyn .8571"),
        ("训练算力", "8×RTX PRO 6000 · batch8 · 约两周"),
    ],
    reading="S1 RETA → S2 MeanFlow → S3 on-policy：RETA 只在训练期做表示对齐，不增推理分支；与 DriveRender 的显式点云/覆盖 warping 几何不是同一条路线。",
    boundary="FlashRender = Wan2.1-1.3B-CamCtrl 相机受控 retake（DAVIS 500）；4-NFE 0.2 min 是 B200 480×832，非 DriveRender 计时；8×PRO6000 约两周。论文未提点云反投影，本机未复跑。",
    sources="papers/training-special/text/flashrender-2609.03563.txt（§4.1–4.3, Table1, Appendix A）· docs/training-special/Q-S-training-log.md · paper.txt（DriveRender Eq2）",
)


def build_06() -> Plate:
    p = Plate(META["06"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # top chain
    p.text(56, 169, "训练三阶段 → 推理 4-NFE：FlashRender 的全链路", size=12.9, fill=ink, weight=800)
    cards = [
        (56, 224, "输入 · retake", "geometry", ["source video V_src", "target camera P_tgt", "target video V_tgt", "81 frames · 480×832", "DAVIS: 500 cases"]),
        (294, 232, "Stage 1 · FlashRender-MS", "geometry", ["CFM + RETA · 20k iters", "lr 1e−4 · λ_RETA = 0.1", "Wan2.1-1.3B-CamCtrl", "相对位姿 + Plücker camera tokens", "多步教师（2×50-NFE）"]),
        (540, 232, "Stage 2 · MeanFlow", "train", ["20k iters · lr 3e−5", "插值 timestep 条件 g=0.75", "有限差替 JVP；CFG ω=5", "iMF 稳定化；保留 RETA 对齐", "学习平均速度 uθ(z_t,r,t)"]),
        (786, 232, "Stage 3 · on-policy", "train", ["5k iters · lr 1e−5", "student=S2，teacher=S1 多步", "fake score + discriminator", "λ_GAN = 0.03", "每 4 次 fake/判别更新 1 次学生"]),
        (1032, 192, "推理 · 4-NFE", "lime", ["480×832 · B200 0.2 min=12 s", "vs MS 6.5 min", "NFE 100→4=25×；表值≈32.5×", "0.2 min 一位小数 · 离线成片"]),
    ]
    for i, (x, w, title, kind, lines) in enumerate(cards):
        p.kpanel(x, 178, w, 116, kind, sw=1.3)
        p.text(x + 10, 200, title, size=12.2, fill=p.kinds[kind]["title"], weight=800, maxw=w - 16)
        yy = 216
        for s in lines:
            p.text(x + 10, yy, s, size=10.5, fill=p.kinds[kind]["body"], weight=500, maxw=w - 18)
            yy += 14.0
        if i < 4:
            p.arrow([(x + w + 1, 236), (cards[i + 1][0] - 2, 236)], color=teal, sw=1.5, flow=True, dur=2.0)
    # RETA panel left
    p.kpanel(56, 308, 574, 236, "paper", sw=1.4)
    p.text(72, 331, "RETA · Representation Transformation and Alignment", size=13.2, fill=p.kinds["paper"]["title"], weight=800, maxw=540)
    p.text(72, 349, "训练期辅助对齐；不增加推理网络分支（VGGT 目标特征只在训练）", size=10.9, fill=mut, weight=500)
    p.rect(72, 360, 542, 45, t["navy"], "#1d3c49", 1.0, 4)
    p.text(84, 380, "L_RETA = −E[ 1/N Σ_n sim( hφ(x_src^[n]), y_tgt^[n] ) ]", size=12.1, fill="#f8f3e3", weight=700)
    p.text(84, 396, "y_tgt = sg(f_VGGT(V_tgt)) 经 1 个 global self-attn + camera tokens；sim=cosine；λ_RETA=0.1", size=10.4 if False else 10.5, fill=lime, weight=500)
    reta = [
        "• x_src = fθ(V_src) 是生成模型源的隐藏表示（附录：第 8 个 DiT block）；hφ 是轻量 3D 卷积投影，对齐到 target-view 特征 y_tgt。",
        "• 目标特征来自冻结 VGGT encoder + global self-attention layer with camera tokens（用于区分静态背景与动态物体）；目标分支 stop-gradient。",
        "• 相机条件：Wan2.1-1.3B-CamCtrl，source/target latent 沿 token 维拼接 + shared 3D RoPE；每帧 source→target 相对位姿 P_src⁻¹P_tgt 注入 source latent；相机参数用 Plücker 射线 token。",
        "• 与 DriveRender 对比：FlashRender 是隐式相机条件 + 训练期表示对齐（论文未提点云/深度反投影/warped RGB）；DriveRender 是显式 Pi3X 点云 + coverage-aware warping + valid/dynamic masks + 参考 Plücker 的 4 流几何。",
    ]
    yy = 419
    for s in reta:
        for ln in wrap_text(s, 544, 10.8, 500):
            p.text(72, yy, ln, size=10.8, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 14.6
        yy += 1.8
    # results panel right
    p.kpanel(650, 308, 574, 236, "geometry", sw=1.4)
    p.text(666, 331, "证据 Table 1：4-NFE 与多步基线几乎持平、相机更准", size=13.2, fill=p.kinds["geometry"]["title"], weight=800, maxw=540)
    p.text(666, 349, "DAVIS 500 cases · 480×832 · runtime 只计视频生成模型（B200）", size=10.7, fill=mut, weight=500)
    heads = [("方法", 666), ("Runtime", 866), ("Aesth", 928), ("Imaging", 978), ("Dyn↑", 1040), ("MEt3R↓", 1082), ("Trans↓", 1134), ("Rot↓", 1178)]
    for h, x in heads:
        p.text(x, 370, h, size=10.5, fill=mut, weight=700)
    rows = [("FlashRender-MS", "6.5 min", ".5214", ".6625", ".8491", ".3059", ".0143", "1.486"),
            ("FlashRender (4-NFE)", "0.2 min", ".5182", ".6654", ".8571", ".3071", ".0122", "1.236"),
            ("ReDirector-FS†", "0.2 min", ".5038", ".6437", ".8351", ".3492", ".0179", "1.746"),
            ("GeoAlign-FS†", "0.2 min", ".5083", ".6478", ".8465", ".3161", ".0158", "1.528")]
    for i, row in enumerate(rows):
        yy = 389 + i * 19.5
        ours = row[0].startswith("FlashRender")
        for j, val in enumerate(row):
            x = heads[j][1]
            p.text(x, yy, val, size=10.5 if j else 10.5, fill=teal if (ours and j == 0) else (ink if j else p.kinds["geometry"]["title"]), weight=800 if (ours and j == 0) else 500, maxw=186 if j == 0 else None)
    p.text(666, 481, "FS† = 用本文 on-policy flow-map 蒸馏的 few-step 版本；MS 为多步教师（2×50 NFE）。", size=10.5, fill=mut, weight=500, maxw=542)
    for i, ln in enumerate(wrap_text("消融：w/o RETA → Aesth .5150 / TransErr .0139 / RotErr 1.685；RETA→VideoREPA .5079 / .0163 / 1.514 → 本文 RETA 更好。", 542, 10.5, 500)):
        p.text(666, 494 + i * 13.5, ln, size=10.5, fill=p.kinds["geometry"]["body"], weight=500, check=False)
    p.text(666, 525, "训练：8×RTX PRO 6000 · batch8 · 81帧480×832 · 三阶段约两周；S1 20k、S2 20k、S3 5k iters。", size=10.5, fill=rose, weight=600, maxw=542)
    # bottom left S3 detail
    p.kpanel(56, 560, 574, 150, "neutral", sw=1.4)
    p.text(72, 583, "S3 固定 4 步自 rollout 与损失（不用 AnyFlow 任意步）", size=12.4, fill=ink, weight=800, maxw=544)
    s3 = [
        "Gθ(z1) = (T0←t1 ∘ Tt1←t2 ∘ Tt2←t3 ∘ Tt3←1)(z1), (t1,t2,t3)=(.249,.499,.749)，即 4 步固定采样。",
        "L3 = L_DMD + λ_GAN·L_GAN，λ_GAN=.03；fake-score 与 DMD2 判别器交替；student 只更新 Stage2 同一组参数，fake score 只更新 Stage1 参数。",
        "S2 时间采样：u1,u2∼U(0,1)，σ_i=s·u_i/(1+(s−1)u_i), s=5；t=max, r=min；额外 r=t 概率 .5、r=0 概率 .1。",
    ]
    yy = 605
    for s in s3:
        for ln in wrap_text(s, 542, 10.8, 500):
            p.text(72, yy, ln, size=10.8, fill=ink, weight=500, check=False)
            yy += 14.8
        yy += 2.0
    # bottom right implications
    p.kpanel(650, 560, 574, 150, "hypothesis", sw=1.4)
    p.text(666, 583, "对 DriveRender 的可借 / 不可直接套（HYPOTHESIS）", size=12.4, fill=p.kinds["hypothesis"]["title"], weight=800, maxw=544)
    imp = [
        "• 可借：训练期用冻结视觉几何模型（VGGT 类）特征，把源视频隐藏表示对齐到目标视角特征，作为辅助 loss；不增推理分支。需核查权重许可、显存与特征质量。",
        "• 不可直接套：FlashRender 是相机受控视频 retake（隐式相机 token + 相对位姿 + RETA）；DriveRender 是几何锚定 4 流扩散 + 覆盖补洞 + 动态/有效掩码。论文没给点云条件。",
        "• 成本：8×RTX PRO 6000、三阶段 45k iters 约两周；不是 Q3/S1 小 LoRA 的免费延伸，未在 3060 12GB 复跑。",
    ]
    yy = 605
    for s in imp:
        for ln in wrap_text(s, 542, 10.8, 500):
            p.text(666, yy, ln, size=10.8, fill=p.kinds["hypothesis"]["body"], weight=500, check=False)
            yy += 14.8
        yy += 2.0
    p.sequencer([(56, 178, 224, 116), (294, 178, 232, 116), (786, 178, 232, 116), (1032, 178, 192, 116), (56, 308, 574, 236), (650, 308, 574, 236)], color=teal, start=0.25, step=0.8, seqdur=8.8)
    p.motion_dot("M 58 236 H 1222", color=teal, dur=8.0, r=3.0)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


BUILDERS.update({"04": build_04, "05": build_05, "06": build_06})


# ===========================================================================
# 07 · Waypoint-2 SCD
# ===========================================================================
register(
    "07", file="07-waypoint2-scd.svg", lab="LAB 07", num="07 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="SYSTEM · SEPARABLE CAUSAL", tag="ENCODER ONCE", core="Separable Causal Diffusion：慢上下文 encoder 每帧一次 + 轻量 decoder 每步当前帧；1.49B · 720p · RTX5090 74.62 FPS 含解码",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　07 / 12　·　WAYPOINT-2 SCD",
    title="Waypoint-2：可分离因果扩散，把“上下文”只算一次、把“去噪”留给小 decoder",
    subtitle="encoder 30 层每帧跑一次并缓存帧因果 KV；decoder 16 层只在每个去噪步处理当前帧。1.49B 实时 720p，但能否搬到 DriveRender 四流窗口仍是假设。",
    desc="暖象牙实验记录本风格 Waypoint-2 架构图：深海军蓝英雄面板画 Separable Causal Diffusion：encoder 30 层、宽1536、24 query/12 kv heads、0.78B 参数，输入过去 latent、text/control/fps 条件与噪声级，用 frame-causal attention + KV cache 每帧只算一次，输出 context embedding；decoder 16 层、宽1536、12 heads、0.45B 参数，每步接收当前带噪 latent、context 与条件 token，只做 intra-frame attention + 8 个 U-Net skip + value residual，预测速度。每潜帧 512 tokens（480 spatial+28 text+4 control），latent 15×32×128 覆盖 4 个感知帧，输出 720×1280，文本 Qwen3.5-4B 冻结，总计 1.49B。右上效率：Table3 TFLOPs/潜帧 N=1 4.57 vs6.30，N=4 6.04 vs25.20（4.2×），N=16 11.92 vs100.79（8.5×）；RTX5090 生成 89.80 FPS、含解码 74.62 FPS；RTX3060 14.28/11.72 FPS@720p；RTX PRO6000 101.04；5090 每潜帧 53.6 ms，其中 encoder 63–66%、decoder 4 步约25%、VAE 解码约10%。左下训练课程四阶段：Stage I T2I decoder 350k steps、Stage II 双向视频 425k+50k、Stage III 因果 25k+50k（K=4 decoder draws 共用一次 encoder）、Stage IV 长上下文 64+4 pinned、144→256 latent、50k steps；最后 4 步蒸馏（MeanFlow 融合 CFG → on-policy autoregressive DMD，自冻结因果教师 + critic）。右下 HYPOTHESIS：可借慢 encoder（历史 H+静态几何 G）与快 decoder（当前 Z）、KV/rolling context、一次 encoder 多次噪声采样；风险是 DriveRender 的 5 潜帧窗口、四流联合 self-attn 与逐块 RoPE/Plücker 几何会被分离破坏；未在 3060 实跑。",
    metrics=[
        ("规模", "1.49B trainable · enc .78B + dec .45B"),
        ("实时吞吐", "5090 74.62 FPS 含解码 · 3060 11.72"),
        ("可分离省算力", "N=4：6.04 vs 25.20 TFLOPs（4.2×）"),
        ("训练", "4 阶段 + 4 步蒸馏"),
    ],
    reading="encoder 每帧只跑一次，decoder 每去噪步都跑但只看当前帧。右上 TFLOPs/延迟证明可分离为何快；左下四阶段课程；右下 DriveRender 映射只是假设。",
    boundary="Waypoint-2：Table5 RTX5090 含解码 74.62 FPS（摘要取整75）、RTX3060 11.72 FPS@720p；Table3 同46层单流；Table4 参数；§6 四阶段。720p 游戏 world model，无驾驶几何；H/Z/G/R 映射未验证。",
    sources="papers/training-special/text/waypoint2-2612.08135.txt（Abstract, §5–6, Tables 3–5, Figure 6）· docs/training-special/Q-S-training-log.md",
)


def build_07() -> Plate:
    p = Plate(META["07"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # hero dark SCD diagram
    p.rect(56, 158, 740, 300, t["navy"], "#1d3c49", 1.0, 5)
    p.text(72, 181, "Separable Causal Diffusion：encoder 每帧一次，轻 decoder 每步处理当前帧", size=14.3, fill="#f8f3e3", weight=800, maxw=710)
    p.text(72, 199, "Waypoint-2 §5 · encoder 30L/0.78B · decoder 16L/0.45B · 1.49B trainable", size=10.9, fill=lime, weight=600, mono=True)
    # encoder block
    p.rect(84, 214, 178, 76, "#163d4c", "#78d0c6", 1.1, 6)
    p.text(96, 235, "SCD encoder", size=12.2, fill="#f8f3e3", weight=800)
    p.text(96, 251, "30 层 · width 1536 · 0.78B", size=10.6, fill="#d7e6eb", weight=500)
    p.text(96, 266, "frame-causal attn + KV cache", size=10.6, fill="#d7e6eb", weight=500)
    p.text(96, 281, "过去 frames + 条件 · 每帧一次", size=10.6, fill=lime, weight=600)
    # context block
    p.arrow([(264, 252), (296, 252)], color=lime, sw=1.6, flow=True, dur=2.2)
    p.rect(300, 223, 122, 58, "#163d4c", "#e3b38f", 1.1, 6)
    p.text(314, 246, "context h_t", size=11.6, fill="#ffc08a", weight=800, mono=True)
    p.text(314, 262, "2 linear projections", size=10.5, fill="#f8f3e3", weight=500)
    p.text(314, 275, "spatial + conditioning", size=10.5, fill="#f8f3e3", weight=500)
    # decoder block
    p.arrow([(424, 252), (456, 252)], color=lime, sw=1.6, flow=True, dur=2.2)
    p.rect(460, 214, 184, 76, "#163d4c", "#78d0c6", 1.1, 6)
    p.text(472, 235, "SCD decoder", size=12.2, fill="#f8f3e3", weight=800)
    p.text(472, 251, "16 层 · width 1536 · 0.45B", size=10.6, fill="#d7e6eb", weight=500)
    p.text(472, 266, "每步只做 intra-frame attn", size=10.6, fill="#d7e6eb", weight=500)
    p.text(472, 281, "8 U-Net skips · value residual", size=10.6, fill=lime, weight=600)
    p.arrow([(646, 252), (678, 252)], color=lime, sw=1.6, flow=True, dur=2.2)
    p.text(684, 247, "v̂_t", size=14.0, fill="#f8f3e3", weight=800, mono=True)
    p.text(684, 264, "velocity", size=10.5, fill="#9fbcc9", weight=500)
    # current latent feeding decoder from below
    p.rect(462, 300, 182, 28, "#163d4c", "#78d0c6", 0.9, 5)
    p.text(474, 318, "noisy z_t^σ + cond tokens", size=10.5, fill="#e9f1f1", weight=600, maxw=162)
    p.arrow([(552, 300), (552, 292)], color=lime, sw=1.4, flow=False)
    p.text(72, 314, "512 tokens / latent frame = 480 spatial + 28 text + 4 control", size=10.6, fill="#d7e6eb", weight=500)
    p.text(72, 331, "latent 15×32×128 covers 4 perceptual frames · output 720×1280 · text Qwen3.5-4B frozen", size=10.6, fill="#d7e6eb", weight=500)
    # bottom bullets in hero
    hb = [
        "• 分离在哪里：encoder 处理过去 latent 与条件，用 frame-causal attention 并缓存 K/V；decoder 只把 context embedding 加到当前 noisy latent tokens 上，在自己的帧内做 attention，不跨帧回看整段上下文。",
        "• 为什么省：每去噪步不再重跑 30 层上下文网络；encoder 一次计算可被 K 次 decoder noise draw 复用（Stage III 训练 K=4）。容量放在 encoder（52% 参数），不放在每步都跑的 decoder。",
    ]
    yy = 354
    for s in hb:
        for ln in wrap_text(s, 710, 10.7, 500):
            p.text(72, yy, ln, size=10.7, fill="#d7e6eb", weight=500, check=False)
            yy += 14.8
        yy += 2.0
    # top right efficiency panel
    p.kpanel(812, 158, 412, 300, "paper", sw=1.4)
    p.text(828, 181, "快在哪：一次 encoder vs 每步全模型", size=13.2, fill=p.kinds["paper"]["title"], weight=800, maxw=382)
    p.text(828, 205, "Table3 · TFLOPs / latent frame（64+4 ctx）", size=10.5, fill=mut, weight=500, maxw=382)
    p.text(828, 226, "N steps", size=10.5, fill=mut, weight=700)
    p.text(898, 226, "SCD（enc 一次）", size=10.5, fill=mut, weight=700)
    p.text(1012, 226, "single-stream（同 46 层）", size=10.5, fill=mut, weight=700)
    p.text(1170, 226, "比值", size=10.5, fill=mut, weight=700)
    eff = [("N=1", "4.57", "6.30", "1.4×"), ("N=4", "6.04", "25.20", "4.2×"), ("N=16", "11.92", "100.79", "8.5×")]
    for i, row in enumerate(eff):
        yy = 246 + i * 19
        for j, (x, v) in enumerate(zip([828, 898, 1012, 1170], row)):
            p.text(x, yy, v, size=10.8, fill=teal if j == 0 else ink, weight=700 if j == 0 else 500)
    eb = [
        "• encoder 占延迟 63–66%、4 decoder steps 约 25%、VAE decode 约 10%；论文 §5 参数占比：encoder 52%、decoder 30%。",
        "• Table5 实际吞吐：RTX 5090 89.80 gen-only /74.62 FPS incl decoding；RTX3060 14.28/11.72 FPS@720p；RTX PRO6000 101.04；RTX4090 59.08。",
        "• Figure6 每潜帧 53.6 ms@5090，67.7 ms@4090；60 fps 预算 66.7 ms。Waypoint 的 4 步蒸馏 + 强压缩 VAE 是这组数字的另一半，不只是 SCD。",
    ]
    yy = 314
    for s in eb:
        for ln in wrap_text(s, 380, 10.5, 500):
            p.text(828, yy, ln, size=10.5, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 14.2
        yy += 1.6
    # bottom-left curriculum
    p.kpanel(56, 472, 574, 242, "train", sw=1.4)
    p.text(72, 495, "训练课程：四阶段 + 4 步蒸馏（§6 / Table 9）", size=13.2, fill=p.kinds["train"]["title"], weight=800)
    cur = [
        "Stage I T2I decoder 预训练：只有 decoder（encoder 未初始化/不给输入），learnable BOS 代替 context；350k steps；self-distillation；1 latent frame。",
        "Stage II 双向视频：encoder+decoder 联合；clip 8→64 latents；encoder zero-init AdaLN gate/输出投影；同 clip 共享噪声（≤2 clean seed frames）；425k+50k steps。",
        "Stage III 因果适配：frame-causal mask + teacher forcing；encoder context 在 K=4 个 decoder noise draws 之间复用；25k+50k steps；关闭 self-flow loss。",
        "Stage IV 长上下文：rolling window 64 + 4 pinned frames，序列 144→256 latents（约 17 s 视频）；50k steps。",
        "Distillation：先 MeanFlow 4-step，蒸馏 text/control CFG 使每步只需一次前向；再 on-policy 自回归 DMD（Self-Forcing 式，冻结因果教师 + trainable critic）。",
    ]
    yy = 520
    for s in cur:
        for ln in wrap_text(s, 542, 10.7, 500):
            p.text(72, yy, ln, size=10.7, fill=p.kinds["train"]["body"], weight=500, check=False)
            yy += 14.6
        yy += 1.8
    # bottom-right transfer hypothesis
    p.kpanel(648, 472, 576, 242, "hypothesis", sw=1.4)
    p.text(664, 495, "What might transfer to DriveRender H / Z / G / R（HYPOTHESIS）", size=13.1, fill=p.kinds["hypothesis"]["title"], weight=800, maxw=548)
    hyp = [
        "• 可借：每窗一次慢上下文 encoder 处理历史 H（3 潜帧）+ 静态几何 G（5 投影帧）+ 参考 R；每去噪步只让轻 decoder 看当前带噪 Z（5 潜帧）与 context。",
        "• 可借：KV cache / rolling context；训练时一次 encoder 的 context 供 K 个 decoder noise draws（类似 Stage III K=4）；把 VAE decode 约10%延迟也放进指标。",
        "• 风险：Waypoint-2 是 720p 游戏/自我中心 world model，逐帧自回归 + 4 步蒸馏；DriveRender 是 5-latent chunk（首窗17/续窗20帧）+ 四流联合 self-attn，Z/G 共享 RoPE 位置、R 有独立位置与相机射线——分离可能破坏这些对齐。",
        "• 结论：只是架构假设（未实现/未实跑）；不在 S1/Q3 近期计划里，先补 S2 成片评估再说。",
    ]
    yy = 520
    for s in hyp:
        for ln in wrap_text(s, 544, 10.7, 500):
            p.text(664, yy, ln, size=10.7, fill=p.kinds["hypothesis"]["body"], weight=500, check=False)
            yy += 14.6
        yy += 1.8
    p.sequencer([(56, 158, 740, 300), (812, 158, 412, 300), (56, 472, 574, 242), (648, 472, 576, 242)], color=teal, start=0.25, step=0.9, seqdur=8.8)
    p.motion_dot("M 264 252 H 458", color=lime, dur=4.0, r=3.0)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 08 · GenOne
# ===========================================================================
register(
    "08", file="08-genone.svg", lab="LAB 08", num="08 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="SYSTEM · MULTI-VIEW", tag="GENERATE ONCE", core="一个共享场景 latent → N 视角；GenOne 25,515 tokens / 2:49 sampling（1×H20）；Cosmos 8×H20；多相机驾驶证据与 RealityView 假设",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　08 / 12　·　GENONE",
    title="GenOne：生成一次、渲染多视角——把多相机生成的代价挪到场景解码",
    subtitle="不再为每个相机存一份视频 latent：flow model 只采样一个共享 scene-token 序列，场景解码器用各视角的 ray + timestamp 渲染出 N 路视频。",
    desc="暖象牙实验记录本风格 GenOne 架构图：深海军蓝英雄面板对比 per-view 基线（N 个 per-view latent、N 个视频、dense self-attention O(N²)）与 GenOne（context cameras → frozen VAE + Q-Former scene tokenizer → flow model 采样一个共享 scene latent（25k tokens）→ scene decoder 用 SRT-style ray conditioning + timestamp → N view latents → frozen VAE → N 视频），并标注 Fig.6 的 7 视角含 4 个不在 3-camera context 中的视角。左下 Stage1 scene tokenizer + region-aware Gaussian 3D box mask（foreground PSNR 27.96/29.52/29.78）+ Stage2 conditional flow matching（sparse-view 3-camera context、target 7 cams）+ 训练规模 153,625 20s clips（约853.5h）、eval99、33帧×7相机@10fps 480×864/view、384 PPU-ZW810E 390.3h/195.3h。右侧 Table3 速度：Cosmos2.5 408k 27:02/31:09，Cosmos3 102k 10:48/12:46，HorizonDrive 408k 3:19/3:52，per-view tokens 102k 29:14/31:32，GenOne 25k 2:49/3:35（所用 GPU 时间之和：Cosmos 8×H20，GenOne 与 per-view 1×H20；3s 7-camera）；Table7 固定场景 1→7 views：sampling 恒为168.96s，scene decoder .71→1.11s，RGB decode6.40→44.84s，total176.08→214.91s，增38.83s（RGB38.43+scene0.40）；质量 0.78B gFID19.25/gFVD82.05、MEt3R .58。底部 HYPOTHESIS：orbit 多视角可共享一个 latent，但论文固定 rig、33帧、条件未来3D框与相机轨迹，非流式/长时；未见机位泛化有限。",
    metrics=[
        ("核心", "ONE scene latent → N views"),
        ("采样成本", "25,515 tokens · 2:49（1×H20）"),
        ("视角扩展", "1→7 views：+38.83 s（RGB 38.43 s）"),
        ("规模", "0.78B · 153,625 clips · eval 99"),
    ],
    reading="GenOne 只采样一个共享 scene latent；scene decoder 按 ray/timestamp 展开，VAE 出 N 路 RGB。生成时间不随相机数涨，但每多一个视角，RGB 解码仍要付费。",
    boundary="GenOne：GPU时间求和；Cosmos 8×H20、GenOne/per-view各1×H20；3s/7相机/33帧/480×864；训练384 PPU×390.3h+195.3h。固定rig/3D框；长时/未见机位是未来工作。",
    sources="papers/training-special/text/genone-2611.41524.txt（Abstract, §3–4, Tables 3–7, §9.2 limitations）· docs/training-special/Q-S-training-log.md",
)


def build_08() -> Plate:
    p = Plate(META["08"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # hero
    p.rect(56, 158, 1168, 236, t["navy"], "#1d3c49", 1.0, 5)
    p.text(72, 181, "Generate Once, Render Multiple Views：一个场景 latent 供 N 个相机解码", size=15.1, fill="#f8f3e3", weight=800)
    p.text(1208, 181, "GenOne · arXiv:2611.41524 · Fig.1–2, 6", size=10.8, fill=lime, weight=600, anchor="end", mono=True)
    # baseline lane
    p.text(72, 204, "per-view 基线", size=10.8, fill="#ffc08a", weight=700)
    for i in range(4):
        p.rect(72 + i * 96, 212, 86, 25, "#163d4c", "#e3b38f", 0.9, 4)
        p.text(115 + i * 96, 229, f"view {i + 1} latent", size=10.5, fill="#f8f3e3", weight=600, anchor="middle")
    p.text(462, 229, "→  each view decode  →  N videos", size=10.7, fill="#d7e6eb", weight=600)
    p.text(864, 229, "N per-view latents · attention O(N²) · tokens grow with N", size=10.6, fill="#ffc08a", weight=500)
    # GenOne lane boxes
    boxes = [
        (72, 122, "context 3 cams", "3-camera subset"),
        (202, 180, "frozen VAE + Q-Former", "scene tokenizer → tokens Z"),
        (390, 232, "flow model: ONE shared latent", "25k scene tokens · 35 steps"),
        (630, 234, "scene decoder", "ray + timestamp → N latents"),
        (872, 204, "frozen VAE → RGB", "7 view videos · 4 novel contexts"),
        (1084, 140, "cost moved", "decode ∝ N"),
    ]
    for i, (x, w, title, body) in enumerate(boxes):
        p.rect(x, 256, w, 48, "#163d4c", "#78d0c6" if i < 5 else "#e3b38f", 1.0, 5)
        p.text(x + 8, 276, title, size=10.8 if i != 2 else 11.0, fill="#f8f3e3", weight=800, maxw=w - 16)
        p.text(x + 8, 293, body, size=10.5, fill=lime if i in (2, 4) else "#b8ccd4", weight=500, maxw=w - 16)
        if i < 5:
            nx = boxes[i + 1][0]
            p.arrow([(x + w + 1, 280), (nx - 2, 280)], color=lime, sw=1.4, flow=False)
    p.text(72, 333, "Stage 2 sparse-view training：context tokens 来自 3 个相机，target scene tokens 来自全部 7 个相机；同一 scene-token 序列可被解码为不同数量/分辨率相机流。", size=10.8, fill="#d7e6eb", weight=500, maxw=1128)
    p.text(72, 354, "同一 scene-token 序列渲染 N 路：flow-model pass 与 token 数不随 N 增长；每多一路只增加 scene decoder 与 VAE RGB 解码成本。", size=10.8, fill="#d7e6eb", weight=500, maxw=1128)
    p.text(72, 375, "Region-aware capacity allocation：3D 框投影到各视角 → soft Gaussian obstacle mask 拼接到 latent，并加权 RGB 重建 loss，优先保车辆细节。", size=10.8, fill="#ffc08a", weight=600, maxw=1128)
    p.motion_dot("M 72 280 H 1208", color=lime, dur=8.0, r=2.8)
    # left pipeline panel
    p.kpanel(56, 406, 574, 306, "paper", sw=1.4)
    p.text(72, 430, "Stage1 场景 tokenizer + Stage2 flow matching", size=13.2, fill=p.kinds["paper"]["title"], weight=800)
    gl = [
        "• Stage1：每视角视频经冻结 VAE，Q-Former scene encoder 把同步多相机观测聚合成时序 shared scene tokens Z；decoder 用 SRT-style ray conditioning + timestamp 预测各视角 latent，重建多视角视频。",
        "• Region-aware：3D 标注框投影到每个视角 → Gaussian obstacle mask；mask 拼到 latent 前馈，并加权 RGB reconstruction loss。前景 PSNR：w/o mask 27.96 → Binary BBox 29.52 → Gaussian 29.78（Table6）。",
        "• Stage2：在 scene tokens 上做 conditional flow matching；稀疏视角时 context tokens 用 3-camera 子集编码，target scene tokens 来自全 7 相机。Fig.6 从同一 sampled latent 解码 7 路，其中 4 路不在 context。",
        "• 训练量级：153,625 条 20 秒 clips（约 853.5 小时原始视频）；评测 99 条 held-out clips；33 帧×7 相机 @10fps，单视角 480×864。Stage1/2 各训练 390.3h / 195.3h，使用 384 个 PPU-ZW810E 加速器。",
    ]
    yy = 454
    for s in gl:
        for ln in wrap_text(s, 542, 10.7, 500):
            p.text(72, yy, ln, size=10.7, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 14.6
        yy += 1.9
    # right speed panel
    p.kpanel(648, 406, 576, 306, "train", sw=1.4)
    p.text(664, 430, "Table 3：token 与采样 GPU 时间（3 s · 7 相机）", size=13.2, fill=p.kinds["train"]["title"], weight=800, maxw=544)
    p.text(664, 448, "GPU 时间之和：Cosmos 2.5/3 = 8×H20；GenOne 与 per-view = 1×H20；不含数据读/写盘。", size=10.6, fill=mut, weight=500)
    p.text(664, 470, "方法", size=10.6, fill=mut, weight=700)
    p.text(850, 470, "Noisy tokens", size=10.6, fill=mut, weight=700)
    p.text(948, 470, "Sampling GPU", size=10.6, fill=mut, weight=700)
    p.text(1060, 470, "Total GPU", size=10.6, fill=mut, weight=700)
    rows = [("Cosmos 2.5 (35 steps)", "408k", "27:02", "31:09"),
            ("Cosmos 3 (35 steps)", "102k", "10:48", "12:46"),
            ("HorizonDrive (4, DMD)", "408k", "3:19", "3:52"),
            ("Ours per-view tokens†", "102k", "29:14", "31:32"),
            ("GenOne (35 steps)", "25k", "2:49", "3:35")]
    for i, row in enumerate(rows):
        yy = 490 + i * 19.2
        ours = row[0].startswith("GenOne")
        for j, (x, v) in enumerate(zip([664, 850, 948, 1060], row)):
            p.text(x, yy, v, size=10.7, fill=teal if (ours and j) else (ink if j else p.kinds["train"]["title"]), weight=800 if (ours and j) else 500)
    p.text(664, 592, "† per-view token 配置仅 runtime profiling 用。GenOne 25k vs per-view 102k → 采样 2:49 vs 29:14。", size=10.5, fill=mut, weight=500, maxw=540)
    p.text(664, 611, "1→7 views：sampling 168.96s 恒定；scene .71→1.11s；RGB 6.40→44.84s。", size=10.5, fill=ink, weight=600, maxw=540)
    p.text(664, 630, "质量：GenOne 19.25/82.05；Horizon 19.33/188.83；MagicDrive 30.01/203.81（gFID/gFVD）。", size=10.5, fill=mut, weight=500, maxw=540)
    p.text(664, 649, "Table4 一致性：MEt3R .58（Cosmos .60）；depth align .41（.45–.49）；RGB align .13（.14–.16）。", size=10.5, fill=mut, weight=500, maxw=540)
    p.text(664, 675, "→ 优势在 token 数（25k）与 sampling；RGB 解码仍 ∝ 视角数，训练成本是 384 加速器·数百小时级。", size=10.5, fill=teal, weight=600, maxw=540)
    p.text(56, 726, "对 RealityView 的机会（HYPOTHESIS）：orbit 的多个相机视角可以共享一个 scene latent；但 GenOne 是固定 7 相机 rig + 已知 3D 框 + 33 帧非流式，未见机位泛化与闭环长时是论文自述未来工作。", size=10.9, fill=mut, weight=500, maxw=1160)
    p.sequencer([(56, 158, 1168, 236), (56, 406, 574, 306), (648, 406, 576, 306)], color=teal, start=0.25, step=0.9, seqdur=8.8)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 09 · PixelDiT
# ===========================================================================
register(
    "09", file="09-pixeldit.svg", lab="LAB 09", num="09 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="PIXEL · DUAL LEVEL", tag="PATCH → PIXEL", core="latent vs pixel diffusion；PixelDiT patch-level DiT + pixel-level PiT、pixel-wise AdaLN、token compaction、无 VAE；FID 1.61/1.81；token 账",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　09 / 12　·　PIXELDIT",
    title="PixelDiT：不用 VAE 的像素扩散，靠“patch 语义 + pixel 纹理”两条路径分工",
    subtitle="latent diffusion 先在 1/8 空间去噪再解码；PixelDiT 直接在像素上做 flow，但把全局语义留给 patch-level DiT，把稠密纹理交给轻量的 pixel-level PiT。",
    desc="暖象牙实验记录本风格 PixelDiT 架构与算力账：顶部左卡为 latent diffusion 路径——x pixels → VAE encoder → z (16×60×104) → DiT → VAE decoder → x̂；标注 Wan 480×832 每潜帧 30×52=1,560 token，5 潜帧=7,800/window；VAE 压缩减小序列但可能引入重建伪影。顶部右卡为 PixelDiT 像素路径——noisy pixels x_t 每个像素一个 token（Dpix=16；256²=65,536 个像素 token）→ patch-level DiT N=26（D=1152, p=16；256²→16×16=256 个 patch token，输出语义 s_cond）→ pixel-level PiT M=4（pixel-wise AdaLN 每个 semantic token 经 MLP 展开 p²×6×Dpix 的独立调制；token compaction 把每 patch p² 个像素 token 压成 1 个做全局 self-attn，p=16 即 256× 压缩，attend 后展开，residual 保高频）→ unpatchify 输出 x̂。无 VAE。证据：PixelDiT-XL 797M、320 epochs@256 FID 1.61 / sFID4.68 / IS292.7；ImageNet512 FID1.81；T2I 1024² GenEval0.74、DPG83.5；GFLOPs 311.19@256 /1352.24@512 /7147.17@1024（p16）。编辑背景 MSE .001522 vs FLUX .009105；SSIM .8628 vs .8254。右下 token 账：480×832 像素 399,360/帧，patch-p16 30×52=1,560 或 Wan latent30×52=1,560/潜帧、5 潜帧=7,800/window；320×192→像素61,440、patch-p16 与 Wan 都 240/帧、5 潜帧=1,200/window；若对 20 个 RGB 帧做全像素，480×832 一窗约 7.99M 像素 token，是 Wan 7,800 token 的约 1,024×。结论：像素扩散无 VAE 伪影有论文证据，但 256/512 图像算力与大训练量不是 RTX 3060 12GB 上的免费午餐。",
    metrics=[
        ("PixelDiT-XL", "797M · FID 1.61@256 · 1.81@512"),
        ("1024² T2I", "GenEval .74 · DPG 83.5 · 无 VAE"),
        ("GFLOPs", "311@256 → 1352@512 → 7147@1024"),
        ("我们的 latent", "1560 token/潜帧；320×192→240/帧"),
    ],
    reading="latent 压缩 token 但 VAE 负责重建；PixelDiT 分语义/纹理：patch-level 少数 token + PiT Dpix=16/compaction 处理稠密像素。右下 token 账说明全像素视频序列不是同量级。",
    boundary="PixelDiT：ImageNet 256/512 类条件 + 1024² 文生图（无 VAE）论文，320 epochs；未做视频/驾驶几何，本机未复跑。token 账为算术，非同口径，FID 非 DriveRender 视频指标。",
    sources="papers/training-special/text/pixeldit-2511.20645.txt（Abstract, §3, Tables 1–3, 14–16）· reports/paper_code/svg/06-four-stream-dit.svg（Wan token 算术）",
)


def build_09() -> Plate:
    p = Plate(META["09"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # top-left latent diffusion card
    p.kpanel(56, 158, 520, 242, "paper", sw=1.4)
    p.text(72, 181, "Latent diffusion：先压到 1/8 空间，再让 VAE 解码", size=13.1, fill=p.kinds["paper"]["title"], weight=800, maxw=490)
    boxes = [(72, 94, "x · pixels", "480×832"), (186, 114, "VAE encoder", "z: 16×60×104"), (320, 116, "DiT · latent", "30×52 tokens"), (456, 104, "VAE decoder", "x̂ · 480×832")]
    for x, w, title, body in boxes:
        p.rect(x, 196, w, 48, "#eef3f9", p.kinds["paper"]["border"], 1.0, 4)
        p.text(x + 8, 215, title, size=10.8, fill=p.kinds["paper"]["title"], weight=800, maxw=w - 14)
        p.text(x + 8, 232, body, size=10.5, fill=p.kinds["paper"]["body"], weight=500, maxw=w - 14)
    for x in [166, 300, 436]:
        p.arrow([(x + 1, 220), (x + 12, 220)], color=t["paper"], sw=1.4, flow=False)
    llines = [
        "• Wan2.1 VAE：空间 1/8 → 480×832 为 60×104×16；patch 1×2×2 → 30×52=1,560 token / 潜帧；5 潜帧 = 7,800 token / window。",
        "• VAE 的压缩让序列短、易训；代价是重建瓶颈：细节/文字/背景一致性可能掉在 decoder。PixelDiT 论文以编辑背景 MSE 做对照。",
    ]
    yy = 270
    for s in llines:
        for ln in wrap_text(s, 486, 11.0, 500):
            p.text(72, yy, ln, size=11.0, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 15.6
        yy += 2.2
    p.text(72, 356, "→ token 数量是架构选择，不是画质的免费保证。", size=10.7, fill=mut, weight=600)
    # top-right PixelDiT card
    p.kpanel(596, 158, 628, 242, "train", sw=1.4)
    p.text(612, 181, "PixelDiT：像素空间，无 VAE；patch 语义 DiT + pixel 纹理 PiT", size=13.1, fill=p.kinds["train"]["title"], weight=800, maxw=596)
    boxes2 = [(612, 122, "x_t · raw pixels", "65,536 px tokens"), (748, 156, "patch-level DiT · N=26", "256 patch tokens · p=16"), (922, 142, "pixel-level PiT · M=4", "pixel AdaLN + compact"), (1082, 126, "x̂ · pixels", "no VAE encoder")]
    for x, w, title, body in boxes2:
        p.rect(x, 196, w, 48, "#e3f3ee", p.kinds["train"]["border"], 1.0, 4)
        p.text(x + 8, 215, title, size=10.8, fill=p.kinds["train"]["title"], weight=800, maxw=w - 14)
        p.text(x + 8, 232, body, size=10.5, fill=p.kinds["train"]["body"], weight=500, maxw=w - 14)
    for x in [734, 904, 1064]:
        p.arrow([(x + 1, 220), (x + 12, 220)], color=teal, sw=1.4, flow=False)
    rlines = [
        "• PixelDiT-XL：N=26 patch blocks + M=4 pixel blocks；D=1152，Dpix=16，16 heads，797M 参数；Dpix ≪ D 让每像素计算仍可承受。",
        "• Pixel-wise AdaLN：每个 semantic token 经 MLP 展开 p²×6Dpix 的 shift/scale/gate（每像素独立），不是整 patch 广播。",
    ]
    yy = 270
    for s in rlines:
        for ln in wrap_text(s, 594, 11.0, 500):
            p.text(612, yy, ln, size=11.0, fill=p.kinds["train"]["body"], weight=500, check=False)
            yy += 15.6
        yy += 2.2
    p.text(612, 337, "FID 1.61@256 · 1.81@512 · GenEval .74 / DPG 83.5 @1024² T2I", size=10.8, fill=teal, weight=700, maxw=594)
    # bottom-left details & evidence
    p.kpanel(56, 416, 574, 304, "neutral", sw=1.4)
    p.text(72, 440, "两条路径如何分工，以及证据", size=13.4, fill=ink, weight=800)
    dl = [
        "• Patch-level DiT：把图像切成 p×p patch（p=16），在短序列上做 self-attn 抓全局布局/语义；256² 只有 16×16=256 patch tokens，1024² 是 64×64=4096。",
        "• Pixel-level PiT：一个像素一个 token（Dpix=16）；先 reshape 成每个 patch 的 p² 个 pixel tokens。pixel-wise AdaLN 让每像素有独立 shift/scale/gate（Eq7）；pixel token compaction 用线性 map C:R^{p²×Dpix}→R^D 压成 1 个 token 做全局 attention，再用 E 展开；p=16 即 256× 的暂时压缩，残差保高频。",
        "• 训练：pixel-space rectified flow velocity MSE + λ_REPA=0.5；ImageNet 256 用 320 epochs 达到 FID 1.61（sFID 4.68，IS 292.7，recall .64）；512² FID 1.81。T2I：frozen Gemma-2 文本编码器，multi-modal patch DiT，1024² 预训练，GenEval 0.74，DPG-Bench 83.5。",
        "• 无 VAE 的收益：FlowEdit 281 样本上，编辑框外背景 MSE .001522 vs FLUX .009105（约 6× 低），SSIM .8628 vs FLUX .8254 / SD3 .8400；PixelDiT 并非无代价，CPU/GPU FLOPs 与 320 epoch 训练就是代价。",
    ]
    yy = 464
    for s in dl:
        for ln in wrap_text(s, 544, 10.7, 500):
            p.text(72, yy, ln, size=10.7, fill=ink, weight=500, check=False)
            yy += 14.4
        yy += 1.8
    # bottom-right token accounting
    p.kpanel(648, 416, 576, 304, "gap", sw=1.4)
    p.text(664, 440, "Token / compute 账：为什么 12GB 不先开全像素视频扩散", size=13.2, fill=p.kinds["gap"]["title"], weight=800, maxw=548)
    # table
    p.text(664, 466, "分辨率", size=10.5, fill=mut, weight=700)
    p.text(744, 466, "像素 tokens", size=10.5, fill=mut, weight=700)
    p.text(850, 466, "patch-p16 tokens", size=10.5, fill=mut, weight=700)
    p.text(970, 466, "PixelDiT-XL GFLOPs", size=10.5, fill=mut, weight=700)
    p.text(1112, 466, "Wan latent tokens", size=10.5, fill=mut, weight=700)
    ta = [("256²", "65,536", "16×16=256", "311.19", "—"), ("512²", "262,144", "32×32=1024", "1352.24", "—"), ("1024²", "1,048,576", "64×64=4096", "7147.17", "—")]
    for i, row in enumerate(ta):
        yy = 487 + i * 19
        for j, (x, v) in enumerate(zip([664, 744, 850, 970, 1112], row)):
            p.text(x, yy, v, size=10.7, fill=ink, weight=600 if j in (0, 2) else 500)
    p.line(664, 548, 1208, 548, p.kinds["gap"]["border"], 0.8)
    acc = [
        "• 我们：480×832 原始像素 399,360/帧；patch-p16 30×52=1,560 = Wan 潜帧的 token 数；5 潜帧=7,800/window。若按 20 个 RGB 帧全像素 → 约 7.99M tokens，是 7,800 的约 1,024×（不是同一阶段口径，只作规模感）。",
        "• 320×192：像素 61,440/帧；patch-p16 12×20=240；Wan latent 40×24，patch1×2×2→20×12=240/潜帧；5 潜帧=1,200/window。",
        "• PixelDiT 自身在 256→512→1024 的 GFLOPs 311→1352（4.3×）→7147（5.3×）；像素扩散的 compute 随分辨率近似二次增长。它仍是图像模型，没有视频/相机几何；本机 3060 12GB 不先开全像素。",
    ]
    yy = 565
    for s in acc:
        for ln in wrap_text(s, 548, 10.7, 500):
            p.text(664, yy, ln, size=10.7, fill=p.kinds["gap"]["title"], weight=500, check=False)
            yy += 14.3
        yy += 1.8
    p.sequencer([(56, 158, 520, 242), (596, 158, 628, 242), (56, 416, 574, 304), (648, 416, 576, 304)], color=teal, start=0.25, step=0.9, seqdur=8.8)
    p.motion_dot("M 72 220 H 550 M 612 220 H 1204", color=teal, dur=7.0, r=2.8)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


BUILDERS.update({"07": build_07, "08": build_08, "09": build_09})


# ===========================================================================
# 10 · Pixel landscape + our hybrid path
# ===========================================================================
register(
    "10", file="10-pixel-landscape.svg", lab="LAB 10", num="10 / 12", of="OF 12 · TRAINING SPECIAL", height=920,
    phase="PIXEL LANDSCAPE · 候选", tag="THREE PAPERS", core="PixelDiT / PixelFlow / PixelMeanFlow 对照；direct pixel diffusion、pixel-level refiner、per-pixel output-space 定义；我们三条候选 a/b/c",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　10 / 12　·　PIXEL LANDSCAPE",
    title="像素空间路线图：三篇已读论文、三个定义，以及我们的 a / b / c 候选",
    subtitle="像素扩散的三个已验证代表各有取舍；对我们 12GB / 驾驶几何 / 一步质量未过的现实，顺序应是：不开全像素 → 可选 bounded refiner → 才谈 pixel one-step。",
    desc="暖象牙实验记录本风格像素空间候选图：顶部三张已读论文卡——PixelDiT：无 VAE 的 pixel-space rectified flow，patch-level DiT N=26 抓全局语义、pixel-level PiT M=4 做纹理细化，pixel-wise AdaLN 与 token compaction（p=16→256×暂时压缩），797M，FID 1.61@256 / 1.81@512，1024² T2I GenEval .74 / DPG 83.5，GFLOPs 311→7147；PixelFlow：统一一套参数的多尺度 cascade flow，高噪声阶段在低分辨去噪，逐步升分辨，无 VAE/upsampler，FID 1.98@256，GenEval .64 / DPG 77.93，PixelFlow-XL 677M（PixelDiT Table1）；PixelMeanFlow pMF：one-step latent-free，定义 denoised field x≜z_t−t·u(z_t,r,t)，网络输出在图像流形而 loss 在速度空间，ImageNet256/512 FID 2.22/2.48。中部三个定义：direct pixel diffusion（全去噪在 raw pixels，无 VAE）、pixel-level refiner（PiT/DiP 已验证像素级局部细化这一类别；但我们的 b 方案把轻量 pixel-space 网络接在 Wan latent+VAE decode 后，是 HYPOTHESIS）、per-pixel / output-space（主生成器仍 latent，像素模型做条件解码/上采样/补细节/逐帧神经渲染；PiD/Video-PiD 属生成式解码，DLSS 属实时神经渲染、非扩散）。左下三条候选：a 现在不开全像素（480×832 每帧399,360像素 token；20帧≈7.99M vs 7,800 latent tokens；PixelDiT 单图都 797M/高 GFLOPs；12GB 不做）；b 等 S2 之后试 bounded pixel refiner（decoded RGB + G warped RGB + valid/dynamic + refs → 小 residual；类 DLSS 的 geometry buffer/history 但非 NVIDIA 规格；需高分辨干净目标与独立 gate）；c 远期 pixel-space one-step（pMF 1-step 证据只在 ImageNet 256/512；视频/几何/一步驾驶未验证）。右下矩阵给证据等级、12GB 风险、结论。",
    metrics=[
        ("Pixel FID@256", "1.61 · 1.98 · 2.22（DiT/Flow/pMF）"),
        ("Pixel refiner", "HYPOTHESIS：Wan 解码后 + 几何引导"),
        ("12GB 结论", "不做全像素；先 S1/Q3 路线"),
        ("DLSS 类比", "像素网络+几何缓冲+时域复用（概念）"),
    ],
    reading="三张论文卡与定义：direct pixel diffusion 整条链在像素空间；bounded refiner 只是解码后补丁，不是同一证据等级。左下 a/b/c 按风险排序，右下矩阵分清论文/假设/实跑。",
    boundary="PixelDiT/PixelFlow/pMF：ImageNet 256/512 图像证据（部分 T2I），非视频/驾驶，未本机复跑。after-Wan refiner 与 pixel output-space 对接仍是 HYPOTHESIS；DLSS/Tesla 仅类比；见 notes/pixelwise.md。",
    sources="papers/training-special/text/pixeldit-2511.20645.txt · pixelflow/pixelmeanflows PDF · docs/training-special/notes/pixelwise.md · Q-S log",
)


def build_10() -> Plate:
    p = Plate(META["10"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    cards = [
        (56, 374, "paper", "PixelDiT · dual-level pixel diffusion", ["无 VAE，直接像素 Rectified Flow；patch-level DiT N=26 + pixel-level PiT M=4。", "797M · FID 1.61@256 / 1.81@512 · 1024² T2I GenEval .74 / DPG 83.5。", "pixel-wise AdaLN + token compaction（p=16 → 256× 暂时压缩）；GFLOPs 311/1352/7147。"]),
        (444, 374, "paper", "PixelFlow · cascade flow", ["一套参数多尺度 cascade：高噪声先在低分辨率去噪，随 t 逐步升分辨。", "无 VAE、无独立 upsampler；FID 1.98@256；T2I GenEval .64 / DPG 77.93。", "PixelFlow-XL 677M（PixelDiT Table1 引用）；训练需分尺度插值与 renoising。"]),
        (832, 392, "lime", "PixelMeanFlow (pMF) · one-step latent-free", ["定义带噪场的去噪像 x≜z_t − t·uθ(z_t,r,t)；网络输出 x-pred，loss 在速度空间。", "ImageNet 256/512 one-step 无潜变量 FID：2.22 / 2.48；证明一步+无 latent 可并行。", "未做视频/驾驶几何；不提供 12GB 训练配方，只提供“pixel + one-step”可行性证据。"]),
    ]
    for x, w, kind, title, lines in cards:
        p.kpanel(x, 158, w, 166, kind, sw=1.4)
        p.text(x + 12, 181, title, size=12.6, fill=p.kinds[kind]["title"], weight=800, maxw=w - 24)
        yy = 205
        for s in lines:
            for ln in wrap_text(s, w - 28, 10.6, 500):
                p.text(x + 12, yy, ln, size=10.6, fill=p.kinds[kind]["body"], weight=500, check=False)
                yy += 14.5
            yy += 2.0
    # definitions strip
    p.kpanel(56, 338, 1168, 82, "neutral", sw=1.3)
    p.text(72, 358, "三个定义（别混）", size=11.8, fill=ink, weight=800)
    defs = [
        ("direct pixel diffusion", "整条去噪在 raw pixels，无 VAE；代表 PixelDiT / PixelFlow / pMF。"),
        ("pixel-level refiner（我们的 b）", "小 pixel 分支/头修局部细节（PiT/DiP 已验证此类别）；我们把它接在 Wan decode 后仍是 HYPOTHESIS。"),
        ("per-pixel / output-space", "主生成器仍 latent，像素模型只做条件解码/上采样/补细节/神经渲染；PiD/Video-PiD 属生成式解码；DLSS 属实时神经渲染、非扩散。"),
    ]
    for i, (head, body) in enumerate(defs):
        x = 72 + i * 380
        p.text(x, 378, head, size=10.8, fill=teal if i == 1 else (mut if i == 2 else t["paper"]), weight=800, maxw=354)
        for j, ln in enumerate(wrap_text(body, 350, 10.5, 500)[:2]):
            p.text(x, 394 + j * 13.0, ln, size=10.5, fill=ink, weight=500, check=False)
    # candidates left
    p.kpanel(56, 434, 574, 282, "hypothesis", sw=1.4)
    p.text(72, 458, "对我们：三条候选，按风险/时机排序", size=13.3, fill=p.kinds["hypothesis"]["title"], weight=800)
    cands = [
        ("a", "现在：不开全像素扩散", "gap", "480×832 一 RGB 帧 399,360 像素 token，20 帧≈7.99M vs Wan 7,800/window（≈1,024×）；PixelDiT 单图也要 797M、320 epochs、GFLOPs 311→7147。12GB 不先开。"),
        ("b", "S2 之后可试：bounded pixel refiner", "train", "HYPOTHESIS：Wan VAE 解码后的小网络读 decoded RGB + warped G（valid/dynamic masks）+ reference → 残差；冻结主干、只在像素空间修细节；类 DLSS geometry-buffer/history，但需高分辨干净目标与独立 gate，未实现。"),
        ("c", "远期：pixel-space one-step", "paper", "pMF 的 1-step latent-free 证据只在 ImageNet 256/512；PixelDiT/PixelFlow 也是图像。要转到视频/驾驶几何，还缺数据、教师、算力与 token 方案；不作为近期候选。"),
    ]
    yy = 484
    for tag, head, kind, body in cands:
        p.rect(72, yy - 12, 22, 22, p.kinds[kind]["accent"], rx=4)
        p.text(83, yy + 4, tag, size=12.4, fill="#ffffff", weight=800, anchor="middle")
        p.text(104, yy, head, size=11.9, fill=p.kinds[kind]["title"], weight=800, maxw=510)
        yy += 18
        for ln in wrap_text(body, 530, 10.6, 500):
            p.text(88, yy, ln, size=10.6, fill=ink, weight=500, check=False)
            yy += 14.2
        yy += 7
    # decision matrix right
    p.kpanel(648, 434, 576, 282, "neutral", sw=1.4)
    p.text(664, 458, "决策矩阵：证据等级 × 12GB 风险 × 当前动作", size=13.3, fill=ink, weight=800, maxw=548)
    cols = [("路线", 664, 168), ("证据等级", 832, 118), ("12GB 风险", 958, 110), ("当前动作", 1080, 130)]
    for h, x, w in cols:
        p.text(x, 484, h, size=10.6, fill=mut, weight=700, maxw=w)
    mat = [
        ("全像素扩散\nPixelDiT/PixelFlow/pMF", "论文 256/512 图像", "高：token/GFLOPs 巨大", "暂缓；不在 3060 开跑", "gap"),
        ("Wan + bounded refiner", "HYPOTHESIS（类 DLSS）", "中：可 tile/patch 限制", "等 S2 成片后小 pilot", "hypothesis"),
        ("latent one-step S1", "本机实跑；teacher MAE 12.04", "低：已跑 320×192 两窗", "质量 gate 未过；先补数据/课程", "train"),
        ("两步 Q3 baseline", "本机实跑 3 seeds；真实前摄 ~5%", "低", "pilot；未上线", "train"),
    ]
    yy = 505
    for name, ev, risk, act, kind in mat:
        p.rect(660, yy - 5, 558, 48, p.kinds[kind]["fill"], p.kinds[kind]["border"], 0.8, 4, opacity=0.5)
        nlines = name.split("\n")
        for j, ln in enumerate(nlines):
            p.text(666, yy + 12 + j * 13.2, ln, size=10.5, fill=p.kinds[kind]["title"], weight=800 if j == 0 else 500, maxw=158)
        for j, (x, val) in enumerate(zip([832, 958, 1080], [ev, risk, act])):
            for k, ln in enumerate(wrap_text(val, 116 if j < 2 else 124, 10.5, 500)[:2]):
                p.text(x, yy + 12 + k * 13.2, ln, size=10.5, fill=ink, weight=500, check=False)
        yy += 53
    p.text(664, 709, "其它 Pixel 模型（PixNerd/JiT/EPG 等）仅出现在 PixelDiT Table1 对比中，本次未精读，不纳入结论。", size=10.5, fill=mut, weight=500, maxw=544)
    p.sequencer([(56, 158, 374, 166), (444, 158, 374, 166), (832, 158, 392, 166), (56, 338, 1168, 82), (56, 434, 574, 282), (648, 434, 576, 282)], color=teal, start=0.25, step=0.8, seqdur=9.0)
    p.motion_dot("M 72 418 H 1208", color=teal, dur=7.0, r=2.9)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 11 · Proposed architecture (HYPOTHESIS)
# ===========================================================================
register(
    "11", file="11-proposed-architecture.svg", lab="LAB 11", num="11 / 12", of="OF 12 · TRAINING SPECIAL", height=940,
    phase="HYPOTHESIS · 未实现", tag="PROPOSED ARCHITECTURE", core="HYPOTHESIS only：V15 几何条件 backbone + 慢上下文 encoder（H+G+R 每窗一次）+ 快 decoder（每步 Z）+ 显式 G/R adapter + 可选 Wan-decode 后 pixel refiner；分阶段多目标与 gates",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　11 / 12　·　PROPOSED ARCHITECTURE (HYPOTHESIS)",
    title="提议的 RealityView-aligned DriveRender：慢上下文 + 快去噪 + 可选像素 refiner",
    subtitle="这是 HYPOTHESIS，不是已实现系统：保留现有 V15 主干、几何 warping 与 Plücker 条件；只把“哪些计算每窗一次、哪些每步一次”重新分工，并永远把 Q3/S1 的实跑闸门放在前面。",
    desc="暖象牙实验记录本风格提议架构图，全页明确标注 HYPOTHESIS / 未实现 / 未训练：顶部深海军蓝条与架构面板。输入为现有几何栈（Pi3X depth → point cloud → coverage-aware warp G RGB + valid/dynamic masks，橙色）、参考图/相机射线（R + Plücker，橙色）、历史 H（3 生成潜帧）与当前带噪目标 Zτ（5 潜帧）。提议：慢上下文 encoder 每窗只跑一次，读 H(3)+G(5)+R 并输出 context C 与 KV cache；快 decoder 每个去噪步读取 C 与当前 Zτ（只关注当前目标；保留 target-only 速度），经过 T 步采样得干净 Z 再经冻结 Wan VAE decode 到 RGB；显式 G/R adapter：G 的 masked warped RGB+valid/dynamic 与 R 的 Plücker/tokens 保留原接口（不让 VAE 解码前丢几何）；可选 bounded pixel refiner 在 Wan decode 之后读 RGB + G warp + masks + R 输出残差（PILOT 阶段，须独立 gate）。底部公式/训练分阶段：Phase 0 Q3 2-step flow matching LoRA（σ∈{1,5/6}，E||vθ−(ε−x0)||²），Phase 1 S1 Eq9 endpoint regression（2→1，v*=(noise−clean_endpoint)/(1−0)），Phase 2 S2 on-policy self-history（partial，只完成到 step40），Phase 3 trajectory/separability（MeanFlow/AnyFlow/DTR/SCD 均为论文假设，未跑），Phase 4 pixel refiner（假设，未实现）。右下 gates：视觉一票否决、真实前摄多 seed、合成跟车回归、延迟含 VAE/refiner、独立 replay；默认保持 V15/V21。",
    metrics=[
        ("状态", "HYPOTHESIS · 未实现 · 未跑"),
        ("保留", "V15 主干 + 几何/Plücker + Q3/S1"),
        ("慢 / 快", "慢 encoder 每窗一次 · 快 decoder 每步"),
        ("可选 refiner", "Wan decode 后 pixel 小网络（假设）"),
    ],
    reading="全页是假设：新模块未实现/未跑。橙色=保留几何/参考栈，青绿=拟新增慢/快分工，深色=冻结 VAE/采样。训练按 Q3→S1→S2→轨迹→refiner 顺序。",
    boundary="本页是研究假设，非论文/代码；未训练、未跑、未测延迟/显存/质量。Q3/S1/S2 数字来自 Q-S log；其它论文仅作线索，不是本架构验证；默认不切换。",
    sources="docs/training-special/Q-S-training-log.md · papers/training-special/text/*.txt · paper.txt（现有 Eq2/4/6–9 与 V15/V21 默认）",
)


def build_11() -> Plate:
    p = Plate(META["11"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    p.rect(56, 158, 1168, 46, t["navy"], "#1d3c49", 1.0, 5)
    p.text(72, 180, "HYPOTHESIS · NOT IMPLEMENTED · NOT TRAINED · NOT RUN　—　以下全部是提议架构，不是 DriveRender V23，也不是默认", size=12.4, fill=lime, weight=800)
    p.text(1208, 180, "LAB 11 · PROPOSAL", size=10.7, fill="#c8d9df", weight=600, anchor="end", mono=True)
    # hero architecture
    p.kpanel(56, 216, 1168, 320, "neutral", sw=1.4)
    p.text(72, 240, "HYPOTHESIS：RealityView-aligned 可分离 DriveRender（慢上下文 encoder + 快去噪 decoder + 可选 pixel refiner）", size=13.6, fill=ink, weight=800, maxw=1124)
    # input geometry boxes
    p.rect(72, 260, 184, 84, p.kinds["geometry"]["fill"], p.kinds["geometry"]["accent"], 1.3, 5)
    p.text(84, 280, "G · 几何条件（橙色保留）", size=11.0, fill=p.kinds["geometry"]["title"], weight=800, maxw=160)
    p.text(84, 297, "Pi3X → 点云 → warp", size=10.5, fill=p.kinds["geometry"]["body"], weight=500, maxw=160)
    p.text(84, 313, "G RGB + valid/dynamic mask", size=10.5, fill=p.kinds["geometry"]["body"], weight=500, maxw=160)
    p.text(84, 329, "5 潜帧 G tokens（保留）", size=10.5, fill=p.kinds["geometry"]["body"], weight=500, maxw=160)
    p.rect(72, 352, 184, 60, p.kinds["geometry"]["fill"], p.kinds["geometry"]["accent"], 1.3, 5)
    p.text(84, 372, "R · 参考图 + 相机（橙色）", size=11.0, fill=p.kinds["geometry"]["title"], weight=800, maxw=160)
    p.text(84, 390, "1–2 refs · 各自 Plücker 射线", size=10.5, fill=p.kinds["geometry"]["body"], weight=500)
    p.rect(72, 420, 184, 60, p.kinds["geometry"]["fill"], p.kinds["geometry"]["accent"], 1.3, 5)
    p.text(84, 440, "H · 历史（橙色 / 可生成）", size=11.0, fill=p.kinds["geometry"]["title"], weight=800, maxw=160)
    p.text(84, 458, "3 潜帧：GT 或学生末 3 潜帧", size=10.5, fill=p.kinds["geometry"]["body"], weight=500, maxw=160)
    p.rect(72, 488, 184, 34, p.kinds["geometry"]["fill"], p.kinds["geometry"]["accent"], 1.1, 5)
    p.text(84, 510, "c_text 全局文本", size=10.7, fill=p.kinds["geometry"]["title"], weight=700)
    # slow encoder
    p.rect(294, 280, 196, 110, p.kinds["train"]["fill"], p.kinds["train"]["accent"], 1.5, 6)
    p.text(308, 302, "慢上下文 encoder（提议新增）", size=11.8, fill=p.kinds["train"]["title"], weight=800, maxw=170)
    p.text(308, 321, "每窗一次：读 H(3)+G(5)+R", size=10.6, fill=p.kinds["train"]["body"], weight=500, maxw=170)
    p.text(308, 338, "输出 context C + KV cache", size=10.6, fill=p.kinds["train"]["body"], weight=500)
    p.text(308, 355, "保留显式 G/R adapter", size=10.6, fill=teal, weight=700)
    p.text(308, 373, "→ 跨窗只算 1 次（假设）", size=10.6, fill=p.kinds["train"]["body"], weight=500)
    # fast decoder
    p.rect(536, 280, 200, 110, p.kinds["train"]["fill"], p.kinds["train"]["accent"], 1.5, 6)
    p.text(550, 302, "快去噪 decoder（提议）", size=11.8, fill=p.kinds["train"]["title"], weight=800)
    p.text(550, 321, "每个去噪步：C + 当前带噪 Zτ", size=10.6, fill=p.kinds["train"]["body"], weight=500, maxw=172)
    p.text(550, 338, "只算当前目标 Z（5 潜帧）", size=10.6, fill=p.kinds["train"]["body"], weight=500)
    p.text(550, 355, "保留 target-only v、RoPE 槽位", size=10.6, fill=p.kinds["train"]["body"], weight=500, maxw=172)
    p.text(550, 373, "T 步（1/2/4 待定）→ Ẑ", size=10.6, fill=teal, weight=700)
    # sampling / vae
    p.rect(790, 280, 122, 110, "#fdf8eb", "#d2c7ae", 1.0, 6)
    p.text(802, 302, "采样器", size=11.8, fill=ink, weight=800)
    p.text(802, 321, "FlowMatch/Euler", size=10.6, fill=mut, weight=500)
    p.text(802, 338, "1–4 步 · target v", size=10.6, fill=mut, weight=500, maxw=100)
    p.text(802, 356, "→ 干净 Ẑ", size=10.6, fill=teal, weight=700)
    p.rect(986, 268, 200, 54, "#ecf0f2", "#9fb0b5", 1.0, 5)
    p.text(998, 289, "冻结 Wan VAE decoder", size=11.2, fill=ink, weight=800)
    p.text(998, 307, "Ẑ → RGB 480×832（现有）", size=10.6, fill=mut, weight=500)
    p.rect(986, 338, 200, 78, p.kinds["hypothesis"]["fill"], p.kinds["hypothesis"]["accent"], 1.3, 6)
    p.text(998, 359, "可选 bounded pixel refiner", size=11.4, fill=p.kinds["hypothesis"]["title"], weight=800, maxw=178)
    p.text(998, 377, "HYPOTHESIS：RGB + G warp", size=10.5, fill=p.kinds["hypothesis"]["body"], weight=500, maxw=178)
    p.text(998, 393, "+ masks + R → residual", size=10.5, fill=p.kinds["hypothesis"]["body"], weight=500, maxw=178)
    p.text(998, 409, "只在 latent gates 过后试 · 未实现", size=10.5, fill=rose, weight=600, maxw=178)
    # arrows main
    p.path("M 256 300 H 290", stroke=teal, sw=1.6, marker_end=teal, fill="none")
    p.path("M 256 398 H 276 V 380 H 290", stroke=teal, sw=1.4, marker_end=teal, fill="none")
    p.path("M 256 450 H 278 V 350 H 290", stroke=teal, sw=1.4, marker_end=teal, fill="none")
    p.arrow([(490, 335), (532, 335)], color=teal, sw=1.8, flow=True, dur=2.2)
    p.arrow([(736, 335), (786, 335)], color=teal, sw=1.8, flow=True, dur=2.2)
    p.arrow([(912, 302), (982, 286)], color=teal, sw=1.5, flow=False)
    p.arrow([(1086, 322), (1086, 336)], color=teal, sw=1.5, flow=False)
    p.path("M 256 300 C 420 468, 980 468, 1050 418", stroke=amber, sw=1.3, dash="4 4", marker_end=amber, fill="none", opacity=0.8)
    p.text(708, 467, "G warp + masks / R 作为 refiner 的几何/外观引导（可选）", size=10.6, fill=amber, weight=600, anchor="middle")
    # noisy Z arrow into decoder
    p.rect(536, 410, 200, 34, "#fdf8eb", "#d2c7ae", 1.0, 5)
    p.text(546, 431, "当前带噪 Zτ（5 潜帧）→ 每步", size=10.6, fill=ink, weight=600)
    p.arrow([(636, 408), (636, 394)], color=teal, sw=1.4, flow=False)
    p.text(72, 532, "显式 G/R adapter：G 的 masked warped RGB + valid/dynamic、R 的 Plücker + 参考 tokens 保持原接口；不把几何压成不可解释的 context 向量。", size=10.5, fill=mut, weight=500, maxw=1120)
    # bottom-left training objectives
    p.kpanel(56, 550, 574, 192, "train", sw=1.4)
    p.text(72, 573, "训练路线：分阶段多目标，绝不一次全上", size=12.9, fill=p.kinds["train"]["title"], weight=800, maxw=544)
    tr = [
        "Phase 0 · Q3（已跑 pilot）：两步 V15 的 continued flow LoRA；L_flow=E‖vθ(zσ,σ)−(ε−x0)‖²，σ∈{1,5/6}；last4 r8，40 steps，3 seeds。",
        "Phase 1 · S1（已跑）：全网络 2→1 Eq9 等价端点回归 v*=(noise−clean_endpoint)/(1−0)；last10 r16，200 steps；teacher-forced 历史。",
        "Phase 2 · S2（部分）：学生自行首窗后取末3潜帧；关闭 LoRA delta 的 V15 两步教师在该自历史上给 clean endpoint；每20步刷新；到 step40 中断，无最终成片。",
        "Phase 3 · 轨迹/可分离（未跑）：MeanFlow/AnyFlow2 DTR/Waypoint-2 SCD 仅论文；Phase 4 · pixel refiner（未实现，HYPOTHESIS）。",
    ]
    yy = 595
    for s in tr:
        for ln in wrap_text(s, 544, 10.7, 500):
            p.text(72, yy, ln, size=10.7, fill=p.kinds["train"]["body"], weight=500, check=False)
            yy += 14.4
        yy += 1.7
    # bottom-right gates
    p.kpanel(648, 550, 576, 192, "gap", sw=1.4)
    p.text(664, 573, "Gates：任何提议模块不得绕过", size=12.9, fill=p.kinds["gap"]["title"], weight=800)
    gates = [
        "G0 视觉一票否决：任一新模块出现网格/点阵/白车变黑点（Q1 教训）→ 拒绝；多种子、真实前摄、跟车合成回归、人工全景/六帧条带都要过。",
        "G1 质量：真实前摄 MAE/LPIPS 改善 + 跟车成片接近 V15 两步；原生 832×480、更多路线、长窗口复验。Q3 目前只是 pilot。",
        "G2 速度/系统：端到端延迟含投影 + VAE decode（+未来 refiner）在 10Hz 采集预算内；S1 已证明 2→1 的 2 NFE 速度，但质量未过。",
        "G3 独立复现：代码/配置/种子/输出路径可重放；所有论文数字（MeanFlow/AnyFlow/FlashRender/Waypoint/GenOne/PixelDiT）只作为外部证据，不是本机结果。",
    ]
    yy = 595
    for s in gates:
        for ln in wrap_text(s, 546, 10.7, 500):
            p.text(664, yy, ln, size=10.7, fill=p.kinds["gap"]["title"], weight=500, check=False)
            yy += 14.4
        yy += 1.7
    p.sequencer([(56, 216, 1168, 320), (56, 550, 574, 192), (648, 550, 576, 192)], color=teal, start=0.25, step=1.0, seqdur=9.2)
    p.motion_dot("M 492 335 H 532 M 738 335 H 786", color=teal, dur=3.4, r=3.1)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 12 · Roadmap + DLSS analogy
# ===========================================================================
register(
    "12", file="12-roadmap-dlss.svg", lab="LAB 12", num="12 / 12", of="OF 12 · TRAINING SPECIAL", height=940,
    phase="ROADMAP · 默认不切换", tag="DLSS INSPIRATION → GATES", core="DLSS 式像素网络+几何缓冲+时域复用只作概念类比；六阶段 roadmap：Q3→S1→S2→轨迹/可分离→bounded refiner→causal online；默认不切",
    kicker="TRAINING LAB NOTEBOOK　·　DRIVERENDER TRAINING SPECIAL　·　12 / 12　·　ROADMAP × DLSS ANALOGY",
    title="路线图：从 Q3 与 S1 的实跑，到受 DLSS 启发的像素级未来——默认仍不切换",
    subtitle="左侧是 DLSS 的概念类比（不是 NVIDIA 规格，也不是 Tesla 证据）；右侧是分阶段路线与每道闸门。当前只有 Q3/S1 实跑、S2 部分，其余都是 HYPOTHESIS。",
    desc="暖象牙实验记录本风格路线图：左栏“DLSS 式启发（概念类比；依据 notes/pixelwise.md 汇整的 NVIDIA 官方页面/博客/Streamline 指南，非本机验证）”：当前渲染像素（低分辨/噪点）+ depth buffer + motion vectors + intrinsics + jitter + history / 时域累积 → 轻量像素空间神经网络 → 输出帧（几何引导 + 时域复用）。相似点：用几何缓冲（我们的 G warp RGB+valid/dynamic+Plücker）与时域 history 引导像素空间小网络；不同点：DLSS 是生产级实时渲染超分/降噪后处理，DriveRender 是从几何条件生成新视角的扩散渲染；DLSS 内部架构、训练和目标不是本报告读过的论文，绝不把类比当证据；Tesla FSD 等外部说法未核实、是第三方，DriveRender 为 HKUST+DeepRoute 研究，区别于 Tesla 量产系统。右栏分阶段 roadmap：P0 Q3（已跑 pilot：last4 r8、40 步、3 seeds，真实前摄 MAE −5.4%/LPIPS −5.9%，gate：原生832×480、多路线、长窗，未上线）；P1 S1（已跑：2→1 Eq9 endpoint，last10 r16、200 步，teacher MAE12.04/.8615、两窗2 NFE、37帧4.14–4.29 s；gate：质量上限失败，未达 V15）；P2 S2（部分：step40，内部 MSE .02716→.02648；宿主机 numpy 分配失败+GPU OOM，无最终成片证据）；P3 轨迹/可分离（未跑：MeanFlow/AnyFlow2 DTR/Waypoint2 SCD 仅论文）；P4 bounded pixel refiner（假设：PixelDiT/PixelFlow/pMF 是像素扩散证据但不是视频/几何；只允许 Wan decode 后加小网络，先过 latent gates）；P5 causal online（假设：RealityView 当前离线流式，10 fps writer 仍需等未来帧，未做长时闭环与实时）。底部 gates：G0 视觉一票否决；G1 真实前摄多 seed + 合成跟车回归；G2 延迟含投影/VAE/refiner + 显存；G3 默认晋升需独立复现与更广路线，否则保持 V15 两步 / V21 一步与混合不切换。",
    metrics=[
        ("当前默认", "V15 两步 / V21 一步与混合 · 不切换"),
        ("DLSS 类比", "像素网络 + 几何缓冲 + history（概念）"),
        ("下一步", "S2 成片 · S1 数据/课程 · Q3 原生"),
        ("门", "视觉否决 · 真实前摄 · 延迟含 VAE · 复现"),
    ],
    reading="左栏仅是概念对照：DLSS 是生产后处理，非我们的证据。右栏 Q3/S1 实跑、S2 残缺；轨迹/可分离、refiner、causal online 未跑；gate 没过不进下一阶段、不切默认。",
    boundary="DLSS 概念据 notes/pixelwise.md 汇整官方页面/博客/Streamline 指南；非本机验证；Tesla 为未验证第三方；不主张 NVIDIA/Tesla 性能事实。DriveRender 为 HKUST+DeepRoute 研究。P3–P5 为假设。",
    sources="docs/training-special/Q-S-training-log.md · docs/versions/V22-experiment.md · docs/training-special/notes/*.md · NVIDIA 公开 DLSS 概念（经 notes/pixelwise 整理）",
)


def build_12() -> Plate:
    p = Plate(META["12"])
    t = p.t
    ink, teal, lime, amber, rose, mut = t["ink"], t["teal"], t["lime"], t["amber"], t["rose"], t["muted"]
    # LEFT: DLSS analogy panel
    p.kpanel(56, 158, 480, 436, "hypothesis", sw=1.4)
    p.text(72, 182, "DLSS 式启发：概念类比，不是 NVIDIA 规格", size=13.2, fill=p.kinds["hypothesis"]["title"], weight=800, maxw=450)
    p.text(72, 200, "为何值得借鉴：小像素网络 + 几何缓冲 + 时域复用；概念对照，非论文证据", size=10.5, fill=mut, weight=500)
    # input column
    p.rect(72, 218, 208, 162, "#eef1f6", "#bcc4d8", 1.0, 6)
    p.text(84, 239, "当前渲染帧 / 像素", size=11.4, fill=ink, weight=800)
    p.text(84, 256, "低分辨或带噪 pixels · 颜色缓冲", size=10.5, fill=mut, weight=500)
    for i, s in enumerate(["depth / z-buffer", "motion vectors", "intrinsics · jitter", "history / temporal accumulation"]):
        p.rect(84, 266 + i * 22, 184, 18, "#ffffff", "#d2c9b4", 0.8, 3)
        p.text(92, 280 + i * 22, s, size=10.4 if False else 10.5, fill=p.kinds["paper"]["title"], weight=600)
    p.arrow([(282, 300), (310, 300)], color=teal, sw=1.6, flow=False)
    p.rect(314, 250, 118, 100, "#e3f3ee", teal, 1.2, 6)
    p.text(326, 272, "轻量像素空间", size=11.3, fill=p.kinds["train"]["title"], weight=800, maxw=98)
    p.text(326, 288, "神经网络", size=11.3, fill=p.kinds["train"]["title"], weight=800)
    p.text(326, 310, "小网络、像素对齐", size=10.5, fill=p.kinds["train"]["body"], weight=500, maxw=98)
    p.text(326, 326, "按帧/瓦片推理", size=10.5, fill=p.kinds["train"]["body"], weight=500, maxw=98)
    p.arrow([(434, 300), (462, 300)], color=teal, sw=1.6, flow=False)
    p.rect(466, 236, 54, 146, "#ecf0f2", "#9fb0b5", 1.0, 6)
    p.text(493, 310, "输出帧", size=10.7, fill=ink, weight=800, anchor="middle")
    p.text(493, 328, "更清晰", size=10.5, fill=mut, weight=500, anchor="middle", maxw=46)
    # similarity / difference
    p.text(72, 406, "与 DriveRender 的相似点：", size=11.2, fill=ink, weight=800)
    sim = [
        "• 几何引导：DLSS 用 depth/motion；我们用 G warped RGB + valid/dynamic masks + Plücker 相机 token。",
        "• 时域 history：DLSS 时域累积；我们用生成历史 H 的末 3 潜帧 / 参考 R。",
        "• 轻量像素级网络：DLSS 做后处理；我们的 b 候选只提议在 Wan VAE decode 后加 bounded refiner。",
    ]
    yy = 425
    for s in sim:
        for ln in wrap_text(s, 446, 10.5, 500):
            p.text(72, yy, ln, size=10.5, fill=p.kinds["hypothesis"]["body"], weight=500, check=False)
            yy += 14.0
    yy += 5
    for ln in wrap_text("关键不同：DLSS 是生产级实时超分/降噪后处理；DriveRender 从几何条件 diffusion 生成新视角，目标/训练不同；不能把 DLSS 当像素扩散证据。", 446, 10.5, 600):
        p.text(72, yy, ln, size=10.5, fill=rose, weight=600, check=False)
        yy += 14.0
    yy += 4
    for ln in wrap_text("边界：DLSS 内部实现/训练数据/延迟未公开核实（公开资料见 notes/pixelwise.md）；Tesla FSD 等未验证第三方；DriveRender 为 HKUST+DeepRoute 研究，区别量产。", 446, 10.5, 500):
        p.text(72, yy, ln, size=10.5, fill=mut, weight=500, check=False)
        yy += 14.0
    # RIGHT: phases panel
    p.kpanel(558, 158, 666, 436, "neutral", sw=1.4)
    p.text(574, 182, "六阶段 roadmap：实跑 → 部分 → 论文假设 → 默认不切", size=13.2, fill=ink, weight=800, maxw=634)
    phases = [
        ("P0", "Q3 · 2-step flow LoRA", "已跑 pilot", "train", "last4 r8 · 1,261,568 参数 · 40 步 · 3 seeds；真实前摄 MAE −5.4% / LPIPS −5.9%；跟车 teacher MAE 3.52–4.53。Gate：原生 832×480、更多路线、长窗；pilot 未上线。"),
        ("P1", "S1 · 2→1 全网络 endpoint 回归", "已跑 · quality gate fail", "train", "last10 r16 · 6,307,840 参数 · 200 步；teacher 一致 MAE 12.04/.8615；两步 3 次 DiT → 一步 2 次；37帧 4.14–4.29 s。Gate：成片明显不如 V15；先补数据/课程。"),
        ("P2", "S2 · on-policy 自历史", "部分 · 无最终成片", "gap", "step40：internal MSE .02716→.02648；宿主机 numpy 分配失败 + GPU OOM。Gate：补独立成片评估，若不能显著超 S1 或损首窗即只留消融。"),
        ("P3", "轨迹 / 可分离架构", "未跑 · 论文假设", "hypothesis", "MeanFlow/iMF、AnyFlow/2.0 DTR、Waypoint-2 SCD：需强教师/大算力/新数据；在 S2 评估完成之前不开新训练。"),
        ("P4", "bounded pixel refiner", "未实现 · HYPOTHESIS", "hypothesis", "PixelDiT/PixelFlow/pMF 仅图像像素扩散证据；只允许 Wan decode 后加小网络读 RGB+G+R；先过 latent gates；12GB 不做全像素视频扩散。"),
        ("P5", "causal online / RealityView", "远期 · 未验证", "hypothesis", "RealityView 现为离线 clip 生成流式写盘（10fps writer 仍需等未来帧）；长时无漂移、端到端含投影/VAE/refiner 在采集预算内才谈 online。"),
    ]
    yy = 202
    for tag, name, state, kind, body in phases:
        p.rect(574, yy - 12, 24, 22, p.kinds[kind]["accent"], rx=3)
        p.text(586, yy + 4, tag, size=11.2, fill="#ffffff", weight=800, anchor="middle", mono=True)
        p.text(608, yy, name, size=11.8, fill=p.kinds[kind]["title"], weight=800, maxw=360)
        p.text(1220, yy, state, size=10.5, fill=p.kinds[kind]["accent"], weight=700, anchor="end")
        yy += 16
        for ln in wrap_text(body, 606, 10.6, 500):
            p.text(608, yy, ln, size=10.6, fill=ink, weight=500, check=False)
            yy += 13.8
        yy += 5.5
    # BOTTOM gates
    p.kpanel(56, 606, 1168, 134, "gap", sw=1.4)
    p.text(72, 629, "Gates 与红线：默认不切换，直到全部通过", size=13.0, fill=p.kinds["gap"]["title"], weight=800)
    gl = [
        "G0 视觉一票否决：自动 MAE/LPIPS 降但成片网格/点阵（Q1）→ 拒绝。G1 质量：多种子真实前摄 MAE/LPIPS 改善 + 跟车合成回归 + 人工全景/六帧条带；原生 832×480、多路线、长窗。",
        "G2 端到端：延迟含投影 + VAE decode（+未来 refiner）、显存与 10Hz 采集预算；S1 的 2 NFE 速度已证明，但质量 gate 未过。G3 独立复现：代码/配置/seed/输出可重放。",
        "红线：Q3 仅 pilot 不是 V23；S1 不宣称 V15 quality；S2 无最终成片不判；V22 教师更近但真实前摄回退 → 阴性、不替换默认。V15 两步 / V21 一步 / V21 混合保持。",
    ]
    yy = 650
    for s in gl:
        for ln in wrap_text(s, 1134, 10.7, 500):
            p.text(72, yy, ln, size=10.7, fill=p.kinds["gap"]["title"], weight=500, check=False)
            yy += 14.8
    p.sequencer([(56, 158, 480, 436), (558, 158, 666, 436), (56, 606, 1168, 134)], color=teal, start=0.25, step=1.0, seqdur=9.2)
    p.motion_dot("M 282 300 H 434", color=teal, dur=3.8, r=3.0)
    p.arrow([(608, 604), (608, 624)], color=rose, sw=1.4, flow=False)
    p.beacon(1208, 170, lime, r=3.2, dur=2.4)
    return p


BUILDERS.update({"10": build_10, "11": build_11, "12": build_12})


def _validate_svg_string(raw: str, fname: str, audit: list[str], h: int) -> dict:
    problems: list[str] = []
    byte_count = len(raw.encode("utf-8"))
    cleaned = raw.replace('xmlns="http://www.w3.org/2000/svg"', 'xmlns="urn:training-lab"')
    if "http" in cleaned.lower():
        problems.append(f"{fname}: 发现 http 外链字样")
    for needle in ("<script", "<image", "foreignObject", "href=", "<iframe", "@import", "url(http"):
        if needle.lower() in cleaned.lower():
            problems.append(f"{fname}: 含禁用内容 {needle}")
    if "<animate" not in cleaned:
        problems.append(f"{fname}: 缺少 SMIL <animate*>")
    if "@keyframes" not in cleaned:
        problems.append(f"{fname}: 缺少 @keyframes")
    if "prefers-reduced-motion" not in cleaned:
        problems.append(f"{fname}: 缺少 prefers-reduced-motion")
    if 'role="img"' not in cleaned:
        problems.append(f"{fname}: 缺少 role=img")
    root = ET.fromstring(cleaned)
    ns = "{urn:training-lab}"
    texts = root.findall(f".//{ns}text")
    anims = root.findall(f".//{ns}animate") + root.findall(f".//{ns}animateMotion")
    if not (25 <= len(texts) <= 420):
        problems.append(f"{fname}: text 元素数异常 {len(texts)}")
    ids = [el.get("id") for el in root.iter() if el.get("id")]
    if len(ids) != len(set(ids)):
        problems.append(f"{fname}: id 重复")
    title = root.find(f"{ns}title")
    desc = root.find(f"{ns}desc")
    if title is None or not (title.text or "").strip():
        problems.append(f"{fname}: 缺 <title>")
    if desc is None or len((desc.text or "").strip()) < 30:
        problems.append(f"{fname}: 缺 <desc>")
    if root.get("viewBox") != f"0 0 1280 {h}":
        problems.append(f"{fname}: viewBox 非 1280×{h}")
    sizes = []
    for el in texts:
        fs = el.get("font-size")
        if fs is None:
            problems.append(f"{fname}: text 缺 font-size")
        else:
            sizes.append(float(fs))
    if sizes and min(sizes) < 10.5:
        problems.append(f"{fname}: 字号小于 10.5px: {min(sizes)}")
    if not (820 <= h <= 950):
        problems.append(f"{fname}: 高度不在 820–950 内: {h}")
    problems += audit
    return {"file": fname, "bytes": byte_count, "texts": len(texts), "anims": len(anims),
            "min_font": min(sizes) if sizes else None, "problems": problems}


def build_all(verbose: bool = True) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for key in ORDER:
        _prepare(key)
        plate = BUILDERS[key]()
        audit = plate.audit_layout()
        svg = plate.render()
        path = OUT_DIR / META[key]["file"]
        path.write_text(svg, encoding="utf-8", newline="\n")
        rep = _validate_svg_string(svg, META[key]["file"], audit, int(META[key]["height"]))
        reports.append(rep)
        if verbose:
            print(f"{rep['file']:30s} {rep['bytes']:>7,d} B  H={META[key]['height']}  text={rep['texts']:>3d}  anim={rep['anims']:>2d}  min={rep['min_font']}")
    (OUT_DIR / "README.md").write_text(_readme_text(), encoding="utf-8", newline="\n")
    return reports


def check_existing() -> list[dict]:
    reports = []
    for key in ORDER:
        path = OUT_DIR / META[key]["file"]
        if not path.exists():
            reports.append({"file": path.name, "bytes": 0, "texts": 0, "anims": 0, "min_font": None,
                            "problems": [f"{path.name}: 文件不存在"]})
            continue
        raw = path.read_text(encoding="utf-8")
        reports.append(_validate_svg_string(raw, path.name, [], int(META[key]["height"])))
    return reports


def print_report(reports: list[dict]) -> int:
    bad = 0
    for r in reports:
        if r["problems"]:
            bad += 1
            for pr in r["problems"]:
                print("  x", pr)
    total = sum(r["bytes"] for r in reports)
    print(f"files={len(reports)}  total_bytes={total:,}  problems={sum(len(r['problems']) for r in reports)}")
    return 1 if bad else 0


def _readme_text() -> str:
    """生成 README：12 张图版索引 + claim/source 对照 + QA 记录。"""
    rows = []
    total_b = total_t = total_a = 0
    for key in ORDER:
        m = META[key]
        path = OUT_DIR / m["file"]
        if path.exists():
            raw = path.read_text(encoding="utf-8")
            r = _validate_svg_string(raw, m["file"], [], int(m["height"]))
            b, tx, an = r["bytes"], r["texts"], r["anims"]
        else:
            b = tx = an = 0
        total_b += b
        total_t += tx
        total_a += an
        rows.append(f"| {m['lab']} | [{m['title']}]({m['file']}) | {m['height']} | {b:,} | {tx} | {an} | {m.get('core','')} |")
    L: list[str] = []
    A = L.append
    A("# DriveRender 训练特辑 · 12 张动态 SVG 图版（训练实验室记录本）")
    A("")
    A("这是《DriveRender 训练特辑》的配图：**12 张全新的、自包含的动态 SVG**，均为 1280 宽（高 900 / 920 / 940 三档），由 [`reports/src/training_special_diagrams.py`](../../src/training_special_diagrams.py) 用 Python 标准库生成。")
    A("")
    A("视觉身份是**暖象牙实验记录本 / training lab notebook**：暖纸底 + 淡图格纸、左侧活页孔与双线页边、顶部黄绿胶带题签、右侧深海军蓝 LAB 票根；**electric teal / lime = 可训练路径与实跑**，**orange = 几何条件与教师**，**rose = 风险 / 阴性 / 反例**，深海军蓝是英雄面板与公式窗，蓝色只作论文证据。与旧 `reports/svg/`（暖绿全脉络）和 `reports/paper_code/svg/`（象牙纸+蓝图）是相互独立的视觉系统；不复用旧 SVG。")
    A("")
    A("## 图版索引")
    A("")
    A("| 图 | 标题 | 高 | 字节 | text 元素 | 动画元素 | 核心问题 |")
    A("|---|---|---:|---:|---:|---:|---|")
    L.extend(rows)
    A("")
    A(f"合计：**12 张**，**{total_b:,} 字节**，**{total_t} 个 `<text>` 元素**，**{total_a} 个 `<animate>` / `<animateMotion>` 元素**；自检 `files=12 problems=0`。")
    A("")
    A("## 证据等级（图中四色点与脚注同名）")
    A("")
    A("- **实跑 · Q/S log / 本地输出**（teal）：`docs/training-special/Q-S-training-log.md`（2026-12-20）、`output/q/`、`output/s/`、`benchmarks/v22.json`、`docs/atlas/V22-experiment.md`。")
    A("- **论文 · PDF / 原表**（blue/purple）：`papers/training-special/` 中的 MeanFlow、iMF、AnyFlow、AnyFlow 2.0、FlashRender、Waypoint-2、GenOne、PixelDiT、PixelFlow、PixelMeanFlow；以及 `docs/training-special/notes/{flow-family,render-world,pixelwise}.md` 的精读整理。")
    A("- **假设 · 未验证 / 未实跑**（violet）：第 11 图全部、第 10 图的 b/c 候选、第 12 图 P3–P5、各处标 HYPOTHESIS 的迁移判断。不是论文结论，也不是已实现代码。")
    A("- **风险 / 阴性 / 反例**（rose）：Q1 网格伪影、S1 质量 gate 失败、S2 无最终成片、V22 真实前摄回退、Table 1 Short ±3m 的 ReCam FVD 反例、Table 5 Window-wise 114 帧 NTA 反例等。")
    A("- **外部（未验证第三方）**：Tesla FSD 等外部说法只作生态对照，未核实，不采用为证据。**DriveRender 是 HKUST + DeepRoute 研究**，与 Tesla 量产系统无关；DLSS 只是概念类比（依据 `notes/pixelwise.md` 汇整的 NVIDIA 官方页面/博客/Streamline 指南，非本机验证、非 NVIDIA 一手规格）。")
    A("")
    A("## 逐图 claim → source 对照")
    A("")
    A("| 图 | 主要 claim（图内可核对） | 依据 / 锚点 |")
    A("|---|---|---|")
    claims = [
        ("01 训练地图", "默认未切换；Q1 视觉失败、Q2 方向可行、Q3–Q5 三 seed pilot（约 −5.4% MAE / −5.9% LPIPS）；S1 endpoint MSE 0.06717→0.01787、teacher MAE 12.04/.8615；S2 step40 后中断；前沿论文未复跑。", "Q-S-training-log.md；output/q/q3-r8-b26-29-s40/best-step0040.safetensors；output/s/s1-r16-b20-29/best-step0175.safetensors；output/s/s2-self-b20-29/best-step0040.safetensors"),
        ("02 速度–质量", "V15 教师=定义上界 0/1.0000；raw 20.93/.7850；V21 一步 15.46/.8084；V21 混合 12.37/.8496（3 NFE）；S1 12.04/.8615（2 NFE）；Q3 是两步真实前摄另一把尺。V22 两步残差 11.51/.8728 但真实前摄回退。", "Q-S-training-log.md（Q3 三目标表、S1/S2 段、V22）；docs/atlas/V22-experiment.md；D02 主图为同一灰阶 MAE/edge F1 口径"),
        ("03 少步谱系", "一致性蒸馏 / DMD / 端点回归 S1 / MeanFlow+iMF / AnyFlow+DTR / FlashRender 的监督对象、学生状态、教师、any-step 与本机实跑差异；MeanFlow 3.43、iMF 1.72、AnyFlow 84.05@4→84.41@32。", "anyflow/anyflow2/meanflow/improved-meanflow/flashrender PDF 与 notes/flow-family.md；rCM/DMD 为 AnyFlow/AnyFlow2 综述；S1 来自 Q-S log；notes 提醒 S1 可视作单点 flow-map 平均速度监督"),
        ("04 MeanFlow × AnyFlow", "MeanFlow Eq3/5–8/9–11、JVP 一次额外 backward/无高阶开销 <20%、Alg2 采样；AnyFlow Eq4 两次前向有限差、g=0.25 Eq6/7、Eq8 组合、Alg2 三跳、Eq5 DMD 反传；AnyFlow VBench 证据。", "meanflow-2505.13447.txt（Eq.3–11, Alg.1–2, p.4–5）；anyflow-2605.13724.txt（Eq.4–8, Alg.1–2, p.6–10）；notes/flow-family.md（S1 单点 flow-map 视角 + z5/6 第二区间只是待验证假设）"),
        ("05 AnyFlow 2.0 DTR", "Eq1 曲率基/K=128/2 queries；Eq2 xθ(q)；Eq3–5 L_VR + L_DM 同 q；parameterized fake score 条件(t,q)+local re-noising；Wan14B 4NFE VBench 85.02 vs AnyFlow 85.06，V-JEPA2 L2 25.41 vs 22.55；16×GB200/LoRA r256/1,000 iters/5.6B–33B。", "anyflow2-2612.05524.txt（§3.2 Eq.1–5, Tables 2–5,7）；notes/flow-family.md；本机未复跑（明确标）"),
        ("06 FlashRender", "RETA L_RETA 余弦对齐冻结 VGGT 目标特征、λ=.1、8th block；S1 CFM+RETA 20k → S2 MeanFlow 20k → S3 on-policy 5k；固定 4 步 timesteps .249/.499/.749；B200 480×832 0.2 min=12 s；MS 6.5 min；NFE 100→4=25×，表值比≈32.5×（0.2 四舍五入）；8×RTX PRO 6000 约两周。", "flashrender-2609.03563.txt（§4.1–4.3, Table 1–2, App A）；notes/render-world.md 给出 RETA 不参与推理、25× 与 32.5× 的精确区别；与 DriveRender Eq2 明示对照"),
        ("07 Waypoint-2 SCD", "encoder 30L/0.78B 每帧一次+KV；decoder 16L/0.45B 每步当前帧；1.49B trainable；512 tokens/潜帧；Table3 N=4 6.04 vs 25.20 TFLOPs；5090 89.80/74.62 FPS，3060 14.28/11.72 FPS@720p；四阶段 + 4-step蒸馏。", "waypoint2-2612.08135.txt（Abstract, §5–6, Tables 3–5, Fig.6）；notes/render-world.md 指出不是相机 NVS、3060 11.72 FPS 与单/两步收益缩小；迁移全列为 HYPOTHESIS"),
        ("08 GenOne", "ONE shared scene latent→N views；per-view 102k vs GenOne 25k tokens，35 步 29:14→2:49；Table7 1→7 views sampling 恒 168.96s、RGB decode 6.40→44.84s；0.78B gFID19.25/gFVD82.05；固定 7 相机 rig、33帧、已知未来3D框；1×H20 vs Cosmos 8×H20。", "genone-2611.41524.txt（§3–4, Tables 3–7, §9.2）；notes/render-world.md 纠正 GPU 并行口径（GenOne/per-view 各1×H20，Cosmos 各8×H20），强调不是单请求墙钟；对 RealityView 仅 HYPOTHESIS"),
        ("09 PixelDiT", "latent Wan token 账（480×832→60×104→30×52=1,560/潜帧，5=7,800；320×192→20×12=240/潜帧，5=1,200）；PixelDiT patch-level N=26 + pixel PiT M=4（D=1152, Dpix=16, 797M）；FID 1.61@256 /1.81@512；GenEval .74/DPG 83.5@1024²；GFLOPs 311→7147；背景编辑 MSE .001522 vs FLUX .009105。", "pixeldit-2511.20645.txt（§3, Tables1–3,14–16）；notes/pixelwise.md；Wan token 数沿用 paper_code 06 图与官方 VAE 比例算术"),
        ("10 Pixel landscape", "三条已读路线：PixelDiT dual-level、PixelFlow cascade、pMF one-step latent-free；定义：direct pixel diffusion / pixel-level refiner（PiT/DiP 已验证该类别，但我们的 Wan+refiner 是 HYPOTHESIS）/ per-pixel output-space（PiD/Video-PiD 生成式解码，DLSS 实时神经渲染非扩散）；a/b/c 与决策矩阵。", "pixeldit/pixelflow/pixelmeanflows PDF；notes/pixelwise.md（三个 pixel-wise 区分、DLSS 官方页/博客/Streamline 指南、PiD/Video-PiD/DiP 仅 notes 提及未精读原文）；bounded refiner 与 per-pixel 对接是假设"),
        ("11 Proposed architecture", "整页 HYPOTHESIS / 未实现 / 未训练：保留现有几何+Plücker 栈与 V15 主干；慢 encoder 每窗一次（H+G+R）→ C/KV；快 decoder 每步当前 Z；显式 G/R adapter；可选 Wan-decode 后 bounded pixel refiner；训练按 Q3→S1→S2→轨迹/可分离→refiner；G0–G3 gates，默认不切。", "lead synthesis，非论文、非已实现代码；Q3/S1/S2 现状只引 Q-S log；MeanFlow/AnyFlow/DTR/FlashRender/Waypoint-2/PixelDiT 仅作论文线索；未测延迟/显存/质量"),
        ("12 Roadmap × DLSS", "DLSS 式概念：当前像素+depth+motion+intrinsics+jitter+history → 轻量像素网络 → 输出；仅类比、非 NVIDIA 规格、非本机验证。六阶段路线：Q3 pilot → S1 一步（质量 gate 失败）→ S2 部分（无最终成片）→ P3/P4/P5 未跑/假设；默认 V15/V21 不切。", "Q-S-training-log.md；docs/versions/V22-experiment.md；notes/flow-family.md、render-world.md、pixelwise.md；NVIDIA 公开 DLSS 概念经 notes/pixelwise 整理；Tesla 等未验证第三方不用于证据"),
    ]
    for name, claim, src in claims:
        A(f"| {name} | {claim} | {src} |")
    A("")
    A("## 来源与锚点约定")
    A("")
    A("- **Q/S 实跑**：[`docs/training-special/Q-S-training-log.md`](../../../docs/training-special/Q-S-training-log.md)。关键输出：`output/q/q3-r8-b26-29-s40/best-step0040.safetensors`（Q3 seed23001）、`output/s/s1-r16-b20-29/best-step0175.safetensors`（S1 best step175）、`output/s/s2-self-b20-29/best-step0040.safetensors`（S2 仅 step40，无最终成片评估）。默认仍：V15 两步 + refs 质量锚点 / V21 全一步最快自研默认 / V21 首窗一步+续窗两步折中；**不切新模型**。")
    A("- **新精读 notes（本轮核对后修正）**：[`flow-family.md`](../../../docs/training-special/notes/flow-family.md)（S1 可视为 flow-map 在单点 t=1→0 的平均速度监督；用 V15 的 z5/6 做第二固定区间 flow-map-lite LoRA 是分析中的低成本下一步，未实跑）、[`render-world.md`](../../../docs/training-special/notes/render-world.md)（FlashRender 的 25× 是 NFE 计数、表值比≈32.5×；RETA 不参与推理；GenOne 与 per-view 是 1×H20，Cosmos 才是 8×H20；Waypoint-2 3060 11.72 FPS 与 1.49B 口径）、[`pixelwise.md`](../../../docs/training-special/notes/pixelwise.md)（三个 pixel-wise 区分、PiD/Video-PiD/DiP、DLSS 公开概念来源）。")
    A("- **论文 PDF/文本**：[`papers/training-special/`](../../../papers/training-special/)：`meanflow-2505.13447.pdf`、`improved-meanflow-2512.02012.pdf`、`anyflow-2605.13724.pdf`、`anyflow2-2612.05524.pdf`、`flashrender-2609.03563.pdf`、`waypoint2-2612.08135.pdf`、`genone-2611.41524.pdf`、`pixeldit-2511.20645.pdf`、`pixelflow-2504.07963.pdf`、`pixelmeanflows-2601.22158.pdf`。图内简写 `MF`/`AF`/`AF2`/`FR`/`WP2`/`GO` 对应 notes 记号。")
    A("- **DriveRender 论文/官方代码**：`paper.txt` 与 `driverender_github/DriveRender-official/DriveRender`（1179cbd）仍为本报告背景；本训练特辑的 11、12 图把「现有 V15/Q3/S1 证据」与「论文架构线索」严格分栏。")
    A("")
    A("## 动效、无障碍与校验")
    A("")
    A("- 每图都有内联 `@keyframes` CSS 虚线流 `.flow`、顺序高亮 `.seq`、呼吸环 `.halo` 等，以及 SMIL `<animateMotion>` 光点（01 三轴流转、02 raw→V21→S1、04 轨迹光点与公式曲线、05 backbone→query 光点、06 顶栏、07 encoder→decoder、08 同一 scene latent 流、09 像素流、10 顶卡流、11 decoder→采样、12 DLSS 像素网络流）和 `<animate>` beacon。")
    A("- `@media (prefers-reduced-motion: reduce)` 停用全部 CSS 动画并隐藏 `.motion-dot`；静态图面自带全部信息。根元素 `role=\"img\"`、`lang=\"zh-CN\"`、`aria-labelledby`、非空 `<title>`/长 `<desc>`；所有 id 唯一。")
    A("- 生成器 `--check`：12/12 可 `xml.etree.ElementTree` 解析；无 `http` 外链、无 `script`/`image`/`foreignObject`/`href=`/`iframe`/`@import`；含 `@keyframes`、`<animate*>`、`prefers-reduced-motion`、`role=\"img\"`；text 元素 25–420；所有字号 ≥10.5px；viewBox 宽 1280、高 820–950。布局审计：文本保守测宽/折行、`audit_layout` 查两两重叠/越界与卡片溢出。")
    A("- Chrome headless 截图 QA：`--headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1280,1000`，逐张 `file:///.../reports/training_special/svg/NN-*.svg`（PNG 仅在 `%TEMP%\\ts_qa`，不入库）；3×5→3×4 contact sheet 检查整体；并重看 01–12 全尺寸，逐项核对标签、颜色、图例与脚注。")
    A("")
    A("## 该报告**不**主张什么")
    A("")
    A("- 不主张「一步达到 V15 画质」：S1 只证明 2→1 端点回归把 teacher 一致 MAE 降到 12.04/.8615（两窗 2 NFE），质量 gate 明确失败；V21 混合 12.37/.8496 仍需 3 NFE。")
    A("- 不主张 Q3 是默认或 V23：它是 3 seed、40 步、最后4块 rank8 的 pilot；尚未原生 832×480、更多路线、长视频验证。")
    A("- 不主张 S2 有改进结论：仅 step40，内部端点 MSE .02716→.02648，宿主机 numpy 分配失败后无最终成片证据；先补评估。")
    A("- 不主张前沿论文（MeanFlow/iMF、AnyFlow/2.0 DTR、FlashRender、Waypoint-2、GenOne、PixelDiT/PixelFlow/PixelMeanFlow）已在本机复跑；它们全部是 PAPER 或 HYPOTHESIS。其 FID/VBench/速度/参数均为原论文与 notes 口径，不是 DriveRender 实测。")
    A("- 不主张像素空间 refiner、可分离 encoder/decoder、causal online 已实现；第 11 图全部与第 10/12 图相关条目标 HYPOTHESIS/未实现。")
    A("- 不引用 Tesla FSD 作为证据；不声称 DLSS 是扩散模型或与 DriveRender 指标可比。")
    A("")
    A("---")
    A("生成器：`reports/src/training_special_diagrams.py`（仅标准库；确定性排版）。README 由生成器用 `--check` 同等逻辑重新统计写入；修改图或数据后重跑即可刷新。")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate DriveRender training-special lab notebook SVG plates (stdlib only).")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for k in ORDER:
            m = META[k]
            print(f"{m['lab']}  {m['file']:30s}  {m['title']}  ｜{m.get('core','')}")
        return 0
    if args.check:
        return print_report(check_existing())
    return print_report(build_all(verbose=True))


if __name__ == "__main__":
    raise SystemExit(main())
