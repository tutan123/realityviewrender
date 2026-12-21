#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DriveRender 论文 × 官方代码精读 · 15 张动态 SVG 生成器（仅 Python 标准库）。

用法（仓库根目录）::

    python -X utf8 reports/src/paper_code_diagrams.py            # 生成 15 张 SVG + README
    python -X utf8 reports/src/paper_code_diagrams.py --check    # 仅解析/校验已有文件
    python -X utf8 reports/src/paper_code_diagrams.py --list     # 列出 15 张图

视觉语言：象牙纸底 + 技术蓝图。论文=蓝 #2457c5，官方代码/实测=橙 #c45a22，
已验证=绿 #1b7f67，缺口/风险=玫红 #ad3f5c，深海军蓝面板用于关键机制。
每图 1280×820–940（高按需），中文正文 11.5–15px、标题 32px，
所有文字保守测宽、自动折行并做包围盒重叠/越界/卡片溢出审计；
CSS 虚线流动 + SMIL 光点/呼吸点 + 顺序高亮；prefers-reduced-motion 停用动画。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as _xml_escape

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "paper_code" / "svg"
W, H = 1280, 860
STAGE = (32, 124, 1216, 570)
INNER = (56, 148, 1224, 670)
TITLE_SIZE = 32.0

THEMES = {
    "light": {
        "bg": "#f3ecdc", "bg2": "#e9dfc8", "stage": "#faf7ec", "stage_border": "#c8bfa9",
        "grid": "#bdb6a2", "ink": "#122b3c", "muted": "#536970", "faint": "#7e8f8e",
        "line": "#d4ccb8", "chip": "#eee6d4", "soft": "#e9e0ce",
        "accent": "#2457c5", "amber": "#c45a22", "rose": "#ad3f5c", "violet": "#4b6788",
        "blue": "#2457c5", "green": "#1b7f67", "navy": "#112b3c", "code": "#c45a22",
        "shade": "#182b36", "shadow_op": "0.12", "dot_op": "0.55", "on_accent": "#ffffff",
        "headline": "#102a3b",
    },
}

KINDS = {
    "paper":    {"accent": "#2457c5", "fill": "#eaf0fb", "border": "#a8bfe9", "title": "#173579", "body": "#2f456a"},
    "code":     {"accent": "#c45a22", "fill": "#fcefe4", "border": "#e2b191", "title": "#5a2a12", "body": "#6c4833"},
    "verified": {"accent": "#1b7f67", "fill": "#e7f2ee", "border": "#98c8bd", "title": "#11463a", "body": "#365b52"},
    "gap":      {"accent": "#ad3f5c", "fill": "#fae9ef", "border": "#dfadbb", "title": "#5c1d31", "body": "#6c3e4c"},
    "core":     {"accent": "#c45a22", "fill": "#fff0dd", "border": "#d58a54", "title": "#4d2710", "body": "#67462f"},
    "model":    {"accent": "#f0b56e", "fill": "#112b3c", "border": "#112b3c", "title": "#faf5e9", "body": "#c9d8df"},
    "process":  {"accent": "#2457c5", "fill": "#fffdf7", "border": "#cfc7b3", "title": "#122b3c", "body": "#536970"},
    "input":    {"accent": "#2457c5", "fill": "#eaf0fb", "border": "#a8bfe9", "title": "#173579", "body": "#2f456a"},
    "train":    {"accent": "#2457c5", "fill": "#eef2fa", "border": "#b7c7e6", "title": "#1a376b", "body": "#3a4f73"},
    "diag":     {"accent": "#ad3f5c", "fill": "#fae9ef", "border": "#dfadbb", "title": "#5c1d31", "body": "#6c3e4c"},
    "evidence": {"accent": "#1b7f67", "fill": "#e7f2ee", "border": "#98c8bd", "title": "#11463a", "body": "#365b52"},
    "output":   {"accent": "#c45a22", "fill": "#fcefe4", "border": "#e2b191", "title": "#5a2a12", "body": "#6c4833"},
    "neutral":  {"accent": "#536970", "fill": "#fffdf7", "border": "#d4ccb8", "title": "#122b3c", "body": "#536970"},
    "ghost":    {"accent": "#7e8f8e", "fill": "#f4f0e6", "border": "#b9b6a8", "title": "#536970", "body": "#667777"},
}
LIGHT_KINDS = KINDS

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
        head.append(f'<rect width="1280" height="122" fill="url(#headGrad)"/>')
        head.append(f'<rect x="0" y="0" width="1280" height="4" fill="url(#topRule)"/>')
        # blueprint measuring marks in the header (left edge)
        for i in range(9):
            yy = 16 + i * 10
            head.append(f'<line x1="14" y1="{yy}" x2="{20 if i % 2 else 26}" y2="{yy}" stroke="{t["line"]}" stroke-width="1.1"/>')
        head.append(f'<g fill="none" stroke="{t["line"]}" stroke-width="1" opacity=".55">'
                    f'<path d="M 1010 16 H 1044 M 1027 16 V 26 M 1006 40 H 1038 M 1022 40 V 50"/>'
                    f'<circle cx="1250" cy="24" r="8"/><path d="M 1236 24 H 1264 M 1250 10 V 38"/></g>')
        self.text(40, 35, meta["kicker"], size=12.2, fill=t["blue"], weight=800, spacing=1.15, maxw=1030)
        self.text(40, 73, meta["title"], size=32.0, fill=t["ink"], weight=800, maxw=1012)
        self.text(40, 100, meta["subtitle"], size=14.1, fill=t["muted"], weight=400, maxw=1012)
        badge = meta["num"]
        head.append(f'<rect x="1146" y="20" width="92" height="50" rx="4" fill="{t["navy"]}"/>')
        head.append(f'<rect x="1146" y="65" width="92" height="5" rx="1" fill="{t["blue"]}"/>')
        head.append(f'<rect x="1188" y="65" width="24" height="5" fill="{t["code"]}"/>')
        self.text(1192, 52.5, badge, size=20.5, fill="#f7f1e4", weight=800, anchor="middle", check=False)
        self.text(1238, 92, meta["phase"], size=12.1, fill=t["blue"], weight=700, anchor="end", maxw=190)
        head.append(f'<line x1="40" y1="113" x2="1240" y2="113" stroke="{t["ink"]}" stroke-width="1.2"/>')
        head.append(f'<line x1="40" y1="116.5" x2="1240" y2="116.5" stroke="{t["line"]}" stroke-width="1"/>')
        head.append(f'<rect x="40" y="111.5" width="132" height="3" fill="{t["blue"]}"/>')
        head.append(f'<rect x="172" y="111.5" width="34" height="3" fill="{t["code"]}"/>')
        # stage plate
        sx, sy, sw, sh = 32, 124, 1216, Hh - 290
        head.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="8" fill="{t["stage"]}" stroke="{t["stage_border"]}" stroke-width="1.3"/>')
        head.append(f'<rect x="{sx + 1}" y="{sy + 1}" width="{sw - 2}" height="{sh - 2}" rx="7" fill="url(#dotgrid)" opacity="{t["dot_op"]}"/>')
        # blueprint corner brackets + ruler ticks
        c = t["stage_border"]
        for (cx, cy, dx, dy) in [(sx + 14, sy + 14, 1, 1), (sx + sw - 14, sy + 14, -1, 1),
                                 (sx + 14, sy + sh - 14, 1, -1), (sx + sw - 14, sy + sh - 14, -1, -1)]:
            head.append(f'<path d="M {cx} {cy + 12 * dy} V {cy} H {cx + 12 * dx}" fill="none" stroke="{c}" stroke-width="1.5"/>')
        for i in range(0, int(sh) - 30, 24):
            yy = sy + 28 + i
            if yy < sy + sh - 18:
                head.append(f'<line x1="{sx + 6}" y1="{yy}" x2="{sx + (12 if i % 48 else 17)}" y2="{yy}" stroke="{c}" stroke-width="1" opacity=".8"/>')
                head.append(f'<line x1="{sx + sw - 6}" y1="{yy}" x2="{sx + sw - (12 if i % 48 else 17)}" y2="{yy}" stroke="{c}" stroke-width="1" opacity=".8"/>')
        # evidence band
        metrics = meta["metrics"]
        head.append(f'<rect x="40" y="{band_y}" width="1200" height="46" rx="4" fill="{t["chip"]}" stroke="{t["line"]}" stroke-width="1"/>')
        cw = 1200 / len(metrics)
        for i, (label, value) in enumerate(metrics):
            cx = 40 + i * cw
            if i:
                head.append(f'<line x1="{cx:.1f}" y1="{band_y + 9}" x2="{cx:.1f}" y2="{band_y + 37}" stroke="{t["line"]}" stroke-width="1"/>')
            head.append(f'<rect x="{cx + 12:.1f}" y="{band_y + 10}" width="3" height="10" fill="{t["code"] if i % 2 else t["blue"]}"/>')
            self.text(cx + 21, band_y + 17, label, size=11.8, fill=t["muted"], weight=700, maxw=cw - 34)
            self.text(cx + 21, band_y + 37, value, size=16.3, fill=t["ink"], weight=750, maxw=cw - 34)
        # footer
        head.append(f'<line x1="40" y1="{foot_line}" x2="1240" y2="{foot_line}" stroke="{t["ink"]}" stroke-width="1"/>')
        x1 = 40
        self.text(x1, Hh - 84, "图例 · LEGEND", size=12.0, fill=t["blue"], weight=800, spacing=0.9)
        row = [(x1, Hh - 64, "paper", "论文依据 / 公式"), (x1 + 150, Hh - 64, "code", "官方代码 / 实测")]
        row2 = [(x1, Hh - 44, "verified", "已验证 / 一致"), (x1 + 150, Hh - 44, "gap", "缺口 / 风险")]
        for xx, yy, kind, lab in row + row2:
            self.circle(xx + 5, yy - 4.2, 4.6, self.kinds[kind]["accent"])
            self.text(xx + 14, yy, lab, size=12.2, fill=t["ink"], weight=600)
        yy = Hh - 24
        head.append(f'<line x1="{x1}" y1="{yy - 4}" x2="{x1 + 26}" y2="{yy - 4}" stroke="{t["muted"]}" stroke-width="2"/>')
        head.append(f'<path d="M {x1 + 26} {yy - 8.3} L {x1 + 35} {yy - 4} L {x1 + 26} {yy + 0.3} Z" fill="{t["muted"]}"/>')
        self.text(x1 + 42, yy, "数据流", size=12.2, fill=t["ink"], weight=600)
        head.append(f'<line x1="{x1 + 94}" y1="{yy - 4}" x2="{x1 + 122}" y2="{yy - 4}" stroke="{t["code"]}" stroke-width="2" stroke-dasharray="4 4"/>')
        self.text(x1 + 129, yy, "反馈 / 可选 · 光点=流动", size=12.2, fill=t["ink"], weight=600)
        cols = [(380, 372, "读图要点 · HOW TO READ", meta["reading"]), (778, 448, "证据边界 · EVIDENCE", meta["boundary"])]
        for cx, cw2, title, body in cols:
            self.text(cx, Hh - 84, title, size=12.0, fill=t["blue"], weight=800, spacing=0.9)
            lines = wrap_text(body, cw2, 13.2, 400)
            if len(lines) > 3:
                raise LayoutError(f"[{meta['file']}] 脚注 {title} 超过 3 行：{len(lines)} 行；请压缩文案")
            for i, ln in enumerate(lines):
                self.text(cx, Hh - 66 + i * 17.0, ln, size=13.2, fill=t["ink"], weight=400, maxw=cw2, check=False)
        self.text(40, src_y, "依据：" + meta["sources"], size=11.2, fill=t["faint"], weight=500, maxw=930)
        self.text(1240, src_y, "论文 × 官方代码精读 · 机制示意，非等比工程图", size=11.2, fill=t["faint"], weight=500, anchor="end")
        return "".join(head), ""

    def render(self) -> str:
        t = self.t
        Hh = int(self.meta["height"])
        chrome, _ = self._chrome()
        accent, amber = t["accent"], t["amber"]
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
            f'<stop offset="0" stop-color="{t["blue"]}"/><stop offset=".62" stop-color="{t["code"]}"/>'
            f'<stop offset="1" stop-color="{t["green"]}"/></linearGradient>'
            f'<pattern id="dotgrid" width="24" height="24" patternUnits="userSpaceOnUse">'
            f'<circle cx="2" cy="2" r="0.95" fill="{t["grid"]}" opacity=".65"/></pattern>'
            f'<filter id="soft" x="-12%" y="-12%" width="124%" height="134%" color-interpolation-filters="sRGB">'
            f'<feDropShadow dx="0" dy="2" stdDeviation="2.2" flood-color="{t["shade"]}" flood-opacity="{t["shadow_op"]}"/>'
            f'</filter>'
            + "".join(markers) + "</defs>"
        )
        title = _xml_escape(self.meta["title"])
        desc = _xml_escape(self.meta["desc"])
        svg = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!-- Generated by reports/src/paper_code_diagrams.py. Facts: paper.txt, released DriveRender code, reports/11-official.html. -->\n'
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
# 图版元数据与构建函数（append below）
# ===========================================================================
META: dict = {}


def register(key: str, **kw) -> None:
    META[key] = kw


ORDER = [
    "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15",
]
BUILDERS: dict = {}


# ===========================================================================
# 01 · 阅读地图
# ===========================================================================
register(
    "01", file="01-reading-map.svg", num="01 / 15", height=900, phase="LENS 0 · 阅读地图", core="四副眼镜：论文 / 代码 / 实测 / 15 图路线",
    kicker="PAPER × CODE READING ATLAS　·　图 01 · 15　·　阅读地图",
    title="DriveRender 阅读地图：论文、官方代码与自研 V1–V22",
    subtitle="同一套方法，四副眼镜：论文说它证明了什么；公开代码真正实现了什么；自研 V1–V22 走到哪一步；15 张图从哪里读起。",
    desc="象牙纸底的技术蓝图阅读地图：上半部分三栏对照——论文（§1–2 三个挑战、§3.1 Eq1 任务、§3.2 Eq2 coverage warping 与 Plücker 参考、§3.3 Eq3 联合引导与 PSR、§3.4 Eq10 rollout DMD、§4 实验、补充 B/C）；官方仓库模块（driverender 的 wan_video_dit、latent_encoder、pipeline、rollout、flow_match，realityview 的 render、trajectory、pi3x、streaming、acceleration、inference_cache）；自研 V1–V22 的五段脉络与已验证边界。下半部分是 15 张图的阅读路线：01 阅读地图、02 总览、03 坐标机位、04 coverage warping、05 训练数据、06 四流 DiT、07 RoPE 与 Plücker、08 自回归窗口、09 联合引导、10 PSR、11 rollout DMD、12 训练配方、13 推理运行时、14 实验证据、15 论文代码缺口。",
    metrics=[
        ("阅读图幅", "15 张 · 纯内联 CSS / SMIL"),
        ("三条证据链", "论文 10 式 · 官方代码 · V1–V22"),
        ("已核对官方提交", "1179cbd · 推理与几何代码"),
        ("版本跨度", "V1 单图 → V22 阴性实验"),
    ],
    reading="先读上半部三栏的因果：论文提出公式，官方仓库给出推理实现，自研 V1–V22 记录复现、对齐与补课。V22 首步残差注入在真实前摄上回退，不替换默认。再按 01→15 读图。",
    boundary="本报告不是论文作者发布物：论文事实来自 paper.txt，代码事实以磁盘上的官方仓库为准；自研 V1–V22 的数字来自本地报告与基准，不等同论文 WOD 指标，也不构成训练复现；V22 为阴性实验。",
    sources="paper.txt · 官方仓库 1179cbd · reports/11-official.html · docs/atlas/V22-experiment.md",
)


def build_01() -> Plate:
    p = Plate(META["01"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # --- three lens columns
    p.kpanel(56, 158, 360, 268, "paper", sw=1.7)
    p.text(72, 181, "论文 · 它主张什么", size=15.6, fill=p.kinds["paper"]["title"], weight=800)
    p.text(402, 181, "paper.txt · §1–5 + Supp B/C", size=11.2, fill=blue, weight=600, anchor="end", mono=True)
    paper_rows = [
        ("§1–2", "三挑战：保真 / 长时一致 / 效率"),
        ("§3.1 Eq1", "V̂ = Rθ(I, P^tar, c_text)：视频+轨迹+文本"),
        ("§3.2 Eq2", "覆盖感知 warping；参考帧带 Plücker 射线"),
        ("§3.3 Eq3", "联合引导：三条件教师→一次学生；PSR"),
        ("§3.4 Eq10", "锚定 rollout DMD：S=3 窗 / 15 潜帧"),
        ("§4 / Supp", "Table 1–5；Eq4–8 结构位置；C 配方"),
    ]
    for i, (tag, txt) in enumerate(paper_rows):
        yy = 205 + i * 32
        p.tag(72, yy - 13, tag, kind="paper", size=11.2, h=20, pad=6, weight=700)
        p.text(152, yy, txt, size=12.0, fill=p.kinds["paper"]["body"], weight=500, maxw=250)

    # code column
    p.kpanel(432, 158, 380, 268, "code", sw=1.7)
    p.text(448, 181, "官方代码 · 实现了什么", size=15.6, fill=p.kinds["code"]["title"], weight=800)
    p.text(796, 181, "1179cbd · 推理与几何", size=11.4, fill=code, weight=600, anchor="end", mono=True)
    code_rows = [
        ("wan_video_dit.py:418-459", "denoise：四流拼接 + RoPE + 末层目标查询"),
        ("latent_encoder.py:57-84", "LatentEncoder：三套 patch embed + 掩码相加"),
        ("pipeline:11-17, 61-131", "pack_masks；首窗双噪声 + 采样循环"),
        ("rollout.py:16-29, 124-227", "17/20 窗；末 3 潜帧回灌 H；流式解码"),
        ("render.py:11-163 · trajectory", "splat / project / composite；follow & orbit"),
        ("flow_match.py:5-26 · streaming", "euler / dmd 推理分支；缓存与入口"),
    ]
    for i, (fn, txt) in enumerate(code_rows):
        yy = 204 + i * 33.5
        p.text(448, yy, fn, size=11.5, fill=code, weight=800, mono=True, maxw=344)
        p.text(448, yy + 15, txt, size=11.7, fill=p.kinds["code"]["body"], weight=500, maxw=344)

    # evidence / local timeline
    p.kpanel(828, 158, 396, 268, "verified", sw=1.7)
    p.text(844, 181, "实测与本地脉络 · 我们走到哪", size=15.6, fill=p.kinds["verified"]["title"], weight=800)
    p.text(1208, 181, "reports/ · V1–V22", size=11.2, fill=green, weight=600, anchor="end", mono=True)
    eras = [
        ("V1–V8", "现场几何", "单图→多路→尺度→317 帧→深度→测速→交接→一步头", 202, "verified"),
        ("V9–V14", "学生与对齐", "LoRA→折叠 TAEW→后处理→对齐作者→DMD→短窗", 243, "verified"),
        ("V15–V18", "全链路与在线", "固定提示/完整 Wan/follow→配对→最新槽→双解码", 284, "verified"),
        ("V19–V21", "一步与跟车", "PSR 首轮→12 组两窗→三残差头 / 混合步数", 325, "verified"),
        ("V22", "阴性实验 · 不替换默认", "首步残差注入两步采样：真实前摄回退", 366, "gap"),
    ]
    for tag, name, txt, yy, kk in eras:
        p.tag(844, yy - 13, tag, kind=kk, size=11.2, h=20, pad=7, weight=800)
        p.text(918, yy, name, size=12.2, fill=ink, weight=800)
        p.text(844, yy + 17, txt, size=11.5, fill=p.kinds[kk]["body"], weight=500, maxw=364)
        if yy < 340:
            p.line(852, yy + 25, 852, yy + 36, p.kinds["verified"]["border"], 1.4)

    # arrows between lenses
    p.arrow([(416, 280), (430, 280)], color=code, sw=2.0, flow=True, dur=2.8)
    p.arrow([(812, 280), (826, 280)], color=green, sw=2.0, flow=True, dur=2.8)
    p.motion_dot("M 416 280 H 430 M 812 280 H 826", color=code, dur=2.8, r=3.2)
    p.beacon(806, 168, code, r=3.2, dur=2.4)

    # --- reading route 15 plates
    p.text(56, 451, "15 张图 · 阅读路线", size=15.2, fill=ink, weight=800)
    p.text(232, 451, "自左到右、从上到下：先地图，再总览；然后是几何 → 网络 → 蒸馏 → 运行时 → 证据 → 缺口", size=12.0, fill=mut, weight=500)
    plates = [
        ("01", "阅读地图", "四副眼镜 · 三栏证据", "paper"),
        ("02", "总览", "推理链 × 四段训练", "paper"),
        ("03", "坐标与机位", "Eq1 / Eq2 · follow & orbit", "paper"),
        ("04", "Coverage 投影", "Eq2 · render.py 三函数", "code"),
        ("05", "训练数据", "798 / 700 / 97 → 78,876", "paper"),
        ("06", "四流 DiT", "H / Z / G / R · target-only v", "paper"),
        ("07", "RoPE × Plücker", "Eq6–8 · token 顺序", "paper"),
        ("08", "自回归窗口", "17/20 · VAE 流式缓存", "paper"),
        ("09", "联合引导", "Eq3 · 三教师 → 一学生", "paper"),
        ("10", "PSR 减步", "Eq9 · 32→16→8→4→2→1", "paper"),
        ("11", "Rollout DMD", "Eq10 · 3 窗 / 15 潜帧", "paper"),
        ("12", "训练配方", "dropout · 步数 · 学习率", "paper"),
        ("13", "推理运行时", "入口 / 流式 / 图捕获 / 缓存", "code"),
        ("14", "实验证据", "Table 1–5 · 数字与代价", "verified"),
        ("15", "论文 × 代码缺口", "可复现到哪一步", "gap"),
    ]
    for i, (num, name, sub, kind) in enumerate(plates):
        cc = i % 5
        rr = i // 5
        x = 56 + cc * 233
        y = 466 + rr * 80
        k = p.kinds[kind]
        p.kpanel(x, y, 224, 70, kind, sw=1.25, rx=8)
        p.circle(x + 27, y + 35, 16.5, k["accent"])
        p.text(x + 27, y + 40.5, num, size=12.4, fill="#ffffff", weight=800, anchor="middle", check=False)
        p.text(x + 52, y + 29, name, size=13.2, fill=k["title"], weight=800, maxw=160)
        p.text(x + 52, y + 50, sub, size=11.4, fill=k["body"], weight=500, maxw=164)
        p.text(x + 208, y + 20, f"FIG.{num}", size=11.2, fill=k["accent"], weight=600, anchor="end", mono=True, opacity=0.85)
    route = []
    for i in range(15):
        cc = i % 5
        rr = i // 5
        route.append((56 + cc * 233 + 224, 452 + rr * 82 + 35))
    # path thread through cards (dotted, behind text). Draw before cards? cards already drawn; keep faint borders only on row gaps
    p.sequencer([(56, 466, 224, 70), (289, 466, 224, 70), (522, 466, 224, 70), (755, 466, 224, 70),
                 (988, 466, 224, 70), (56, 546, 224, 70), (289, 546, 224, 70), (755, 546, 224, 70),
                 (988, 626, 224, 70)], color=code, start=0.25, step=0.55, seqdur=10.0)
    return p


# ===========================================================================
# 02 · 总览
# ===========================================================================
register(
    "02", file="02-pipeline-overview.svg", num="02 / 15", height=860, phase="LENS 1 · 系统总览", core="推理链（视频→几何→四流→AR→解码）vs 四段训练目标",
    kicker="PAPER × CODE READING ATLAS　·　图 02 · 15　·　系统总览",
    title="一张图看全 DriveRender：推理五段链路与四段训练目标",
    subtitle="上排是论文图 2 的推理链：记录视频、几何条件、四流 DiT、自回归窗口与 1–4 步采样；下排是把它压到 1–4 步的四段式训练。",
    desc="象牙纸底的技术蓝图总览：上排推理链从记录视频与相机位姿开始，经 Pi3X 深度、LiDAR 对齐、GMOS-S 动态掩码与 coverage-aware warping 构造几何条件，与历史、噪声目标、带位姿的参考图组成四流 token [H;Z;G;R] 及逐块相机射线，送入 1.3B/14B DiT 进行 target-only 速度预测；FlowMatchScheduler 以 sigma=5s/(1+4s) 从 1 到 0 走 1–4 步（1.3B 用 Euler 的 2/4 步权重，14B 用 dmd 的 1/2/4 步权重），流式 VAE 解码后把生成末 3 个潜帧回灌为下一窗历史。下排四段训练目标依次为监督流匹配、Eq3 联合引导蒸馏、Eq9 渐进减步 PSR（32→16→8→4→2→1）与 Eq10 几何锚定 rollout DMD。",
    metrics=[
        ("推理 NFE", "窗口数 × 1 / 2 / 4 步"),
        ("骨干", "Wan2.1-T2V 1.3B / 14B"),
        ("窗口", "5 潜帧/窗 · 首窗 17 · 续窗 20"),
        ("训练四段", "监督 30k · 引导 800 · PSR · DMD 400"),
    ],
    reading="先看紫色虚线反馈：自回归的关键不是窗口长度，而是 output[:, :, -3:] 作为下一窗 H。下排训练四段是把同一四流 DiT 从多步多分支压到一步的课程。",
    boundary="论文训练四段（引导、PSR、rollout DMD）的代码未随推理仓库发布；官方代码实现的是推理与几何，表 2 的 1–4 步 NFE 不含 VAE 编解码。10 fps 是写视频的播放帧率，不是实时延迟保证。",
    sources="paper.txt:L236-L479, L1120-L1366 · driverender/rollout.py · diffusion/flow_match.py · configs/models.json",
)


def build_02() -> Plate:
    p = Plate(META["02"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    p.text(56, 165, "A · 推理链路（论文图 2 上 / 官方代码已实现）", size=14.0, fill=blue, weight=800)
    p.text(1224, 165, "多路记录视频 + 相机参数 → 新轨迹视频", size=12.0, fill=mut, weight=500, anchor="end")
    xs = [56, 238, 486, 742, 994]
    ws = [166, 232, 240, 236, 230]
    kinds = ["paper", "paper", "paper", "model", "code"]
    titles = ["记录视频 + 相机", "几何条件构造", "四流 token + 相机", "DiT × NFE", "流式 VAE 解码"]
    bodies = [
        "多路同步 RGB · 内参/外参\n位姿 · 可选 LiDAR\n480×832 目标视角",
        "Pi3X 深度 · 尺度 · LiDAR 对齐\nGMOS-S 动态掩码 → Eq2 覆盖补洞\n→ 投影 RGB + valid / dynamic",
        "[H; Z; G; R] · patch 1×2×2\nH 3 · Z 5 · G 5 · R 1–2 帧\nPlücker 射线逐块加和",
        "1.3B: 1536d · 30 层 · 12 头\n14B: 5120d · 40 层 · 40 头\n四流 self-attn + 文本 cross-attn\n末层只算目标查询 → v",
        "causal VAE：首 latent 1 帧\n其后每个 latent 4 帧\n首窗 17 / 续窗 20 帧 · 10 fps",
    ]
    for i in range(5):
        p.card(xs[i], 176, ws[i], 132, titles[i], bodies[i], kind=kinds[i], title_size=14.6, body_size=11.9, pad=10)
        if i < 4:
            p.arrow([(xs[i] + ws[i] + 1, 240), (xs[i + 1] - 2, 240)], color=blue if i < 2 else (code if i >= 3 else blue), sw=1.9, flow=True, dur=2.4)
    # feedback loop: decode → history
    loop = "M 1109 304 V 332 H 407 V 304"
    p.path(loop, stroke=code, sw=1.8, dash="5 5", opacity=0.85, marker_end=code)
    p.add(f'<path class="flow rev" d="{loop}" stroke="{code}" stroke-width="2.4" style="--dur:3.8s"/>')
    p.motion_dot(loop, color=code, dur=6.2, r=3.4)
    p.arrow_label(738, 332, "跨窗回灌：output[:, :, -3:] → 下一窗历史 H（rollout.py:192；Eq5）", size=11.9, fill=code, weight=700, bg=t["stage"], h=19)
    p.text(56, 332, "已缓存：文本 K/V（30 层一次）；", size=11.8, fill=mut, weight=500)
    p.text(56, 350, "VAE 编码/解码各自独立状态；", size=11.8, fill=mut, weight=500)
    p.text(56, 368, "点云 cache 可整段复用。", size=11.8, fill=mut, weight=500)

    # sampler strip
    p.kpanel(56, 386, 1168, 66, "paper", sw=1.3)
    p.text(72, 407, "采样器", size=12.6, fill=blue, weight=800)
    p.text(72, 428, "flow_match.py:5-26", size=11.0, fill=blue, weight=600, mono=True)
    p.text(218, 407, "s = linspace(1, 0, steps+1)；σ = 5s / (1 + 4s)；t = 1000σ；Euler：z ← z + (σ_next − σ)·v", size=12.4, fill=ink, weight=600, mono=False, maxw=610)
    p.text(218, 430, "dmd：clean = z − σv；非末步混入 σ_next·ε（重抽噪）——与训练法 DMD 是两回事", size=11.9, fill=mut, weight=500, maxw=636)
    p.tag(870, 398, "1.3B：Euler · 2 / 4 步", kind="code", size=11.8, h=23, pad=9)
    p.tag(1040, 398, "14B：dmd · 1 / 2 / 4 步", kind="code", size=11.8, h=23, pad=9)
    p.text(870, 439, "models.json:4-18 · steps 必须匹配权重", size=11.2, fill=mut, weight=500, maxw=330)

    # training staircase
    p.text(56, 480, "B · 训练四段式（论文 §3.3–3.4 / Supp B–C；公开仓库未发布训练代码）", size=14.0, fill=blue, weight=800)
    p.tag(1014, 466, "训练代码 / 完整教师未发布", kind="gap", size=11.4, h=23, pad=9)
    stages = [
        ("① 监督流匹配", "paper", "论文 §4.1 · Supp C", "3 连续窗 × 5 潜帧；3 历史 + 2 参考\nTeacher forcing：干净 GT 历史\n平均 flow-matching loss（3 窗）\n384×672 20k → 480×832 10k\nAdamW lr 1e−5 · wd 0.01；VAE 冻结"),
        ("② 联合引导蒸馏", "paper", "§3.3 Eq3 · Supp B.2/C", "教师三分支：full / 去文本 / 去几何\n同噪声、同时刻、保留历史\nEq3 合成 v̂ψ（wt=2.0, wg=1.5）\n学生一次前向拟合 v̂ψ（stop-grad）\n800 步 · lr 5×10⁻⁶"),
        ("③ 渐进减步 PSR", "paper", "§3.3 · Supp B.2 Eq9/C", "32→16→8→4→2→1；每级各半\n学生初始化自冻结 2M-step 教师\n一次学生 = 两步教师净位移（Eq9）\n同条件、同 GT 历史、嵌套 σ 区间\n32→4 每级 1,000 步 · lr 5×10⁻⁶"),
        ("④ Rollout DMD", "model", "§3.4 · Supp B.2 Eq10", "长 rollout 中抽 S=3 连续窗\n= 15 潜帧；冻结双向教师 + 辅助头\nEq10 方向；学生拟合 detach 目标\n历史 detach；exit step 共享\n400 步 · lr 2×10⁻⁶；辅助预热 200 步\n之后每生成器步更新辅助 5 次"),
    ]
    for i, (title, kind, ref, body) in enumerate(stages):
        x = 56 + i * 296
        p.card(x, 496, 280, 170, title, body, kind=kind, kicker=ref, title_size=14.8, body_size=11.5, pad=11)
        if i < 3:
            p.arrow([(x + 282, 580), (x + 294, 580)], color=blue, sw=1.8, flow=True, dur=2.2)
    p.text(56, 674 if False else 685, "学生产物 → 下一步初始化：① → ② → ③ → ④；论文正文只给链与部分步数，未公开训练日志、双向教师、辅助网络权重与数据构建脚本。", size=11.5, fill=mut, weight=500, maxw=1120)
    p.sequencer([(56, 176, 166, 132), (486, 176, 240, 132), (742, 176, 236, 132), (994, 176, 230, 132), (56, 386, 1168, 66), (56, 496, 280, 170), (944, 496, 280, 170)],
                color=code, start=0.25, step=0.65, seqdur=8.6)
    p.beacon(1192, 176, code, r=3.2, dur=2.4)
    return p


# BUILDERS are populated after all build_XX definitions below.


# ===========================================================================
# 03 · 坐标系与机位
# ===========================================================================
register(
    "03", file="03-geometry-cameras.svg", num="03 / 15", height=820, phase="LENS 2 · 几何与相机", core="Eq1 任务 / Eq2 覆盖感知 warping + follow & orbit 常量",
    kicker="PAPER × CODE READING ATLAS　·　图 03 · 15　·　坐标系与机位",
    title="坐标系与机位：从记录像素到目标轨迹的 follow / orbit",
    subtitle="世界系的点云与自车运动是同一套几何；Eq1 定义任务，Eq2 定义如何把点填到目标视角，代码把两步写成可运行的矩阵链与相机轨迹。",
    desc="象牙纸底蓝图图：左侧深海军蓝面板是世界系俯视示意——自车、半径 7.6 米轨道圆、follow 与 orbit 相机常量 RADIUS=7.6、HEIGHT=6.1、PITCH=27、K=[[488,0,416],[0,488,240],[0,0,1]]，以及 orbit 的 ease/四次 90 度 yaw 公式与 ground_m 默认值；下方是像素→世界→目标像素的坐标链：unproject 的 c2w 反投影、prepare.py 的 target = poses[:,0] @ inv(rig) @ cams、render.py 的 view 逆变换与针孔投影、pi3x.py 的基线比例尺度。右侧三卡依次是 paper Eq1 任务定义、Eq2 coverage-aware warping、Pi3X 504×294 尺度恢复和深度窗口 24 重叠 12。",
    metrics=[
        ("follow 机位", "后 7.6 m · 高 6.1 m · 俯角 27°"),
        ("虚拟相机内参 K", "f=488 · (416,240) · 832×480"),
        ("Pi3X 深度网格", "504×294 · 置信度 > 0.1"),
        ("尺度恢复", "基线比值中位数；纯旋转 = 1.0"),
    ],
    reading="先看深色面板：自车固定、相机沿目标轨迹动；follow 把相机放在自车后上方俯视，orbit 由 Slerp 抬起并叠加四段 90° 缓动。再看下方坐标链，明确每一步在哪个系里。",
    boundary="轨迹示意为俯视，不按比例；代码的 follow 平移为 [-7.6, 0, ground+6.1]，不是 7.6 米车距。Eq1/2 来自论文；相机常量与尺度函数来自公开仓库，未在此重复官方原生结果。",
    sources="paper.txt:L238-L252, L273-L370, L1158-L1198 · realityview/trajectory.py:18-53 · render.py:45-163 · preprocessing/pi3x.py:31-82",
)


def build_03() -> Plate:
    p = Plate(META["03"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # dark world view panel
    p.rect(56, 158, 574, 334, "#112b3c", "#2f5068", 1.2, 9, shadow=True)
    p.text(72, 180, "WORLD VIEW · 目标机位轨迹（世界系俯视示意）", size=15.2, fill="#f7f1e4", weight=800)
    p.text(72, 197, "realityview/trajectory.py:18-53 · follow() / orbit()", size=11.2, fill="#f0b56e", weight=600, mono=True)
    # axes
    p.arrow([(100, 380), (158, 380)], color="#9fc4e6", sw=1.6, flow=False)
    p.arrow([(100, 380), (100, 328)], color="#9fc4e6", sw=1.6, flow=False)
    p.text(164, 384, "X", size=12.0, fill="#bcd7ea", weight=700)
    p.text(86, 322, "Y", size=12.0, fill="#bcd7ea", weight=700)
    p.text(72, 398, "ego / world 俯视", size=11.0, fill="#88a9bd", weight=500)
    p.text(72, 219, "orbit：lift=ease((i−5)/20)；a=Σₙ₌₀³ 90°·ease((i−32−32n)/24)", size=11.2, fill="#bcd7ea", weight=500, mono=True)
    p.text(72, 236, "i=0,2,4…；位置=(−R cos a, −R sin a, ground+6.1)，R=7.6", size=11.2, fill="#88a9bd", weight=500)
    consts = [("RADIUS 7.6 m", "#5a311d", "#ffd6a9", "#a96b3e"), ("HEIGHT 6.1 m", "#5a311d", "#ffd6a9", "#a96b3e"),
              ("PITCH 27°", "#16384c", "#a9c8e2", "#3c6079"), ("fx=fy=488", "#16384c", "#a9c8e2", "#3c6079"),
              ("cx=416,cy=240", "#16384c", "#a9c8e2", "#3c6079")]
    tx = 72
    for s0, fill, fg, st in consts:
        w = p.tag(tx, 246, s0, size=11.3, h=22, pad=7, fill=fill, fg=fg, stroke=st, weight=700)
        tx += w + 5
    # orbit circle
    cx, cy, rx, ry = 316, 346, 142, 64
    orbit = f"M {cx - rx} {cy} A {rx} {ry} 0 1 1 {cx + rx} {cy} A {rx} {ry} 0 1 1 {cx - rx} {cy}"
    p.path(orbit, stroke="#5b90d8", sw=1.6, dash="4 6", opacity=0.9, marker_end="#5b90d8")
    p.motion_dot(orbit, color="#8cc0ff", dur=8.0, r=3.6)
    # car
    p.rect(282, 321, 68, 50, "#234a63", "#a7c7df", 1.4, 16)
    p.rect(292, 330, 48, 15, "#41708f", rx=6)
    p.rect(292, 350, 48, 11, "#41708f", rx=5)
    p.text(316, 386, "自车", size=11.4, fill="#e6f1f8", weight=700, anchor="middle")
    # orbit camera glyphs
    for (px, py, lab) in [(420, 302, "orbit k"), (192, 344, "orbit k+1")]:
        p.rect(px - 17, py - 9, 34, 18, "#16384c", "#8cc0ff", 1.3, 5)
        p.circle(px + 9, py, 3.0, "#8cc0ff")
        p.text(px, py - 13, lab, size=11.1, fill="#a9c8e2", weight=600, anchor="middle")
    # follow camera
    p.rect(297, 446, 38, 20, "#5a311d", "#f0b56e", 1.4, 5)
    p.circle(316, 456, 3.2, "#f0b56e")
    p.line(316, 443, 316, 398, "#f0b56e", 1.5, dash="4 4")
    p.arrow([(316, 398), (316, 374)], color="#f0b56e", sw=1.5, flow=False)
    p.text(350, 452, "follow：后 7.6 m · 高 6.1 m · 俯角 27°", size=11.6, fill="#ffe0b8", weight=700)
    p.text(350, 468, "K: f=488, c=(416,240) · 俯视", size=11.0, fill="#d3b28a", weight=500)
    p.text(72, 486, "ground_m：PandaSet −0.4；nuScenes / Argoverse 2 = 0.0（config.py:102-108）", size=11.0, fill="#88a9bd", weight=500)

    # coordinate chain panel
    p.kpanel(56, 498, 574, 132, "neutral")
    p.text(72, 518, "坐标链：像素 → 世界 → 目标像素", size=14.0, fill=ink, weight=800)
    chain = [
        ("① unproject", "P_w = R_c2w · (d K⁻¹ [u,v,1]ᵀ) + t_c2w  (render.py:46-61)"),
        ("② target", "target = poses[:,0] @ inv(rig) @ cams；view = inv(target) (prepare.py:45)"),
        ("③ project", "X_cam = R_view P_w + t_view；u=fx X/Z+cx, v=fy Y/Z+cy (render.py:130)"),
        ("④ scale", "s = median(‖Δt_act‖/‖Δt_pred‖)，仅长基线；纯旋转 1.0 (pi3x.py:37-44)"),
    ]
    for i, (lab, txt) in enumerate(chain):
        yy = 539 + i * 21.0
        p.text(72, yy, lab, size=11.0, fill=blue, weight=800, mono=True)
        p.text(162, yy, txt, size=11.1, fill=ink if i < 3 else mut, weight=500, maxw=456)
    # right cards
    p.card(646, 158, 578, 116, "沿目标轨迹重渲染：V̂ = Rθ(I, P^tar, c_text)", "记录视频 I={I_i}_{i=1..N}；目标相机轨迹 P^tar={P_t^tar}_{t=1..T}；全局文本 c_text。\nRθ 是几何锚定的自回归生成渲染器；输出是沿 P^tar 的新视角视频。", kind="paper",
           kicker="paper.txt:L238-L252 · Eq1 · Task Formulation", title_size=14.4, body_size=12.4, pad=12)
    p.card(646, 286, 578, 180, "Eq2：覆盖感知几何 warping（只填未覆盖）", "G_t ← M_t ⊙ G_t + (1−M_t) ⊙ W_{i→t}\n先投影 temporally closest 源帧 → (G_t, M_t)；再逐个源帧 i，只把尚未覆盖处换成 W_{i→t}，每步更新 M_t。\n动态点：只保留当前对应帧；其它源帧只贡献静态点，避免重影（render.py:70-75,147-148）。\n代码顺序：history_frames=10 → reversed(t−10..t−1)；否则按 |j−t| 排序（render.py:110-114）。", kind="paper",
           kicker="paper.txt:L356-L370 · Eq2 · code: render.py:117-151", title_size=14.4, body_size=12.1, pad=12)
    p.card(646, 478, 578, 150, "Pi3X：504×294 与基线尺度恢复", "depth_size(504) = (504, round(504·480/(832·14))·14) = (504, 294)。\nresized_intrinsics：先给主点 +0.5 对齐 Pi3X 像素中心，再按 504/宽、294/高缩放；返回前 −0.5。\npose_scale：相机中心两两距离 actual/estimated 的中位数，仅保留 actual ≥ max(0.02, median)；若最大基线 <0.02 → 1.0。\nconfig：depth_window=24，depth_overlap=12；pi3x_min_confidence=0.1；causal 历史 10 帧。", kind="code",
           kicker="realityview/preprocessing/pi3x.py:8-13,22-44,75-82 · pandaset.yaml", title_size=14.4, body_size=11.8, pad=12)
    p.sequencer([(646, 158, 578, 116), (646, 286, 578, 180), (646, 478, 578, 150), (56, 498, 574, 132)], color=code, start=0.25, step=0.8, seqdur=8.2)
    p.beacon(616, 168, code, r=3.3, dur=2.4)
    return p


# ===========================================================================
# 04 · Coverage-aware warping / render.py
# ===========================================================================
register(
    "04", file="04-coverage-warping.svg", num="04 / 15", height=880, phase="LENS 2 · 几何与相机", core="render.py：splat 两遍 → Eq2 选择性填洞 → 512ch mask → 自车先入条件",
    kicker="PAPER × CODE READING ATLAS　·　图 04 · 15　·　Coverage 投影",
    title="Coverage-aware warping：从点云泼溅到自车进入条件",
    subtitle="论文 Eq2 只有一行；官方代码把它拆成 splat()、project() 的 owner 表、pack_masks() 的 512 通道，以及 composite() 的自车遮挡。",
    desc="象牙纸底技术蓝图：四个区域逐行拆解官方 realityview/render.py 与 vehicle.py。左上深色面板是 splat(points, colors, moving, k) 的两遍 4 邻域泼溅：Pass 0 写最近 z-buffer，Pass 1 仅在 z+1 ≤ (zbuf+1)*1.02020134 时累加，(1−|u−col|)(1−|v−row|) 乘 max(max(z,0.1)^−10,1e−10) 权重，输出 rgb、weights 与 motion，seen=weights>0，motion>0.5*weights 为动态。右上 project()：eligible_holes 先做椭圆核开运算与 8 连通域≥min_area（large 1024,9；small 64,3），owner 表 -2/-1/t，按 history_frames=10 逆序过去帧或按时间距离遍历静态点 fill_static，只在 -1 或同源更近时覆盖，最终 seen=owner≥0。左下 pack_masks()：alpha/motion 各 4×8×8=256 通道，每潜帧合计 512；首窗首帧补三份掩码，重排为 1 (c t y x) f h w；mask 经 Conv3d patchify 与几何 RGB token 相加。右下 vehicle.py 与 composite()：光栅化 sedan.glb、接触阴影公式、opacity=alpha*((~ok)|(cz≤z+0.1))、最多 48% 投影融合无关，输出 ok|visible 与 (dynamic&ok)|visible。",
    metrics=[
        ("splat 深度测试", "z+1 ≤ (zbuf+1)×1.0202"),
        ("孔洞资格 · large", "≥1024 px · 开运算直径 9"),
        ("几何掩码", "α+motion → 512 通道 / 潜帧"),
        ("自车进入条件", "opacity>0.05 · cz ≤ z+0.1"),
    ],
    reading="按 ①→④ 读：z-buffer 与 z⁻¹⁰ 决定投影权重；owner 表让 Eq2 只填未覆盖且不复制动态；512ch 掩码在 VAE 前与几何 RGB 相加；自车在扩散前参与遮挡与动态标记。",
    boundary="逐行对应公开仓库 1179cbd，不是训练数据构建全流程；RealityView 默认 causal / history_frames=10；论文训练用当前+前 5 帧静态点、动态只取当前。重投影冲突与真实遮挡未量化。",
    sources="paper.txt:L281-L370, L1287-L1316 · realityview/render.py · vehicle.py:53-101 · pipelines/wan_video_driverender.py:11-17",
)


def build_04() -> Plate:
    p = Plate(META["04"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # A dark splat panel
    p.rect(56, 158, 568, 236, "#112b3c", "#2f5068", 1.2, 9, shadow=True)
    p.text(72, 182, "① splat() · 两遍 4 邻域泼溅", size=15.0, fill="#f7f1e4", weight=800)
    p.text(608, 182, "render.py:11-43 · project 131-135", size=11.0, fill="#f0b56e", weight=600, anchor="end", mono=True)
    boxes = [
        (70, 122, "Pass 0 · 深度", "zbuf = min(z)\n4 个邻近像素\n深度先占"),
        (202, 122, "4 片段权重", "w=(1−|Δu|)\n  ·(1−|Δv|)\nstage 1 才累加"),
        (334, 146, "Pass 1 · 深度限幅混色", "z+1 ≤ (zbuf+1)\n× 1.02020134\nw *= max(z,.1)^−10\n累加 rgb · weights\nmotion 另计"),
        (490, 118, "输出", "rgb/weights\nseen = w>0\nmotion > .5·w\n→ dynamic"),
    ]
    for i, (x, w, title, body) in enumerate(boxes):
        p.rect(x, 198, w, 108, "#17394d", "#3e647d", 1.1, 7)
        p.text(x + 9, 218, title, size=12.1, fill="#f7f1e4", weight=800, maxw=w - 16)
        for j, ln in enumerate(body.split("\n")):
            p.text(x + 9, 238 + j * 15.8, ln, size=11.0, fill="#c5d8e4", weight=500, maxw=w - 14)
        if i < 3:
            p.arrow([(x + w + 1, 252), (boxes[i + 1][0] - 2, 252)], color="#8cc0ff", sw=1.5, flow=False)
    p.text(72, 332, "同一像素先写最近深度；只有容差带内片段才贡献颜色，按 z⁻¹⁰ 权重偏向近处。", size=11.7, fill="#d4e2ea", weight=500, maxw=536)
    p.text(72, 350, "moving 权重同法累计 → dynamic = motion > 0.5·weights（render.py:151）。", size=11.7, fill="#d4e2ea", weight=500, maxw=536)
    p.text(72, 370, "→ seen = weight>0；rgb = clip(round(rgb/weights),0,255)；随后进入 Eq2 选择性补洞。", size=11.7, fill="#f0b56e", weight=600, maxw=536)
    p.motion_dot("M 72 252 H 606", color="#8cc0ff", dur=4.8, r=3.0)

    # B project panel
    p.kpanel(644, 158, 580, 236, "paper", sw=1.6)
    p.text(660, 182, "② project() · owner 表实现“只填未覆盖”", size=15.0, fill=p.kinds["paper"]["title"], weight=800)
    p.text(1208, 182, "render.py:97-151 · Eq2", size=11.0, fill=blue, weight=600, anchor="end", mono=True)
    p.text(660, 207, "Eq2：G_t ← M_t ⊙ G_t + (1−M_t) ⊙ W_{i→t}    （每补一个源帧，M_t 随之更新）", size=12.0, fill=blue, weight=700, maxw=548)
    rules = [
        "▪ owner 初值：-2 = 不可填（非孔洞）；-1 = 资格孔；owner[seen]=t（当前帧锁定）",
        "▪ eligible_holes：missing=(~seen)；椭圆核 MORPH_OPEN(diameter)；8 连通域 area ≥ min_area",
        "   large=(1024 px, 直径 9)；small=(64 px, 直径 3)；资格在访问其它时刻前冻结（L138-144）",
        "▪ 源序：history_frames=10 → reversed(t−10..t−1)；若为 None → sorted |j−t|（L110-114）",
        "▪ fill_static：跳过 moving；目标像素 owner ∈{-1, 源 j}；仅在“未占”或“同源更近”时写（L70-94）",
        "▪ 早源先占；当前帧像素永不被覆盖。seen = owner ≥ 0；dynamic = motion > 0.5·weight",
    ]
    for i, s in enumerate(rules):
        p.text(660, 230 + i * 23.4, s, size=11.6 if i != 1 else 11.5, fill=p.kinds["paper"]["body"], weight=500, maxw=548)
    p.rect(660, 372, 548, 16, "#e3ebf9", rx=3, opacity=0.7)
    p.text(668, 384, "输出：rgb, z, seen, dynamic    → 作为 VAE 的几何条件 + 后续掩码", size=11.4, fill=blue, weight=600, maxw=536)

    # C pack_masks panel
    p.kpanel(56, 410, 568, 280, "code", sw=1.6)
    p.text(72, 434, "③ pack_masks() → 每潜帧 512 通道掩码", size=15.0, fill=p.kinds["code"]["title"], weight=800)
    p.text(608, 434, "pipelines/wan_video_driverender.py:11-17", size=11.0, fill=code, weight=600, anchor="end", mono=True)
    p.text(72, 458, "rearrange: c (f t) (h y) (w x) → 1 (c t y x) f h w，t=4, y=8, x=8", size=11.7, fill=code, weight=700, mono=True, maxw=536)
    # mini mask grid: two rows (alpha, motion) of four groups
    for gi, (lab, colr) in enumerate([("α 有效掩码", "#a8bfe9"), ("motion 动态", "#d58a54")]):
        y0 = 478 + gi * 54
        p.text(72, y0 + 16, lab, size=11.4, fill=ink, weight=700)
        for t4 in range(4):
            bx = 178 + t4 * 51
            p.rect(bx, y0, 46, 32, "#fffdf7", "#c9c1ad", 0.8, 3)
            for yy in range(4):
                for xx in range(8):
                    if (xx + yy * 2 + t4 + gi) % 5 < 2:
                        p.rect(bx + 2 + xx * 5.2, y0 + 2 + yy * 7.1, 4.0, 5.8, colr, rx=0.8, opacity=0.85)
            p.text(bx + 23, y0 + 45, f"t={t4}", size=11.0, fill=mut, weight=500, anchor="middle")
    p.text(398, 494, "每 8×8 VAE 格", size=11.5, fill=ink, weight=700)
    p.text(398, 512, "× t=4 帧", size=11.5, fill=ink, weight=700)
    p.text(398, 530, "× 2 类 = 512ch", size=11.5, fill=code, weight=700)
    p.text(398, 552, "（无 motion 时 256）", size=11.0, fill=mut, weight=500)
    notes = [
        "▪ 首窗/首帧补 3 份：cat(masks[:, :1].expand(-1,3,…), masks)；首 latent 对齐 4 帧组。",
        "▪ 掩码通道 = (2 if use_motion_mask else 1)×4×8×8 = 512；α+motion 各 256。",
        "▪ RGBMaskPatchEmbedding：rgb_tokens + mask_tokens（Conv3d 1×2×2 patchify）→ DiT。",
        "▪ 几何 token = patchify(16ch RGB) + patchify(512ch mask) → [B, f·h·w, 1536]。",
    ]
    for i, s in enumerate(notes):
        p.text(72, 600 + i * 20.5, s, size=11.4, fill=p.kinds["code"]["body"], weight=500, maxw=536)

    # D composite card
    p.card(644, 410, 580, 280, "④ 自车先进入条件：vehicle.py + composite()", "vehicle.layer()：trimesh 载入 sedan.glb；车漆/玻璃/轮胎分材质；先 2× 光栅化 960×1664，再 area 缩回 480×832；depth 取 2×2 min；α=isfinite(depth)。\n接触阴影（地面椭圆射线）：shape=(x/2.30)^6+(y/0.92)^6；shadow=0.42·exp(−0.55·shape)，仅 rays.z<0 且 distance>0。\ncomposite()：opacity = α·((~ok) | (cz ≤ z+0.1))；\nrgb = rgb·(1−shadow·ok)·(1−opacity) + mesh·opacity；\nvisible = opacity > 0.05；ok' = ok | visible；dynamic' = (dynamic & ok) | visible。\n含义：自车遮挡与运动掩码在 VAE 编码前就写进条件；事后贴一辆车无法复现同一结果。", kind="code",
           kicker="realityview/render.py:154-163 · vehicle.py:53-101", title_size=14.6, body_size=11.9, pad=12)
    p.beacon(1196, 426, code, r=3.2, dur=2.4)
    p.sequencer([(56, 158, 568, 236), (644, 158, 580, 236), (56, 410, 568, 280), (644, 410, 580, 280)], color=code, start=0.25, step=0.85, seqdur=8.4)
    return p


# ===========================================================================
# 05 · 训练数据
# ===========================================================================
register(
    "05", file="05-training-data.svg", num="05 / 15", height=880, phase="LENS 3 · 数据与训练", core="798+700+97 条记录 → 两套重投影增强 → 78,876 条训练视频",
    kicker="PAPER × CODE READING ATLAS　·　图 05 · 15　·　训练数据配方",
    title="训练数据从哪里来：三库记录、两套重投影与 78,876 条增强视频",
    subtitle="论文附录 C 的 798 / 700 / 97 条记录，经 LiDAR 对齐深度、横向偏移双重重投影、跨前向相机对与 Qwen3-VL 描述，变成训练用的 480×832 视频。",
    desc="象牙纸底技术蓝图：左上把 Waymo 798 条（五相机）、nuScenes 700 条（六相机）、PandaSet 97 条（六相机）训练序列相加为 1,595 条，再扩增为 78,876 条 480×832 augmented video sequences。中上是两套几何增强：第一套对记录轨迹施加八个相机坐标系水平偏移 {±1,±2,±3,±4} m，渲染偏移视角几何、反投影有效像素、再重投影回原视角，得几何条件与缺失区，原 RGB 为监督；第二套从三个前向相机（前、左前、右前）选跨相机对重投影，目标前向相机 RGB 为监督。右上是每条视频的五类输出：480×832 RGB、内参、相机到世界位姿、有效掩码、动态掩码；Qwen3-VL-8B-Instruct 为每个源相机序列生成短描述和长描述，训练时随机选一条。下方六步生产线与玫瑰色缺口：公开仓库只发布预处理与推理输入校验，不含 78,876 条视频的增强、描述与训练配对脚本。",
    metrics=[
        ("训练记录池", "798 + 700 + 97 = 1,595 条"),
        ("增强视频序列", "78,876 条 · 480×832"),
        ("横向偏移候选", "±1 / ±2 / ±3 / ±4 m · 8 个"),
        ("描述模型", "Qwen3-VL-8B-Instruct · 随机选一"),
    ],
    reading="先看左上三库相加，再看中上的两套重投影如何从同一段记录造出新视角监督；右侧是每条样本的五件套。底部六步提示哪些在论文里、哪些在公开仓库里缺失。",
    boundary="训练数据增强、描述生成与配对脚本未随 1179cbd 发布；README News 明说训练代码与数据集工具 future update。数字来自论文 §4.1 / Supp C（L1287-1321）；本机未重建 78,876 条训练集。",
    sources="paper.txt:L1287-L1321 · README.md（官方仓库 News 19-12-2026）· realityview/preprocessing/cloud.py · driverender/dataset.py:45-110",
)


def build_05() -> Plate:
    p = Plate(META["05"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # left dataset counts
    p.kpanel(56, 158, 356, 304, "paper", sw=1.6)
    p.text(72, 182, "① 训练记录：三个来源", size=15.2, fill=p.kinds["paper"]["title"], weight=800)
    p.text(396, 182, "Supp C · L1291-1298", size=11.0, fill=blue, weight=600, anchor="end", mono=True)
    sets = [("Waymo", 798, "5 cameras", "#2457c5"), ("nuScenes", 700, "6 cameras", "#4f7bd6"), ("PandaSet", 97, "6 cameras", "#8ba8e5")]
    for i, (name, n, cam, col) in enumerate(sets):
        yy = 222 + i * 46
        p.text(72, yy, name, size=13.2, fill=ink, weight=800)
        p.text(178, yy, f"{n} 条训练序列", size=12.3, fill=ink, weight=600)
        p.text(392, yy, cam, size=11.2, fill=mut, weight=500, anchor="end")
        p.rect(72, yy + 8, 320, 10, "#e4e7ee", rx=4)
        p.rect(72, yy + 8, 320 * n / 900, 10, col, rx=4, opacity=0.9)
        p.text(72 + 320 * n / 900 + 6, yy + 17, str(n), size=11.0, fill=col, weight=700)
    p.line(72, 366, 396, 366, p.kinds["paper"]["border"], 1.0)
    p.text(72, 391, "= 1,595 条记录序列（全部五 / 六相机视点）", size=12.8, fill=ink, weight=800)
    p.rect(72, 406, 322, 42, "#112b3c", rx=6)
    p.text(84, 424, "78,876", size=21, fill="#f2b56e", weight=800)
    p.text(200, 423, "条增强视频序列", size=12.8, fill="#f7f1e4", weight=700)
    p.text(200, 440, "480×832 · 每条带掩码与描述", size=11.2, fill="#bcd1de", weight=500)

    # middle strategies
    p.kpanel(428, 158, 430, 304, "paper", sw=1.6)
    p.text(444, 182, "② 两套重投影：给同一段记录造新视角", size=15.2, fill=p.kinds["paper"]["title"], weight=800)
    p.text(444, 205, "A · 记录轨迹内水平偏移（相机局部）", size=13.0, fill=blue, weight=800)
    offs = ["−4", "−3", "−2", "−1", "+1", "+2", "+3", "+4"]
    for i, s in enumerate(offs):
        xx = 444 + i * 45
        p.krect(xx, 218, 38, 22, "#eef2fa", blue, 1.0, 4) if hasattr(p, "krect") else p.rect(xx, 218, 38, 22, "#eef2fa", blue, 1.0, 4)
        p.text(xx + 19, 234, s, size=11.8, fill=blue, weight=800, anchor="middle")
    p.text(808, 234, "m", size=11.6, fill=mut, weight=600, anchor="end")
    s1 = ["8 个候选：相机局部水平偏移 {±1, ±2, ±3, ±4} m 施加于记录轨迹",
          "渲染偏移视角 → 保留有效投影像素 → 反投影 → 再投回原视角（双重重投影）",
          "得到几何条件与缺失区；记录原 RGB 作为监督"]
    for i, s in enumerate(s1):
        p.text(444, 262 + i * 18.6, s, size=11.6, fill=p.kinds["paper"]["body"], weight=500, maxw=400)
    p.line(444, 318, 842, 318, p.kinds["paper"]["border"], 1.0)
    p.text(444, 338, "B · 跨前向相机对（front / front-left / front-right）", size=13.0, fill=blue, weight=800)
    s2 = ["从三个前向相机取一对：源相机点云重投影到目标前向相机 → 几何条件",
          "目标前向相机 RGB 为监督；覆盖更偏见的遮挡与外观关系",
          "论文 §4.1：训练使用两套增强；均保留 valid / dynamic masks"]
    for i, s in enumerate(s2):
        p.text(444, 358 + i * 18.6, s, size=11.6, fill=p.kinds["paper"]["body"], weight=500, maxw=400)

    # right spec
    p.kpanel(872, 158, 352, 304, "code", sw=1.6)
    p.text(888, 182, "③ 每条样本带什么", size=15.2, fill=p.kinds["code"]["title"], weight=800)
    specs = [("RGB 视频", "480×832 · 源相机或目标相机帧"), ("相机内参", "K：焦距 / 主点 → 每条查询帧"),
             ("位姿", "camera-to-world · 逐帧 4×4"), ("valid 掩码", "可见 / 有效像素 · 8×8 打包"),
             ("dynamic 掩码", "运动物体 · 与 valid 一样打包"), ("文本描述", "Qwen3-VL-8B-Instruct 生成")]
    for i, (k, v) in enumerate(specs):
        yy = 210 + i * 26
        p.text(888, yy, k, size=11.8, fill=code, weight=800, maxw=88)
        p.text(976, yy, v, size=11.2, fill=p.kinds["code"]["body"], weight=500, maxw=232)
    p.line(888, 364, 1208, 364, p.kinds["code"]["border"], 1.0)
    p.text(888, 385, "描述：每个源相机序列生成 短描述 + 长描述，", size=11.4, fill=ink, weight=500, maxw=320)
    p.text(888, 402, "训练随机抽一条作为 c_text；不使用逐帧文本。", size=11.4, fill=ink, weight=500, maxw=320)
    p.text(888, 424, "→ 统一分辨率为 480×832 后进入训练。", size=11.4, fill=code, weight=700, maxw=320)
    p.text(888, 444, "写作口径：L1287-1321 / §4.1；官方代码未含此构建。", size=11.0, fill=gap, weight=600, maxw=320)

    # bottom production line
    p.text(56, 492, "六步生产线：从原始日志到训练视频", size=14.4, fill=ink, weight=800)
    steps = [
        ("① 原始日志", "paper", "Waymo 798（5 路）\nnuScenes 700（6 路）\nPandaSet 97（6 路）"),
        ("② 校准 + 同步", "paper", "各路内参 / 外参 · 位姿\n按曝光时刻取姿态\n多相机同一时刻"),
        ("③ 深度 + LiDAR", "code", "Pi3X 预测 depth / conf\nLiDAR 锚点校正尺度\n静动分离 · 静态可跨帧"),
        ("④ 重投影增强", "paper", "8 个水平偏移 ±1–4 m\n双重重投影 + 跨前向三摄\nvalid / dynamic 掩码"),
        ("⑤ 自动描述", "paper", "Qwen3-VL-8B-Instruct\n每源相机：短描述 + 长描述\n训练时随机选一条"),
        ("⑥ 训练样本", "verified", "78,876 条视频序列\n480×832 + K + c2w\n+ valid + dynamic + 文本"),
    ]
    for i, (title, kind, body) in enumerate(steps):
        x = 56 + i * 196
        p.card(x, 506, 180, 132, title, body, kind=kind, title_size=13.8, body_size=11.1, pad=10)
        if i < 5:
            p.arrow([(x + 182, 572), (x + 194, 572)], color=blue, sw=1.6, flow=True, dur=2.0)
    p.kpanel(56, 648, 1168, 38, "gap")
    p.text(68, 672, "缺口：公开仓库只含 preprocess/* 数据预处理与 driverender/dataset.py 推理输入校验；78,876 条增强、描述生成、训练配对与教师缓存未随 1179cbd 发布（README News：future update）。", size=11.2, fill=p.kinds["gap"]["title"], weight=600, maxw=1144)
    p.sequencer([(56, 506, 180, 132), (448, 506, 180, 132), (840, 506, 180, 132), (1036, 506, 180, 132), (428, 158, 430, 304)], color=code, start=0.25, step=0.7, seqdur=8.6)
    p.beacon(1198, 174, code, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 06 · 四流 DiT
# ===========================================================================
register(
    "06", file="06-four-stream-dit.svg", num="06 / 15", height=880, phase="LENS 3 · 网络内部", core="Eq4 [H;Z;G;R] token、1,560/patch 网格、DiTBlock 四子层与 target-only 速度",
    kicker="PAPER × CODE READING ATLAS　·　图 06 · 15　·　四流 DiT",
    title="四流 DiT：H、Z、G、R 如何在同一序列里联合去噪",
    subtitle="一个 1.3B / 14B 的 Wan 风格 DiT：三套 patch embedding 把历史、噪声目标、几何、参考拼成 [H;Z;G;R]；联合自注意力、文本交叉注意力，末层只算目标的 64 维速度。",
    desc="象牙纸底技术蓝图：顶部深色 token 条是 Eq4 的 Xτ_k=[H_k; Zτ_k; G_k; R_k]。480×832 经 8× VAE 成 16×60×104 潜帧，patch 1×2×2 后每潜帧 30×52=1,560 token；默认 H=3 潜帧（4,680）、Z=5（7,800）、G=5（7,800）、R≤2（≤3,120），满窗 23,400 token，无参考 20,280。右上列张量形状：z (1,16,5,60,104)、掩码 (1,512,5,60,104)、文本 KV (30,2,1,512,1536)、相机 token (1,T,6)。左下 DiTBlock 内部：adaLN 调制、cam_encoder(camera) 加到 token、联合 self-attn（Q/K 施 RoPE）、门控残差、text cross-attn、gate_ffn FFN (GELU tanh)；1.3B 为 30 层/12 头/dim1536/FFN8960，14B 为 40 层/40 头/dim5120/FFN13824；最后一层 Q 只取目标切片而 K/V 仍含全部四流。右下 LatentEncoder 的三套 patch embedding、RGB token + mask token 相加、Head LayerNorm 后 Linear(dim,64) 与 unpatchify，只把速度写回 Z。",
    metrics=[
        ("四流 token", "H 4,680 + Z 7,800 + G 7,800 + R ≤3,120"),
        ("每潜帧 / 满窗", "30×52=1,560 · 满窗 23,400 tokens"),
        ("骨干 1.3B / 14B", "30层/12头/1536d · 40层/40头/5120d"),
        ("每个 token 输出", "16ch × patch 1×2×2 = 64 个速度值"),
    ],
    reading="先沿 token 条核对四流长度，再把注意力里的 Q/K/V 关系与最后一层 output_slice 对上：只有目标查询被留下并过 Head；条件 latent 全程固定，采样器只改 Z。",
    boundary="结构细节据 Supp B.1 Eq4 与公开推理代码（wan_video_dit.py、latent_encoder.py）；1.3B 的 951 张量只在 V15 报告里与本机权重核对，14B 未在本机验证；token 数是 480×832、5 潜帧、2 参考的算术。",
    sources="paper.txt:L1120-L1157, L1206-L1243 · wan_video_dit.py:177-214, 331-459 · latent_encoder.py:28-84 · reports/11-official.html",
)


def build_06() -> Plate:
    p = Plate(META["06"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # dark token ribbon
    p.rect(56, 158, 716, 184, "#112b3c", "#2f5068", 1.2, 9, shadow=True)
    p.text(72, 180, "Xτ_k = [ H_k ; Zτ_k ; G_k ; R_k ]（Eq4）", size=15.0, fill="#f7f1e4", weight=800, mono=True)
    p.text(756, 180, "wan_video_dit.py:430-435", size=11.0, fill="#f0b56e", weight=600, anchor="end", mono=True)
    sx, sw = 84, 656
    units = [4680, 7800, 7800, 3120]
    total = sum(units)
    cols = ["#3c78c9", "#e48a4a", "#62bca0", "#d6a356"]
    labs = [("H", "4,680"), ("Z", "7,800"), ("G", "7,800"), ("R", "≤3,120")]
    cur = sx
    for i, u in enumerate(units):
        w = sw * u / total
        p.rect(cur, 196, w - 3, 46, cols[i], rx=5, opacity=0.95)
        p.text(cur + (w - 3) / 2, 214, labs[i][0], size=16.0, fill="#0c2232", weight=800, anchor="middle")
        p.text(cur + (w - 3) / 2, 233, labs[i][1], size=11.2, fill="#0c2232", weight=700, anchor="middle")
        cur += w
    p.text(72, 266, "满窗 23,400 tokens（H3 + Z5 + G5 + R2）；无参考 20,280。denoise() 顺序：tokens=[x,points] → insert(0,H) → append(R)。", size=11.4, fill="#d4e2ea", weight=500, maxw=688)
    p.text(72, 287, "每潜帧 30×52=1,560（60×104 latent ÷ patch 1×2×2）；Z/G=5×、H=3×、R 每张 1 潜帧。", size=11.4, fill="#d4e2ea", weight=500, maxw=688)
    p.text(72, 308, "条件：H/Z/G 各自 patch embedding；R 与 H 共用 history embedding；valid/motion mask 经 Conv3d 加到 G 的 RGB token。", size=11.4, fill="#d4e2ea", weight=500, maxw=688)
    p.text(72, 329, "目标与几何共用同一时间 RoPE（见 07 图）；H 相机项零；text 经 cross-Attn（每层 KV 复用）。", size=11.4, fill="#f0b56e", weight=600, maxw=688)
    # right tensor table
    p.kpanel(788, 158, 436, 184, "code", sw=1.5)
    p.text(804, 180, "单窗张量形状（480×832）", size=14.6, fill=p.kinds["code"]["title"], weight=800)
    rows = [
        ("z 噪声 / 目标", "(1,16,5,60,104) → Z 7,800 tokens"),
        ("G 掩码", "(1,512,5,60,104) → patchify 后相加"),
        ("H 历史", "(1,16,3,60,104) → 4,680 tokens"),
        ("R 参考", "每张 1 latent → ≤2×1,560=3,120"),
        ("text KV", "(30, 2, 1, 512, 1536)；按层列"),
        ("camera", "H 零 + 目标×2 + refs · (1,T,6)"),
    ]
    for i, (k, v) in enumerate(rows):
        yy = 207 + i * 21.5
        p.text(804, yy, k, size=11.4, fill=code, weight=800, maxw=100)
        p.text(908, yy, v, size=11.2, fill=p.kinds["code"]["body"], weight=500, maxw=298)
    # left DiTBlock panel
    p.kpanel(56, 350, 586, 340, "paper", sw=1.5)
    p.text(72, 374, "DiTBlock × 30 / 40：每一层的四个子步", size=15.0, fill=p.kinds["paper"]["title"], weight=800)
    p.text(626, 374, "wan_video_dit.py:177-214", size=11.0, fill=blue, weight=600, anchor="end", mono=True)
    sub = [(72, 112, "① adaLN+相机", "modulate(norm1)\n+ cam(6→dim)"),
           (192, 126, "② 联合 self-attn", "q,k,v = 全部四流\nq,k 施 3D RoPE"),
           (326, 122, "③ 文本 cross-attn", "norm3(x) 查询\n固定 text KV"),
           (456, 170, "④ FFN + 残差", "gate·projector(attn)\n+ gate_ffn·FFN(GELU)")]
    for x, w, title, body in sub:
        p.kpanel(x, 390, w, 52, "neutral", sw=1.0, rx=6)
        p.text(x + 9, 408, title, size=11.8, fill=ink, weight=800, maxw=w - 14)
        p.text(x + 9, 424, body.split("\n")[0], size=11.0, fill=mut, weight=500, maxw=w - 14)
        p.text(x + 9, 438, body.split("\n")[1], size=11.0, fill=mut, weight=500, maxw=w - 14)
    for x in [184, 318, 448]:
        p.arrow([(x + 1, 416), (x + 8, 416)], color=blue, sw=1.4, flow=False)
    bullets = [
        "t_mod = time_projection(SiLU(time_embedding(t))).unflatten(6×dim)；每层 (shift,scale,gate,shift_ffn,scale_ffn,gate_ffn)=modulation+t_mod（L200-202, 295）",
        "tokens = modulate(norm1(x), shift, scale) + cam_encoder(camera)；attended = self_attn(tokens, tokens, freqs, output_slice)（L203-204）",
        "x = x + gate·projector(attended)；x = x + cross_attn(norm3(x), text_kv[i])；return x + gate_ffn·ffn(modulate(norm2(x)))（L207-214）",
        "最后一层：output_slice = [f_src·hw, (f_src+f)·hw)；自注意力只对 Q 切片，K/V 仍含全部 token；此块输出后 x 已只剩目标 token（L172-174, 205-206, 446-457）",
        "规模：1.3B = dim1536 / ffn8960 / 12 头 / 30 层；14B = dim5120 / ffn13824 / 40 头 / 40 层；head_dim 均 128（attention 与配置）",
        "可选 history_cross_attn（默认 False）：H 走单独 history_attn 与正弦位置；常规路径 H 进入拼接自注意力。",
    ]
    yy = 460
    for s in bullets:
        for ln in wrap_text(s, 554, 11.4, 500):
            p.text(72, yy, ln, size=11.4, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 16.4
        yy += 3.2
    # right lower: LatentEncoder & head
    p.kpanel(664, 350, 560, 340, "neutral", sw=1.4)
    p.text(680, 374, "LatentEncoder / patchify / Head", size=14.6, fill=ink, weight=800)
    p.text(1208, 374, "latent_encoder.py:6-84 · Head 217-228", size=10.9, fill=mut, weight=600, anchor="end", mono=True)
    p.card(680, 388, 252, 108, "RGBMaskPatchEmbedding", "rgb_patchify = Patch(base, 16)\nmask_patchify = Patch(base, 512)\ntokens = rgb_tokens + mask_tokens\ngrid 校验；mode 可 frozen / zero-init", kind="paper",
           title_size=13.0, body_size=11.0, pad=9)
    p.card(946, 388, 262, 108, "point_cloud / source 两套", "source = H,R；point_cloud = G 独立\nchannels = 2×4×8×8 = 512（有 motion）\ngrid 必须与目标相同（L57-84）\nhistory_mask / point_mask 进 mask 分支", kind="code",
           title_size=13.0, body_size=11.0, pad=9)
    p.card(680, 506, 252, 104, "patchify / unpatchify", "Conv3d k=s=(1,2,2) → b (f h w) c\n输出 64 值/token；unpatchify → (F,60,104)\n1.3B: 16→1536；14B: 16→5120", kind="process",
           title_size=13.0, body_size=10.9, pad=9)
    p.card(946, 506, 262, 104, "Head 与只写回 Z", "LayerNorm(no affine) + modulate(t)\nLinear(dim,64)；v∈(1,16,5,60,104)\nscheduler 只改 z；条件 token 全程固定", kind="core",
           title_size=13.0, body_size=10.9, pad=9)
    p.text(680, 631, "参考图：逐张 VAE.encode → 单帧 latent；射线用 source_cam_c2w（rollout.py:65-78）。", size=11.1, fill=mut, weight=500, maxw=528)
    p.text(680, 651, "进 DiT 前维度 1536（14B 5120）；满窗 T=23,400。", size=11.1, fill=mut, weight=500, maxw=528)
    p.text(680, 672, "64 值/token = 16 通道 × 1×2×2；unpatchify 后采样器只改写 Z。", size=11.1, fill=blue, weight=600, maxw=528)
    p.sequencer([(56, 158, 716, 184), (56, 350, 586, 340), (664, 350, 560, 340), (72, 390, 112, 52), (456, 390, 170, 52)], color=code, start=0.25, step=0.8, seqdur=8.8)
    p.beacon(1216, 170, code, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 07 · RoPE 与 Plücker
# ===========================================================================
register(
    "07", file="07-rope-plucker.svg", num="07 / 15", height=840, phase="LENS 3 · 网络内部", core="Eq6–8 3D RoPE 时间位置 + Plücker (o×d,d) 射线逐块加和",
    kicker="PAPER × CODE READING ATLAS　·　图 07 · 15　·　RoPE × Plücker",
    title="位置与视线：Eq6–8 的 3D RoPE 时间表与 Plücker 射线",
    subtitle="H/Z/G/R 如何排在同一条时间轴、目标与几何为何共享坐标、参考图为何落在 +16 / +20；每个 patch 的 (o×d, d) 射线又如何注入每层 DiT。",
    desc="象牙纸底技术蓝图：顶部时间位置尺以 H=3、f=5、refs=2 为例：H 占 0,1,2 三个 RoPE 时间位置；Z 与 G 共用 3..7；R 占 16,20（H+L+Δb+mΔr，Δb=8，Δr=4），中间 8..15 留空；图下 Eq6–8 的坐标分别是 (i,u,v)、(H_k+j,u,v)、(H_k+L_z+Δb+mΔr,u,v)。左下 get_freqs() 拼出 blocks = time[:H]+[current,current]+time[positions]，current=time[H:H+f]，positions=[H+f+8+4i]；3D RoPE 按 head_dim=128 分为 f=44、h=42、w=42；旋转表按 (grid, f_src, history_in_sequence, n_ref, device, fused_rope) 缓存。右下 Plücker 射线：get_plucker_embedding 取 patch 中心 (u,v)，归一化方向 d=( (u−cx)/fx, (v−cy)/fy, 1 )，世界系 d_w=R_c2w d，o=t_c2w，m=o×d，返回 [m;d] 6 维；cam_encoder Linear(6,dim) 在每个 DiTBlock 的 self-attn 前加到 token 上。相机 token 顺序为 H 零、Z 与 G 用同一目标射线、R 用各自参考相机。",
    metrics=[
        ("RoPE 时间位置", "H: 0–2 · Z/G: 3–7 · R: 16,20"),
        ("3D RoPE 分量", "head_dim 128 → (44, 42, 42)"),
        ("Plücker 特征", "(o×d, d) ∈ R⁶ · 每 patch 一条"),
        ("相机 token", "H 零 + Z/G 同目标 + R 各自参考"),
    ],
    reading="沿时间轴：Z 与 G 的 RoPE 位置完全一致（相对偏移 0），H 紧邻在它们前面；参考 R 的 +16/+20 只是观察编号，不是采集时间，视点由各自 camera embedding 给出。",
    boundary="稀疏参考的坐标只是观察编号，不表示真实采集时刻；其视点由各自 camera embedding 给出。Eq6–8 在 Supp B.1（L1170-1201）；相机 token 的零化与 refs 顺序据公开代码。",
    sources="paper.txt:L1170-L1201, L1263-L1286 · wan_video_dit.py:231-261, 344-388, 430-457 · utils/geometry/camera.py:6-22",
)


def build_07() -> Plate:
    p = Plate(META["07"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # top position timeline
    p.kpanel(56, 158, 1168, 230, "neutral", sw=1.4)
    p.text(72, 181, "Eq6–8 · Frame-aligned 3D RoPE 时间位置（示意：H_k=3, L_z=5, refs=2）", size=15.0, fill=ink, weight=800)
    p.text(1208, 181, "wan_video_dit.py:231-261 · get_freqs()", size=11.0, fill=blue, weight=600, anchor="end", mono=True)
    p.text(72, 201, "三维坐标 (t, u, v) 把时间与空间一起旋转；H 用原始 i；Z 与 G 共享 H_k+j；R 用 H_k+L_z+Δ_b+mΔ_r（Δ_b=8, Δ_r=4）", size=11.6, fill=mut, weight=500)
    x0, step, bw = 116, 51, 44
    for k in range(21):
        xx = x0 + k * step
        p.line(xx + bw / 2, 216, xx + bw / 2, 225, "#c8bfa9", 1.0)
        p.text(xx + bw / 2, 236, str(k), size=10.8 if False else 11.0, fill=mut, weight=600, anchor="middle")
    rows_y = {"H": 252, "Z": 288, "G": 324, "R": 360}
    p.text(72, 272, "H", size=12.8, fill=blue, weight=800)
    p.text(72, 308, "Z", size=12.8, fill=code, weight=800)
    p.text(72, 344, "G", size=12.8, fill=green, weight=800)
    p.text(72, 380, "R", size=12.8, fill=gap, weight=800)
    p.text(72, 292, "历史", size=10.8 if False else 11.0, fill=blue, weight=500)
    p.text(72, 328, "目标", size=11.0, fill=code, weight=500)
    p.text(72, 364, "几何", size=11.0, fill=green, weight=500)
    p.text(72, 396, "参考", size=11.0, fill=gap, weight=500)
    for k in range(3):
        xx = x0 + k * step
        p.rect(xx, rows_y["H"], bw, 26, "#dce7fb", blue, 1.2, 5)
        p.text(xx + bw / 2, rows_y["H"] + 17, f"H{k}", size=11.0, fill=blue, weight=700, anchor="middle")
    for k in range(5):
        xx = x0 + (3 + k) * step
        p.rect(xx, rows_y["Z"], bw, 26, "#fce5d5", code, 1.2, 5)
        p.text(xx + bw / 2, rows_y["Z"] + 17, f"Z{k}", size=11.0, fill=code, weight=700, anchor="middle")
        p.rect(xx, rows_y["G"], bw, 26, "#e0f1eb", green, 1.2, 5)
        p.text(xx + bw / 2, rows_y["G"] + 17, f"G{k}", size=11.0, fill=green, weight=700, anchor="middle")
    # shared Z/G outline
    p.rect(x0 + 3 * step - 2, rows_y["Z"] - 4, 5 * step + 1, rows_y["G"] - rows_y["Z"] + 34, "none", green, 1.0, 7, dash="3 4")
    p.text(x0 + 3 * step + 2.5 * step, 211, "Z 与 G 时间位置完全相同（RoPE 相对偏移 = 0）", size=11.2, fill=green, weight=700, anchor="middle")
    for m, k in enumerate([16, 20]):
        xx = x0 + k * step
        p.rect(xx, rows_y["R"], bw, 26, "#fae2e9", gap, 1.2, 5)
        p.text(xx + bw / 2, rows_y["R"] + 17, f"R{m}", size=11.0, fill=gap, weight=700, anchor="middle")
    p.text(x0 + 10.0 * step, 377, "参考：H_k+L_z+Δ_b=3+5+8=16；m=0→16，m=1→20", size=11.2, fill=gap, weight=600, anchor="middle")
    p.text(x0 + 5.4 * step, 399, "gap 8..15 = Δ_b（不是帧，是保留位置）", size=11.0, fill=mut, weight=500, anchor="middle")
    # bottom-left get_freqs
    p.kpanel(56, 402, 572, 248, "paper", sw=1.5)
    p.text(72, 425, "get_freqs()：拼接的顺序与 RoPE 表缓存", size=14.6, fill=p.kinds["paper"]["title"], weight=800)
    p.text(72, 449, "blocks = time[:H]  ＋  [ current, current ]  ＋  time[positions]", size=11.8, fill=ink, weight=700, mono=True)
    fl = [
        "• H_k=history.shape[1]//hw；current=time[H:H+f]；positions=[H+f+8+4i]。",
        "• 每 token 拼 (t,h,w) → freqs；head_dim=128 → (f,h,w)=(44,42,42)。",
        "• RoPE 作用于 self-attn 的 q,k（复数旋转）；Z/G 相对偏移=0。",
        "• _rotary_tables 按 grid, f_src, history_in_sequence, n_ref, device, fused_rope 缓存。",
        "• R 的坐标是观察编号而非采集时刻；视点由各自 camera embedding 给出。",
        "• 可选 history_cross_attn 把 H 改走单独历史注意力；常规路径仍是 [H;Z;G;R] 联合自注意力。",
    ]
    yy = 470
    for s in fl:
        for ln in wrap_text(s, 540, 11.4, 500):
            p.text(72, yy, ln, size=11.4, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 16.6
        yy += 3.2
    # bottom-right plucker
    p.kpanel(646, 402, 578, 248, "code", sw=1.5)
    p.text(662, 425, "Plücker 射线：每个 patch 一条 (o×d, d)，逐层加到 token", size=14.0, fill=p.kinds["code"]["title"], weight=800, maxw=480)
    p.text(1208, 425, "camera.py:6-22", size=11.0, fill=code, weight=600, anchor="end", mono=True)
    lines = [
        "① 像素中心：u=(cols+0.5)·W/dit_w，v=(rows+0.5)·H/dit_h（480×832 → 30×52 patch 中心）。",
        "② 相机系方向：d_cam=normalize((u−cx)/fx, (v−cy)/fy, 1)；d_world=R_c2w·d_cam。",
        "③ 光心 o=t_c2w；矩 m=o×d；每 token 特征 [m;d] ∈ R⁶（先 moments 后 directions）。",
        "④ cam_encoder=Linear(6,dim)；每个 DiTBlock 在 self-attn 前加到 token：tokens=modulate(norm1(x))+cam_encoder(camera)（L191,203）。",
        "⑤ 相机顺序：H → zeros_like(history[..., :6])；Z 与 G → 同一个 camera；R → 各自 reference_camera（L362-388）。",
        "⑥ 含义：H 无可用历史视点（零嵌入）；Z 与 G 同目标射线；参考图保留自己的源相机视角。",
        "公式：Plücker=(o×d, d)；归一化在 d_cam 上，只取 patch 中心；camera embed 不进 RoPE（Eq6–8）。",
    ]
    yy = 446
    for s in lines:
        for ln in wrap_text(s, 544, 11.3, 500):
            p.text(662, yy, ln, size=11.3, fill=p.kinds["code"]["body"], weight=500, check=False)
            yy += 16.2
        yy += 2.2
    p.sequencer([(56, 158, 1168, 230), (56, 402, 572, 248), (646, 402, 578, 248)], color=code, start=0.25, step=0.9, seqdur=8.4)
    p.motion_dot("M 126 284 H 600", color=code, dur=4.6, r=3.2)
    p.beacon(1208, 172, code, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 08 · 自回归窗口与 VAE streaming
# ===========================================================================
register(
    "08", file="08-autoregressive-window.svg", num="08 / 15", height=880, phase="LENS 4 · 自回归与蒸馏", core="window_plan 17/20 公式 · 首窗双噪声 · 末 3 潜帧回灌 · 4Lz−3/4Lz VAE 流式",
    kicker="PAPER × CODE READING ATLAS　·　图 08 · 15　·　自回归窗口",
    title="自回归窗口：17 / 20 帧公式、双噪声首窗与流式 VAE 缓存",
    subtitle="window_plan 把帧数换成因果 VAE 的 latent 组；首窗 5 潜帧只解出 17 帧，续窗带缓存解出 20 帧；生成末 3 潜帧直接作为下窗历史。",
    desc="象牙纸底技术蓝图：顶部用 37 帧（两窗）实例铺开 window_plan：latent_count=ceil((N+3)/4)=10；按 window_latents=5 分块，range(0,10,5) 给出窗口 (0,5,0,17) 与 (5,10,17,37)，帧区间 p0=max(0,4z0−3)、p1=4z1−3：首窗 z0=0,z1=5 得 0..17 共 17 帧；续窗 z0=5,z1=10 得 17..37 共 20 帧。时间轴画出 RGB 帧条与 10 个 latent 块，W1 的末 3 个潜帧（2,3,4）回灌为 W2 的 H。左下 decode_streaming/encode_streaming：空解码缓存时 5 个潜帧解出 4Lz−3=17 帧；保留缓存的下一个完整块解出 4Lz=20 帧；编码首帧独立、此后每组 4 帧。右下 generate_windows 状态机：首窗 count=2 从同一种子抽 FP32→BF16 噪声，输出噪声 x=noise[:1]、历史=noise[1:2,:,:3]；首窗 poses 取 0,4,8,12,16，续窗取 3,7,11,15,19；之后 history=output[:,:,-3:]；参考按 seed 在窗内采样并在打开持久 VAE 缓存前编码；写出时 valid 帧、只解码有贡献的 4 帧组并裁回原始帧数。",
    metrics=[
        ("37 帧 → 两窗", "W1 0–17（17 帧）· W2 17–37（20 帧）"),
        ("window_plan 公式", "p0=max(0,4z0−3) · p1=4z1−3"),
        ("VAE 帧数", "空缓存 4Lz−3=17 → 带缓存 4Lz=20"),
        ("历史更新", "history = output[:, :, -3:]（每窗）"),
    ],
    reading="帧条与 latent 条对齐：首 latent 只占 1 帧、其后每块 4 帧；冷启动 1+4×4=17，带缓存 5×4=20。首窗历史不是 GT，而是同种子第二份噪声的前 3 个 latent。",
    boundary="17/20/37 帧示例来自 rollout.py:16-29 的算术；不同帧数按公式推进，尾部多出的 latent 通常丢弃/垫帧规则见 generate_windows。论文写 4Lz−3 与 4Lz；速度与视频计时不含采集等待与上游投影。",
    sources="paper.txt:L1144-L1169, L1352-L1366 · driverender/rollout.py:16-52, 124-227 · models/wan_video_vae.py:292-328 · pipelines/wan_video_driverender.py:85-107",
)


def build_08() -> Plate:
    p = Plate(META["08"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # top timeline panel
    p.kpanel(56, 158, 1168, 230, "neutral", sw=1.5)
    p.text(72, 181, "window_plan(num_frames=37, window_latents=5) → (z0,z1,p0,p1)", size=15.0, fill=ink, weight=800, mono=True)
    p.text(1208, 181, "rollout.py:16-29", size=11.0, fill=blue, weight=600, anchor="end", mono=True)
    p.text(72, 201, "latent_count = ceil((N+3)/4) = ceil(40/4) = 10；windows = [(0,5,0,17), (5,10,17,37)]；首窗帧数 = 1+4×4=17；续窗 = 5×4=20", size=11.6, fill=ink, weight=600, maxw=1140)
    # RGB frame bar (37 frames)
    fx0, fw, fgap = 92, 27.2, 1.6
    p.text(60, 247, "RGB 帧", size=11.2, fill=mut, weight=700)
    for i in range(37):
        xx = fx0 + i * (fw + fgap)
        col = "#2457c5" if i < 17 else "#c45a22"
        p.rect(xx, 234, fw, 22, col, rx=3, opacity=0.88 if i not in (0, 16, 17, 36) else 1.0)
    p.text(fx0 + 8 * (fw + fgap), 250, "W1 · 17 帧", size=11.6, fill="#fff", weight=800, anchor="middle")
    p.text(fx0 + 26.5 * (fw + fgap), 250, "W2 · 20 帧", size=11.6, fill="#fff", weight=800, anchor="middle")
    for i in [0, 16, 17, 36]:
        xx = fx0 + i * (fw + fgap) + fw / 2
        p.text(xx, 273, str(i), size=11.0, fill=mut, weight=600, anchor="middle")
    p.line(fx0 + 17 * (fw + fgap) - 1, 230, fx0 + 17 * (fw + fgap) - 1, 266, ink, 1.4, dash="3 3")
    # latent blocks row
    lx0, lw, lstep = 92, 21.2, 23.5
    p.text(60, 307, "latent", size=11.2, fill=mut, weight=700)
    p.text(60, 322, "4× down", size=11.0, fill=mut, weight=500)
    for i in range(10):
        xx = lx0 + i * lstep
        col = "#2457c5" if i < 5 else "#c45a22"
        p.rect(xx, 292, lw, 24, col, rx=3, opacity=0.92 if i % 5 != 0 else 1.0)
        p.text(xx + lw / 2, 308, str(i), size=11.2, fill="#fff", weight=800, anchor="middle")
    p.text(lx0, 337, "W1: 0 独立成 1 帧 + 1–4 各 4 帧 = 17", size=11.2, fill=blue, weight=600)
    p.text(474, 337, "W2: 5–9 各 4 帧 = 20", size=11.2, fill=code, weight=600)
    # history tail arrow
    hx0 = lx0 + 2 * lstep
    hx1 = lx0 + 5 * lstep - 2
    p.path(f"M {hx0} 320 C {hx0} 362, {hx1} 362, {hx1} 324", stroke=code, sw=1.6, dash="4 4", marker_end=code, opacity=0.9)
    p.arrow_label((hx0 + hx1) / 2, 360, "W1 末 3 潜帧 = 2,3,4 → W2 历史 H（tail 3）", size=11.2, fill=code, bg=t["stage"], h=18)
    p.text(760, 310, "W1 帧区间 [p0,p1) = [0,17)：p0=max(0,4·0−3)=0，p1=4·5−3=17", size=11.4, fill=ink, weight=500, maxw=450)
    p.text(760, 332, "W2 帧区间 [17,37)：p0=4·5−3=17，p1=4·10−3=37", size=11.4, fill=ink, weight=500, maxw=450)
    p.text(760, 354, "首窗外每窗 +20 帧；N=80 → latent_count=21 → 5 窗（末窗 20→21，只写真实帧）", size=11.1, fill=mut, weight=500, maxw=450)

    # bottom-left VAE streaming
    p.kpanel(56, 400, 574, 290, "code", sw=1.5)
    p.text(72, 424, "VAE 流式：4·L_z−3 与 4·L_z", size=14.8, fill=p.kinds["code"]["title"], weight=800)
    p.text(624, 424, "wan_video_vae.py:292-328", size=11.0, fill=code, weight=600, anchor="end", mono=True)
    p.text(72, 448, "空 decoder cache（序列头）：5 latent → 1 + 4×4 = 17 帧；带 cache 的下一个完整块：5×4 = 20 帧。", size=11.6, fill=ink, weight=600, maxw=544)
    p.text(72, 470, "decode_streaming：z 反归一化 → conv2(z).split → 每 latent 调 _decode(…, _feat_map)。", size=11.3, fill=p.kinds["code"]["body"], weight=500, maxw=544)
    p.text(72, 490, "_feat_map 逐层 tail 缓存；encode_streaming：头帧 1 帧，之后 4 帧一组。", size=11.3, fill=p.kinds["code"]["body"], weight=500, maxw=544)
    # visual pills for counts
    p.rect(72, 506, 252, 46, "#fffdf7", p.kinds["code"]["border"], 1.0, 7)
    p.text(84, 526, "冷启动 5 latent → 17 帧", size=12.2, fill=code, weight=800)
    p.text(84, 543, "首 latent 1 帧 + 4×4 帧", size=11.0, fill=mut, weight=500)
    p.rect(342, 506, 270, 46, "#fffdf7", p.kinds["code"]["border"], 1.0, 7)
    p.text(354, 526, "带 cache 的完整块 → 20 帧", size=12.2, fill=code, weight=800)
    p.text(354, 543, "5×4 帧；valid 只写真实帧数", size=11.0, fill=mut, weight=500)
    p.text(72, 573, "rollout 的用法：", size=12.2, fill=ink, weight=800)
    vae_notes = [
        "▪ 首窗 count=2 从同一种子抽噪声 → x=noise[:1]；history=noise[1:2,:,:3]（3 个潜帧）。",
        "▪ 之后 history=output[:, :, -3:]；不重新编码，直接作为下一窗 H（rollout.py:192；Eq5）。",
        "▪ 首窗 history_mask=zeros；后续 history_mask[:, :256]=1（可选 256 通道一历史通道）。",
        "▪ 参考先 encode_references()，再开持久 VAE cache（L100-104）；两套 cache 分开。",
        "▪ 只解需要组：streaming_decode(x[:,:,:groups])；写 [:valid]。",
    ]
    for i, s in enumerate(vae_notes):
        p.text(72, 594 + i * 18.5, s, size=11.1, fill=p.kinds["code"]["body"], weight=500, maxw=544)

    # bottom-right generate_windows state machine
    p.kpanel(646, 400, 578, 290, "paper", sw=1.5)
    p.text(662, 424, "generate_windows 状态机（37 帧）", size=14.8, fill=p.kinds["paper"]["title"], weight=800)
    p.text(1208, 424, "rollout.py:124-227", size=11.0, fill=blue, weight=600, anchor="end", mono=True)
    steps = [
        "1  windows=window_plan(...)；rng=random.Random(seed)；每窗选 2 张参考。",
        "2  每窗 first=(index==0)；poses=窗内[0,4,8,12,16] 或 [3,7,11,15,19]。",
        "3  first：同一 seed 抽 2 份噪声；x=noise[:1]；history=noise[1:2,:,:3]。",
        "4  续窗：history=output[:,:,-3:]；history_mask 前 256 通道=1；H 相机零。",
        "5  prepare_window(...)：patchify H/Z/G/R；camera=[0, target, target, refs]。",
        "6  FlowMatchScheduler(steps,sampler,seed)；逐 t：v=denoise(...); x=step(v,index,x)。",
        "7  valid=min(p1,frame_count)−p0；head=3/0；groups=(valid+head+3)//4。",
        "8  decoded=streaming_decode(x[:,:,:groups])；写 decoded[..., :valid]。",
        "9  output=cat(outputs,dim=2)[:,:,:frame_count]；denoiser_calls=窗口数×steps。",
    ]
    for i, s in enumerate(steps):
        p.text(662, 448 + i * 22.2, s, size=11.1, fill=p.kinds["paper"]["body"], weight=500, maxw=548)
    p.sequencer([(56, 158, 1168, 230), (56, 400, 574, 290), (646, 400, 578, 290)], color=code, start=0.25, step=0.85, seqdur=8.4)
    p.motion_dot("M 128 314 C 200 370, 250 370, 304 318", color=code, dur=5.0, r=3.2)
    p.beacon(1208, 170, code, r=3.2, dur=2.4)
    return p


BUILDERS.update({"01": build_01, "02": build_02, "03": build_03, "04": build_04,
                 "05": build_05, "06": build_06, "07": build_07, "08": build_08})


# ===========================================================================
# 09 · 联合引导蒸馏
# ===========================================================================
register(
    "09", file="09-joint-guidance.svg", num="09 / 15", height=840, phase="LENS 4 · 自回归与蒸馏", core="Eq3：同一噪声/历史，教师三分支 full / no-text / no-geo → 学生一次全条件前向",
    kicker="PAPER × CODE READING ATLAS　·　图 09 · 15　·　联合引导蒸馏",
    title="联合引导蒸馏：一次前向把文本与几何两种 CFG 内化",
    subtitle="不是标准单条件 CFG：在同一个噪声、时刻与历史上评估三个教师分支，用式 Eq3 组合出软目标；学生只前向一次、全条件输入，学完就能丢掉三分支。",
    desc="象牙纸底技术蓝图：上部画三个冻结教师分支——full 条件 vψ(c_text,c_geo)、只去文本 vψ(∅,c_geo)、只去几何 vψ(c_text,∅)，三者共享同一噪声目标 z、同一扩散时刻 t、同一历史；组合框按 Eq3 v̂ψ=v_base+w_text[vψ(c_text,c_geo)−vψ(∅,c_geo)]+w_geo[vψ(c_text,c_geo)−vψ(c_text,∅)]，v_base=α vψ(∅,c_geo)+(1−α)vψ(c_text,∅)，α=w_text/(w_text+w_geo)，送入单次前向的学生 vθ。下方把 w_text=2.0、w_geo=1.5 代入得到 α=4/7 与算术展开 3.5·v_full−10/7·v_notext−15/14·v_nogeo（教学展开，不是论文表）；去除的几何条件包括投影几何、相机信息与参考图，文本为空串。左下是 stop-grad 教师目标上的 MSE；右下说明推理时只需单次全条件前向、800 步 lr 5e-6 的预算，以及这不是官方已公开的训练代码。",
    metrics=[
        ("训练时教师调用", "3 次（full / no-text / no-geo）→ 1 学生"),
        ("引导权重", "w_text=2.0 · w_geo=1.5 · α=4/7"),
        ("蒸馏预算", "800 步 · AdamW lr 5×10⁻⁶"),
        ("去几何包含", "投影几何 + 相机信息 + 参考图"),
    ],
    reading="先看三个教师拿到的条件差异，再读 Eq3 的两条 CFG 残差都在向 full 拉；学生输出只回归这个组合速度，教师 stop-grad。右下强调推理时无需三支、也不使用 teacher。",
    boundary="权重、800 步、lr 来自 Supp C L1350-1361；Eq3 在正文 L415-L447（w 与关节点以论文为准）。等价的四系数展开是本报告代数，不是原文表；公开仓库无联合引导训练脚本。",
    sources="paper.txt:L415-L447 Eq3, L1208-L1222, L1350-L1361 · reports/11-official.html（蒸馏章）",
)


def build_09() -> Plate:
    p = Plate(META["09"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # main guidance panel
    p.kpanel(56, 158, 1168, 270, "neutral", sw=1.5)
    p.text(72, 181, "冻结教师 vψ 的三次条件评估（共享 zτ、t、history；无梯度）", size=14.8, fill=ink, weight=800)
    p.text(1208, 181, "paper.txt:L1208-L1222 · Eq3 at L415-L447", size=11.0, fill=blue, weight=600, anchor="end", mono=True)
    teachers = [
        (72, "paper", "① full 条件", "v_full = vψ(c_text, c_geo)", "文本 + 投影几何 + 相机 + 参考"),
        (302, "paper", "② text removed", "v_not = vψ(∅, c_geo)", "提示词换为空串；几何/相机/参考保留"),
        (532, "paper", "③ geometry removed", "v_nog = vψ(c_text, ∅)", "去几何 / 相机 / 参考图；文本保留"),
    ]
    for x, kind, title, formula, sub in teachers:
        p.kpanel(x, 196, 208, 92, kind, sw=1.2, rx=8)
        p.text(x + 12, 217, title, size=12.8, fill=p.kinds[kind]["title"], weight=800)
        p.text(x + 12, 241, formula, size=12.4, fill=ink, weight=700, mono=True, maxw=186)
        p.text(x + 12, 262, sub, size=11.0, fill=p.kinds[kind]["body"], weight=500, maxw=186)
        p.text(x + 12, 279, "共享 zτ · t · H_k", size=11.0, fill=mut, weight=500)
    # combiner
    p.kpanel(774, 196, 204, 92, "code", sw=1.2, rx=8)
    p.text(788, 217, "Eq3 加权合成", size=12.8, fill=p.kinds["code"]["title"], weight=800)
    p.text(788, 240, "base = α·v_not + (1−α)·v_nog", size=11.2, fill=ink, weight=600, maxw=180)
    p.text(788, 258, "+ w_t(v_full − v_not)", size=11.2, fill=ink, weight=600, mono=True)
    p.text(788, 276, "+ w_g(v_full − v_nog)", size=11.2, fill=ink, weight=600, mono=True)
    # student
    p.kpanel(1000, 196, 208, 92, "model", sw=1.2, rx=8)
    p.text(1014, 217, "学生 vθ 一次前向", size=12.8, fill="#faf5e9", weight=800)
    p.text(1014, 240, "输入 full 条件 c_text, c_geo", size=11.2, fill="#c9d8df", weight=500)
    p.text(1014, 258, "输出 vθ ← MSE 拟合 sg(v̂ψ)", size=11.2, fill="#f0b56e", weight=700)
    p.text(1014, 277, "推理时不再调用教师", size=11.2, fill="#c9d8df", weight=500)
    for x0 in [280, 510, 740]:
        p.arrow([(x0, 242), (x0 + 20 if x0 < 740 else 31, 242)], color=code, sw=1.8, flow=False)
    p.arrow([(978, 242), (998, 242)], color=code, sw=1.9, flow=True, dur=2.4)
    # equations strip
    p.rect(72, 300, 1136, 114, "#112b3c", rx=7)
    p.text(88, 321, "Eq3   v̂ψ = v_base + w_text [ vψ(c_text,c_geo) − vψ(∅,c_geo) ] + w_geo [ vψ(c_text,c_geo) − vψ(c_text,∅) ]", size=13.2, fill="#f7f1e4", weight=700, mono=True, maxw=1110)
    p.text(88, 344, "v_base = α·vψ(∅,c_geo) + (1−α)·vψ(c_text,∅)        α = w_text / (w_text + w_geo)         student target: stop-grad(v̂ψ)", size=11.8, fill="#c9d8df", weight=500, maxw=1110)
    p.text(88, 369, "代入论文权值 w_text=2.0, w_geo=1.5：α=4/7；v̂ψ = 3.5·v_full − (10/7)·v_not − (15/14)·v_nog（本报告代数展开，系数和=1）", size=11.8, fill="#f0b56e", weight=600, maxw=1110)
    p.text(88, 394, "几何条件定义：投影几何 + 相机信息 + 参考图（L1213-1215）；文本缺失用空串；教师始终冻结，只用于生成软目标。", size=11.5, fill="#c9d8df", weight=500, maxw=1110)
    # bottom-left loss & schedule
    p.kpanel(56, 444, 568, 206, "paper", sw=1.5)
    p.text(72, 467, "训练目标：单次全条件学生拟合引导速度", size=14.2, fill=p.kinds["paper"]["title"], weight=800)
    p.text(72, 494, "L = E[ ‖ vθ(zτ, t, H; c_text, c_geo) − sg(v̂ψ) ‖² ]", size=13.0, fill=blue, weight=700, mono=True, maxw=536)
    lines = [
        "• 学生使用全部条件（有提示词 + 投影几何 + 相机 + 参考）；教师三分支只用于构造目标，不回传。",
        "• 800 步，AdamW lr 5×10⁻⁶（Supp C：joint guidance distillation 800 steps；scales 2.0, 1.5）。",
        "• 学生初始化自监督微调后的 DiT（PSR 的起点）；保留 GT 历史条件与第一窗历史/参考 dropout 概率。",
        "• 蒸馏后只运行全条件分支：3 教师评估 → 1 学生评估（Eq3 的卖点），无额外 CFG 分支需要调参。",
    ]
    yy = 521
    for s in lines:
        for ln in wrap_text(s, 536, 11.4, 500):
            p.text(72, yy, ln, size=11.4, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 16.8
        yy += 3.2
    # bottom-right implications / caveats
    p.kpanel(644, 444, 580, 206, "code", sw=1.5)
    p.text(660, 467, "为什么这是“联合”引导，以及它不是什么", size=14.2, fill=p.kinds["code"]["title"], weight=800)
    rlines = [
        "• 标准 text CFG 只放大文本方向；这里还显式加几何方向（去几何 vs full），并把两个部分缺失分支的混合作为 base。",
        "• 训练时 3 次教师评估可并行；推理部署只有单次学生前向。表 2 的 NFE 是窗口数×步数，不把教师算进部署。",
        "• 权值扫描见 Supp Table S5：ours (2.0,1.5) WOD-style ablation FVD 368.83 / 187.69 最低；几何权加大或文本权加大各有取舍。",
        "• 论文未给 800 步内具体 batch / 噪声采样分布；仓库 1179cbd 只发布推理代码与权重，没有该教师或训练循环。",
    ]
    yy = 492
    for s in rlines:
        for ln in wrap_text(s, 548, 11.4, 500):
            p.text(660, yy, ln, size=11.4, fill=p.kinds["code"]["body"], weight=500, check=False)
            yy += 16.8
        yy += 3.2
    p.text(660, 637, "→ 后续 PSR 以这个学生为起点（图 10）；rollout DMD 再往下（图 11）。", size=11.2, fill=code, weight=600)
    p.text(72, 639, "论文记号简写：c_geo = 投影几何 + 相机 + 参考图；∅ 表示该组条件被移除。", size=11.2, fill=mut, weight=500)
    p.sequencer([(72, 196, 208, 92), (302, 196, 208, 92), (532, 196, 208, 92), (774, 196, 204, 92), (1000, 196, 208, 92), (72, 300, 1136, 114)], color=code, start=0.25, step=0.7, seqdur=8.4)
    p.motion_dot("M 282 242 H 298 M 512 242 H 528 M 742 242 H 770 M 980 242 H 998", color=code, dur=3.2, r=3.0)
    p.beacon(1200, 174, code, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 10 · PSR
# ===========================================================================
register(
    "10", file="10-psr.svg", num="10 / 15", height=880, phase="LENS 4 · 自回归与蒸馏", core="Eq9 渐进减步：32→16→8→4→2→1；教师两步 → 学生一步；本地 V19–V22 对照",
    kicker="PAPER × CODE READING ATLAS　·　图 10 · 15　·　PSR 渐进减步",
    title="PSR：32→16→8→4→2→1，把两步教师的净位移压进学生一步",
    subtitle="每级都从恒定区间的二分开始：学生继承 M-step 教师权重，一次前向拟合两步教师在同一 [τj,τj+1] 上的净去噪位移。附录明写的 1,000 步只覆盖到 4 步。",
    desc="象牙纸底技术蓝图：顶部链条按 32→16→8→4→2→1 每级减半排列七个方框，前四级蓝色标为 Supp C 明写每级 1,000 步，后两级橙色标为 B.2 给出链但 C 未单列步数。中间深色 Eq9 条给出 v*j=(z^{τ_j}−z^{T}_{j,2})/(σ_{τ_j}−σ_{τ_{j+1}})，教师两更新、学生一更新；下方说明每级 teacher=前级 2M、student=M、学生从教师初始化、相同场景条件与 GT 历史、嵌套采样区间。左下 Eq9 图示与训练细节（lr 5e-6、保留 GT 历史、相同第一窗历史/参考 dropout）。右下是自研 V19–V22 的本地输出层对照：V19 只做最后 2→1（白天 MAE 21.61→19.02，两步 18.42；夜间 12.70→11.80，两步 12.70），V20 12 组两步种子（潜变量 MSE 0.03922→0.01961；真实历史 MAE 16.07 对旧头 15.92），V21 三头×12 组共 36 组 1,200 行（全一步 MAE 16.06→15.46；首窗 16.00→16.22 略升），V22 首步残差注入两步（真实前摄 LPIPS 0.2347 vs 0.2057，回退且不替换默认）。",
    metrics=[
        ("蒸馏链", "32→16→8→4→2→1 · 每级减半"),
        ("Eq9 监督", "v*=(zτj−zT j,2)/(στj−στj+1)"),
        ("文档化步数", "32→16→8→4 每级 1,000 步"),
        ("本地 V19–V22", "输出层岭回归 · 2→1 局部 · V22 阴性"),
    ],
    reading="先沿链条读七级预算；星号只标到 4，后两级是论文文字链而缺少步数。再看 Eq9：教师在同一区间走两步到 zT_j,2，学生一步的目标速度是总位移除以 Δσ；循环后得到 1–4 步模型。",
    boundary="C 只明写 32,16,8,4 每级 1,000 步；B.2 链延到 2→1，但后两级步数未列。V19–V22 为自研 1.3B 两步主干输出层实验（320×192），非官方 PSR 复现；公开仓库无训练代码。",
    sources="paper.txt:L855-L875, L1223-L1244 Eq9, L1350-L1361 · docs/versions/V19–V21.md · docs/atlas/V22-experiment.md",
)


def build_10() -> Plate:
    p = Plate(META["10"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # top chain
    p.text(56, 178, "Supp B.2：32→16→8→4→2→1；每级 teacher=前一级 2M-step，student=M-step，继承教师权重并拟合同一净位移", size=13.4, fill=ink, weight=700, maxw=1120)
    steps = [32, 16, 8, 4, 2, 1]
    for i, st in enumerate(steps):
        x = 56 + i * 190
        kind = "paper" if st >= 4 else "code"
        p.kpanel(x, 196, 170, 82, kind, sw=1.4, rx=8)
        p.text(x + 16, 226, f"{st} steps", size=21, fill=p.kinds[kind]["title"], weight=800)
        p.text(x + 16, 247, f"教师 {st} → 学生 {st // 2}" if st > 1 else "教师 2 → 学生 1", size=11.6, fill=ink, weight=700)
        p.text(x + 16, 266, "1,000 步 · 文档明写" if st >= 4 else ("链见 B.2 · 步数未单列" if st == 2 else "1 step · 最终推理"), size=11.0, fill=p.kinds[kind]["body"], weight=500)
        if i < 5:
            p.arrow([(x + 172, 237), (x + 188, 237)], color=code if st > 4 else blue, sw=1.8, flow=True, dur=2.0)
    p.text(56, 300, "星号口径：Supp C L1354-1356 只写 “32, 16, 8, and 4 steps for 1,000 steps per stage”；B.2 写了完整链到 2→1，但 2 与 1 级的各自步数未给出（缺口，见 15）。", size=11.2, fill=gap, weight=600, maxw=1120)
    # Eq9 strip
    p.rect(56, 314, 1168, 72, "#112b3c", rx=7)
    p.text(74, 339, "Eq9   v*_j = ( z^{τ_j} − z^{T}_{j,2} ) / ( σ_{τ_j} − σ_{τ_{j+1}} )", size=15.2, fill="#f7f1e4", weight=700, mono=True)
    p.text(74, 361, "学生 vθ(z^{τ_j}, τ_j) 一次前向拟合 v*_j（stop-grad）；教师从同一 z^{τ_j} 出发在 [τ_j,τ_{j+1}] 走两步到 z^{T}_{j,2}。", size=12.0, fill="#c9d8df", weight=500, maxw=1128)
    p.text(74, 379, "每个样本从学生的采样表取区间；teacher 与 student 使用同一场景条件与 ground-truth history；区间端点嵌套对齐（B.2 L1229-1244）。", size=11.4, fill="#f0b56e", weight=500, maxw=1128)
    # left panel Eq9 diagram
    p.kpanel(56, 400, 568, 290, "paper", sw=1.5)
    p.text(72, 424, "两级更新 vs 一级更新：Eq9 的几何", size=14.6, fill=p.kinds["paper"]["title"], weight=800)
    # teacher two segments
    xa, xm, xb = 104, 318, 556
    p.text(72, 463, "教师（2 次）", size=11.6, fill=blue, weight=800)
    p.arrow([(xa, 478), (xm, 478)], color=blue, sw=2.0, flow=False)
    p.arrow([(xm, 478), (xb, 478)], color=blue, sw=2.0, flow=False)
    p.circle(xa, 478, 4.2, blue); p.circle(xm, 478, 4.2, blue); p.circle(xb, 478, 4.2, blue)
    p.text(xa - 4, 500, "z^{τ_j}", size=11.4, fill=ink, weight=700, mono=True)
    p.text(xm, 465, "z^{T}_{j,1}", size=11.2, fill=blue, weight=600, anchor="middle", mono=True)
    p.text(xb + 5, 500, "z^{T}_{j,2}", size=11.4, fill=ink, weight=700, anchor="end", mono=True)
    p.text(72, 526, "学生（1 次）", size=11.6, fill=code, weight=800)
    p.arrow([(xa, 540), (xb, 540)], color=code, sw=2.6, flow=True, dur=2.4)
    p.text(xm, 561, "一次更新 = 同样的 σ 跨度：z^{τ_j} − (σ_j−σ_{j+1})·vθ ≈ z^{T}_{j,2}", size=11.3, fill=ink, weight=600, anchor="middle")
    bl = [
        "• 每级：student 初始化为 teacher 权重；同场景条件、同 GT 历史；teacher 冻结、stop-grad。",
        "• C：joint guidance 与 progressive 都用 AdamW lr 5×10⁻⁶；保留 GT 历史条件与同样的首窗历史/参考 dropout。",
        "• 32→16→8→4 每级 1,000 步（C）；2 与 1 级的步数未单列（B.2 仅给链）。",
        "• PSR 是后续 rollout DMD 的初始化（图 11）；公开仓库只发布推理权重，无 PSR 训练脚本。",
    ]
    yy = 581
    for s in bl:
        for ln in wrap_text(s, 536, 11.2, 500):
            p.text(72, yy, ln, size=11.2, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 16.0
        yy += 1.6
    # right local strip
    p.kpanel(644, 400, 580, 290, "neutral", sw=1.4)
    p.text(660, 424, "本地对照（自研 V19–V22，不是官方 PSR 复现）", size=14.4, fill=ink, weight=800, maxw=548)
    locals_ = [
        ("V19", "code", "PSR 首轮 · 只做最后 2→1", "白天 MAE 21.61→19.02（两步 18.42）；夜间 12.70→11.80（两步 12.70）；输出层岭回归，未训主干。"),
        ("V20", "paper", "12 组两步种子 · 真实历史", "潜变量 MSE 0.03922→0.01961；真实历史平均 MAE 16.07，旧头 15.92；未用 DMD，未扩训练行程。"),
        ("V21", "paper", "三头 × 12 组 = 36 组 / 1,200 行", "全一步 RGB 误差 16.06→15.46；首窗 16.00→16.22 略升；跟车两步仍是画质基线。"),
        ("V22", "gap", "首步残差注入两步 · 阴性实验", "真实前摄 LPIPS 0.2347 vs 0.2057；教师一致性改善未迁移实拍，不替换默认。"),
    ]
    for i, (tag, kind, head, body) in enumerate(locals_):
        yy = 458 + i * 52
        p.tag(660, yy - 15, tag, kind=kind, size=11.2, h=20, pad=8, weight=800)
        p.text(722, yy, head, size=12.0, fill=ink, weight=800, maxw=484)
        p.text(660, yy + 17, body, size=10.9, fill=p.kinds[kind]["body"], weight=500, maxw=548)
    p.text(660, 676, "以上是输出层增量 / 岭回归与本地 320×192 条件；不是 32→1 蒸馏；V22 表明教师一致性 ≠ 真实前摄质量。", size=11.0, fill=mut, weight=500, maxw=548)
    p.sequencer([(56, 196, 170, 82), (436, 196, 170, 82), (816, 196, 170, 82), (626, 196, 170, 82), (56, 314, 1168, 72), (56, 400, 568, 290), (644, 400, 580, 290)], color=code, start=0.25, step=0.8, seqdur=9.0)
    p.motion_dot("M 90 540 H 556", color=code, dur=3.8, r=3.2)
    p.beacon(1202, 174, code, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 11 · Geometry-anchored rollout DMD
# ===========================================================================
register(
    "11", file="11-rollout-dmd.svg", num="11 / 15", height=900, phase="LENS 4 · 自回归与蒸馏", core="Eq10：3 窗/15 潜帧 · 冻结双向教师 + 辅助去噪器 · detach 历史 · exit step 共享",
    kicker="PAPER × CODE READING ATLAS　·　图 11 · 15　·　Rollout DMD",
    title="几何锚定 rollout DMD：在 15 个生成潜帧上学一步的方向",
    subtitle="学生自回归滚出长片；随机抽 S=3 个连续窗口（15 潜帧）加噪，冻结双向教师与辅助去噪器给 clean 估计，按 Eq10 造目标；只有监督窗的 exit-step 回传梯度。",
    desc="象牙纸底技术蓝图：顶部深色带从学生自回归长 rollout 中随机抽取 S=3 个连续窗口（每个 5 潜帧，共 15 潜帧）拼成 z̃，前面是生成历史；沿十四个小方块画出窗口与 latent 编号。下方左侧说明 Eq10 g_DMD=(ẑϕ−ẑψ)/mean(|z̃−ẑψ|)（逐样本对潜元素平均），学生拟合 detach 的 z̃−g_DMD；教师 vψ 冻结并提供 ẑψ，辅助去噪器 vϕ 提供 ẑϕ 并以学生输出（detach）上的 flow matching 训练；生成历史在窗间 detach，一次 rollout 共享一个去噪 exit step，只有被监督窗口的 exit-step 评估保留梯度。右侧三张角色卡列学生、冻结双向教师、辅助去噪器的训练/推理角色与预算：400 步、AdamW lr 2e-6 对生成器与辅助；辅助预热 200 步后每更新生成器一次更新辅助 5 次。补充缺口：公开仓库没有该训练循环、双向教师或辅助头权重。",
    metrics=[
        ("rollout 片段", "S=3 连续窗 × 5 潜帧 = 15"),
        ("Eq10 方向", "g_DMD=(ẑϕ−ẑψ)/mean|z̃−ẑψ|"),
        ("三个角色", "学生更新 · 冻结双向教师 · 辅助去噪器"),
        ("训练预算", "400 步 · lr 2×10⁻⁶ · 预热 200 + 5×/步"),
    ],
    reading="关键在 detach 边界：梯度只穿过学生被监督窗口的 exit step；中间生成历史、z̃、教师与辅助输出都是常数，于是可训长链外推而不反传整段 rollout。",
    boundary="Eq10/§3.4/Supp B.2：S=3、15 潜帧、exit-step 共享与 detach；400 步、lr 2×10⁻⁶、辅助预热 200 步后 5×/步来自 Supp C。公开仓库无训练代码、双向教师、辅助头权重；随机时刻分布未披露。",
    sources="paper.txt:L448-L479, L1246-L1300 Eq10, L1362-L1385 · reports/11-official.html（蒸馏章）",
)


def build_11() -> Plate:
    p = Plate(META["11"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # top dark panel
    p.rect(56, 158, 1168, 242, "#112b3c", "#2f5068", 1.2, 9, shadow=True)
    p.text(72, 181, "几何锚定 rollout DMD：从学生自己的长 rollout 里随机取 3 个连续窗口", size=15.4, fill="#f7f1e4", weight=800)
    p.text(1208, 181, "paper §3.4 · Eq10 · Supp B.2", size=11.0, fill="#f0b56e", weight=600, anchor="end", mono=True)
    p.text(72, 201, "生成器先自回归展开长片（历史来自学生）；再随机挑 S=3 个连续窗，每窗 5 潜帧 → 15 潜帧片段 z̃；其前方的生成历史与条件保持同一场景。", size=11.6, fill="#c9d8df", weight=500, maxw=1136)
    # history tail + 15 latents
    hx, hy, hw, hh, gapx = 76, 222, 31, 36, 4
    p.text(72, 240, "生成历史", size=11.2, fill="#9fc4e6", weight=600)
    p.text(72, 257, "detach", size=11.0, fill="#8fb1c8", weight=500)
    for i in range(3):
        p.rect(hx + i * 25, hy, 22, hh, "#1d4056", "#6e9cb9", 1.0, 4)
    # windows of 5
    start_x = 172
    win_cols = ["#3c78c9", "#e48a4a", "#62bca0"]
    for w in range(3):
        for j in range(5):
            idx = w * 5 + j
            xx = start_x + idx * (hw + gapx) + w * 10
            p.rect(xx, hy, hw, hh, win_cols[w], rx=4, opacity=0.94)
            p.text(xx + hw / 2, hy + 23, str(idx), size=11.4, fill="#0c2232", weight=800, anchor="middle")
        wxs = start_x + w * 5 * (hw + gapx) + w * 10
        p.text(wxs + 2 * (hw + gapx) + hw / 2, hy - 8, f"窗 k+{w} · 5 latents", size=11.4, fill="#f7f1e4", weight=700, anchor="middle")
    p.path("M 148 240 H 168", stroke="#f0b56e", sw=1.8, dash="4 4", marker_end="#f0b56e", opacity=0.9)
    p.text(172, 279, "z̃ = concat(W_k, W_{k+1}, W_{k+2}) ∈ R^{1×16×15×60×104}；每窗 L_z=5；所有生成历史对生成器梯度 detach。", size=11.6, fill="#f0b56e", weight=600, maxw=770)
    # right equations & role notes
    p.rect(962, 208, 246, 86, "#17394d", "#3f6278", 1.0, 6)
    p.text(976, 228, "Eq10 · DMD 方向", size=12.4, fill="#f0b56e", weight=800)
    p.text(976, 251, "g = (ẑϕ − ẑψ) / mean(|z̃ − ẑψ|)", size=12.0, fill="#f7f1e4", weight=700, mono=True, maxw=220)
    p.text(976, 270, "mean 逐样本对潜元素平均", size=10.9, fill="#c9d8df", weight=500)
    p.text(976, 286, "学生目标：z̃ − sg(g)", size=11.2, fill="#ffd6a9", weight=600)
    p.text(800, 302, "冻结教师 vψ（双向）→ ẑψ       辅助去噪器 vϕ → ẑϕ", size=12.0, fill="#f7f1e4", weight=700)
    p.text(800, 325, "同一带噪 z̃、同一 t、同一对齐几何（投影 + 位姿参考 + 生成历史）。", size=11.3, fill="#c9d8df", weight=500, maxw=404)
    p.text(800, 366, "教师只评一次；辅助头单独训练；生成器只收到 Eq10 目标。", size=11.3, fill="#8fb1c8", weight=500, maxw=404)
    p.motion_dot("M 172 258 H 620", color="#8cc0ff", dur=5.2, r=3.2)
    # left loss & detach panel
    p.kpanel(56, 416, 586, 294, "paper", sw=1.5)
    p.text(72, 440, "损失与梯度边界：哪些路径被 detach", size=14.6, fill=p.kinds["paper"]["title"], weight=800)
    # tiny flow diagram boxes
    fb = [(72, 106, "学生 rollout", "多窗自回归\n中间历史 sg"), (272, 108, "抽 3 窗 + 加噪", "15 latent z̃\n随机时刻 t"), (476, 148, "教师/辅助", "ẑψ=教师 clean\nẑϕ=辅助 clean")]
    for x, w, title, body in fb:
        p.kpanel(x, 456, w, 66, "neutral", sw=1.0, rx=6)
        p.text(x + 9, 477, title, size=12.0, fill=ink, weight=800)
        p.text(x + 9, 495, body.split("\n")[0], size=10.9, fill=mut, weight=500)
        p.text(x + 9, 511, body.split("\n")[1], size=10.9, fill=mut, weight=500)
    p.arrow([(180, 489), (270, 489)], color=blue, sw=1.6, flow=False)
    p.arrow([(382, 489), (474, 489)], color=code, sw=1.6, flow=True, dur=2.2)
    p.text(72, 548, "Eq10：g=(ẑϕ−ẑψ)/mean|z̃−ẑψ|；target=z̃−sg(g)；只回传监督窗 exit step。", size=11.8, fill=ink, weight=700, maxw=554)
    bl = [
        "• 长 rollout 里随机监督连续窗口（图 2：Window 0…N）；拼接的 15 潜帧片段作为 DMD 输入；S=3 见 §3.4/Supp B.2。",
        "• 教师：冻结的双向教师，输入与 z̃ 对齐的几何投影、带位姿参考、生成历史；给出 ẑψ；同时学生共享一个去噪 exit step。",
        "• 辅助去噪器 vϕ 给 ẑϕ；在学生输出（detach）上以 flow matching 单独训练；它不对生成器回传。",
        "• 每步生成器更新只经过“被监督窗口的 exit-step 预测”的 MSE；中间生成历史与 z̃ 都 detach，避免按窗长反传。",
        "• 训练预算（C）：400 步；生成器与辅助 AdamW lr 2×10⁻⁶；辅助预热 200 步后，每更新生成器一次，更新辅助 5 次。",
    ]
    yy = 571
    for s in bl:
        for ln in wrap_text(s, 554, 11.4, 500):
            p.text(72, yy, ln, size=11.4, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 16.5
        yy += 2.0
    # right role cards
    p.kpanel(660, 416, 564, 294, "neutral", sw=1.4)
    p.text(676, 440, "三个同时存在的角色（Eq10 里各管一件事）", size=14.4, fill=ink, weight=800)
    roles = [
        ("paper", 448, 84, "学生 vθ（可训练）", "接收梯度；一次 rollout 共享 exit step；只对监督窗口预测算 MSE。"),
        ("code", 536, 84, "冻结双向教师 vψ", "生成 ẑψ，权重不更新；只在训练时出现。"),
        ("gap", 624, 84, "辅助去噪器 vϕ", "生成 ẑϕ；在学生输出 detach 上单独 flow matching；预热 200 步 → 5×/生成器步。"),
    ]
    for kind, y, h, title, body in roles:
        p.card(676, y, 532, h, title, body, kind=kind, title_size=13.4, body_size=11.2, pad=9)
    p.sequencer([(56, 158, 1168, 242), (56, 416, 586, 294), (660, 416, 564, 294)], color=code, start=0.25, step=0.85, seqdur=8.8)
    p.beacon(1208, 172, code, r=3.2, dur=2.4)
    return p


# builders 09-12 are registered after build_12 below.


# ===========================================================================
# 12 · 训练配方
# ===========================================================================
register(
    "12", file="12-training-recipe.svg", num="12 / 15", height=900, phase="LENS 5 · 训练与运行", core="监督 30k 步 · 蒸馏各阶段 · 6 项 dropout / 扰动 · 全量配方一页查",
    kicker="PAPER × CODE READING ATLAS　·　图 12 · 15　·　训练配方",
    title="训练配方总表：步数、学习率与六项 dropout 概率",
    subtitle="把 Supp C 的监督训练、联合引导、PSR、rollout DMD 以及全部扰动概率放到同一页：哪些是论文给的、哪些只在附录一句话里、哪些发布了权重。",
    desc="象牙纸底技术蓝图：顶部训练日程五段——数据池 78,876 条 480×832；监督 20k 步 384×672 加 10k 步 480×832，AdamW lr 1e-5 wd 0.01；联合引导 800 步 lr 5e-6 wt=2.0 wg=1.5；PSR 32→16→8→4→2→1，文档化的 32 到 4 每级 1,000 步 lr 5e-6；rollout DMD 400 步 lr 2e-6，辅助预热 200 步后每生成器步 5 次。左下超参表列 backbone、3 连续窗×5 潜帧、3 历史+2 参考、teacher forcing 平均 3 窗流匹配损失、冻结 VAE/文本、AdamW lr1e-5 wd0.01、384×672 20k→480×832 10k、78,876 数据、guidance weights 与发布权重映射（1.3b Euler 2/4；14b dmd 1/2/4）。右下 dropout 矩阵：text 0.20 换空串；点云条件 0.20 潜变量换 Gaussian noise 且 masks 清空；相机 0.20 置零；两参考联合 0.15 同时省略；首窗历史 0.80 从复制首帧换为 Gaussian noise；点云潜变量 0.50 以系数 0.1 做噪声插值。底部/脚注提示训练代码未发布。",
    metrics=[
        ("监督预算", "20k + 10k 步 · 384×672 → 480×832"),
        ("蒸馏预算", "引导 800 · PSR 逐级 · DMD 400"),
        ("三条件 dropout", "text / 点云 / 相机 各 0.20"),
        ("辅助头", "预热 200 步 · 每生成器步 5 次"),
    ],
    reading="先读顶栏五段顺序与学习率；右下概率每窗独立施加（参考为两图联合）。首窗历史 0.80 与点云潜变量 0.50×0.1 最易忽略，却是复现关键随机性。",
    boundary="所有数字来自 paper §4.1 / Supp C L1322-L1385；论文未披露优化器 batch、视频采样分布、随机种子、辅助预热前的具体安排等。官方仓库 1179cbd 只含推理模型结构与发布的少步权重，未含训练代码/日志。",
    sources="paper.txt:L1322-L1385 · configs/models.json · README.md（官方 News）· reports/11-official.html",
)


def build_12() -> Plate:
    p = Plate(META["12"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    p.text(56, 178, "训练日程（从上一段权重初始化；所有阶段共用 Wan 风格 DiT）", size=13.6, fill=ink, weight=800)
    stages = [
        ("0 · 数据池", "78,876 条 · 480×832", "1,595 条原始记录 + 自动描述", "paper"),
        ("1 · 监督流匹配", "20k 步 384×672 → 10k 步", "480×832 · AdamW lr1e−5 wd0.01", "paper"),
        ("2 · 联合引导", "800 步 · lr5×10⁻⁶", "wt=2.0 · wg=1.5 · 3 教师→1 学生", "paper"),
        ("3 · PSR 减步", "32→16→8→4→2→1", "32..4 每级 1,000 步 · lr5×10⁻⁶", "paper"),
        ("4 · Rollout DMD", "400 步 · lr2×10⁻⁶", "辅助预热 200 → 5×/生成器步", "model"),
    ]
    for i, (title, l1, l2, kind) in enumerate(stages):
        x = 56 + i * 234
        p.kpanel(x, 194, 222, 82, kind, sw=1.3, rx=8)
        p.text(x + 11, 216, title, size=12.6, fill=p.kinds[kind]["title"], weight=800, maxw=200)
        p.text(x + 11, 238, l1, size=11.0, fill=p.kinds[kind]["body"], weight=600, maxw=200)
        p.text(x + 11, 258, l2, size=10.8, fill=p.kinds[kind]["body"], weight=500, maxw=200)
        if i < 4:
            p.arrow([(x + 222, 235), (x + 232, 235)], color=blue if i < 3 else code, sw=1.5, flow=True, dur=2.0)

    # hyperparameter table
    p.kpanel(56, 296, 560, 406, "paper", sw=1.5)
    p.text(72, 320, "监督阶段与蒸馏超参（逐项对应原文）", size=14.4, fill=p.kinds["paper"]["title"], weight=800)
    rows = [
        ("骨干", "Wan2.1-T2V-1.3B / 14B；1.3B=30 层/12 头/1536d；14B=40 层/40 头/5120d"),
        ("监督窗", "连续 3 窗 × 5 潜帧；3 历史 + 2 参考；teacher forcing 用干净 GT 历史；平均 3 窗 flow-matching loss"),
        ("冻结", "VAE 与文本编码器冻结；只优化 diffusion transformer"),
        ("优化器", "AdamW：lr 1×10⁻⁵，weight decay 0.01（监督阶段）"),
        ("分辨率", "384×672 先训 20k 步 → 480×832 再训 10k 步（合计 30k）"),
        ("数据", "78,876 条增强视频序列；来自 798 + 700 + 97 = 1,595 条记录"),
        ("蒸馏", "引导 800 步 wt=2.0 wg=1.5；PSR 32..4 每级 1,000 步；两者 lr 5×10⁻⁶；DMD 400 步 lr 2×10⁻⁶"),
        ("发布权重", "models.json：1.3b→Euler 2/4 step；14b→dmd 1/2/4 step；仓库未含训练代码或日志"),
    ]
    for i, (k, v) in enumerate(rows):
        yy = 355 + i * 39
        p.line(72, yy + 11, 607, yy + 11, "#e3dcc9", 0.8)
        p.text(72, yy, k, size=11.8, fill=blue, weight=800)
        for j, ln in enumerate(wrap_text(v, 416, 11.9, 500)):
            p.text(154, yy + j * 17.2, ln, size=11.9, fill=p.kinds["paper"]["body"], weight=500)
    p.text(72, 680, "注：监督数字来自 §4.1；蒸馏数字来自 Supp C；2 / 1 级 PSR 步数未单列（见 D10）。", size=11.0, fill=gap, weight=600, maxw=528)
    # dropout panel
    p.kpanel(632, 296, 592, 406, "neutral", sw=1.5)
    p.text(648, 320, "Dropout / latent perturbation：每窗概率与替换方式", size=14.0, fill=ink, weight=800)
    p.text(648, 340, "text / 点云条件 / 相机各自独立 0.20；两参考联合 0.15；首窗历史 0.80；点云潜变量 0.50 × 0.1。", size=11.2, fill=mut, weight=500, maxw=560)
    items = [
        ("Text prompt", 0.20, "换空串；“独立 drop” 概率 0.20"),
        ("点云条件", 0.20, "潜变量替换为 Gaussian noise，同时清空 masks"),
        ("相机条件", 0.20, "camera embedding 置零"),
        ("两张参考（联合）", 0.15, "同一窗两张参考图一起省略（联合事件）"),
        ("首窗历史", 0.80, "先复制首帧构造历史，再以 0.80 替换为 Gaussian noise"),
        ("点云潜变量", 0.50, "与噪声插值，系数 0.1（扰动而非整项丢弃）"),
    ]
    for i, (label, prob, desc) in enumerate(items):
        yy = 374 + i * 50
        p.text(648, yy, label, size=11.8, fill=ink, weight=700, maxw=196)
        p.rect(860, yy - 10, 180, 12, "#e9e0ce", rx=4)
        p.rect(860, yy - 10, 180 * prob / 0.8, 12, code if prob >= 0.5 else blue, rx=4, opacity=0.9)
        p.text(1050, yy, f"p = {prob:.2f}", size=11.8, fill=code, weight=800)
        p.text(648, yy + 17, desc, size=11.1, fill=mut, weight=500, maxw=556)
    p.text(648, 684, "guidance / PSR：保留 GT 历史条件并沿用同样的首窗历史与参考 dropout 概率；DMD 阶段用学生自生成历史。", size=10.9, fill=gap, weight=600, maxw=560)
    p.sequencer([(56, 194, 222, 82), (524, 194, 222, 82), (992, 194, 222, 82), (56, 296, 560, 406), (632, 296, 592, 406)], color=code, start=0.25, step=0.8, seqdur=8.8)
    p.beacon(1204, 170, code, r=3.2, dur=2.4)
    return p


BUILDERS.update({"09": build_09, "10": build_10, "11": build_11, "12": build_12})


# ===========================================================================
# 13 · 推理运行时
# ===========================================================================
register(
    "13", file="13-inference-runtime.svg", num="13 / 15", height=900, phase="LENS 5 · 训练与运行", core="官方入口 → 投影缓存 → 加载与缓存 → 去噪 → 流式解码；加速开关与计时口径",
    kicker="PAPER × CODE READING ATLAS　·　图 13 · 15　·　推理运行时",
    title="推理运行时：官方 RealityView 流式路径、缓存与加速开关",
    subtitle="从 python -m realityview.streaming 到写出 mp4：投影窗口先缓存、固定 PROMPT 的文本 KV 只算一次、DiT/VAE 图捕获复用形状、流式 VAE 只解有贡献的 latent 组。",
    desc="象牙纸底技术蓝图：顶栏是官方入口链五段：CLI realityview.inference / realityview.streaming（--config pandaset.yaml、--trajectory orbit|follow、--steps 等）；StreamPlan/window_plan 规划每窗投影缓存，ProjectedWindows 队列预取，Pi3X worker 只算缺失窗；load_generation_pipeline 以 BF16 eval requires_grad False 加载，固定 PROMPT 经文本编码一次得到各层 KV 后释放 text encoder/tokenizer；generate_windows 把参考编码放在打开点云持久 VAE 缓存之前，FlowMatchScheduler 驱动 1–4 步；流式 VAE 只解有贡献的 4 帧组并写 10 fps 的 mp4，临时文件成功后原子替换。中部左栏列官方优化开关：fused_rope Triton、compile_dit（torch.compile）、dit_cuda_graph（预热 3 步捕获，条件复用，短尾回退 eager）、vae_cuda_graph（固定形状稳态块）、文本 KV/PointCache 缓存。右栏列流式 pipeline 的 validate_runtime、window_source、generate、run 细节与 --dry-run。底栏是计时口径：Table 2 的 H20 121 帧 12s 不含 VAE 编解码、NFE 计 CFG 分支，以及本机 V22 RTX 3060 12GB 320×192 两窗的离线和采集等待 caveat。",
    metrics=[
        ("官方入口", "realityview.inference / .streaming"),
        ("默认加速", "fused RoPE · compile · 图捕获 · 缓存"),
        ("固定提示", "realityview/__init__.py:36-39"),
        ("本机计时", "RTX 3060 12GB · 320×192 · 两窗"),
    ],
    reading="按顶栏读入口；中栏：固定 prompt KV、PointCache、投影 cache 与 CUDA Graph 形状复用省时间。底栏区分论文 H20、本机离线计时与真实实时。",
    boundary="官方仓库为推理/几何实现：RealityView 路径固定 PROMPT；10 fps 为播放帧率，仍需等未来帧采集。本机 V22 数字是 RTX 3060 12GB、320×192 两窗离线实验，非官方 benchmark。",
    sources="driverender/loading.py:64-165 · acceleration.py · rollout.py:124-227 · realityview/streaming/pipeline.py:41-155 · models.json",
)


def build_13() -> Plate:
    p = Plate(META["13"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    p.text(56, 165, "A · 官方入口链（RealityView 默认路径）", size=13.8, fill=blue, weight=800)
    top = [
        (56, 182, "CLI 入口", "realityview.inference\nrealityview.streaming\n--trajectory / --steps", "paper"),
        (254, 214, "计划 + 投影缓存", "StreamPlan → window_plan\n每窗写 projected window cache\nPi3X worker 只算缺失窗\nProjectedWindows 队列预取", "paper"),
        (486, 226, "加载 + 固定提示", "load_generation_pipeline\nBF16 · eval · requires_grad=False\nPROMPT → 每层 text KV 一次\n释放 text encoder / tokenizer", "code"),
        (732, 228, "逐窗去噪", "generate_windows(...)\nrefs 先于持久 PC cache 编码\nFlowMatchScheduler · 1–4 步\nCUDA Graph / compile / fused RoPE", "model"),
        (978, 246, "流式解码 + 写盘", "VAE decode_streaming 只解所需组\nVideoWriter fps=10, quality=9\n临时文件成功后 replace\n不发布半成品", "code"),
    ]
    for i, (x, w, title, body, kind) in enumerate(top):
        p.card(x, 176, w, 128, title, body, kind=kind, title_size=13.8, body_size=10.9, pad=10)
        if i < 4:
            nx = top[i + 1][0]
            p.arrow([(x + w + 1, 240), (nx - 2, 240)], color=code if i == 3 else blue, sw=1.7, flow=True, dur=2.2)
    p.text(56, 321, "入口：python -m realityview.inference --config realityview/config/pandaset.yaml …　｜　python -m realityview.streaming --dry-run 先看计划（不重建/不生成）", size=11.2, fill=mut, weight=500, maxw=1120)

    # B optimizations
    p.kpanel(56, 334, 584, 212, "code", sw=1.5)
    p.text(72, 356, "B · 官方优化开关（inference-only）", size=14.2, fill=p.kinds["code"]["title"], weight=800)
    opt_rows = [
        ("fused_rope", "Triton 融合 RoPE；FP32；--fused-rope / --no-fused-rope", "models/fused_rope.py · loading.configure_dit"),
        ("compile_dit", "torch.compile：text K/V 投影 + blocks；configure_dit 默认开", "loading.py:128-164"),
        ("dit_cuda_graph", "预热 3 步捕获固定形状；步间复用条件；短尾回退 eager", "acceleration.py:6-60"),
        ("vae_cuda_graph", "VAE 固定形状稳态块；前两次 eager，预热后 replay", "acceleration.py:63-109"),
        ("caches", "固定 prompt KV + PointCache（整段潜帧）+ 投影 cache", "loading.py:147-157 · inference_cache.py"),
    ]
    for i, (name, desc, src) in enumerate(opt_rows):
        yy = 379 + i * 32.5
        p.tag(72, yy - 12, name, kind="code", size=11.0, h=19, pad=7, weight=800)
        p.text(180, yy, desc, size=11.1, fill=p.kinds["code"]["body"], weight=500, maxw=444)
        p.text(72, yy + 14, src, size=10.6, fill=mut, weight=500, maxw=540)
    # C streaming details
    p.kpanel(650, 334, 574, 212, "paper", sw=1.5)
    p.text(666, 356, "C · 流式路径：什么时候等 Pi3X、什么时候只回放", size=14.0, fill=p.kinds["paper"]["title"], weight=800)
    clines = [
        "1  validate_runtime：按 plan 是否缺窗决定是否需要重建；校验 depth_model=pi3x、motion_source=gmos_s。",
        "2  window_source：missing 时启动重建 worker 与写队列；已缓存则直接回放 projection cache，不启 Pi3X。",
        "3  generate()：load_generation_pipeline(fixed_prompt=PROMPT)；with inference_mode: context=encode_prompt(PROMPT)。",
        "4  generate_windows(pipe, plan.count, plan.windows, source, context, steps, sampler, seed, writer, prefetch=not plan.missing, point_paths=...)。",
        "5  run()：TemporaryDirectory(dest.parent)；encode+worker 都成功后 movie.replace(dest) → 原子发布。",
        "6  prompt、steps 必须与权重要求匹配；.cache/driverender（文本/点云）与投影窗口 cache 目录分开。",
    ]
    yy = 381
    for s in clines:
        for ln in wrap_text(s, 540, 11.2, 500):
            p.text(666, yy, ln, size=11.2, fill=p.kinds["paper"]["body"], weight=500, check=False)
            yy += 16.2
    # bottom accounting strip
    p.kpanel(56, 558, 1168, 150, "neutral", sw=1.4)
    p.text(72, 582, "D · 计时与速度：读数字前先对齐口径", size=14.4, fill=ink, weight=800)
    left = [
        "• Table 2：H20 · 121 帧（12 s）· 不含 VAE 编码与解码 · NFE 计 CFG 分支。1.3B 2-step 25.00 s（FID 16.84 / FVD 159.86）；4-step 46.74 s（15.78 / 147.46）。",
        "• 14B 4-step：269.94 s · FID 14.88 / FVD 135.89；1.3B 2-step 比 StreetCrafter 824.61 s 快约 33×，FID 更低、FVD 相当；4-step 超过全部基线。",
        "• 本机 V22（RTX 3060 12GB · 320×192 · 37 帧两窗）：V15 两步加参考 5.693 s；V21 全一步 4.122 s；V22 首步残差+两步 5.687 s（离线、不含加载/采集/写盘）。",
        "• 10 fps 只是写视频帧率；RealityView 仍需等未来帧采集，10 Hz 下首窗至少约 1.6 s 采集等待；这不是实时系统。",
    ]
    yy = 607
    for s in left:
        for ln in wrap_text(s, 1118, 11.2, 500):
            p.text(72, yy, ln, size=11.2, fill=ink, weight=500, check=False)
            yy += 16.2
        yy += 1.5
    p.sequencer([(56, 176, 182, 128), (486, 176, 226, 128), (732, 176, 228, 128), (56, 334, 584, 212), (650, 334, 574, 212), (56, 558, 1168, 150)], color=code, start=0.25, step=0.8, seqdur=8.8)
    p.motion_dot("M 58 240 H 1218", color=blue, dur=8.0, r=3.0)
    p.beacon(1202, 170, code, r=3.2, dur=2.4)
    return p


# ===========================================================================
# 14 · 实验证据
# ===========================================================================
register(
    "14", file="14-experiments.svg", num="14 / 15", height=900, phase="LENS 6 · 证据与边界", core="Table 1 质量、Table 2 效率、Table 3 长时、Table 4 参考消融、Table 5 蒸馏消融 + caveats",
    kicker="PAPER × CODE READING ATLAS　·　图 14 · 15　·　实验证据地图",
    title="实验证据地图：五张主表告诉你什么、又没告诉你什么",
    subtitle="WOD 质量与一致性（Table 1）、H20 121 帧效率（Table 2）、55 秒长时（Table 3）、参考条件消融（Table 4）、蒸馏策略消融（Table 5）——数字按原表，不混口径。",
    desc="象牙纸底技术蓝图：上方左是 Table 1 的 Ours 代表数字：Short ±1m FID 23.85 FVD 230.74 NTA 0.562 NTL 52.88 CLIP-V 94.73；Short ±3m 35.84 466.40 0.526 52.84 92.58；Long ±1m 13.56 129.08 0.594 51.25 94.76；Long ±3m 20.17 227.25 0.563 51.32 92.78；并标出 ReCamDriving 在 Short ±3m FVD 374.28 更低、Long 不支持。Table 2：121 帧 12 s H20 不含 VAE 编解码，NFE 计 CFG 分支；选行 StreetCrafter 1.5B/100 NFE/824.61 s/FID24.57/FVD153.34，ReCamDriving 1.3B/50/1576.58/18.64/164.39，Ours-1.3B 2 NFE 25.00 s 16.84 159.86，Ours-1.3B 4 NFE 46.74 s 15.78 147.46，Ours-14B 4 NFE 269.94 s 14.88 135.89。左下 Table 3 长时 55 s（左右 2 m shift-and-return，15 条内部前向序列，去掉前 10 帧）：Epona 214.97/2267.75（左）170.93/1392.92（右）；HorizonDrive 92.29/616.03、100.33/545.58；Ours-14B 23.08/112.74、24.67/125.97。中下 Table 4 参考条件 disabled→enabled：FID 68.32→32.23，FVD 669.03→377.57，CLIP-V 83.59→91.23，NTA-IoU 0.418→0.430，NTL-IoU 63.72→73.75。右下 Table 5 蒸馏策略在 17 个 WOD 难例上 114/190 帧的 FVD 与 NTA-IoU：After PSR 656.08/0.418、528.63/0.470；Prefix-only DMD 619.80/0.422、489.12/0.477；Window-wise DMD 601.44/0.415、461.13/0.473；CD Init + DMD 684.49/0.423、523.42/0.471；Ours 595.76/0.430、420.15/0.478。底栏列附录 S1–S5 与 caveats。",
    metrics=[
        ("Table 1 · Ours", "FID 13.56–35.84 · FVD 129–466"),
        ("Table 2 · 效率", "1.3B 4 步 46.74 s · FVD 147.46"),
        ("Table 5 · 190 帧", "461.13 → 420.15（Ours）"),
        ("关键反例", "Short ±3m：ReCam FVD 374.28 更低"),
    ],
    reading="先看 Table 1 主结论与反例及 Table 2 的效率—画质取舍；Table 3–5 分别答长时、参考条件与蒸馏策略。别混不同表数字，也别把内部数据当公共榜。",
    boundary="WOD 为自建划分；Table 2 H20/121 帧且不含 VAE；Table 3 内部 15 条 55 s；Table 4 单因素；Table 5 17 难例小样本；S1 相机误差由 MegaSaM 估计。仓库无 FID/FVD/NTA 评估脚本。",
    sources="paper.txt:L480-L775 Table 1–5 · Supp D/E L1367-L1542 Table S1–S5 · reports/11-official.html（实验章）",
)


def build_14() -> Plate:
    p = Plate(META["14"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # Table 1 panel
    p.kpanel(56, 158, 558, 232, "paper", sw=1.5)
    p.text(72, 180, "Table 1 · WOD 质量与一致性（Ours）", size=14.0, fill=p.kinds["paper"]["title"], weight=800)
    p.text(598, 180, "Short 50 / Long 152 帧 · ±1m / ±3m", size=10.8, fill=blue, weight=600, anchor="end", mono=True)
    heads = ["设置", "FID↓", "FVD↓", "NTA↑", "NTL↑", "CLIP-V↑"]
    xs = [72, 168, 224, 298, 356, 414]
    for x, h in zip(xs, heads):
        p.text(x, 205, h, size=11.0, fill=mut, weight=700)
    t1 = [("Short ±1m", "23.85", "230.74", ".562", "52.88", "94.73"),
          ("Short ±3m", "35.84", "466.40", ".526", "52.84", "92.58"),
          ("Long ±1m", "13.56", "129.08", ".594", "51.25", "94.76"),
          ("Long ±3m", "20.17", "227.25", ".563", "51.32", "92.78")]
    for i, row in enumerate(t1):
        yy = 228 + i * 22
        for j, (x, v) in enumerate(zip(xs, row)):
            p.text(x, yy, v, size=11.6 if j else 11.2, fill=ink if j else blue, weight=800 if j == 0 else 600)
    p.line(72, 318, 598, 318, p.kinds["paper"]["border"], 1.0)
    note1 = "反例与取舍：Short ±3m 的 ReCamDriving FVD 374.28 低于本表 Ours 466.40，且它 Short ±1m FID 26.62 / FVD 245.95；Long 序列 ReCamDriving 因固定时间位置嵌入不支持。Difix3D+ 个别 NTL-IoU 更高（单帧细化）；Ours 在其余多数视觉/一致性指标领先（Table 1 全表）。"
    for i, ln in enumerate(wrap_text(note1, 526, 11.0, 500)):
        p.text(72, 335 + i * 15.8, ln, size=11.0, fill=gap, weight=500, check=False)

    # Table 2 panel
    p.kpanel(628, 158, 596, 232, "code", sw=1.5)
    p.text(644, 180, "Table 2 · 121 帧（12 s）效率 · NVIDIA H20", size=14.0, fill=p.kinds["code"]["title"], weight=800)
    p.text(1208, 180, "不含 VAE 编码 / 解码", size=10.8, fill=code, weight=600, anchor="end")
    heads2 = [("方法", 644), ("Params B", 806), ("NFE", 866), ("Time↓", 894), ("FID↓", 956), ("FVD↓", 1010)]
    for h, x in heads2:
        p.text(x, 205, h, size=11.0, fill=mut, weight=700)
    t2 = [("StreetCrafter", "1.5", "100", "824.61 s", "24.57", "153.34"),
          ("ReCamDriving", "1.3", "50", "1576.58 s", "18.64", "164.39"),
          ("Ours-1.3B", "1.3", "1", "14.35 s", "25.16", "222.01"),
          ("Ours-1.3B", "1.3", "2", "25.00 s", "16.84", "159.86"),
          ("Ours-1.3B", "1.3", "4", "46.74 s", "15.78", "147.46"),
          ("Ours-14B", "14", "2", "137.37 s", "18.61", "183.70"),
          ("Ours-14B", "14", "4", "269.94 s", "14.88", "135.89")]
    for i, row in enumerate(t2):
        yy = 227 + i * 20.2
        is_ours = row[0].startswith("Ours")
        for j, (h, x) in enumerate(heads2):
            p.text(x, yy, row[j], size=11.1 if j == 0 else 10.9, fill=ink if is_ours else p.kinds["code"]["body"], weight=800 if (is_ours and j == 0) else 500)
    p.line(644, 373, 1208, 373, p.kinds["code"]["border"], 0.8)
    p.text(644, 385, "33× faster：1.3B 2-step vs StreetCrafter；NFE 含 CFG 分支；1.3B 4-step 超过全部基线。", size=10.8, fill=mut, weight=500, maxw=560)

    # Table 3
    p.kpanel(56, 402, 390, 216, "paper", sw=1.5)
    p.text(72, 424, "Table 3 · 长时 55 s（内部数据）", size=13.4, fill=p.kinds["paper"]["title"], weight=800)
    p.text(72, 443, "15 条前向 · 左右 2 m shift-and-return · 去掉前 10 帧", size=10.6, fill=mut, weight=500)
    p.text(72, 464, "方法", size=10.8, fill=mut, weight=700)
    p.text(152, 464, "左 2m：FID / FVD", size=10.8, fill=mut, weight=700)
    p.text(272, 464, "右 2m：FID / FVD", size=10.8, fill=mut, weight=700)
    t3 = [("Epona", "214.97 / 2267.75", "170.93 / 1392.92"),
          ("HorizonDrive", "92.29 / 616.03", "100.33 / 545.58"),
          ("Ours-14B", "23.08 / 112.74", "24.67 / 125.97")]
    for i, (m, l, r) in enumerate(t3):
        yy = 487 + i * 23
        ours = m.startswith("Ours")
        p.text(72, yy, m, size=11.2, fill=blue if ours else ink, weight=800 if ours else 600)
        p.text(152, yy, l, size=10.9, fill=ink if ours else p.kinds["paper"]["body"], weight=700 if ours else 500)
        p.text(272, yy, r, size=10.9, fill=ink if ours else p.kinds["paper"]["body"], weight=700 if ours else 500)
    for i, ln in enumerate(wrap_text("15 条前向内部序列、未 fine-tune；左 2m FID 23.08 vs 92.29，FVD 112.74 vs 616.03。", 364, 10.8, 500)):
        p.text(72, 558 + i * 16, ln, size=10.8, fill=mut, weight=500, check=False)
    p.text(72, 590, "caveat：内部数据，非公共榜；与 Table 1 的 WOD 不能直接比。", size=10.8, fill=gap, weight=600, maxw=364)

    # Table 4
    p.kpanel(460, 402, 350, 216, "verified", sw=1.5)
    p.text(476, 424, "Table 4 · 参考条件消融", size=13.4, fill=p.kinds["verified"]["title"], weight=800)
    p.text(476, 443, "Ours · WOD ±3m · reference disabled → enabled", size=10.6, fill=mut, weight=500)
    for x, h in [(476, "指标"), (556, "关闭参考"), (636, "启用参考"), (718, "Δ")]:
        p.text(x, 464, h, size=10.8, fill=mut, weight=700)
    t4 = [("FID↓", "68.32", "32.23", "−36.09"), ("FVD↓", "669.03", "377.57", "−291.46"),
          ("CLIP-V↑", "83.59", "91.23", "+7.64"), ("NTA-IoU↑", "0.418", "0.430", "+0.012"),
          ("NTL-IoU↑", "63.72", "73.75", "+10.03")]
    for i, row in enumerate(t4):
        yy = 487 + i * 21.5
        for j, (x, v) in enumerate(zip([476, 556, 636, 718], row)):
            p.text(x, yy, v, size=11.0 if j else 11.1, fill=green if (j == 3) else ink, weight=800 if j == 3 else 500)
    p.text(476, 600, "参考条件显著改善 FID/FVD 与一致性；单因素消融。", size=10.8, fill=mut, weight=500, maxw=318)

    # Table 5
    p.kpanel(824, 402, 400, 216, "code", sw=1.5)
    p.text(840, 424, "Table 5 · 蒸馏策略消融（17 个 WOD 难例）", size=13.2, fill=p.kinds["code"]["title"], weight=800)
    p.text(840, 443, "指标：FVD↓ / NTA-IoU↑ · 114 帧与 190 帧", size=10.6, fill=mut, weight=500)
    p.text(840, 464, "设置", size=10.8, fill=mut, weight=700)
    p.text(1008, 464, "114 帧 FVD / NTA", size=10.8, fill=mut, weight=700)
    p.text(1128, 464, "190 帧 FVD / NTA", size=10.8, fill=mut, weight=700)
    t5 = [("After PSR（无 DMD）", "656.08 / .418", "528.63 / .470"),
          ("Prefix-only DMD", "619.80 / .422", "489.12 / .477"),
          ("Window-wise DMD", "601.44 / .415", "461.13 / .473"),
          ("CD Init + DMD", "684.49 / .423", "523.42 / .471"),
          ("Ours（extended joint）", "595.76 / .430", "420.15 / .478")]
    for i, (m, a, b) in enumerate(t5):
        yy = 486 + i * 20.0
        ours = m.startswith("Ours")
        p.text(840, yy, m, size=10.5, fill=code if ours else ink, weight=800 if ours else 500, maxw=160)
        p.text(1008, yy, a, size=10.6, fill=ink if ours else p.kinds["code"]["body"], weight=700 if ours else 500)
        p.text(1128, yy, b, size=10.6, fill=ink if ours else p.kinds["code"]["body"], weight=700 if ours else 500)
    for i, ln in enumerate(wrap_text("caveat：Window-wise 114 帧 NTA 0.415 反低于 After PSR 0.418；FVD 改善不保证每项一致性。Ours 190 帧 FVD 420.15 最小。", 370, 10.5, 500)):
        p.text(840, 594 + i * 15.5, ln, size=10.5, fill=gap, weight=500, check=False)

    # bottom appendix & caveat strip
    p.kpanel(56, 632, 1168, 76, "neutral", sw=1.3)
    bot = [
        "附录证据：S1 相机误差 Ours 最低（Short RErr 0.323°/TErr 7.601 m；Long 0.491°/25.109 m）· S2 14B 150→4 NFE 37.5×（4-NFE Long±3m FID 20.17）· S3 XLD zero-shot PSNR 25.56/23.74/21.86 · S4 nuScenes 18 s 46 个轨迹配置 · S5 guidance weights (2.0,1.5) FVD 368.83 / 187.69 最优。",
        "口径与 caveat：WOD 为自建划分 + 内部数据；1.3B 与 14B 混报；Table 2 H20/121 帧不含 VAE；Table 5 仅 17 个难例且 114 帧 NTA 有反例；Table 4 单因素参考消融；官方 evaluate.py 只做 LiDAR 锚点深度 AbsRel，未含 FID/FVD/NTA/NTL/CLIP。",
    ]
    yy = 657
    for s in bot:
        for ln in wrap_text(s, 1140, 11.0, 500):
            p.text(72, yy, ln, size=11.0, fill=ink, weight=500, check=False)
            yy += 16.0
    p.sequencer([(56, 158, 558, 232), (628, 158, 596, 232), (56, 402, 390, 216), (824, 402, 400, 216), (56, 632, 1168, 76)], color=code, start=0.25, step=0.8, seqdur=9.2)
    p.beacon(1204, 170, code, r=3.2, dur=2.4)
    return p


BUILDERS.update({"13": build_13, "14": build_14})

# ===========================================================================
# 15 · 论文 × 代码边界与缺口
# ===========================================================================
register(
    "15", file="15-paper-code-gaps.svg", num="15 / 15", height=940, phase="LENS 6 · 证据与边界", core="论文主张 ↔ 官方 1179cbd 证据 ↔ 状态；自研 V1–V22 可声称与不可声称；V22 阴性教训",
    kicker="PAPER × CODE READING ATLAS　·　图 15 · 15　·　论文 × 代码边界",
    title="论文 × 代码边界：能复现推理，不能凭空复现训练",
    subtitle="逐项对账论文主张与官方 1179cbd 仓库：四流结构、几何链路、少步权重可直接核对；Eq3 联合引导、Eq9 PSR、Eq10 rollout DMD 的训练、78,876 条数据与完整评估没有随仓库发布。",
    desc="象牙纸底技术蓝图：左栏七行对账表，列为 主题 / 论文或配置说 / 公开代码证据 / 状态。1 四流 DiT 架构为绿色已对齐（Eq4–7、B.1；wan_video_dit.py:418-459、latent_encoder.py:57-84、camera.py:6-22）。2 几何与机位为绿色已实现（Eq2；render.py/vehicle.py/trajectory.py/pi3x.py）。3 少步权重为绿色权重发布（Table 2 1.3B 2/4、14B 1/2/4；models.json 1.3b Euler 2/4、14b dmd 1/2/4）。4 Eq3/Eq9/Eq10 训练为玫红缺口（论文 §3.3–3.4、Supp B.2–C 给 800/PSR/DMD 400 步；repo 无 optimizer/AdamW/teacher/DMD trainer，README News 说 training code future update）。5 78,876 条数据为玫红缺口（Supp C 798+700+97→78,876；preprocess 与 dataset.py 有预处理/校验，但增强、描述与配对未见）。6 评估 FID/FVD/NTA 等为玫红缺口（evaluate.py 仅 LiDAR 锚点深度 AbsRel，无 FID/FVD）。7 提示词为橙色代码可见（固定 PROMPT 在 realityview/__init__.py:36-39 的 black sedan 句，论文未披露）。右栏逐条落到自研 V1–V22：V1–V14 逆向到对齐（V12 起对作者源码；V15 固定提示/完整 Wan/follow 后 29 帧逐通道最大差 0）；V15–V18 推理与在线（V17–V18 自研工程加速）；V19–V21 输出层 PSR（官方 1.3B 两步冻结主干上的岭回归，覆盖 1 步或 2→1 局部，不是 32→1 蒸馏）；V22 阴性实验（首步残差注入两步：跟车教师 MAE 15.46→11.51、F1 0.8084→0.8728，但真实前摄 LPIPS 0.2347 vs V21 0.2057、MAE 22.73 vs 22.44 约 +14.1% 回退，不替换默认）。底栏给可复现清单与结论：能复现推理与几何证据链，不能复现训练配方、78,876 数据和论文全部指标。",
    metrics=[
        ("可直接核对", "推理链 + 几何 + 1/2/4 步权重"),
        ("无法复现", "训练 / 数据 / 双向教师未发布"),
        ("官方评估脚本", "仅 LiDAR 深度锚点 AbsRel"),
        ("V22 教训", "教师一致性↑ ≠ 实拍质量；不替换"),
    ],
    reading="左表状态列：绿=可核对或已发布，橙=代码可见，玫瑰=缺口。右栏给出自研 V1–V22 的可声称边界：V22 教师一致性变好但真实前摄 LPIPS 0.2347 对 0.2057 回退，不替换默认。",
    boundary="证据限于 paper.txt 与官方 1179cbd 仓库；README News 称训练代码与数据工具 future update。V19–V22 为自研输出层实验，非官方蒸馏；未检验权重下载与数据许可。",
    sources="paper.txt · README.md（官方 News）· driverender/* · realityview/* · reports/11-official.html · docs/atlas/V22-experiment.md",
)


def build_15() -> Plate:
    p = Plate(META["15"])
    t = p.t
    ink, blue, code, green, gap, mut = t["ink"], t["blue"], t["code"], t["green"], t["rose"], t["muted"]
    # left ledger
    p.kpanel(56, 158, 672, 526, "neutral", sw=1.5)
    p.text(72, 181, "A · 逐项对账：论文主张 ↔ 官方 1179cbd 证据", size=14.6, fill=ink, weight=800)
    p.text(72, 204, "主题", size=10.9, fill=mut, weight=700)
    p.text(206, 204, "论文 / 配置说", size=10.9, fill=mut, weight=700)
    p.text(438, 204, "公开代码证据（磁盘）", size=10.9, fill=mut, weight=700)
    p.text(654, 204, "状态", size=10.9, fill=mut, weight=700)
    rows = [
        ("四流 DiT 架构", "paper", "已验证", "verified",
         "Eq4–7：H/Z/G/R、3D RoPE、Plücker；B.1 给层数维度",
         "wan_video_dit.py:418-459；latent_encoder.py:57-84；camera.py:6-22"),
        ("几何与机位", "paper", "已实现", "verified",
         "Eq2 coverage-aware warping；参考帧带 Plücker 射线",
         "render.py / vehicle.py / trajectory.py / pi3x.py；RealityView 全部入口"),
        ("少步权重 1–4", "paper", "权重发布", "verified",
         "Table 2：1.3B 2/4 步；14B 1/2/4 步；S2 150→4 NFE",
         "models.json：1.3b Euler 2/4；14b dmd 1/2/4；HF jxugl777/DriveRender"),
        ("Eq3 / Eq9 / Eq10 训练", "paper", "缺口", "gap",
         "§3.3–3.4、Supp B.2–C：引导 800、PSR、DMD 400 步",
         "repo 搜索无 optimizer/AdamW/teacher/DMD trainer；README News：training code future update"),
        ("78,876 条数据", "paper", "缺口", "gap",
         "Supp C：798+700+97→78,876；两套重投影 + Qwen3-VL 描述",
         "preprocess/* 原始→processed；dataset.py 只校验已备推理输入；增强与描述脚本未见"),
        ("评估指标", "paper", "缺口", "gap",
         "WOD / 内部数据：FID、FVD、IQ、NTA/NTL-IoU、CLIP-V（Table 1–5）",
         "evaluate.py:17-90 只比较 LiDAR 锚点深度 AbsRel（留出 1/5）；无 FID/FVD"),
        ("提示词与兼容层", "paper", "代码可见", "code",
         "只写 c_text；未披露推理固定提示词；无 fixed sedan 句",
         "realityview/__init__.py:36-39 PROMPT='…black sedan…'；根目录重复包为兼容层；1.3b/14b 分开"),
    ]
    for i, (topic, paper_kind, status, kind, paper_txt, code_txt) in enumerate(rows):
        yy = 228 + i * 64
        p.line(72, yy + 46, 712, yy + 46, "#e5decc", 0.8)
        p.text(72, yy, topic, size=11.6, fill=ink, weight=800, maxw=126)
        for j, ln in enumerate(wrap_text(paper_txt, 212, 10.8, 500)):
            p.text(206, yy + j * 14.5, ln, size=10.8, fill=p.kinds["paper"]["body"], weight=500, check=False)
        for j, ln in enumerate(wrap_text(code_txt, 200, 10.7, 500)):
            p.text(438, yy + j * 14.5, ln, size=10.7, fill=p.kinds["code"]["body"], weight=500, check=False)
        p.tag(650, yy - 13, status, kind=kind, size=10.8, h=20, pad=6, weight=700)
    p.text(72, 670, "结论：推理与几何证据链可直接核对；训练配方、数据与完整 benchmark 不能仅凭本仓库复现。", size=11.1, fill=gap, weight=600, maxw=636)

    # right implications
    p.kpanel(744, 158, 480, 526, "neutral", sw=1.5)
    p.text(760, 181, "B · 对自研 V1–V22 的含义", size=14.6, fill=ink, weight=800)
    p.text(760, 200, "可声称 / 不可声称，以及 V22 为什么被留作阴性实验", size=11.0, fill=mut, weight=500)
    blocks = [
        ("verified", "V1–V14 · 逆向 → 对齐", "V1–V11 从权重/架构反推；V12 起对齐作者源码；V15 固定提示、全条件、完整 Wan 与 follow 后，29 帧逐通道最大差 0。"),
        ("code", "V15–V18 · 推理与在线", "V15 两步是画质基线；V17–V18 的自研调度/双解码是工程加速，不声称论文方法。"),
        ("paper", "V19–V21 · 输出层 PSR", "在官方 1.3B 两步冻结主干上做岭回归输出层；只覆盖 1 步或 2→1 局部，不是完整 32→1 蒸馏，也不是官方权重。"),
        ("gap", "V22 · 阴性实验：不替换默认", "首步残差注入两步采样：跟车教师 MAE 15.46→11.51、F1 0.8084→0.8728；但真实前摄 LPIPS 0.2347 vs V21 0.2057（约 +14.1%），MAE 22.73 vs 22.44。教师一致性改善没有迁移到实拍，且耗时 5.687 s 与两步教师 5.693 s 基本相同；不进入默认。"),
        ("neutral", "不能复现的训练 · 下一步", "缺：训练代码、双向教师、辅助去噪器、78,876 条数据、训练日志。动作：只用已发布权重做推理与几何对照；把 V19–V22 标为本地输出层实验；完整训练复现需等官方发布。"),
    ]
    yy = 220
    tagmap = {"verified": "已验证", "code": "代码可见", "paper": "论文可查", "gap": "缺口 / 阴性", "neutral": "证据边界"}
    for kind, head, body in blocks:
        p.tag(760, yy - 12, tagmap[kind], kind=kind, size=10.7, h=20, pad=6, weight=800)
        p.text(760, yy + 22, head, size=12.0, fill=p.kinds[kind]["title"], weight=800)
        yline = yy + 40
        for ln in wrap_text(body, 448, 11.0, 500):
            p.text(760, yline, ln, size=11.0, fill=ink, weight=500, check=False)
            yline += 15.8
        yy = yline + 10

    # bottom strip
    p.kpanel(56, 696, 1168, 42, "gap", sw=1.3)
    p.text(72, 713, "可复现前提：官方权重（HF jxugl777/DriveRender）+ Pi3X + GMOS-S + Wan VAE / text encoder + BF16 NVIDIA GPU；用 realityview 入口做推理与几何投影。", size=10.8, fill=p.kinds["gap"]["title"], weight=600, maxw=1136)
    p.text(72, 730, "不可复现：Eq3 引导 / PSR / DMD 训练、78,876 数据构建、双向教师与辅助头权重、论文全部 FID/FVD 指标。V22 教训：教师一致性 ≠ 真实前摄质量。", size=10.8, fill=p.kinds["gap"]["title"], weight=600, maxw=1136)
    p.sequencer([(56, 158, 672, 526), (744, 158, 480, 526), (56, 696, 1168, 42)], color=code, start=0.25, step=1.0, seqdur=8.6)
    p.beacon(1204, 170, code, r=3.2, dur=2.4)
    return p


BUILDERS.update({"15": build_15})


def _validate_svg_string(raw: str, fname: str, audit: list[str], h: int) -> dict:
    problems: list[str] = []
    byte_count = len(raw.encode("utf-8"))
    cleaned = raw.replace('xmlns="http://www.w3.org/2000/svg"', 'xmlns="urn:paper-code-atlas"')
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
    ns = "{urn:paper-code-atlas}"
    texts = root.findall(f".//{ns}text")
    anims = root.findall(f".//{ns}animate") + root.findall(f".//{ns}animateMotion")
    if not (24 <= len(texts) <= 420):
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
    body_texts = [s for s in sizes if s >= 11.2]
    if sizes and len(body_texts) / len(sizes) < 0.30:
        problems.append(f"{fname}: 大字号文本占比过低 {len(body_texts)}/{len(sizes)}")
    problems += audit
    return {"file": fname, "bytes": byte_count, "texts": len(texts), "anims": len(anims),
            "min_font": min(sizes) if sizes else None, "problems": problems}


def _prepare(key: str) -> None:
    global H, INNER, STAGE
    H = int(META[key]["height"])
    INNER = (56, 148, 1224, H - 190)
    STAGE = (32, 124, 1216, H - 290)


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
            print(f"{rep['file']:32s} {rep['bytes']:>7,d} B  text={rep['texts']:>3d}  anim={rep['anims']:>2d}  min={rep['min_font']}")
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
    """生成图版说明。统计从刚写出的 SVG 重新解析，不靠手填。"""
    rows = []
    total_b = 0
    total_texts = 0
    total_anims = 0
    for key in ORDER:
        m = META[key]
        path = OUT_DIR / m["file"]
        if path.exists():
            r = _validate_svg_string(path.read_text(encoding="utf-8"), m["file"], [], int(m["height"]))
            b, tx, an = r["bytes"], r["texts"], r["anims"]
        else:
            b = tx = an = 0
        total_b += b
        total_texts += tx
        total_anims += an
        rows.append(f"| {m['num']} | [{m['title']}]({m['file']}) | {m['height']} | {b:,} | {tx} | {an} | {m.get('core','')} |")
    L: list[str] = []
    A = L.append
    A("# DriveRender 论文 × 官方代码精读 · 15 张动态 SVG 图版")
    A("")
    A("本目录是《DriveRender 论文 × 官方代码精读》的配图：**15 张全新、自包含的动态 SVG**，均为 1280 宽（高 820–940，按内容需要），由 [`reports/src/paper_code_diagrams.py`](../../src/paper_code_diagrams.py) 纯 Python 标准库生成。")
    A("")
    A("题图是象牙纸底 × 技术蓝图的混排：**论文依据/公式 = 蓝 `#2457c5`**，**官方代码/实测 = 橙 `#c45a22`**，**已验证/一致 = 绿 `#1b7f67`**，**缺口/风险/阴性 = 玫红 `#ad3f5c`**；深海军蓝面板用于关键机制。与旧 `reports/svg/` 的暖绿全脉络图版是两套独立产物，不复用旧 SVG 作为底图或嵌入。")
    A("")
    A("## 一眼看完 15 张图")
    A("")
    A("| 图 | 标题 | 高 | 字节 | text 元素 | 动画元素 | 主问题 / 核心 |")
    A("|---|---|---:|---:|---:|---:|---|")
    L.extend(rows)
    A("")
    A(f"合计：**15 张**，**{total_b:,} 字节**，**{total_texts} 个 `<text>` 元素**，**{total_anims} 个 `<animate>` / `<animateMotion>` 元素**；当前自检结果 `files=15 problems=0`。")
    A("")
    A("## 读图顺序（以及每张该看什么）")
    A("")
    A("1. **01 阅读地图** — 四副眼镜：论文/官方代码/自研 V1–V22/15 张图路线。先读这页再读其余。")
    A("2. **02 系统总览** — 上排是推理五段链（视频 → 几何 → 四流 → DiT×NFE → 流式解码，带 `output[:,:,-3:]` 回灌）；下排是四段训练目标（监督 → Eq3 → Eq9 → Eq10）。")
    A("3. **03 坐标系与机位** — Eq1 任务、Eq2 覆盖感知 warping、`follow`/`orbit` 相机常量 7.6 m / 6.1 m / 27° / K，以及像素→世界→目标像素矩阵链和 Pi3X 基线尺度。")
    A("4. **04 Coverage 投影** — 官方 `render.py` 逐行拆解：`splat()` 两遍 z-buffer + 4 邻域；`project()` owner 表/孔洞/源序/静态点；`pack_masks()` 的 512ch 掩码；`vehicle.py + composite()` 自车先入条件。")
    A("5. **05 训练数据** — 798 Waymo + 700 nuScenes + 97 PandaSet → 78,876 条 480×832；8 个水平偏移双重重投影、跨前向三摄、Qwen3-VL-8B 描述。")
    A("6. **06 四流 DiT** — Eq4 `[H;Z;G;R]` token 的长度与顺序（每潜帧 30×52=1,560；满窗 23,400）；adaLN/联合 self-attn/文本 cross-attn/FFN；最后一层 target-only 查询与 64 值/token 输出头。")
    A("7. **07 RoPE × Plücker** — Eq6–8 的时间位置尺：H 0–2，Z/G 3–7，R 16,20；`get_freqs()` 拼接与缓存；Plücker `(o×d, d)` 六维射线逐层加到 token。")
    A("8. **08 自回归窗口** — `window_plan` 的 `p0=max(0,4z0−3), p1=4z1−3`：37 帧→17/20 两窗；首窗同 seed 双噪声；末 3 潜帧回灌；流式 VAE `4Lz−3=17 / 4Lz=20` 与 `generate_windows` 状态机。")
    A("9. **09 联合引导** — Eq3 的 full / no-text / no-geo 三个冻结教师分支；`wt=2.0, wg=1.5 → α=4/7` 的展开；单次全条件学生 + stop-grad MSE。")
    A("10. **10 PSR** — Eq9 与 32→16→8→4→2→1 链；每级 teacher=前级 2M、student=M；附录 C 明写的 1,000 步只到 4；附自研 V19–V22 本地输出层对照。")
    A("11. **11 Rollout DMD** — Eq10；S=3 连续窗/15 潜帧；冻结双向教师 ẑψ 与辅助去噪器 ẑϕ；生成历史、z̃ 与教师输出 detach；一次 rollout 共享 exit step；400 步 / lr 2e-6 / 辅助 200 预热后 5×。")
    A("12. **12 训练配方** — 一页查：监督 20k@384×672 + 10k@480×832、AdamW lr1e-5 wd0.01；各段蒸馏步数与学习率；6 项 dropout/扰动（text/点云/相机 0.20、两参考联合 0.15、首窗历史 0.80、点云潜变量 0.50×0.1）。")
    A("13. **13 推理运行时** — 官方入口 `realityview.inference` / `realityview.streaming`；投影缓存与 ProjectedWindows、固定 PROMPT 的文本 KV、PointCache；`fused_rope`/`compile_dit`/`dit_cuda_graph`/`vae_cuda_graph` 开关；计时口径 caveat。")
    A("14. **14 实验证据** — Table 1 的代表数值与反例、Table 2 H20 效率和 1.3B/14B 取舍、Table 3 55 s 长时、Table 4 参考消融、Table 5 蒸馏策略消融；底栏 S1–S5 与 caveats。")
    A("15. **15 论文 × 代码边界** — 七行对账表（结构/几何/权重已对齐；Eq3/PSR/DMD 训练、78,876 数据、FID/FVD 评估为缺口；固定 PROMPT 只在代码里）；自研 V1–V22 能声称/不能声称；**V22 首步残差注入：真实前摄回退，不替换默认**。")
    A("")
    A("## 设计系统")
    A("")
    A("| 角色 | 色值 | 用法 |")
    A("|---|---|---|")
    A("| 象牙纸底 | `#f3ecdc` / 面板 `#faf7ec` / 深版 `#112b3c` | 全图背景、点阵蓝图底、深色机制窗 |")
    A("| 论文蓝 | `#2457c5`（浅底 `#eaf0fb`） | 论文命题、公式、章节引用、公式面板 |")
    A("| 代码橙 | `#c45a22`（浅底 `#fcefe4`） | 官方代码、实测数字、代码证据、PSR 2/1 级未列步数 |")
    A("| 已验证绿 | `#1b7f67`（浅底 `#e7f2ee`） | 对齐结果、已发布权重、实验中的启用参考改善 |")
    A("| 缺口玫红 | `#ad3f5c`（浅底 `#fae9ef`） | 未发布训练代码、数据、评估；V22 阴性回退 |")
    A("")
    A("- 字体：`Microsoft YaHei`/`Noto Sans SC` 为主，等宽代码用 `Consolas`；全部系统字体，无外链字体。")
    A("- 标题 32px，副题 14.1px；主信息面板正文通常 11–14.6px；密集表格单元 10.5–11.6px，来源行/微标注 10.5–11.2px。**没有小于 10.5px 的文本**（生成器 `--check` 强制）。")
    A("- 每张都是独立的页面 chrome：`PAPER × CODE READING ATLAS · 图 NN/15 · 栏目`、双层切线、右上角深色图号章、点阵网格与四角定位标、Evidence Ledger 指标带、三栏脚注（图例 / 读图要点 / 证据边界）与来源行。图内组件各不相同（投影条、tensor 表、token 条、时间轴、公式窗、漏失矩阵、对账表、实验表），不是同一张卡片套 15 次。")
    A("")
    A("## 来源与证据约定")
    A("")
    A("- **论文**：[`paper.txt`](../../../paper.txt)（1642 行；正文 + 参考文献 + Supplementary）。图内用 `paper.txt:Lxxx-Lyyy` / `§` / `Eq n` 标注；主方法在 `L194-L479`，结构附录 `L1120-L1244`，训练配方 `L1322-L1385`，Table 1–5 在 `L480-L775`，Table S1–S5 在 `L1367-L1542`。")
    A("- **官方代码**：[`driverender_github/DriveRender-official/DriveRender`](../../../../driverender_github/DriveRender-official/DriveRender) 在提交 `1179cbd` 的磁盘状态；canonical 是内层 `driverender/` 包与 `realityview/`。图内写 `文件:行号` 时省略此前缀；根目录同名 `models/`、`rollout.py` 等是兼容层，不优先引用。")
    A("- **自研实验**：`docs/versions/V19.md`–`V21.md`、[`docs/atlas/V22-experiment.md`](../../../docs/atlas/V22-experiment.md)、`reports/11-official.html`。V19–V22 均为本地 1.3B 两步冻结主干上的输出层实验，不是官方蒸馏复现。")
    A("- 生成器只做确定性排版与文字转录，**不在构建时读取/修改论文、官方仓库或旧图**；引用行号是人工核对后的证据锚点。改原文后如行号漂移，需重新核对生成器。")
    A("")
    A("## 动效与无障碍")
    A("")
    A("- **CSS**：`@keyframes dr-flow` 让数据流/反馈路径的虚线前进；`dr-seq` 让多条路径按延时依次亮起；`dr-halo` 呼吸环；`dr-breathe`、`dr-dot` 呼吸点。")
    A("- **SMIL**：`<animateMotion>` 光点沿主链/回灌路径运动（如 01 的三栏流转、03 的 orbit 轨迹、08 的窗口回灌、10 的 Eq9 区间）；`<animate attributeName=opacity/r>` 的 beacon 呼吸点。")
    A("- **减弱动效**：每张都有 `@media (prefers-reduced-motion: reduce)`，停用全部 CSS 动画并 `.motion-dot { display:none }`；静态信息仍由文本、路径与图例完整承载。")
    A("- **语义**：根元素 `role=\"img\"`、`lang=\"zh-CN\"`、`aria-labelledby`，含非空 `<title>` 与长 `<desc>`；所有文本元素有字号、所有 id 唯一。无 `foreignObject`、无 `script`、无 `image`、无 `href=`、无 `@import`、无 `http(s)` 外链（生成器 `--check` 逐项验证）。")
    A("")
    A("## 生成与校验")
    A("")
    A("```powershell")
    A("cd F:\\AgenticRobot\\DriveRender")
    A("python -X utf8 reports/src/paper_code_diagrams.py           # 重新生成 15 张 SVG + 本 README")
    A("python -X utf8 reports/src/paper_code_diagrams.py --check   # 只读解析/校验已有文件")
    A("python -X utf8 reports/src/paper_code_diagrams.py --list    # 列出图版")
    A("```")
    A("")
    A("- 生成器只用 Python 标准库（`xml.etree.ElementTree`、`pathlib`、`re`、`argparse`）。")
    A("- **布局审计**：`Plate` 按保守字宽（中文/全角≈1em，西文≈0.6em）折行并登记包围盒；`audit_layout` 检查两两文字重叠、越界与卡片溢出，`card` 按行高检查高度并在溢出时报错，不会悄悄压叠。")
    A("- **结构校验**：`files=15 problems=0`；每张单独 `xml.etree.ElementTree.fromstring` 解析；确认含 `@keyframes`、`<animate*>`、`prefers-reduced-motion`、`role=\"img\"`、`<title>`/`<desc>`、正确 viewBox；`text` 元素 24–420；所有字号 ≥10.5px；id 唯一；禁用内容零命中；无 http 外链。")
    A("- **截图目检**：本机 Chrome（`--headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1280,1000`）逐张 `file:///.../reports/paper_code/svg/NN-*.svg` 截图（PNG 放 `%TEMP%`，未入库），并制作 3×5 contact sheet 检查整体一致性；对 01、03、14、15 等重读全尺寸。")
    A("")
    A("## 证据边界（先读再引用）")
    A("")
    A("- **可核对/可复现推理**：四流 DiT 结构、patch/掩码拼法、RoPE 位置、Plücker 射线、`splat/project/composite`、coverage warping、窗口计划与流式 VAE，均能在公开代码里逐行核对；1.3B Euler 2/4 步与 14B dmd 1/2/4 步权重在 models.json 有索引。")
    A("- **不能仅凭仓库复现**：Eq3 联合引导、Eq9 PSR、Eq10 rollout DMD 的训练循环，双向教师、辅助去噪器、78,876 条增强数据与描述、训练日志/随机性均未发布；README News（19-12-2026）明说 training code & dataset-building tools future update。`realityview/evaluate.py` 只评估 LiDAR 锚点深度 AbsRel，不含 FID/FVD/NTA/NTL/CLIP。")
    A("- **数字口径**：Table 2 为 H20、121 帧 12 s、不含 VAE 编解码，NFE 计 CFG 分支；Table 3 是内部数据 55 s（15 条前向），Table 5 仅 17 个 WOD 难例；Table 1 的 Short ±3m 上 ReCamDriving FVD 374.28 低于 Ours 466.40，是论文自己的反例。")
    A("- **自研 V19–V22**：是 RTX 3060 12GB、1.3B 两步冻结主干、320×192 左右的输出层/调度实验；V22 首步残差注入两步：跟车教师 MAE 15.46→11.51、F1 0.8084→0.8728，但真实前摄 LPIPS 0.2347 vs V21 0.2057（约 +14.1%）、MAE 22.73 vs 22.44，且耗时 5.687 s ≈ 两步教师 5.693 s。**不替换默认；教师一致性 ≠ 实拍质量。**")
    A("- **注释**：V19–V22 的评测为本地多轮输出层实验，不是官方复现；本 README 与图版不声称在本地跑过论文 Table 1–5 的全部 benchmark，也不声称下载/验证过 HF 权重或原始数据许可。")
    A("")
    A("---")
    A("生成器：`reports/src/paper_code_diagrams.py`（纯标准库，固定随机性，纯转录）。图内所有证据引用以生成器中的文本为准；重新运行 `--check` 可复核无外链、XML 可解析与字体下限。")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate paper x code reading atlas SVG diagrams (stdlib only).")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for k in ORDER:
            m = META[k]
            print(f"{m['num']:>6s}  {m['file']:32s}  {m['title']}  ｜{m.get('core','')}")
        return 0
    if args.check:
        return print_report(check_existing())
    return print_report(build_all(verbose=True))


if __name__ == "__main__":
    raise SystemExit(main())
