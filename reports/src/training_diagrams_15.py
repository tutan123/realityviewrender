#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DriveRender 训练特辑 · 15 张动态 SVG 图版生成器（仅 Python 标准库）。

用法（仓库根目录）::

    python -X utf8 reports/src/training_diagrams_15.py
    python -X utf8 reports/src/training_diagrams_15.py --check
    python -X utf8 reports/src/training_diagrams_15.py --list

视觉身份：暖象牙纸底 + 深墨海军蓝、信号钴蓝、琥珀橙、酸性绿、玫红风险色。
每张 1280 宽、820–960 高；固定页眉、图版编号、来源/证据脚注；内联 CSS、
SMIL animate / animateMotion 与 prefers-reduced-motion。所有文字保守测宽并
做包围盒重叠 / 容器溢出审计。仅写 reports/training_spec/svg/ 下的 15 张 SVG、
该目录 README.md；不触碰站点构建器、CSS、JS 或笔记。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as _xml_escape

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "training_spec" / "svg"
NOTES_DIR = ROOT / "docs" / "training" / "notes"
PAPERS_DIR = ROOT / "docs" / "training" / "papers"
W = 1280
MIN_FONT = 10.5
TITLE_SIZE = 30.0

# ---------------------------------------------------------------------------
# 视觉身份：warm ivory / ink-navy / signal cobalt / amber / acid green / magenta
# ---------------------------------------------------------------------------
C = {
    "bg": "#F2EBDD", "bg2": "#E8DECA", "paper": "#FFFDF5", "paper2": "#FAF4E6",
    "ink": "#111C33", "navy": "#0E1A31", "navy2": "#172A49",
    "muted": "#536178", "faint": "#7B8492", "line": "#C9BDA7", "line2": "#DED3BF",
    "chip": "#EEE5D2", "cobalt": "#204ED8", "cobalt_d": "#16389D", "cobalt_l": "#E8EDFF",
    "cobalt_m": "#B8C7F4", "amber": "#D96816", "amber_d": "#8A3E0D", "amber_l": "#FCEBD6",
    "amber_m": "#F1C493", "acid": "#B7E34A", "acid_d": "#3E5C14", "acid_l": "#EEF7D4",
    "red": "#C33D61", "red_d": "#7E2340", "red_l": "#FAE7ED", "red_m": "#E4A8BA",
    "white": "#FFFFFF", "on_dark": "#F5F0E3", "on_dark_muted": "#AAB8CE",
}

EVIDENCE = {
    "preprint": ("预印本", C["cobalt"], C["cobalt_l"], C["cobalt_m"]),
    "vendor": ("厂商声称", C["red"], C["red_l"], C["red_m"]),
    "code": ("代码核查", C["acid_d"], C["acid_l"], "#B8CD8B"),
    "local": ("本地实测", C["acid_d"], C["acid"], C["acid_d"]),
    "peer": ("同行评审", C["ink"], C["chip"], C["line"]),
    "plan": ("研究假设", C["amber_d"], C["amber_l"], C["amber_m"]),
    "fact": ("论文自报", C["cobalt_d"], C["cobalt_l"], C["cobalt_m"]),
    "risk": ("证据缺口", C["red_d"], C["red_l"], C["red_m"]),
}


def _units(ch: str) -> float:
    o = ord(ch)
    if ch == " ":
        return 0.32
    if ch in "il.,:;|!'`":
        return 0.30
    if ch in "·•":
        return 0.52
    if ch in "()[]/-":
        return 0.43
    if ch in "→←↔⇒":
        return 1.00
    if ch in "×÷≈≤≥±−":
        return 0.78
    if "0" <= ch <= "9":
        return 0.64
    if "A" <= ch <= "Z":
        return 0.72
    if "a" <= ch <= "z":
        return 0.59
    if o >= 0x2E80:
        return 1.00
    if o >= 0x0370:
        return 0.72
    return 0.66


def measure(s: str, size: float, weight: int = 400, mono: bool = False) -> float:
    if mono:
        return sum((0.62 if ord(ch) < 0x2E80 else 1.0) for ch in s) * size + 0.5
    factor = 1.035 if weight >= 650 else 1.02
    return sum(_units(c) for c in s) * size * factor + 0.7


_TOKEN_RE = re.compile(r"[A-Za-z0-9_][^\s\u2E80-\uFFFF]*|[ \t]+|.", re.S)
_NO_LINE_START = set("，。；：、）》」』】！？,.;:!?)]}")


def wrap_text(s: str, maxw: float, size: float, weight: int = 400, mono: bool = False) -> list[str]:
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
            if measure(cand.rstrip(), size, weight, mono) <= maxw:
                cur = cand
                continue
            if tok in _NO_LINE_START and cur.strip():
                cur = cand
                continue
            if cur.strip():
                lines.append(cur.rstrip())
                cur = ""
            tok = tok.lstrip()
            if measure(tok, size, weight, mono) <= maxw:
                cur = tok
            else:
                piece = ""
                for ch in tok:
                    if piece and measure(piece + ch, size, weight, mono) > maxw:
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


class Plate:
    def __init__(self, meta: dict):
        self.meta = meta
        self.h = int(meta["height"])
        self.stage_bottom = self.h - 54
        self.footer_line = self.h - 46
        self.parts: list[str] = []
        self.texts: list[dict] = []
        self.ids: set[str] = set()
        self.arrow_colors: set[str] = set()
        self.finalized = False
        self._draw_chrome()

    # -- primitives ---------------------------------------------------------
    def add(self, s: str) -> None:
        self.parts.append(s)

    def rect(self, x, y, w, h, fill, stroke=None, sw=1.1, rx=12, opacity=None,
             dash=None, shadow=False, extra="") -> None:
        a = (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" '
             f'fill="{fill}"')
        if stroke and stroke != "none":
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        if opacity is not None:
            a += f' opacity="{opacity:g}"'
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if shadow:
            a += ' filter="url(#soft)"'
        self.add(a + extra + "/>")

    def line(self, x1, y1, x2, y2, stroke, sw=1.1, dash=None, opacity=1.0):
        a = (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
             f'stroke="{stroke}" stroke-width="{sw:g}" stroke-linecap="round" opacity="{opacity:g}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        self.add(a + "/>")

    def circle(self, cx, cy, r, fill, stroke=None, sw=1.0, opacity=None, extra=""):
        a = f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{fill}"'
        if stroke and stroke != "none":
            a += f' stroke="{stroke}" stroke-width="{sw:g}"'
        if opacity is not None:
            a += f' opacity="{opacity:g}"'
        self.add(a + extra + "/>")

    def path(self, d, stroke=None, sw=1.7, fill="none", dash=None, opacity=1.0,
             marker_end=None, marker_start=None, extra=""):
        a = (f'<path d="{d}" fill="{fill}" stroke="{stroke or C["cobalt"]}" '
             f'stroke-width="{sw:g}" stroke-linecap="round" stroke-linejoin="round" '
             f'opacity="{opacity:g}"')
        if dash:
            a += f' stroke-dasharray="{dash}"'
        if marker_end:
            a += f' marker-end="url(#{self._marker(marker_end)})"'
        if marker_start:
            a += f' marker-start="url(#{self._marker(marker_start)})"'
        self.add(a + extra + "/>")

    def _marker(self, color: str) -> str:
        self.arrow_colors.add(color)
        return "ar" + re.sub(r"[^0-9A-Fa-f]", "", color)

    def arrow(self, pts=None, *, d=None, color=None, sw=1.8, dashed=False, flow=True,
              end=True, start=False, dur=3.0, opacity=0.92, reverse=False, dash="5 6"):
        color = color or C["cobalt"]
        if d is None:
            d = "M " + " L ".join(f"{x:g} {y:g}" for x, y in pts)
        self.arrow_colors.add(color)
        a = (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:g}" '
             f'stroke-linecap="round" stroke-linejoin="round" opacity="{opacity:g}"')
        if dashed:
            a += f' stroke-dasharray="{dash}"'
        if end:
            a += f' marker-end="url(#{self._marker(color)})"'
        if start:
            a += f' marker-start="url(#{self._marker(color)})"'
        self.add(a + "/>")
        if flow:
            rev = " rev" if reverse else ""
            self.add(f'<path class="flow{rev}" d="{d}" stroke="{color}" '
                     f'style="--dur:{dur:g}s"/>')
        return d

    def motion_dot(self, d, color=None, dur=5.0, r=3.4, begin=0.0):
        color = color or C["amber"]
        self.add(
            f'<circle class="sm-motion" r="{r:g}" fill="{color}" stroke="{C["paper"]}" stroke-width="1.2">'
            f'<animateMotion dur="{dur:g}s" begin="{begin:g}s" repeatCount="indefinite" path="{_attr(d)}"/>'
            f'</circle>'
        )

    def pulse(self, cx, cy, color=None, r=4.0, dur=2.4):
        color = color or C["amber"]
        self.add(
            f'<circle class="sm-motion" cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{color}" opacity=".9">'
            f'<animate attributeName="r" values="{r * .68:g};{r * 1.28:g};{r * .68:g}" '
            f'dur="{dur:g}s" repeatCount="indefinite"/>'
            f'<animate attributeName="opacity" values=".35;1;.35" dur="{dur:g}s" repeatCount="indefinite"/>'
            f'</circle>'
        )

    # -- text ---------------------------------------------------------------
    def text(self, x, y, s, size=11.5, fill=None, weight=400, anchor="start",
             maxw=None, lh=None, mono=False, spacing=None, opacity=None,
             box=None, max_lines=None, shrink=True, min_size=MIN_FONT) -> float:
        """Draw a text block with y = top of block. Returns bottom y."""
        fill = fill or C["ink"]
        if size < MIN_FONT - 1e-6:
            raise LayoutError(f"[{self.meta['file']}] 字号低于 {MIN_FONT}px: {s!r}")
        leading = lh or size * 1.43

        def line_w(line: str, sz: float) -> float:
            return measure(line, sz, weight, mono) + (max(0, len(line) - 1) * (spacing or 0))

        if maxw is not None:
            while True:
                lines = wrap_text(s, maxw, size, weight, mono)
                widest = max((line_w(ln, size) for ln in lines if ln), default=0)
                if widest <= maxw + 1.5:
                    break
                ns = round(size - 0.25, 2)
                if shrink and ns >= max(min_size, MIN_FONT):
                    size = ns
                    leading = lh or size * 1.43
                    continue
                raise LayoutError(
                    f"[{self.meta['file']}] 文本过宽 {widest:.1f}>{maxw:.1f} [{size}px]: {s[:70]!r}"
                )
        else:
            lines = s.split("\n")

        if max_lines is not None and len(lines) > max_lines:
            raise LayoutError(
                f"[{self.meta['file']}] 行数超限 {len(lines)}>{max_lines} [{size}px]: {s[:70]!r}"
            )

        first_base = y + size * 0.91
        last_base = first_base + max(0, len(lines) - 1) * leading
        bbox_top = y
        bbox_bottom = last_base + size * 0.25
        xs, xe = [], []
        for i, ln in enumerate(lines):
            lw = line_w(ln, size)
            x0 = x if anchor == "start" else (x - lw / 2 if anchor == "middle" else x - lw)
            xs.append(x0)
            xe.append(x0 + lw)
            attrs = (
                f'x="{x:g}" y="{first_base + i * leading:.2f}" font-size="{size:.2f}" '
                f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"'
            )
            if spacing:
                attrs += f' letter-spacing="{spacing:g}"'
            if opacity is not None:
                attrs += f' opacity="{opacity:g}"'
            if mono:
                attrs += ' class="mono"'
            self.add(f'<text {attrs}>{_xml_escape(ln)}</text>')

        x0 = min(xs) if xs else x
        x1 = max(xe) if xe else x
        rec = {
            "x0": x0, "y0": bbox_top, "x1": x1, "y1": bbox_bottom,
            "size": size, "s": s, "lines": lines,
        }
        self.texts.append(rec)
        if x0 < 4 or x1 > W - 4 or bbox_top < 2 or bbox_bottom > self.h - 2:
            raise LayoutError(
                f"[{self.meta['file']}] 文字越界 ({x0:.1f},{bbox_top:.1f},{x1:.1f},{bbox_bottom:.1f}): {s[:60]!r}"
            )
        if box is not None:
            bx, by, bw, bh = box
            if (x0 < bx - 1.2 or x1 > bx + bw + 1.2 or
                    bbox_top < by - 1.2 or bbox_bottom > by + bh + 1.2):
                raise LayoutError(
                    f"[{self.meta['file']}] 超出容器 box=({bx},{by},{bw},{bh}) "
                    f"bbox=({x0:.1f},{bbox_top:.1f},{x1:.1f},{bbox_bottom:.1f}) text={s[:64]!r}"
                )
        return bbox_bottom

    def block_h(self, s, maxw, size=11.5, weight=400, lh=None, mono=False) -> float:
        lines = wrap_text(s, maxw, size, weight, mono)
        return (len(lines) - 1) * (lh or size * 1.43) + size * 1.16

    # -- components ---------------------------------------------------------
    def panel(self, x, y, w, h, fill=None, stroke=None, rx=14, sw=1.15, accent=None,
              bar="top", shadow=False, dash=None, opacity=None, extra=""):
        self.rect(x, y, w, h, fill or C["paper"], stroke or C["line"], sw, rx,
                  opacity=opacity, dash=dash, shadow=shadow, extra=extra)
        if accent:
            if bar in ("top", "both"):
                self.rect(x + 14, y + 1.5, w - 28, 3, accent, rx=1.5)
            if bar in ("left", "both"):
                self.rect(x + 1.5, y + 12, 4, h - 24, accent, rx=2)

    def tag(self, x, y, s, kind=None, size=10.7, h=21, pad=6.5, weight=700,
            anchor="start", fill=None, fg=None, stroke=None, rx=6.5, mono=False):
        if kind and kind in EVIDENCE and fill is None:
            _, fg0, fill0, stroke0 = EVIDENCE[kind]
            fill, fg, stroke = fill0, fg0, stroke0
        fill = fill or C["chip"]
        fg = fg or C["ink"]
        stroke = stroke or C["line"]
        tw = measure(s, size, weight, mono) + 2 * pad
        x0 = x if anchor == "start" else (x - tw / 2 if anchor == "middle" else x - tw)
        self.rect(x0, y, tw, h, fill, stroke, 0.9, rx)
        self.text(x0 + tw / 2, y + (h - size * 1.16) / 2, s, size=size, fill=fg,
                  weight=weight, anchor="middle", mono=mono)
        return tw

    def tag_w(self, s, size=10.7, pad=6.5, weight=700, mono=False) -> float:
        return measure(s, size, weight, mono) + 2 * pad

    # -- chrome -------------------------------------------------------------
    def _draw_chrome(self):
        H = self.h
        self.add(f'<rect width="{W}" height="{H}" fill="{C["bg"]}"/>')
        self.add(f'<rect width="{W}" height="{H}" fill="url(#dotgrid)" opacity=".62"/>')
        self.add(f'<rect x="0" y="0" width="6" height="{H}" fill="{C["ink"]}"/>')
        self.add(f'<rect x="6" y="0" width="3" height="{H // 5}" fill="{C["cobalt"]}"/>')
        self.add(f'<rect x="6" y="{H // 5}" width="3" height="{H // 6}" fill="{C["amber"]}"/>')
        self.add(f'<rect x="6" y="{(H * 11) // 30}" width="3" height="{H // 9}" fill="{C["acid"]}"/>')
        self.add(f'<rect x="6" y="{(H * 5) // 9}" width="3" height="{H // 8}" fill="{C["red"]}"/>')
        self.add(f'<rect x="6" y="{(H * 5) // 9 + H // 8}" width="3" height="{H - ((H * 5) // 9 + H // 8)}" fill="{C["cobalt"]}"/>')
        for yy in range(132, H - 62, 26):
            self.line(20, yy, 28 if yy % 52 else 34, yy, C["line"], 1.0, opacity=.9)
        self.text(44, 13.5, self.meta["kicker"], size=11.0, fill=C["cobalt_d"],
                  weight=800, spacing=0.55, maxw=1030)
        self.text(1236, 12, "图版", size=10.5, fill=C["muted"], weight=700, anchor="end")
        self.text(1236, 23, f'{self.meta["num"]} / 15', size=30.0, fill=C["ink"],
                  weight=800, anchor="end", mono=True, maxw=112)
        tsize = TITLE_SIZE
        while measure(self.meta["title"], tsize, 800) > 1060 and tsize > 25.5:
            tsize = round(tsize - 0.25, 2)
        if measure(self.meta["title"], tsize, 800) > 1064:
            raise LayoutError(f"[{self.meta['file']}] 标题单行过宽: {self.meta['title']!r}")
        self.text(44, 40, self.meta["title"], size=tsize, fill=C["ink"],
                  weight=800, maxw=1064, shrink=False, max_lines=1)
        ssize = 12.5
        while measure(self.meta["subtitle"], ssize, 500) > 1060 and ssize > 10.8:
            ssize = round(ssize - 0.15, 2)
        if measure(self.meta["subtitle"], ssize, 500) > 1064:
            raise LayoutError(f"[{self.meta['file']}] 副题单行过宽: {self.meta['subtitle']!r}")
        self.text(44, 77, self.meta["subtitle"], size=ssize, fill=C["muted"],
                  weight=500, maxw=1064, shrink=False, max_lines=1)
        self.line(44, 103, 1236, 103, C["ink"], 1.15)
        self.line(44, 107, 1236, 107, C["line"], 0.9)
        for xx, ww, cc in [(44, 92, C["cobalt"]), (140, 30, C["amber"]),
                           (174, 12, C["acid"]), (190, 8, C["red"])]:
            self.rect(xx, 101, ww, 4, cc, rx=0)
        for (cx, cy, dx, dy) in [(34, 122, 1, 1), (1246, 122, -1, 1),
                                 (34, H - 52, 1, -1), (1246, H - 52, -1, -1)]:
            self.add(
                f'<path d="M {cx} {cy + 12 * dy} V {cy} H {cx + 12 * dx}" fill="none" '
                f'stroke="{C["muted"]}" stroke-width="1.2" opacity=".75"/>'
            )

    def _draw_footer(self):
        H = self.h
        self.line(44, self.footer_line, 1236, self.footer_line, C["ink"], 0.95)
        self.line(44, self.footer_line + 3, 1236, self.footer_line + 3, C["line"], 0.8)
        self.rect(44, self.footer_line + 8, 4, 15, C["amber"], rx=1.5)
        src = f'来源：{self.meta["sources"]}　｜　证据：{self.meta["evidence"]}'
        self.text(54, self.footer_line + 6, src, size=10.5, fill=C["muted"],
                  weight=500, maxw=1180, max_lines=1, shrink=True, min_size=10.5)
        self.add(f'<path d="M 1236 {H - 11} H 1246 V {H - 21}" fill="none" '
                 f'stroke="{C["line"]}" stroke-width="1" opacity=".85"/>')

    # -- render / audit -----------------------------------------------------
    def audit(self) -> list[str]:
        issues: list[str] = []
        f = self.meta["file"]
        for i, a in enumerate(self.texts):
            if a["size"] < MIN_FONT - 1e-6:
                issues.append(f"{f}: 字号 {a['size']} < {MIN_FONT}: {a['s'][:40]!r}")
            for b in self.texts[i + 1:]:
                ox = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                oy = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
                if ox > 1.5 and oy > 1.5:
                    issues.append(
                        f"{f}: 文字重叠 {ox:.1f}×{oy:.1f}px {a['s'][:36]!r} <-> {b['s'][:36]!r}"
                    )
        return issues

    def render(self) -> str:
        if not self.finalized:
            self._draw_footer()
            self.finalized = True
        issues = self.audit()
        if issues:
            raise LayoutError("\n".join(issues))
        markers = []
        for col in sorted(self.arrow_colors):
            markers.append(
                f'<marker id="{self._marker(col)}" viewBox="0 0 8 8" refX="6.7" refY="4" '
                f'markerWidth="5.8" markerHeight="5.8" orient="auto" markerUnits="strokeWidth">'
                f'<path d="M .5 .8 L 7.5 4 L .5 7.2 Z" fill="{col}"/></marker>'
            )
        defs = (
            '<defs>'
            f'<linearGradient id="headGrad" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{C["bg2"]}"/><stop offset="1" stop-color="{C["bg"]}"/>'
            '</linearGradient>'
            '<pattern id="dotgrid" width="26" height="26" patternUnits="userSpaceOnUse">'
            f'<circle cx="2" cy="2" r="0.9" fill="{C["line"]}" opacity=".62"/></pattern>'
            '<filter id="soft" x="-8%" y="-10%" width="116%" height="130%" '
            'color-interpolation-filters="sRGB">'
            '<feDropShadow dx="0" dy="2.2" stdDeviation="2.6" flood-color="#111C33" '
            'flood-opacity=".13"/></filter>'
            + "".join(markers) + "</defs>"
        )
        css = """
text { font-family: "Microsoft YaHei", "Noto Sans SC", "PingFang SC", "Segoe UI", sans-serif; }
.mono { font-family: Consolas, "Cascadia Mono", "SFMono-Regular", Menlo, monospace; }
.flow { fill:none; stroke-width:2.7; stroke-linecap:round; stroke-linejoin:round;
        stroke-dasharray:.5 12; opacity:.95; animation: dr-drift var(--dur,3.2s) linear infinite; }
.flow.rev { animation-direction: reverse; }
@keyframes dr-drift { to { stroke-dashoffset:-27; } }
.sm-motion { pointer-events:none; }
@media (prefers-reduced-motion: reduce) {
  .flow { animation:none !important; display:none !important; }
  .sm-motion { display:none !important; }
  * { animation:none !important; }
}
"""
        title = _xml_escape(self.meta["title"])
        desc = _xml_escape(self.meta["desc"])
        svg = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!-- Generated by reports/src/training_diagrams_15.py. '
            'Evidence snapshot: 2026-12-20; local notes and papers only. -->\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {self.h}" '
            f'width="1280" height="{self.h}" role="img" '
            'aria-labelledby="plate-title plate-desc" lang="zh-CN">\n'
            f'<title id="plate-title">{title}</title>\n'
            f'<desc id="plate-desc">{desc}</desc>\n'
            f'<style><![CDATA[{css}]]></style>\n'
            f'{defs}\n'
            f'<rect width="1280" height="86" fill="url(#headGrad)" opacity=".78"/>\n'
            + "\n".join(self.parts) + "\n</svg>\n"
        )
        return svg


PLATES: dict[str, dict] = {}
BUILDERS: dict[str, object] = {}


def register(num: str, **meta):
    PLATES[num] = meta


def builder(num: str):
    def deco(fn):
        BUILDERS[num] = fn
        return fn
    return deco


# ===========================================================================
# 图版元数据（15 张，顺序固定）
# ===========================================================================
register(
    "01", file="01-evidence-map.svg", height=930,
    title="训练特辑的阅读地图：从论文证据到可购买的训练动作",
    subtitle="五条证据泳道、四种动作建议：先把“知道什么”与“下一步训练什么”接起来。",
    desc="暖象牙底的技术地图。五条泳道依次是：目标锚点（V15 官方两步、V20 单头 98,304 参数、V21 三头 294,912 参数、约 0.02% 的 1.493B 冻结主干）；一步流与蒸馏（MeanFlow→iMF→AnyFlow→AnyFlow 2.0→FlashRender）；驾驶世界模型与工程（Waypoint-2 的 SCD、GenOne 的共享场景 token、Tesla Reality View 的未验证声称）；像素空间与 DLSS（PixelFlow、JiT、PixelDiT、DiP、Pixel Mean Flows、PiD；DLSS 不是扩散）；证据台账（13 篇本地 PDF、以 arXiv 预印本为主、16 个仓库的开源审计、官方 DriveRender 代码）。泳道以动效箭头连接右侧 Q 量化基线、S 状态对齐、P 像素精修、A 可分离架构四张建议卡。左下是证据强度阶梯：厂商声称 < 预印本 < 代码核查 < 本地实测。",
    sources="docs/training/notes/{one_step,driving_world,pixel_diffusion,repos}.md · docs/training/papers/（13 PDF）· 本地 V15/V21 记录",
    evidence="研究地图 · 本地证据快照 2026-12-20",
    core="五条证据泳道 → Q/S/P/A 四类可购买动作；证据强度阶梯先行",
    source_note="泳道对应 notes 的四份主题精读；V15/V21 参数与官方权重性质来自本地版本记录；13 篇 PDF 和 16 个仓库计数来自 docs/training 快照。",
)
register(
    "02", file="02-meanflow-identity.svg", height=920,
    title="MeanFlow/iMF：一步不是把两步硬焊在一起，而是直接学平均速度",
    subtitle="沿轨迹的瞬时速度 v 积分成弦平均 u；恒等式把 u 变成可训练的自监督目标。",
    desc="MeanFlow 与 iMF 的几何与公式。左上轨迹示意：瞬时速度 v 是切线，平均速度 u 是连接 z_t 与 z_r 的弦，u(z_t,r,t)=1/(t−r)∫_r^t v(z_τ,τ)dτ。右上恒等式 u=v−(t−r)du/dt，du/dt=∂_z u·v+∂_t u 是切向量 (v,0,1) 的 JVP；下方写出 stop-gradient 目标，训练时目标支路不回传二阶图。中部说明不是把两步 Euler 硬焊，而是一步直接预测弦位移，CFG 被烘进平均速度，1-NFE 含 guidance。右侧对比原始 MeanFlow（676M，240 epoch，ImageNet-256，1-NFE FID 3.43）与 iMF（v-loss 与 in-context，610M，800 epoch，1-NFE FID 1.72）。底部强调两者都是从零 ImageNet 训练、JAX/TPU 路线，不是 RTX 3060 12GB 的完整训练配方。",
    sources="MeanFlow p.3–5 Eq.3–11 · p.9 Table 2；iMF p.3–9 · Table 2；notes/one_step.md §1–2",
    evidence="论文自报 · ImageNet-256 从零训练；非本地复现",
    core="v 是切线，u 是弦；恒等式 + stop-grad 把平均速度变成学习目标",
    source_note="Eq.3–5、JVP 切向量、stop-grad 与 guidance 内化来自 MeanFlow p.3–6；1-NFE FID 3.43/1.72、676M/610M 与 JAX/TPU 来自两篇论文及 notes/one_step.md §1–2。",
)
register(
    "03", file="03-distillation-tree.svg", height=940,
    title="一步/少步谱系：监督对象决定你在复制哪条轨迹",
    subtitle="从 MeanFlow 到 FlashRender 再到 DriveRender：家族树按“监督了什么”分叉。",
    desc="一步少步蒸馏的家族树。根节点是 Flow Matching 的瞬时速度 v；横向链 MeanFlow（平均速度 u）→ iMF（v-loss、in-context 与引导条件）→ AnyFlow（任意步 flow map 与 on-policy DMD）→ AnyFlow 2.0（DTR 曲率头与 fake score）。另一支是 FlashRender（Stage 1 RETA→Stage 2 iMF/MeanFlow 微调→Stage 3 固定 4 步 on-policy DMD+GAN）。最下方是 DriveRender 的 PSR Eq.9 两步净位移到一步端点，以及 Eq.10 rollout DMD。右侧三根轴：监督对象（端点/平均速度/全轨迹/分布）、原始教师与 JVP/额外网络、训练算力；底部列出 AnyFlow 1（256K 合成 prompt-video、LoRA r256、8×H100）、AnyFlow 2.0（16×GB200）、FlashRender（8×RTX PRO 6000、约两周）的完整训练门槛。页脚重点：越强的蒸馏≠越适合我们的冻结 V21 头。",
    sources="notes/one_step.md §1–6 · MeanFlow/iMF/AnyFlow/AnyFlow2/FlashRender 本地 PDF · DriveRender paper.pdf App.B–C",
    evidence="论文自报 + 官方 DriveRender 公式；资源/代码状态按 2026-12-20 审计",
    core="按监督对象分叉：端点 / 平均速度 / 全轨迹 / 分布；不是越强越好",
    source_note="各方法的监督信号、教师/额外网络关系与训练资源均对照 notes/one_step.md；DriveRender PSR Eq.9 与 DMD Eq.10 来自 paper.pdf App.B–C。",
)
register(
    "04", file="04-anyflow2-dtr.svg", height=960,
    title="AnyFlow 2.0 DTR：轨迹监督与分布监督必须落在同一个学生状态上",
    subtitle="曲率头只负责把任意 q 的速度读出来；真正的新意是让两种梯度共享同一个学生查询状态。",
    desc="AnyFlow 2.0 的 Distributional Trajectory Regression（DTR）。上方一次主干评估 hθ 后接 K=128 个三角速度基 φ_k(q)，论文配置在每个 transition 用 2 个查询 q1、q2，共用同一个学生状态；公式 vθ(q)=Σφ_k(q)bθ,k，xθ(q)=x_t+(q−t)Σ平均基 φ̄_k(t,q)bθ,k。右侧分流：轨迹监督 L_VR 回归冻结教师 vφ(sg[xθ(q)],q)，查询状态 detach；分布匹配 L_DM 对同一学生状态做局部重加噪 u∈(r,t)，用参数化 fake score（以 (t,q) 区分来源）的 score 差回传，保留对 xθ(q) 的梯度。底部表列 Wan 2.1 14B、4-NFE 的消融：线性头+VR 10.46/85.38、线性头+DTR 7.81/85.54、曲率头+VR 12.82/85.13、曲率头+DTR 7.24/85.72（MMD²↓/VBench↑），说明曲率头单独配 VR 反而更差。右侧记 16×GB200、Wan 14B 1000 iter 约 8 小时、FLUX 约 3.4 小时、主结果 VBench 85.02 且多样性优于 AnyFlow；边界：仅系统评 4-NFE，在线 fake score 很贵。底部结论：借“同状态”诊断，不在 3060 上跑 DTR。",
    sources="AnyFlow 2.0 p.4–8 Eq.1–6 · Table 1/3/4 · p.14 Limitations；notes/one_step.md §4",
    evidence="论文自报 · Wan 14B/FLUX；16×GB200，未本地复现",
    core="同一 hθ、同一学生查询状态 → 轨迹回归 + 分布匹配",
    source_note="连续曲率头、DTR 公式、fake-score 局部重加噪与 Table 1/3/7 数值来自 notes/one_step.md §4 及 AnyFlow 2.0 本地 PDF；训练时长来自官方 README 转记。",
)
register(
    "05", file="05-flashrender-triple.svg", height=940,
    title="FlashRender：先修相机条件的步间一致性，再谈少步蒸馏",
    subtitle="RETA 把源视频特征对齐到真实目标视频的冻结几何表示；随后才是 iMF 微调与 on-policy 4 步蒸馏。",
    desc="FlashRender 的三阶段。Stage 1 多步 FlashRender-MS + RETA：取源视频 latent 的中间第 8 个 DiT block 特征，经轻量 3D 卷积投影后与冻结 VGGT 对真实目标视频提取的特征做逐 token 余弦对齐，目标 stop-grad，降低去噪轨迹曲率。Stage 2 用 iMF/MeanFlow 方式微调，中心有限差分近似 JVP，v-loss 自适应加权，CFG 以 ω=5 烘进目标并保留 RETA。Stage 3 固定 4 步 on-policy flow-map 蒸馏 + DMD + 0.03 GAN；教师为冻结多步模型，fake score 从教师初始化。评测：4-NFE 采样 0.2 分钟，对比 2×50-NFE 的 6.5 分钟（单 B200，480×832），约 25× 更低采样成本；但 2-NFE 明显退化，动态物体定位弱。训练在 MultiCamVideo + SynCamVideo，81 帧 480×832，8×RTX PRO 6000 约两周。底部强调 RETA 只在训练期使用真实目标视频，不是推理时免费技巧；对 DriveRender 的类比是几何一致性辅助监督。",
    sources="FlashRender p.4–8 Eq.8–14 · Table 1–2 · p.15–20 App.A/C；notes/one_step.md §5",
    evidence="论文自报 · 8×RTX PRO 6000 ≈ 2 周；官方代码与 3 个 checkpoint 可查",
    core="RETA 修条件端 → MeanFlow 微调 → 固定 4 步 DMD+GAN",
    source_note="三阶段、Eq.8–14、采样时间对比与训练数据来自 FlashRender 本地 PDF 及 notes/one_step.md §5；RETA 推理边界见 App.A 与 §6。",
)
register(
    "06", file="06-waypoint2-scd.svg", height=940,
    title="Waypoint-2：重编码器每帧只跑一次，轻去噪器每步才跑",
    subtitle="Separable Causal Diffusion 把“每帧只算一次的重上下文”与“每步都跑的轻去噪”拆开。",
    desc="Waypoint-2 的 Separable Causal Diffusion。上下文（过去潜帧、文本、键盘鼠标动作、BOS）与当前带噪潜帧 x_t 一起进入 30 层、0.78B 的重编码器；它有帧因果 KV cache，每个 latent 帧只跑一次，输出 h_t。16 层、0.45B 的轻去噪器在每个去噪步运行，只在当前帧内注意当前带噪 token 与 h_t，共 4 NFE；总可训练参数 1.49B。训练四阶段：I T2I decoder、II 双向视频、III 因果编码器、IV rolling window 64 个 latent 帧 + 4 个 pinned BOS/frames。论文称 RTX 5090 上 720p 含解码 74.62 FPS，RTX 3060 11.72 FPS，但代码/权重未发布；4 步全上下文 6.04 TFLOPs/潜帧，对比 25.20。数据是游戏/自我中心视频与键盘鼠标控制，不是驾驶几何，无训练代码。底部给出对 DriveRender 的待检验假设：窗口内静态的 G/H/R 上下文只编码一次，Z 每步进入轻解码器。",
    sources="Waypoint-2 p.1–8 · arXiv 2612.08135v1；notes/driving_world.md §1；repos.md 审计",
    evidence="论文自报 · 游戏/自我中心数据；无 Waypoint-2 代码/权重",
    core="30 层重编码器每 latent 帧一次；16 层轻解码器每去噪步一次",
    source_note="架构/参数量/四阶段/性能来自 Waypoint-2 本地 PDF；代码状态来自 2026-12-20 repos.md 审计（linked world_engine 是 Waypoint-1.5）。",
)
register(
    "07", file="07-genone.svg", height=940,
    title="GenOne：先生成一个共享场景，再渲染任意相机，生成成本不随相机数增长",
    subtitle="一个紧凑的全局场景 token 序列，被多个相机共享；只有解码器随视角数线性增长。",
    desc="GenOne 的共享场景 token 路线。与按视角分别生成 N 条 latent 序列、跨视角注意力 O(N²) 不同，GenOne 先生成一个全局场景 token 序列 Z：33 帧、7 相机下为 25,515 个 token × 48 维（约 1,224,720 个标量），对比 per-view token profile 的 102,060 个 token。Stage 1 用 Q-Former 场景编码器聚合成对/首帧高斯场景 token，Stage 1 解码器用相机射线与时间查询重建；Stage 2 冻结编解码器，只训练 0.78B DiT 以 35 步 flow matching 建模 Z，条件为初始 3 个相机画面以及整段未来 3D 框/类别（非因果）。生成一次后，解码器按 N 个视角的（射线、时间戳）查询输出；只有解码成本随相机数增长。H20 上 35 步采样：GenOne 2:49、总 3:35；对比 Cosmos 3-MV 10:48、per-view profile 29:14（总 31:32），相对 profile 约 10.4×。数据为 PhysicalAI 的 153,625 条 20 秒片段，Stage 1/2 各用 384 个加速器 390.3/195.3 小时。边界：固定 7 相机、33 帧 480×864、需要未来 3D 框，不是流式实时；官方仓库只有 README，代码权重 coming soon；对跟车相机不能直接照搬，但场景 token 与相机解耦的思想值得追踪。",
    sources="GenOne p.1–14 · arXiv 2611.41524v1；notes/driving_world.md §2；repos.md 审计",
    evidence="论文自报 · 单 H20 计时；官方仓库仅 README",
    core="一个共享场景 Z（25,515×48）→ 解码器按相机射线查询 N 视角",
    source_note="token 数、采样/总时长、训练配置与边界来自 GenOne 本地 PDF 及 notes/driving_world.md §2；10.4× 是对未训练 per-view profile 的运行时对照。",
)
register(
    "08", file="08-tesla-reality-claims.svg", height=950,
    title="Tesla Reality View：一个值得追的架构方向，但先把“声称”和“实测”分开",
    subtitle="“约 1B 条件 mean-flow 分支 + 上一张生成图 + 噪声 + 8 帧 @36fps”——目前是厂商叙述，不是可复现实验。",
    desc="Tesla Reality View 的声称与实测边界。左侧把 2026-11-22 Musk 帖文与工程师 Ashok 帖文画成证据链：UVE 18Hz 特征同时进入约 3B 驾驶模型；从同一批 UVE 特征分出约 1B 条件 mean-flow 渲染分支；输入上一张生成图加噪声，去噪输出当前可视化；每次产出 8 张生成图、按 36fps 显示块，并声称每 UVE 帧使用 1/2 个 TRIP 引擎、跨 4 个周期。右侧证据状态表：这是一手自披露，非同行评审，无论文/代码/权重/独立测量；8/36=4/18=0.222 秒只是算术，不是测得延迟；36fps 是显示节奏，不是生成频率（8 帧/0.222 秒=4.5 块/秒），18Hz 也不是生成 18 帧/秒；工程师说“同一端到端模型也渲染”与 Musk 说“独立约 1B 分支”有张力，共同 UVE 特征是最可能解释但仍是推断；承认延迟高但没毫秒数；把更新的 UVE 特征插入 DiT 层间、声称可省约 35% 是提议，不是实测。底部列两个开源复刻：mini-reality-view 六相机→3DGS→CausVid/Wan VACE LoRA，六张 A6000 上 10–11 新 fps但相机到屏幕约 3.4 秒，无仓库 LICENSE/权重；open-revisualizer 是离线 StreetGS+可选 Difix3D+ I2I，4090 上约 3fps，代码 MIT 但数据 CC BY-NC-SA。可抄：共享视觉特征、上一张生成图反馈、低步蒸馏、按块延迟预算；不可：把 36fps 当延迟证据、把 1B 搬上 3060。",
    sources="notes/driving_world.md §3–4 · Musk 2026-11-22 帖文与工程师帖文 · mini-reality-view / open-revisualizer 快照 2026-12-20",
    evidence="厂商声称 + 开源工程参考；Tesla 无独立实测",
    core="声称 ≠ 实测：8/36=0.222 秒是算术；36fps 是显示节奏，不是生成频率",
    source_note="Tesla 所有技术数字来自 Musk 帖文与 notes/driving_world.md §3；开源复刻指标/许可来自 §4；无独立复测。",
)
register(
    "09", file="09-pixel-vs-latent.svg", height=940,
    title="Pixel-space diffusion 入门：不是“每个像素各自扩散”，而是直接在像素上联合去噪",
    subtitle="Latent 路线用 VAE 把序列压短；像素路线去掉独立 VAE，让网络直接输出带耦合的 RGB 场。",
    desc="像素空间与潜空间扩散的入门对比。上方左图是 latent pipeline：像素 x→VAE encoder→latent z→DiT 在压缩潜空间联合去噪→VAE decoder→像素；右图是像素 pipeline：直接对 H×W×3 像素加噪得到 x_σ→网络→预测 x/ε/v→像素输出，没有独立 VAE。说明像素并不是每个像素独立扩散，注意力/卷积捕捉长程与局部耦合。序列长度示意（H=W=256、p=16）：像素 patch 为 16×16=256 个 token，每 token 维度 p²×3=768；VAE 8× 时为 32×32=1024 个 latent token，单 token 通道维度较小，所以 token 数与每 token 信息量要一起看。取舍：无 VAE 信息瓶颈、保留高频、端到端，但高分辨率每 token 成本高、没有压缩、训练长，latent 仍是视频务实选择。下方预测目标表比较 ε（噪声）、v（速度场）、x（干净图）及 x-prediction 留在流形上的理由；JiT 报告高维大 patch 下 ε/v-pred 会失败，x-pred 配三种损失可行。",
    sources="notes/pixel_diffusion.md §1–3；JiT p.3–7 · PixelDiT p.3–5 · pMF p.3–5",
    evidence="论文自报 + 机制说明；FID/步数口径不可直接横比",
    core="像素空间 = 联合去噪；无独立 VAE ≠ 不压缩；x-pred 贴近图像流形",
    source_note="两条管线、序列长度示意、预测目标差异来自 notes/pixel_diffusion.md §1.1–1.2 与 JiT/pMF 本地 PDF；数字为说明性设定并显式标注。",
)
register(
    "10", file="10-pixel-architectures.svg", height=960,
    title="五条像素路线：大 patch 做全局，像素路径做高频，或直接把 latent 解码成像素",
    subtitle="PixelFlow / JiT / PixelDiT / DiP / PiD 不是同一类替代品：它们分别改分辨率、token、局部细节与解码。",
    desc="五条像素路线卡片。PixelFlow：同一组 DiT 权重跨多个分辨率阶段，逐级 flow；pixel patch p=4、无 VAE，ImageNet-256 FID 1.98。JiT：plain ViT 直接吃大 patch raw RGB（p=16@256、32@512、64@1024），直接 x-prediction，FID 1.82；ε/v-pred 在高维大 patch 下失败。PixelDiT：N=26 patch-DiT 做全局语义，M=4 PiT 像素块与 pixel-wise AdaLN 做逐像素细节，token compaction 降注意力序列；FID 1.61@256、1.81@512；算力 311→1352→7147 GFLOPs @256/512/1024。DiP：大 patch DiT + 与主干联合训练的轻量卷积 Patch Detailer Head，仅增加 0.3% 参数，FID 1.79，作者报告最高 10× 更快。PiD：不是替换生成器，而是以 1.3B PixelDiT 像素先验为初始化的 latent 条件像素扩散解码器与 4×/8× 超分器；σ-aware 2D 卷积 adapter 每两层 DiT 注入带噪 latent，DMD2 4 步，512² latent→2048² 在 RTX 5090 上 0.98 秒/13.0GB、GB200 约 209ms，约 6× 快于级联扩散超分。底部边界：五篇都是静态图像；无时间维、无相机/历史评估；FID 口径不同不能直接排榜。",
    sources="notes/pixel_diffusion.md §2–5；PixelFlow/JiT/PixelDiT/DiP/PiD 本地 PDF 与官方 README",
    evidence="论文自报 · ImageNet-256 / 文生图/解码设置；全部为静态图像",
    core="五篇五种杠杆：共享权重、大 patch x-pred、双层 PixelDiT、轻量 Detailer、像素解码器",
    source_note="五张卡的 FID、参数量、GFLOPs、采样/解码时延来自 notes/pixel_diffusion.md §2–5 及本地 PDF；均为静态图像证据。",
)
register(
    "11", file="11-pixel-manifold.svg", height=920,
    title="Pixel Mean Flows：网络该输出“像图片的东西”，损失仍在速度空间算",
    subtitle="让 x-prediction 留在低维图像流形上，用 u=(z_t−x)/t 与 JVP 把平均速度恒等式接回 v-loss。",
    desc="Pixel Mean Flows（pMF）。左侧深色面板画两个空间：上方带噪 z_t 离开流形，网络输出 x_θ(z_t,r,t) 被拉回近似干净图像的流形；由 x_θ 定义 u_θ=(z_t−x_θ)/t，再用 JVP 构造 V_θ=u_θ+(t−r)·stopgrad(JVP_uθ)。损失 ||V_θ−v||² 仍回归瞬时速度 v=ε−x，预测空间（x）与损失空间（速度）解耦。右侧流程说明：网络 x-prediction→恒等式 u=(z_t−x)/t→JVP 扩到平均速度→v-loss。下方比较：JiT-G/16 用 x-pred 得 FID 1.82，但那是 50 步 Heun、不是 1-NFE；pMF H/16 是真 1-NFE（CFG 已内化），FID 2.22@256、2.48@512，同样无需 VAE/latent-free。代价是从零训练、JVP 与 JAX/TPU，仅 ImageNet 类别条件，不是给已经蒸馏好的 Wan 换输出头。右侧强调可借“x 输出+速度损失解耦”，但不可直接移植到 V15/V21。",
    sources="Pixel Mean Flows p.1–8 · Table 2–7；JiT p.6–7；notes/pixel_diffusion.md §3.2/3.5",
    evidence="论文自报 · ImageNet 类别条件；JAX/TPU 从零训练，非本地",
    core="预测空间 x（图像流形），损失空间 v（速度/JVP）；不是换一个输出头",
    source_note="x→u→V 公式、FID 2.22/2.48、H/16 956M 与 JiT 对比来自 notes/pixel_diffusion.md §3.2/3.5 与两篇本地 PDF；训练配置为作者报告。",
)
register(
    "12", file="12-dlss-not-diffusion.svg", height=940,
    title="DLSS 不是扩散模型：它偷走的是“像素级时空重建”的工程方法",
    subtitle="DLSS 用低分渲染帧、运动矢量、深度/相机缓冲与历史做前馈重建和插帧；它不生成新的驾驶视角。",
    desc="DLSS 4 / 4.5 与扩散的边界。上方两条管线：超分/光线重建（SR/RR）输入低分渲染帧、噪声/抖动、逐像素运动矢量、深度/相机矩阵/历史帧，经 Transformer 时空重建输出高分辨率像素；DLSS 4 RR 对前代 CNN 约 4× 计算、2× 参数并用 FP8，DLSS 4.5 二代 SR Transformer 约 5× 计算（均为厂商报告）。多帧生成 MFG 在两个已渲染帧之间做学习式帧插值，DLSS 4 最多 3 个生成帧（4× 输出），DLSS 4.5 最多 5 个（6× 输出），必须等待未来帧并增加延迟。核心区分：DLSS 不是扩散——没有噪声时间步、反向迭代去噪或 CFG 采样轨迹；只是前馈重建/插帧，依赖游戏引擎缓冲。中部三件可迁移：高置信静态区用便宜确定性几何 warp/累积；时序反馈与置信度；不每帧全量重算。三条红线：不产生新视角、输入合同不同、插帧不能修缺失车体/遮挡。底部落点：DriveRender 的 warp+pixel detailer/refiner 思路，不是替代几何或扩散。",
    sources="notes/pixel_diffusion.md §6；NVIDIA DLSS 4 ADLR 报告/技术博客/SDK 指南快照（vendor）",
    evidence="厂商技术报告 + 本地资料快照；未独立测速",
    core="DLSS = 前馈时空重建 + 帧插值；借 warp/累积/轻细节器，不借它的输入合同",
    source_note="SR/RR 与 MFG 的输入合同、4×/2×/5×/6× 与 FP8 等数字来自 notes/pixel_diffusion.md §6 的 NVIDIA 官方快照；均标为厂商报告。",
)
register(
    "13", file="13-current-vs-target.svg", height=950,
    title="从 V15/V21 到可训练架构：钱花在“重复算的条件”，不是第 23 个头",
    subtitle="V15 两步对同一窗口的 15 个潜帧全量前向两次；可分离假设则把 H/G/R 编码一次，只让 Z 每步进轻解码器。",
    desc="当前架构与目标假设的对照。顶部现状：V15 是 Wan 1.3B、30 层主干，在两步 Euler 的每一步都对整个窗口（H×3、G×5、R×2、Z×5，共 15 个潜帧，约 23,400 token）全量前向；V21 仅在冻结主干上加三个线性岭回归残差头，每个 98,304 参数，合计 294,912，约为 1.493B 主干的 0.02%（V20 单头 98,304），全部冻结。中部四个目标阶段（全是待测假设）：A 给 V15 主干接整层 attention/FFN LoRA 的 flow-map 适配器（2 NFE 或 n≤4；PSR 2→1；两步教师）+ 自历史 rollout；B 可分离上下文编码器每窗口一次处理 H/G/R 与几何射线并缓存 KV，轻去噪 decoder 只对 Z 每步运行；C latent 后接小规模时序像素细节器，先轻后被 PiD 式全解码器后置；D 因果 KV/长状态与滚动窗口。底部算账：现状 C_now=NFE×(H+G+R+Z)=2×15=30 个全主干潜帧；假设 C_target=1×Enc(H+G+R,rays,KV)+NFE×Dec(Z)。以 30/16 层、n=4 仅作层-潜帧粗算：900→620，不是实测加速；条件 token、VAE 解码另计。右侧闸门：G0 计时→G1 LoRA→G2 PSR+自历史→G3 像素细节器→G4 可分离 SCD；未过闸不换主干。",
    sources="DriveRender paper.pdf §3.3–3.4/App.B–C · 本地 V15/V21 记录；Waypoint-2 SCD；GenOne；notes/one_step.md §6",
    evidence="现状数字来自官方/本地记录；目标架构是假设，未测得加速",
    core="别再加第 23 个头：把窗口级 H/G/R 条件算一次，让 Z 逐步进入轻解码器",
    source_note="现状 token/头参数与 V15/V21 架构来自 DriveRender 与本地版本记录；目标架构/层-潜帧粗算为本文假设，明确不是 FLOPs 或端到端时延实测。",
)
register(
    "14", file="14-roadmap.svg", height=960,
    title="训练路线图：先证明可训练，再换架构",
    subtitle="G0 零训练基线 → G1 LoRA 流匹配 → G2 PSR/自历史 → G3 像素细节器 → G4 可分离 SCD → G5 类 Tesla 在线；每道闸先写停止线。",
    desc="六道训练闸门。G0 零训练：先量当前 V15/V21 的端到端时间、峰值显存与质量基线；问题、数据、训练、验收、停止线均是 0 训练 profiling。G1 可训练性：冻结 VAE/文本，只训 V15 的多层 LoRA，用真实目标视角做流匹配，留出路线多 seed，验收要求稳定改善且 3060 12GB 可训练；否则停。G2 一步/自历史：把 PSR Eq.9 的两步净位移当教师目标，区分首窗/续窗，加入学生自历史 rollout，同算力 A/B。G3 像素域：冻结 V15 latent/输出，在高置信静态区安全 warp 上用真实目标训练小规模时序像素细节器；验收 LPIPS/MAE/闪烁/端到端时延；若只变锐却几何变差就停。G4 可分离 SCD：仅当 G1–G3 有正信号后，重训编码器/解码器并缓存 KV；验收端到端毫秒与质量；只少 NFE 不算。G5 类 Tesla 在线：只做上一窗生成潜变量重加噪续接的零训练对照与多卡流式研究，不把 36fps 当延迟。底部“不做的顺序”：不再加岭回归头、不做冻结残差注入、没有双向教师不做 DMD、不从零全像素视频扩散、不声称 36fps。数据许可先审。",
    sources="RTX 3060 12GB 本地约束 · V15/V21 记录 · 本地 training notes；gates 为研究计划（预算为建议，非论文数据）",
    evidence="计划 / 门槛建议，不是已完成结果；数据许可先审",
    core="六道闸门：先量基线、再证可训练、再改架构；每道闸都先写停止线",
    source_note="预算天数为团队建议而非论文或实测数据；所有验收指标均为需预先注册的研究门槛，V22 首步残差注入阴性教训来自本地报告。",
)
register(
    "15", file="15-evidence-ledger.svg", height=950,
    title="证据台账：哪些是论文事实，哪些是代码事实，哪些还只是方向",
    subtitle="13 篇本地 PDF、16 个 GitHub 仓库审计、DLSS 厂商资料与本地测量：每一种证据单独记账。",
    desc="证据台账。左上把 13 篇本地 PDF 分为三组：一步/蒸馏（MeanFlow 2505.13447、iMF 2512.02012、AnyFlow 2605.13724、AnyFlow 2.0 2612.05524、FlashRender 2609.03563）；驾驶世界（Waypoint-2 2612.08135、GenOne 2611.41524）；像素空间（PixelFlow 2504.07963、JiT 2511.13720、PixelDiT 2511.20645、DiP 2511.18822、Pixel Mean Flows 2601.22158、PiD 2605.23902）。DLSS 是网页快照（6 个 HTML）与 SDK PDF（2 个），厂商资料，不计入 13 篇 arXiv。右上仓库状态：AnyFlow 1.0/2.0 官方代码 + HF LoRA；FlashRender 官方代码 + 3 个 HF checkpoint；PixelFlow/JiT/PixelDiT/DiP/pMF/PiD 官方代码与权重可查（许可各异）；GenOne 只有 README、coming soon；Waypoint-2 链接的 world_engine 是 Waypoint-1.5；Tesla 无资产。下方列出硬件门槛（AnyFlow 2.0 16×GB200、FlashRender 8×RTX PRO 6000 约两周、Waypoint-2 声称 3060 11.72fps 无代码、没有旗舰训练可放进 12GB 3060），以及笔记目录路径、SHA-256 前缀、计数与“未调用外部 LLM”。顶部徽章图例区分同行评审（未核实）、预印本、厂商声称、代码核查、本地实测。",
    sources="docs/training/papers/（13 PDF）· docs/training/notes/（4 MD + 4 JSON + web/）· repos 审计 2026-12-20 · 本地 V15/V21",
    evidence="台账快照 2026-12-20；未调用外部 LLM",
    core="论文事实、代码事实、厂商声称、本地实测分栏记账；来源可回查",
    source_note="PDF 清单与仓库状态来自 docs/training 快照；哈希为 notes 目录 JSON/MD 的 SHA-256 前缀（生成时本地计算）；未调用外部 LLM API。",
)


# ===========================================================================
# 01 · 阅读地图
# ===========================================================================
@builder("01")
def build_01() -> str:
    p = Plate(dict(PLATES["01"], kicker="DRIVERENDER TRAINING ATLAS · 图 01 · 15", num="01"))
    lanes = [
        ("01", "目标锚点", "目标 / 参数", C["cobalt"], C["cobalt"],
         "V15 两步质量锚点：官方 1.3B 权重，不训练新权重。V21 在冻结主干上只加 3 个线性岭回归残差头；V20 单头 98,304 参数，V21 三头 294,912 参数 ≈ 0.02% × 1.493B 主干。",
         C["paper"], C["ink"], C["cobalt"]),
        ("02", "一步流与蒸馏", "平均速度 → 分布", C["amber"], C["amber"],
         "MeanFlow → iMF → AnyFlow → AnyFlow 2.0 → FlashRender：平均速度、v-loss 与引导内化、任意步 flow map + on-policy DMD、状态对齐 DTR，走到相机条件先修（RETA）。",
         C["paper"], C["ink"], C["amber"]),
        ("03", "驾驶世界模型", "工程 / 在线", C["cobalt"], C["cobalt"],
         "Waypoint-2：SCD 重编码器每 latent 帧一次、轻去噪器每步；GenOne：共享场景 token，再按相机射线解码；Tesla Reality View：只有厂商陈述，未独立验证。",
         C["paper"], C["ink"], C["navy"]),
        ("04", "像素与 DLSS", "架构 / 重采样", C["acid_d"], C["acid_d"],
         "PixelFlow · JiT · PixelDiT · DiP · Pixel Mean Flows · PiD。DLSS 是时空重建 / 插帧，依赖低分渲染帧、深度、运动矢量；它不是扩散模型。",
         C["paper"], C["ink"], C["acid_d"]),
        ("05", "证据台账", "PDF / 仓库 / 版本", C["acid_d"], C["acid"],
         "13 篇本地 PDF（以 arXiv 预印本为主） · 16 个 GitHub 仓库开源审计 · 官方 DriveRender 论文与代码。快照与哈希截至 2026-12-20；未调用外部 LLM。",
         C["navy"], C["on_dark"], C["acid"]),
    ]
    lane_y0, lh, gap = 124, 108, 9
    for i, (no, name, sub, accent, badge_fill, body, bg, body_fill, edge) in enumerate(lanes):
        y = lane_y0 + i * (lh + gap)
        dark = bg == C["navy"]
        p.panel(44, y, 760, lh, fill=bg, stroke=edge if not dark else C["navy"],
                rx=12, accent=accent, bar="left", shadow=not dark)
        p.circle(70, y + 25, 14, badge_fill if not dark else C["acid"])
        p.text(70, y + 25 - 6.2, no, size=11.4, fill=C["white"] if not dark else C["ink"],
               weight=800, anchor="middle", mono=True)
        p.text(94, y + 12, name, size=14.2, fill=C["white"] if dark else C["ink"],
               weight=800, maxw=92)
        p.text(94, y + 38, sub, size=10.5, fill=C["on_dark_muted"] if dark else C["muted"],
               weight=600, maxw=96)
        p.line(186, y + 14, 186, y + lh - 14, C["on_dark_muted"] if dark else C["line"], .9, opacity=.75)
        p.text(200, y + 15, body, size=11.4, fill=body_fill, maxw=584, lh=16.5,
               box=(196, y + 9, 592, lh - 18), max_lines=5)
    card_x, card_w = 834, 402
    rec = [
        ("Q", "量化基线", C["cobalt"],
         "先量当前运行时：V15 两步 + V21 输出头，同 seed、同历史、同场景、同尺寸。没有端到端计时与峰值显存，就不声称加速。", 124),
        ("S", "状态对齐", C["amber"],
         "把 PSR Eq.9 当输出头监督；先做冻结教师两步→学生一步的目标回归，再评估学生自历史 rollout。不要先堆曲率头容量。", 271),
        ("P", "像素精修", C["acid_d"],
         "冻结 V15 latent / 输出，后接小规模时序像素细节器。先试高置信静态区的安全几何 warp + 残差精修；PiD 式全解码器后置。", 418),
        ("A", "可分离架构", C["navy"],
         "把窗口级 H/G/R 上下文算一次并缓存 KV，让 Z 只进轻去噪器。这是重训级假设：先过 G0–G3 闸门，再谈换主干。", 565),
    ]
    for code, title, accent, body, y in rec:
        p.panel(card_x, y, card_w, 135, fill=C["paper"], stroke=accent, rx=12, accent=accent,
                bar="left", shadow=True, sw=1.2)
        p.text(card_x + 20, y + 12, f"{code} / {title}", size=15.5, fill=C["ink"],
               weight=800, maxw=300)
        p.rect(card_x + card_w - 33, y + 13, 18, 18, accent, rx=4.5)
        p.path(f"M {card_x + card_w - 28} {y + 25} l 4 -5 l 4 5", stroke=C["white"], sw=1.5)
        p.text(card_x + 20, y + 39, body, size=10.9, fill=C["ink"], maxw=360, lh=15.2,
               box=(card_x + 12, y + 34, card_w - 24, 95), max_lines=5)
    lane_centers = [124 + i * 117 + 54 for i in range(5)]
    card_centers = [124 + i * 147 + 67.5 for i in range(4)]
    conns = [
        (lane_centers[0], card_centers[0], C["cobalt"], 3.4),
        (lane_centers[1], card_centers[1], C["amber"], 3.9),
        (lane_centers[3], card_centers[2], C["acid_d"], 4.4),
        (lane_centers[2], card_centers[3], C["navy"], 4.8),
    ]
    for sy, ty, col, dur in conns:
        d = f"M 804 {sy:g} C 824 {sy:g} 814 {ty:g} {card_x - 1} {ty:g}"
        p.arrow(d=d, color=col, sw=1.9, dur=dur)
        p.motion_dot(d, color=col, dur=dur + .7, r=3.2)
    p.panel(44, 716, 856, 154, fill=C["paper"], stroke=C["line"], accent=C["red"], rx=12)
    p.text(62, 729, "证据强度阶梯 ↑", size=13.5, fill=C["ink"], weight=800)
    p.text(230, 732, "左低右高：越高，越能支撑“我们该训练什么”的动作", size=10.7,
           fill=C["muted"], weight=500, maxw=520)
    blocks = [
        (64, 780, 56, C["red_l"], C["red"], C["red_d"], "厂商声称", "帖子 / 发布说明；无独立测量，不等于实测。"),
        (270, 768, 68, C["cobalt_l"], C["cobalt"], C["cobalt_d"], "预印本", "论文自报；先核对页码、口径、限制。"),
        (476, 756, 80, C["paper2"], C["ink"], C["ink"], "代码核查", "仓库树 / README / LICENSE / 权重 HEAD，可复核。"),
        (682, 742, 94, C["acid_l"], C["acid_d"], C["acid_d"], "本地实测", "同 seed、同协议、同预算的 A/B 对照才算。"),
    ]
    for bx, by, bh, fill, stroke, fg, title, body in blocks:
        p.rect(bx, by, 194, bh, fill, stroke, 1.05, 9)
        p.rect(bx, by, 5, bh, stroke, rx=2)
        p.text(bx + 14, by + 7, title, size=11.6, fill=fg, weight=800, maxw=164)
        p.text(bx + 14, by + 25, body, size=10.5, fill=C["ink"], maxw=164, lh=13.8,
               box=(bx + 8, by + 4, 178, bh - 8), max_lines=4)
    lad_d = "M 64 848 H 860"
    p.arrow(d=lad_d, color=C["muted"], sw=1.5, flow=True, dur=4.2)
    p.motion_dot(lad_d, color=C["red"], dur=5.4, r=3.0)
    p.panel(912, 716, 324, 154, fill=C["navy"], stroke=C["navy"], accent=C["acid"], rx=12)
    p.text(930, 729, "读图顺序", size=13.5, fill=C["white"], weight=800)
    p.rect(930, 750, 30, 3, C["acid"], rx=1.5)
    p.text(930, 761, "01 地图 → 02–05 一步流 → 06–08 驾驶世界 → 09–12 像素 / DLSS → 13–15 架构、路线图、台账。右侧 Q/S/P/A 是待验证建议，不是已测结论。",
           size=10.7, fill=C["on_dark"], maxw=288, lh=15.5, box=(922, 758, 304, 104), max_lines=6)
    p.pulse(1207, 740, C["acid"], r=3.4)
    return p.render()


# ===========================================================================
# 02 · MeanFlow 恒等式
# ===========================================================================
@builder("02")
def build_02() -> str:
    p = Plate(dict(PLATES["02"], kicker="DRIVERENDER TRAINING ATLAS · 图 02 · 15", num="02"))
    p.panel(44, 124, 732, 342, fill=C["navy"], stroke=C["navy"], rx=14,
            accent=C["amber"], bar="top", shadow=True)
    p.text(62, 137, "轨迹几何：v 是切线，u 是弦", size=15.0, fill=C["white"], weight=800, maxw=390)
    p.text(758, 140, "示意，非数值轨迹", size=10.6, fill=C["on_dark_muted"],
           weight=600, anchor="end")
    p.rect(60, 166, 388, 34, C["navy2"], C["cobalt"], .9, 8, opacity=.94)
    p.text(72, 173, "u(z_t,r,t) = 1/(t−r) · ∫[r→t] v(z_τ,τ) dτ", size=12.3,
           fill=C["on_dark"], weight=600, maxw=364, mono=True)
    curve = "M 112 378 C 220 420 278 362 360 350 C 478 330 540 314 662 208"
    p.path(curve, stroke=C["cobalt_m"], sw=2.6, opacity=.92)
    chord = "M 112 378 L 662 208"
    p.arrow(d=chord, color=C["amber"], sw=2.5, dur=3.6, flow=True)
    p.motion_dot(chord, color=C["amber"], dur=4.4, r=3.6)
    p.arrow([(112, 378), (164, 399)], color=C["acid"], sw=2.4, dur=3.0)
    p.arrow([(360, 350), (414, 341)], color=C["acid"], sw=2.4, dur=3.0)
    p.arrow([(662, 208), (698, 178)], color=C["acid"], sw=2.4, dur=3.0)
    for cx, cy, col in [(112, 378, C["amber"]), (360, 350, C["cobalt_m"]), (662, 208, C["amber"])]:
        p.circle(cx, cy, 5.0, C["navy"], col, 2.0)
    p.text(80, 340, "z_t", size=13.0, fill=C["white"], weight=800, mono=True)
    p.text(338, 370, "z_τ", size=13.0, fill=C["white"], weight=800, mono=True)
    p.text(672, 199, "z_r", size=13.0, fill=C["white"], weight=800, mono=True)
    p.text(169, 394, "v", size=13.2, fill=C["acid"], weight=800)
    p.text(419, 333, "v", size=13.2, fill=C["acid"], weight=800)
    p.text(704, 171, "v", size=13.2, fill=C["acid"], weight=800)
    p.text(78, 296, "z_t 带噪，z_r 指向干净数据；u 把整段位移压成一个向量。", size=10.7,
           fill=C["on_dark_muted"], maxw=470)
    p.text(62, 440, "切线 = 瞬时速度 v；弦 = 平均速度 u；积分沿 t 从 r 到 t。", size=10.6,
           fill=C["on_dark_muted"], maxw=660)
    p.pulse(360, 350, C["acid"], r=3.0)
    p.panel(790, 124, 446, 238, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            bar="top", shadow=True)
    p.text(808, 137, "能训的恒等式：沿轨迹对 u 求导", size=13.8, fill=C["white"],
           weight=800, maxw=406)
    p.text(808, 160, "MeanFlow Identity · 把未知的 du/dt 变成网络自己的 JVP", size=10.6,
           fill=C["amber_m"], weight=600, maxw=410)
    p.line(808, 183, 1216, 183, C["navy2"], 1.2)
    p.text(808, 193, "u = v − (t−r) · du/dt", size=18.0, fill=C["acid"], weight=800,
           maxw=404, mono=True)
    p.text(808, 227, "du/dt = ∂_z u · v + ∂_t u", size=15.2, fill=C["on_dark"],
           weight=700, maxw=404, mono=True)
    p.text(808, 254, "= JVP_u(z_t,r,t ; v,0,1)", size=14.3, fill=C["on_dark"],
           weight=600, maxw=404, mono=True)
    p.text(808, 286, "切向量 (v,0,1)：对 z 的方向导数取 v，对 t 取 1。JVP 前向算一次；stop-grad 让目标支路不进二阶图。",
           size=10.7, fill=C["on_dark_muted"], maxw=404, lh=14.6,
           box=(802, 282, 422, 68), max_lines=4)
    p.pulse(1189, 211, C["acid"], r=3.0)
    p.arrow([(1013, 362), (1013, 372)], color=C["amber"], sw=1.8, flow=False, end=True)
    p.panel(790, 372, 446, 94, fill=C["amber_l"], stroke=C["amber"], accent=C["amber"],
            rx=11, bar="left")
    p.text(808, 381, "Stop-grad 训练目标（sg = 停止梯度）", size=11.4, fill=C["amber_d"],
           weight=800, maxw=406)
    p.text(808, 400, "L(θ) = E ‖ u_θ(z_t,r,t) − sg[ u_tgt ] ‖²₂", size=11.6,
           fill=C["ink"], weight=700, maxw=406, mono=True)
    p.text(808, 420, "u_tgt = v_t − (t−r)(v_t ∂_z u_θ + ∂_t u_θ)", size=11.3,
           fill=C["ink"], weight=600, maxw=406, mono=True)
    p.text(808, 441, "目标也由网络 rollout，但 sg 截断目标支路；θ 只通过预测 u_θ 回传。",
           size=10.5, fill=C["muted"], maxw=406)
    p.panel(44, 478, 732, 146, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(62, 489, "不是把两步 Euler 硬焊成一步，而是换监督对象", size=13.4, fill=C["ink"],
           weight=800, maxw=600)
    p.tag(728, 488, "1-NFE", kind="preprint", anchor="end", h=21)
    p.text(62, 516, "• 两步硬焊：沿同一路径锚定两段 Euler；离散误差、条件漂移与累计误差仍在。", size=11.0,
           fill=C["ink"], maxw=322, lh=15.4)
    p.text(62, 554, "• MeanFlow：u_θ(z_t,r,t) 直接回归整段弦位移；一步 z_r = z_t − (t−r)u_θ。", size=11.0,
           fill=C["ink"], maxw=322, lh=15.4)
    p.line(393, 510, 393, 610, C["line2"], 1.0)
    p.text(408, 514, "CFG 烘焙：训练时把 CFG 混合速度场当作新的真值场，学它的平均速度 u_cfg。", size=11.0,
           fill=C["ink"], maxw=348, lh=15.4)
    p.text(408, 554, "所以 1-NFE 已经含 guidance；不是推理时白送两次条件前向。iMF 把监督改写成 v-loss，并保留 guidance 条件。", size=11.0,
           fill=C["ink"], maxw=348, lh=15.4, box=(400, 506, 364, 106), max_lines=4)
    p.panel(44, 636, 732, 100, fill=C["navy"], stroke=C["navy"], accent=C["amber"],
            rx=12, bar="left")
    p.text(62, 646, "成本与可用性：从零训练 ≠ 给我们一个可复制的 3060 配方", size=12.5,
           fill=C["white"], weight=800, maxw=650)
    cost_cols = [
        (62, 176, "676M / 610M", C["acid"], "DiT-XL / iMF-XL 参数量；240 / 800 epoch 级"),
        (270, 220, "JAX / TPU", C["white"], "ImageNet-256 从零；批 256–1024；论文未报 TPU 数"),
        (524, 232, "≠ 3060 配方", C["amber"], "不可直接复刻完整训练；只借目标/诊断视角"),
    ]
    for cx, cw, big, bcol, small in cost_cols:
        p.text(cx, 674, big, size=18.2, fill=bcol, weight=800, maxw=cw, mono=True)
        p.text(cx, 701, small, size=10.6, fill=C["on_dark_muted"], maxw=cw, lh=13.8)
    p.panel(44, 748, 732, 116, fill=C["paper2"], stroke=C["line"], rx=12)
    p.text(62, 760, "读图要点", size=12.2, fill=C["cobalt_d"], weight=800)
    p.text(62, 781, "① 平均速度是弦，瞬时速度是切线；u 学的是整段位移，不是单点方向。", size=10.8,
           fill=C["ink"], maxw=690)
    p.text(62, 803, "② iMF 用 v-loss 回归网络无关的 ε−x，并把 guidance 变成条件；仍是从零训练方法。", size=10.8,
           fill=C["ink"], maxw=690)
    p.text(62, 825, "③ V15/V21 不是 MeanFlow：V21 只是冻结主干上的线性岭回归头；不能把论文结果说成本地成绩。", size=10.8,
           fill=C["ink"], maxw=690)
    p.panel(790, 478, 446, 386, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(808, 488, "同一张 ImageNet-256 考卷：原始 MeanFlow vs iMF", size=13.0,
           fill=C["ink"], weight=800, maxw=410)
    p.text(808, 511, "1-NFE FID↓ · 作者自报；均从零训练，类别条件，不是本地复现", size=10.5,
           fill=C["muted"], maxw=410)
    comps = [
        (534, C["cobalt_l"], C["cobalt"], "原始 MeanFlow", "从零 / u-pred",
         "DiT-XL 676M · 240 ep · batch 256", "3.43", C["ink"]),
        (614, C["acid_l"], C["acid_d"], "iMF", "v-loss + in-context",
         "iMF-XL 610M · 800 ep · guidance 内化", "1.72", C["acid_d"]),
    ]
    for yy, fill, stroke, name, tag, detail, fid, fidcol in comps:
        p.rect(806, yy, 414, 70, fill, stroke, 1.05, 10)
        p.text(820, yy + 9, name, size=15.2, fill=C["ink"], weight=800, maxw=250)
        p.text(820, yy + 33, tag, size=10.9, fill=stroke, weight=700, maxw=250)
        p.text(820, yy + 51, detail, size=10.5, fill=C["muted"], maxw=280)
        p.text(1210, yy + 8, fid, size=28.0, fill=fidcol, weight=800, anchor="end", mono=True)
        p.text(1210, yy + 46, "1-NFE FID", size=10.5, fill=C["muted"], weight=600, anchor="end")
    p.rect(806, 696, 414, 64, C["paper2"], C["line"], .95, 9)
    p.text(820, 705, "改写读法", size=11.2, fill=C["cobalt_d"], weight=800)
    p.text(820, 723, "原始 MF 回归 u；iMF 改写为 v-loss：V_θ=u_θ+(t−r)JVP_sg，目标是网络无关的 v。", size=10.5,
           fill=C["ink"], maxw=386, lh=14.0, box=(812, 702, 402, 52), max_lines=3)
    p.text(808, 773, "成本：从零 676M / 610M；JAX/TPU；非 3060 完整训练配方。", size=10.8,
           fill=C["ink"], weight=600, maxw=410)
    p.text(808, 798, "对 3060：只借“区间净位移/平均速度”的监督视角，做冻结主干上的小规模头与消融。", size=10.8,
           fill=C["amber_d"], weight=700, maxw=410, lh=14.0)
    return p.render()


# ===========================================================================
# 03 · 一步/少步蒸馏谱系
# ===========================================================================
@builder("03")
def build_03() -> str:
    p = Plate(dict(PLATES["03"], kicker="DRIVERENDER TRAINING ATLAS · 图 03 · 15", num="03"))
    # root
    p.rect(274, 124, 304, 44, C["navy"], C["navy"], 11, rx=11)
    p.text(426, 136, "Flow Matching：学瞬时速度 v", size=14.6, fill=C["white"],
           weight=800, anchor="middle")
    p.text(594, 136, "起点", size=10.7, fill=C["acid"], weight=800, anchor="end")
    d_root = "M 426 168 C 426 187 136 181 136 203"
    p.arrow(d=d_root, color=C["cobalt"], sw=1.9, dur=3.2)
    p.motion_dot(d_root, color=C["cobalt"], dur=4.2, r=3.2)
    row1 = [
        ("MeanFlow", "平均速度 u；1-NFE from scratch", "监督：平均速度", C["cobalt_l"], C["cobalt"], C["cobalt_d"]),
        ("iMF", "v-loss；in-context；guidance 条件", "从零训练 · 改进 MeanFlow", C["amber_l"], C["amber"], C["amber_d"]),
        ("AnyFlow", "任意步 flow map + on-policy DMD", "Stage 2 需冻结 real-score 教师", C["paper"], C["cobalt"], C["cobalt_d"]),
        ("AnyFlow 2.0", "DTR 同状态：曲率头 + fake score", "16×GB200 · 仅系统评 4-NFE", C["acid_l"], C["acid_d"], C["acid_d"]),
    ]
    xs = [44, 242, 440, 638]
    for i, (name, body, foot, fill, stroke, fg) in enumerate(row1):
        x = xs[i]
        p.panel(x, 204, 184, 78, fill=fill, stroke=stroke, rx=10, accent=stroke,
                bar="top", shadow=False, sw=1.1)
        p.text(x + 12, 214, name, size=14.2, fill=C["ink"], weight=800, maxw=160)
        p.text(x + 12, 236, body, size=10.6, fill=C["ink"], maxw=160, lh=13.4,
               box=(x + 6, 231, 172, 42), max_lines=3)
        p.text(x + 12, 267, foot, size=10.5, fill=fg, weight=700, maxw=160)
        if i < 3:
            p.arrow([(x + 184, 243), (xs[i + 1] - 1, 243)], color=C["muted"], sw=1.6,
                    dur=2.6 + i * .3)
    # influences to FlashRender
    p.arrow(d="M 334 282 C 334 296 256 292 256 305", color=C["amber"], sw=1.8, dur=3.5)
    p.arrow(d="M 532 282 C 532 296 318 292 318 305", color=C["cobalt"], sw=1.8, dur=4.0)
    # row2: FlashRender and DriveRender
    p.panel(44, 306, 382, 92, fill=C["paper"], stroke=C["acid_d"], accent=C["acid_d"],
            rx=10, bar="left", shadow=True, sw=1.15)
    p.text(62, 315, "FlashRender：相机条件先修，再蒸馏", size=13.2, fill=C["ink"],
           weight=800, maxw=300)
    p.tag(411, 313, "4 步", kind="local", anchor="end", h=20, size=10.5)
    p.text(62, 336, "Stage 1 RETA（源特征↔GT 目标 VGGT，降曲率）→ Stage 2 iMF/MeanFlow v-loss + 引导 ω=5 → Stage 3 固定 4 步 on-policy flow-map + DMD + 0.03 GAN。",
           size=10.6, fill=C["ink"], maxw=350, lh=14.2, box=(54, 331, 364, 62), max_lines=4)
    p.panel(442, 306, 392, 92, fill=C["paper"], stroke=C["amber"], accent=C["amber"],
            rx=10, bar="left", shadow=True, sw=1.15)
    p.text(460, 315, "DriveRender：PSR Eq.9 / DMD Eq.10（独立支线）", size=12.8,
           fill=C["ink"], weight=800, maxw=356)
    p.text(460, 336, "PSR：冻结教师两步净位移 → 学生一步端点（无需 JVP）。DMD：自回归 rollout 的分布匹配，需双向教师 + 辅助去噪器。本地 V15/V21 不在同一训练层级。",
           size=10.6, fill=C["ink"], maxw=354, lh=14.2, box=(452, 331, 372, 62), max_lines=4)
    # recipe cards
    recipes = [
        ("AnyFlow 1.0", "完整训练：8×H100 计时", C["cobalt"], C["paper"],
         "256K 条合成 prompt–video（Wan2.1 14B 造）；LoRA r=256。Stage 1 前向 flow-map；Stage 2 on-policy DMD。"),
        ("AnyFlow 2.0", "16×GB200", C["amber"], C["paper"],
         "Wan 14B 1000 iter ≈ 8.0h；FLUX 约 3.4h。曲率头 K=128 + 在线 fake score；DTR 不是给冻结输出头做小修小补。"),
        ("FlashRender", "8×RTX PRO 6000 · 约 2 周", C["acid_d"], C["paper"],
         "20k + 20k + 5k iter；81 帧 480×832。VGGT 目标特征、冻结教师、fake-score 与判别器多角色同时占卡。"),
    ]
    for i, (name, tagtxt, accent, fill, body) in enumerate(recipes):
        x = 44 + i * 265
        p.panel(x, 414, 256, 210, fill=fill, stroke=accent, rx=11, accent=accent,
                bar="top", shadow=True)
        p.text(x + 15, 428, name, size=14.2, fill=C["ink"], weight=800, maxw=226)
        p.tag(x + 15, 454, tagtxt, fill=C["chip"], fg=C["ink"], stroke=C["line"], h=21,
              size=10.5)
        p.text(x + 15, 490, body, size=10.7, fill=C["ink"], maxw=226, lh=15.2,
               box=(x + 8, 484, 240, 132), max_lines=7)
    # right axes
    p.panel(850, 124, 386, 154, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(864, 137, "轴 1 · 监督对象：复制哪条轨迹？", size=12.8, fill=C["ink"],
           weight=800, maxw=352)
    cells = [
        ("端点 endpoint", "PSR：两步净位移 → 一步", C["cobalt_l"], C["cobalt"]),
        ("平均速度 u", "MeanFlow / iMF 学弦位移", C["cobalt_l"], C["cobalt"]),
        ("全轨迹 flow", "AnyFlow 学任意区间 flow map", C["paper2"], C["line"]),
        ("分布 distribution", "DMD / DTR / GAN 纠偏", C["amber_l"], C["amber"]),
    ]
    for i, (k1, k2, fill, stroke) in enumerate(cells):
        cx = 864 + (i % 2) * 183
        cy = 165 + (i // 2) * 36
        p.rect(cx, cy, 175, 32, fill, stroke, .85, 7)
        p.text(cx + 8, cy + 4, k1, size=10.8, fill=C["ink"], weight=800, maxw=160)
        p.text(cx + 8, cy + 17, k2, size=10.5, fill=C["muted"], maxw=160)
    p.text(864, 243, "同一方法可叠加多种监督；轴只标注其主监督对象。", size=10.5,
           fill=C["muted"], maxw=352)
    p.panel(850, 288, 386, 170, fill=C["paper"], stroke=C["line"], accent=C["amber"],
            rx=12, bar="top", shadow=True)
    p.text(864, 301, "轴 2 · 原教师 / JVP / 额外网络？", size=12.8, fill=C["ink"],
           weight=800, maxw=352)
    axis2 = [
        (326, "原教师：MeanFlow/iMF 从零、不需要外部教师；AnyFlow Stage 2、AnyFlow 2.0、FlashRender、DriveRender DMD 需要冻结教师。", C["cobalt"]),
        (365, "JVP：MeanFlow/iMF/pMF 显式；AnyFlow 1/2 与 FlashRender 用中心有限差分；DriveRender PSR 不用。", C["amber"]),
        (404, "额外网络：AnyFlow 2.0 有曲率头 + fake score；FlashRender 有 fake-score + 判别器；DriveRender DMD 需辅助去噪器。", C["acid_d"]),
    ]
    for yy, txt, col in axis2:
        p.rect(864, yy + 2, 3, 41, col, rx=1.5)
        p.text(874, yy, txt, size=10.6, fill=C["ink"], maxw=342, lh=13.9,
               box=(862, yy - 2, 360, 56), max_lines=3)
    p.panel(850, 468, 386, 150, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=12, bar="top")
    p.text(866, 481, "轴 3 · 训练算力：从零单网到多卡多角色", size=12.8,
           fill=C["white"], weight=800, maxw=350)
    axis3 = [
        (506, "单网从零：676M / 610M，JAX/TPU，600–800 epoch 级。", C["acid"]),
        (535, "全模型多角色：AnyFlow 1.0 8×H100；FlashRender 8×RTX PRO 6000 × 约 2 周。", C["amber_m"]),
        (575, "放大：AnyFlow 2.0 16×GB200；GenOne 384 加速器；都不属于 3060 12GB 的训练。", C["on_dark"]),
    ]
    for yy, txt, col in axis3:
        p.rect(866, yy + 3, 3, 28, col, rx=1.5)
        p.text(876, yy, txt, size=10.6, fill=col, maxw=340, lh=13.9,
               box=(864, yy - 2, 356, 47), max_lines=3)
    # bottom callout
    p.panel(44, 642, 1192, 226, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=14, bar="top", shadow=True)
    p.text(64, 658, "越强的蒸馏", size=25.5, fill=C["white"], weight=800)
    p.text(64, 694, "≠ 越适合我们的", size=23.0, fill=C["white"], weight=800, maxw=340)
    p.text(64, 727, "冻结 V21 头", size=25.5, fill=C["acid"], weight=800)
    p.rect(64, 764, 50, 4, C["amber"], rx=2)
    p.text(64, 779, "V21 便宜、可复现；完整蒸馏配方并不因此变得可承受。", size=10.7,
           fill=C["on_dark_muted"], maxw=336, lh=14.2)
    cols = [
        ("先看监督信号", C["acid"],
         "V21 只拟合输出层岭回归；无 JVP、无外部教师、无 DMD、不更新主干。强项是成本低、可复查，不是方法先进。"),
        ("只借可检查的结构", C["amber_m"],
         "PSR 的“两步净位移→一步”可做输出头小消融；AnyFlow 2.0 提醒：没有分布纠正时，曲率头单独配 VR 反而更差（12.82 vs 10.46）。"),
        ("上完整配方的门槛", C["white"],
         "AnyFlow 1/2 与 FlashRender 需要冻结教师、额外网络与多卡。先过 G1（真实目标视角 LoRA 可训练性）；没有正信号，不启动全量复刻。"),
    ]
    for i, (title, col, body) in enumerate(cols):
        x = 434 + i * 264
        p.rect(x, 660, 246, 186, C["navy2"], C["navy2"], 10, rx=10)
        p.rect(x + 12, 674, 24, 3, col, rx=1.5)
        p.text(x + 14, 686, title, size=12.0, fill=col, weight=800, maxw=218)
        p.text(x + 14, 712, body, size=10.8, fill=C["on_dark"], maxw=218, lh=15.0,
               box=(x + 8, 706, 230, 132), max_lines=8)
    p.pulse(1185, 668, C["acid"], r=3.0)
    return p.render()


# ===========================================================================
# 04 · AnyFlow 2.0 DTR
# ===========================================================================
@builder("04")
def build_04() -> str:
    p = Plate(dict(PLATES["04"], kicker="DRIVERENDER TRAINING ATLAS · 图 04 · 15", num="04"))
    # left top: curvature head
    p.panel(44, 124, 748, 450, fill=C["navy"], stroke=C["navy"], accent=C["amber"],
            rx=14, bar="top", shadow=True)
    p.text(62, 137, "A / 连续曲率头：一次主干评估，读出任意 q 的整段速度", size=14.8,
           fill=C["white"], weight=800, maxw=700)
    p.text(62, 160, "K=128 个固定三角速度基；论文配置每个 transition 用 2 个查询 q1、q2，共用同一个 hθ。",
           size=10.7, fill=C["on_dark_muted"], maxw=704)
    nodes = [
        (68, 116, "输入", "x_t, t, r, c", C["cobalt_m"]),
        (214, 198, "共享主干 F_θ", "h_θ = F_θ(x_t,t,r,c)", C["acid"]),
        (444, 320, "K=128 个速度基", "b_{θ,k}=H_{θ,k}(h_θ)；各 q 经 φ_k(q) 加权", C["amber_m"]),
    ]
    for nx, nw, title, sub, col in nodes:
        p.rect(nx, 184, nw, 50, C["navy2"], col, 1.0, 8)
        p.text(nx + 12, 191, title, size=12.0, fill=C["white"], weight=800, maxw=nw - 24)
        p.text(nx + 12, 212, sub, size=10.6 if nw > 180 else 10.8,
               fill=C["on_dark_muted"], maxw=nw - 22, mono=(nw <= 116))
    p.arrow([(184, 209), (213, 209)], color=C["acid"], sw=1.8, dur=2.8)
    p.arrow([(412, 209), (443, 209)], color=C["acid"], sw=1.8, dur=2.8)
    p.motion_dot("M 184 209 L 213 209", color=C["acid"], dur=3.8, r=3.0)
    p.text(98, 259, "固定三角基 φ_k(q)：示意 5 个，共 128 个", size=10.7,
           fill=C["acid"], weight=600)
    # basis plot
    base_y = 335
    p.line(110, base_y, 724, base_y, C["on_dark_muted"], 1.2, opacity=.8)
    p.arrow([(710, base_y), (746, base_y)], color=C["on_dark_muted"], sw=1.2, flow=False)
    p.text(98, 344, "q = r", size=10.6, fill=C["on_dark_muted"], mono=True)
    p.text(716, 344, "q = t", size=10.6, fill=C["on_dark_muted"], mono=True, anchor="end")
    centers = [184, 304, 424, 544, 664]
    heights = [30, 42, 48, 42, 30]
    cols = [C["cobalt_m"], C["amber_m"], C["acid"], C["amber_m"], C["cobalt_m"]]
    for cx, hh, col in zip(centers, heights, cols):
        pts = [(cx - 68, base_y), (cx, base_y - hh), (cx + 68, base_y)]
        p.path("M " + " L ".join(f"{x} {y}" for x, y in pts) + " Z", stroke=col, sw=1.7)
        p.path("M " + " L ".join(f"{x} {y}" for x, y in pts) + " Z", fill=col, stroke="none", opacity=.11)
    p.rect(68, 370, 700, 91, C["navy2"], C["navy2"], 9, rx=9)
    p.text(82, 380, "v_θ(q) = Σ_{k=1}^{K} φ_k(q) b_{θ,k}", size=15.3, fill=C["white"],
           weight=700, maxw=670, mono=True)
    p.text(82, 407, "x_θ(q) = x_t + (q−t) Σ_{k=1}^{K} φ̄_k(t,q) b_{θ,k}", size=13.1,
           fill=C["white"], weight=600, maxw=670, mono=True)
    p.text(82, 433, "φ̄_k(t,q) = (1/(q−t)) ∫_t^q φ_k(s) ds（平均基）；q∈[r,t]；一次主干前向复用给任意 q。",
           size=10.5, fill=C["on_dark_muted"], maxw=670)
    p.text(62, 478, "一次 F_θ 得到 hθ → K 个速度基；每个查询 q 只读 φ(q) 的加权和。q1、q2 不重新跑主干，推理可把输出投影按区间融合；不增加每步推理成本。",
           size=10.7, fill=C["on_dark"], maxw=700, lh=14.5, box=(56, 474, 720, 62), max_lines=4)
    p.text(62, 536, "论文配置：K=128；每个 transition 2 个查询。证据口径：Wan 14B 1000 iter / 16×GB200；FLUX 约 3.4h。",
           size=10.6, fill=C["amber_m"], maxw=704)
    p.pulse(684, 200, C["acid"], r=3.0)
    # right top: state-aligned DTR
    p.panel(808, 124, 428, 450, fill=C["paper"], stroke=C["line"], accent=C["amber"],
            rx=14, bar="top", shadow=True)
    p.text(824, 137, "B / DTR：同一个学生状态，两条梯度路径", size=13.4, fill=C["ink"],
           weight=800, maxw=398)
    p.rect(826, 164, 392, 50, C["cobalt_l"], C["cobalt_m"], 1.0, 8)
    p.text(838, 172, "同一学生查询状态（共用 hθ，不重跑主干）", size=11.1, fill=C["cobalt_d"],
           weight=800, maxw=368)
    p.text(838, 192, "q1、q2 → xθ(q1), xθ(q2)；分布项保留对 xθ(q) 的梯度", size=10.6,
           fill=C["ink"], maxw=368)
    p.rect(826, 226, 392, 98, C["cobalt_l"], C["cobalt"], 1.0, 8)
    p.text(840, 235, "① 轨迹监督 L_VR（状态 detach）", size=11.2, fill=C["cobalt_d"],
           weight=800, maxw=362)
    p.text(840, 256, "L_VR = E ‖ vθ(q) − vφ(sg[xθ(q)], q, c) ‖²₂", size=11.2,
           fill=C["ink"], weight=600, maxw=364, mono=True)
    p.text(840, 278, "教师输入状态 detach；只通过预测 vθ(q) 更新学生。", size=10.5,
           fill=C["ink"], maxw=360)
    p.text(840, 297, "fake score 预热 200 步，其后学生 / fake 更新 1:1（论文配置）。", size=10.5,
           fill=C["muted"], maxw=360)
    p.rect(826, 334, 392, 140, C["amber_l"], C["amber"], 1.0, 8)
    p.text(840, 343, "② 分布匹配 ∇θ L_DM（状态保留）", size=11.2, fill=C["amber_d"],
           weight=800, maxw=362)
    dm_lines = [
        "局部重加噪：u∈(r,t)，x̃_u=(1−u)x̂_0^{t,q}+u ε",
        "参数化 fake score：vψ^fake 以 (t,q) 区分来源；",
        "权重项 sg[ sψ(x̃_u,u) − sφ(x̃_u,u) ] 回传；",
        "保留 ∂x̃_u/∂θ，把学生查询状态拉回教师分布。",
    ]
    yy = 363
    for ln in dm_lines:
        p.text(840, yy, ln, size=10.6, fill=C["ink"], maxw=360)
        yy += 22
    p.text(824, 490, "DTR = L_VR + λ_DM L_DM：轨迹项更新预测 vθ(q)，分布项纠偏同一个状态 xθ(q)。这是 AnyFlow 2.0 的结构核心。",
           size=10.6, fill=C["ink"], maxw=398, lh=14.3, box=(818, 484, 408, 58), max_lines=3)
    p.tag(824, 538, "曲率头 ≠ 免费收益", kind="risk", size=10.6, h=22)
    p.text(990, 543, "没有分布项，单独配 VR 反而更差。", size=10.5, fill=C["red_d"], weight=600)
    p.pulse(1198, 181, C["amber"], r=3.0)
    # bottom left table
    p.panel(44, 586, 572, 232, fill=C["paper"], stroke=C["line"], accent=C["amber"],
            rx=12, bar="top", shadow=True)
    p.text(60, 596, "4-NFE 消融（Wan 2.1 14B）：曲率头单独配 VR 反而更差", size=11.8,
           fill=C["ink"], weight=800, maxw=540)
    p.text(68, 621, "学生头 + 监督", size=10.5, fill=C["muted"], weight=700)
    p.text(384, 621, "MMD²↓", size=10.5, fill=C["muted"], weight=700, anchor="end")
    p.text(506, 621, "VBench↑", size=10.5, fill=C["muted"], weight=700, anchor="end")
    p.line(60, 641, 598, 641, C["line"], .9)
    rows = [
        ("线性头 + VR（基线）", "10.46", "85.38", C["paper2"], C["ink"], C["ink"]),
        ("线性头 + DTR", "7.81", "85.54", C["paper2"], C["ink"], C["ink"]),
        ("曲率头 + VR（alone）", "12.82", "85.13", C["red_l"], C["red_d"], C["red_d"]),
        ("曲率头 + DTR", "7.24", "85.72", C["acid_l"], C["acid_d"], C["acid_d"]),
    ]
    ry = 646
    for label, mmd, vb, fill, col, col2 in rows:
        p.rect(62, ry, 532, 26, fill, rx=6)
        p.text(72, ry + 5, label, size=10.9, fill=C["ink"], weight=700 if "alone" not in label else 800)
        p.text(384, ry + 5, mmd, size=11.2, fill=col, weight=800, anchor="end", mono=True)
        p.text(506, ry + 5, vb, size=11.2, fill=col2, weight=800, anchor="end", mono=True)
        ry += 30
    p.text(62, 770, "主结果：Wan 14B 4-NFE VBench 85.02（AnyFlow 85.06），但多样性更好。仅系统评 4-NFE；1–2 NFE 未系统研究。",
           size=10.5, fill=C["muted"], maxw=532, lh=13.8, box=(56, 766, 548, 46), max_lines=3)
    # bottom right cost card
    p.panel(628, 586, 608, 232, fill=C["navy"], stroke=C["navy"], accent=C["red"],
            rx=12, bar="top")
    p.text(646, 596, "成本、边界与可借鉴之处", size=12.6, fill=C["white"], weight=800)
    chips = [
        (644, 620, "16×GB200 · Wan14B 1000 iter ≈ 8h", "FLUX 12B 约 3.4h；H3 33B 约 53.6h"),
        (940, 620, "仅系统评 4-NFE", "1–2 NFE 留白，不能外推成一步配方"),
        (644, 677, "在线 fake score 很贵", "需同时训 fake-score，成本 > 纯速度回归"),
        (940, 677, "DM-only 会掉多样性", "V-JEPA L2 3.54→2.26；轨迹约束不可省"),
    ]
    for cx, cy, t1, t2 in chips:
        p.rect(cx, cy, 280, 48, C["navy2"], C["navy2"], 8, rx=8)
        p.text(cx + 12, cy + 7, t1, size=10.8, fill=C["acid"], weight=800, maxw=256)
        p.text(cx + 12, cy + 25, t2, size=10.5, fill=C["on_dark_muted"], maxw=256)
    p.text(646, 740, "借诊断，不跑配方：先问“轨迹误差与分布误差是否落在同一个学生状态 xθ(q)？” 16×GB200 与在线 fake score 不属于 3060 12GB 近期路线。",
           size=10.7, fill=C["amber_m"], maxw=570, lh=14.2, box=(638, 736, 588, 70), max_lines=4)
    # takeaway
    p.panel(44, 832, 1192, 72, fill=C["acid_l"], stroke=C["acid_d"], rx=12, bar="left",
            accent=C["acid_d"])
    p.text(66, 842, "对 3060 的落点：把“状态对齐”当诊断，而不是把 DTR 当配方", size=14.0,
           fill=C["acid_d"], weight=800, maxw=1120)
    p.text(66, 867, "检查轨迹监督与分布监督是否读取同一个学生状态；给 V21 加容量之前，先问缺的是状态对齐、教师信号，还是分布纠正。",
           size=10.9, fill=C["ink"], maxw=1120)
    return p.render()


# ===========================================================================
# 05 · FlashRender 三阶段
# ===========================================================================
@builder("05")
def build_05() -> str:
    p = Plate(dict(PLATES["05"], kicker="DRIVERENDER TRAINING ATLAS · 图 05 · 15", num="05"))
    stages = [
        ("01", "RETA 多步：先修条件", "Stage 1 · 多步 FlashRender-MS + RETA", C["cobalt"], C["cobalt_l"], 44),
        ("02", "iMF 微调：烘焙引导", "Stage 2 · v-loss + 有限差分 + ω=5", C["amber"], C["amber_l"], 448),
        ("03", "on-policy 4 步：分布纠偏", "Stage 3 · DMD + 0.03 GAN", C["acid_d"], C["acid_l"], 852),
    ]
    for idx, (num, title, tagtxt, accent, fill, x) in enumerate(stages):
        p.panel(x, 124, 384, 304, fill=fill, stroke=accent, rx=12, accent=accent,
                bar="top", shadow=True)
        p.text(x + 16, 133, num, size=24.0, fill=accent, weight=800, mono=True)
        p.text(x + 58, 139, title, size=14.4, fill=C["ink"], weight=800, maxw=292)
        p.tag(x + 58, 157, tagtxt, anchor="start", fill=C["paper"], fg=accent,
              stroke=accent, size=10.5, h=19)
        p.rect(x + 16, 178, 352, 98, C["paper"], C["line2"], .9, 8)
        if idx == 0:
            # mini RETA architecture
            for bx, by, bw, txt, fillc, strokec in [
                (28, 194, 122, "源视频 latent", C["cobalt_l"], C["cobalt"]),
                (172, 194, 130, "第 8 个 DiT 块 → x_src", C["paper2"], C["cobalt"]),
                (28, 242, 122, "GT 目标视频", C["amber_l"], C["amber"]),
                (172, 242, 130, "冻结 VGGT → sg", C["amber_l"], C["amber"]),
            ]:
                p.rect(x + bx, by, bw, 30, fillc, strokec, .9, 7)
                p.text(x + bx + 8, by + 7, txt, size=10.6, fill=C["ink"], weight=700, maxw=bw - 16)
            p.arrow([(x + 150, 209), (x + 171, 209)], color=C["cobalt"], sw=1.7, dur=2.5)
            p.arrow([(x + 150, 257), (x + 171, 257)], color=C["amber"], sw=1.7, dur=2.5)
            p.circle(x + 334, 232, 21, C["navy"])
            p.text(x + 334, 225, "cos", size=12.0, fill=C["white"], weight=800, anchor="middle", mono=True)
            p.arrow([(x + 304, 211), (x + 318, 220)], color=C["cobalt"], sw=1.6, dur=2.5)
            p.arrow([(x + 304, 255), (x + 318, 244)], color=C["amber"], sw=1.6, dur=2.5)
            bullets = [
                "· 取第 8 个 DiT block 的源视频表示，经轻量 3D 卷积投到目标特征空间。",
                "· 与冻结 VGGT 对真实目标视频提取的特征做逐 token 余弦对齐；目标 stop-grad。",
                "· 论文报告 50 步去噪轨迹曲率下降；降曲率是后续少步的前提。",
            ]
        elif idx == 1:
            p.rect(x + 28, 190, 324, 74, C["navy"], C["navy"], 7, rx=7)
            p.text(x + 40, 198, "v_θ = u_θ + (t−r) · d/dt u_θ", size=11.4, fill=C["white"],
                   weight=700, maxw=306, mono=True)
            p.text(x + 40, 220, "v_tgt = (ε−x) + (1−1/ω)(u_c − u_∅)", size=10.7,
                   fill=C["on_dark"], weight=600, maxw=306, mono=True)
            p.text(x + 40, 242, "中心差分近似 JVP；ω=5 烘进目标；保留 RETA", size=10.6,
                   fill=C["acid"], weight=600, maxw=306)
            bullets = [
                "· 用 iMF/MeanFlow 的 v-loss 微调；有限差分替代显式 JVP。",
                "· guidance ω=5 烘入目标，保留 RETA 辅助项；Stage 2 20k iter、lr 3e-5。",
                "· 初始化来自 Stage 1 权重；没有在这一步把模型变成 1-NFE。",
            ]
        else:
            p.rect(x + 28, 190, 324, 74, C["navy"], C["navy"], 7, rx=7)
            p.text(x + 40, 198, "π_student：固定 4 步 schedule 自 rollout", size=10.9,
                   fill=C["white"], weight=700, maxw=306)
            p.text(x + 40, 219, "DMD：冻结多步教师 − fake score", size=10.9,
                   fill=C["on_dark"], weight=600, maxw=306)
            p.text(x + 40, 240, "L3 = L_DMD + 0.03 · L_GAN", size=11.2, fill=C["acid"],
                   weight=700, maxw=306, mono=True)
            bullets = [
                "· 教师是 Stage 1 冻结多步模型；fake score 从教师初始化并在自 rollout 上训练。",
                "· 4 步全部带梯度；Stage 3 5k iter；这一阶段不用 RETA。",
                "· 强教师 + 分布监督同时在场，不是只做端点回归。",
            ]
        by = 288
        for bt in bullets:
            p.text(x + 16, by, bt, size=10.7, fill=C["ink"], maxw=352, lh=14.2,
                   box=(x + 10, by - 3, 364, 42), max_lines=3)
            by += 40
        if idx < 2:
            p.arrow([(x + 384, 270), (x + 403, 270)], color=C["muted"], sw=1.9, dur=3.0)
            p.motion_dot(f"M {x + 384} 270 L {x + 403} 270", color=C["amber"], dur=4.2, r=3.0)
    # middle left: sampling cost + caveats
    p.panel(44, 442, 576, 252, fill=C["paper"], stroke=C["line"], accent=C["acid_d"],
            rx=12, bar="top", shadow=True)
    p.text(62, 453, "采样成本与质量边界：0.2 分钟 vs 6.5 分钟", size=13.4,
           fill=C["ink"], weight=800, maxw=540)
    p.text(62, 476, "单 B200 · 480×832 · 生成计时；不是 3060 的秒表。", size=10.6,
           fill=C["muted"], maxw=520)
    p.text(64, 504, "4-NFE（on-policy 4 步）", size=11.2, fill=C["ink"], weight=700)
    p.text(590, 502, "0.2 min", size=16.5, fill=C["acid_d"], weight=800, anchor="end", mono=True)
    p.rect(64, 524, 524, 13, C["chip"], rx=6.5)
    p.rect(64, 524, 18, 13, C["acid_d"], rx=6.5)
    p.text(64, 553, "2×50-NFE 多步教师", size=11.2, fill=C["ink"], weight=700)
    p.text(590, 551, "6.5 min", size=16.5, fill=C["red_d"], weight=800, anchor="end", mono=True)
    p.rect(64, 573, 524, 13, C["chip"], rx=6.5)
    p.rect(64, 573, 490, 13, C["red"], rx=6.5)
    p.text(64, 598, "≈25× 更低采样成本；质量并非全面碾压：Aesthetic 0.5182 vs 0.5214 略低，但相机几何误差更低（TransErr/RotErr 等）。",
           size=10.7, fill=C["ink"], maxw=518, lh=14.2, box=(56, 594, 540, 46), max_lines=3)
    p.tag(64, 648, "2-NFE 明显下降", kind="risk", size=10.5, h=21)
    p.tag(244, 648, "动态物体定位仍弱", kind="plan", size=10.5, h=21)
    p.text(64, 674, "局限（§C.4）：粗步长下离散化误差仍伤质量；评测为 DAVIS/DyCheck 生成与相机几何。", size=10.5,
           fill=C["muted"], maxw=520)
    # middle right: training recipe
    p.panel(636, 442, 600, 252, fill=C["paper2"], stroke=C["line"], accent=C["amber"],
            rx=12, bar="top", shadow=True)
    p.text(654, 453, "完整训练配方：两周、8 卡、三阶段", size=13.4, fill=C["ink"],
           weight=800, maxw=560)
    tiles = [
        (654, "MultiCamVideo + SynCamVideo", "81 帧 · 480×832"),
        (944, "8×RTX PRO 6000", "global batch 8 · 约 2 周"),
    ]
    for tx, big, small in tiles:
        p.rect(tx, 482, 274, 60, C["paper"], C["line2"], .9, 8)
        p.text(tx + 12, 489, "数据 / 硬件" if tx == 654 else "训练规模", size=10.5, fill=C["muted"], weight=600)
        p.text(tx + 12, 505, big, size=12.0, fill=C["ink"], weight=800, maxw=250)
        p.text(tx + 12, 526, small, size=10.6, fill=C["amber_d"], weight=600, maxw=250)
    rec_bullets = [
        "· 20k + 20k + 5k iter；三阶段合计约 2 周（App.A）。",
        "· 角色多：VGGT 目标特征 stop-grad、冻结多步教师、fake-score 与判别器；不是单卡微调。",
        "· 数据要求大且多视角；评测为 DAVIS 50 源视频 ×10 条目标轨迹、DyCheck，非驾驶自车多视角。",
    ]
    yy = 556
    for bt in rec_bullets:
        p.text(654, yy, bt, size=10.8, fill=C["ink"], maxw=560, lh=14.4,
               box=(648, yy - 3, 576, 44), max_lines=3)
        yy += 42
    # bottom callout
    p.panel(44, 710, 1192, 172, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=14, bar="top", shadow=True)
    p.text(64, 724, "对 DriveRender：RETA 是训练期的几何一致性辅助监督，不是免费测试技巧", size=13.8,
           fill=C["white"], weight=800, maxw=1010)
    p.tag(1214, 720, "重点误读防线", kind="risk", anchor="end", h=22, size=10.6)
    reasons = [
        (64, 756, C["acid"], "✓ 可借：用真实目标视角的冻结几何特征约束源视频表示，先修步间不一致；先做 1/2/4 步曲率诊断。"),
        (648, 756, C["acid"], "✓ 本地类比：G1 的 LoRA/适配器加几何一致性辅助损失；GT 目标视频只在训练期读取。"),
        (64, 806, C["red_m"], "✕ 不可误读：RETA 推理时不需要 GT 目标视频，也不是把真实前摄/投影当额外条件再喂一次。"),
        (648, 806, C["red_m"], "✕ 不可直接上：完整三阶段需多卡、多角色、大量训练；未测前不能宣称已解决步间一致性。"),
    ]
    for xx, yy, col, txt in reasons:
        p.circle(xx + 5, yy + 8, 3.0, col)
        p.text(xx + 16, yy, txt, size=10.8, fill=C["on_dark"], maxw=548, lh=14.4,
               box=(xx - 4, yy - 3, 568, 52), max_lines=3)
    p.text(64, 856, "依据：FlashRender App.A / §C.4；对 DriveRender 的映射是研究假设，待 G1/G3 验证。", size=10.5,
           fill=C["on_dark_muted"], maxw=1000)
    p.pulse(1185, 736, C["acid"], r=3.0)
    return p.render()


# ===========================================================================
# 06 · Waypoint-2 SCD
# ===========================================================================
@builder("06")
def build_06() -> str:
    p = Plate(dict(PLATES["06"], kicker="DRIVERENDER TRAINING ATLAS · 图 06 · 15", num="06"))
    p.panel(44, 124, 1192, 310, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(62, 136, "A / Separable Causal Diffusion：重编码器每帧一次，轻去噪器每步都跑", size=14.2,
           fill=C["ink"], weight=800, maxw=930)
    p.tag(1218, 134, "论文自报 · 代码未发布", kind="risk", anchor="end", h=22, size=10.5)
    # main nodes
    p.rect(64, 174, 172, 100, C["cobalt_l"], C["cobalt"], 1.05, 9)
    p.text(75, 184, "上下文 token", size=11.6, fill=C["cobalt_d"], weight=800)
    p.text(75, 205, "过去潜帧 + 文本 + 动作", size=10.5, fill=C["ink"], maxw=150)
    p.text(75, 222, "（键鼠、滚动、BOS）", size=10.5, fill=C["ink"], maxw=150)
    p.text(75, 244, "当前帧 x_t + σ_t", size=10.6, fill=C["ink"], weight=600, maxw=150)
    d1 = "M 236 224 L 259 224"
    p.arrow(d=d1, color=C["cobalt"], sw=2.0)
    p.motion_dot(d1, color=C["cobalt"], dur=4.4, r=3.3)
    p.rect(262, 174, 250, 100, C["navy"], C["navy"], 10, rx=10)
    p.rect(276, 175, 222, 3, C["acid"], rx=1.5)
    p.text(278, 184, "重编码器 E · 30 层 · 0.78B", size=13.1, fill=C["white"], weight=800, maxw=224)
    p.text(278, 207, "每 latent 帧只跑一次", size=11.0, fill=C["acid"], weight=700)
    p.text(278, 227, "帧因果 KV cache，跨帧复用", size=10.6, fill=C["on_dark"], maxw=220)
    p.text(278, 246, "输出上下文 h_t", size=10.6, fill=C["on_dark_muted"], maxw=220)
    d2 = "M 512 224 L 545 224"
    p.arrow(d=d2, color=C["amber"], sw=2.0)
    p.motion_dot(d2, color=C["amber"], dur=4.4, r=3.3, begin=1.2)
    p.text(529, 204, "h_t", size=10.8, fill=C["amber_d"], weight=800, anchor="middle", mono=True)
    p.rect(546, 174, 270, 100, C["amber_l"], C["amber"], 1.05, 10)
    p.text(560, 184, "轻去噪器 D · 16 层 · 0.45B", size=13.1, fill=C["ink"], weight=800, maxw=244)
    p.text(560, 207, "每个去噪步都跑（4 NFE）", size=11.0, fill=C["amber_d"], weight=700)
    p.text(560, 227, "只注意当前带噪 token + h_t", size=10.6, fill=C["ink"], maxw=242)
    p.text(560, 246, "帧内注意力；不重算帧间上下文", size=10.6, fill=C["ink"], maxw=242)
    d3 = "M 816 224 L 847 224"
    p.arrow(d=d3, color=C["amber"], sw=2.0)
    p.motion_dot(d3, color=C["amber"], dur=4.4, r=3.3, begin=2.4)
    p.rect(852, 174, 364, 100, C["paper2"], C["line"], 1.0, 10)
    p.text(866, 184, "输出", size=11.8, fill=C["ink"], weight=800)
    p.text(866, 204, "x̂_0 → 因果 AE 解码 → 4 个 RGB 帧", size=11.0, fill=C["ink"], weight=600, maxw=336)
    p.text(866, 225, "720×1280 输出；每个 latent 帧覆盖 4 个感知帧", size=10.5, fill=C["muted"], maxw=336)
    p.text(866, 246, "最后一步：4 步蒸馏（MeanFlow 内化 CFG + on-policy DMD）", size=10.5, fill=C["muted"], maxw=336)
    # timeline
    p.text(64, 293, "帧 t 的调度示意", size=10.9, fill=C["ink"], weight=700)
    p.rect(214, 288, 170, 30, C["cobalt_l"], C["cobalt"], .95, 7)
    p.text(299, 295, "E：一次编码 → h_t", size=10.7, fill=C["cobalt_d"], weight=800, anchor="middle")
    for i in range(4):
        bx = 410 + i * 198
        p.rect(bx, 288, 184, 30, C["amber_l"], C["amber"], .95, 7)
        p.text(bx + 92, 295, f"D：去噪步 {i + 1}", size=10.7, fill=C["amber_d"], weight=800, anchor="middle")
        if i < 3:
            p.arrow([(bx + 184, 303), (bx + 198, 303)], color=C["amber"], sw=1.5, dur=2.4)
    p.text(64, 329, "E 只依赖上下文，每个 latent 帧一次；D 在每一个去噪步重新运行，4 个 latent 步共享同一个 h_t。",
           size=10.7, fill=C["ink"], maxw=1140)
    p.tag(64, 356, "帧因果 KV cache：跨帧复用", kind="code", size=10.5, h=22)
    p.tag(370, 356, "64 latent rolling window + 4 pinned BOS / frames", kind="plan", size=10.5, h=22)
    p.tag(946, 356, "4 NFE · 总可训练参数 1.49B", kind="local", size=10.5, h=22)
    p.text(64, 396, "Stage I T2I decoder → Stage II 双向视频 → Stage III 因果 teacher forcing → Stage IV 长上下文滚动窗口 + pinned BOS/frames。",
           size=10.6, fill=C["muted"], maxw=1130)
    # middle three panels
    p.panel(44, 446, 352, 226, fill=C["paper"], stroke=C["line"], accent=C["amber"],
            rx=11, bar="top", shadow=True)
    p.text(60, 457, "训练四阶段：从 T2I 到长上下文", size=12.8, fill=C["ink"], weight=800, maxw=320)
    stage_rows = [
        ("I", "T2I 预训练 decoder，只用 BOS"),
        ("II", "双向视频：带噪 encoder 输入"),
        ("III", "因果 teacher forcing"),
        ("IV", "rolling window + pinned frames；最长 256 个 latent 帧（约 17 s）"),
    ]
    sy = 486
    for idx, txt in stage_rows:
        p.circle(70, sy + 10, 10.5, C["amber_l"], C["amber"], .8)
        p.text(70, sy + 4, idx, size=10.5, fill=C["amber_d"], weight=800, anchor="middle", mono=True)
        p.text(88, sy, txt, size=10.6, fill=C["ink"], maxw=282, lh=13.8)
        sy += 34 if idx != "IV" else 44
    p.text(60, 632, "最后：MeanFlow 4 步蒸馏（内化 CFG）+ on-policy AR DMD。", size=10.5,
           fill=C["amber_d"], weight=600, maxw=318)
    p.panel(408, 446, 342, 226, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=11, bar="top")
    p.text(424, 457, "关键数字（论文自报）", size=12.8, fill=C["white"], weight=800)
    stats = [
        ("1.49B", "可训练参数，含 0.78B E + 0.45B D + 其他", C["acid"]),
        ("4.20×", "4 步全上下文：6.04 vs 25.20 TFLOPs / 潜帧", C["amber_m"]),
        ("74.62", "RTX 5090 720p 含解码 FPS（约 75）；生成仅 89.80", C["white"]),
        ("11.72", "RTX 3060 FPS（含解码；生成仅 14.28）", C["red_m"]),
    ]
    yy = 480
    for big, sub, col in stats:
        p.text(424, yy, big, size=17.5, fill=col, weight=800, mono=True)
        p.text(424, yy + 22, sub, size=10.5, fill=C["on_dark_muted"], maxw=306)
        yy += 46
    p.panel(762, 446, 474, 226, fill=C["red_l"], stroke=C["red"], accent=C["red"],
            rx=11, bar="top")
    p.text(780, 457, "证据边界：不是驾驶几何，也没有代码", size=12.8, fill=C["red_d"],
           weight=800, maxw=438)
    boundary = [
        "· 数据是游戏 / 自我中心视频与互联网 T2I；控制为键盘、鼠标、滚动，不是相机轨迹 / 3D 一致新视角。",
        "· 论文未披露训练算力；官方链接 world_engine 实为 Waypoint-1.5（GPL-3.0）；无 Waypoint-2 代码 / 权重。",
        "· 3060 的 11.72 FPS 只是论文声称；未本地复测，也未发布可运行引擎。",
        "· 不能直接套到现有 1.3B Wan 上并声称加速；数据许可也未在此核销。",
    ]
    yy = 485
    for txt in boundary:
        p.text(780, yy, txt, size=10.6, fill=C["ink"], maxw=434, lh=14.0,
               box=(774, yy - 2, 450, 46), max_lines=3)
        yy += 42
    # bottom hypothesis
    p.panel(44, 686, 1192, 198, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=13, bar="top", shadow=True)
    p.text(64, 700, "对 DriveRender 的架构假设（待训练，不是已测速）", size=14.0, fill=C["white"],
           weight=800, maxw=820)
    p.tag(1214, 697, "先过 G0–G3 才立项", kind="plan", anchor="end", h=22, size=10.6)
    hypo = [
        (64, 286, "窗口内静态的上下文", "H×3 + G×5 + R×2 + 几何参考；每窗口不变", C["cobalt"]),
        (380, 252, "重编码器：每窗口一次", "编码 h_ctx，缓存 KV；对应 Waypoint-2 的 E", C["acid"]),
        (662, 274, "轻解码器：每个 Euler 步", "只让 Z×5 潜帧进入；2 NFE 或 n≤4", C["amber"]),
        (980, 236, "输出 Z 潜帧", "再由因果 AE 解码成 RGB", C["cobalt_m"]),
    ]
    for hx, hw, title, sub, col in hypo:
        p.rect(hx, 740, hw, 62, C["navy2"], col, 1.0, 8)
        p.text(hx + 12, 749, title, size=11.4, fill=C["white"], weight=800, maxw=hw - 24)
        p.text(hx + 12, 770, sub, size=10.5, fill=C["on_dark_muted"], maxw=hw - 24, lh=13.4)
    p.arrow([(350, 771), (379, 771)], color=C["acid"], sw=1.8, dur=3.0)
    p.arrow([(632, 771), (661, 771)], color=C["acid"], sw=1.8, dur=3.0)
    p.arrow([(936, 771), (979, 771)], color=C["acid"], sw=1.8, dur=3.0)
    p.motion_dot("M 350 771 L 379 771", color=C["acid"], dur=4.0, r=3.2)
    p.text(64, 820, "前提：这要求重训 / 分离主干，不能把 SCD 名字贴到现有 Wan 上就宣称 4.2× 或 6.04 TFLOPs；先过 G0–G3，再用实测毫秒说话。",
           size=10.8, fill=C["on_dark"], maxw=1120, lh=14.4)
    p.text(64, 850, "可先做的小步：缓存固定 prompt / 点云 / 参考条件；把 pinned anchor frame 与上一窗生成潜变量的重加噪续接做零训练对照。",
           size=10.7, fill=C["amber_m"], maxw=1120, lh=14.4, box=(58, 846, 1150, 32), max_lines=2)
    p.pulse(1185, 712, C["acid"], r=3.0)
    return p.render()


# ===========================================================================
# 07 · GenOne
# ===========================================================================
@builder("07")
def build_07() -> str:
    p = Plate(dict(PLATES["07"], kicker="DRIVERENDER TRAINING ATLAS · 图 07 · 15", num="07"))
    # left per-view comparison
    p.panel(44, 124, 448, 262, fill=C["paper2"], stroke=C["line"], accent=C["red"],
            rx=12, bar="top", shadow=True)
    p.text(60, 137, "按视角分别生成：N 条 latent 序列", size=13.4, fill=C["ink"], weight=800, maxw=320)
    p.tag(476, 135, "per-view profile", kind="risk", anchor="end", h=20, size=10.5)
    cam_cols = [C["cobalt_l"], C["amber_l"], C["acid_l"]]
    for i in range(3):
        yy = 175 + i * 36
        p.text(60, yy + 6, f"相机 {i + 1}", size=10.7, fill=C["muted"], weight=700)
        for j in range(6):
            tx = 130 + j * 50
            p.rect(tx, yy, 44, 27, cam_cols[i], C["line"], .7, 6)
            p.text(tx + 22, yy + 6, f"z{i + 1}.{j + 1}", size=10.5, fill=C["ink"],
                   weight=600, anchor="middle", mono=True)
    # attention arcs / bracket
    p.path("M 448 190 C 466 197 466 250 448 257", stroke=C["red"], sw=1.6, dash="4 4")
    p.path("M 448 226 C 474 226 474 226 448 226", stroke=C["red"], sw=1.6, dash="4 4")
    p.text(61, 292, "跨视角注意力 O(N²)", size=18.0, fill=C["red_d"], weight=800, maxw=400)
    p.text(60, 322, "每增加一个相机，就多一整条序列与成对跨视角注意力；同一物理场景被重复合成。",
           size=10.6, fill=C["ink"], maxw=406, lh=14.0)
    p.text(60, 357, "102,060 token（论文 per-view profile）", size=13.8, fill=C["cobalt_d"],
           weight=800, maxw=406)
    p.text(60, 379, "只用于运行时对照，不是训练到收敛的模型。", size=10.5, fill=C["muted"], maxw=406)
    # right shared-scene pipeline
    p.panel(508, 124, 728, 262, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(524, 136, "GenOne：先生成一个共享场景 Z，再渲染 N 个相机", size=14.2,
           fill=C["ink"], weight=800, maxw=640)
    p.tag(1218, 134, "Stage 1 + Stage 2", kind="preprint", anchor="end", h=21, size=10.5)
    # row 1
    p.rect(528, 176, 156, 62, C["amber_l"], C["amber"], .95, 8)
    p.text(538, 184, "初始 3 相机帧", size=11.2, fill=C["ink"], weight=800, maxw=134)
    p.text(538, 204, "+ 整段未来 3D 框 / 类别", size=10.5, fill=C["ink"], maxw=138, lh=13.4)
    p.arrow([(684, 207), (705, 207)], color=C["amber"], sw=1.8, dur=2.8)
    p.rect(708, 176, 278, 62, C["navy"], C["navy"], 8, rx=8)
    p.text(722, 183, "共享场景 Z：25,515 × 48", size=12.0, fill=C["white"], weight=800, maxw=250)
    p.text(722, 203, "≈1,224,720 个标量；Q-Former 聚合", size=10.5, fill=C["on_dark_muted"], maxw=250)
    p.text(722, 219, "102,060 per-view token → 25,515", size=10.5, fill=C["acid"], weight=600, maxw=250)
    p.arrow([(986, 207), (1015, 207)], color=C["cobalt"], sw=1.8, dur=2.8)
    p.rect(1020, 176, 198, 62, C["paper2"], C["cobalt"], .95, 8)
    p.text(1030, 183, "Stage 2 · 0.78B DiT", size=11.3, fill=C["cobalt_d"], weight=800, maxw=178)
    p.text(1030, 204, "35 步 flow matching", size=10.6, fill=C["ink"], maxw=178)
    p.text(1030, 221, "预测场景 token Z 的速度", size=10.5, fill=C["muted"], maxw=178)
    # row 2
    p.rect(696, 274, 300, 54, C["cobalt_l"], C["cobalt"], .95, 8)
    p.text(708, 281, "Scene Decoder：N 视角查询 Z", size=11.0,
           fill=C["cobalt_d"], weight=800, maxw=276)
    p.text(708, 302, "每个相机只换（射线、时间戳）query；同一个场景 token", size=10.5, fill=C["ink"], maxw=276)
    p.arrow(d="M 1119 238 C 1119 262 850 258 850 273", color=C["cobalt"], sw=1.8, dur=3.2)
    p.motion_dot("M 1119 238 C 1119 262 850 258 850 273", color=C["cobalt"], dur=4.4, r=3.1)
    p.pulse(1204, 299, C["acid"], r=3.0)
    p.arrow([(996, 300), (1025, 300)], color=C["acid_d"], sw=1.8, dur=2.8)
    p.rect(1030, 274, 188, 54, C["acid_l"], C["acid_d"], .95, 8)
    p.text(1042, 281, "N 个相机画面", size=11.6, fill=C["acid_d"], weight=800, maxw=164)
    p.text(1042, 301, "仅 decoder 随 N 增长", size=10.5, fill=C["ink"], maxw=164)
    p.text(524, 342, "生成一次 → 解码器按 N 个视角的射线 / 时间戳查询 → N 视角；只有 decoder 随 N 线性增长（RGB VAE 解码另算）。",
           size=10.6, fill=C["ink"], maxw=690, lh=14.2, box=(516, 338, 712, 40), max_lines=2)
    # middle timing panel
    p.panel(44, 400, 548, 256, fill=C["paper"], stroke=C["line"], accent=C["amber"],
            rx=12, bar="top", shadow=True)
    p.text(60, 412, "计时：同一张 H20 考卷，3 秒 7 相机片段", size=13.3,
           fill=C["ink"], weight=800, maxw=510)
    p.text(60, 435, "横条：采样时间（深）/ 总时间（浅）；线性刻度 0–32 分钟，越低越好。", size=10.5,
           fill=C["muted"], maxw=510)
    bars = [
        (465, "按视角 token（未训练 profile）", "29:14 / 31:32", 3.53, 29.23 / 32 * 510, C["cobalt"], C["cobalt_m"]),
        (519, "Cosmos 3-MV", "10:48 / 12:46", 3.57, 10.8 / 32 * 510, C["amber"], C["amber_m"]),
        (573, "GenOne（本方法）", "2:49 / 3:35", 3.58, 2.82 / 32 * 510, C["acid_d"], C["acid"]),
    ]
    for yy, label, vals, total_min, samp_px, deep, light in bars:
        p.text(60, yy, label, size=10.9, fill=C["ink"], weight=700, maxw=350)
        p.text(574, yy, vals, size=11.3, fill=deep, weight=800, anchor="end", mono=True)
        p.rect(60, yy + 19, 514, 13, C["chip"], rx=6.5)
        p.rect(60, yy + 19, min(514, total_min / 32 * 510), 13, light, rx=6.5)
        p.rect(60, yy + 19, min(514, samp_px), 13, deep, rx=6.5)
    p.text(60, 617, "GenOne 采样 2:49 / 总 3:35；相对 per-view profile 采样 10.4×；35 步 DPM-Solver++（w_o=3.0, w_s=1.5）。",
           size=10.5, fill=C["ink"], maxw=512, lh=13.9, box=(54, 613, 530, 46), max_lines=3)
    p.text(60, 646, "注：per-view 仅运行时 profile；Cosmos 的模型条件不同。", size=10.5, fill=C["muted"], maxw=512)
    # middle right training
    p.panel(608, 400, 628, 256, fill=C["paper2"], stroke=C["line"], accent=C["red"],
            rx=12, bar="top", shadow=True)
    p.text(624, 412, "数据与训练：并不轻，也不是流式", size=13.3, fill=C["ink"], weight=800, maxw=580)
    p.rect(624, 437, 286, 66, C["paper"], C["line2"], .9, 8)
    p.text(636, 444, "数据规模", size=10.5, fill=C["muted"], weight=600)
    p.text(636, 460, "153,625 条 × 20 秒", size=12.8, fill=C["ink"], weight=800, maxw=262)
    p.text(636, 482, "NVIDIA PhysicalAI；约 853.5h；99 条留出", size=10.5, fill=C["amber_d"], maxw=262)
    p.rect(926, 437, 292, 66, C["paper"], C["line2"], .9, 8)
    p.text(938, 444, "训练算力", size=10.5, fill=C["muted"], weight=600)
    p.text(938, 460, "384 加速器 × 两阶段", size=12.8, fill=C["ink"], weight=800, maxw=268)
    p.text(938, 482, "390.3h + 195.3h；Stage 2 ≈ 74,995 GPU·h", size=10.5, fill=C["red_d"], maxw=268)
    bullets = [
        "• Stage 1：场景 tokenizer（Q-Former 场景编码器）+ 射线条件解码器；重建 + KL + 高频 / PatchGAN 等。",
        "• Stage 2：冻结编解码器，0.78B DiT 在 token 空间 flow matching（35 步），条件为初始 3 相机帧 + 整段未来 3D 框 / 类别（非因果）。",
        "• 默认评测：33 帧、7 相机、480×864、10fps；额外相机只增加解码（场景采样固定，RGB VAE 解码 6.40→44.84s）。",
    ]
    yy = 518
    for txt in bullets:
        p.text(624, yy, txt, size=10.6, fill=C["ink"], maxw=584, lh=14.1,
               box=(618, yy - 2, 602, 46), max_lines=3)
        yy += 44
    # bottom two panels
    p.panel(44, 670, 568, 214, fill=C["acid_l"], stroke=C["acid_d"], accent=C["acid_d"],
            rx=12, bar="top", shadow=True)
    p.text(60, 682, "可迁移的想法（不是照搬）", size=13.2, fill=C["acid_d"], weight=800, maxw=530)
    good = [
        "• 场景 token 与相机解耦：生成一次共享场景；多相机 / 多时间用射线与时间戳查询解码。",
        "• 先用小的：论文的 3D 框 / 投影高斯 mask 做前景加权重建（FG PSNR 27.96→29.78），也可作为离线教师或辅助损失。",
        "• 摊销思想：只有 decoder 随视角数增长；生成成本不随 N 增长，但 RGB VAE 解码必须单独核算。",
        "• 对 DriveRender：跟车相机仍待验证；近期不做 384 加速器重训，只保留“共享场景、相机解耦”的想法。",
    ]
    yy = 710
    for txt in good:
        p.text(60, yy, txt, size=10.7, fill=C["ink"], maxw=532, lh=14.4,
               box=(54, yy - 2, 548, 44), max_lines=3)
        yy += 39
    p.panel(628, 670, 608, 214, fill=C["red_l"], stroke=C["red"], accent=C["red"],
            rx=12, bar="top", shadow=True)
    p.text(644, 682, "Caveats：不能把 GenOne 当什么", size=13.2, fill=C["red_d"], weight=800, maxw=570)
    caveats = [
        "• 固定 7 相机、33 帧、480×864；需要校准相机与整段未来 3D 框 / 类别，非因果。",
        "• 3 分 35 秒 / 3 秒片段（H20）；不是流式、不是实时，更不在 3060 的预算里。",
        "• 官方仓库 lty2226262/GenOne 只有 README，无 LICENSE；代码 / 权重 coming soon。",
        "• 质量对比是系统级、条件不同；10.4× 只对 per-view 运行时 profile，不是同质量对比。",
    ]
    yy = 710
    for txt in caveats:
        p.text(644, yy, txt, size=10.7, fill=C["ink"], maxw=570, lh=14.4,
               box=(638, yy - 2, 586, 44), max_lines=3)
        yy += 39
    return p.render()


# ===========================================================================
# 08 · Tesla Reality View：声称 vs 实测
# ===========================================================================
@builder("08")
def build_08() -> str:
    p = Plate(dict(PLATES["08"], kicker="DRIVERENDER TRAINING ATLAS · 图 08 · 15", num="08"))
    # left public narrative
    p.panel(44, 124, 582, 420, fill=C["paper"], stroke=C["line"], accent=C["red"],
            rx=12, bar="top", shadow=True)
    p.text(60, 136, "A / 公开叙述的结构（厂商自述，不是可复现架构图）", size=12.8,
           fill=C["ink"], weight=800, maxw=548)
    p.rect(68, 166, 176, 46, C["cobalt_l"], C["cobalt"], .95, 8)
    p.text(80, 174, "UVE 特征（18Hz）", size=11.6, fill=C["cobalt_d"], weight=800, maxw=152)
    p.text(80, 194, "最近序列；驾驶与渲染共享", size=10.5, fill=C["ink"], maxw=152)
    p.arrow([(244, 189), (275, 189)], color=C["cobalt"], sw=1.8, dur=2.8)
    p.rect(280, 166, 322, 46, C["paper2"], C["line"], .95, 8)
    p.text(292, 174, "≈3B 驾驶动作模型：产生驾驶动作", size=11.6, fill=C["ink"], weight=800, maxw=298)
    p.text(292, 194, "同一段 UVE 特征；不是从生成画面反推控制", size=10.5, fill=C["muted"], maxw=298)
    p.arrow(d="M 156 212 C 156 233 144 236 144 250", color=C["cobalt"], sw=1.8, dur=3.0)
    p.rect(68, 252, 260, 52, C["navy"], C["navy"], 8, rx=8)
    p.text(80, 260, "≈1B 条件 mean-flow 分支", size=12.2, fill=C["white"], weight=800, maxw=236)
    p.text(80, 281, "从 UVE 特征 fork；NFE / 步数 / 目标未披露", size=10.5, fill=C["on_dark_muted"], maxw=236)
    p.rect(374, 252, 226, 52, C["amber_l"], C["amber"], .95, 8)
    p.text(386, 260, "上一张生成图 + 噪声", size=12.0, fill=C["ink"], weight=800, maxw=202)
    p.text(386, 281, "previous generated view + noise", size=10.5, fill=C["muted"], maxw=202)
    p.arrow([(373, 278), (330, 278)], color=C["amber"], sw=1.8, dur=2.8)
    p.motion_dot("M 373 278 L 330 278", color=C["amber"], dur=4.2, r=3.1)
    p.arrow([(198, 304), (198, 331)], color=C["cobalt"], sw=1.8, dur=2.8)
    p.rect(68, 333, 260, 42, C["paper2"], C["cobalt"], .95, 8)
    p.text(80, 342, "去噪更新 → 当前可视化", size=11.8, fill=C["ink"], weight=800, maxw=236)
    p.arrow([(328, 354), (372, 354)], color=C["cobalt"], sw=1.8, dur=2.8)
    p.rect(374, 330, 226, 52, C["paper"], C["line"], .95, 8)
    p.text(386, 337, "8 张生成图 / 36fps 显示块", size=11.5, fill=C["ink"], weight=800, maxw=202)
    p.text(386, 357, "8/36 = 0.222 s；UVE 18Hz × 4 周期", size=10.5, fill=C["muted"], maxw=202)
    # timing strip
    strips = [
        (68, 164, "UVE 18 Hz", "每 UVE 帧被调度"),
        (246, 174, "1/2 个 TRIP 引擎", "跨 4 个周期分摊"),
        (434, 168, "≈4.5 块 / 秒", "与 18Hz/4 周期算术一致"),
    ]
    for sx, sw, big, small in strips:
        p.rect(sx, 396, sw, 46, C["paper2"], C["line2"], .9, 7)
        p.text(sx + 10, 402, big, size=11.0, fill=C["ink"], weight=800, maxw=sw - 20)
        p.text(sx + 10, 422, small, size=10.5, fill=C["muted"], maxw=sw - 20)
    p.panel(68, 456, 534, 72, fill=C["red_l"], stroke=C["red"], rx=9, bar="left", accent=C["red"])
    p.text(82, 464, "延迟：承认“a bit high”，但没给毫秒数", size=11.4, fill=C["red_d"], weight=800, maxw=508)
    p.text(82, 484, "提议：把更新的 UVE 特征插入 DiT 层间，声称可省约 35% 延迟；没有实现或测量，仍是提议。", size=10.5,
           fill=C["ink"], maxw=508, lh=13.9, box=(76, 480, 518, 40), max_lines=3)
    p.pulse(160, 190, C["cobalt"], r=3.2)
    # right evidence table
    p.panel(642, 124, 594, 420, fill=C["paper2"], stroke=C["line"], accent=C["amber"],
            rx=12, bar="top", shadow=True)
    p.text(660, 136, "B / 证据状态表：每个数字的证据等级", size=13.0, fill=C["ink"], weight=800, maxw=540)
    p.text(660, 167, "类目", size=10.5, fill=C["muted"], weight=700)
    p.text(748, 167, "来源 / 内容", size=10.5, fill=C["muted"], weight=700)
    p.text(1104, 167, "证据状态", size=10.5, fill=C["muted"], weight=700)
    p.line(660, 186, 1218, 186, C["line"], .9)
    rows = [
        (190, 44, "来源", "Musk 2026-11-22 帖文 + 工程师 Ashok 帖文 / 发布说明。", "一手自述", "vendor"),
        (238, 44, "资产", "无论文、无代码、无权重、无独立测量或公开 benchmark。", "全部缺失", "risk"),
        (286, 80, "算术", "8/36 = 4/18 = 0.222 s 只是块时长算术。36fps 是显示节奏，不是生成频率：8 图 / 0.222s = 4.5 块/秒；18Hz UVE 也不是生成 18 帧/秒。", "可算术推导", "plan"),
        (370, 68, "模型边界", "工程师称“同一端到端模型也渲染”；Musk 称“单独约 1B 分支”。张力之下，共享 UVE 特征最可能；仍是推断，不是公开架构。", "待核实", "preprint"),
        (442, 72, "延迟 / 优化", "承认当前延迟高（无 ms）。把新 UVE 特征插入 DiT 层间、声称省 ~35%，是 proposed，不是实测结果。", "提议 ≠ 结果", "risk"),
    ]
    for yy, hh, cat, ev, status, kind in rows:
        p.rect(656, yy, 562, hh - 5, C["paper"] if kind != "risk" else C["red_l"], C["line2"], .7, 7)
        p.text(666, yy + 9, cat, size=11.1, fill=C["ink"], weight=800, maxw=78)
        p.text(752, yy + 8, ev, size=10.6, fill=C["ink"], maxw=332, lh=13.7,
               box=(748, yy + 3, 346, hh - 11), max_lines=5)
        p.tag(1104, yy + 10, status, kind=kind, size=10.5, h=21, pad=5.5)
    # bottom replications
    p.panel(44, 560, 584, 226, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(60, 571, "mini-reality-view：工程参考，不是 Tesla 复现", size=12.5,
           fill=C["ink"], weight=800, maxw=548)
    p.tag(608, 568, "非官方 · 无 LICENSE", kind="risk", anchor="end", h=21, size=10.5)
    pipe = [
        (60, 120, "6 相机"),
        (188, 112, "3DGS 粗渲染"),
        (308, 164, "CausVid + VACE LoRA"),
        (480, 132, "追车视角清理"),
    ]
    for i, (bx, bw, txt) in enumerate(pipe):
        p.rect(bx, 594, bw, 28, C["cobalt_l"], C["cobalt_m"], .85, 6)
        p.text(bx + bw / 2, 600, txt, size=10.5, fill=C["cobalt_d"], weight=700, anchor="middle", maxw=bw - 10)
        if i < 3:
            p.arrow([(bx + bw, 608), (bx + bw + 8, 608)], color=C["cobalt"], sw=1.4, flow=False, end=True)
    rep1 = [
        "· 6×A6000：10–11 个新 fps，相机到屏幕约 3.4 s（p50）；832×480；8 帧块、3 步去噪。",
        "· 训练得巧：用前摄约 1.7s 后的真实帧监督附近视角 splat；移动车辆不进 loss；951 段、3000 步 LoRA。",
        "· 边界：无 LICENSE、权重未打包；依赖 nuScenes / CausVid 非商用；单卡路径暂停，不是 36fps 复现。",
    ]
    yy = 637
    for txt in rep1:
        p.text(60, yy, txt, size=10.6, fill=C["ink"], maxw=550, lh=14.1,
               box=(54, yy - 2, 568, 46), max_lines=3)
        yy += 46
    p.panel(644, 560, 592, 226, fill=C["paper2"], stroke=C["line"], accent=C["acid_d"],
            rx=12, bar="top", shadow=True)
    p.text(660, 571, "open-revisualizer：离线高斯场景 + 可选 Difix3D+ I2I", size=12.5,
           fill=C["ink"], weight=800, maxw=556)
    rep2 = [
        "· 离线 StreetGS 每段日志重建（静态背景 + 3D 轨迹车辆）；浏览器 three.js 相机回放；非 feed-forward 实时重建。",
        "· 可选 Difix3D+ 单步 I2I 清洞；4090 上 live lift + I2I 约 3 fps（≈336 ms/帧）；离线拟合 55 min。",
        "· 许可分层：代码 MIT，但 demo 场景 CC BY-NC-SA 4.0，Difix3D+ / gen 帧与 SegFormer-B0 非商用。",
        "· 价值：UI / 场景格式 / 诚实计时；不能当 3060 上的新视角生成器。",
    ]
    yy = 601
    for txt in rep2:
        p.text(660, yy, txt, size=10.6, fill=C["ink"], maxw=558, lh=14.0,
               box=(654, yy - 2, 576, 44), max_lines=3)
        yy += 43
    # bottom conclusions
    p.panel(44, 800, 1192, 94, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=12, bar="top", shadow=True)
    p.text(64, 811, "对 DriveRender：可以抄方法，不能抄光环", size=12.6, fill=C["white"], weight=800)
    p.text(64, 833, "可抄的四件事：共享视觉特征 · 回灌上一张生成图（加噪续接）· 低步蒸馏 · 按块预算延迟。",
           size=10.8, fill=C["acid"], maxw=548, weight=600)
    p.text(64, 856, "下一步最小对照：上一窗生成潜变量重加噪 vs 独立噪声（同 seed / 路线；测边界闪烁、漂移与延迟）。",
           size=10.7, fill=C["on_dark"], maxw=550, lh=14.0)
    p.text(660, 833, "不要做：把 36fps 当延迟证据；把 1B 分支搬上 3060；把显示节奏当生成频率。",
           size=10.8, fill=C["red_m"], maxw=550, weight=600)
    p.text(660, 856, "三只钟分开：观测 Hz · 新块节奏（4.5 块/s）· 显示 fps；没有实测就不写“实时”。",
           size=10.7, fill=C["on_dark"], maxw=550, lh=14.0)
    p.motion_dot("M 330 278 L 373 278", color=C["amber"], dur=4.1, r=3.0)
    return p.render()


# ===========================================================================
# 09 · 像素空间与潜空间入门
# ===========================================================================
@builder("09")
def build_09() -> str:
    p = Plate(dict(PLATES["09"], kicker="DRIVERENDER TRAINING ATLAS · 图 09 · 15", num="09"))
    p.panel(44, 124, 580, 238, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(60, 136, "A / Latent diffusion：先把序列压短，再在潜空间去噪", size=13.2,
           fill=C["ink"], weight=800, maxw=548)
    nodes = [
        (66, 68, "像素", "x", C["paper2"], C["line"], C["ink"]),
        (149, 92, "VAE", "encoder", C["amber_l"], C["amber"], C["amber_d"]),
        (256, 134, "latent z", "DiT 联合去噪", C["navy"], C["navy"], C["white"]),
        (405, 92, "VAE", "decoder", C["amber_l"], C["amber"], C["amber_d"]),
        (512, 68, "像素", "x̂", C["paper2"], C["line"], C["ink"]),
    ]
    for i, (nx, nw, l1, l2, fill, stroke, col) in enumerate(nodes):
        p.rect(nx, 178, nw, 66, fill, stroke, 1.0, 8)
        p.text(nx + nw / 2, 191, l1, size=11.7, fill=col, weight=800, anchor="middle", maxw=nw - 8)
        p.text(nx + nw / 2, 214, l2, size=10.5, fill=col if fill == C["navy"] else C["ink"],
               anchor="middle", maxw=nw - 8)
        if i < len(nodes) - 1:
            x2 = nodes[i + 1][0]
            p.arrow([(nx + nw + 1, 211), (x2 - 1, 211)], color=C["cobalt"] if i < 2 or i == 3 else C["amber"],
                    sw=1.6, dur=2.5)
    p.text(60, 259, "空间压缩示意：8× VAE 把 256² 图像压成 32² latent。序列短了，但编码有损——高频、小字与细纹理在进入去噪前已被压扁；VAE decoder 的解码时延另算。",
           size=10.6, fill=C["ink"], maxw=544, lh=14.3, box=(54, 254, 560, 48), max_lines=3)
    p.tag(60, 307, "序列短：token 少", fill=C["cobalt_l"], fg=C["cobalt_d"], stroke=C["cobalt_m"], h=22, size=10.5)
    p.tag(212, 307, "有损信息瓶颈", kind="risk", h=22, size=10.5)
    p.tag(352, 307, "解码延迟随分辨率上升", kind="plan", h=22, size=10.5)
    p.text(60, 342, "优点：成熟配方、显存 / 计算较低。代价：非端到端、高频损失、解码器独立占时。", size=10.5,
           fill=C["muted"], maxw=540)
    # right pixel pipeline
    p.panel(640, 124, 596, 238, fill=C["paper"], stroke=C["line"], accent=C["acid_d"],
            rx=12, bar="top", shadow=True)
    p.text(656, 136, "B / Pixel-space diffusion：直接在像素上联合去噪", size=13.2,
           fill=C["ink"], weight=800, maxw=560)
    p.rect(666, 178, 106, 66, C["paper2"], C["line"], 1.0, 8)
    p.text(719, 191, "像素 x_σ", size=11.7, fill=C["ink"], weight=800, anchor="middle")
    p.text(719, 214, "直接加噪", size=10.5, fill=C["muted"], anchor="middle")
    p.arrow([(773, 211), (787, 211)], color=C["acid_d"], sw=1.7, dur=2.6)
    p.motion_dot("M 773 211 L 787 211", color=C["cobalt"], dur=3.6, r=2.8)
    p.rect(790, 178, 228, 66, C["navy"], C["navy"], 1.0, 8)
    p.text(904, 191, "网络 f_θ：大 patch / 像素支路", size=11.7, fill=C["white"], weight=800,
           anchor="middle", maxw=210)
    p.text(904, 214, "跨像素注意力 / 卷积", size=10.5, fill=C["on_dark_muted"], anchor="middle")
    p.arrow([(1019, 211), (1035, 211)], color=C["acid_d"], sw=1.7, dur=2.6)
    p.pulse(1138, 195, C["amber"], r=3.0)
    p.rect(1040, 178, 180, 66, C["acid_l"], C["acid_d"], 1.0, 8)
    p.text(1130, 191, "预测 x / ε / v", size=11.7, fill=C["acid_d"], weight=800, anchor="middle")
    p.text(1130, 214, "直接是像素输出", size=10.5, fill=C["ink"], anchor="middle")
    p.text(656, 259, "没有 VAE encoder / decoder；直接在 RGB 上定义噪声路径与损失。", size=10.6,
           fill=C["ink"], maxw=550)
    p.text(656, 283, "≠ 每个像素各自独立扩散！", size=16.5, fill=C["acid_d"], weight=800, maxw=460)
    p.text(656, 311, "同一噪声水平下的所有像素联合去噪；一个像素的边缘、明暗和运动依赖邻近与远处像素。", size=10.7,
           fill=C["ink"], maxw=550, lh=14.2)
    p.text(656, 337, "无独立 VAE · 保留高频 · 端到端；代价是每 token 维度高、训练难。", size=10.6,
           fill=C["cobalt_d"], weight=600, maxw=560)
    # middle strip
    p.panel(44, 374, 640, 108, fill=C["paper2"], stroke=C["line"], rx=11)
    p.text(60, 384, "为什么像素必须联合去噪", size=11.8, fill=C["ink"], weight=800)
    # pixel grid
    import random
    rng = random.Random(904)
    palette = [C["paper"], C["cobalt_l"], C["amber_l"], C["acid_l"], C["red_l"]]
    gx, gy, cs = 62, 408, 13
    for rr in range(4):
        for cc in range(7):
            p.rect(gx + cc * (cs + 2), gy + rr * (cs + 2), cs, cs, palette[(rr * 3 + cc * 2 + rng.randint(0, 1)) % len(palette)],
                   C["line2"], .5, 2)
    p.path("M 110 431 C 154 408 175 466 222 443", stroke=C["red"], sw=1.8, dash="4 4")
    p.circle(95, 434, 4.0, C["cobalt"])
    p.circle(224, 445, 4.0, C["red"])
    p.text(246, 408, "一个像素的明暗、边缘和运动，依赖邻近与远处像素。像素扩散用卷积 / 注意力学习这种耦合；每个样本的整张图一起进入梯度。",
           size=10.7, fill=C["ink"], maxw=418, lh=14.3, box=(238, 403, 434, 70), max_lines=5)
    p.panel(700, 374, 536, 108, fill=C["paper2"], stroke=C["line"], rx=11)
    p.text(716, 384, "token 数不要只看一个数", size=11.8, fill=C["ink"], weight=800)
    p.rect(716, 408, 188, 20, C["cobalt_l"], C["cobalt_m"], .8, 5)
    p.text(724, 412, "像素 patch p=16：256 token × 768 维", size=10.5, fill=C["cobalt_d"], weight=700, maxw=178)
    p.rect(916, 408, 188, 20, C["amber_l"], C["amber_m"], .8, 5)
    p.text(924, 412, "VAE 8×：1024 token × C 维（示意）", size=10.5, fill=C["amber_d"], weight=700, maxw=174)
    p.text(716, 439, "256² 的 p=16 像素 patch 只有 16×16=256 个 token，但每个 token 是 16×16×3=768 维；VAE 8× 的 32² 是 1024 个更短 token。",
           size=10.6, fill=C["ink"], maxw=504, lh=14.1, box=(710, 435, 518, 44), max_lines=3)
    # prediction target table
    p.panel(44, 494, 1192, 312, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(60, 505, "预测目标对照：ε / v / x —— 网络到底该输出什么？", size=13.4,
           fill=C["ink"], weight=800, maxw=900)
    heads = [(62, 72, "目标"), (144, 224, "定义 / 网络输出"), (384, 380, "在高维像素上的含义"), (790, 414, "证据与边界")]
    for hx, hw, txt in heads:
        p.text(hx, 534, txt, size=10.6, fill=C["muted"], weight=700, maxw=hw)
    p.line(60, 553, 1220, 553, C["line"], .9)
    rows = [
        ("ε", "预测加到 x 上的噪声 ε", "必须保留当前噪声的全部细节；高维 patch 上对网络容量极不友好。",
         "JiT-B/16@256² 报告 ε/v-pred 无论配哪种损失都失败（FID 约 96–395）；x-pred 三种损失均可行。", C["red_l"], C["red_d"]),
        ("v", "预测速度场 v（符号约定随论文）", "带噪组合方向；仍需间接还原 x，高维下同样难。",
         "MeanFlow / iMF 用 v-loss 改写平均速度训练；pMF 则让网络输出 x、损失回归 v。", C["amber_l"], C["amber_d"]),
        ("x", "直接预测干净图像 x（或残差）", "输出落在近似图像流形上；高频细节由网络直接给出。",
         "JiT-G/16 FID 1.82；pMF 1-NFE FID 2.22@256、2.48@512。", C["acid_l"], C["acid_d"]),
    ]
    yy = 560
    for sym, definition, meaning, evidence, fill, col in rows:
        p.rect(60, yy, 1160, 68, fill, rx=7)
        p.text(74, yy + 18, sym, size=22.0, fill=col, weight=800, mono=True)
        p.text(146, yy + 12, definition, size=11.0, fill=C["ink"], weight=700, maxw=220, lh=14.0,
               box=(140, yy + 5, 234, 58), max_lines=3)
        p.text(386, yy + 12, meaning, size=10.8, fill=C["ink"], maxw=382, lh=14.1,
               box=(380, yy + 5, 396, 58), max_lines=3)
        p.text(792, yy + 12, evidence, size=10.8, fill=C["ink"], maxw=414, lh=14.1,
               box=(786, yy + 5, 426, 58), max_lines=3)
        yy += 76
    p.text(60, 790, "x-prediction 流形：干净图落在低维数据流形上；带噪的 ε / v 含噪声方向，容量有限时更难拟合。", size=10.6,
           fill=C["muted"], maxw=1120)
    # takeaway
    p.panel(44, 820, 1192, 64, fill=C["navy"], stroke=C["navy"],
            rx=12, bar="left", accent=C["acid"])
    p.text(66, 828, "取舍：像素空间不是“不要压缩”，而是把压缩从独立 VAE 移到网络内部。", size=12.8,
           fill=C["white"], weight=800, maxw=1110)
    p.text(66, 853, "对 DriveRender：先做小规模像素域时序细节器 / 残差精修，不重训整条视频主干；latent 仍是视频的务实默认。", size=10.8,
           fill=C["on_dark"], maxw=1110)
    return p.render()


# ===========================================================================
# 10 · 五条像素路线
# ===========================================================================
@builder("10")
def build_10() -> str:
    p = Plate(dict(PLATES["10"], kicker="DRIVERENDER TRAINING ATLAS · 图 10 · 15", num="10"))

    def card_base(x, y, w, h, num, title, accent, tagtxt, diagram_title=None):
        p.panel(x, y, w, h, fill=C["paper"], stroke=C["line"], rx=12, accent=accent,
                bar="top", shadow=True)
        p.text(x + 16, y + 13, num, size=21.0, fill=accent, weight=800, mono=True)
        p.text(x + 56, y + 14, title, size=16.5, fill=C["ink"], weight=800, maxw=w - 72)
        p.tag(x + 16, y + 43, tagtxt, fill=C["paper2"], fg=accent, stroke=C["line"], h=20, size=10.5)
        p.rect(x + 16, y + 72, w - 32, 92, C["paper2"], C["line2"], .9, 8)
        if diagram_title:
            p.text(x + 26, y + 78, diagram_title, size=10.5, fill=C["muted"], weight=600, maxw=w - 54)

    # --- PixelFlow
    cx, cy, cw, ch = 44, 124, 384, 350
    card_base(cx, cy, cw, ch, "01", "PixelFlow", C["cobalt"], "同一套权重 · 多分辨率级联 flow")
    p.text(cx + 28, 210, "同一组 DiT 权重（p=4，无 VAE）", size=10.6, fill=C["cobalt_d"], weight=700)
    for i, (lab, bw, bh) in enumerate([("32²", 50, 18), ("64²", 60, 24), ("128²", 70, 31), ("256²", 82, 39)]):
        bx = cx + 32 + i * 82
        p.rect(bx, 266 - bh, bw, bh, C["cobalt_l"], C["cobalt"], .9, 5)
        p.text(bx + bw / 2, 270, lab, size=10.5, fill=C["ink"], weight=700, anchor="middle", mono=True)
    p.path(f"M {cx + 58} 249 C {cx + 160} 226 {cx + 262} 226 {cx + 352} 232", stroke=C["amber"], sw=1.6, dash="4 4")
    p.text(cx + 162, 247, "高噪声 → 逐级升采样", size=10.5, fill=C["amber_d"], weight=600)
    bullets = [
        "· 逐级分辨率：高噪声阶段先低分，再升采样到 256²；相邻阶段条件线性插值 + renoising。",
        "· 无 VAE；像素 patch p=4、2D RoPE、绝对分辨率嵌入；文本 T2I 经每层 cross-attn。",
        "· 代价：最后全分辨率阶段仍占约 80% 推理时间；多步采样，不是少步法。",
    ]
    yy = cy + 176
    for txt in bullets:
        p.text(cx + 18, yy, txt, size=10.6, fill=C["ink"], maxw=cw - 36, lh=14.2,
               box=(cx + 12, yy - 2, cw - 24, 44), max_lines=3)
        yy += 38
    p.rect(cx + 16, cy + 282, cw - 32, 42, C["cobalt_l"], C["cobalt_m"], .8, 7)
    p.text(cx + 26, cy + 288, "FID 1.98 @ImageNet-256（Dopri5 + 阶段 CFG）｜class 677M / T2I 882M", size=10.5,
           fill=C["cobalt_d"], weight=700, maxw=cw - 52, lh=13.2, box=(cx + 20, cy + 285, cw - 40, 36), max_lines=2)
    p.text(cx + 18, cy + 330, "边界：非视频；多尺度 ≠ 低步数；高分辨率末段仍贵。", size=10.5, fill=C["muted"], maxw=cw - 36)

    # --- JiT
    cx, cy, cw, ch = 448, 124, 384, 350
    card_base(cx, cy, cw, ch, "02", "JiT", C["amber"], "大 patch raw RGB · 直接 x-prediction")
    # mini patch grid
    for rr in range(4):
        for cc in range(4):
            fillc = [C["amber_l"], C["paper"], C["cobalt_l"], C["acid_l"]][(rr + cc) % 4]
            p.rect(cx + 32 + cc * 11, 211 + rr * 11, 10, 10, fillc, C["amber"], .5, 1.8)
    p.text(cx + 84, 211, "raw RGB patch p×p", size=10.5, fill=C["ink"], weight=600)
    p.text(cx + 84, 231, "→ 线性嵌入 → plain ViT", size=10.5, fill=C["ink"], weight=600)
    p.arrow([(cx + 132, 255), (cx + 152, 255)], color=C["amber"], sw=1.5, flow=False)
    p.rect(cx + 156, 240, 112, 36, C["cobalt_l"], C["cobalt"], .85, 6)
    p.text(cx + 212, 249, "plain ViT", size=11.0, fill=C["cobalt_d"], weight=800, anchor="middle")
    p.arrow([(cx + 269, 258), (cx + 288, 258)], color=C["amber"], sw=1.5, flow=False)
    p.rect(cx + 292, 236, 68, 44, C["acid_l"], C["acid_d"], .85, 6)
    p.text(cx + 326, 247, "干净 x", size=10.8, fill=C["acid_d"], weight=800, anchor="middle")
    p.text(cx + 326, 263, "p×p×3", size=10.5, fill=C["ink"], anchor="middle", mono=True)
    bullets = [
        "· plain ViT 不分层；raw RGB 不重叠 patch → 线性嵌入 → Transformer → 直接输出 p×p×3 干净像素。",
        "· 先 x-pred 再转 v 算 L2 loss；高维 ε/v-pred 会崩，x-pred 配三种损失均可行。",
        "· 固定 256 个 token，p 随分辨率 16→32→64 拉大；算力平，每 token 维度暴增。",
    ]
    yy = cy + 176
    for txt in bullets:
        p.text(cx + 18, yy, txt, size=10.6, fill=C["ink"], maxw=cw - 36, lh=14.2,
               box=(cx + 12, yy - 2, cw - 24, 44), max_lines=3)
        yy += 38
    p.rect(cx + 16, cy + 282, cw - 32, 42, C["amber_l"], C["amber_m"], .8, 7)
    p.text(cx + 26, cy + 288, "FID 1.82（G/16, 600ep）｜512² G/32 1.78｜383 GFLOPs / 前向（G/16, 2B）", size=10.5,
           fill=C["amber_d"], weight=700, maxw=cw - 52, lh=13.2, box=(cx + 20, cy + 285, cw - 40, 36), max_lines=2)
    p.text(cx + 18, cy + 330, "边界：仅 ImageNet 类别条件；作者 PyTorch 重实现训练测于 8×H200。", size=10.5,
           fill=C["muted"], maxw=cw - 36)

    # --- PixelDiT
    cx, cy, cw, ch = 852, 124, 384, 350
    card_base(cx, cy, cw, ch, "03", "PixelDiT", C["acid_d"], "patch-DiT 全局 + PiT 像素级细节")
    p.rect(cx + 30, 207, cw - 60, 25, C["cobalt_l"], C["cobalt_m"], .8, 6)
    p.text(cx + 40, 213, "patch tokens → 26× patch-DiT → 语义 s_N", size=10.5, fill=C["cobalt_d"], weight=700)
    p.arrow([(cx + cw - 70, 233), (cx + cw - 70, 245)], color=C["cobalt"], sw=1.6, flow=False)
    p.rect(cx + 30, 246, cw - 60, 25, C["cobalt_l"], C["cobalt_m"], .8, 6)
    p.text(cx + 40, 252, "像素 tokens（Dpix=16）→ 4× PiT + pixel-wise AdaLN", size=10.5, fill=C["cobalt_d"], weight=700)
    bullets = [
        "· 26 层 patch-DiT 产语义；4 个 PiT 块在每个像素上做独立 scale/shift/gate，而非 patch 内广播。",
        "· compaction 绕过 HW² 注意力墙，但像素线性 / 逐像素计算仍在；p=16 时注意力序列长度降 p²=256 倍。",
        "· class 模型加 REPA（冻结 DINOv2，λ=0.5）；T2I 1.3B 另设 Gemma-2 文本编码器（非本图结果）。",
    ]
    yy = cy + 176
    for txt in bullets:
        p.text(cx + 18, yy, txt, size=10.6, fill=C["ink"], maxw=cw - 36, lh=14.2,
               box=(cx + 12, yy - 2, cw - 24, 44), max_lines=3)
        yy += 38
    p.rect(cx + 16, cy + 282, cw - 32, 42, C["cobalt_l"], C["cobalt_m"], .8, 7)
    p.text(cx + 26, cy + 288, "FID 1.61 @256² / 1.81 @512²｜XL 797M｜311→1352→7147 GFLOPs @256/512/1024²", size=10.5,
           fill=C["cobalt_d"], weight=700, maxw=cw - 52, lh=13.2, box=(cx + 20, cy + 285, cw - 40, 36), max_lines=2)
    p.text(cx + 18, cy + 330, "边界：静态图像；100 / 25 步采样；无 1–4 步蒸馏。", size=10.5, fill=C["muted"], maxw=cw - 36)
    p.pulse(cx + cw - 26, cy + 22, C["cobalt"], r=3.0)

    # --- DiP (wide)
    cx, cy, cw, ch = 44, 488, 586, 350
    card_base(cx, cy, cw, ch, "04", "DiP", C["cobalt"], "大 patch DiT + 联合训练的轻量 Patch Detailer Head")
    # custom diagram
    p.rect(cx + 26, 574, 140, 23, C["paper"], C["cobalt_m"], .8, 5)
    p.text(cx + 96, 578, "带噪 patch 局部像素", size=10.5, fill=C["ink"], weight=700, anchor="middle")
    p.arrow([(cx + 167, 585), (cx + 183, 585)], color=C["cobalt"], sw=1.4, flow=False)
    p.rect(cx + 186, 574, 156, 23, C["cobalt_l"], C["cobalt"], .8, 5)
    p.text(cx + 264, 578, "大 patch DiT（p=16）", size=10.5, fill=C["cobalt_d"], weight=700, anchor="middle")
    p.arrow([(cx + 343, 585), (cx + 360, 585)], color=C["cobalt"], sw=1.4, flow=False)
    p.rect(cx + 364, 574, 156, 23, C["paper"], C["line"], .8, 5)
    p.text(cx + 442, 578, "全局语义 s_i", size=10.5, fill=C["ink"], weight=700, anchor="middle")
    p.arrow(d=f"M {cx + 442} 598 C {cx + 442} 608 {cx + 442} 607 {cx + 442} 616", color=C["amber"], sw=1.5, flow=False)
    p.rect(cx + 26, 616, 140, 27, C["amber_l"], C["amber_m"], .8, 5)
    p.text(cx + 96, 622, "当前 patch 原始像素 + s_i", size=10.5, fill=C["ink"], weight=700, anchor="middle")
    p.arrow([(cx + 167, 630), (cx + 183, 630)], color=C["amber"], sw=1.4, flow=False)
    p.rect(cx + 186, 616, 334, 27, C["amber_l"], C["amber"], .8, 5)
    p.text(cx + 353, 622, "Patch Detailer：浅卷积 U-Net（每 patch 并行）→ 预测噪声", size=10.5, fill=C["ink"],
           weight=700, anchor="middle")
    bullets = [
        "· 大 patch DiT 只产全局语义；后接与主干联合训练的浅卷积 U-Net（4 下采样 + 4 上采样），输入当前 patch 带噪像素与 s_i。",
        "· 仅 +0.3% 参数（629M→631M），不是“只训头”；后置使 DiT 可当黑盒，也可复用预训练权重。",
        "· 推理 100×2 NFE，作者报 0.92s/图（硬件未说明）；512² FID 2.31。",
    ]
    yy = cy + 176
    for txt in bullets:
        p.text(cx + 18, yy, txt, size=10.6, fill=C["ink"], maxw=cw - 36, lh=14.2,
               box=(cx + 12, yy - 2, cw - 24, 44), max_lines=3)
        yy += 38
    p.rect(cx + 16, cy + 282, cw - 32, 42, C["cobalt_l"], C["cobalt_m"], .8, 7)
    p.text(cx + 26, cy + 288, "FID 1.79 @ImageNet-256（XL/16, 600ep）｜631M｜较既有像素模型最高 10× 推理加速（作者口径）", size=10.5,
           fill=C["cobalt_d"], weight=700, maxw=cw - 52, lh=13.2, box=(cx + 20, cy + 285, cw - 40, 36), max_lines=2)
    p.text(cx + 18, cy + 330, "边界：仅 ImageNet-256 类别条件；无 FLOPs / GPU 型号，0.92s 不可外推 3060。", size=10.5,
           fill=C["muted"], maxw=cw - 36)

    # --- PiD (wide)
    cx, cy, cw, ch = 650, 488, 586, 350
    card_base(cx, cy, cw, ch, "05", "PiD", C["acid_d"], "带噪 latent 条件像素扩散解码器 + 4×/8× 超分")
    # custom diagram: 4 boxes
    boxes = [
        (cx + 24, 112, "带噪 latent z_σ", "σ 调制 / 部分去噪也可"),
        (cx + 150, 142, "2D Conv adapter", "4 res-block + σ-gate"),
        (cx + 306, 146, "1.3B PixelDiT 先验", "每 2 层注入；PiT 不改"),
        (cx + 466, 96, "4 步 DMD2", "输出高分辨率像素"),
    ]
    for i, (bx, bw, l1, l2) in enumerate(boxes):
        fill = C["navy"] if i == 2 else (C["acid_l"] if i == 3 else C["paper2"])
        stroke = C["acid_d"] if i == 3 else (C["navy"] if i == 2 else C["cobalt"])
        p.rect(bx, 580, bw, 42, fill, stroke, .85, 6)
        p.text(bx + bw / 2, 586, l1, size=10.5, fill=C["white"] if i == 2 else C["ink"],
               weight=800, anchor="middle", maxw=bw - 8)
        p.text(bx + bw / 2, 602, l2, size=10.5, fill=C["on_dark_muted"] if i == 2 else C["muted"],
               anchor="middle", maxw=bw - 8)
        if i < 3:
            p.arrow([(bx + bw, 601), (boxes[i + 1][0] - 2, 601)], color=C["cobalt"], sw=1.4, flow=False)
    p.text(cx + 28, 634, "每 2 层 DiT 注入 adapter；σ 越大 gate 越弱。它是解码与 4×/8× 超分器，不替代生成器。", size=10.5,
           fill=C["muted"], maxw=cw - 56)
    bullets = [
        "· 把 VAE/RAE 解码与 4×/8× 超分统一成 p(x0|z,c) 像素扩散；主干从 1.3B PixelDiT T2I 先验扩到 2K。",
        "· 带噪 latent z̃σ=(1−σ)z+σξ（σ~U(0,0.8)）；ControlNet 式 2D Conv adapter 每两层注入，预训练平滑起步。",
        "· 三阶段：2K 先验微调 → adapter 联合训练 → DMD2 4 步蒸馏并蒸入 CFG；不是生成器替代，输出 4 步。",
    ]
    yy = cy + 176
    for txt in bullets:
        p.text(cx + 18, yy, txt, size=10.6, fill=C["ink"], maxw=cw - 36, lh=14.2,
               box=(cx + 12, yy - 2, cw - 24, 44), max_lines=3)
        yy += 38
    p.rect(cx + 16, cy + 282, cw - 32, 42, C["acid_l"], "#B8CD8B", .8, 7)
    p.text(cx + 26, cy + 288, "512² latent → 2048²：0.98s / 13.0GB（RTX5090 编译）｜GB200 约 209ms｜约 6× 快于级联扩散 SR", size=10.5,
           fill=C["acid_d"], weight=700, maxw=cw - 52, lh=13.2, box=(cx + 20, cy + 285, cw - 40, 36), max_lines=2)
    p.text(cx + 18, cy + 330, "边界：静态图像、无时间维；2K decoder 峰值 13.0GB 已超过 3060 12GB；Wan latent 不兼容。", size=10.5,
           fill=C["muted"], maxw=cw - 36)

    # bottom strip
    p.panel(44, 852, 1192, 52, fill=C["navy"], stroke=C["navy"],
            rx=11, bar="left", accent=C["red"])
    p.text(64, 860, "共同边界：五篇都是静态图像，无时间维、无相机位姿 / 历史；FID 的口径、步数、CFG 不同，不能直接排成跨论文排行榜。", size=10.7,
           fill=C["white"], maxw=1130)
    p.text(64, 880, "FID 不是驾驶几何、身份保持或时序一致性；PiD 的 4 步也不是 pMF 的 1-NFE。", size=10.5,
           fill=C["on_dark_muted"], maxw=1130)
    p.motion_dot("M 64 878 H 1216", color=C["acid"], dur=7.0, r=3.0)
    return p.render()


# ===========================================================================
# 11 · Pixel Mean Flows
# ===========================================================================
@builder("11")
def build_11() -> str:
    p = Plate(dict(PLATES["11"], kicker="DRIVERENDER TRAINING ATLAS · 图 11 · 15", num="11"))
    # top left: geometry + formulas
    p.panel(44, 124, 680, 384, fill=C["navy"], stroke=C["navy"], accent=C["amber"],
            rx=14, bar="top", shadow=True)
    p.text(62, 136, "两个空间：网络输出近似干净的 x，损失在速度空间算", size=13.8,
           fill=C["white"], weight=800, maxw=620)
    p.text(62, 174, "预测空间（x）：输出落在图像流形附近", size=10.7, fill=C["acid"], weight=700)
    # manifold curve
    p.text(78, 396, "图像流形：像图片的东西", size=10.7, fill=C["acid"], weight=700)
    curve = "M 80 454 C 145 444 174 420 230 434 C 276 446 312 454 374 426"
    p.path(curve, stroke=C["acid"], sw=2.4)
    p.text(62, 468, "示意：流形不是直线；带噪 z_t 远离它", size=10.5, fill=C["on_dark_muted"], maxw=310)
    # noisy point and output point
    p.circle(198, 266, 6.0, C["cobalt"], C["cobalt_m"], 1.6)
    p.text(154, 236, "z_t（带噪、离开流形）", size=10.9, fill=C["white"], weight=700, maxw=220)
    p.circle(230, 434, 6.5, C["acid"])
    p.text(242, 428, "x_θ(z_t,r,t)", size=11.8, fill=C["acid"], weight=800, mono=True)
    d_drop = "M 198 274 C 196 330 219 393 230 425"
    p.arrow(d=d_drop, color=C["acid"], sw=2.3, dur=3.5)
    p.motion_dot(d_drop, color=C["acid"], dur=4.5, r=3.6)
    p.text(78, 316, "网络直接输出 x_θ；x 输出留在低维图像流形上，避免直接回归带噪的 v / ε。",
           size=10.6, fill=C["on_dark"], maxw=310, lh=14.2)
    p.text(78, 348, "x_θ = z_t − t · u_θ(z_t,r,t)", size=11.2, fill=C["white"],
           weight=700, maxw=310, mono=True)
    # formula subpanel
    p.rect(414, 172, 288, 286, C["navy2"], C["cobalt"], .9, 10)
    p.text(428, 182, "x → u → V：把 x-pred 接回 MeanFlow", size=10.9, fill=C["amber_m"], weight=800, maxw=260)
    p.text(428, 202, "x_θ = z_t − t · u_θ", size=12.0, fill=C["white"], weight=700, maxw=260, mono=True)
    p.text(428, 224, "u_θ = (z_t − x_θ) / t", size=12.0, fill=C["acid"], weight=700, maxw=260, mono=True)
    p.text(428, 250, "V_θ = u_θ + (t−r) · sg(JVP)", size=11.5, fill=C["white"], weight=700, maxw=260, mono=True)
    p.text(428, 276, "L_pMF = ‖ V_θ − v ‖²，v = ε − x", size=11.5, fill=C["white"], weight=700, maxw=260, mono=True)
    p.line(428, 302, 688, 302, C["cobalt"], .8, opacity=.65)
    p.text(428, 311, "JVP 沿切向量 (v,0,1)；sg 截断目标支路。损失空间仍是瞬时速度 v，不是直接把 x 当回归目标。",
           size=10.5, fill=C["on_dark_muted"], maxw=260, lh=13.8, box=(422, 306, 272, 56), max_lines=4)
    p.text(428, 372, "r=t 退化为 JiT x-pred；r=0 为 ODE 端点。CFG 内化在 guidance token。", size=10.5,
           fill=C["on_dark_muted"], maxw=260, lh=13.8, box=(422, 367, 272, 46), max_lines=3)
    p.text(428, 424, "可选 LPIPS / ConvNeXt 感知损失，只对 x_θ 在 t≤阈值时施加。", size=10.5,
           fill=C["on_dark_muted"], maxw=260)
    p.text(62, 484, "x 只负责“像图”的参数化；JVP 把 x→u 转成平均速度，再回到 v-loss。", size=10.7,
           fill=C["on_dark"], maxw=640)
    # top right: two spaces flow
    p.panel(740, 124, 496, 384, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=14, bar="top", shadow=True)
    p.text(756, 136, "预测空间 ≠ 损失空间", size=14.6, fill=C["ink"], weight=800, maxw=460)
    p.text(756, 160, "把高维像素的“难回归”拆成：输出像图 + 损失仍有速度好性质。", size=10.6,
           fill=C["muted"], maxw=460)
    p.rect(756, 184, 464, 56, C["cobalt_l"], C["cobalt"], 1.0, 9)
    p.text(768, 191, "预测空间：网络输出 x_θ(z_t,r,t)", size=11.8, fill=C["cobalt_d"], weight=800, maxw=440)
    p.text(768, 213, "落在近似干净图像的低维流形上（像图片）", size=10.6, fill=C["ink"], maxw=440)
    p.arrow([(988, 240), (988, 263)], color=C["cobalt"], sw=1.8, dur=2.8)
    p.rect(756, 264, 464, 70, C["paper2"], C["line"], 1.0, 9)
    p.text(768, 271, "转换：u_θ=(z_t−x_θ)/t；V_θ=u_θ+(t−r)·sg(JVP)", size=10.9,
           fill=C["ink"], weight=800, maxw=440)
    p.text(768, 293, "把 x 输出送进 MeanFlow 平均速度恒等式；JVP 为前向方向导数，sg 截断二阶图。", size=10.6,
           fill=C["ink"], maxw=440, lh=14.1, box=(762, 288, 452, 42), max_lines=2)
    p.arrow([(988, 334), (988, 354)], color=C["acid_d"], sw=1.8, dur=2.8)
    p.rect(756, 356, 464, 62, C["acid_l"], C["acid_d"], 1.0, 9)
    p.text(768, 363, "损失空间：回归瞬时速度 v = ε − x", size=11.8, fill=C["acid_d"], weight=800, maxw=440)
    p.text(768, 386, "L=‖V_θ−v‖²；不要求网络直接吐出带噪的 v / ε", size=10.6, fill=C["ink"], maxw=440)
    p.text(756, 431, "为什么有效：高维原始像素里，干净 x 集中在低维流形；ε / v 含噪声方向，有限容量难回归。",
           size=10.6, fill=C["ink"], maxw=460, lh=14.2, box=(750, 426, 476, 42), max_lines=2)
    p.text(756, 478, "r=t 时退化为 JiT 的 x-pred；r=0 时端点生成；CFG 条件被内化。", size=10.6,
           fill=C["cobalt_d"], weight=600, maxw=460)
    p.pulse(1210, 172, C["cobalt"], r=3.0)
    # bottom left stats + comparison
    p.panel(44, 522, 680, 340, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(60, 535, "数字与边界：把 1-NFE 做成可训练目标", size=13.4, fill=C["ink"],
           weight=800, maxw=630)
    stat_cells = [
        (62, 194, C["cobalt_l"], C["cobalt_m"], "2.22", C["cobalt_d"], "FID @256²（H/16, 360ep）"),
        (270, 192, C["cobalt_l"], C["cobalt_m"], "2.48", C["cobalt_d"], "FID @512²（H/32）"),
        (476, 228, C["acid_l"], C["acid_d"], "1-NFE", C["acid_d"], "CFG 内化在 guidance token；真一次前向"),
    ]
    for sx, sw, fill, stroke, big, col, sub in stat_cells:
        p.rect(sx, 564, sw, 94, fill, stroke, 1.0, 9)
        p.text(sx + 14, 574, big, size=31.0 if big != "1-NFE" else 27.0, fill=col, weight=800, mono=True)
        p.text(sx + 14, 620, sub, size=10.5, fill=C["ink"], maxw=sw - 26, lh=13.5)
    p.text(62, 675, "对照 JiT x-pred：同是 x 预测，但不是同协议", size=11.6, fill=C["ink"], weight=800)
    p.text(64, 698, "方法 / 采样", size=10.5, fill=C["muted"], weight=700)
    p.text(238, 698, "训练目标", size=10.5, fill=C["muted"], weight=700)
    p.text(592, 698, "ImageNet FID", size=10.5, fill=C["muted"], weight=700, anchor="end")
    p.text(642, 698, "NFE", size=10.5, fill=C["muted"], weight=700, anchor="end")
    p.line(62, 716, 692, 716, C["line"], .8)
    comp_rows = [
        (722, "JiT-G/16", "x-pred · 50-step Heun", "1.82 @256²", "50", C["paper2"]),
        (750, "pMF H/16", "x→u→v · JVP", "2.22 @256² / 2.48 @512²", "1", C["acid_l"]),
    ]
    for ry, name, target, fid, nfe, fill in comp_rows:
        p.rect(62, ry, 630, 25, fill, rx=5)
        p.text(70, ry + 4, name, size=10.9, fill=C["ink"], weight=800)
        p.text(236, ry + 4, target, size=10.6, fill=C["ink"], maxw=170)
        p.text(592, ry + 4, fid, size=10.8, fill=C["ink"], weight=700, anchor="end", maxw=200)
        p.text(682, ry + 4, nfe, size=10.8, fill=C["ink"], weight=800, anchor="end", mono=True)
    p.text(62, 784, "同为 x 预测，但不是同协议：JiT 1.82 是 50 步；pMF 是真 1-NFE、从头训练、latent-free（不需要 VAE），代价是 JVP。",
           size=10.7, fill=C["ink"], maxw=630, lh=14.3, box=(56, 779, 646, 46), max_lines=3)
    p.text(62, 826, "成本：JAX/TPU、batch 1024、320/360 epoch、可选感知损失；仅 ImageNet 类别条件，无文本 / 几何 / 视频。", size=10.6,
           fill=C["muted"], maxw=630, lh=14.2, box=(56, 821, 646, 38), max_lines=3)
    # bottom right: takeaway
    p.panel(740, 522, 496, 340, fill=C["navy"], stroke=C["navy"], accent=C["amber"],
            rx=12, bar="top", shadow=True)
    p.text(756, 535, "对 DriveRender：能借什么、不能借什么", size=13.4, fill=C["white"], weight=800, maxw=460)
    p.tag(756, 563, "可借", kind="local", h=21, size=10.6)
    p.text(756, 592, "x 输出 + 速度损失解耦：未来给小像素细节头做消融——比较直接输出残差 / 干净图与输出 v / ε。",
           size=10.7, fill=C["on_dark"], maxw=446, lh=14.3, box=(750, 587, 464, 42), max_lines=3)
    p.tag(756, 632, "不可直上", kind="plan", h=21, size=10.6)
    p.text(756, 661, "pMF 不是把 Wan 的输出头一换就行：它需要从零 JVP、两时间条件与类别条件；V15/V21 已经冻结 / 蒸馏。",
           size=10.7, fill=C["on_dark"], maxw=446, lh=14.3, box=(750, 656, 464, 42), max_lines=3)
    p.tag(756, 701, "证据边界", kind="risk", h=21, size=10.6)
    p.text(756, 730, "仅 ImageNet 类别条件，无文本 / 几何 / 视频；JVP 训练昂贵；1-NFE 不等于视频实时。",
           size=10.7, fill=C["on_dark"], maxw=446, lh=14.3, box=(750, 725, 464, 42), max_lines=3)
    p.rect(756, 776, 464, 66, C["navy2"], C["acid"], .9, 8)
    p.text(768, 784, "下一步（G3 假设）", size=10.9, fill=C["acid"], weight=800)
    p.text(768, 805, "冻结 V15 + 小像素时序 refiner：同预算比 x/残差与 v/ε 输出，先留出路线 A/B。", size=10.6,
           fill=C["on_dark"], maxw=438, lh=14.0, box=(762, 800, 452, 38), max_lines=2)
    return p.render()


# ===========================================================================
# 12 · DLSS 不是扩散
# ===========================================================================
@builder("12")
def build_12() -> str:
    p = Plate(dict(PLATES["12"], kicker="DRIVERENDER TRAINING ATLAS · 图 12 · 15", num="12"))
    p.panel(44, 124, 1192, 330, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(62, 136, "A / DLSS 的输入合同：先有渲染器，再有神经重建 / 插帧", size=14.0,
           fill=C["ink"], weight=800, maxw=900)
    p.tag(1218, 134, "厂商技术报告 · 未独立测速", kind="vendor", anchor="end", h=22, size=10.5)
    p.tag(62, 168, "超分 / 光线重建（SR / RR）", kind="preprint", h=22, size=10.6)
    # lane 1
    p.rect(64, 196, 260, 74, C["paper2"], C["line"], .9, 8)
    p.text(76, 204, "输入：低分渲染帧 + 噪声 / 抖动", size=11.2, fill=C["ink"], weight=800, maxw=236)
    p.text(76, 226, "逐像素运动矢量 · 深度 · 相机矩阵", size=10.5, fill=C["ink"], maxw=236)
    p.text(76, 246, "前一帧 / 时间历史（引擎缓冲）", size=10.5, fill=C["muted"], maxw=236)
    p.arrow([(324, 233), (351, 233)], color=C["cobalt"], sw=1.8, dur=2.8)
    p.rect(354, 196, 390, 74, C["navy"], C["navy"], 8, rx=8)
    p.text(368, 204, "Transformer 时空重建 / Ray Reconstruction", size=11.7, fill=C["white"], weight=800, maxw=362)
    p.text(368, 225, "DLSS 4 RR：较前代 CNN 约 4× 计算 / 2× 参数，FP8", size=10.5, fill=C["on_dark"], maxw=362)
    p.text(368, 244, "DLSS 4.5 二代 SR Transformer：约 5× 计算（厂商报告）", size=10.5, fill=C["on_dark"], maxw=362)
    p.text(368, 261, "跨帧注意力 / 光流：何时信运动矢量、何时补全", size=10.5, fill=C["on_dark_muted"], maxw=362)
    p.arrow([(744, 233), (771, 233)], color=C["cobalt"], sw=1.8, dur=2.8)
    p.rect(774, 196, 444, 74, C["acid_l"], C["acid_d"], .9, 8)
    p.text(786, 204, "输出：高分辨率像素帧", size=11.4, fill=C["acid_d"], weight=800, maxw=420)
    p.text(786, 225, "抗锯齿 / 细节恢复；不能生成新的相机视角", size=10.5, fill=C["ink"], maxw=420)
    p.text(786, 245, "仍依赖低分渲染结果与精确运动矢量；错误 MV = 伪影", size=10.5, fill=C["ink"], maxw=420)
    # lane 2
    p.tag(62, 282, "多帧生成（MFG）", kind="plan", h=22, size=10.6)
    p.rect(64, 308, 260, 76, C["paper2"], C["line"], .9, 8)
    p.text(76, 316, "输入：渲染帧 1 + 渲染帧 2", size=11.2, fill=C["ink"], weight=800, maxw=236)
    p.text(76, 337, "必须拿到未来渲染帧；相机矩阵 / MV / 深度", size=10.5, fill=C["ink"], maxw=236)
    p.text(76, 356, "可选 UI hints；等待未来帧 = 排队时延", size=10.5, fill=C["muted"], maxw=236)
    p.arrow([(324, 346), (351, 346)], color=C["amber"], sw=1.8, dur=2.8)
    p.rect(354, 308, 390, 76, C["navy"], C["navy"], 8, rx=8)
    p.text(368, 316, "学习式帧插值 MFG（AI Optical Flow + 网络）", size=11.7, fill=C["white"], weight=800, maxw=362)
    p.text(368, 337, "DLSS 4：最多插入 3 个中间帧 → 4× 输出", size=10.5, fill=C["on_dark"], maxw=362)
    p.text(368, 357, "DLSS 4.5：最多插入 5 个 → 6× 输出（RTX 50 系）", size=10.5, fill=C["on_dark"], maxw=362)
    p.arrow([(744, 346), (771, 346)], color=C["amber"], sw=1.8, dur=2.8)
    p.rect(774, 308, 444, 76, C["amber_l"], C["amber"], .9, 8)
    p.text(786, 316, "输出：中间时刻的插值帧", size=11.4, fill=C["amber_d"], weight=800, maxw=420)
    p.text(786, 337, "不产生新视角 / 新物体；不能修缺失车体或遮挡", size=10.5, fill=C["ink"], maxw=420)
    p.text(786, 357, "不降低输入延迟；Reflex / 排队控制另算", size=10.5, fill=C["ink"], maxw=420)
    p.rect(64, 397, 1152, 42, C["navy"], C["navy"], 8, rx=7)
    p.text(78, 408, "不是扩散：没有噪声时间步、反向迭代去噪或 CFG 采样轨迹；只恢复 / 插值已有渲染信号，输入合同不同。",
           size=11.0, fill=C["white"], weight=700, maxw=1120)
    p.motion_dot("M 324 233 L 351 233", color=C["cobalt"], dur=4.2, r=3.0)
    # middle two panels
    p.panel(44, 468, 584, 232, fill=C["acid_l"], stroke=C["acid_d"], accent=C["acid_d"],
            rx=12, bar="top", shadow=True)
    p.text(60, 480, "三件可迁移的工程想法（全部需本地验证）", size=13.0, fill=C["acid_d"], weight=800, maxw=550)
    ideas = [
        (512, "01 高置信静态区：便宜确定性 warp / 对齐",
         "投影 / 可见性 / 遮挡置信度高 → 复用或运动补偿；低置信区让扩散补。"),
        (574, "02 时序累积 / 反馈",
         "历史缓冲 + 遮挡 / 置信度；把上一帧 / 上一窗当强先验，用边界闪烁闸门控漂移。"),
        (636, "03 不每帧全量重算",
         "拆重 / 轻网络：输入帧对算一次重部分，输出帧算轻部分；前馈细节器 / 超分先 profile 再谈实时。"),
    ]
    for yy, title, body in ideas:
        p.rect(60, yy + 2, 4, 42, C["acid_d"], rx=2)
        p.text(74, yy, title, size=11.2, fill=C["ink"], weight=800, maxw=524)
        p.text(74, yy + 20, body, size=10.6, fill=C["ink"], maxw=526, lh=14.0,
               box=(68, yy + 16, 540, 46), max_lines=3)
    p.panel(648, 468, 588, 232, fill=C["red_l"], stroke=C["red"], accent=C["red"],
            rx=12, bar="top", shadow=True)
    p.text(664, 480, "三条红线：DLSS 不是 DriveRender 的替代品", size=13.0, fill=C["red_d"], weight=800, maxw=550)
    reds = [
        (512, "① 不产生新视角",
         "帧生成只在两个已渲染帧间插值；不能生成未观察的车体、道路背面或任意新相机。"),
        (574, "② 输入合同不同",
         "需要低分渲染帧、真值逐像素运动矢量、深度 / 相机缓冲；驾驶数据没有游戏引擎真值缓冲。"),
        (636, "③ 插帧不修缺失，且有延迟",
         "运动矢量对镜面、透明、UI 不准；必须等未来帧；不降低首帧等待，也不能补出缺失车辆。"),
    ]
    for yy, title, body in reds:
        p.rect(664, yy + 2, 4, 42, C["red"], rx=2)
        p.text(678, yy, title, size=11.2, fill=C["ink"], weight=800, maxw=530)
        p.text(678, yy + 20, body, size=10.6, fill=C["ink"], maxw=532, lh=14.0,
               box=(672, yy + 16, 546, 46), max_lines=3)
    # bottom DriveRender landing
    p.panel(44, 714, 1192, 170, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=12, bar="top", shadow=True)
    p.text(64, 727, "对 DriveRender 的落点：warp + pixel detailer / refiner，而不是替换几何或扩散", size=13.6,
           fill=C["white"], weight=800, maxw=980)
    p.tag(1214, 722, "G3 假设", kind="plan", anchor="end", h=22, size=10.6)
    boxes = [
        (64, 220, "高置信静态区", "几何可信 → 安全 warp / 累积"),
        (302, 220, "低置信 / 动态区", "保留扩散生成；不让 warp 覆盖车体"),
        (540, 234, "输出前：轻量时序像素 refiner", "冻结 V15 latent / 输出后，小网络残差"),
        (792, 200, "同类基线对照", "无 warp / 无 refiner；同 seed"),
        (1010, 206, "验收指标", "LPIPS/MAE · 闪烁 · 端到端 ms"),
    ]
    for i, (bx, bw, title, sub) in enumerate(boxes):
        fill = C["navy2"]
        stroke = C["acid"] if i == 2 else C["cobalt_m"]
        p.rect(bx, 758, bw, 50, fill, stroke, .85, 7)
        p.text(bx + 10, 765, title, size=10.6, fill=C["white"], weight=800, maxw=bw - 18)
        p.text(bx + 10, 785, sub, size=10.5, fill=C["on_dark_muted"], maxw=bw - 18)
        if i < 4:
            p.arrow([(bx + bw, 783), (boxes[i + 1][0] - 2, 783)], color=C["acid"], sw=1.5, dur=2.4)
    p.text(64, 825, "第一步：冻结 V15，离线测高置信静态 mask 上的 warp；再加小像素残差。先单帧 / 短片段，不在 3060 上重训全视频扩散。",
           size=10.7, fill=C["on_dark"], maxw=1130, lh=14.0)
    p.text(64, 852, "不能调用 DLSS 替代主干；4.5 SR 的 5× 计算、MFG 的 6× 倍率与 1ms 都是厂商在 4090/5090 特定场景的数字，不是 3060 预算。",
           size=10.6, fill=C["amber_m"], maxw=1130, lh=14.0, box=(58, 847, 1150, 32), max_lines=2)
    p.pulse(1185, 742, C["acid"], r=3.0)
    return p.render()


# ===========================================================================
# 13 · 现状 V15/V21 vs 目标架构
# ===========================================================================
@builder("13")
def build_13() -> str:
    p = Plate(dict(PLATES["13"], kicker="DRIVERENDER TRAINING ATLAS · 图 13 · 15", num="13"))
    # top current
    p.panel(44, 124, 1192, 172, fill=C["navy"], stroke=C["navy"], accent=C["amber"],
            rx=13, bar="top", shadow=True)
    p.text(64, 136, "现状 / V15 + V21：每一步都在重复算同一组窗口条件", size=14.0, fill=C["white"],
           weight=800, maxw=760)
    p.tag(1214, 134, "冻结主干 · 2 Euler", kind="plan", anchor="end", h=22, size=10.6)
    p.text(64, 171, "同一窗口的 15 个潜帧（每个潜帧约 1,560 token → 约 23,400 token）", size=10.8,
           fill=C["on_dark_muted"], maxw=600)
    # token groups
    groups = [("H×3", 3, C["cobalt_l"], C["cobalt"]), ("G×5", 5, C["amber_l"], C["amber"]),
              ("R×2", 2, C["acid_l"], C["acid_d"]), ("Z×5", 5, C["white"], C["red"])]
    tx = 64
    for gi, (gname, cnt, fill, stroke) in enumerate(groups):
        start = tx
        for j in range(cnt):
            p.rect(tx, 197, 20, 24, fill, stroke, .8, 4)
            tx += 23
        mid = (start + tx - 3) / 2
        p.text(mid, 226, gname, size=10.5, fill=stroke if fill != C["white"] else C["red_m"],
               weight=800, anchor="middle")
        tx += 10 if gi < 3 else 0
    p.text(460, 178, "15 个潜帧都进 30 层 Wan 1.3B 主干", size=13.5, fill=C["white"], weight=800, maxw=360)
    p.text(460, 208, "第 1 步：全量重算 → 第 2 步：仍全量重算。", size=10.8, fill=C["amber_m"], weight=600, maxw=360)
    p.text(460, 232, "H/G/R 在每个窗口内是静态条件，却与 Z 一起在每一步被重新编码。", size=10.6,
           fill=C["on_dark"], maxw=352, lh=14.0)
    # V21 head inset
    p.rect(842, 162, 378, 108, C["navy2"], C["cobalt"], .9, 9)
    p.text(856, 171, "V21：只在冻结主干上加 3 个线性岭回归头", size=11.4, fill=C["white"], weight=800, maxw=352)
    p.text(856, 194, "3 × 98,304 = 294,912 参数", size=16.2, fill=C["acid"], weight=800, maxw=350, mono=True)
    p.text(856, 220, "≈ 0.02% × 1.493B 主干；V20 单头 98,304 参数", size=10.5, fill=C["on_dark_muted"], maxw=350)
    p.line(856, 240, 1204, 240, C["cobalt"], .9, opacity=.7)
    p.text(856, 248, "主干 / VAE / 条件全部冻结；只拟合输出残差，无 DMD、无 JVP。", size=10.5,
           fill=C["on_dark"], maxw=350)
    # middle target phases
    p.panel(44, 308, 1192, 340, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=13, bar="top", shadow=True)
    p.text(64, 320, "目标架构假设：围绕“只把 Z 放进逐步去噪器”重组；全部是待测假设", size=14.0,
           fill=C["ink"], weight=800, maxw=900)
    p.tag(1214, 317, "不是已测加速", kind="risk", anchor="end", h=22, size=10.6)
    phases = [
        ("A", "可训练 flow-map 适配器", "G1 → G2", C["cobalt"], C["cobalt_l"],
         "接在冻结 V15 主干：整层 attention / FFN LoRA\n的 flow-map 适配器（2 NFE 或 n≤4）；\nPSR Eq.9 两步→一步；2 步教师 + 自历史。\n必须训练 LoRA/适配器，不是又一个岭回归头。"),
        ("B", "可分离上下文编码器", "G4", C["amber"], C["amber_l"],
         "窗口级 H/G/R + 几何射线 + 参考 → 重度上下文编码器每窗口一次，缓存 KV；逐步轻解码器只对 Z 去噪。要重训/分离主干，不能只贴 SCD 标签。"),
        ("C", "像素域时序细节器", "G3", C["acid_d"], C["acid_l"],
         "冻结 V15 latent / 输出之后：先小规模时序像素残差 refiner；高置信静态区安全 warp；PiD 式全解码器后置。必须训练小 refiner，不替换几何。"),
        ("D", "因果缓存与长状态", "G4+", C["navy"], C["paper2"],
         "pinned BOS / 锚帧 + rolling window；跨窗 KV / 状态缓存；只保留必要历史以控漂移。需要先做状态消融与数据许可审计，再谈流式。"),
    ]
    for i, (code, title, gate, accent, fill, body) in enumerate(phases):
        x = 62 + i * 292
        p.panel(x, 354, 280, 238, fill=fill, stroke=accent, rx=10, accent=accent,
                bar="top", shadow=False, sw=1.0)
        p.text(x + 14, 365, f"{code} / {title}", size=13.2, fill=C["ink"], weight=800, maxw=252)
        p.tag(x + 14, 393, gate, fill=C["paper"], fg=accent, stroke=C["line"], h=21, size=10.5)
        p.text(x + 14, 426, body, size=10.6, fill=C["ink"], maxw=252, lh=14.3,
               box=(x + 6, 422, 268, 164), max_lines=10)
    p.text(64, 608, "阶段顺序不是产品路线：A 是可训练性入口，B/D 是换架构的重训支线，C 是可独立验证的小像素域试验；所有时延必须实测。",
           size=10.7, fill=C["muted"], maxw=1130)
    # bottom accounting + gates
    p.panel(44, 660, 1192, 234, fill=C["navy"], stroke=C["navy"], accent=C["acid"],
            rx=13, bar="top", shadow=True)
    p.text(64, 672, "算账与闸门：钱花在重复算的条件，不是第 23 个头", size=13.8, fill=C["white"],
           weight=800, maxw=760)
    p.tag(1214, 669, "公式 + 假设性粗算", kind="plan", anchor="end", h=22, size=10.6)
    p.rect(64, 700, 702, 42, C["navy2"], C["red"], .9, 8)
    p.text(78, 708, "现状（V15 两步）：C_now = NFE × (H+G+R+Z) = 2 × (3+5+2+5) = 30 个全主干潜帧当量 / 窗",
           size=11.3, fill=C["white"], weight=600, maxw=676, mono=False)
    p.rect(64, 748, 702, 48, C["navy2"], C["acid"], .9, 8)
    p.text(78, 755, "假设：C_sep = 1 × Enc(H+G+R, rays, KV) + NFE × Dec(Z)", size=11.7,
           fill=C["acid"], weight=700, maxw=675, mono=True)
    p.text(78, 777, "H=3, G=5, R=2, Z=5；Dec 是轻解码器，仍需每步运行；Enc 每窗口只跑一次。", size=10.5,
           fill=C["on_dark_muted"], maxw=676)
    p.motion_dot("M 66 770 L 764 770", color=C["acid"], dur=6.0, r=3.0)
    p.text(64, 810, "层-潜帧粗算（仅示意，不是 FLOPs / 时延）：30 层 × 15 潜帧 × 2 步 = 900；假设 E=30 层、D=16 层、n=4：30×10 + 16×5×4 = 620。未计条件处理、VAE 解码与注意力形状；真实毫秒必须由 G1–G4 测量。",
           size=10.6, fill=C["on_dark"], maxw=704, lh=14.2, box=(58, 805, 720, 76), max_lines=5)
    gates = [
        ("G0", "先量当前 V15/V21 运行时与显存", C["cobalt_m"]),
        ("G1", "真实目标视角 LoRA 流匹配：先证可训练", C["cobalt"]),
        ("G2", "PSR 2→1 + 自历史 rollout：同算力 A/B", C["amber"]),
        ("G3", "像素时序细节器：冻结 V15，先小后大", C["acid"]),
        ("G4", "可分离 SCD / cache：前三闸有正信号后", C["acid"]),
    ]
    gy = 696
    for gno, txt, col in gates:
        p.circle(806, gy + 11, 11.0, C["navy2"], col, 1.0)
        p.text(806, gy + 5, gno, size=10.5, fill=col, weight=800, anchor="middle", mono=True)
        p.text(826, gy + 3, txt, size=10.7, fill=C["white"], maxw=380)
        gy += 27
    p.text(794, 838, "没有实测，不写加速；没有过闸，不换主干。", size=10.8, fill=C["amber_m"], weight=700, maxw=414)
    p.pulse(1185, 686, C["acid"], r=3.0)
    return p.render()


# ===========================================================================
# 14 · 训练路线图
# ===========================================================================
@builder("14")
def build_14() -> str:
    p = Plate(dict(PLATES["14"], kicker="DRIVERENDER TRAINING ATLAS · 图 14 · 15", num="14"))
    p.panel(44, 124, 1192, 96, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(62, 135, "阶段闸门：水平推进，任一闸失败就停在原地", size=13.0, fill=C["ink"], weight=800)
    p.tag(1218, 132, "预算为建议 · 非论文数据", kind="plan", anchor="end", h=21, size=10.5)
    centers = [122, 320, 518, 716, 914, 1112]
    gate_data = [
        ("G0", "基线", "0 训练 · 1–2 天", C["navy"]),
        ("G1", "可训练性", "1–3 天 · 单卡", C["cobalt"]),
        ("G2", "一步 / 自历史", "3–5 天 · 单卡", C["amber"]),
        ("G3", "像素细节器", "2–4 天 · 单卡", C["acid_d"]),
        ("G4", "可分离 SCD", "前 3 闸过才做", C["amber_d"]),
        ("G5", "类 Tesla 在线", "远期 · 多卡", C["red"]),
    ]
    p.line(122, 164, 1112, 164, C["line"], 2.0)
    for i, (gno, name, budget, col) in enumerate(gate_data):
        cx = centers[i]
        p.circle(cx, 164, 16, col, C["paper"], 2.2)
        p.text(cx, 158, gno, size=11.2, fill=C["white"], weight=800, anchor="middle", mono=True)
        p.text(cx, 184, f"{gno} {name}", size=11.0, fill=C["ink"], weight=800, anchor="middle", maxw=186)
        p.text(cx, 200, budget, size=10.5, fill=C["muted"], anchor="middle", maxw=186)
        if i < len(gate_data) - 1:
            p.arrow([(cx + 18, 164), (centers[i + 1] - 18, 164)], color=C["muted"], sw=1.5, dur=2.7)
    p.motion_dot("M 122 164 L 1112 164", color=C["amber"], dur=7.5, r=3.2)
    p.pulse(1190, 145, C["cobalt"], r=3.0)
    # table header
    p.rect(44, 232, 1192, 30, C["navy"], C["navy"], 8, rx=7)
    heads = [(56, "闸门 / 预算", 84), (160, "核心问题", 178), (356, "数据", 148),
             (526, "损失 / 训练", 164), (716, "成功标准 / 验收", 266), (1006, "停止线", 212)]
    for hx, txt, hw in heads:
        p.text(hx, 241, txt, size=10.5, fill=C["white"], weight=700, maxw=hw)
    gates = [
        ("G0", "0 训练\n1–2 天", C["navy"],
         "当前 V15 两步 + V21 头的真实端到端时延、峰值显存与质量是多少？",
         "3 条留出路线 × 多 seed；同场景、同历史、同尺寸（320×192 优先）。",
         "不训练；只做 profiling、回归清单与许可证清单。",
         "分阶段耗时、峰值显存、MAE/LPIPS、边界闪烁全部入账；3060 12GB 跑通。",
         "口径不统一、显存溢出或基线跑不通 → 先修环境，不进 G1。"),
        ("G1", "单卡\n1–3 天", C["cobalt"],
         "V15 冻结主干能否用多层 LoRA 在真实目标视角上学到信号？",
         "真实目标视角小数据集；按路线留出，固定 seed / 窗口协议。",
         "流匹配 / 速度 MSE；只训多层 attention/FFN LoRA；冻结 VAE 与文本编码器。",
         "留出路线多 seed 改善且置信区间不重叠（预先注册）；训练峰值 ≤ 12GB；可复跑。",
         "无稳定留出收益，或只记住训练路线 → 停；不扩大主干更新。"),
        ("G2", "单卡\n3–5 天", C["amber"],
         "两步教师净位移（PSR Eq.9）与自历史 rollout 能否让一步学生稳定？",
         "真实目标窗 + 冻结 V15 两步终点 / 中间 latent；区分首窗 / 续窗；学生自历史。",
         "PSR-target MSE + 必要的端点流匹配；小容量头 / LoRA；教师 stop-grad。",
         "较 G0/G1 同算力 A/B：跟车与真实前摄不退化，边界闪烁下降，多 seed 可复现。",
         "一步质量仍显著差于两步，或自历史漂移 → 一步不替换默认，保留两步。"),
        ("G3", "单卡\n2–4 天", C["acid_d"],
         "像素域小残差能否提升真实感 / 高频而不破坏几何？",
         "真实目标帧 + 高置信静态 warp mask；动态区小比例；同场景同 seed 对照。",
         "冻结 V15 输出上的像素残差 / 流匹配，加可选几何 / 时序一致性；先小网络。",
         "对比“无 warp”“无 refiner”两基线：LPIPS/MAE 改善、闪烁不升、端到端毫秒不超预算。",
         "收益只在静态像素或只变锐但 PSNR/几何变差 → 停；不升级全解码器。"),
        ("G4", "前 3 闸过\n才立项", C["amber_d"],
         "把 H/G/R 编码一次、Z 逐步轻解码，真实计时是否变化？",
         "同窗口 H3/G5/R2/Z5、KV / 几何 / 历史缓存；离线 profile + 小规模消融。",
         "先不预训练；若做则需重训编码器 / 解码器（SCD 式分离）或蒸馏；不能只贴标签。",
         "端到端毫秒下降且质量 / 时序不退化；缓存命中与显存达标；有可复跑日志。",
         "只减 DiT NFE 不减端到端时间，或质量掉 → 停；不得宣称实测加速。"),
        ("G5", "多卡\n远期", C["red"],
         "上一窗生成潜变量重加噪续接 + 流式吞吐，能否降低边界闪烁 / 延迟？",
         "同路线同 seed：上一窗生成潜变量重加噪 vs 独立噪声；8 帧块 / 36fps 显示只作算术。",
         "先零训练对照；若训练则少步 + 自历史；不要先上 1B 分支。",
         "相机到屏幕延迟、块节奏（块/s）、漂移/闪烁、几何保持分列；边界改善且时延不更差。",
         "只改善显示流畅度或长时漂移更大 → 停；不声称 36fps 实时。"),
    ]
    ry = 266
    for gno, budget, col, q, data, loss, accept, stop in gates:
        p.rect(44, ry, 1192, 79, C["paper"] if (int(gno[1]) % 2 == 0) else C["paper2"],
               C["line2"], .7, 8)
        p.rect(44, ry, 5, 79, col, rx=2)
        p.text(56, ry + 8, gno, size=16.5, fill=col, weight=800, mono=True)
        p.text(56, ry + 34, budget.replace("\n", " · "), size=10.5, fill=C["ink"], weight=700, maxw=84, lh=13.5,
               box=(50, ry + 29, 94, 44), max_lines=2)
        for tt, tx, tw in [(q, 156, 182), (data, 354, 152), (loss, 524, 168),
                           (accept, 714, 272), (stop, 1004, 216)]:
            p.text(tx, ry + 8, tt, size=10.5, fill=C["ink"], maxw=tw, lh=13.4,
                   box=(tx - 4, ry + 4, tw + 8, 72), max_lines=5)
        ry += 82
    # bottom do-not list
    p.panel(44, 766, 1192, 136, fill=C["navy"], stroke=C["navy"], accent=C["red"],
            rx=12, bar="top", shadow=True)
    p.text(64, 778, "不做的顺序（按当前证据与 12GB 约束）", size=13.0, fill=C["white"], weight=800, maxw=760)
    p.tag(1214, 773, "先写停止线", kind="risk", anchor="end", h=22, size=10.6)
    left = [
        "✕ 不再加岭回归头：V20→V21 已显示监督 / 容量边界。",
        "✕ 不做冻结残差注入：V22 真实前摄回退，不替换默认。",
        "✕ 没有双向教师不做 DMD：教师 + 辅助去噪器都不可少。",
    ]
    right = [
        "✕ 不从零全像素视频扩散：数据 / 算力 / 时序证据都不足。",
        "✕ 不声称 36fps：显示节奏 ≠ 生成频率 ≠ 相机到屏幕延迟。",
        "✕ 数据许可未清权不上线：nuScenes/CausVid/AV2/Difix 各层条款不同。",
    ]
    for i, txt in enumerate(left):
        p.text(64, 810 + i * 24, txt, size=10.7, fill=C["on_dark"], maxw=564)
    for i, txt in enumerate(right):
        p.text(650, 810 + i * 24, txt, size=10.7, fill=C["on_dark"], maxw=564)
    return p.render()


# ===========================================================================
# 15 · 证据台账
# ===========================================================================
@builder("15")
def build_15() -> str:
    p = Plate(dict(PLATES["15"], kicker="DRIVERENDER TRAINING ATLAS · 图 15 · 15", num="15"))
    # top left PDFs ledger
    p.panel(44, 124, 706, 446, fill=C["paper"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(60, 136, "13 篇本地 PDF：按主题分组（arXiv ID）", size=13.6, fill=C["ink"], weight=800, maxw=650)
    p.text(60, 158, "docs/training/papers/ · 本轮一律按预印本处理；同行评审状态未核实", size=10.5,
           fill=C["muted"], maxw=650)
    legend = [("同行评审：未核实", "peer"), ("预印本：13 PDF", "preprint"),
              ("厂商声称", "vendor"), ("代码核查", "code"), ("本地实测", "local")]
    lx = 60
    for txt, kind in legend:
        w = p.tag(lx, 177, txt, kind=kind, h=20, size=10.5, pad=5.5)
        lx += w + 6
    def pdf_item(x, y, name, code):
        p.text(x, y + 5, name, size=10.8, fill=C["ink"], weight=700, maxw=111)
        p.text(x + 110, y + 5, code, size=10.5, fill=C["muted"], maxw=90, mono=True)
        p.tag(x + 330, y + 1, "预印本", kind="preprint", anchor="end", h=20, size=10.5, pad=5.0)
    p.text(60, 211, "一步 / 蒸馏（5）", size=11.5, fill=C["cobalt_d"], weight=800)
    for i, (name, code) in enumerate([
        ("MeanFlow", "2505.13447"), ("iMF", "2512.02012"), ("AnyFlow", "2605.13724"),
        ("AnyFlow 2.0", "2612.05524"), ("FlashRender", "2609.03563"),
    ]):
        pdf_item(60, 235 + i * 27, name, code)
    p.text(60, 379, "驾驶世界模型（2）", size=11.5, fill=C["cobalt_d"], weight=800)
    for i, (name, code) in enumerate([("Waypoint-2", "2612.08135"), ("GenOne", "2611.41524")]):
        pdf_item(60, 403 + i * 27, name, code)
    p.text(404, 211, "像素空间（6）", size=11.5, fill=C["cobalt_d"], weight=800)
    for i, (name, code) in enumerate([
        ("PixelFlow", "2504.07963"), ("JiT", "2511.13720"), ("PixelDiT", "2511.20645"),
        ("DiP", "2511.18822"), ("Pixel Mean Flows", "2601.22158"), ("PiD", "2605.23902"),
    ]):
        pdf_item(404, 235 + i * 27, name, code)
    # DLSS extra card
    p.rect(404, 408, 330, 144, C["amber_l"], C["amber"], 1.0, 9)
    p.rect(404, 408, 5, 144, C["amber"], rx=2)
    p.text(420, 417, "DLSS 4 / 4.5：厂商资料（不计 13 篇）", size=10.9, fill=C["amber_d"], weight=800, maxw=302)
    p.text(420, 440, "6 个 HTML 官方网页快照 + 2 份 SDK 指南 PDF（非本地 arXiv 论文）。",
           size=10.5, fill=C["ink"], maxw=300, lh=13.8, box=(414, 435, 314, 44), max_lines=3)
    p.text(420, 485, "SR / RR：前馈时空重建；MFG：帧插值；不是扩散。", size=10.5, fill=C["ink"], maxw=300)
    p.text(420, 506, "厂商报告，未独立测速；SDK 需游戏引擎缓冲。", size=10.5, fill=C["muted"], maxw=300)
    p.text(60, 545, "注：13 = 5 + 2 + 6 篇 PDF；DLSS 快照不计入。", size=10.5, fill=C["muted"], maxw=320)
    # top right repo ledger
    p.panel(764, 124, 472, 446, fill=C["paper"], stroke=C["line"], accent=C["acid_d"],
            rx=12, bar="top", shadow=True)
    p.text(780, 136, "开源状态台账：官方性、代码与权重", size=13.2, fill=C["ink"], weight=800, maxw=440)
    repos = [
        ("AnyFlow 1.0 / 2.0", "代码 + HF LoRA", "local",
         "NVlabs/AnyFlow 官方；1.0 四个 trainer；2.0 为 LoRA 集合，无 1.3B 版。", 164, 54),
        ("FlashRender", "代码 + 3 checkpoint", "local",
         "官方 Apache-2.0；epoch_20 / meanflow_epoch_20 / onpolicy_epoch_5。", 222, 54),
        ("PixelFlow · JiT · PixelDiT · DiP · pMF · PiD", "代码 / 权重可查", "code",
         "PixelDiT 非商用、DiP 未标 LICENSE、PiD Apache-2.0、pMF MIT。", 280, 58),
        ("GenOne", "README only", "risk",
         "仓库仅 README，coming soon；无 LICENSE / 代码 / 权重。", 342, 52),
        ("Waypoint-2", "world_engine = 1.5", "plan",
         "链接仓仅 Waypoint-1.5（GPL-3.0）；HF 止于 1.5，无 W2 代码 / 权重。", 398, 54),
        ("Tesla Reality View", "无资产", "risk",
         "无论文 / 代码 / 权重 / 独立测量；仅厂商帖文。", 456, 52),
    ]
    for name, status, kind, body, yy, hh in repos:
        p.rect(780, yy, 440, hh - 5, C["paper2"], C["line2"], .7, 7)
        p.rect(780, yy, 4, hh - 5, EVIDENCE[kind][1], rx=1.5)
        p.text(792, yy + 6, name, size=11.2, fill=C["ink"], weight=800, maxw=286)
        p.tag(1214, yy + 4, status, kind=kind, anchor="end", h=20, size=10.5, pad=5.0)
        p.text(792, yy + 26, body, size=10.5, fill=C["ink"], maxw=414, lh=13.4,
               box=(786, yy + 23, 430, hh - 28), max_lines=2)
    p.text(780, 521, "审计：16 个 GitHub 仓库（含非官方）/ 2026-12-20；来自 API、README 与树，非运行测试。",
           size=10.5, fill=C["muted"], maxw=438, lh=13.6, box=(774, 517, 452, 42), max_lines=3)
    # bottom left hardware
    p.panel(44, 584, 706, 236, fill=C["navy"], stroke=C["navy"], accent=C["red"],
            rx=12, bar="top", shadow=True)
    p.text(62, 596, "算力与硬件：没有一套旗舰训练能放进 RTX 3060 12GB", size=12.8,
           fill=C["white"], weight=800, maxw=650)
    hw = [
        ("AnyFlow 2.0：16×GB200；Wan 14B 1000 iter ≈ 8h；FLUX ≈ 3.4h。", C["acid"]),
        ("FlashRender：8×RTX PRO 6000，约 2 周；81 帧 480×832，三阶段。", C["amber_m"]),
        ("Waypoint-2：1.49B；仅声称 RTX 3060 11.72 FPS，代码 / 权重未发布；数据 / 训练算力未披露。", C["on_dark"]),
        ("MeanFlow/iMF：610–676M 从零、JAX/TPU；AnyFlow 1.0 计时 8×H100；GenOne 384 加速器；PiD 2K decoder 峰值 13.0GB 已超 12GB。", C["on_dark"]),
    ]
    yy = 627
    for txt, col in hw:
        p.circle(68, yy + 8, 2.8, col)
        p.text(80, yy, txt, size=10.6, fill=col, maxw=642, lh=14.0,
               box=(72, yy - 3, 664, 46), max_lines=3)
        yy += 40 if len(wrap_text(txt, 642, 10.6)) <= 1 else 46
    p.text(62, 796, "结论：3060 12GB 只能做推理、头 / 小适配器与像素残差实验；不做全量旗舰训练。",
           size=10.7, fill=C["acid"], weight=700, maxw=644)
    # bottom right notes + hashes
    p.panel(764, 584, 472, 236, fill=C["paper2"], stroke=C["line"], accent=C["cobalt"],
            rx=12, bar="top", shadow=True)
    p.text(780, 596, "本地证据记录与哈希（SHA-256 前缀）", size=12.4, fill=C["ink"], weight=800, maxw=440)
    p.text(780, 618, "docs/training/notes/ · 4 MD + 4 JSON；web/：6 HTML + 2 SDK PDF", size=10.5,
           fill=C["muted"], maxw=440)
    hcells = [
        ("one_step.json", "0bc93021a5b5"), ("driving_world.json", "7760f6ec2842"),
        ("pixel_diffusion.json", "a68b3266f6d7"), ("repos.json", "25bed2eb5e78"),
    ]
    for i, (fn, hp) in enumerate(hcells):
        hx = 780 + (i % 2) * 218
        hy = 644 + (i // 2) * 35
        p.text(hx, hy, fn, size=10.5, fill=C["ink"], weight=700, maxw=206)
        p.text(hx, hy + 15, "sha256 " + hp + "…", size=10.5, fill=C["muted"], mono=True, maxw=206)
    stats = [("13", "本地 PDF"), ("16", "GitHub 仓库"), ("8", "web 快照文件")]
    for i, (big, lab) in enumerate(stats):
        sx = 780 + i * 148
        p.text(sx, 719, big, size=19.0, fill=C["cobalt_d"], weight=800, mono=True)
        p.text(sx + 34, 728, lab, size=10.5, fill=C["muted"], weight=600, maxw=110)
    p.text(780, 756, "研究快照 2026-12-20；13 篇 PDF / 16 仓库 / 8 个 DLSS 快照计数来自 docs/training。",
           size=10.5, fill=C["ink"], maxw=438, lh=13.8, box=(774, 752, 452, 42), max_lines=3)
    p.text(780, 789, "未调用外部 LLM API；未运行论文训练代码；README / License 为快照日状态。",
           size=10.5, fill=C["red_d"], weight=600, maxw=438)
    # bottom ledger banner
    p.panel(44, 834, 1192, 60, fill=C["navy"], stroke=C["navy"],
            rx=11, bar="left", accent=C["acid"])
    p.text(66, 842, "把论文事实、代码事实、厂商声称与本地实测分开记账。", size=12.6,
           fill=C["white"], weight=800, maxw=760)
    p.tag(1214, 839, "未调用外部 LLM", kind="local", anchor="end", h=22, size=10.6)
    p.text(66, 867, "同行评审本轮未核实；预印本不升格；厂商声称不当实测；代码存在 ≠ 代码已复跑。", size=10.7,
           fill=C["on_dark_muted"], maxw=1090)
    p.motion_dot("M 70 880 L 1200 880", color=C["acid"], dur=7.0, r=3.0)
    p.pulse(1185, 850, C["acid"], r=3.0)
    return p.render()


# ===========================================================================
# 构建、校验、README 与 CLI
# ===========================================================================
ORDER = [f"{i:02d}" for i in range(1, 16)]


def validate_svg(raw: str, fname: str, expected_h: int) -> dict:
    problems: list[str] = []
    b = len(raw.encode("utf-8"))
    try:
        root = ET.fromstring(raw)
    except Exception as exc:  # noqa: BLE001
        return {"file": fname, "bytes": b, "texts": 0, "anims": 0, "animate": 0,
                "animateMotion": 0, "min_font": None, "sha": "",
                "problems": [f"{fname}: XML 解析失败: {exc}"]}
    ns = "{http://www.w3.org/2000/svg}"
    if root.tag != ns + "svg":
        problems.append(f"{fname}: 根元素不是 svg")
    if root.get("viewBox") != f"0 0 1280 {expected_h}":
        problems.append(f"{fname}: viewBox 非 0 0 1280 {expected_h}")
    if root.get("width") != "1280" or root.get("height") != str(expected_h):
        problems.append(f"{fname}: width/height 属性不正确")
    if root.get("role") != "img":
        problems.append(f"{fname}: 缺少 role=img")
    if root.get("lang") != "zh-CN":
        problems.append(f"{fname}: 缺少 lang=zh-CN")
    if root.get("aria-labelledby") != "plate-title plate-desc":
        problems.append(f"{fname}: aria-labelledby 不正确")
    if not (820 <= expected_h <= 960):
        problems.append(f"{fname}: 高度不在 820–960: {expected_h}")
    texts = root.findall(f".//{ns}text")
    animates = root.findall(f".//{ns}animate")
    motions = root.findall(f".//{ns}animateMotion")
    sizes = []
    for t in texts:
        fs = t.get("font-size")
        if fs is None:
            problems.append(f"{fname}: 有 text 缺 font-size")
        else:
            sizes.append(float(fs))
    if sizes and min(sizes) < MIN_FONT - 1e-6:
        problems.append(f"{fname}: 字号低于 {MIN_FONT}: {min(sizes)}")
    if not (35 <= len(texts) <= 320):
        problems.append(f"{fname}: text 数异常 {len(texts)}")
    if not animates:
        problems.append(f"{fname}: 缺 <animate>")
    if not motions:
        problems.append(f"{fname}: 缺 <animateMotion>")
    if "@keyframes" not in raw or "prefers-reduced-motion" not in raw:
        problems.append(f"{fname}: 缺 CSS 动画或 reduced-motion")
    if "@media (prefers-reduced-motion: reduce)" not in raw:
        problems.append(f"{fname}: 缺 reduced-motion 媒体查询")
    title = root.find(f"{ns}title")
    desc = root.find(f"{ns}desc")
    if title is None or not (title.text or "").strip():
        problems.append(f"{fname}: 缺 title")
    if desc is None or len((desc.text or "").strip()) < 80:
        problems.append(f"{fname}: desc 过短")
    ids = [el.get("id") for el in root.iter() if el.get("id")]
    if len(ids) != len(set(ids)):
        problems.append(f"{fname}: id 重复")
    cleaned = raw.replace('xmlns="http://www.w3.org/2000/svg"', 'xmlns="urn:svg"')
    low = cleaned.lower()
    if "http" in low:
        problems.append(f"{fname}: 发现 http 外链字样")
    for needle in ("<script", "<image", "foreignobject", "href=", "<iframe", "@import", "url(http"):
        if needle in low:
            problems.append(f"{fname}: 含禁用内容 {needle}")
    # kicker must be present verbatim
    num = fname[:2]
    kick = f"DRIVERENDER TRAINING ATLAS · 图 {num} · 15"
    if kick not in raw:
        problems.append(f"{fname}: 缺固定 kicker")
    return {"file": fname, "bytes": b, "texts": len(texts), "anims": len(animates) + len(motions),
            "animate": len(animates), "animateMotion": len(motions),
            "min_font": min(sizes) if sizes else None,
            "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12], "problems": problems}


def build_one(num: str, write: bool = True) -> tuple[str, dict]:
    meta = dict(PLATES[num])
    meta["kicker"] = f"DRIVERENDER TRAINING ATLAS · 图 {num} · 15"
    meta["num"] = num
    svg = BUILDERS[num]()
    path = OUT_DIR / meta["file"]
    report = validate_svg(svg, meta["file"], int(meta["height"]))
    if write and not report["problems"]:
        path.write_text(svg, encoding="utf-8", newline="\n")
    return svg, report


def build_all(verbose: bool = True) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for num in ORDER:
        svg, rep = build_one(num, write=True)
        reports.append(rep)
        if verbose:
            print(f"{rep['file']:30s} H={PLATES[num]['height']}  {rep['bytes']:>6,d} B  "
                  f"text={rep['texts']:>3d}  anim={rep['anims']:>2d}  min={rep['min_font']}  "
                  f"problems={len(rep['problems'])}")
        if rep["problems"]:
            for pr in rep["problems"]:
                print("  !", pr)
    readme = make_readme(reports)
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    total = sum(r["bytes"] for r in reports)
    print(f"files={len(reports)}  total_bytes={total:,}  texts={sum(r['texts'] for r in reports)}  "
          f"anims={sum(r['anims'] for r in reports)}  problems={sum(len(r['problems']) for r in reports)}")
    return reports


def check_existing() -> list[dict]:
    reports = []
    for num in ORDER:
        meta = PLATES[num]
        path = OUT_DIR / meta["file"]
        if not path.exists():
            reports.append({"file": meta["file"], "bytes": 0, "texts": 0, "anims": 0,
                            "min_font": None, "problems": [f"{meta['file']}: 文件不存在"]})
            continue
        raw = path.read_text(encoding="utf-8")
        rep = validate_svg(raw, meta["file"], int(meta["height"]))
        reports.append(rep)
    # README also must exist with all slugs
    rp = OUT_DIR / "README.md"
    if not rp.exists():
        reports.append({"file": "README.md", "bytes": 0, "texts": 0, "anims": 0, "min_font": None,
                        "problems": ["README.md: 文件不存在"]})
    return reports


def print_report(reports: list[dict]) -> int:
    bad = 0
    for r in reports:
        if r["problems"]:
            bad += 1
            for pr in r["problems"]:
                print("  x", pr)
    files = [r for r in reports if r["file"].endswith(".svg")]
    total = sum(r["bytes"] for r in files)
    print(f"files={len(files)}  total_bytes={total:,}  texts={sum(r['texts'] for r in files)}  "
          f"anims={sum(r['anims'] for r in files)}  problems={sum(len(r['problems']) for r in reports)}")
    return 1 if bad else 0


def make_readme(reports: list[dict]) -> str:
    sv = [r for r in reports if r["file"].endswith(".svg")]
    total = sum(r["bytes"] for r in sv)
    total_text = sum(r["texts"] for r in sv)
    total_anims = sum(r["anims"] for r in sv)
    lines = [
        "# DriveRender 训练特辑 · 15 张动态 SVG 图版",
        "",
        "本目录是《DriveRender 训练特辑》的配图：**15 张全新、自包含的动态 SVG**，全部 1280 宽、"
        "高度 920–960，由 [`reports/src/training_diagrams_15.py`](../../src/training_diagrams_15.py) "
        "仅用 Python 标准库确定性生成。图面是暖象牙纸底 + 深墨海军蓝、信号钴蓝、琥珀橙、酸性绿与玫红风险色；"
        "既是技术图谱，也是证据台账。",
        "",
        f"合计：**15 张**，**{total:,} 字节**，**{total_text} 个 `<text>` 元素**，"
        f"**{total_anims} 个 SMIL `<animate>` / `<animateMotion>` 元素**。"
        "文件哈希（SHA-256 前 12 位）见下表。",
        "",
        "## 15 图总览",
        "",
        "| 图 | 标题 | 高 | 字节 | text | SMIL | SHA-256 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in sv:
        num = r["file"][:2]
        m = PLATES[num]
        lines.append(
            f"| {num} / 15 | [{m['title']}]({m['file']}) | {m['height']} | {r['bytes']:,} | "
            f"{r['texts']} | {r['anims']} | `{r.get('sha256', '')}` |"
        )
    lines += ["", "## 每张图的要点与来源", ""]
    for r in sv:
        num = r["file"][:2]
        m = PLATES[num]
        lines += [
            f"### {num} · {m['title']}",
            "",
            f"- 文件：[`{m['file']}`]({m['file']}) · 高 {m['height']}px · 核心：{m['core']}",
            f"- 事实/来源注：{m['source_note']}",
            f"- 图内来源：{m['sources']}",
            f"- 证据等级：{m['evidence']}",
            "",
        ]
    lines += [
        "## 视觉与动效系统",
        "",
        "- **色板**：纸底 `#F2EBDD`、纸面 `#FFFDF5`、墨海军蓝 `#111C33`、信号钴蓝 `#204ED8`、"
        "琥珀橙 `#D96816`、酸性绿 `#B7E34A`（深字用 `#3E5C14`）、玫红 `#C33D61`。"
        "钴蓝 = 机制/主路线，琥珀 = 训练/成本/提醒，酸绿 = 可迁移/已核查/本地，玫红 = 声称/风险/停止线，墨蓝 = 论文事实与深面板。",
        "- **字体**：`Microsoft YaHei` / `Noto Sans SC` 为主，公式/代码用 `Consolas`；全部系统字体，无外链字体。"
        "标题 30px 上下（过长自动收紧到 25.5px 以上），副题 12.5px，正文 10.6–12px，最小字号 10.5px，"
        "由生成器/校验器强制。",
        "- **每张固定 chrome**：`DRIVERENDER TRAINING ATLAS · 图 NN · 15` 顶眉；中文标题与副题；右侧大图版号；"
        "四色信号短线；左侧色条刻度；底部来源/证据脚注。内容组件各图不同（泳道、轨迹图、家族树、基函数图、"
        "三阶段台、编码器/解码器流水、对比表、路线图、台账）。",
        "- **动效**：每张有 CSS `@keyframes dr-drift` 虚线流动叠加与 SMIL `<animateMotion>` 光点、`<animate>` 呼吸点；"
        "所有动画元素有 `.flow` / `.sm-motion` 类。"
        "`@media (prefers-reduced-motion: reduce)` 停用 CSS 动画并隐藏动画叠加层，静态路径与正文仍完整。",
    ]
    lines += [
        "## 来源、证据与台账",
        "",
        "- 本地事实源：`docs/training/notes/` 的 `one_step.md/json`、`driving_world.md/json`、"
        "`pixel_diffusion.md/json`、`repos.md/json`（研究快照 2026-12-20），以及 `docs/training/papers/` 的 13 篇 PDF。",
        "- DLSS 厂商资料：`docs/training/notes/web/` 的 6 个官方 HTML 快照与 2 份 SDK PDF；均按“厂商报告、未独立测速”记账，"
        "不计入 13 篇 arXiv 论文，也不把 DLSS 当扩散。",
        "- Tesla Reality View：只有 2026-11-22 Musk 帖文、工程师 Ashok 帖文与发布说明；无同行评审、代码、权重、"
        "独立测量。图 08 把“8/36=4/18=0.222 秒”明确标成算术而不是实测延迟，把 36fps 标成显示节奏（4.5 块/秒），"
        "把“层间注入省 ~35%”标成提议。",
        "- 开源复刻：`mini-reality-view`（无仓库 LICENSE、权重未打包）与 `open-revisualizer`（代码 MIT、demo 数据 CC BY-NC-SA、"
        "Difix3D+/gen 非商用）仅作工程参考，不作为 Tesla 复现证据。",
        "- 本地 V15/V21：V15 是官方 1.3B 两步权重、不训练；V20 单头 98,304 参数，V21 三头 294,912 参数 ≈ 0.02% × 1.493B，冻结主干；"
        "图 13 的 900→620 层-潜帧粗算被明确标注为假设性示意，不是 FLOPs 或时延实测。",
        "",
        "## 生成与校验",
        "",
        "```powershell",
        "cd F:\\AgenticRobot\\DriveRender",
        "python -X utf8 reports/src/training_diagrams_15.py           # 生成 15 张 SVG + README",
        "python -X utf8 reports/src/training_diagrams_15.py --check   # 只读校验 XML / 动画 / 外链 / 字号",
        "python -X utf8 reports/src/training_diagrams_15.py --list    # 列出 15 张图",
        "```",
        "",
        "- `--check` 逐张 XML 解析，检查 `viewBox=0 0 1280 H`、`role=img`、`lang=zh-CN`、非空 `<title>`/"
        "`<desc>`、固定 kicker、`<animate>` 与 `<animateMotion>`、`@keyframes`、`prefers-reduced-motion`、"
        "id 唯一、字号 ≥ 10.5px、无 `script/image/foreignObject/href/@import/http` 外链；同时检查 15 个文件与 README 存在。",
        "- **布局审计**：`Plate.text()` 保守测宽并按宽度折行；`box=` 约束每个卡片/表格单元；"
        "`Plate.audit()` 检查两两文字包围盒重叠（>1.5px）、字号与画布越界；任一问题令生成失败而不是悄悄裁掉。",
        "- **Chrome 目检**：用本机 Chrome headless（`--headless=new --disable-gpu --hide-scrollbars "
        "--force-device-scale-factor=1 --window-size=1280,H`）逐张截图到临时目录 `%TEMP%\\drive_training_atlas_qa\\`，"
        "重读 01、04、05、06、08、10、12、13、14、15，并生成 5×3 contact sheet；截图不随仓库交付。",
        "- **事实边界**：本报告图版只转录/组织论文与本地 notes 中已核对的数字；所有 FID/VBench/FLOPs/时延均标明口径与"
        "“论文自报 / 厂商 / 本地”性质；未调用外部 LLM，未在本地复跑论文代码，未声称训练复现。",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate 15 DriveRender training-special SVG plates (stdlib only).")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for num in ORDER:
            m = PLATES[num]
            print(f"{num}  {m['file']:30s} H={m['height']}  {m['title']}")
        return 0
    if args.check:
        return print_report(check_existing())
    return print_report(build_all(verbose=True))


if __name__ == "__main__":
    raise SystemExit(main())
