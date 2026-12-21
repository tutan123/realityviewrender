"""Checks for the overview training special (15), its SVGs and downloaded sources."""

from __future__ import annotations

import hashlib
import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/15-training-special.html"
SVGDIR = ROOT / "reports/training_spec/svg"


class TrainingSpecialOverviewTests(unittest.TestCase):
    def test_paper_manifest_and_notes(self):
        manifest = json.loads((ROOT / "docs/training/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["pdf_count"], 13)
        self.assertEqual(len(manifest["pdfs"]), 13)
        for p in manifest["pdfs"]:
            f = ROOT / p["file"]
            self.assertTrue(f.is_file(), p["file"])
            data = f.read_bytes()
            self.assertTrue(data.startswith(b"%PDF"), f.name)
            self.assertEqual(len(data), p["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), p["sha256"])
            self.assertGreater(p["pages"], 8)
            self.assertTrue((ROOT / p["text_file"]).is_file())
        for name in ("one_step", "driving_world", "pixel_diffusion", "repos"):
            for ext in (".md", ".json"):
                p = ROOT / "docs/training/notes" / (name + ext)
                self.assertTrue(p.is_file(), p)
                self.assertGreater(p.stat().st_size, 5000)
                if ext == ".json":
                    json.loads(p.read_text(encoding="utf-8"))
        web = list((ROOT / "docs/training/notes/web").glob("*"))
        self.assertGreaterEqual(len(web), 8)

    def test_report_fifteen_figures_and_links(self):
        doc = REPORT.read_text(encoding="utf-8")
        objects = re.findall(r'<object data="training_spec/svg/([^"]+\.svg)"', doc)
        self.assertEqual(len(objects), 15)
        self.assertEqual(len(set(objects)), 15)
        self.assertNotIn("DIAGRAM PENDING", doc)
        for expected in ("#verdict", "#onestep", "#driving", "#pixel", "#dlss", "#architecture", "#roadmap", "#sources"):
            self.assertIn(f'id="{expected[1:]}"', doc)
        for phrase in ("Pixel Mean Flows", "DLSS 不是扩散", "Reality View", "16×GB200", "294,912", "G0", "G5"):
            self.assertIn(phrase, doc)
        missing = []
        for raw in re.findall(r'(?:href|src|data)="([^"]+)"', doc):
            if raw.startswith(("#", "http:", "https:", "mailto:", "data:", "javascript:")):
                continue
            target = unquote(raw.split("#")[0].split("?")[0])
            if target and not (REPORT.parent / target).exists():
                missing.append(raw)
        self.assertEqual(missing, [])

    def test_fifteen_detailed_self_contained_animated_svgs(self):
        files = sorted(SVGDIR.glob("*.svg"))
        self.assertEqual(len(files), 15, [p.name for p in files])
        total_anim = 0
        for f in files:
            text = f.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertEqual(root.tag.split("}")[-1], "svg", f.name)
            vb = [float(x) for x in root.attrib["viewBox"].split()]
            self.assertEqual(vb[2], 1280, f.name)
            self.assertTrue(800 <= vb[3] <= 1000, f.name)
            self.assertEqual(root.attrib.get("role"), "img", f.name)
            self.assertGreaterEqual(len(list(root.iter("{http://www.w3.org/2000/svg}text"))), 30, f.name)
            anims = [e for e in root.iter() if e.tag.split("}")[-1] in ("animate", "animateMotion", "animateTransform")]
            total_anim += len(anims)
            self.assertGreater(len(anims), 0, f.name)
            self.assertIn("prefers-reduced-motion", text, f.name)
            self.assertNotRegex(text, r"<script|<image|<foreignObject|@import")
            self.assertIsNone(re.search(r"""(?:href|src)\s*=\s*["']https?://""", text), f.name)
            self.assertIsNone(re.search(r"""url\(\s*["']?https?://""", text), f.name)
            self.assertNotIn(" href=", text, f.name)
        self.assertGreaterEqual(total_anim, 15)


if __name__ == "__main__":
    unittest.main()
