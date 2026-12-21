"""Integrity checks for the paper × official-code close reading (13-paper-code.html)."""

import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


SLUGS = (
    "01-reading-map", "02-pipeline-overview", "03-geometry-cameras",
    "04-coverage-warping", "05-training-data", "06-four-stream-dit",
    "07-rope-plucker", "08-autoregressive-window", "09-joint-guidance",
    "10-psr", "11-rollout-dmd", "12-training-recipe",
    "13-inference-runtime", "14-experiments", "15-paper-code-gaps",
)


class PaperCodeTests(unittest.TestCase):
    def test_fifteen_detailed_animated_self_contained_svgs(self):
        found = sorted(p.stem for p in (ROOT / "reports/paper_code/svg").glob("*.svg"))
        self.assertEqual(found, sorted(SLUGS))
        self.assertGreaterEqual(len(found), 10)
        for slug in SLUGS:
            path = ROOT / "reports/paper_code/svg" / (slug + ".svg")
            raw = path.read_text(encoding="utf-8")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), slug)
            self.assertEqual(root.attrib.get("role"), "img", slug)
            self.assertTrue(root.attrib.get("aria-labelledby"), slug)
            self.assertTrue(root.attrib.get("viewBox"), slug)
            w, h = (float(v) for v in root.attrib["viewBox"].split()[2:4])
            self.assertEqual(w, 1280, slug)
            self.assertLessEqual(h, 960, slug)
            self.assertTrue("<title" in raw and "<desc" in raw, slug)
            self.assertTrue("@keyframes" in raw and "<animate" in raw, slug)
            self.assertIn("prefers-reduced-motion", raw, slug)
            self.assertNotIn("<script", raw, slug)
            self.assertNotIn("foreignObject", raw, slug)
            self.assertIsNone(re.search(r"""(?:href|src)\s*=\s*["']https?://""", raw), slug)
            self.assertIsNone(re.search(r"""@import|url\(\s*["']?https?://""", raw), slug)
            self.assertGreater(len(re.findall(r"<text\b", raw)), 30, slug)

    def test_report_contains_all_diagrams_and_resolves_local_links(self):
        html = (ROOT / "reports/13-paper-code.html").read_text(encoding="utf-8")
        for slug in SLUGS:
            self.assertIn(f'data="paper_code/svg/{slug}.svg"', html)
        for section in ("scope", "architecture", "geometry", "dit", "inference", "training", "experiments", "gaps", "plan", "sources"):
            self.assertIn(f'id="{section}"', html)
        for term in ("Eq.2", "Eq.3", "Eq.9", "Eq.10", "仅论文", "训练", "streaming", "模型调用"):
            self.assertIn(term, html)
        links = re.findall(r"""(?:href|src|data)\s*=\s*["']([^"']+)["']""", html)
        missing = []
        for link in links:
            if link.startswith(("#", "http://", "https://", "mailto:", "data:", "javascript:")):
                continue
            bare = link.split("#", 1)[0]
            if bare and not (ROOT / "reports" / bare).resolve().exists():
                missing.append(link)
        self.assertEqual(missing, [])

    def test_reading_notes_are_present_and_machine_readable(self):
        for name in ("paper-reading.md", "code-geometry.md", "code-generator.md", "release-and-gaps.md", "our-improvement-plan.md"):
            p = ROOT / "docs/official" / name
            self.assertTrue(p.exists() and p.stat().st_size > 5000, name)
        for name in ("paper-facts.json", "code-geometry.json", "code-generator.json", "release-and-gaps.json"):
            p = ROOT / "docs/official" / name
            self.assertTrue(p.exists(), name)
            json.loads(p.read_text(encoding="utf-8"))
        facts = json.loads((ROOT / "docs/official/paper-facts.json").read_text(encoding="utf-8"))
        self.assertEqual(len(facts["equations"]), 10)
        self.assertIn("ambiguities", facts)


if __name__ == "__main__":
    unittest.main()
