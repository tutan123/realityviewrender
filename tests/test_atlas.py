"""Integrity checks for the V1–V21 atlas, its 22 SVG plates and 21 media pairs."""

import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AtlasTests(unittest.TestCase):
    def test_timeline_has_official_and_all_21_versions(self):
        data = json.loads((ROOT / "docs/atlas/timeline.json").read_text(encoding="utf-8"))
        self.assertEqual(data["official"]["id"], "official")
        versions = data["versions"]
        self.assertEqual([v["id"] for v in versions], [f"V{i:02d}" for i in range(1, 22)])
        for entry in [data["official"], *versions]:
            for field in ("title", "thesis", "problem", "inherited", "changes", "pipeline",
                          "key_metrics", "limits", "failure_modes", "evidence"):
                self.assertTrue(entry.get(field), (entry["id"], field))
            self.assertGreaterEqual(len(entry["pipeline"]), 6, entry["id"])
            for step in entry["pipeline"]:
                self.assertTrue(step["label"] and step["detail"] and step["kind"], entry["id"])
            for metric in entry["key_metrics"]:
                self.assertTrue(metric["name"] and isinstance(metric["value"], (int, float)), entry["id"])

    def test_22_svg_plates_are_animated_and_self_contained(self):
        names = ["official"] + [f"V{i:02d}" for i in range(1, 22)]
        for name in names:
            path = ROOT / "reports/svg" / f"{name}.svg"
            self.assertTrue(path.exists(), path)
            raw = path.read_text(encoding="utf-8")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), name)
            self.assertEqual(root.attrib.get("role"), "img", name)
            self.assertTrue(root.attrib.get("aria-labelledby"), name)
            self.assertTrue("<title" in raw and "<desc" in raw, name)
            self.assertTrue("@keyframes" in raw or "<animate" in raw, name)
            self.assertNotIn("<script", raw, name)
            self.assertIsNone(re.search(r"""(?:href|src)\s*=\s*["']https?://""", raw), name)
            self.assertIsNone(re.search(r"""@import|url\(\s*["']?https?://""", raw), name)
            self.assertIn("prefers-reduced-motion", raw, name)
        self.assertEqual(len(list((ROOT / "reports/svg").glob("*.svg"))), 22)

    def test_report_links_all_resolve(self):
        html = (ROOT / "reports/12-atlas.html").read_text(encoding="utf-8")
        self.assertIn("官方实现", html)
        for i in range(1, 22):
            self.assertIn(f'id="v{i:02d}"', html)
            self.assertIn(f'data="svg/V{i:02d}.svg"', html)
        self.assertIn('data="svg/official.svg"', html)
        self.assertIn("V22", html)
        self.assertIn("阴性结果", html)
        links = re.findall(r"""(?:href|src|data|poster)\s*=\s*["']([^"']+)["']""", html)
        missing = []
        for link in links:
            if link.startswith(("#", "http://", "https://", "mailto:", "data:", "javascript:")):
                continue
            bare = link.split("#", 1)[0]
            if bare and not (ROOT / "reports" / bare).resolve().exists():
                missing.append(link)
        self.assertEqual(missing, [])

    def test_21_media_pairs_exist_and_are_real_files(self):
        manifest = json.loads((ROOT / "reports/atlas_media/manifest.json").read_text(encoding="utf-8"))
        items = manifest["versions"]
        self.assertEqual(len(items), 21)
        self.assertEqual(manifest["summary"]["missing_versions"], [])
        for i, item in enumerate(items, 1):
            self.assertEqual(item["id"], f"v{i:02d}")
            video = ROOT / item["delivered_video"]
            shot = ROOT / item["delivered_shot"]
            self.assertTrue(video.is_file() and video.stat().st_size > 10_000, video)
            self.assertTrue(shot.is_file() and shot.stat().st_size > 2_000, shot)
            self.assertIn(b"ftyp", video.read_bytes()[:16])
            self.assertEqual(shot.read_bytes()[:2], b"\xff\xd8")
            self.assertGreater(item["duration_s"], 0)
            self.assertNotIn("missing", item["provenance_status"])


if __name__ == "__main__":
    unittest.main()
