"""Integrity checks for the surviving training special (15-training-special.html)."""
import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUGS = (
    "01-evidence-map", "02-meanflow-identity", "03-distillation-tree", "04-anyflow2-dtr",
    "05-flashrender-triple", "06-waypoint2-scd", "07-genone", "08-tesla-reality-claims",
    "09-pixel-vs-latent", "10-pixel-architectures", "11-pixel-manifold",
    "12-dlss-not-diffusion", "13-current-vs-target", "14-roadmap", "15-evidence-ledger",
)


class TrainingSpecialTests(unittest.TestCase):
    def test_fifteen_detailed_animated_self_contained_svgs(self):
        folder = ROOT / "reports/training_spec/svg"
        self.assertEqual(sorted(p.stem for p in folder.glob("*.svg")), sorted(SLUGS))
        for slug in SLUGS:
            raw = (folder / f"{slug}.svg").read_text(encoding="utf-8")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), slug)
            self.assertEqual(root.attrib.get("role"), "img", slug)
            self.assertTrue(root.attrib.get("aria-labelledby"), slug)
            w, h = (float(v) for v in root.attrib["viewBox"].split()[2:4])
            self.assertEqual(w, 1280, slug)
            self.assertLessEqual(h, 1020, slug)
            self.assertTrue("<title" in raw and "<desc" in raw, slug)
            self.assertTrue("@keyframes" in raw and "<animate" in raw, slug)
            self.assertIn("prefers-reduced-motion", raw, slug)
            for forbidden in ("<script", "foreignObject", "<image", "@import"):
                self.assertNotIn(forbidden, raw, slug)
            self.assertIsNone(re.search(r"""(?:href|src)\s*=\s*["']https?://""", raw), slug)
            self.assertGreater(len(re.findall(r"<text\b", raw)), 20, slug)
        self.assertTrue((folder / "README.md").exists())

    def test_report_sections_claims_and_local_links(self):
        html = (ROOT / "reports/15-training-special.html").read_text(encoding="utf-8")
        for slug in SLUGS:
            self.assertIn(f"training_spec/svg/{slug}.svg", html)
        for section in ("verdict", "onestep", "driving", "pixel", "dlss", "architecture", "roadmap", "sources"):
            self.assertIn(f'id="{section}"', html)
        for term in ("V15", "MeanFlow", "AnyFlow 2.0", "FlashRender", "Waypoint-2", "GenOne",
                     "PixelDiT", "DLSS", "G0", "Pixel-wise"):
            self.assertIn(term, html)
        links = re.findall(r"""(?:href|data)\s*=\s*["']([^"']+)["']""", html)
        missing = []
        for link in links:
            if link.startswith(("#", "http://", "https://", "mailto:", "data:", "javascript:")):
                continue
            bare = link.split("#", 1)[0]
            if bare and not (ROOT / "reports" / bare).resolve().exists():
                missing.append(link)
        self.assertEqual(missing, [])
        self.assertTrue((ROOT / "reports/src/training_special_final_build.py").exists())
        self.assertTrue((ROOT / "reports/src/training_special_final_qa.py").exists())

    def test_primary_notes_papers_and_actual_training_evidence(self):
        notes = ROOT / "docs/training/notes"
        for name in ("one_step", "driving_world", "pixel_diffusion", "repos"):
            self.assertTrue((notes / f"{name}.md").stat().st_size > 5000, name)
            json.loads((notes / f"{name}.json").read_text(encoding="utf-8"))
        pdfs = sorted(p.name for p in (ROOT / "docs/training/papers").glob("*.pdf"))
        self.assertEqual(len(pdfs), 13)
        for token in ("anyflow2_2612.05524.pdf", "meanflow_2505.13447.pdf",
                      "imf_2512.02012.pdf", "flashrender_2609.03563.pdf",
                      "waypoint2_2612.08135.pdf", "genone_2611.41524.pdf",
                      "pixeldit_2511.20645.pdf", "pixelflow_2504.07963.pdf",
                      "pixel_mean_flows_2601.22158.pdf", "dip_2511.18822.pdf",
                      "pid_2605.23902.pdf", "jit_2511.13720.pdf"):
            self.assertIn(token, pdfs)
        self.assertTrue((ROOT / "docs/training/manifest.json").exists())
        manifest = json.loads((ROOT / "docs/training/manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest)
        # First-round training evidence and failure analysis, added after the atlas.
        log = ROOT / "docs/experiments/QS-actual-runs.md"
        self.assertTrue(log.exists() and log.stat().st_size > 2000)
        text = log.read_text(encoding="utf-8")
        for token in ("Q3", "Q1", "S1", "1,261,568", "6,307,840", "12.04", "默认"):
            self.assertIn(token, text)
        for rel in ("output/q/q3-r8-b26-29-s40/best-step0040.safetensors",
                    "output/s/s1-r16-b20-29/best-step0175.safetensors",
                    "benchmarks/a1_runtime.json", "benchmarks/a2_contract.json"):
            self.assertTrue((ROOT / rel).exists(), rel)


if __name__ == "__main__":
    unittest.main()
