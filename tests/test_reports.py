"""Cross-check the published version inventory and offline comparison data."""

import json
import re
import unittest
from pathlib import Path
from statistics import median


class ReportTests(unittest.TestCase):
    def test_published_versions(self):
        reports = Path("reports")
        self.assertEqual(
            {x.name for x in reports.glob("*.html")},
            {"02-progress.html", "09-base.html", "11-official.html", "12-atlas.html", "13-paper-code.html", "14-training-special.html", "15-training-special.html", "16-new-v1-compare.html"},
        )
        versions = [
            int(m[1])
            for f in Path("docs/versions").glob("V*.md")
            if (m := re.fullmatch(r"V(\d+)", f.stem))
        ]
        latest = max(versions)
        readme = Path("README.md").read_text(encoding="utf-8-sig")
        rows = re.findall(r"^\| \[V(\d+)\]\(", readme, re.M)
        self.assertEqual(list(map(int, rows)), list(range(1, latest + 1)))
        for name in ("02-progress.html", "09-base.html"):
            self.assertIn(f"{name}#v{latest}", readme)
            self.assertIn(f'id="v{latest}"'.encode(), (reports / name).read_bytes())
        page = (reports / "09-base.html").read_text(encoding="utf-8")
        chapter = page.split(f'id="v{latest}"', 1)[1].split("</section>", 1)[0]
        for label in ("官方", f"V{latest - 1}", f"V{latest}", "架构", "效果", "时延", "首帧"):
            self.assertIn(label, chapter)

    def test_rotated_comparison(self):
        perf = json.loads(Path("benchmarks/compare21.json").read_text(encoding="utf-8"))
        arms = {"plain", "teacher", "v20", "v21", "v21_then_teacher"}
        self.assertEqual(set(perf["times"]), arms)
        self.assertEqual(len({tuple(row) for row in perf["order"]}), 3)
        for row in perf["order"]:
            self.assertCountEqual(row, arms)
        comparison = Path("reports/09-base.html").read_text(encoding="utf-8")
        chapter = comparison.split('id="v21"', 1)[1].split("</section>", 1)[0]
        for group in perf["times"].values():
            self.assertEqual(len(group), 3)
            for sample in group:
                self.assertTrue(0 < sample["first"] <= sample["seconds"])
                self.assertGreater(sample["peak_mib"], 0)
            total = median(r["seconds"] for r in group)
            first = median(r["first"] for r in group)
            for value in (f"{total:.3f}", f"{first:.3f}", f"{perf['frames'] / total:.2f}"):
                self.assertIn(f">{value}<", chapter)
