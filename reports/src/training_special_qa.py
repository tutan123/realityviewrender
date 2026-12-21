#!/usr/bin/env python3
"""Playwright/Chrome QA and screenshots for reports/14-training-special.html."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/14-training-special.html"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "output/training_special_qa")
    parser.add_argument("--shots", nargs="*", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    url = REPORT.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=str(CHROME), headless=True,
            args=["--allow-file-access-from-files", "--disable-gpu"],
        )
        ctx = browser.new_context(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(url, wait_until="load")
        page.evaluate("document.documentElement.style.scrollBehavior='auto'")
        page.wait_for_timeout(1000)
        page.screenshot(path=str(args.out / "training-top.png"))
        objects = page.locator(".diagram object")
        total_objects = objects.count()
        info = page.evaluate(
            """() => [...document.querySelectorAll('.diagram object')].map(el => {
                try {
                  const d = el.contentDocument;
                  if (!d || !d.documentElement) return {loaded:false, animations:0, smil:0, label:el.getAttribute('aria-label')};
                  const anims = d.getAnimations ? d.getAnimations({subtree:true}) : [];
                  return {loaded:d.documentElement.tagName.toLowerCase()==='svg', animations:anims.length,
                          smil:d.querySelectorAll('animate,animateMotion,animateTransform').length,
                          label:el.getAttribute('aria-label')};
                } catch (e) { return {loaded:false, error:String(e)}; }
            })"""
        )
        loaded = sum(bool(x.get("loaded")) for x in info)
        animated = sum((x.get("animations", 0) + x.get("smil", 0)) > 0 for x in info)
        print(f"diagrams: {objects.count()}; svg_loaded={loaded}; animated={animated}")
        if len(info) != loaded or loaded != animated:
            print("diagram issues:", [x for x in info if not x.get("loaded") or not (x.get("animations", 0) + x.get("smil", 0))][:5])
        shots = args.shots or []
        for target in shots:
            selector = target if target.startswith(("#", ".")) else "#" + target
            ok = page.evaluate(
                """(sel) => { const el=document.querySelector(sel); if(!el)return false;
                window.scrollTo(0, el.getBoundingClientRect().top+window.scrollY-64); return true; }""",
                selector,
            )
            if ok:
                page.wait_for_timeout(250)
                slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", target).strip("-")
                page.screenshot(path=str(args.out / f"training-{slug}.png"))
                print("shot", target)
            else:
                print("missing shot target", target)
        mobile = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1)
        mp = mobile.new_page()
        mp.goto(url, wait_until="load")
        mp.evaluate("document.documentElement.style.scrollBehavior='auto'")
        mp.wait_for_timeout(500)
        widths = mp.evaluate("({inner:innerWidth, scroll:document.documentElement.scrollWidth, body:document.body.scrollWidth})")
        print("mobile widths:", widths)
        mp.screenshot(path=str(args.out / "training-mobile-top.png"))
        if shots:
            for target in shots:
                selector = target if target.startswith(("#", ".")) else "#" + target
                ok = mp.evaluate(
                    """(sel) => { const el=document.querySelector(sel); if(!el)return false;
                    window.scrollTo(0, el.getBoundingClientRect().top+window.scrollY-56); return true; }""",
                    selector,
                )
                if ok:
                    mp.wait_for_timeout(180)
                    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", target).strip("-")
                    mp.screenshot(path=str(args.out / f"training-mobile-{slug}.png"))
        mobile.close()
        print("page errors:", errors[:5] if errors else "none")
        browser.close()
        if not loaded or loaded != total_objects or animated != loaded or errors or widths["scroll"] > widths["inner"] + 1:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

