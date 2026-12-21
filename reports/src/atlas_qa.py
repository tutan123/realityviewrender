#!/usr/bin/env python3
"""Browser smoke test and screenshots for reports/12-atlas.html (Playwright + local Chrome).

Run with the base Python that has playwright installed.  This is a local QA
helper: it does not serve the page, modify it, or make network requests.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/12-atlas.html"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "output/atlas_qa")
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
        page.wait_for_timeout(800)
        page.screenshot(path=str(args.out / "atlas-top.png"))

        objects = page.locator(".plate-wrap object")
        count = objects.count()
        loaded, animated = 0, 0
        animation_details = []
        for i in range(count):
            info = page.evaluate(
                """(i) => {
                  const el = document.querySelectorAll('.plate-wrap object')[i];
                  try {
                    const d = el.contentDocument;
                    if (!d || !d.documentElement) return {loaded:false, animations:0};
                    const anims = d.getAnimations ? d.getAnimations({subtree:true}) : [];
                    return {loaded:d.documentElement.tagName.toLowerCase()==='svg',
                            animations:anims.length,
                            smil:d.querySelectorAll('animate,animateTransform').length,
                            name:el.getAttribute('aria-label')};
                  } catch (e) { return {loaded:false, error:String(e)}; }
                }""",
                i,
            )
            loaded += int(bool(info.get("loaded")))
            active = info.get("animations", 0) + info.get("smil", 0)
            animated += int(active > 0)
            animation_details.append(info)
        print(f"structure: {count} object plates; svg_loaded={loaded}; animated={animated}")
        issues = [d for d in animation_details if not d.get("loaded") or not (d.get("animations", 0) + d.get("smil", 0))]
        if issues:
            print("object/animation issues:", issues[:4])
        videos = page.evaluate(
            """async () => {
              const clips = [...document.querySelectorAll('video')];
              const bad = [];
              for (const v of clips) {
                v.preload = 'metadata';
                await new Promise(resolve => {
                  let done = false;
                  const finish = () => { if (done) return; done = true; resolve(); };
                  v.addEventListener('loadedmetadata', finish, {once:true});
                  v.addEventListener('error', finish, {once:true});
                  setTimeout(finish, 3500);
                  v.load();
                });
                if (!(v.readyState >= 1 && v.duration > 0 && v.videoWidth > 0)) {
                  bad.push(v.getAttribute('aria-label') || 'unnamed');
                }
              }
              return {total: clips.length, bad};
            }"""
        )
        print("video metadata:", videos)

        targets = args.shots or ["timeline", "official", "v01", "v08", "v15", "v21", "v22", "roadmap"]
        for target in targets:
            ok = page.evaluate(
                """(id) => {
                  const el = document.getElementById(id) || document.querySelector(id);
                  if (!el) return false;
                  const y = el.getBoundingClientRect().top + window.scrollY - 62;
                  window.scrollTo(0, y); return true;
                }""",
                target,
            )
            if not ok:
                print("missing target", target)
                continue
            page.wait_for_timeout(250)
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", target).strip("-")
            page.screenshot(path=str(args.out / f"atlas-{slug}.png"))
            print("shot", target)

        # Check narrow layout for horizontal overflow and a readable first screen.
        mobile = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1)
        mp = mobile.new_page()
        mp.goto(url, wait_until="load")
        mp.evaluate("document.documentElement.style.scrollBehavior='auto'")
        mp.wait_for_timeout(500)
        widths = mp.evaluate("({inner:innerWidth, scroll:document.documentElement.scrollWidth, body:document.body.scrollWidth})")
        print("mobile widths:", widths)
        mp.screenshot(path=str(args.out / "atlas-mobile-top.png"))
        if args.shots:
            for target in (t for t in args.shots if not t.startswith(".")):
                ok = mp.evaluate(
                    """(id) => { const el=document.getElementById(id) || document.querySelector(id); if(!el) return false;
                    window.scrollTo(0, el.getBoundingClientRect().top+window.scrollY-56); return true; }""",
                    target,
                )
                if ok:
                    mp.wait_for_timeout(150)
                    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", target).strip("-")
                    mp.screenshot(path=str(args.out / f"atlas-mobile-{slug}.png"))
        mobile.close()
        print("page errors:", errors[:5] if errors else "none")
        browser.close()
        if not loaded or loaded != count or animated != count or errors or videos["bad"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
