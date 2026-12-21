#!/usr/bin/env python3
"""Playwright/Chrome QA and screenshots for reports/15-training-special.html."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/15-training-special.html"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "output/training_special_qa_final")
    ap.add_argument("--shots", nargs="*", default=[])
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    url = REPORT.resolve().as_uri(); report = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(CHROME), headless=True, args=["--allow-file-access-from-files", "--disable-gpu"])
        ctx = browser.new_context(viewport={"width":1440,"height":1100}, device_scale_factor=1)
        page = ctx.new_page(); errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(url, wait_until="load"); page.evaluate("document.documentElement.style.scrollBehavior='auto'"); page.wait_for_timeout(1200)
        page.screenshot(path=str(args.out / "training-top.png"))
        objects = page.locator(".diagram object"); total = objects.count()
        info = page.evaluate("""() => [...document.querySelectorAll('.diagram object')].map(el => { try { const d=el.contentDocument; if(!d || !d.documentElement)return {loaded:false,smil:0}; return {loaded:d.documentElement.tagName.toLowerCase()==='svg',smil:d.querySelectorAll('animate,animateMotion,animateTransform').length}; } catch(e){return {loaded:false,smil:0,error:String(e)};} })""")
        loaded = sum(bool(x.get("loaded")) for x in info); animated = sum(x.get("smil",0)>0 for x in info)
        print(f"diagrams: {total}; svg_loaded={loaded}; animated={animated}")
        for target in args.shots:
            sel = target if target.startswith(("#",".")) else "#" + target
            ok = page.evaluate("""(sel)=>{const el=document.querySelector(sel);if(!el)return false;window.scrollTo(0,el.getBoundingClientRect().top+window.scrollY-64);return true;}""", sel)
            if ok:
                page.wait_for_timeout(300); page.screenshot(path=str(args.out / f"training-{target}.png")); print("shot", target)
            else: print("missing shot target", target)
        links = page.evaluate("""() => [...document.querySelectorAll('a[href],link[href],script[src],object[data]')].map(el => el.getAttribute('href') || el.getAttribute('src') || el.getAttribute('data'))""")
        missing=[]
        for raw in links:
            if not raw or raw.startswith(("#","http:","https:","mailto:","data:","javascript:")): continue
            target=raw.split("#")[0].split("?")[0]
            if target and not (REPORT.parent / target).resolve().exists(): missing.append(raw)
        print(f"local links checked: {len(links)}; missing={len(missing)}", missing[:8])
        mobile = browser.new_context(viewport={"width":390,"height":844}, device_scale_factor=1); mp = mobile.new_page()
        mp.goto(url, wait_until="load"); mp.evaluate("document.documentElement.style.scrollBehavior='auto'"); mp.wait_for_timeout(600)
        widths = mp.evaluate("({inner:innerWidth, scroll:document.documentElement.scrollWidth, body:document.body.scrollWidth})")
        print("mobile widths:", widths); mp.screenshot(path=str(args.out / "training-mobile-top.png"))
        for target in args.shots[:2]:
            sel=target if target.startswith(("#",".")) else "#"+target
            ok=mp.evaluate("""(sel)=>{const el=document.querySelector(sel);if(!el)return false;window.scrollTo(0,el.getBoundingClientRect().top+window.scrollY-56);return true;}""",sel)
            if ok:
                mp.wait_for_timeout(200); mp.screenshot(path=str(args.out/f"training-mobile-{target}.png"))
        mobile.close(); browser.close(); report.update(diagrams=total,svg_loaded=loaded,animated=animated,missing_links=missing,mobile=widths,errors=errors)
        (args.out/"qa-result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        print("page errors:", errors[:5] if errors else "none")
        if not loaded or loaded!=total or animated!=loaded or missing or errors or widths["scroll"]>widths["inner"]+1: raise SystemExit(1)

if __name__ == "__main__": main()
