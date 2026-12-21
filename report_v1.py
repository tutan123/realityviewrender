"""Create a portable, self-contained comparison from New V1 paired measurements."""

import argparse
import base64
import json
from html import escape
from pathlib import Path
from statistics import median


def build(folder):
    data = json.loads((folder / "results.json").read_text())
    runs = data["runs"]
    groups = [[r for r in runs if r["mode"] == k] for k in ("official", "new-v1")]
    if not groups[0] or len(groups[0]) != len(groups[1]) or "warmup" not in data:
        raise ValueError("A complete comparison with --pairs is required")
    if len({r["rgb_sha256"] for r in [data["warmup"], *runs]}) != 1:
        raise ValueError("RGB mismatch, inspect results.json")
    n = runs[0]["frames"]
    names = ["官方 · 整窗交付", "New V1 · 分组交付"]
    colors = ["#6c7991", "#067b65"]
    times = [median(r["seconds"] for r in g) for g in groups]
    first = [median(r["first"] for r in g) for g in groups]
    elapsed = first[0] - first[1]
    limit = max(r["seconds"] for r in runs)
    summary, detail, chart = "", "", ""
    for i, g in enumerate(groups):
        peak = median(r["peak_mib"] for r in g)
        summary += f"<tr><td>{names[i]}</td><td>{first[i]:.2f} s</td><td>{times[i]:.2f} s</td><td>{n / times[i]:.3f}</td><td>{peak:.0f} MiB</td></tr>"
        pts = "0,100 "
        for j in range(n):
            x = median(r["available"][j] for r in g) * 600 / limit
            pts += f"{x},{100 - 100 * j / n} {x},{100 - 100 * (j + 1) / n} "
        chart += (
            f'<polyline fill="none" stroke="{colors[i]}" stroke-width="2.3" points="{pts}600,0"/>'
        )
    for j, r in enumerate(runs):
        detail += f"<tr><td>{j + 1} · {r['mode']}</td><td>{r['first']:.3f}</td><td>{r['seconds']:.3f}</td><td>{r['fps']:.3f}</td><td>{r['different_rgb_values']}</td></tr>"
    clips = [
        base64.b64encode((folder / f"{k}.mp4").read_bytes()).decode()
        for k in ("official", "new-v1")
    ]
    lead = f"首帧提前 {elapsed:.2f} 秒" if elapsed >= 0 else f"首帧多等 {-elapsed:.2f} 秒"
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>New V1 · 官方对照</title><style>
*{{box-sizing:border-box}}body{{font:17px/1.75 system-ui,'Microsoft Yahei',sans-serif;color:#192c39;background:#f6f7f4;margin:0}}
main{{max-width:1120px;margin:auto;padding:36px 4vw 70px}}h1{{font-size:clamp(29px,4vw,48px);line-height:1.25;margin:16px 0}}h2{{font-size:24px;margin-top:42px}}
b,small,a{{color:#06745f}}small{{letter-spacing:.13em;font-weight:700}}.films{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:14px}}
video{{width:100%;display:block;border-radius:8px;margin:6px 0}}button{{font:inherit;padding:7px 17px;border:0;background:#086c59;color:white;border-radius:6px;cursor:pointer;margin:8px 6px 0 0}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;background:#fff;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:10px;border-bottom:1px solid #d5ded8}}th{{background:#173444;color:white}}th:first-child,td:first-child{{text-align:left}}.graph{{padding:15px;background:white;margin-top:16px}}svg{{width:100%;display:block;margin:18px 0;border-bottom:1px solid #ddd}}.caption{{font-size:15px;color:#526572}}code{{overflow-wrap:anywhere}}
</style><main><small>DRIVERENDER　 /　 REALITYVIEW　 /　 NEW V1</small>
<h1>{lead}，逐帧 RGB 一致</h1><p>{escape(data["gpu"])} · PandaSet {escape(data["scene"])} · 832 × 480 · {n} 帧 · 1.3B 两步 · seed {data["seed"]}</p>
<div class="films"><div>官方同配置<video controls playsinline muted src="data:video/mp4;base64,{clips[0]}"></video></div><div>New V1<video controls playsinline muted src="data:video/mp4;base64,{clips[1]}"></video></div></div>
<button id="go">同步重播</button><button id="stop">暂停</button><button id="step">下一帧</button>
<p class="caption">两段按 10 FPS 回放。比较的是编码成 MP4 之前的每个 RGB 数值。与官方一致只能说明本次优化保留了画面，无法排除两者共同存在的生成错误。</p>
<h2>每一帧什么时候可以取到？</h2>
<div class="scroll"><table><tr><th>方案</th><th>首帧</th><th>总耗时</th><th>生成 FPS</th><th>显存峰值</th></tr>{summary}</table></div>
<div class="graph"><span style="color:#6c7991">━ 官方</span>　　 <b>━ New V1</b>　累计可读取帧数　0 → {n}<svg viewBox="0 -3 600 106">{chart}</svg>0 秒<span style="float:right">{limit:.1f} 秒</span></div>
<p>从调用生成到 CPU 端写入接口收到 RGB，含读取投影、编码、去噪和解码。排除权重加载、几何重建、视频压制和屏幕显示。首帧按各组中位数，总耗时也取中位数，FPS 用帧数除以总耗时中位数。点云缓存{"开启" if data["point_cache"] else "关闭"}。</p>
<details><summary>展开 {len(runs)} 次正式运行与像素校验</summary><div class="scroll"><table><tr><th>运行顺序</th><th>首帧 s</th><th>总耗时 s</th><th>FPS</th><th>不同 RGB 数</th></tr>{detail}</table></div><p>预热不计入。所有帧的 RGB SHA-256 均为 <code>{runs[0]["rgb_sha256"]}</code></p></details>
<h2>与官方相比只改交付和加载</h2>
<p><b>原样保留</b>　官方 1179cbd 的相机、投影、随机噪声、两步 Euler、历史潜变量、固定黑车提示和完整 Wan。两组共用同一个提示缓存、SDPA 和 BF16，均关闭 Triton 融合、编译和 CUDA Graph。未与开发机默认加速配置比速。</p>
<p><b>分组交付</b>　官方首窗要等 17 帧全部解码。New V1 完成首个潜帧解码后立即交付第 1 帧，随后每组最多 4 帧。卷积和缓存的访问顺序保持一致。两组都依赖完整窗口，仍有采集等待。</p>
<p><b>分阶段加载</b>　UMT5 在加载视频模型之前逐层运行，输出写入官方缓存。这个改动降低冷启动时同驻显存的需求，不能从上表推导冷启动加速比。</p>
<h2>旧版经验如何使用</h2><p>V21 的 320 × 192 一步预览、PSR 输出头和额外源参考没有接入。V15 部分实验对齐过官方，也有加入源图、替换投影和缩小分辨率的变体。跨机画质需要用相同输入、权重、噪声、分辨率和编码比较。此次只验证原生尺寸的交付改动。</p>
</main><script>
const v=[...document.querySelectorAll('video')];
document.getElementById('go').onclick=()=>v.forEach(x=>{{x.currentTime=0;x.play()}});
document.getElementById('stop').onclick=()=>v.forEach(x=>x.pause());
document.getElementById('step').onclick=()=>{{let t=(Math.round(v[0].currentTime*10)+1)%{n}/10;v.forEach(x=>{{x.pause();x.currentTime=t}})}};
</script></html>"""
    (folder / "index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path, default=Path("output/new-v1"))
    build(p.parse_args().folder)
