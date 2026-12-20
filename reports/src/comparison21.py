"""Latest matched release comparison. No image or video data in public builds."""

from statistics import mean, median


def chapter(root, read, table, private, uri):
    d = read(root / "benchmarks/v21.json")["cases"]
    perf = read(root / "benchmarks/compare21.json")
    timing = perf["times"]
    native = read(root / "benchmarks/official18.json")["scenes"]["jp15367-stream"]["timing"]["native"]
    names = [
        ("plain", "官方两步 · 无源图"),
        ("teacher", "V15 两步 · 加源图"),
        ("v20", "上一版 V20"),
        ("v21", "本版 V21"),
        ("v21_then_teacher", "V21 一步接两步"),
    ]
    rows = []
    for k, label in names:
        assert len(timing[k]) == 3
        t, f, m = [median(r[key] for r in timing[k]) for key in ("seconds", "first", "peak_mib")]
        rows.append([label, f"{t:.3f}", f"{perf['frames'] / t:.2f}", f"{f:.3f}", f"{m:.0f}"])
    s = """<section id="v21"><div class="eyebrow">V21　/　版本对比　/　品川 · 日间 · 夜间</div>
<h2>换成跟车数据后，一步还差在哪里？</h2>
<p>首窗从噪声开始，续窗拿到上一窗的末三格。V20 有参考和历史，但训练只覆盖带真实历史的前摄续窗。V21 改成跟车数据，分开训练首窗与续窗。纯一步的像素差小幅下降，车身轮廓仍不如两步。画质基线继续用 V15。</p>"""
    if private:
        for name, caption in [
            ("official", "左上官方无源图，右上 V15 加参考，左下 V20，右下 V21。"),
            ("mixed", "左上两步接两步，右上两步接一步，左下一步接两步，右下一步接一步。"),
        ]:
            film = uri((root / "output/v21" / (name + ".mp4")).read_bytes(), "video/mp4")
            s += f'<figure><video id="v21-{name}" style="width:100%;max-height:72vh;background:#102329" muted controls playsinline preload="metadata" src="{film}"></video><figcaption>{caption} 0 秒品川，7.4 秒白天，14.8 秒夜间。</figcaption></figure>'
    else:
        s += '<div class="row v20links"><a href="02-progress.html#v21">▶ 看本机四组对照</a><a href="11-official.html">查作者原理与源码 ↗</a></div>'
    s += "<h3>原理与架构 · 哪些环节发生变化</h3>"
    s += table(
        ["环节", "官方 RealityView", "上一版 V20", "本版 V21"],
        [
            [
                "几何条件",
                "六路深度与雷达校正，虚拟跟车投影、掩码和相机射线",
                "复用同一投影和目标相机",
                "复用投影。新增两段宽前摄跟车评测，未把前摄实拍当目标输入",
            ],
            [
                "模型与编解码",
                "作者 1.3B 两步权重、完整 Wan、固定黑车提示",
                "冻结同一主干，加入一个输出层速度增量",
                "沿用主干，分别拟合首窗、教师历史、学生历史三份输出增量。每次只选一份",
            ],
            [
                "额外源图",
                "默认无。额外列出 V15 加源参考对照",
                "每窗两张，输入源图首尾和相机射线",
                "同 V20。去源图仅用于单独诊断",
            ],
            [
                "历史与采样",
                "首窗历史噪声，续窗三个生成潜帧。每窗 Euler 两步",
                "相同历史传递，每窗一步",
                "相同传递。可选一步接一步、两步接一步和一步接两步",
            ],
            [
                "拟合数据",
                "直接使用发布的权重",
                "三条前摄行程 × 四种噪声，只有实拍历史续窗",
                "两条跟车行程 × 六种噪声 × 三个输出头。续窗分别由教师或首窗学生生成历史",
            ],
            [
                "计算预算",
                "每两窗四次去噪",
                "每两窗两次去噪",
                "全一步为两次，混合为三次。未更换主干或引入 DMD",
            ],
        ],
    )
    s += "<h3>效果 · 同时比较官方和上一版</h3>"
    q = []
    for k, label in names:
        if k == "plain":
            q.append([label, "基准", "基准", "—", "—"])
            continue

        def avg(group, key):
            return mean(v[k][group][key] for v in d.values())

        q.append(
            [
                label,
                f"{avg('vs_plain', 'mae'):.2f}",
                f"{avg('vs_plain', 'edge'):.4f}",
                f"{avg('all', 'mae'):.2f}",
                f"{d['jp1341'][k]['right']['mae']:.2f}",
            ]
        )
    s += table(
        [
            "37 帧 × 三段",
            "对官方 MAE ↓",
            "对官方边缘 F1 ↑",
            "对加参考教师 MAE ↓",
            "品川车区对教师 MAE ↓",
        ],
        q,
        "metrics",
        (3,),
    )
    s += "<p>三个视角均为车外合成，无同机位实拍真值。MAE 越小代表越像选定的对照，边缘 F1 越大表示轮廓越接近。右侧区域只统计品川第 18–25 帧。在第 21 帧，V20 和 V21 的右侧白车车顶都有横纹，续窗多做一步时能看清更多白色车门。两步也有车尾拖色。</p>"
    s += "<h3>速度与时延 · 同机轮换三轮</h3>"
    s += table(
        ["品川 · 320 × 192", "37 帧总秒数", "离线帧/秒", "首帧秒数", "峰值 MiB"], rows, "metrics", (3,)
    )
    s += f"""<p>RTX 3060 12 GB，种子 {perf["seed"]}。预热后五组轮换三轮，分别取中位数，每次对照缓存逐像素核验。V21 比 V20 总耗时少约 12 毫秒，首帧约多 5 毫秒，差距很小。不能据此认定有稳定提速。</p>
<p>官方行调用作者模型与采样器，使用本地 320 × 192 窗口适配。原生 832 × 480 另有台场 37 帧归档，用时 {native["seconds"]:.2f} 秒，首帧 {native["first"]:.2f} 秒，吞吐 {37 / native["seconds"]:.2f} 帧/秒。场景和尺寸不一致，不计算与小图的加速比。</p>
<p>计时包含读入模型条件、VAE 编解码、去噪和输出到内存。排除模型加载、相机采集、几何投影、视频写盘和浏览器显示。首窗需收齐 17 帧，10 Hz 输入时另有 1.6 秒收集时间。跨窗口一次只比较两个窗口，尚未证明长期稳定。</p>
<div class="note">完整实测保存在 <code>benchmarks/compare21.json</code> 与 <code>benchmarks/v21.json</code>。建议先验证第三窗以后的滚动历史，再比较侧相机参考和按遮挡情况增加去噪步数。</div></section>"""
    return s
