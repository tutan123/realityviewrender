"""One chapter shared by both standalone reports. Public builds require no footage."""

from statistics import mean


def chapter(d, private, uri, table, root):
    def video(name, caption):
        if not private:
            return ""
        src = uri((root / f"output/v20/{name}.mp4").read_bytes(), "video/mp4")
        return f"""<figure><video style="display:block;width:100%;border-radius:8px" muted controls playsinline
          id="v20-{name}" preload="metadata" src="{src}"></video><figcaption>{caption}</figcaption></figure>"""

    def avg(rows, key, item):
        return mean(v[key][item] for v in rows.values())

    front, hold, closed = d["front"], d["psr"], d["closed"]
    short = d["timing"]["jp1341"]
    follow = d["follow"]["jp1341"]
    timings = [s["new"]["seconds"] for s in closed.values()]
    rate = 37 / mean(timings)
    ratio = 1 - sum(timings) / sum(s["teacher"]["seconds"] for s in closed.values())
    mse = 1 - avg(hold, "new", "mse") / avg(hold, "raw", "mse")
    first = mean(s["new"]["first"] for s in closed.values())
    s = f"""<section id="v20"><div class="eyebrow">V20　/　RTX 3060 12 GB　/　320 × 192</div>
<h2>保住一辆车，比补出更多像素难</h2>
<p>先看品川第 18 至 25 帧。V15 两步能保持白车的大体体积，车尾仍有拖色。V18 一步把车抹成路面。
给它补上这一刻的激光点，车的位置重新出现了，但车缩成一小团。完整窗口的 PSR 一步保住了更多路面和车身细节，仍会把旁车画短。</p>
<div class="cards"><div><b>画质基线</b><p>保留 V15 两步。先看无参考，再看加源图参考的版本。</p></div>
<div><b>最值得继续的一步试验</b><p>新 PSR 在四组配对测试里，潜变量误差比直接一步低 {mse:.1%}。仍需单独解决旁车结构。</p></div>
<div><b>长窗吞吐 {rate:.1f} 帧/秒</b><p>已备好投影，首帧平均等 {first:.2f} 秒。窗口内使用多帧输入，无法按这个速率响应新观测。</p></div></div>"""
    video_target = "#v20-" if private else "11-official.html#watch-v20-"
    s += '<nav class="row v20links" aria-label="V20 视频导航">'
    for key, label in (
        ("closed", "01　连续生成"),
        ("compare", "02　旁车与条件"),
        ("psr", "04　PSR 一步"),
    ):
        s += f'<a href="{video_target}{key}">▶ {label}</a>'
    s += "</nav>"
    if not private:
        s += '<p class="note">以上按钮从本机 output/v20 目录读取视频。本页保留参数、数字和目检记录。三段对照片也已嵌在本机的 <code>output/audit/index.html</code> 和 <code>output/base15/study.html</code>。所有对照片以每秒 5 帧慢放。</p>'
    s += "<h3>01　不喂实拍历史，从第一帧开始</h3>"
    s += video(
        "closed",
        "22.2 秒慢放。0 秒品川，7.4 秒白天，14.8 秒夜间。右上与下排共用相同的源图参考，左上在品川为两步无参考，其余两段为实拍。",
    )
    s += f"""<p>固定作者架构、完整 Wan、黑车提示、源图参考、相机与随机种子。第一窗 17 帧从噪声开始，第二窗 20 帧只续用各自生成历史。两步共调用去噪器 4 次，一步共 2 次。计时包括条件编码、生成和解码，排除模型加载、几何重建、视频写盘及传输。</p>
<p>三条各 37 帧的短片，PSR 一步相对两步总耗时下降 {ratio:.1%}。每组只跑一次，顺序固定，不能推断持续吞吐和长尾。前摄为独立行程，品川是训练行程的跟车机位，没有该机位实拍。</p>"""
    rows = []
    for key, title in [
        ("jp1341", "品川跟车"),
        ("jp3525-front", "白天前摄"),
        ("jp18277-front", "夜间前摄"),
    ]:
        for k, label in [("teacher", "两步"), ("raw", "直接一步"), ("new", "PSR 一步")]:
            v = closed[key][k]
            vals = (
                [
                    f"{v[a][b]:.4f}"
                    for a, b in [("entire", "lpips"), ("second", "lpips"), ("entire", "mae")]
                ]
                if "entire" in v
                else ["—"] * 3
            )
            rows.append([title, label, f"{v['seconds']:.2f}", f"{v['first']:.2f}", *vals])
    s += table(
        ["视角", "加源参考", "总秒数", "首帧秒数", "LPIPS ↓", "第 2 窗 LPIPS ↓", "MAE ↓"],
        rows,
        "metrics",
        (2, 5, 8),
    )
    s += "<p>白天看斑马线、出租车和路边标牌，直接一步的饱和度偏高。夜间一步 PSR 的感知误差更小，但绝对像素误差比两步大。路口行人、车灯形状仍会变。品川第 24 帧附近，右侧车尾开始融入道路，不能凭前摄名次宣布超过两步。</p>"
    s += "<h3>02　同一份投影，只改一个环节</h3>"
    s += video(
        "compare",
        "29.6 秒慢放。0 秒补点，7.4 秒历史，14.8 秒编解码，22.2 秒条件采样。每段重复品川同一组 37 帧。",
    )
    s += "<p>V18 使用 V16 终点权重，一次预测一个潜变量，近期三格历史固定为噪声。原版双解码、当前观测融合、种子和输入保持一致，逐项切换。下表是两条独立前摄各 10 个时刻的平均分。单次耗时取品川连续 37 帧去首帧后的中位数，包含编码、去噪、解码和融合。共用潜变量的两次单解码没有独立计时。</p>"
    rows = []
    for k, label in [
        ("base", "V18 · 固定历史"),
        ("zero", "仅历史射线归零"),
        ("history", "滚动生成历史"),
        ("rollzero", "滚动 + 射线归零"),
        ("full", "保留全部条件"),
        ("tiny", "Tiny → Tiny 单解码"),
        ("wan", "Tiny → Wan 单解码"),
        ("wan_enc", "Wan → Tiny 双解码"),
        ("both", "Wan → Wan 单解码"),
    ]:
        rows.append(
            [
                label,
                f"{avg(front, k, 'lpips'):.4f}",
                f"{avg(front, k, 'mae'):.2f}",
                f"{avg(front, k, 'edge'):.3f}",
                f"{follow['change'][k][1]:.2f}",
                f"{short[k][0]:.1f}" if k in short else "—",
            ]
        )
    s += table(["变更", "LPIPS ↓", "MAE ↓", "边缘 F1 ↑", "品川二阶差", "毫秒"], rows, "metrics", (0, 4))
    s += """
<ul><li><b>历史。</b>原模型按固定历史训练。只滚动写回三格预测，品川很快出现彩色方块。把历史射线置零也未修好。密集回放每一步前进 1 帧，前摄每步前进 4 帧。两者都没有针对该写回方式重训。</li>
<li><b>条件。</b>每格 240 个 token。噪声和几何全保留，三格历史和两格参考由棋盘采样恢复完整，合计从 1,080 增至 1,680。LPIPS 和二阶差下降，边缘 F1 略降，仍有旁车消失。二阶差是连续 RGB 像素的二阶绝对差均值，受车速和模糊影响，不能代表世界坐标漂移。</li>
<li><b>编解码。</b>Tiny 与 Wan 单解码使用完全相同的潜变量。仅替换编码时对当前投影和两张参考分开做静帧编码，保留双 Tiny 解码。完整 Wan 组合仍使用短窗学生，未恢复官方五格生成。单改编解码没有找回丢失的车形。</li></ul>
<h3>03　补到的是车身，还是一辆完整的车？</h3>
<p>只看当前六路影像、掩码与激光雷达。选取自车前后 12 米、左右 8 米、高 0.18 至 3.8 米内的点，去掉自车范围。对齐各自时刻的位姿，按源相机深度与 Mask R-CNN 类别掩码筛选颜色。目标视角按深度选近点，3 × 3 范围至少三次回波才补空白。保留原有效像素，新增处标成潜在动态。没有使用标注框或未来帧。</p>"""
    s += table(
        ["品川帧号", "近场点", "掩码匹配点", "有效像素", "补入像素", "合计 / 7,920"],
        [
            [i, n, m, v, a, v + a]
            for i, n, m, v, a, total in follow["added"]
            if i in (12, 17, 20, 21, 22, 25, 29)
        ],
        "metrics",
        (3,),
    )
    s += "<p>固定右下区域 x=210…319，y=120…191。激光点可以投到同一像素。上表既不表示分割精度，也不表示真实车身面积。台场 37 帧没有新增像素，涩谷有新增点。品川白车恢复少量位置线索，但补点后两步的车顶更暗，车尾还有拖色。默认关闭。下一步应核对源相机遮挡和车顶的实际可见性，再测按实例运动补偿。</p>"
    s += "<h3>04　单独检验 PSR 学到了什么</h3>"
    s += video(
        "psr",
        "16 秒慢放。左上实拍，右上两步，左下直接一步，右下 PSR。此处用前 17 帧实拍作历史，只对比后 20 帧。",
    )
    s += "<p>冻结官方去噪器，用两步终点拟合第一步输出投影的速度残差。3 条训练行程 × 4 个种子，合计 12 个窗口、14,400 个空间时间位置。岭回归系数为均值对角线的 0.02 倍。没有新增训练行程，没有用 DMD。验证固定为另外 2 条行程各 2 个种子，实跑一次去噪并核对起始噪声。短窗 V18 与这组完整窗口实验的条件不同。</p>"
    s += table(
        ["方法", "相对教师潜变量 MSE ↓", "相对实拍 LPIPS ↓", "相对实拍 MAE ↓", "单次管线毫秒"],
        [
            [
                label,
                f"{avg(hold, k, 'mse'):.5f}",
                f"{avg(hold, k, 'lpips'):.4f}",
                f"{avg(hold, k, 'mae'):.2f}",
                f"{avg(hold, k, 'ms'):.0f}" if k != "teacher" else "—",
            ]
            for k, label in [
                ("teacher", "教师两步"),
                ("raw", "直接一步"),
                ("old", "3 组 PSR"),
                ("new", "12 组 PSR"),
            ]
        ],
        "metrics",
        (3,),
    )
    s += "<p>该表的单次管线时间从条件张量已就绪开始，排除 VAE。新增种子让潜变量更接近教师，前摄感知误差略降，像素误差比 3 组稍高。第一节的两窗自回归才检验了第一帧无实拍历史的结果。</p>"
    s += '<div class="note"><b>下一轮的验收条件</b>　先做跟车与首窗训练对，再测全量条件和滚动历史训练。按独立行程逐帧记录失车、重影和错位，之后才测 60 秒漂移与持续刷新。详见 <code>docs/versions/V20.md</code> 与 <code>benchmarks/v20.json</code>。</div></section>'
    return s
