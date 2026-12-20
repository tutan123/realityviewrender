"""Render only aggregate statistics and local, opt-in video links."""

import json
from statistics import mean, median


def summary(root):
    data = json.loads((root / "benchmarks/v21.json").read_text(encoding="utf8"))
    sites = data["cases"]

    def value(arm, window, metric="mae"):
        return mean(case[arm][window][metric] for case in sites.values())

    rows = []
    for k, tag in [
        ("v20", "V20 一步 → 一步"),
        ("no_ref", "V20 两窗均去掉源图"),
        ("v20_history_only", "V20 仅替换续窗去噪历史"),
        ("teacher_then_v20", "两步 → V20 一步"),
        ("v20_then_teacher", "V20 一步 → 两步"),
        ("v21_teacher_fit", "V21 一步 → 一步 · 教师历史训练"),
        ("v21", "V21 一步 → 一步 · 学生历史训练"),
        ("teacher_then_v21", "两步 → V21 一步"),
        ("v21_then_teacher", "V21 一步 → 两步"),
    ]:
        right = sites["jp1341"][k]["right"]["mae"]
        rows.append(
            f"<tr><th scope='row'>{tag}</th><td>{value(k, 'first'):.2f}</td>"
            f"<td>{value(k, 'second'):.2f}</td><td>{value(k, 'all'):.2f}</td>"
            f"<td>{value(k, 'all', 'edge'):.3f}</td><td>{right:.2f}</td></tr>"
        )
    speed = []
    perf = json.loads((root / "benchmarks/compare21.json").read_text(encoding="utf8"))
    for k, label, steps in [
        ("plain", "官方两步 · 无额外源图", 4),
        ("teacher", "V15 两步 · 加源图", 4),
        ("v20", "V20 一步 → 一步", 2),
        ("v21", "V21 一步 → 一步", 2),
        ("v21_then_teacher", "V21 一步 → 两步", 3),
    ]:
        samples = perf["times"][k]
        t = median(m["seconds"] for m in samples)
        first = median(m["first"] for m in samples)
        speed.append(
            f"<tr><th scope='row'>{label}</th><td>{steps}</td><td>{t:.3f}</td>"
            f"<td>{first:.3f}</td><td>{perf['frames'] / t:.2f}</td></tr>"
        )
    return f"""<p>V20 已经有源图和生成历史。关键是模型训练时看到的画面与真正生成时是否相似。V21 保留作者的黑车提示、完整 Wan、两张源图、轨迹、掩码和同一份随机噪声，冻结主干，单独训练三个输出层增量。</p>
<div class="proof21">
<div class="options">
<button aria-pressed="false" data-path="output/v21/official.mp4" data-note="左上官方无源图，右上 V15 加源图，左下 V20，右下 V21。四组使用同一份投影。">▶ 官方与 V20、V21</button>
<button aria-pressed="false" data-path="output/v21/quality.mp4" data-note="左上 V15 两步加参考，右上 V20，左下 V21 两个窗口各一步，右下首窗两步、续窗一步。">▶ 画质与步数</button>
<button aria-pressed="false" data-path="output/v21/history.mp4" data-note="左上原始 V20，右上去掉两窗源图，左下仅替换续窗去噪历史，右下仅把续窗改为两步。">▶ 参考与历史</button>
<button aria-pressed="false" data-path="output/v21/mixed.mp4" data-note="左上两步加两步，右上两步加一步，左下一步加两步，右下一步加一步。看交接后右侧白车的体积和轮廓。">▶ 混合步数</button></div>
<p role="status">选择视频后从本机 output/v21 读取。每段慢放 22.2 秒，依次为品川、白天 3525、夜间 18277。</p>
<video controls playsinline muted hidden preload="none"></video>
<p>0 秒看品川右侧白车，7.4 秒看白天道路，14.8 秒看夜间路口。每段的第 18 帧进入第二窗。</p></div>
<h3>训练时只改变输出层</h3>
<ul><li>两条跟车行程各取六个噪声种子。首窗从噪声开始，共 12 组。续窗各做 12 组教师历史与学生历史，合计 36 组条件。每组提供 1,200 行特征。训练采用岭回归，没有重新训练整个扩散模型。</li>
<li>台场和涩谷只用于拟合，品川、3525、18277 用来比较。V20 曾经使用品川的前摄。此次额外两条行程改为宽前摄加五路环视投到跟车机位，普通前摄没有送入模型。</li>
<li>只替换去噪历史时，固定第一窗的显示结果与 VAE 解码缓存，仅把第二窗的三格历史潜变量换成教师输出。去掉源图时，两窗都保留几何、文本和原有的历史机制。</li></ul>
<h3>与 V15 两步加参考的距离</h3>
<p>三个场景等权。首窗、续窗、全段列为 RGB 平均绝对差，数值越小越接近教师。边缘 F1 越大越接近教师轮廓。最后一列仅取品川第 18–25 帧右下 110 × 72 区域。跟车没有对应实拍，分数无法证明目标位置正确。</p>
<div class="tablebox" tabindex="0"><table><thead><tr><th>首窗 → 续窗</th><th>首窗 ↓</th><th>续窗 ↓</th><th>全段 ↓</th><th>边缘 F1 ↑</th><th>旁车区 ↓</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<h3>同一张 RTX 3060，五组轮换三轮</h3>
<p>V21 一步与 V20 的总耗时中位数只差约 12 毫秒，首帧反而多等约 5 毫秒。暂时没有稳定提速的证据。<a href="09-base.html#v21">查看与官方及上一版的架构差异、显存和画质 ↗</a></p>
<p>品川 37 帧，320 × 192。先投影好图像，再单独计时模型前处理、编码、去噪和解码。表内取预热后三轮中位数。官方行按同一尺寸适配。首帧不含收集 17 帧的等待，10 Hz 还要加 1.6 秒。结果与逐帧实时生成分开看。</p>
<div class="tablebox" tabindex="0"><table><thead><tr><th>方案</th><th>去噪调用</th><th>总秒数</th><th>首帧秒数</th><th>离线帧/秒</th></tr></thead><tbody>{"".join(speed)}</tbody></table></div>"""
