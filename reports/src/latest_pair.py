"""Current comparison extension. The public edition contains only score arrays."""

ROWS=[
('被比较的模型','RealityView 默认 1.3B 两步，Wan 编解码。','V15 教师加黑车提示、源参考与几何扩展。V16 由 V14-still 起步，继承 1.3B 两步底座与旧适配。','日本共 296 张教师图与上一轮 V15 数组相同。这个检查只保证教师复现。'),
('重建前提','流式重建当前多摄，离线有多帧深度、运动掩码及历史补洞路径。','日本监督用 Pi3X、激光雷达、Mask R-CNN 与静态历史。mini 用已有雷达投影，四路浏览器回放用平面投影。','四路计时不含六路重建。即使生成器只取前缀，离线几何仍须复查因果性。'),
('时间预算','整窗 5 潜帧，首窗解 17 张，后续 20 张。','每次只预测 1 个潜帧。每 4 次观察更新一次，只取最后一张为当前输出。','10 Hz 摄入的稳态上限约 2.5 Hz。其余解码帧发生在过去。'),
('几何和掩码','流式 Wan 编码实际的前后帧，首张预补掩码。','学生只编码当前投影，按首帧规则打包本帧有效性及运动，复用轻量解码缓存。','失去短期几何演化，可能加剧快速转向模糊。'),
('源参考','公开 RealityView 无额外源图。变道有源图时随机抽取。','教师看每窗首尾，学生仅看 t−4 和 t，开头重复首张。','教师的未来画面可能包含当前无法判断的物体。'),
('相机和文本','块中心 Plücker 射线，历史相机项为零，文本 K/V 可缓存。','V16 用 post 与 thin 路径，折叠空提示。黑车提示只给教师。','相机、文本和源条件有差异，不能将教师差距全部归因于步数。'),
('随机数和历史','首窗第二份噪声生成初始历史。后续接生成结果末三潜帧。','V16 和 V14 同噪声组按 CPU FP32 复刻 V15 噪声序列，历史始终是初始噪声。','只对齐随机输入。V16 没有用自身生成结果更新主干历史。'),
('注意力长度','满窗无参考 13 组，带两张参考 15 组。','320 × 192 每组 240 个位置，目标与几何各 1 组，3 组历史、2 组参考各取半，共 1,080 个。','注意力位置对的降低和总耗时不成正比。'),
('减步方式','论文 PSR 用同条件、真实历史、嵌套噪声区间，逐级减半。','V16 一步直接回归两步教师终点。两侧可见历史、参考和编码器都不同。','终点监督能补偿部分误差，不能复现论文的匹配条件。'),
('DMD 采样器','1.3B 配置选 Euler，14B 配置选 dmd。','两组 V16 均只调用一次速度网络，从 1 走到 0。','两个学生的推理计算相同。比较的是训练后的权重。'),
('DMD 监督跨度','论文从延长滚动中抽连续三窗共 15 个潜帧，联合打分。','五次短窗预测组为一窗，历史噪声固定。辅助网络只有 98,368 个参数，共享冻结特征。','不能看到跨窗错误如何反过来污染历史。'),
('DMD 教师和更新','冻结双向打分教师。辅助预热 200 次，此后 5 比 1。','用公开两步模型代替，σ 固定 5/6。预热 8 次，此后 2 比 1。新噪声估方向，DMD 系数 0.25。','辅助打分器对学生分布的近似程度仍未知。'),
('可训练部分','论文监督阶段更新 DiT，冻结 VAE 与文本。','11 个训练场景，60 窗，300 个潜帧。两组各训练 120 次，只调最后 FFN 的秩 16 LoRA 与读出，266,304 个参数。','一次初始化的小规模对照。换推理种子不能替代独立训练。'),
('评估目标','论文以 WOD 视频分布、视角跟踪和长序列评估。公开 evaluate.py 测深度锚点。','日本对实拍普通前摄，mini 跟车视角对离线教师，四路只用于测试。','四条评估行程未参加本轮梯度更新，但旧版已经评过。不能外推全车队。'),
('部署判断','作者区分编码、解码、投影和模型缓存。','完整 Wan 解同一 V16 DMD 潜变量，日本 0.2427 → 0.2361，mini 0.3567 → 0.3674。','还原完整解码器没能救回跟车结构。下一步要检查潜变量、历史和投影。')]

CHAPTER=('08','V16 · 两步教师与两名一步学生','这组内容以 V16 训练及部署代码为准。前七组保留 V1 至 V15 各自的实验条件。',ROWS,[
('教师捕获','v16_pairs.py','def capture_teacher'),('训练','v16_train.py','def update_direction'),('因果输入','short_window.py','def current_inputs'),('推理','short_window.py','class Predictor'),('配对复核','paired_v16.py','def audit'),('回放','replay_causal.py','def skip_update')])


def latest(private,root,read,safe,uri,table):
    import numpy as np
    data=read(root/'benchmarks/v16-pairs.json')
    images={}
    rows=[]
    for label,r in data.items():
        if private:
            import cv2
            ref=root/('tmp/cross/scenes' if label.startswith('jp') else 'tmp/v16/pairs/valid')/label/('reference.npy' if label.startswith('jp') else 'rgb.npy')
            video=[np.load(ref)[::4]]+[np.load(root/'output/v16/eval'/label/(k+'.npy')) for k in ('v14','endpoint','dmd')]
            def png(x):
                ok,b=cv2.imencode('.png',x[:,:,::-1])
                if not ok:raise ValueError(label)
                return uri(b.tobytes(),'image/png')
            images[label]=[[png(x) for x in block] for block in video]
        def diff(k):
            d=np.subtract(r['dmd'][k],r['endpoint'][k])
            return f'{sum(d<0)} / {len(d)}　({d.mean():+.5f})'
        rows.append([label,'实拍' if label.startswith('jp') else 'V15 教师',*[diff(k) for k in ('lp','mae','temporal')]])
    title='V16 的 DMD 在哪些地方变差了？'
    html=f'<section id="now"><div class="eyebrow">实测更新　/　V16 · 80 个时刻</div><h2>{title}</h2>'
    html+="""
<p><b>先看跟车视角。</b> 两名学生都从 V14-still 出发。固定输入、训练预算、随机噪声与推理代码，仅改变训练目标，加入 DMD 后，nuScenes 的 60 张中有 45 张在感知距离上离教师更远。特别是 0916，30 张中有 28 张退步。这里没有车外实拍真值。</p>
<div class="cards"><div><small>日本前摄 · 实拍 LPIPS ↓</small><div class="num">0.2474 → 0.2427</div>20 张都更接近。V14 同噪声 0.2699，V15 教师 0.2030。</div>
<div><small>日本前摄 · 像素 MAE ↓</small><div class="num">24.97 → 25.22</div>19 张更差。上角 MAE 从 26.68 升到 26.82。</div>
<div><small>nuScenes · 对教师 LPIPS ↓</small><div class="num">0.3534 → 0.3567</div>V14 同噪声为 0.3446。两名学生都没有超过它。</div></div>
<div class="note warn"><b>决定</b>　下一轮以只学终点的学生为工程对照，保留 V14 回归基线与 V15 画质基准。暂不默认加入这版 DMD。论文表 5 采用不同的教师、初始化、历史和三窗联合监督，两种实验不能相互否定。</div>
<h3>逐时刻核对，避免只看最好的一张</h3>
<p>选择场景与时刻。条形图每一格代表本次交付的一个当前画面。每 4 张取一次，编号从 1 起。青色表示 DMD 的 LPIPS 更低，橙色表示更高。高度按本段的最大绝对差缩放。点击某一格可定位。</p>
<div class="row"><select id="trip" aria-label="评测行程"><option>mini0916</option><option>mini0103</option><option>jp3525-front</option><option>jp18277-front</option></select><button id="backOne">上一张</button><button id="nextOne">下一张</button><output id="when"></output></div>
<div id="ticks"></div><div id="abbox"></div>
<div id="point"></div>
<style>#ticks{display:flex;gap:3px;align-items:center;height:104px;padding:10px 0}#ticks button{min-width:0;flex:1;padding:0;border:0;border-radius:2px}#ticks button.sel{outline:2px solid #102c33;outline-offset:1px}#abbox figure{margin:0}#abbox img{width:100%;display:block}#gridAB{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px;margin:10px 0}#gridAB figcaption{color:var(--ink);font-weight:600}.cards .num{font-size:clamp(19px,1.65vw,27px)}@media(max-width:640px){#gridAB{grid-template-columns:1fr}#ticks{gap:2px}}</style>"""
    if not private:html+='<p class="note">公开版仅含分数。打开本机 output/base15/study.html 可逐张看参照、V14 和两组 V16 的无损输出，支持隐藏答案。</p>'
    html+=f'<script type="application/json" id="paired">{safe([data,images])}</script>'
    html+=table(['场景','参照','LPIPS ↓','像素 MAE ↓','相邻变化误差 ↓'],rows,'metrics')
    html+="""
<p>每格为 DMD 误差更低的次数 / 总数，括号内为 DMD 减终点组的平均差。相邻变化误差取预测与参照的帧间 RGB 变化之差的平均绝对值，含运动和纹理误差。它不能代替真实世界位姿漂移。连续帧相关，不能当作 80 次独立实验。</p>
<p>逐图观察，0916 第 61 张的道路中央和两侧停车位在三个学生中都糊成了色块，第 93 张右排车辆也难以分开。0103 第 17 张中央黄线相对稳定，画面边缘的车形仍被拉长。3525 第 17 张能看清右侧尾灯，但楼宇纹理和路牌已丢失。夜间 18277 第 21 张，亮招牌与车灯混在一起。两名 V16 的肉眼差异小于它们与参照的差异。</p>
<p>实拍自动检测框的匹配从 34/72 到 37/72，但 DMD 夜间只匹配 9/30。相同车辆跨帧重复，Mask R-CNN 匹配不等于人工真值。另一个推理种子下日本 LPIPS 也从 0.2506 降至 0.2451。需要更多行程和训练种子才能判断稳定性。</p>
<h3>速度也要换统计口径</h3>
<p>V16 DMD 的预投影吞吐量约 4.30 张当前画面/秒，完整四路 62 秒回放两次只有 2.08 和 1.84 Hz，P95 分别为 11.73 与 20.58 秒。超时跳过后交付 110/151，P95 降到 474 ms，最长间隔仍有 8.2 秒。只看延迟会漏掉长停顿。</p>
<p>第 04 节第 08 组列出 V16 条件与训练差异。旧版章节保留原始对照与图表。另见 <a href="https://arxiv.org/pdf/2611.40556v3#page=8">论文表 5</a> 与 <a href="https://github.com/tutan123/realityviewrender/blob/main/docs/versions/V16.md">复现记录</a>。</p></section>"""
    return html
