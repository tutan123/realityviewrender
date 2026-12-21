#!/usr/bin/env python3
"""Build reports/14-training-special.html.

Static offline research notebook.  It distinguishes: (A) primary papers and
audited official statements, (B) our own new Q/S training evidence, and
(C) hypotheses for the next RealityView-aligned architecture.  Sources are
local PDFs under papers/training-special and notes under docs/training-special.
"""
from __future__ import annotations
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/14-training-special.html"
SRC = ROOT / "reports/src"
SVG = ROOT / "reports/training_special/svg"


def esc(value):
    return html.escape(str(value), quote=True)


def fig(slug, title, desc, cite=""):
    path = SVG / f"{slug}.svg"
    if not path.exists():
        obj = f'<div style="padding:28px;color:#ffd0b2;font:13px var(--mono)">FIGURE PENDING · {esc(slug)}</div>'
    else:
        m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', path.read_text(encoding="utf-8"))
        ratio = f"{m.group(1)} / {m.group(2)}" if m else "1280 / 880"
        obj = (f'<object data="training_special/svg/{slug}.svg" type="image/svg+xml" '
               f'style="aspect-ratio:{ratio}" aria-label="{esc(title)}">'
               f'<p>请直接打开 <a href="training_special/svg/{slug}.svg">{esc(slug)}.svg</a>。</p></object>')
    return f'''<figure class="diagram" id="fig-{slug}">
      {obj}
      <figcaption class="diagram-meta"><div><h3>{esc(title)}</h3><p>{esc(desc)}</p></div>
      <a href="training_special/svg/{slug}.svg" target="_blank" rel="noopener">打开 SVG ↗</a></figcaption>
    </figure>'''


def head(num, kicker, title, dek):
    return f'''<header class="chapter-head"><div class="chapter-index">{num}</div>
    <div><div class="pc-kicker">{kicker}</div><h2>{title}</h2></div><p class="dek">{dek}</p></header>'''


def eq(tag, source, formula, note):
    return (f'<div class="eq"><div class="eq-top"><b>{tag}</b><span>{source}</span></div>'
            f'<div class="eq-formula">{formula}</div><small>{note}</small></div>')


def evidence(level, label=None):
    names = {"a": "A 一级", "b": "B 可信二手", "c": "C 未证实", "d": "D 失败/风险"}
    return f'<span class="ts-evidence {level}">{esc(label or names[level])}</span>'


def paper_link(slug, label):
    return f'<a href="../papers/training-special/{slug}.pdf" target="_blank" rel="noopener">{esc(label)}</a>'


def ext(url, label):
    return f'<a href="{esc(url)}" target="_blank" rel="noopener">{label}</a>'


NAV = [("verdict", "实测"), ("maps", "方法地图"), ("meanflow", "轨迹"), ("flashrender", "少步渲染"),
       ("waypoint", "可分离"), ("genone", "多视角"), ("pixels", "像素专题"), ("dlss", "DLSS"),
       ("realityview", "Reality View"), ("architecture", "我的架构"), ("roadmap", "路线图"), ("sources", "论文库")]


def hero():
    return r'''
<header class="pc-hero">
  <div class="paper-wrap">
    <div class="ts-hero-grid" style="padding:66px 0 50px">
      <div>
        <div class="ts-stamp">TRAINING SPECIAL · 训练现场 · 2026-12-20</div>
        <div class="pc-kicker">DRIVERENDER / FEW-STEP / PIXEL-SPACE / REAL-TIME NEURAL RENDERING</div>
        <h1>从两步教师到<br><em>实时神经渲染</em></h1>
        <p class="lede">一份把论文、官方仓库、开源复现与这几天真实训练结果放在同一张实验台上的特辑。核心不是“再读一遍摘要”，而是回答：<b>如果要把 DriveRender 推向 Tesla Reality View 那种实时、低成本、几何可信的视觉体验，我们该改哪一层模型、学哪种轨迹、先做哪一步？</b></p>
        <div class="scope">Q 真实前摄三 seed 验证 · S1 全网络 2→1 自蒸馏 · AnyFlow 2.0 / MeanFlow / FlashRender / Waypoint-2 / GenOne / PixelDiT / PixelFlow / DLSS · 13 篇本地 PDF<br>默认状态：V15 两步仍是画质锚点；未因训练特辑切换任何默认。</div>
        <div class="pc-btnrow"><a class="pc-btn solid" href="#verdict">先看我们实跑的证据 ↓</a><a class="pc-btn" href="#architecture">直接看研究架构提案 ↓</a><a class="pc-btn" href="#pixels">像素级扩散专题 ↓</a></div>
      </div>
      <div class="ts-hero-art" aria-hidden="true">
        <svg viewBox="0 0 520 410" fill="none">
          <defs><linearGradient id="beam" x1="0" x2="1"><stop stop-color="#ffbf78"/><stop offset="1" stop-color="#8ce3cd"/></linearGradient></defs>
          <path d="M35 84 C145 80 220 180 364 184" stroke="url(#beam)" stroke-width="1.5" stroke-dasharray="5 6"/>
          <path d="M36 234 C165 240 190 210 364 192" stroke="#b6ee8c" stroke-width="1.5" stroke-dasharray="3 6"/>
          <path d="M90 350 C220 305 290 218 390 196" stroke="#e9b1c6" stroke-width="1.4"/>
          <circle cx="364" cy="184" r="5" fill="#8ce3cd"/><circle cx="365" cy="192" r="5" fill="#b6ee8c"/><circle cx="391" cy="196" r="5" fill="#e9b1c6"/>
        </svg>
        <div class="ring r1"></div><div class="ring r2"></div><div class="ring r3"></div>
        <div class="core">REALITY<br>RENDER</div>
        <div class="sat s1"><b>V15 2-step</b><small>质量锚点 · 2 NFE/窗</small></div>
        <div class="sat s2"><b>Q3 / S1</b><small>实跑：微调 + 全网络 2→1</small></div>
        <div class="sat s3"><b>MeanFlow · AnyFlow2</b><small>轨迹 / 平均速度 / DTR</small></div>
        <div class="sat s4"><b>Pixel + DLSS</b><small>末端高频与几何引导</small></div>
      </div>
    </div>
    <div class="ts-thesis">
      <div class="cell"><small>01 / REAL TRAINING EVIDENCE</small><b>Q3：小 LoRA 三 seed 一致改善前摄约 5%，但 Q1 证明大更新会指标变好、画面变坏。</b><span>训练第一原则：小步、多 seed、真实相机 + 合成域视觉 gate。</span></div>
      <div class="cell"><small>02 / TRAJECTORY &amp; SPEED</small><b>S1：全网络 2→1 把跟随教师误差从 20.93 拉到 12.04，但一步仍未达到 V15 两步的车辆质感。</b><span>下一步不是换一个损失就 any-step；先固定区间 flow-map-lite，再谈多区间。</span></div>
      <div class="cell"><small>03 / ARCHITECTURE BET</small><b>近期做“可训练条件主干 + 多目标课程”；中期押注可分离上下文编码/轻量去噪解码；像素先做 ROI 细化。</b><span>全参数 MeanFlow/AnyFlow2/像素扩散在本机不可复现，必须显式标注为长期假设。</span></div>
    </div>
    <div class="pc-ticker"><div class="inner" style="padding:11px 0">
      <span><b>13</b> 本地论文 PDF</span><span><b>12</b> 张动态 SVG 图版</span><span><b>3</b> 个 Q 成功 seed</span><span><b>1</b> 个 S 一步学生</span><span><b>0</b> 个默认切换</span>
    </div></div>
  </div>
</header>'''


def build_body():
    p = []
    p.append(hero())
    # ============================ 00 VERDICT =========================
    p.append(f'''<section class="chapter" id="verdict">
      <div class="paper-wrap">
        {head("00", "EVIDENCE FIRST / 先看实验台", "我们真跑了什么：Q3 的小胜、Q1 的陷阱、S1 的半程碑", "这一章不引用论文KPI，只讲本仓库 2026-12-20 的真实权重、真实前摄参考与真实成片。完整可复算记录见 <a href=\"../docs/training-special/Q-S-training-log.md\">Q/S training log</a>。")}
        <div class="ts-verdict open"><div class="stamp">默认未切换</div><div><b>当前结论：训练有信号，但还没有一个候选同时赢过 V15 的画质和既有速度—画质折中。</b><p>Q3 的三个 seed 证明继续训练 V15 两步主干能带来约 <b>5% 的独立前摄保真改进</b>；这是真实的小胜利。S1 证明全网络 2→1 LoRA 比 V21 线性头更能学一步学生，但它在跟车上仍有明显灰色条纹/白车结构弱化。Q1 则给出最重要的反例：自动 MAE、LPIPS 都大幅变好，成片却有灾难性网格。于是“什么时候可以改默认”的答案依然是——等多项独立 gate 一起通过。</p></div></div>
        <div class="ts-route">
          <div class="stage"><small>A1 · RUNTIME</small><b>官方全默认跑不起来</b><span>本机 torch2.8/triton-windows 在 Inductor 静态 launcher OverflowError；可执行官方子集在 320×192 只快约 1%，未推翻 V21 紧凑速度结论。明细分见 <a href=\"../docs/experiments/A1-official-runtime.md\">A1</a>。</span></div>
          <div class="stage"><small>A2 · CONTRACT</small><b>几何与参考先冻结</b><span>mask 与官方 pack_masks 相等；独立 rays/RoPE 至 FP32 舍入；V15 front_refs 用源相机内参与 raw-target 锚，与官方 encode_references 在提供源 K 时 latent/ray 最大差 0。<a href=\"../docs/experiments/A2-geometry-reference.md\">A2</a>。</span></div>
          <div class="stage"><small>Q · TWO-STEP QUALITY</small><b>克制型 LoRA 有效</b><span>最后4块 rank8、1.26M 参数、40步；三 seed 在 val 与两留出前摄上 MAE / LPIPS 一致降约5%–6%；跟车抽检与 V15 很接近。仍非默认。</span></div>
          <div class="stage"><small>S · ONE-STEP SPEED</small><b>全网络蒸馏有进展</b><span>最后10块 rank16、6.31M 参数、200步；对 V15两步教师的跟车平均 MAE 20.93→12.04，已优于 V21 全一步15.46与V21混合12.37；但离V15质感尚远。</span></div>
        </div>
        {fig("01-training-map", "图 01 · 从 V15 两步教师出发的三条训练轴", "纵向是训练深度（只读出→多层 LoRA→全网络），横向是目标：两步质量、少步速度、架构/实时。已完成/失败/假说分别着色；默认状态不因一次训练自动改变。")}
        {fig("02-speed-quality-frontier", "图 02 · 速度—质量实证前沿：一步学生已越线，但仍未到终点", "同一 320×192、37帧、同条件的两类证据分开：跟车是对 V15 两步教师一致性（同一量纲），真实前摄是对实拍 MAE/LPIPS（另一量纲）。S1 为新的最快一步研究候选；Q3 两步改善不能直接与一位小数教师MAE混排。")}
        <h3>Q：两步 V15 的 continued flow-matching LoRA</h3>
        <div class="ts-split"><div class="box teacher"><h4>实验设定</h4><p>初始化 V15 官方 1.3b_2step；冻结 Wan VAE 与 UMT5；条件来自 V16 的两窗 V15 缓存（320×192，含源参考，离线 teacher-forced 历史）。真实前摄目标 RGB 由同一 Wan VAE 编码成干净 latent；主损失为 rectified flow 的速度回归 <code>xσ=(1−σ)x0+σε，v*=ε−x0</code>，仅采样 σ∈{{1,5/6}}。仅训练 jp15367-front 与 jp2144-front 四个窗口；jp1341-front 内部验证；jp3525/jp18277 留出。没有 PSR、DMD 或新输出头。</p></div><div class="box student"><h4>结果：小容量三 seed 通过 pilot</h4><p>Q3/Q4/Q5：最后 4 个 block rank 8，仅 <b>1,261,568</b> 个可训练参数（32 个 LoRA 线性层），40步约69秒、峰值4441 MiB。三个前摄上 MAE 约降 5.4%–6.0%，LPIPS 约降 5.2%–6.7%，全37帧平均 MAE 都优于 V15。跟车合成域对 V15 教师 MAE 3.46–4.53、edge F1≈0.95，抽帧/六帧条带没有 Q1 类结构破坏。</p></div></div>
        <div class="wide-table"><table><thead><tr><th>真实目标相机</th><th>V15 基线 MAE</th><th>Q3 MAE</th><th>基线 LPIPS</th><th>Q3 LPIPS</th><th>结论</th></tr></thead><tbody>
        <tr><td>val jp1341-front</td><td>21.415</td><td>20.222</td><td>0.21358</td><td>0.20146</td><td>改善</td></tr>
        <tr><td>留出 jp3525-front</td><td>21.471</td><td>20.294</td><td>0.20233</td><td>0.18964</td><td>改善</td></tr>
        <tr><td>留出 jp18277-front</td><td>22.341</td><td>21.167</td><td>0.21446</td><td>0.20183</td><td>改善</td></tr></tbody></table></div>
        <p class="table-note">Q3 seed23001：最后4块 rank8、40步、AdamW lr2e-5 warmup5。Q4/Q5 独立 seed 同量级改善，见 <a href="../docs/training-special/Q-S-training-log.md">实跑记录</a>。以上是 192×320 小图、小数据 pilot，不能外推到 832×480、长时或新城市。</p>
        <div class="ts-verdict fail"><div class="stamp">Q1 被一票否决</div><div><b>同一实验方向的大更新可以同时让 MAE 与 LPIPS 大幅变好，同时把图像彻底毁掉。</b><p>Q1：最后10块 rank16、6.31M参数、120步。自动指标例如 jp18277-front MAE 22.34→12.90、LPIPS .214→.166；但真实成片在跟车白车、真实前摄树木与建筑边出现大面积点阵/网格，白车变黑点团，远差于基线。它是过拟合小数据域与指标错位的直接证据；<b>我们保留失败权重，不美化结论</b>。因此任何“更好”的候选，先过视觉与跨域回归，再谈上线。</p></div></div>
        <h3>S：全网络 2→1 PSR 与 on-policy 自历史</h3>
        <div class="ts-split"><div class="box student"><h4>S1 · teacher-forced history</h4><p>V15 原权重 + 最后10块 rank16 LoRA（<b>6,307,840</b> 参数）。冻结 V15 两步的精确 clean endpoint 作为教师；目标等价于 Eq.9 最后区间 2→1 的平均速度 <code>v*=(noise−zT0)/(1−0)=noise−zT0</code>。学生 σ=1 只前向一次。200步，1.58 s/步，峰值6369 MiB；内部 holdout endpoint MSE <b>.06717→.01787（−73.4%）</b>。无 DMD、无假评分器、无辅助去噪器。</p></div><div class="box teacher"><h4>S1 · 生成评估</h4><p>一步学生、两窗自生成历史、同样 V15+refs条件：对 V15 两步教师的跟车教师一致 MAE平均 <b>12.04</b>，edge F1平均 <b>0.8615</b>；raw one-step 为20.93/.785，既有 V21全一步15.46/.8084，V21一步+续窗两步12.374/.8496。S1 两窗只需 <b>2 次 DiT 评估</b>（V21混合需3次）。实测总时延约4.14–4.29 s/37帧。 <b>但白车仍灰化/有条纹，未达V15质感。</b></p></div></div>
        <div class="ts-callout teal"><b>把 S1 放进正确的坐标里：</b>S1 不是“失败的一步模型”，它是固定区间 <code>(t=1,r=0)</code> 的<b>单点平均速度监督</b>——是 flow-map 家族里最小的一个特例。它已把“最快一步研究候选”的教师一致误差压低并高于 V21 线性头；但“V15 质量的一步学生”这个 gate 没过。下一步要补的是多区间条件、数据覆盖与训练课程，而不是换一个名字宣称 MeanFlow。</div>
        <div class="ts-callout rose"><b>S2：只跑完一部分，不能计成绩。</b>从 S1 滚出第一窗，取最后3潜帧作为第二窗历史；临时把 LoRA delta 归零，让 V15 两步教师在这份学生历史上给第二窗目标；学生从同噪声/条件/历史一步回归；每20步刷新。内部 jp2144 两 seed endpoint MSE .02716→.02648（first .03475→.03369，second .01956→.01927），随后宿主机分配失败、续训OOM、六站独立成片评估未完成。保留 <code>best-step0040</code> 作消融权重，<b>默认不采纳</b>。</div>
        <div class="ts-sourcebox"><b>复现入口：</b><code>rvr/experiments/a1_runtime_assets.py</code> · <code>a1_official_bench.py</code> · <code>a2_contract_audit.py</code> · <code>q_train.py</code> · <code>q_eval.py</code> · <code>s_make_targets.py</code> · <code>s_train.py</code> · <code>s_self_train.py</code>；结果在 <code>benchmarks/a1_runtime.json</code>, <code>benchmarks/a2_contract.json</code>, <code>output/q</code>, <code>output/s</code>。全部不调用 GPT/云端模型 API。</div>
      </div></section>''')
    # ============================ 01 METHOD MAP =========================
    p.append(r'''<section class="chapter alt" id="maps">
      <div class="paper-wrap">
        ''' + head("01", "LANDSCAPE / 这一年的少步扩散到底在学什么", "先把术语拆开：一致性、端点回归、平均速度、flow map、分布匹配不是同一条线", "所有方法都在减少 NFE，但它们干预的位置不同：输出的是 z0 还是任意 zr？监督是单点、完整轨迹还是分布？教师轨迹来自哪里？这决定了哪些能移植到我们的 1.3B 两步教师上。") + r'''
        ''' + fig("03-few-step-taxonomy", "图 03 · 少步扩散的六条路线与 DriveRender 的位置", "横向是监督信号从单点终点到完整轨迹再到分布；纵向是是否需要强教师/在线自适应。S1 是固定两步教师端点回归的特例，并不等价于论文里的 MeanFlow 或 DMD。") + r'''
        <div class="ts-kv">
          <div class="item"><small>CONSISTENCY DISTILLATION</small><b>只学 z<sub>t</sub>→z<sub>0</sub> 的端点映射</b><span>快，但训练把 PF-ODE 轨迹替换为一致性采样轨迹；AnyFlow 报告它随测试 NFE 增多可能反而退化，缺少原生 any-step 的 test-time scaling。</span></div>
          <div class="item"><small>DMD / ADVERSARIAL DISTRIBUTION MATCHING</small><b>用真假 score 差或判别器纠分布</b><span>能补回归平均造成的模糊/多样性损失；需要冻结强教师 + 在线 fake-score/判别器，训练成本与不稳定显著更高。我们的 Q/S 没有做 DMD。</span></div>
          <div class="item"><small>ENDPOINT / PSR REGRESSION</small><b>固定预算下直接学教师的净位移</b><span>V15 两步→一步的 S1，就是固定区间 [1,0] 的端点速度回归。低成本、稳，但只覆盖一个推理预算；不等于任意步。</span></div>
          <div class="item"><small>MEANFLOW / iMF</small><b>两时间条件的平均速度场</b><span>从零训练，需要 JVP 或等价方向导数；单网络可在1-NFE直接用平均速度外推。ImageNet存在证明，但没有视频/几何证据。</span></div>
          <div class="item"><small>ANYFLOW / FLOW-MAP DISTILLATION</small><b>学任意 z<sub>t</sub>→z<sub>r</sub> 的 flow map</b><span>把平均速度推广到大区间，用中心有限差分近似 JVP；on-policy backward simulation 与 DMD 让多 NFE 可伸缩。依赖大规模教师/数据。</span></div>
          <div class="item"><small>ANYFLOW 2.0 · DTR</small><b>同一 on-policy 状态的轨迹 + 分布联合</b><span>步内连续曲率头 + 参数化 fake score；重点是让监督落在同一个学生中间状态上。规模 5.6B–33B、16×GB200，不适合我们直接复现。</span></div>
        </div>
        <div class="ts-callout"><b>对 RealityView 目标最重要的判断：</b>“两步教师→一步学生”只解决每个窗口的 NFE 减半，并没有解决联合 4 流序列里 H/G/R 每次去噪都要重算、首窗必须等17帧、VAE 编解码串行昂贵等系统瓶颈。要接近“车端实时重绘”，必须同时考虑训练目标（少步/分布）与计算图（哪些上下文只算一次），不能只在一张损失函数上换名字。</div>
      </div></section>''')
    # ============================ 02 MEANFLOW FAMILY =========================
    p.append(r'''<section class="chapter" id="meanflow">
      <div class="paper-wrap">
        ''' + head("02", "TRAJECTORY / MeanFlow → iMF → AnyFlow → AnyFlow 2.0", "从“平均速度恒等式”到“同状态的轨迹+分布联合”：一条越走越贵、也越接近真实生成分布的路", "精读详见 <a href='../docs/training-special/notes/flow-family.md'>flow-family 笔记</a>。下面只留决定架构与研究路线的公式、实证与不能照搬的边界。") + r'''
        ''' + fig("04-meanflow-anyflow", "图 04 · MeanFlow 的平均速度恒等式与 AnyFlow 的任意区间 flow map", "MeanFlow 学从 z_t 到 z_r 的平均速度 u(z_t,r,t)，用 JVP 正确切线 v,0,1 做 stop-grad 回归；AnyFlow 直接参数化 z_r=fθ(z_t,t,r)，用中心有限差分与 on-policy flow-map backward 做多预算蒸馏。") + r'''
        <div class="eq-board">
          ''' + eq("EQ · MF-3", "MeanFlow p.3 Eq.3", "u(z<sub>t</sub>,r,t) = 1/(t−r) ∫<sub>r</sub><sup>t</sup> v(z<sub>τ</sub>,τ)dτ", "平均速度沿真实 PF-ODE 轨迹积分，不是简单两点位移。r=t 时退化为瞬时速度，r=0,t=1 时才是从噪声到数据的一步平均位移。") + eq("EQ · MF-6", "MeanFlow p.4 Eq.4–8", "u(z<sub>t</sub>,r,t) = v(z<sub>t</sub>,t) − (t−r)·d/dt u(z<sub>t</sub>,r,t)", "全导数 d/dt u = v·∂z u + ∂t u 是 Jacobian-vector product（JVP）；用正确切线 (v,0,1)。错误切线在 B/4 消融中 FID 从61.06坏到268.06——不是可随意替换的统计量。") + r'''
        </div>
        <div class="ts-split"><div class="box teacher"><h4>MeanFlow / iMF：证明什么</h4><p><b>MeanFlow</b> 从零训练 1-NFE（单网络、无教师/蒸馏）：ImageNet 256 上 XL/2 676M 的 1-NFE FID <b>3.43</b>，2-NFE 2.20。JVP 训练开销约 +16% wall-clock。默认仅 25% batch 用 r≠t，说明标准 FM 锚点仍是稳定训练核心。<br><b>iMF</b> 把目标重写成对瞬时速度 v=e−x 的 v-loss 回归：<code>Vθ = uθ + (t−r)·JVP<sub>sg</sub>(uθ;vθ)</code>，使回归目标不再依赖网络自己的输出；再加可调 guidance 条件与 in-context conditioning，1-NFE FID 降到 <b>1.72</b>（XL/2，610M）。</p></div><div class="box student"><h4>对我们：不是“换损失”而是换训练制度</h4><p>MeanFlow/iMF 两篇均从零训练；没有视频、没有相机条件、没有显式几何。本地 V15 的只有一步 σ∈{1,5/6} 的离散两步映射，它不是任意 σ 的 PF-ODE 速度 oracle。因此不能把 V15 直接当 MeanFlow 教师，也不能在56个窗上直接加 JVP、两时间头就称为 MeanFlow 复现。可以借鉴的是“固定区间平均速度”的视角与 iMF 的“目标不依赖自身”原则。</p></div></div>
        ''' + fig("05-anyflow2-dtr", "图 05 · AnyFlow 2.0：同一 on-policy 状态上的 DTR 与参数化 fake score", "连续曲率头在一步大 transition 内查询多个 q；轨迹回归把教师查询状态 stop-grad，只更新速度；分布匹配保留对学生生成状态的梯度。参数化 fake score 只在本步区间重加噪，减轻外推误差和来源混合。") + r'''
        <h3>AnyFlow 1.0：把 flow-map 训练工程化</h3>
        <p>AnyFlow（NVIDIA + Show Lab，2605.13724）把学习目标从端点 z<sub>0</sub> 改为任意区间的转移 <code>fθ(z_t,t,r)→z_r</code>，等价于平均速度参数化 <code>fθ=z_t−(t−r)uθ</code>。为了绕开 FSDP 难扩展的 JVP，作者用中心有限差分（两次额外前向）近似 du/dt，并设计 <b>Flow Map Backward Simulation</b>：把整条 Euler rollout 拆成学习到的 shortcut flow-map 段，三段 z_T→z_t→z_r→z_0 都带梯度，在随机 τ 重加噪后做 DMD。其主结果（Wan2.1-T2V-1.3B，VBench Overall）：4-NFE 83.48、32-NFE83.96；14B 84.04→84.10。数字显示 any-step 单调但收益很小（1.3B +0.48，14B +0.06）。训练使用 <b>8×H100</b>、Stage1 6000 iter + Stage2 800 iter、LoRA rank 256、256K 合成视频/14B教师；这些与我们的 3060+56窗不是一个量级。</p>
        <h3>AnyFlow 2.0：DTR 不是“再加一个曲率头”</h3>
        <p>AnyFlow 2.0（NVIDIA，2612.05524）诊断 AnyFlow 的多样性损失：轨迹监督主要约束数据/教师推导状态，分布匹配作用在学生自 rollout 状态，两者不在同一状态；若只加容量，曲率头在纯 velocity regression 下反而更差（H3-T2VA-33B：MMD² 10.46→12.82、VBench85.38→85.13）。DTR 于是用一次主干评估产 K=128 个速度基，对区间内多个 q 连续参数化 vθ(q),xθ(q)；在同一 on-policy 查询状态上联合 <b>VR（教师速度回归） + DM（真假 score 差）</b>；fake score 参数化为条件于来源区间 (t,q) 且只在 u∈(r,t) 局部重加噪。Wan2.1-T2V-14B 4-NFE：Overall <b>85.02</b>、多样性 V-JEPA2 L2 <b>25.41</b>（AnyFlow85.06/22.55；教师29.03）。这说明“质量基本持平、多样性改善”而不是全面碾压；“SOTA”高度依任务/指标：H3上PDMD 85.72胜过其85.45，FLUX.3 GenEval PDD89.95>88.39。</p>
        <div class="wide-table"><table><thead><tr><th>方法</th><th>学生学什么</th><th>需什么监督/教师</th><th>论文关键数字</th><th>本地可行性判断</th></tr></thead><tbody>
        <tr><td>MeanFlow</td><td>平均速度 u(z,r,t)</td><td>JVP；从零</td><td>1NFE FID3.43（676M）</td><td>只借概念；不训JVP</td></tr>
        <tr><td>iMF</td><td>v-loss 重参数化 + guidance条件</td><td>辅助v-head可选；从零</td><td>1NFE FID1.72（610M）</td><td>借目标稳定原则；不换骨干结构</td></tr>
        <tr><td>AnyFlow</td><td>任意区间 flow map z_t→z_r</td><td>14B教师/256K数据；on-policy fake score</td><td>1.3B 4NFE83.48/32NFE83.96</td><td>不可复现；可做固定区间lite</td></tr>
        <tr><td>AnyFlow2 DTR</td><td>连续曲率头 + 同状态VR/DM</td><td>teacher velocity + fake score；16×GB200</td><td>14B 4NFE85.02，多样性略升仍低于教师</td><td>不可复现；小数据加头会过拟合</td></tr>
        <tr class="ours"><td>我们的 S1</td><td>固定[1,0]单点平均速度</td><td>V15两步 clean endpoint</td><td>跟车MAE12.04 vs原raw1 20.93</td><td>已跑；非any-step/非MeanFlow</td></tr></tbody></table></div>
        <p class="table-note">“data-free”仅指不使用目标真值媒体/预计算教师轨迹，不等于 teacher-free、prompt-free、compute-free。来源：AnyFlow / AnyFlow2 论文及 <a href="../docs/training-special/notes/flow-family.md">逐页精读</a>。</p>
        <div class="ts-callout teal"><b>我的研究判断：</b>这条线给 DriveRender 最有价值的不是照抄 JVP/曲率头，而是三点：①S1 已证明固定区间平均速度回归有效，下一步应以 S1 为底座加<b>轻量区间条件</b>，先拟合 V15 已有的 z<sub>1</sub>→z<sub>5/6</sub> 与 z<sub>5/6</sub>→z<sub>0</sub> 两段，做 1/2 步共用网络的 <b>flow-map-lite</b>，并诚实命名为“两步教师数值映射的多区间拟合”，不是 any-step/MeanFlow。②任何分布/多样性损失必须和同状态轨迹监督配对；我们56窗远远不够，先扩数据。③像 AnyFlow2 那样加容量但不配分布监督，可能只过拟合更狠——Q1已给了本地预演。</div>
      </div></section>''')
    # ============================ 03 FLASHRENDER =========================
    p.append(r'''<section class="chapter alt" id="flashrender">
      <div class="paper-wrap">
        ''' + head("03", "FEW-STEP RENDERING / FlashRender", "不是几何 warping 赢了，而是让源流特征先“搬到目标视角”再学平均速度", "FlashRender 与 DriveRender 任务最接近：给定任意长度源视频与目标相机轨迹，生成沿新轨迹的 retake。它选择隐式路线：没有显式反投影/点云/warp 推理。") + r'''
        ''' + fig("06-flashrender", "图 06 · FlashRender 三阶段：RETA 对齐 → MeanFlow 平均速度 → 固定四步 on-policy DMD/GAN", "RETA 只在训练期把第8块源流特征对齐到冻结 VGGT 从目标真值视频抽出的视角特征，推理不加载 VGGT；Stage2/3 将多步教师蒸馏到固定4步，2-NFE明显退化。") + r'''
        <div class="ts-kv">
          <div class="item"><small>BASE &amp; INPUTS</small><b>Wan2.1-Fun-V1.1-1.3B-Control-Camera</b><span>480×832、81帧，8×RTX PRO 6000，三阶段约两周；官方代码/三阶段脚本/3个部分权重（Apache-2.0），基座与数据另取。论文简称“Wan2.1-1.3B-CamCtrl”，实际代码基座更具体。</span></div>
          <div class="item"><small>CAMERA CONDITION</small><b>源/目标双流 + Plücker + RoCE + 相对位姿</b><span>两流共享3D RoPE，目标与源都受目标轨迹的 RoCE 相位，源流每潜帧加 P_src^{-1}P_tgt 嵌入。与 DriveRender“每 token 加 Plücker线性嵌入、G与Z共享RoPE”的实现不同，不能只把模块名对上。</span></div>
          <div class="item"><small>RETA</small><b>训练期源表示转换对齐</b><span>x_src=第8块源流特征；y_tgt=sg(VGGT(目标真值视频)+相机token+1层全局自注意力)。L_RETA=−cos(hφ(x_src),y_tgt)均值；Stage1损失 L_CFM+0.1L_RETA；推理丢弃对齐分支。</span></div>
          <div class="item"><small>STAGES 2–3</small><b>MeanFlow → 固定4步 on-policy DMD+GAN</b><span>Stage2续训20k；Stage3只优化实际4步 schedule，冻结多步教师，可训练 fake score + 判别器；L_DMD+L_GAN，GAN权重0.03。最终无CFG双分支，因此25×是2×50→4 NFE计数，不是端到端墙钟倍数。</span></div>
        </div>
        <h3>它真正发现的问题：采样步数会改变相机控制</h3>
        <p>同一源视频、同一目标轨迹，只用4/12/50步采样时，视角幅度、场景尺度、动态物体落点与新视野内容会变——作者称 <b>sampling-step-dependent camera control</b>。原因解释：干净源 token 固定，带噪目标 token 的几何对应随 denoising timestep 改变，模型每步都要重新建立源→目标对应关系，轨迹更弯，MeanFlow 的平均速度更难学。RETA 在训练期改变<b>源</b>隐藏特征，让它提前带有目标视角结构；消融中去掉RETA后 MEt3R .3071→.3367、TransErr .0122→.0139、RotErr1.236→1.685；换成VideoREPA更差（.3390/1.514），支持“对齐的是源→目标转换，而非泛语义”。</p>
        <div class="wide-table"><table><thead><tr><th>DAVIS 主表（FR Table1）</th><th>NFE</th><th>Runtime</th><th>Dyn-MEt3R ↑</th><th>MEt3R ↓</th><th>TransErr ↓</th><th>RotErr ↓</th></tr></thead><tbody>
        <tr><td>FlashRender-MS（多步自家）</td><td>2×50</td><td>6.5 min</td><td>.8491</td><td>.3059</td><td>.0143</td><td>1.486</td></tr>
        <tr class="ours"><td>FlashRender 全配方</td><td>4</td><td>0.2 min</td><td><b>.8571</b></td><td>.3071</td><td><b>.0122</b></td><td><b>1.236</b></td></tr>
        <tr><td>NeoVerse（显式）</td><td>4</td><td>0.5 min</td><td>.7523</td><td>.3619</td><td>.0343</td><td>3.495</td></tr></tbody></table></div>
        <p class="table-note">B200、480×832；Fig.1 报告49/81/121帧分别约5/10/21 s，4NFE，都是离线整段生成，不含源轨迹估计/BLIP字幕/加载。Aesthetic .5182低于自家MS .5214与GeoAlign .5250，不能写成“4步全面胜多步”；它赢的是动态一致性与相机控制。DAVIS设置：50源×10轨迹=500例，评测见原文。2-NFE会明显退化（Appendix C.4），因此4步是实证甜点，不是1-nFe已可替代。</p>
        <div class="ts-callout"><b>迁到 DriveRender 的正确读法：</b>不能照抄“RETA用VGGT目标真值特征”，因为我们的合成跟车新视角没有同步真值；能用真实前摄对训练。更该借的是<b>先做步数敏感性诊断</b>：比较 V15 两步、S1 一步、Q3 两步在不同源参考/遮挡/相机变化下的几何控制误差（我们可用真实前摄的像素/上角/边F1代理，但缺少FlashRender那样的公开轨迹误差基准）。如果S1的失败主要在高频质感而不是相机偏移，RETA不是第一优先；若相机/动态落点随步数改变，再加入“目标视角特征对齐”的源/参考流正则或条件适配器。FlashRender三阶段共同说明：单靠平均速度不够，Stage3的分布/对抗精修对固定少步的质量仍重要，而我们的S1只做到第一阶段的一小半。</div>
        <div class="ts-sourcebox"><b>官方可复现：</b>代码含 train.py / train_meanflow.py / train_onpolicy.py / configs/base.yaml，Apache-2.0；论文说数据主体 MultiCamVideo+SynCamVideo不随仓库分发。Stage1更新相机/相对位姿/RoPE相位/自注意与交叉注意等适配器；Stage2 20k步、lr3e-5；Stage3 5k步、lr1e-5。我们未下载权重、未在3060跑，B200秒数不能外推。</div>
      </div></section>''')
    # ============================ 04 WAYPOINT =========================
    p.append(r'''<section class="chapter" id="waypoint">
      <div class="paper-wrap">
        ''' + head("04", "SYSTEMS / Waypoint-2", "可分离因果扩散：把“只算一次的重活”移出反复去噪的循环", "Waypoint-2 是实时交互式游戏/第一人称世界模型，不是相机受控NVS；它的价值是给出一条真实可运行的架构证据：大上下文编码器每潜帧一次，小解码器在每步只看当前帧。") + r'''
        ''' + fig("07-waypoint2-scd", "图 07 · Separable Causal Diffusion（SCD）：上下文编码器 vs 帧内噪声解码器", "1.49B总参数：0.78B 30层编码器（帧因果注意力、64+4潜帧KV缓存）每潜帧一次；0.45B 16层解码器每去噪步只看当前潜帧（480空间token），并有8条skip。720p、RTX5090含解码74.62FPS；RTX3060仅11.72FPS。") + r'''
        <div class="ts-split"><div class="box teacher"><h4>架构/训练事实</h4><p>速度分解 <code>v̂_t = D(x_t^σ, σ, h_t)</code>，其中 <code>h_t = E(x_&lt;t, a_≤t, c_≤t)</code>。编码器一次把历史/动作/提示概览成 h_t并维护帧因果KV；解码器每个去噪步只接收当前带噪潜帧、条件token与该上下文，不做跨帧注意力。五阶段：T2I解码器预训练（350k步）→ 双向视频联合（425k+50k）→ 因果适配（25k+50k）→ 长上下文滚动+pinned帧（50k）→ MeanFlow+on-policy DMD少步化。数据/训练总时未披露。</p></div><div class="box student"><h4>可迁移的四个原则</h4><p>①<b>容量分配</b>：把参数放在每帧只一次的编码器；反复执行的部分保持浅。②<b>KV缓存</b>：上下文可压缩但不能假定固定向量能丢；WP2保留64+4潜帧缓存。③<b>pinned锚帧</b>防漂移；注意它靠注意力模式，不是硬几何。④<b>训练摊薄</b>：一次encoder前向服务多个噪声draw，降训练成本。</p></div></div>
        <div class="wide-table"><table><thead><tr><th>每潜帧去噪步数 N</th><th>1</th><th>2</th><th>4</th><th>8</th><th>16</th><th>48</th></tr></thead><tbody>
        <tr><td>SCD 总 TFLOPs（满上下文）</td><td>4.57</td><td>5.06</td><td><b>6.04</b></td><td>8.00</td><td>11.92</td><td>27.58</td></tr>
        <tr><td>同深同宽单流46层</td><td>6.30</td><td>12.60</td><td><b>25.20</b></td><td>50.39</td><td>100.79</td><td>302.36</td></tr>
        <tr><td>单流 / SCD 比值</td><td>1.4×</td><td>2.5×</td><td><b>4.2×</b></td><td>6.3×</td><td>8.5×</td><td>11.0×</td></tr></tbody></table></div>
        <p class="table-note">只数 Transformer 矩阵乘，不含AE；是等深/等宽反事实算力，不是实际应用加速承诺。对已经两步骤的路线最相关的是N=1/2仅1.4×/2.5×；4.2×不是“装上即得”。实测含AE解码 RTX5090 74.62FPS、RTX4090 59.08、RTX3060 11.72；不能宣称“全部消费级实时”。</p>
        <div class="ts-callout rose"><b>不是 Drop-in：</b>DriveRender 每窗联合去噪5个目标潜帧，四流[H;Z;G;R]在<b>每层</b>双向自注意力，Z与G/H/R的交互正是几何锚定的学习结果；SCD把这种跨帧交互移出每步。要换成SCD必须重训整个四流模型，且若逐潜帧生成会改掉17/20帧联合时间一致性。关键不是“能不能缓存固定条件的K/V”（当前双向注意里静态流也会随Z更新，不能无条件跨步缓存），而是先做阶段计时看H/G/R的QKV/FFN占多少；若收益主要来自Z重复而非固定流，从减少步数/共享VAE已拿到。将SCD作为12GB单卡以外/长时研究的长期分支，不做本周主路线。</div>
        <div class="ts-sourcebox"><b>发布状态（2026-12-20核查）：</b>论文只有项目页 over.world/waypoint-2；未找到官方Waypoint-2代码或权重（Overworld已有HF/仓库到1.5系列）。参数/训练数据/蒸馏迭代/训练GPU时未披露。“Waypoint-2 论文”可引用，不能当作可下载基座。</div>
      </div></section>''')
    # ============================ 05 GENONE =========================
    p.append(r'''<section class="chapter alt" id="genone">
      <div class="paper-wrap">
        ''' + head("05", "MULTI-VIEW / GenOne", "Generate Once, Render Multiple Views：把“每个相机各生成一条视频”换成“生成一次共享场景，再查询渲染”", "多相机驾驶视频生成。它提供的是共享随机变量的表示学习证据，不是显式3D重建，也不是实时流式模型。") + r'''
        ''' + fig("08-genone", "图 08 · GenOne：Q-Former 场景潜变量 Z → 目标相机射线查询解码", "冻结Wan2.2 VAE特征经Q-Former压成与相机数无关的共享场景token Z；目标rays/timestamps只在scene decoder查询时进入。33帧7机位时Z=25,515×48 token，vs 102,060 per-view tokens。") + r'''
        <div class="ts-split"><div class="box teacher"><h4>方法结构</h4><p><b>Stage1</b>：每路相机冻结Wan2.2 VAE特征（33帧→9潜时间步）经12层×768 Q-Former汇总为时序场景token Z；输入受相机rays/time经AdaLN调制。解码器12层×768以目标相机校准rays+timestamp为query做cross-attn到Z，输出该视角latent，冻结VAE还原RGB。另用未来3D车辆框投到各相机形成软障碍mask与前景加权，有限容量导向车辆。训练目标组合像素/LPIPS/目标mask L1/Haar高频/PatchGAN/KL。<br><b>Stage2</b>：冻结Stage1，只训0.78B（20层×1536）条件流匹配DiT，在Z空间去噪；条件C含t=0三路相机、整段未来3D框+类别（含未来）、初始视角。</p></div><div class="box student"><h4>关键数字与代价</h4><p>33帧7机位：共享Z <b>25,515×48</b> vs per-view <b>102,060</b> tokens。35步时，共享Z采样聚合GPU时间2min49 vs 同模型per-view profile 29min14，约10.4×；GenOne总推理3min35，仍远非实时。表3数字是<b>聚合GPU时间</b>：Cosmos用8×H20，GenOne用1×H20，不能直接当单请求墙钟倍数。GenOne每视角新增成本主要是VAE解码；同一Z 1→7视角RGB解码6.40→44.84s，占新增耗时38.43/38.83s。</p></div></div>
        <div class="ts-kv">
          <div class="item"><small>效果证据</small><b>0.78B gFID 19.25 / gFVD 82.05</b><span>跨视角MEt3R .58优于Cosmos2.5/3 .60、MagicDrive-v2 .60，VGGT depth/RGB对齐误差也更低；但增量小、无误差条；质量对多相机只称 competitive，非全面SOTA。</span></div>
          <div class="item"><small>不是无损3D</small><b>共享Z仍低于重建上界约4dB级</b><span>重建PSNR30.52静态/29.07动态；非queryable上界GAE34.84/34.09。无显式深度/体素/BEV/3DGS，学到的隐式token不能当米制几何。</span></div>
          <div class="item"><small>条件泄漏/未来信息</small><b>给了全片未来3D车辆框 + t0三路图</b><span>是“给定未来布局合成”而非因果动作条件世界模型；没有框时无可用退化结果。固定7相机校准rig；论文将灵活机位/长时/流式/闭环列为未来。</span></div>
          <div class="item"><small>发布状态</small><b>代码/权重尚未发布</b><span>题面中的 lty2226262/GenOneView 返回404；官方项目页指向 lty2226262/GenOne，仓库仅README写 “Code and checkpoints are coming soon”。不可按可运行开源系统引用。</span></div>
        </div>
        <div class="ts-callout"><b>对 RealityView 的两个启发，分近期与远期：</b>近期，多视角/轨道输出的高昂成本在每视角解码，而不是全部在扩散生成；可以探索“共享隐变量 + 轻量view decoder”作为多相机数据生产/轨迹一致性研究的长期方向，但我们的主要产品是单个follow目标，不能先以它换掉稳定的逐窗渲染。远期，GenOne的共享场景变量与显式投影几何并不冲突：可以把G/R/多相机rays作为硬条件，让共享Z学未观测内容；但它的固定rig+未来框+分钟级离线成本，距实时车端很远。它是研究议程的“结构类比”，不是工程替代。</div>
      </div></section>''')
    # ============================ 06 PIXEL SPECIAL =========================
    p.append(r'''<section class="chapter night" id="pixels">
      <div class="paper-wrap">
        ''' + head("06", "SPECIAL / 像素级扩散专题", "Pixel-wise 不是一个算法，而是三种不同的下注位置", "你对这个方向感兴趣，所以把它单独做成最厚的一章。证据来自 PixelDiT 全文以及 PixelFlow、pMF、DiP、PiD、Video-PiD 五篇新增论文；详见 <a href='../docs/training-special/notes/pixelwise.md'>pixelwise 精读</a>。") + r'''
        <div class="ts-callout" style="border-color:#b6ee8c"><b style="color:#d7ffd0">先把三种“pixel-wise”拆开</b><br>①<b>像素空间生成</b>：扩散/flow 的状态就是 RGB，完全不用 VAE，如 PixelDiT、PixelFlow、pMF。②<b>像素级局部细化</b>：全局仍由大 patch/Transformer 建结构，另设局部头恢复高频，如 PixelDiT 的 PiT、DiP 的卷积 Patch Detailer。③<b>渲染输出端的图像空间预测</b>：生成主干仍在 latent，像素模型只当生成式解码头/上采样/细化，或神经渲染器，如 PiD、Video-PiD、DLSS。它们的工作层级不同，不能统称“像素扩散”。</div>
        ''' + fig("09-pixeldit", "图 09 · PixelDiT：像素流不是把 ViT patch 调小，而是双级 DiT + 逐像素调制 + token 压缩", "Patch-level DiT负责全局语义；Pixel-level DiT（PiT）给每个像素隐藏状态；Pixel-wise AdaLN为每个像素生成scale/shift/gate；Pixel Token Compaction只压缩全局注意力序列，不删逐像素计算。") + r'''
        <h3>为什么 latent 赢了，PixelDiT 又补了什么</h3>
        <p>Latent diffusion 把去噪从百万级 RGB 标量搬到压缩表示，使全局注意力、激活与KV缓存的成本降到可训练/可推理。PixelDiT 表15统一口径：DiT-XL/2、SiT-XL/2 单前向约 <b>238 GFLOPs</b>，PixelFlow-XL/4 为5,818 GFLOPs；PixelDiT-XL 用双级设计压到 <b>311 GFLOPs</b>，256² gFID <b>1.61</b>，才真正改变“像素空间必然很贵”的旧判断。代价是它没删掉逐像素计算：256²时PiT有65,536个位置，480×832时有399,360个位置；全局注意力仅通过token压缩控制。</p>
        <div class="ts-split"><div class="box teacher"><h4>VAE 的损失：有硬证据，也有边界</h4><p>PixelDiT 用FlowEdit做局部编辑（自行车→摩托车），先直接重建SD3/FLUX的VAE，墙上的小字在进生成前就已被压缩损坏；PixelDiT无VAE则保住背景小字。281对编辑样本、SAM3取编辑框外背景：PixelDiT MSE <b>0.001522</b>、SSIM<b>0.8628</b>；SD3为0.004349/.8400，FLUX为0.009105/.8254。MSE比FLUX低约6×。<b>边界</b>：这是编辑/小字/高压缩tokenizer案例，不是“latent所有指标必败”；PixelDiT自己也承认整体质量与最佳latent有差距，只是把差距缩小。</p></div><div class="box student"><h4>PixelDiT架构的四个关键</h4><p>①Patch DiT（默认p=16）全局语义；②Pixel-level DiT：每像素RGB投成D_pix=16维隐藏，不把patch压成一个向量；③Pixel-wise AdaLN：每个patch的语义token产生p²×6D_pix个逐像素scale/shift/gate；④Token Compaction：跨patch自注意前把每patch的p²×D_pix压成一个宽token，之后展开回像素。消融：plain DiT/16 80ep gFID9.84→加RoPE/RMSNorm8.53→双级+compaction3.50→逐像素AdaLN2.36→长训1.61；不做compaction达82,247 GFLOPs并OOM。</p></div></div>
        <div class="ts-kv">
          <div class="item"><small>RESULT</small><b>797M XL：FID 1.61@256 / 1.81@512</b><span>ImageNet 320 epoch；T2I 1.311B：GenEval 0.78/0.74，DPG-Bench83.7/83.5@512/1024；25步，单A100 fp16 512² 1.07样本/s、1024² 0.33样本/s。不是3060可复现的配方。</span></div>
          <div class="item"><small>NOT A ONE-STEP MODEL</small><b>PixelDiT 原文没有蒸馏</b><span>目标是Rectified Flow速度MSE+REPA，分类默认100步、T2I25步。它靠架构+长训练换质量，不是少步速度模型。不能写成“PixelDiT+MeanFlow已验证”。</span></div>
          <div class="item"><small>NOT “NO PRIOR”</small><b>仍需DINOv2 REPA + Gemma-2文本先验</b><span>去掉REPA后80ep FID2.36→6.58；in-context文本条件改用Gemma-2。它去掉的是VAE重建，不是所有预训练语义先验。</span></div>
          <div class="item"><small>TRAINING PAIN</small><b>loss spike、高成本、长训练仍开放</b><span>1.3B T2I约26M图文对；PixelDiT-XL训练1.6M iter×batch256，T2I 400K×1024+100K×768；GPU数量/小时未报。复杂手、精细建筑仍会失手。</span></div>
        </div>
        <h3>2025–2026 的六条像素路线：不是同一件事</h3>
        <div class="wide-table"><table><thead><tr><th>工作（日期/机构）</th><th>核心贡献</th><th>关键数据</th><th>对DriveRender最相关的部分</th></tr></thead><tbody>
        <tr><td><b>PixelFlow</b> 2504.07963 / HKU+Adobe</td><td>同权重多尺度像素flow：低分辨率多算、逐级2×放大重加噪，无VAE/无外置超分器</td><td>DiT-XL/4 677M；ImageNet256 FID1.98；默认4阶段×30步；最后全分辨率阶段约占80%推理时间；A100512² 0.05样本/s</td><td>级联摊薄平均成本但不消除最高分辨率账单；480×832比256²多6.1×像素</td></tr>
        <tr><td><b>pMF</b> 2601.22158 / MIT+CMU</td><td>从零、一步、无latent像素MeanFlow；网络输出x而非u，用MeanFlow JVP回归v；可加LPIPS/ConvNeXt感知损失</td><td>956M H/16，1NFE，FID2.22@256 /2.48@512；仍落后一步latent iMF1.72；JAX/TPU，batch1024</td><td>存在性证明，不是驾驶/视频配方；输出x而非高维噪声u的设计值得记住</td></tr>
        <tr><td><b>DiP</b> 2511.18822 / NJU+腾讯+NUS</td><td>DDT/DiT大patch全局 + 每patch轻量4下采样/4上采样卷积U-Net Detailer，联合训练预测噪声</td><td>631M，只多约0.3%（~2M）参数；FID1.79@600ep /2.16@160；256² 0.92s/100步；160ep 92×8 GPU·h；把DiT26→32层只5.28→4.91，加头→2.16</td><td><b>局部容量>继续堆大全局Transformer</b>；“头”与主干联合预测、不是后处理美颜</td></tr>
        <tr><td><b>PiD</b> 2605.23902 / NVIDIA</td><td>不替换latent生成器，将VAE解码改成条件像素扩散/上采样；PixelDiT先验+ControlNet风格sigma-aware门控；DMD2蒸成4步</td><td>512²latent→2048²：RTX5090编译后979.3ms、13.0GB；GB200 208.8ms；训练128×H100约1天+64×H100半天+128×H100约2h；小字LPIPS.09但PSNR24.19<教师25.00</td><td>最贴近的“生成式解码头”方向；感知更锐≠事实更准；我们12GB不能直接搬</td></tr>
        <tr><td><b>Video-PiD</b> 2612.01206 / USTC+阿里+上交+浙大</td><td>把PiD推到流式视频输出端：latent条件、每chunk一次前向、直接输出高分辨率RGB；Visual DiT（3D RoPE、有界KV）+因果卷积U-Net</td><td>2560×1440、200帧：H800后端12.11–12.42s，相对VAE+FlashVSR Turbo加速2.06–2.09×，MUSIQ+1.9–3.4；峰值27.04–31.03GiB；约16–16.5fps是H800的2K后端，不是3060 30fps</td><td><b>若做像素解码头，参考它的流式有界状态+混合卷积/Transformer骨架</b>，不是拿它的数字承诺本机</td></tr>
        <tr><td><b>DLSS 4/5</b> NVIDIA（见下章）</td><td>专用实时神经渲染/SR/RR/帧生成；DLSS5 3D引导神经渲染</td><td>官方不称其为扩散；DLSS5仅RTX50；3060仅SR/RR</td><td>方法论：几何/运动条件、确定性、时间稳定、控制权限；不是像素扩散证据</td></tr></tbody></table></div>
        <p class="table-note">跨论文数字来自不同硬件/任务/NFE，不可当同一排行榜。来源与逐项口径见 <a href="../docs/training-special/notes/pixelwise.md">pixelwise 笔记 §2.6</a>。pMF、PixelDiT、PiD的“一步/少步”证据分属不同骨干，不能互相补写成已成立组合。</p>
        ''' + fig("10-pixel-landscape", "图 10 · 像素路线的成本账与 DriveRender 的三级混合路线", "A：冻结 latent 主干 + 1–8M 参数几何引导 ROI 残差U-Net（确定性，NFE=1，先做）；B：若仍缺高频，再把ROI头升级为条件一步flow/生成式解码头；C：整帧像素扩散仅作离线质量上限探针。") + r'''
        <h3>把账算在 DriveRender 自己的分辨率上</h3>
        <div class="wide-table"><table><thead><tr><th>计量对象（每RGB/潜帧）</th><th>320×192</th><th>480×832</th><th>含义</th></tr></thead><tbody>
        <tr><td>原图RGB标量</td><td>184,320</td><td>1,198,080</td><td>480×832多6.5×</td></tr>
        <tr><td>Wan VAE latent标量（16×H/8×W/8）</td><td>15,360</td><td>99,840</td><td>相对RGB空间12×，再时间4×≈48×</td></tr>
        <tr><td>当前生成器DiT token/潜帧</td><td>240</td><td>1,560</td><td>五潜帧1,200 vs7,800</td></tr>
        <tr><td>PixelDiT逐像素PiT位置/RGB帧</td><td>61,440</td><td>399,360</td><td>每位置D_pix=16隐藏；不是只有1,560个向量</td></tr>
        <tr><td>PixelFlow p=4 patch流token/RGB帧</td><td>3,840</td><td>24,960</td><td>自注意力对数相对latent为256×</td></tr>
        <tr><td>首窗17 RGB帧的p=4像素流token</td><td>65,280</td><td><b>424,320</b></td><td>几乎把整段视频当一个序列做全局注意；不是单图</td></tr></tbody></table></div>
        <p class="table-note">数字按官方Wan VAE patch/流式展开（首窗5潜帧→4L−3=17 RGB帧）与PixelDiT/PixelFlow公开配置推导；PixelDiT 480×832的单前向约2.7 TFLOPs只是按1024²/16的7,147 GFLOPs面积粗算，不是实测。本机12GB上PixelDiT-XL全参数AdamW仅16B/参数就约12.75GB，1.3B>20GB，尚未计激活。</p>
        <h3>我的观点：像素扩散不是替代 latent，而是 DriveRender 最该先试的“末端高频工具”</h3>
        <div class="ts-split"><div class="box student"><h4>为什么值得押注</h4><ul><li><b>小车轮廓/车道边/标识小字/细反射</b>正是VAE 8×下采样最容易抹平的地方；PixelDiT的编辑背景与小字证据方向明确。</li><li>DriveRender很多伪影（白车边缘彩晕、车顶横纹、文字融化）是<b>生成 latent→RGB解码头的高频不足/不一致</b>，不必全换生成主干。</li><li>局部U-Net/逐像素头有归纳偏置；DiP仅0.3%参数把FID5.28→2.16，说明“小头”性价比可能远高于继续加全局LoRA/层数。</li><li>后端可放任意既有latent模型之后，和Q3/S1正交互补，可作为质量增益而不是再赌一个少步训练目标。</li></ul></div><div class="box warn"><h4>为什么不是第一招做整帧像素扩散</h4><ul><li>480×832像素是latent序列的6.5×；流式展开+N步+CFG下算力/显存完全超本机；全参训练更不可能。</li><li>感知锐度≠事实保真：PiD小字LPIPS更好，但PSNR/SSIM低于教师；生成式像素先验可能把模糊笔画“编成像字的字”。车牌/交通标志必须保守。</li><li>缺少驾驶像素级配对真值：目标跟车视角只能靠教师；像素头若无真实GT，只会放大教师或数据偏差。要先用真实前摄/真实多相机训练。</li><li>DLSS有引擎G-buffer/运动矢量/确定性硬约束；我们没有等价稳定缓冲。不要用DLSS的实时数字为像素扩散背书。</li></ul></div></div>
        <div class="ts-callout" style="border-color:#b6ee8c"><b style="color:#d7ffd0">推荐的三级路线（可证伪）</b><br><b>A · 先做确定性 ROI 残差像素细化器（不是扩散）</b>：冻结V15/S1或Q3主干与Wan VAE解码，得到 x_vae；后接3–8层、3尺度、宽32–96的gated conv U-Net，约1–8M参数，最后层零初始化使初始恰为恒等。条件 g = 投影warp/valid/alpha/motion、深度/遮挡/车辆实例mask、相机rays、参考warp、历史帧。输出 <code>x̂=x_vae + m_ROI·ΔRGB</code> 而不是整图重建；损失 L1/Charb+SSIM+LPIPS+时序warp/遮挡一致性+边缘/车体ROI加权。先320×192，冻结全部大模型，NFE=1、确定性。若车体轮廓带/小字区域无显著改善或延迟不值，停止。<br><b>B · 若A达标但“缺失高频”仍明显，再把同一头升级为条件一步像素flow/生成式解码头</b>：输入 latent条件z（可带σ噪声，采用PiD的sigma-aware gate，见Video-PiD流式有界状态），输出x_t→x_0一步速度；先在离线、小图、真实前摄上验证保真与幻觉，再谈集成。不要直接复制1.3B PixelDiT/128×H100/DMD2。<br><b>C · 整帧像素扩散仅做离线研究对照/质量上限</b>：可训练320×192小PixelDiT/DiP式模型作教师或上界探针，不把它作为3060实时产品路径。先承认12GB全参训练状态都放不下。</div>
        <div class="ts-sourcebox"><b>必读顺序：</b>想快速抓住这个方向，先看 PixelDiT 图1/3与表5/6/14/16，再看 DiP 表2（0.3%参数消融）、PiD 图5/表2–3（生成式解码的利与险）、Video-PiD 表1（流式后端），最后读 NVIDIA DLSS 官方页面辨清“神经渲染≠扩散”。完整本地论文见 <a href="#sources">本报告论文库</a>，详细技术笔记 <a href="../docs/training-special/notes/pixelwise.md">pixelwise.md</a>。</div>
      </div></section>''')
    # ============================ 07 DLSS =========================
    p.append(r'''<section class="chapter" id="dlss">
      <div class="paper-wrap">
        ''' + head("07", "REAL-TIME NEURAL RENDERING / NVIDIA DLSS", "DLSS 是方法论启发，不是“像素扩散能实时”的证据", "用户特别提到 DLSS。这里只使用 NVIDIA 官方页面/开发者博客/Streamline 指南，并把官方事实与公共争议分开。精读见 <a href='../docs/training-special/notes/pixelwise.md'>pixelwise §3</a> 与 <a href='../docs/training-special/notes/ecosystem.md'>ecosystem §5</a>。") + r'''
        <div class="ts-kv">
          <div class="item"><small>DLSS 4 / 2025-01</small><b>Transformer for SR / RR / DLAA + Multi Frame Generation</b><span>官方称图形行业首个实时Transformer应用，网络约两倍于CNN、利用自注意力跨整帧/多帧。MFG每个传统帧最多生成3额外帧（DLSS4首发口径），后技术页在DLSS4.5语境写最多5帧；版本要写清。RTX3060可SR/RR/DLAA，不可MFG/DLSS5。</span></div>
          <div class="item"><small>DLSS 5 / 2026-03-16，09-01上线</small><b>3D-Guided Neural Rendering，仅RTX50</b><span>官方定位是最终渲染阶段的实时神经渲染，以引擎渲染帧和几何/纹理/光照缓冲为“不可动摇的基础”，增加光影/材质细节；NBA2K27首发；支持全部RTX50桌面/笔记本。不是Frame Generation，也不是单纯分辨率放大。</span></div>
          <div class="item"><small>WHAT INPUTS?</small><b>官方反复写明：每帧 color + motion vectors</b><span>9月上线文说模型训练时能识别surface albedo、detailed lighting、surface normals等引擎数据；但公开材料没有给运行时完整buffer绑定清单。不能把“训练中用作识别线索”改写成“运行时列举albedo/normal输入”（后者是RR）。</span></div>
          <div class="item"><small>TEMPORAL / DETERMINISM</small><b>严格一帧进、一帧出，强调确定性与时间稳定</b><span>官方明确对比“标准扩散模型同一提示十次输出不同”的随机性，认为不适合游戏。因此官方口径里DLSS5不是迭代去噪扩散；内部架构/损失未公开，不应反过来绝对断言绝不含任何扩散派生组件。</span></div>
        </div>
        <div class="ts-split"><div class="box student"><h4>可以借给 DriveRender 的工程原则</h4><ul><li><b>条件化而非无条件生成</b>：用几何/运动/材质缓冲约束像素预测；引擎渲染的结构是基础，网络只补它不擅长的低频/高频项。DriveRender已有G warp/alpha/motion/camera rays，是比文生图更接近这种条件渲染的天然优势。</li><li><b>时序复用</b>：运动矢量/历史反馈/遮挡防止闪烁；DriveRender的H/ROPE/参考帧同理。区别是DLSS有引擎真值运动矢量，我们的warp/flow来自带误差投影，须先保证几何置信度。</li><li><b>输出端局部控制</b>：开发者可调强度、语义/资产遮罩，避免一键全画面风格化。我们的像素细化器可先只改车体轮廓带/道路边缘ROI，文字/车牌保守；显式mask比全图生成安全。</li><li><b>确定性单帧</b>：产品可用性要求同一输入可复现、无随机闪烁；V15确定性输出hash稳定（A1），而任何扩散学生都要测随机性/时序稳定性。</li></ul></div><div class="box warn"><h4>不能借的结论与真实争议</h4><ul><li><b>“DLSS跑得快→像素扩散在3060可实时”是错误因果。</b>DLSS5是仅RTX50的专用紧凑网络，内部未公开；使用数十年图形工程积累的稳定G-buffer/运动数据；3060不支持DLSS5。</li><li><b>不是同一任务：</b>DLSS5增强已渲染帧的材质/光照，不生成新视角/新世界状态，也未公开任何扩散NFE/参数数；DriveRender要补遮挡、换轨迹、合成未见内容，难度更高。</li><li><b>公共争议是真实的设计风险：</b>BBC采访的从业者批评“uncanny/削弱美术风格”，Digital Foundry的Alex Battaglia称其可能“trample on artistic vision”，RPCS3开发者称“AI slop”。这些是具名观点而非对照实验；NVIDIA称开发者可控制、保留艺术家意图，也需独立验证。</li><li><b>用我们的话：</b>生成式像素锐度可能在车体/路面制造“看起来更真但与原场景不一致”的细节。对安全相关标识/车牌/信号灯应优先保真，不以感知分替代正确性。</li></ul></div></div>
        <div class="ts-callout teal"><b>DLSS 给 RealityView 路线的真正启发：</b>不是“用扩散替换渲染”，而是把系统拆成 <b>可靠的基础渲染/几何缓冲 + 轻量学习式修正器</b>。DriveRender 的几何G已经是显式投影；我们可以把目标从“从噪声重画每个像素”改为“保留投影/VAE解码的可靠结构，用学习网络只修错误与高频”。这正是下一章像素混合路线的A/B；也是与Tesla所称“从上一帧加噪续画”不同的另一条可实现路线。</div>
      </div></section>''')
    # ============================ 08 REALITYVIEW EVIDENCE =========================
    p.append(r'''<section class="chapter alt" id="realityview">
      <div class="paper-wrap">
        ''' + head("08", "FIELD EVIDENCE / Tesla Reality View", "Musk 的一条长帖能确认什么、不能确认什么", "把“Tesla 技术人员自己的解读”“开源复现”放在一级/二级/推断三级证据里。完整引用、时间戳、中文媒体纠错见 <a href='../docs/training-special/notes/ecosystem.md'>ecosystem 笔记</a>。") + r'''
        <div class="ts-verdict"><div class="stamp">A 级<br>官方自述</div><div><b>真正来自 Tesla 人的公开技术信息，核心是 @elonmusk（CEO）2026-11-22 11:02 UTC 的长帖，以及 Tesla AI 负责人 Ashok Elluswamy 的一句 “Produced end-to-end, pixels-in-pixels-out”。</b><p>截至 2026-12-20 没有找到 Tesla 关于 Reality View 的论文、技术博客、模型卡、权重、公式或独立 benchmark。以下事实均属公司/高管自述，未独立复现；把它写成“论文证明”或“DriveRender 是 Tesla 技术”都错。DriveRender 论文作者来自 HKUST 与 DeepRoute，官方 README 自认尚未在 RealityView 数据上规模训练、early preview。</p></div></div>
        <div class="ts-sourcebox"><b>Musk 原帖逐句结构（镜像全文与 KOCPC/Ran Cheng 引用一致）：</b><br>
        “We’ve had a ~pixel-perfect world model since last year … The (much) smaller version of that in the car is a <b>conditional mean-flow model</b>, based on the recent sequence of <b>Tesla Universal Vision Encoder features</b>, which are the same ones that are plugged into the <b>3B encoder model</b> that produces the driving actions. We fork off from these UVE features, then run a separate <b>~1B diffusion model</b>. This takes in the <b>previous reality-view generation with added noise</b> and then denoises it to the current visualization. It then produces a small video chunk (<b>8 images at 36 fps</b>, at the resolution of the UI screen). This work is done by <b>1/2 of a TRIP engine every UVE frame at 18 hz</b> and is spread over <b>4 cycles</b>. Currently, the latency is a bit high due to compute constraints, but we have ways to <b>interleave newer UVE features along the diffusion transformer layers to cut roughly 35% of the latency</b>.”<br><span class="ts-small">链接：<a href="https://x.com/elonmusk/status/2124458557525397780" target="_blank" rel="noopener">x.com/elonmusk/status/2124458557525397780</a>；直接 x.com 只返空壳，全文由公开 fxtwitter 镜像取得并与两处独立引用核对，原始JSON保存本地。</span></div>
        <div class="ts-split"><div class="box teacher"><h4>可以写入设计约束的声称</h4><ul><li><b>共享特征主干：</b>渲染分支不是另起前端，直接从UVE特征序列分叉，与驾驶动作模型共享；官方发布说明也确认升级视觉编码器在FSD/Robotaxi/Optimus共享、并在数百万条互联网视频上训练。</li><li><b>条件 + 上一帧自条件：</b>Musk称条件均值流使用最近UVE特征，输入是“上一轮生成加噪”再去噪为当前帧；这是递归自条件渲染，不是每帧纯噪声文生视频。</li><li><b>分块流式：</b>每次一小段8张图、36fps、匹配UI分辨率；18Hz UVE每4 cycle出一块；目标用半个TRIP加速引擎。</li><li><b>计算瓶颈意识：</b>小型decoder放入片上SRAM、沿DiT层穿插更新鲜UVE特征以降低约35%延迟（后者是“有办法”、未来方案，不是已交付数字）。</li></ul></div><div class="box warn"><h4>不能升格为事实的推断</h4><ul><li><b>不等于 Geng 等人的 MeanFlow。</b>“conditional mean-flow model”是Musk的称呼；没有引用论文、公式、步数、JVP/两时间头证据。同一术语可能只是平均速度/条件流的泛称。不能写成“Tesla用MeanFlow实现1-NFE”。</li><li><b>“云端世界模型的蒸馏版”是中文媒体推断。</b>Musk只说“much smaller version of that”，训练方法未公开；不能写“已蒸馏”。</li><li><b>没有公开步数/目标/权重/延迟实测。</b>“36fps”是输出播放规格；按8/36=0.222s与4/18=0.222s的自洽算术，是每222ms出一个8帧块（约4.5次模型调用/s，等价生成36 RGB帧/s），不是每秒36次独立去噪迭代，也不是端到端延迟实测。</li><li><b>不是“纯像素无几何”。</b>Ashok的“pixels-in-pixels-out”只描述IO端到端，不排除模型内部有3D/几何条件；不能反推“没有几何”。</li></ul></div></div>
        <div class="wide-table"><table><thead><tr><th>问题</th><th>公开证据</th><th>等级</th><th>严谨结论</th></tr></thead><tbody>
        <tr><td>FSD v15中控是新的生成式可视化？</td><td>@Tesla 11-21；v15.0.1发布说明；Musk/Ashok</td><td>A</td><td>官方明确声明；本报告未实车独立验证。</td></tr>
        <tr><td>端到端像素生成，不用游戏引擎3D拼接？</td><td>发布说明“generative visualization”；Ashok“pixels-in-pixels-out”；Musk“diffusion model”</td><td>A/B</td><td>官方口径一致；无独立逐像素取证。Musk称~1B扩散模型；具体形式/目标未公开。</td></tr>
        <tr><td>UVE特征与驾驶动作模型共享？</td><td>Musk原句+发布说明共享视觉编码器</td><td>A-</td><td>自述成立；Musk称同一UVE特征也接入产生动作的约3B encoder model。</td></tr>
        <tr><td>接受上一帧生成结果加噪→当前可视化？</td><td>Musk原句</td><td>A-</td><td>可称递归自条件式渲染；不能推出具体causal AR架构/next-token；这是设计灵感不是已验证配方。</td></tr>
        <tr><td>“conditional mean-flow”=MeanFlow论文？</td><td>仅形容词，无引用/公式/步数</td><td>C</td><td>不能写“用了Geng 2025/1-NFE”。本报告训练MeanFlow段落是独立文献，不是Tesla证据。</td></tr>
        <tr><td>1B是云端世界模型蒸馏版？</td><td>Musk “smaller version of that”；中文媒体加“蒸馏”</td><td>C</td><td>“smaller version”可引；“蒸馏版”是推断，方法未公开。</td></tr>
        <tr><td>8帧36fps、18Hz、4cycles、半个TRIP？</td><td>Musk原句；延迟/SRAM细节部分Electrek转引</td><td>A-/B</td><td>自述规格自洽（8/36=4/18≈0.222s），不是独立profiler；35%是未来可做，不是现存测量。</td></tr>
        </tbody></table></div>
        <h3>“开源复现”要拆成两种</h3>
        <div class="ts-kv">
          <div class="item"><small>A · DriveRender 自身</small><b>官方仓库可运行，但不是 Tesla 实现</b><span>XUjiayi777/DriveRender 12/18–19已发推理/几何/流式代码与权重；训练代码/完整数据构建未发；RealityView是学术demo的跟车/环绕模式，README自认未在RealityView数据上规模训练。代码Apache-2.0；权重未单独声明许可；数据受Waymo非商用条款。未检到第三方独立复现。</span></div>
          <div class="item"><small>B · “看起来像Tesla”的独立社区项目</small><b>显式3DGS+图像修复，不是UVE→1B扩散</b><span><a href="https://github.com/niconielsen32/open-reality-view" target="_blank" rel="noopener">open-reality-view</a>约242★：流式3DGS(Depth Anything V2+Difix/LiDAR)+修复，自报全流程约0.2fps、依赖LiDAR/3D框，README明确“This is not Tesla’s method”；非商用许可、自有RV-Fix权重未发布。mini-reality-view（3DGS+CausVid+LoRA，6 GPU约10新帧/s、相机到屏3.4s，研究集群）与open-revisualizer（离线3DGS+浏览器+Difix3D one-step，MIT代码/数据非商用）也不是车端。</span></div>
          <div class="item"><small>研究者能借什么</small><b>显式3DGS路线可作离线质量/交互参考；不证明Tesla怎么实现</b><span>它们说明“视觉相似”可由完全不同技术达到；性能0.2fps/10fps也不能外推Tesla车端。若我们的目标是几何可信实拍，官方DriveRender/V15路线仍比社区3DGS更接近可训练的端到端方案；但3DGS+修复适合合成数据/离线教师。</span></div>
          <div class="item"><small>其他解释的可信度</small><b>Ashok演讲/专利是背景，不是v15说明书</b><span>Ashok ICCV2025谈生成式高斯/Neural World Simulator；CVPR2026 WAD keynote谈foundation models/world simulator；Tesla专利WO2024073741A1优先权2022，是合成视点数据，不是1B生成器。中文媒体把“车队数据联合训练”“蒸馏版”“UVE缩写”全归官方，很多是C级推断。</span></div>
        </div>
        <div class="ts-callout"><b>给我们的研究定位：</b>Tesla 的描述是一个高度集成的系统工程：共享视觉编码、条件平均速度、上一帧加噪递归、小decoder片上、低bit硬件与算子协同，硬件/数据/驾驶闭环我们都不能复制。但可把它翻译成 DriveRender 可验证的假说：<b>共享重编码器一次算上下文、条件少步流、上一帧作为噪声起点、分块流式与轻量输出头</b>。这些恰好与本报告后面的Waypoint-2可分离、FlashRender自条件、像素解码头相互印证；但它们仍是启发，不是Tesla已公开可复现的recipe。</div>
      </div></section>''')
    # ============================ 09 ARCHITECTURE THESIS =========================
    p.append(r'''<section class="chapter night" id="architecture">
      <div class="paper-wrap">
        ''' + head("09", "MY RESEARCH VIEW / 从论文与现实反推", "若目标是 RealityView：不要再找第 23 个输出头，改“可训练的界面”与“计算放在哪里”", "以下是本报告作者的架构判断与假说，不是已实现模型；图中 HYPOTHESIS 均需用后续实验证伪。") + r'''
        ''' + fig("11-proposed-architecture", "图 11 · RealityView-aligned DriveRender 研究架构（假设图，不是已实现结果）", "保留V15几何锚定主干的可训练条件适应；近期用Q3两步微调+S1少步学生，中期加区间条件/自历史/几何步数适配，长期才做上下文编码器与噪声解码器分离、共享场景潜变量及可选ROI像素细化。") + r'''
        <div class="ts-callout teal"><b>总论点：</b>真正接近 Tesla 所描述的实时生成式渲染，不会由“把两步学生换成一步”单独实现。它至少是四个正交变量的联合设计：<b>学多少（训练目标/步数）、算什么（哪些上下文只算一次）、在哪算（latent vs pixel）、数据从哪来（真实相机/教师/自监督）</b>。Tesla声称把共享UVE特征一次编码、上一帧加噪自条件、~1B模型半TRIP分4cycles输出8帧块——这是系统级的计算重排，而不是单点损失奇技。DriveRender有差异化的强项：显式投影G/相机射线/覆盖mask比纯文本世界模型更有结构约束；把这一强项保留下来，才可能以较小数据接近真实感与相机一致性。</div>
        <div class="ts-route">
          <div class="stage"><small>P0 · 已有证据</small><b>小容量条件适配 Q3</b><span>V15原权重冻结底，最后4块rank8、1.26M参数；真实前摄3 seed MAE/LPIPS降约5%–6%，跟车视觉近基线。它是“继续训练V15”的第一个可信起点，不是最终架构。</span></div>
          <div class="stage"><small>P1 · 近期可做</small><b>全网络少步学生 S1 → Flow-Map-Lite</b><span>最后10块rank16、6.31M参数；固定[1,0] endpoint已达跟车MAE12.04 vs raw20.93。下一步只用V15已有的中间状态监督两个固定区间，验证多预算共用网络；仍叫lite，不冒名any-step。</span></div>
          <div class="stage"><small>P2 · 架构研究</small><b>步数条件 + 可分离上下文/解码</b><span>H/G/R的几何上下文只在每窗编码一次，Z去噪解码器在每步读取压缩上下文做跨注意。需重训交互层；复用预训练注意力初始化仍是研究，不是本周drop-in。</span></div>
          <div class="stage"><small>P3 · 最终像素输出</small><b>冻结主干 + ROI 像素细化/一步解码头</b><span>先确定性残差U-Net（1–8M）修车体边/小字/反射，再考虑条件一步像素flow；不训练整帧PixelDiT规模模型。DLSS式几何引导与历史复用做条件，不做结论等同。</span></div>
        </div>
        <h3>9.1 第一层：先把现有 V15 变成更强、更快的可训练条件模型</h3>
        <p><b>为什么不是全参数/新头：</b>本机12GB一次全参AdamW对1.49B模型不可行；Q1的失败说明小数据上大容量会把投影伪影写进生成。LoRA仅是受控容量旋钮：Q3用1.26M得到一致小胜，S1用6.31M得到大少步收益。因此下一阶段的默认架构仍是<b>完整Wan DiT + 显式四流条件</b>，先改训练目标、可训练层和状态课程，而不是先换主骨干。</p>
        <div class="ts-line"><div class="n">1</div><div><b>Q+：把“两步 V15 质量微调”扩大到可证伪范围。</b><p>扩训练路线/日期/夜间/多距离并用同真实目标相机GT；Q3参数很小，先复制到更多seed与832×480，把真实前摄MAE/LPIPS/边F1与跟车视觉同时作为gate。伪标签的跟车域不能证明超越V15；只能做domain preservation。若没有更多GT，不再加大rank或步数；Q1已说明后果。</p></div></div>
        <div class="ts-line"><div class="n">2</div><div><b>S1 → flow-map-lite：把“固定端点”扩展成“共享的少步区间映射”。</b><p>只需要给现有DiT时间调制增加一个<code>r</code>（目标区间起点/终点）条件：可学习向量加到time embedding或按1/4（FlashRender）混合两个时间嵌入；不必先改整个注意力。监督数据现成：V15两步的<code>z1→z5/6→z0</code>给出三个目标：<code>u*= (z1−z5/6)/(1−5/6)</code>，<code>u*=(z5/6−z0)/(5/6)</code>，以及S1的<code>u*=(z1−z0)/1</code>。共享一个轻量LoRA头先在固定两区间训练，看(1)一步公式是否不退化；(2)两段复合成两步骤是否至少接近V15/保持S1的教师一致；(3)区间条件是否能按难度在1/2步间切换。它是“两步离散映射的多区间数值拟合”，无JVP、不保证任意t；只有多区间/更多步都过gate，才准许说any-step研究。</p></div></div>
        <div class="ts-line"><div class="n">3</div><div><b>自历史只是第一课：混合 history 分布而不是只刷最新学生。</b><p>S2当前只做每20步全刷新，单条路线2 seed内部MSE仅降2.5%，还没独立成片。改成每批 mix teacher-forced历史/学生自生成历史/加噪扰动历史，训练一个显式history-conditioning输入；先测第二窗收益是否主要来自首窗质量差；若S1首窗是瓶颈，应把预算给首窗/数据，不要沉迷on-policy。官方Eq.10 DMD需要冻结双向教师+辅助去噪器，我们没有该条件，不能用S2冒名。</p></div></div>
        <h3>9.2 第二层：几何条件需要“分清步数”，不是把几何丢给隐空间</h3>
        <p>FlashRender的发现提醒：少步时相机控制可能随步数漂移；Wan V15的相机Plücker注入、RoPE与参考R是强条件，但S1一步学生在跟车上的失败既有车辆纹理变灰，也可能有相机/参考控制误差。先做<b>步数敏感性诊断</b>：同噪声种子分别跑教师2步、S1一步、Q3两步、不同参考数量，测量投影重投影误差/深度遮挡一致性/边缘F1/人物与车辆落点。若差异主要在相机，训练小容量<b>step-conditioned geometry adapter</b>：只在camera encoder/Plücker逐块投影/cross-attention的q/o/v加零初始化LoRA或缩放门控，输入当前时间对(r,t)，先warmup复现教师，再学一步；不要一开始解冻整个attention。若真实目标相机GT可用，可加入FlashRender式辅助目标：生成中间隐藏特征经小卷积头投影后，与冻结VGGT/DINO等目标视角特征余弦对齐（RETA-inspired），只训练期使用，推理不加模型。对合成跟车没有目标真值，这条只能先在前摄/有高位真值的数据上验证，不能声称可改善跟车。</p>
        <div class="ts-split"><div class="box teacher"><h4>可分离上下文/噪声解码器：值得研究，但不是drop-in</h4><p>把当前每步全序列的四流自注意力改写为：<b>Eθ(H,G,R,c)</b>重编码器每窗一次，输出压缩context K/V或<code>h_t</code>；<b>Dφ(Zσ,σ,h_t)</b>轻量去噪解码器每步只处理当前噪声目标块。若保留5潜帧Z作为一个联合块，decoder内部仍可保留时间联合，不改变17/20帧窗口节拍；改变的是H/G/R不再每层与Z双向反复计算。要重训大量交互层、重新分配30层宽度（如WP2 30层encoder+16层decoder），并验证投影几何的像素级约束没有在压缩中丢失。WP2的N=2/4 equal-depth约2.5×/4.2×是架构反事实，不是DriveRender已有实测；12GB本机也不适合从零预训练四流SCD。</p></div><div class="box student"><h4>为什么这条值得长期押注</h4><ul><li>V15现有瓶颈不止NFE：每窗17/20帧、history/geometry/reference都重算30层；即使S1把2步变1步，第一窗等待与VAE/前处理仍压实时。</li><li>H/G/R在一步内不随噪声更新，理论上适合“重编码一次”；SCD实证说明容量放一次编码器可大幅压缩每步成本。</li><li>Tesla自述的共享UVE特征分叉、微解码器SRAM与分块输出，方向相同：编码一次，反复轻量用。但那是产品自述，不是可复制算法细节。</li><li>我们的数据/规模只足以做研究原型：先阶段计时、在现有attention中缓存不改变结构的text KV/固定嵌入；任何跨步缓存H/G/R K/V在双向训练原模型上都改变因果依赖，不能“零训练加速”。</li></ul></div></div>
        <h3>9.3 第三层：把像素预算只花在“高频最值钱的地方”</h3>
        <p>PixelDiT/PiD/Video-PiD给出的方向不是重训整帧像素扩散，而是<b>生成式解码头</b>。对DriveRender，最可执行的是冻结latent主干与VAE decoder，先加1–8M参数几何引导ROI残差U-Net（确定性、NFE=1、末层零初始化、初始等同恒等），只修车体轮廓带、道路标线、小字、高光/反射和VAE网格/彩边；输入投影warp/valid/motion/depth/遮挡/相机rays/历史。若它能在真实前摄上显著改善边缘而不制造纹理幻觉、延迟可接受，再接条件一步像素flow（PiD sigma-aware gate、Video-PiD有界流式、Transformer+conv）升级为生成式解码头。整帧全像素扩散只做离线上限探针。</p>
        <div class="ts-callout" style="border-color:#b6ee8c"><b style="color:#d7ffd0">模型架构改造的四句总结：</b>①<b>保留并继续训练V15的四流条件几何主干</b>（Q3小胜证明它还有可训空间，别推倒重来）；②<b>把固定两步学生改造成少步区间条件学生</b>（S1→flow-map-lite，先固定区间、不要假any-step）；③<b>把不随噪声变化的上下文从每步重算中移出去</b>（可分离编码器是长期架构赌注，不是本周改配置）；④<b>把像素空间留作末端高频细化/一步解码头</b>（DiP式小头优先，整帧像素扩散不做本机第一招）。这四条分别对应“质量、速度、系统、细节”，合起来才是向 RealityView 靠拢的路线。</div>
        <div class="ts-callout rose"><b>明确不做的几件事：</b>不在本机复刻 MeanFlow JVP/iMF ImageNet 训练；不在56窗上直接做 AnyFlow2 DTR/128基曲率头/DMD/fake score；不把GenOne当可用代码；不把Waypoint-2的75FPS/4.2×当DriveRender可继承收益；不把DLSS当扩散模型的实时性证据；不把Tesla的Musk帖当作DriveRender官方技术来源。</div>
      </div></section>''')
    # ============================ 10 ROADMAP =========================
    p.append(r'''<section class="chapter alt" id="roadmap">
      <div class="paper-wrap">
        ''' + head("10", "ROADMAP / 可证伪的训练与研究议程", "先做便宜且能证伪的，再花大算力改架构", "下面按证据强度排序。没有经过独立成片、跨路线与多 seed 的 gate，不切换默认。") + r'''
        ''' + fig("12-roadmap-dlss", "图 12 · 从 DLSS 的方法论启发到 DriveRender 的分阶段路线与门槛", "左侧只借用DLSS的确定性、几何/运动条件、局部控制与时间复用原则；右侧是Q3→S1→S2→多区间→可分离/像素细化→因果在线，每步都有独立验证门槛。") + r'''
        <div class="wide-table"><table><thead><tr><th>假说</th><th>最小实验（本机可做）</th><th>证伪/通过标准</th><th>优先级</th></tr></thead><tbody>
        <tr><td><b>H1 Q3 可复制</b></td><td>Q3配方在更多seed、832×480、多日期/夜间前摄；评估外部真实相机；跟车回归抽检。</td><td>三seed方向不一致、原生分辨率退化、或跟车视觉出现Q1类伪影→否定，不扩到更多路线。</td><td>P0</td></tr>
        <tr><td><b>H2 flow-map-lite值当</b></td><td>在S1 LoRA上加轻量r条件，监督z1→z5/6与z5/6→z0；比较1步锚点、2步复合、V15两步。成本同S1量级。</td><td>1步不退化且2步复合恢复V15大部分质量才算有信号；任一失败只保留S1/停止，不叫MeanFlow。</td><td>P0–P1</td></tr>
        <tr><td><b>H3 自历史真正收益</b></td><td>先补齐S2步40成片；再对比teacher-forced vs student-history vs混合历史，同首窗输出隔离变量。</td><td>第二窗独立MAE/人工仅微降且首窗/总质量退化→把预算回数据/首窗；不继续刷新步数。</td><td>P1</td></tr>
        <tr><td><b>H4 几何步数敏感可修</b></td><td>测V15/S1/Q3的重投影/边缘/车辆落点；只训camera/RoPE/参考适配器输入(r,t)；真实前摄可试RETA式辅助特征对齐。</td><td>无独立相机误差测量或只改善前摄均不宣称驾驶几何更可靠；统一几何下仍不如baseline则弃。</td><td>P1</td></tr>
        <tr><td><b>H5 小像素头值得</b></td><td>冻结V15/Q3/S1+VAE decoder，训练1–8M几何引导ROI残差U-Net；先320×192真实前摄，加车体/边/小字区评估；上线前测时延/显存。</td><td>车体轮廓带/文字OCR/边缘无显著改善或时延>预算→停止；若“更锐”但PSNR/OCR降，不采用。</td><td>P1（并行）</td></tr>
        <tr><td><b>H6 可分离上下文</b></td><td>阶段计时拆H/G/R vs Z；研究E(H,G,R)一次、D(Z5,σ,h)每步的小型原型；需重训，先用离线教师蒸馏/多周。</td><td>非同算力实测至少1.3×加速且V15两步质量/几何一致无显著退化才继续；仅理论FLOPs不算通过。</td><td>P2（长期）</td></tr>
        <tr><td><b>H7 多视角共享潜变量</b></td><td>先借用GenOne思想做离线多视角数据/一致性教师，不先替换follow主干；探索共享Z+rays with geometry。</td><td>固定rig/未来框限制未解，无法泛到任意orbit/长时→只作研究，不进产品。</td><td>P3</td></tr></tbody></table></div>
        <h3>可执行的 6 周研究冲刺（建议，不代表已承诺）</h3>
        <div class="ts-agenda">
          <li><b>第0–3天：</b>把 Q3/Q4/Q5 与 S1 的评估整理成可复算表；尝试补 S2 成片，释放内存/降采样固定评估。用阶段计时测 V15两步/S1一步中：VAE编码、参考编码、DiT首次/第二次、VAE解码、解码前处理各占多少（A1提示官方子集在compact几乎不提速，要本地真实分布）。</li>
          <li><b>第1–2周：</b>实现 flow-map-lite interval embedding，从 S1 初始化，不引入新大模型；固定2区间监督与S1 anchor；同门控对比1步/2步复合/V15，检查Q1式视觉退化。若显存不够，用已有分块/梯度检查点，先last10不改。</li>
          <li><b>并行第1–3周：</b>实现 ROI 像素残差U-Net（冻结全部大模型）原型，训练在真实前摄，以Q3/S1输出为latent输入；评估车辆边界带、道路标线、文字区、高光/反射、时序warp；同时做普通VAE重建上界和仅调解码器基线。先不要用扩散损失，做出确定性基线。</li>
          <li><b>第2–4周：</b>数据工程：尽可能增加真实目标相机路线/高位真值；若无，明确所有跟车结果只能教师一致、不作为真实质量证明。扩Q3到多路线；评价“伪标签域过拟合”。</li>
          <li><b>第4–6周：</b>若H2/H5有信号，才考虑小条件一步像素头（PiD/Video-PiD思想缩小版），或与外部算力合作做SCD四流预训练/GenOne式多视角。没有信号就写负结果，不堆模块。</li>
        </div>
        <h3>怎样算“朝 RealityView 接近了”</h3>
        <p>不能只看一个 FID/VBench 或“一步成功”。建议固定三层验收：<b>①视觉质量层</b>：真实前摄全指标、跟车合成/实拍真值（若有）车辆结构、文字/标识保真、24–37帧逐帧与跨窗人工抽检；<b>②几何/时序层</b>：源相机→目标相机重投影误差、遮挡/动态车辆一致性、跨窗漂移/闪动、成功/失败率；<b>③系统层</b>：单张RTX3060 12GB上按采集→准备→编码→去噪→解码→显示分段测量首帧/续窗/稳态，记录峰值显存、冷启动、batch、是否用 future refs。缺任一层，不叫“达到V15质量”或“实时”。</p>
        <div class="ts-callout teal"><b>最后一句研究观点：</b>这个方向最缺的不是更多数学名词，而是<b>把小数据可训的容量、真实相机目标、显式几何、少步轨迹与末端像素细节对齐到同一套可证伪的账面</b>。Q3/S1告诉我们现有V15确有可训练余量；FlashRender/AnyFlow2告诉我们轨迹监督与分布监督最终必须配套；Waypoint-2/Tesla的公开自述指向真正大的杠杆是把“编码一次”的重活拿出去，以及上一帧作为可微/加噪的初始化；PixelDiT/PiD/DiP告诉我们像素空间值得押在高频末端而不是整帧蛮力。下一阶段最合理的主线，是先把 Q3 + S1/flow-map-lite 做扎实，再用可分离编码器/ROI像素头作为架构升级的候选——而不是在冻结主干上继续叠输出头。</div>
      </div></section>''')
    # ============================ 11 SOURCES =========================
    p.append(r'''<section class="chapter" id="sources">
      <div class="paper-wrap">
        ''' + head("11", "SOURCE LIBRARY / 论文、笔记与复现入口", "下载到本地的论文、逐页笔记与证据等级", "全部 PDF 位于 <a href='../papers/training-special/'>papers/training-special</a>；纯文本抽取不替代原文。笔记文件位于 <a href='../docs/training-special/notes/'>docs/training-special/notes</a>。") + r'''
        <div class="source-index">
          <a class="source-card" href="../docs/training-special/Q-S-training-log.md"><b>Q/S 实跑记录</b><small>Q1–Q5、S1、S2部分；每项配置/指标/gate/失败。</small><span>docs/training-special/Q-S-training-log.md</span></a>
          <a class="source-card" href="../docs/training-special/notes/flow-family.md"><b>MeanFlow → AnyFlow 2.0 精读</b><small>4篇论文；方程、训练配置、表值、边界与本地建议。</small><span>docs/training-special/notes/flow-family.md</span></a>
          <a class="source-card" href="../docs/training-special/notes/render-world.md"><b>FlashRender / Waypoint-2 / GenOne</b><small>三篇全文精读；架构、表值、发布/复现状态。</small><span>docs/training-special/notes/render-world.md</span></a>
          <a class="source-card" href="../docs/training-special/notes/pixelwise.md"><b>Pixel-wise diffusion 专题</b><small>PixelDiT + PixelFlow/pMF/DiP/PiD/Video-PiD；DLSS核查；本地混合路线。</small><span>docs/training-special/notes/pixelwise.md</span></a>
          <a class="source-card" href="../docs/training-special/notes/ecosystem.md"><b>Tesla Reality View 与开源生态证据档</b><small>一级帖文/BI/CCI分级；DriveRender不是Tesla；社区复现与许可证。</small><span>docs/training-special/notes/ecosystem.md</span></a>
          <a class="source-card" href="../docs/training-special/notes/flow-family.json"><b>机器可读笔记 ×4</b><small>flow-family.json / render-world.json / pixelwise.json / ecosystem.json。</small><span>docs/training-special/notes/*.json</span></a>
        </div>
        <h3>相关论文（本地13 PDF + 项目根DriveRender论文；下表含DriveRender共14行）</h3>
        <div class="wide-table"><table><thead><tr><th>论文</th><th>arXiv / 版本</th><th>机构（首页）</th><th>一行主题</th></tr></thead><tbody>
        <tr><td>DriveRender</td><td>2611.40556v3</td><td>HKUST + DeepRoute</td><td>Geometry-grounded few-step autoregressive generative rendering；我们的起点/官方参考（非Tesla）</td></tr>
        <tr><td>Mean Flows for One-step Generative Modeling</td><td>2505.13447v1</td><td>CMU + MIT</td><td>平均速度、MeanFlow恒等式、JVP；1NFE FID3.43</td></tr>
        <tr><td>Improved Mean Flows: On the Challenges of Fastforward Generative Models</td><td>2512.02012v2 / CVPR2026</td><td>CMU+MIT+Adobe+THU</td><td>v-loss重参数化、flexible CFG、in-context conditioning；1NFE FID1.72</td></tr>
        <tr><td>AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation</td><td>2605.13724v1</td><td>NVIDIA + NUS Show Lab + MIT</td><td>任意区间flow map、中心差分、backward simulation+DMD；1.3B/14B视频</td></tr>
        <tr><td>AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression</td><td>2612.05524v1</td><td>NVIDIA</td><td>连续曲率头+DTR、同on-policy状态VR+DM、参数化fake score；5.6B–33B</td></tr>
        <tr><td>FlashRender: Few-Step Generative Rendering via Camera-Controlled Video MeanFlow</td><td>2609.03563 preprint / ICLR2027 official README</td><td>EverEx + Yonsei + Korea</td><td>隐式相机retake；RETA→MeanFlow→4步on-policy DMD/GAN</td></tr>
        <tr><td>Waypoint-2: A Separable Causal Video World Model for Real-Time Streaming on Consumer Devices</td><td>2612.08135v1</td><td>Overworld</td><td>SCD分离上下文编码器与当前帧解码器；720p75FPS RTX5090；无官方代码/权重</td></tr>
        <tr><td>GenOne: Generate Once, Render Multiple Views for Multi-Camera Driving Video Generation</td><td>2611.41524v1</td><td>HKUST + DeepRoute.AI + Tsinghua</td><td>共享场景token Z；全片未来3D框；Q-Former+条件flow；代码未发</td></tr>
        <tr><td>PixelDiT: Pixel Diffusion Transformers for Image Generation</td><td>2511.20645v2</td><td>NVIDIA + Rochester</td><td>双级patch+pixel DiT，逐像素AdaLN，token compaction；无VAE，图像25–100步</td></tr>
        <tr><td>PixelFlow: Pixel-Space Generative Models with Flow</td><td>2504.07963v1</td><td>HKU + Adobe</td><td>同权重跨分辨率像素flow级联；FID1.98</td></tr>
        <tr><td>One-step Latent-free Image Generation with Pixel Mean Flows</td><td>2601.22158v3</td><td>MIT + CMU</td><td>pMF从零一步无latent像素生成；1NFE FID2.22@256</td></tr>
        <tr><td>DiP: Taming Diffusion Models in Pixel Space</td><td>2511.18822v3 / CVPR2026</td><td>NJU + Tencent Youtu + NUS</td><td>+0.3%参数(~2M)局部卷积Patch Detailer；FID1.79</td></tr>
        <tr><td>PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion</td><td>2605.23902v1</td><td>NVIDIA</td><td>latent条件像素扩散/上采样；DMD2→4步；2K 5090约980ms/13GB</td></tr>
        <tr><td>Video-PiD: One-Step High Resolution Streaming Pixel Diffusion Renderer for Video World Models</td><td>2612.01206v1</td><td>USTC+阿里+上交+浙大</td><td>latent条件流式一步像素渲染；H800 2K后端12.1–12.4s/200帧</td></tr>
        </tbody></table></div>
        <p class="table-note">表中13份PDF不含重复的DriveRender paper（已在项目根paper.pdf）。Waypoint-2/GenOne/FlashRender的状态是2026-12-20快照，仓库会变化。论文均为预印本/作者稿，未经我们独立复现；表格引用页码/公式入口见各精读笔记。</p>
        <h3>外部来源（按证据等级）</h3>
        <div class="ts-sourcebox"><b>A 一级 / 官方自述：</b>
        <a href="https://x.com/elonmusk/status/2124458557525397780" target="_blank" rel="noopener">Musk 2026-11-22 长帖</a>（全文镜像本地）·
        <a href="https://x.com/aelluswamy/status/2124315882021433716" target="_blank" rel="noopener">Ashok Elluswamy “pixels-in-pixels-out”</a> ·
        <a href="https://x.com/Tesla/status/2124222447855743019" target="_blank" rel="noopener">@Tesla v15 rollout 2026-11-21</a> ·
        Tesla FSD v15.0.1 发布说明（经fsddb镜像保存）·
        <a href="https://github.com/XUjiayi777/DriveRender" target="_blank" rel="noopener">DriveRender官方仓库</a> / <a href="https://github.com/XUjiayi777/DriveRender/issues/1" target="_blank" rel="noopener">Issue #1</a> ·
        <a href="https://github.com/NVlabs/AnyFlow" target="_blank" rel="noopener">NVlabs/AnyFlow (1.0+2.0)</a> ·
        <a href="https://github.com/byeongjun-park/FlashRender" target="_blank" rel="noopener">FlashRender官方代码</a> ·
        <a href="https://github.com/NVlabs/PixelDiT" target="_blank" rel="noopener">NVlabs/PixelDiT</a> ·
        <a href="https://github.com/Gsunshine/meanflow" target="_blank" rel="noopener">MeanFlow官方</a> ·
        <a href="https://github.com/Lyy-iiis/imeanflow" target="_blank" rel="noopener">iMF官方</a> ·
        <a href="https://github.com/ShoufaChen/PixelFlow" target="_blank" rel="noopener">PixelFlow官方</a> ·
        <a href="https://github.com/NJU-PCALab/DiP" target="_blank" rel="noopener">DiP官方</a> ·
        <a href="https://research.nvidia.com/labs/sil/projects/pid/" target="_blank" rel="noopener">PiD项目页</a> ·
        <a href="https://www.nvidia.com/en-us/geforce/news/dlss5-breakthrough-in-visual-fidelity-for-games/" target="_blank" rel="noopener">DLSS5发布2026-03-16</a> ·
        <a href="https://www.nvidia.com/en-us/geforce/news/dlss-5-3d-guided-neural-rendering/" target="_blank" rel="noopener">DLSS5上线2026-09-01</a>。<br><br>
        <b>B 二级 / 具名独立分析：</b>Ran Cheng, “No Game Engine: Taking Apart Tesla’s Reality View” ·
        <a href="https://www.bbc.com/news/articles/cdxg15eyv5ko" target="_blank" rel="noopener">BBC DLSS5从业者反馈</a> ·
        Electrek/Tesslarati等具名报道 ·
        <a href="https://niconielsen32.github.io/open-reality-view/" target="_blank" rel="noopener">open-reality-view（独立，非Tesla方法）</a>。
        <br><br><b>C 不能当官方事实：</b>钛媒体/HiEV“UVE用了车队数据联合训练”“1B是云端世界模型蒸馏版”等无一手出处增补；“Tesla先叫Augmented Reality 25分钟后改名”未核实；把Musk的“conditional mean-flow”直接等同 Geng et al. MeanFlow 并推断1-NFE/步数。</div>
        <div class="ts-callout"><b>关于用户提到的 “MeaFlow”：</b>我们用 arXiv/公开网页检索没有找到在扩散/生成模型领域名为 <i>MeaFlow</i> 的公开论文（同名多为无关公司/神经科学项目）。最可能是指 <b>MeanFlow</b>（Geng et al., 2505.13447）或其后续 iMF；本报告完整精读了 MeanFlow→iMF→AnyFlow→AnyFlow2 族。若你指的是另一篇 MeaFlow，请给出链接，我们会补充而不是硬把同名内容当成它。</div>
        <p class="ts-small">本报告所有本地论文PDF、精读笔记、证据快照链接均为可离线打开的相对路径；外部链接仅作可核来源，联网状态会变化。报告生成器 <code>reports/src/training_special_build.py</code>，动态图版12张 <code>reports/training_special/svg/</code>；与既有 <a href="13-paper-code.html">论文×官方代码精读</a> 和 <a href="12-atlas.html">V1–V21 atlas</a> 配套。</p>
      </div></section>''')
    return "\n".join(p)


def main():
    css = (SRC / "paper_code.css").read_text(encoding="utf-8") + "\n" + (SRC / "training_special_theme.css").read_text(encoding="utf-8")
    js = (SRC / "paper_code.js").read_text(encoding="utf-8")
    nav = "".join(f'<a href="#{k}">{v}</a>' for k, v in NAV)
    body = build_body()
    doc = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriveRender 训练特辑 · 从两步教师到实时神经渲染</title><style>{css}</style></head><body id="top">
<div id="paper-progress"></div><a class="paper-skip" href="#verdict">跳到正文</a>
<header class="paper-site-header"><div class="inner"><a class="paper-brand" href="#top"><span class="mark"><span class="p">TR</span><span class="c">SP</span></span><span>DRIVERENDER TRAINING<small>FIELD GUIDE · RESEARCH SPECIAL</small></span></a><nav class="paper-nav">{nav}</nav></div></header>
{body}
<footer class="paper-footer"><div class="paper-wrap inner"><div><b>DriveRender Training Special · 2026-12-20</b><br>一手论文 + 本地实跑 + 明确分级的外部报道；假设均标为 HYPOTHESIS。</div><div>主报告配套：<a href="13-paper-code.html">论文×官方代码精读</a> · <a href="../docs/training-special/Q-S-training-log.md">训练记录</a> · <a href="#top">回到顶部 ↑</a></div></div></footer>
<a class="paper-top" href="#top" aria-label="回到顶部">↑</a><script>{js}</script></body></html>'''
    OUT.write_text(doc, encoding="utf-8")
    print("wrote", OUT, len(doc), "bytes; diagrams found", len(list(SVG.glob("*.svg"))))


if __name__ == "__main__":
    main()
