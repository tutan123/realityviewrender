# DriveRender 训练特辑 · 15 张动态 SVG 图版

本目录是《DriveRender 训练特辑》的配图：**15 张全新、自包含的动态 SVG**，全部 1280 宽、高度 920–960，由 [`reports/src/training_diagrams_15.py`](../../src/training_diagrams_15.py) 仅用 Python 标准库确定性生成。图面是暖象牙纸底 + 深墨海军蓝、信号钴蓝、琥珀橙、酸性绿与玫红风险色；既是技术图谱，也是证据台账。

合计：**15 张**，**390,783 字节**，**1183 个 `<text>` 元素**，**58 个 SMIL `<animate>` / `<animateMotion>` 元素**。文件哈希（SHA-256 前 12 位）见下表。

## 15 图总览

| 图 | 标题 | 高 | 字节 | text | SMIL | SHA-256 |
|---|---|---:|---:|---:|---:|---|
| 01 / 15 | [训练特辑的阅读地图：从论文证据到可购买的训练动作](01-evidence-map.svg) | 930 | 25,189 | 62 | 7 | `39bd24a9da8c` |
| 02 / 15 | [MeanFlow/iMF：一步不是把两步硬焊在一起，而是直接学平均速度](02-meanflow-identity.svg) | 920 | 22,599 | 70 | 5 | `34374609d2c3` |
| 03 / 15 | [一步/少步谱系：监督对象决定你在复制哪条轨迹](03-distillation-tree.svg) | 940 | 27,645 | 91 | 3 | `bd5df6802001` |
| 04 / 15 | [AnyFlow 2.0 DTR：轨迹监督与分布监督必须落在同一个学生状态上](04-anyflow2-dtr.svg) | 960 | 24,826 | 71 | 5 | `9a3beaca4787` |
| 05 / 15 | [FlashRender：先修相机条件的步间一致性，再谈少步蒸馏](05-flashrender-triple.svg) | 940 | 24,706 | 69 | 4 | `783016b95720` |
| 06 / 15 | [Waypoint-2：重编码器每帧只跑一次，轻去噪器每步才跑](06-waypoint2-scd.svg) | 940 | 26,286 | 77 | 6 | `ac9e1897d6c6` |
| 07 / 15 | [GenOne：先生成一个共享场景，再渲染任意相机，生成成本不随相机数增长](07-genone.svg) | 940 | 27,764 | 84 | 3 | `92dc4c440f51` |
| 08 / 15 | [Tesla Reality View：一个值得追的架构方向，但先把“声称”和“实测”分开](08-tesla-reality-claims.svg) | 950 | 25,948 | 70 | 4 | `d329bd5ad5ee` |
| 09 / 15 | [Pixel-space diffusion 入门：不是“每个像素各自扩散”，而是直接在像素上联合去噪](09-pixel-vs-latent.svg) | 940 | 26,261 | 66 | 3 | `ca0f0700c2ea` |
| 10 / 15 | [五条像素路线：大 patch 做全局，像素路径做高频，或直接把 latent 解码成像素](10-pixel-architectures.svg) | 960 | 31,267 | 93 | 3 | `b0c3e5e73ad1` |
| 11 / 15 | [Pixel Mean Flows：网络该输出“像图片的东西”，损失仍在速度空间算](11-pixel-manifold.svg) | 920 | 22,933 | 72 | 3 | `089ca7e7b4ef` |
| 12 / 15 | [DLSS 不是扩散模型：它偷走的是“像素级时空重建”的工程方法](12-dlss-not-diffusion.svg) | 940 | 23,406 | 59 | 3 | `a1b25efda1d9` |
| 13 / 15 | [从 V15/V21 到可训练架构：钱花在“重复算的条件”，不是第 23 个头](13-current-vs-target.svg) | 950 | 23,026 | 64 | 3 | `da104322a290` |
| 14 / 15 | [训练路线图：先证明可训练，再换架构](14-roadmap.svg) | 960 | 29,634 | 123 | 3 | `3cce666097ab` |
| 15 / 15 | [证据台账：哪些是论文事实，哪些是代码事实，哪些还只是方向](15-evidence-ledger.svg) | 950 | 29,293 | 112 | 3 | `936c0b1d15df` |

## 每张图的要点与来源

### 01 · 训练特辑的阅读地图：从论文证据到可购买的训练动作

- 文件：[`01-evidence-map.svg`](01-evidence-map.svg) · 高 930px · 核心：五条证据泳道 → Q/S/P/A 四类可购买动作；证据强度阶梯先行
- 事实/来源注：泳道对应 notes 的四份主题精读；V15/V21 参数与官方权重性质来自本地版本记录；13 篇 PDF 和 16 个仓库计数来自 docs/training 快照。
- 图内来源：docs/training/notes/{one_step,driving_world,pixel_diffusion,repos}.md · docs/training/papers/（13 PDF）· 本地 V15/V21 记录
- 证据等级：研究地图 · 本地证据快照 2026-12-20

### 02 · MeanFlow/iMF：一步不是把两步硬焊在一起，而是直接学平均速度

- 文件：[`02-meanflow-identity.svg`](02-meanflow-identity.svg) · 高 920px · 核心：v 是切线，u 是弦；恒等式 + stop-grad 把平均速度变成学习目标
- 事实/来源注：Eq.3–5、JVP 切向量、stop-grad 与 guidance 内化来自 MeanFlow p.3–6；1-NFE FID 3.43/1.72、676M/610M 与 JAX/TPU 来自两篇论文及 notes/one_step.md §1–2。
- 图内来源：MeanFlow p.3–5 Eq.3–11 · p.9 Table 2；iMF p.3–9 · Table 2；notes/one_step.md §1–2
- 证据等级：论文自报 · ImageNet-256 从零训练；非本地复现

### 03 · 一步/少步谱系：监督对象决定你在复制哪条轨迹

- 文件：[`03-distillation-tree.svg`](03-distillation-tree.svg) · 高 940px · 核心：按监督对象分叉：端点 / 平均速度 / 全轨迹 / 分布；不是越强越好
- 事实/来源注：各方法的监督信号、教师/额外网络关系与训练资源均对照 notes/one_step.md；DriveRender PSR Eq.9 与 DMD Eq.10 来自 paper.pdf App.B–C。
- 图内来源：notes/one_step.md §1–6 · MeanFlow/iMF/AnyFlow/AnyFlow2/FlashRender 本地 PDF · DriveRender paper.pdf App.B–C
- 证据等级：论文自报 + 官方 DriveRender 公式；资源/代码状态按 2026-12-20 审计

### 04 · AnyFlow 2.0 DTR：轨迹监督与分布监督必须落在同一个学生状态上

- 文件：[`04-anyflow2-dtr.svg`](04-anyflow2-dtr.svg) · 高 960px · 核心：同一 hθ、同一学生查询状态 → 轨迹回归 + 分布匹配
- 事实/来源注：连续曲率头、DTR 公式、fake-score 局部重加噪与 Table 1/3/7 数值来自 notes/one_step.md §4 及 AnyFlow 2.0 本地 PDF；训练时长来自官方 README 转记。
- 图内来源：AnyFlow 2.0 p.4–8 Eq.1–6 · Table 1/3/4 · p.14 Limitations；notes/one_step.md §4
- 证据等级：论文自报 · Wan 14B/FLUX；16×GB200，未本地复现

### 05 · FlashRender：先修相机条件的步间一致性，再谈少步蒸馏

- 文件：[`05-flashrender-triple.svg`](05-flashrender-triple.svg) · 高 940px · 核心：RETA 修条件端 → MeanFlow 微调 → 固定 4 步 DMD+GAN
- 事实/来源注：三阶段、Eq.8–14、采样时间对比与训练数据来自 FlashRender 本地 PDF 及 notes/one_step.md §5；RETA 推理边界见 App.A 与 §6。
- 图内来源：FlashRender p.4–8 Eq.8–14 · Table 1–2 · p.15–20 App.A/C；notes/one_step.md §5
- 证据等级：论文自报 · 8×RTX PRO 6000 ≈ 2 周；官方代码与 3 个 checkpoint 可查

### 06 · Waypoint-2：重编码器每帧只跑一次，轻去噪器每步才跑

- 文件：[`06-waypoint2-scd.svg`](06-waypoint2-scd.svg) · 高 940px · 核心：30 层重编码器每 latent 帧一次；16 层轻解码器每去噪步一次
- 事实/来源注：架构/参数量/四阶段/性能来自 Waypoint-2 本地 PDF；代码状态来自 2026-12-20 repos.md 审计（linked world_engine 是 Waypoint-1.5）。
- 图内来源：Waypoint-2 p.1–8 · arXiv 2612.08135v1；notes/driving_world.md §1；repos.md 审计
- 证据等级：论文自报 · 游戏/自我中心数据；无 Waypoint-2 代码/权重

### 07 · GenOne：先生成一个共享场景，再渲染任意相机，生成成本不随相机数增长

- 文件：[`07-genone.svg`](07-genone.svg) · 高 940px · 核心：一个共享场景 Z（25,515×48）→ 解码器按相机射线查询 N 视角
- 事实/来源注：token 数、采样/总时长、训练配置与边界来自 GenOne 本地 PDF 及 notes/driving_world.md §2；10.4× 是对未训练 per-view profile 的运行时对照。
- 图内来源：GenOne p.1–14 · arXiv 2611.41524v1；notes/driving_world.md §2；repos.md 审计
- 证据等级：论文自报 · 单 H20 计时；官方仓库仅 README

### 08 · Tesla Reality View：一个值得追的架构方向，但先把“声称”和“实测”分开

- 文件：[`08-tesla-reality-claims.svg`](08-tesla-reality-claims.svg) · 高 950px · 核心：声称 ≠ 实测：8/36=0.222 秒是算术；36fps 是显示节奏，不是生成频率
- 事实/来源注：Tesla 所有技术数字来自 Musk 帖文与 notes/driving_world.md §3；开源复刻指标/许可来自 §4；无独立复测。
- 图内来源：notes/driving_world.md §3–4 · Musk 2026-11-22 帖文与工程师帖文 · mini-reality-view / open-revisualizer 快照 2026-12-20
- 证据等级：厂商声称 + 开源工程参考；Tesla 无独立实测

### 09 · Pixel-space diffusion 入门：不是“每个像素各自扩散”，而是直接在像素上联合去噪

- 文件：[`09-pixel-vs-latent.svg`](09-pixel-vs-latent.svg) · 高 940px · 核心：像素空间 = 联合去噪；无独立 VAE ≠ 不压缩；x-pred 贴近图像流形
- 事实/来源注：两条管线、序列长度示意、预测目标差异来自 notes/pixel_diffusion.md §1.1–1.2 与 JiT/pMF 本地 PDF；数字为说明性设定并显式标注。
- 图内来源：notes/pixel_diffusion.md §1–3；JiT p.3–7 · PixelDiT p.3–5 · pMF p.3–5
- 证据等级：论文自报 + 机制说明；FID/步数口径不可直接横比

### 10 · 五条像素路线：大 patch 做全局，像素路径做高频，或直接把 latent 解码成像素

- 文件：[`10-pixel-architectures.svg`](10-pixel-architectures.svg) · 高 960px · 核心：五篇五种杠杆：共享权重、大 patch x-pred、双层 PixelDiT、轻量 Detailer、像素解码器
- 事实/来源注：五张卡的 FID、参数量、GFLOPs、采样/解码时延来自 notes/pixel_diffusion.md §2–5 及本地 PDF；均为静态图像证据。
- 图内来源：notes/pixel_diffusion.md §2–5；PixelFlow/JiT/PixelDiT/DiP/PiD 本地 PDF 与官方 README
- 证据等级：论文自报 · ImageNet-256 / 文生图/解码设置；全部为静态图像

### 11 · Pixel Mean Flows：网络该输出“像图片的东西”，损失仍在速度空间算

- 文件：[`11-pixel-manifold.svg`](11-pixel-manifold.svg) · 高 920px · 核心：预测空间 x（图像流形），损失空间 v（速度/JVP）；不是换一个输出头
- 事实/来源注：x→u→V 公式、FID 2.22/2.48、H/16 956M 与 JiT 对比来自 notes/pixel_diffusion.md §3.2/3.5 与两篇本地 PDF；训练配置为作者报告。
- 图内来源：Pixel Mean Flows p.1–8 · Table 2–7；JiT p.6–7；notes/pixel_diffusion.md §3.2/3.5
- 证据等级：论文自报 · ImageNet 类别条件；JAX/TPU 从零训练，非本地

### 12 · DLSS 不是扩散模型：它偷走的是“像素级时空重建”的工程方法

- 文件：[`12-dlss-not-diffusion.svg`](12-dlss-not-diffusion.svg) · 高 940px · 核心：DLSS = 前馈时空重建 + 帧插值；借 warp/累积/轻细节器，不借它的输入合同
- 事实/来源注：SR/RR 与 MFG 的输入合同、4×/2×/5×/6× 与 FP8 等数字来自 notes/pixel_diffusion.md §6 的 NVIDIA 官方快照；均标为厂商报告。
- 图内来源：notes/pixel_diffusion.md §6；NVIDIA DLSS 4 ADLR 报告/技术博客/SDK 指南快照（vendor）
- 证据等级：厂商技术报告 + 本地资料快照；未独立测速

### 13 · 从 V15/V21 到可训练架构：钱花在“重复算的条件”，不是第 23 个头

- 文件：[`13-current-vs-target.svg`](13-current-vs-target.svg) · 高 950px · 核心：别再加第 23 个头：把窗口级 H/G/R 条件算一次，让 Z 逐步进入轻解码器
- 事实/来源注：现状 token/头参数与 V15/V21 架构来自 DriveRender 与本地版本记录；目标架构/层-潜帧粗算为本文假设，明确不是 FLOPs 或端到端时延实测。
- 图内来源：DriveRender paper.pdf §3.3–3.4/App.B–C · 本地 V15/V21 记录；Waypoint-2 SCD；GenOne；notes/one_step.md §6
- 证据等级：现状数字来自官方/本地记录；目标架构是假设，未测得加速

### 14 · 训练路线图：先证明可训练，再换架构

- 文件：[`14-roadmap.svg`](14-roadmap.svg) · 高 960px · 核心：六道闸门：先量基线、再证可训练、再改架构；每道闸都先写停止线
- 事实/来源注：预算天数为团队建议而非论文或实测数据；所有验收指标均为需预先注册的研究门槛，V22 首步残差注入阴性教训来自本地报告。
- 图内来源：RTX 3060 12GB 本地约束 · V15/V21 记录 · 本地 training notes；gates 为研究计划（预算为建议，非论文数据）
- 证据等级：计划 / 门槛建议，不是已完成结果；数据许可先审

### 15 · 证据台账：哪些是论文事实，哪些是代码事实，哪些还只是方向

- 文件：[`15-evidence-ledger.svg`](15-evidence-ledger.svg) · 高 950px · 核心：论文事实、代码事实、厂商声称、本地实测分栏记账；来源可回查
- 事实/来源注：PDF 清单与仓库状态来自 docs/training 快照；哈希为 notes 目录 JSON/MD 的 SHA-256 前缀（生成时本地计算）；未调用外部 LLM API。
- 图内来源：docs/training/papers/（13 PDF）· docs/training/notes/（4 MD + 4 JSON + web/）· repos 审计 2026-12-20 · 本地 V15/V21
- 证据等级：台账快照 2026-12-20；未调用外部 LLM

## 视觉与动效系统

- **色板**：纸底 `#F2EBDD`、纸面 `#FFFDF5`、墨海军蓝 `#111C33`、信号钴蓝 `#204ED8`、琥珀橙 `#D96816`、酸性绿 `#B7E34A`（深字用 `#3E5C14`）、玫红 `#C33D61`。钴蓝 = 机制/主路线，琥珀 = 训练/成本/提醒，酸绿 = 可迁移/已核查/本地，玫红 = 声称/风险/停止线，墨蓝 = 论文事实与深面板。
- **字体**：`Microsoft YaHei` / `Noto Sans SC` 为主，公式/代码用 `Consolas`；全部系统字体，无外链字体。标题 30px 上下（过长自动收紧到 25.5px 以上），副题 12.5px，正文 10.6–12px，最小字号 10.5px，由生成器/校验器强制。
- **每张固定 chrome**：`DRIVERENDER TRAINING ATLAS · 图 NN · 15` 顶眉；中文标题与副题；右侧大图版号；四色信号短线；左侧色条刻度；底部来源/证据脚注。内容组件各图不同（泳道、轨迹图、家族树、基函数图、三阶段台、编码器/解码器流水、对比表、路线图、台账）。
- **动效**：每张有 CSS `@keyframes dr-drift` 虚线流动叠加与 SMIL `<animateMotion>` 光点、`<animate>` 呼吸点；所有动画元素有 `.flow` / `.sm-motion` 类。`@media (prefers-reduced-motion: reduce)` 停用 CSS 动画并隐藏动画叠加层，静态路径与正文仍完整。
## 来源、证据与台账

- 本地事实源：`docs/training/notes/` 的 `one_step.md/json`、`driving_world.md/json`、`pixel_diffusion.md/json`、`repos.md/json`（研究快照 2026-12-20），以及 `docs/training/papers/` 的 13 篇 PDF。
- DLSS 厂商资料：`docs/training/notes/web/` 的 6 个官方 HTML 快照与 2 份 SDK PDF；均按“厂商报告、未独立测速”记账，不计入 13 篇 arXiv 论文，也不把 DLSS 当扩散。
- Tesla Reality View：只有 2026-11-22 Musk 帖文、工程师 Ashok 帖文与发布说明；无同行评审、代码、权重、独立测量。图 08 把“8/36=4/18=0.222 秒”明确标成算术而不是实测延迟，把 36fps 标成显示节奏（4.5 块/秒），把“层间注入省 ~35%”标成提议。
- 开源复刻：`mini-reality-view`（无仓库 LICENSE、权重未打包）与 `open-revisualizer`（代码 MIT、demo 数据 CC BY-NC-SA、Difix3D+/gen 非商用）仅作工程参考，不作为 Tesla 复现证据。
- 本地 V15/V21：V15 是官方 1.3B 两步权重、不训练；V20 单头 98,304 参数，V21 三头 294,912 参数 ≈ 0.02% × 1.493B，冻结主干；图 13 的 900→620 层-潜帧粗算被明确标注为假设性示意，不是 FLOPs 或时延实测。

## 生成与校验

```powershell
cd F:\AgenticRobot\DriveRender
python -X utf8 reports/src/training_diagrams_15.py           # 生成 15 张 SVG + README
python -X utf8 reports/src/training_diagrams_15.py --check   # 只读校验 XML / 动画 / 外链 / 字号
python -X utf8 reports/src/training_diagrams_15.py --list    # 列出 15 张图
```

- `--check` 逐张 XML 解析，检查 `viewBox=0 0 1280 H`、`role=img`、`lang=zh-CN`、非空 `<title>`/`<desc>`、固定 kicker、`<animate>` 与 `<animateMotion>`、`@keyframes`、`prefers-reduced-motion`、id 唯一、字号 ≥ 10.5px、无 `script/image/foreignObject/href/@import/http` 外链；同时检查 15 个文件与 README 存在。
- **布局审计**：`Plate.text()` 保守测宽并按宽度折行；`box=` 约束每个卡片/表格单元；`Plate.audit()` 检查两两文字包围盒重叠（>1.5px）、字号与画布越界；任一问题令生成失败而不是悄悄裁掉。
- **Chrome 目检**：用本机 Chrome headless（`--headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1280,H`）逐张截图到临时目录 `%TEMP%\drive_training_atlas_qa\`，重读 01、04、05、06、08、10、12、13、14、15，并生成 5×3 contact sheet；截图不随仓库交付。
- **事实边界**：本报告图版只转录/组织论文与本地 notes 中已核对的数字；所有 FID/VBench/FLOPs/时延均标明口径与“论文自报 / 厂商 / 本地”性质；未调用外部 LLM，未在本地复跑论文代码，未声称训练复现。
