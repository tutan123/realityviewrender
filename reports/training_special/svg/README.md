# DriveRender 训练特辑 · 12 张动态 SVG 图版（训练实验室记录本）

这是《DriveRender 训练特辑》的配图：**12 张全新的、自包含的动态 SVG**，均为 1280 宽（高 900 / 920 / 940 三档），由 [`reports/src/training_special_diagrams.py`](../../src/training_special_diagrams.py) 用 Python 标准库生成。

视觉身份是**暖象牙实验记录本 / training lab notebook**：暖纸底 + 淡图格纸、左侧活页孔与双线页边、顶部黄绿胶带题签、右侧深海军蓝 LAB 票根；**electric teal / lime = 可训练路径与实跑**，**orange = 几何条件与教师**，**rose = 风险 / 阴性 / 反例**，深海军蓝是英雄面板与公式窗，蓝色只作论文证据。与旧 `reports/svg/`（暖绿全脉络）和 `reports/paper_code/svg/`（象牙纸+蓝图）是相互独立的视觉系统；不复用旧 SVG。

## 图版索引

| 图 | 标题 | 高 | 字节 | text 元素 | 动画元素 | 核心问题 |
|---|---|---:|---:|---:|---:|---|
| LAB 01 | [从 V15 两步教师出发的三条训练轴：质量 Q、步数 S、系统前沿](01-training-map.svg) | 900 | 22,966 | 80 | 3 | 从 V15 两步教师出发：质量 Q、步数 S、系统/架构前沿；实跑 vs 待验证；默认未切换 |
| LAB 02 | [速度–质量证据地图：没有一步学生达到 V15 两步教师的质量](02-speed-quality-frontier.svg) | 900 | 24,774 | 86 | 5 | V15 教师为定义上界；raw→V21→S1 的教师一致性坐标；Q3 用真实前摄另一把尺；V22 阴性 |
| LAB 03 | [少步蒸馏方法谱系：从点监督到轨迹、再到分布监督](03-few-step-taxonomy.svg) | 920 | 29,938 | 139 | 3 | 一致性蒸馏 / DMD / 端点回归 S1 / MeanFlow+iMF / AnyFlow+DTR / FlashRender；监督对象、on-policy、教师、any-step、本机可用性 |
| LAB 04 | [MeanFlow 与 AnyFlow：从平均速度恒等式到任意步 flow-map](04-meanflow-anyflow.svg) | 920 | 23,151 | 74 | 3 | MeanFlow 平均速度恒等式 + JVP；AnyFlow 任意区间 transition、组合、on-policy backward simulation |
| LAB 05 | [AnyFlow 2.0：用连续轨迹把轨迹监督与分布监督对齐到同一状态](05-anyflow2-dtr.svg) | 920 | 27,371 | 110 | 3 | 单阶段 DTR：连续曲率头、同一 on-policy 状态上轨迹+分布监督、parameterized fake score、diversity 与规模边界 |
| LAB 06 | [FlashRender：相机受控 retake 的三阶段少步训练，以及 RETA 的训练期对齐](06-flashrender.svg) | 920 | 30,936 | 135 | 3 | 相机控制视频 retake：S1 CFM+RETA → S2 MeanFlow → S3 on-policy flow-map；4-NFE B200 12 s；与 DriveRender 显式几何对比 |
| LAB 07 | [Waypoint-2：可分离因果扩散，把“上下文”只算一次、把“去噪”留给小 decoder](07-waypoint2-scd.svg) | 920 | 26,551 | 99 | 3 | Separable Causal Diffusion：慢上下文 encoder 每帧一次 + 轻量 decoder 每步当前帧；1.49B · 720p · RTX5090 74.62 FPS 含解码 |
| LAB 08 | [GenOne：生成一次、渲染多视角——把多相机生成的代价挪到场景解码](08-genone.svg) | 920 | 26,320 | 100 | 3 | 一个共享场景 latent → N 视角；GenOne 25,515 tokens / 2:49 sampling（1×H20）；Cosmos 8×H20；多相机驾驶证据与 RealityView 假设 |
| LAB 09 | [PixelDiT：不用 VAE 的像素扩散，靠“patch 语义 + pixel 纹理”两条路径分工](09-pixeldit.svg) | 920 | 27,015 | 101 | 3 | latent vs pixel diffusion；PixelDiT patch-level DiT + pixel-level PiT、pixel-wise AdaLN、token compaction、无 VAE；FID 1.61/1.81；token 账 |
| LAB 10 | [像素空间路线图：三篇已读论文、三个定义，以及我们的 a / b / c 候选](10-pixel-landscape.svg) | 920 | 26,244 | 105 | 3 | PixelDiT / PixelFlow / PixelMeanFlow 对照；direct pixel diffusion、pixel-level refiner、per-pixel output-space 定义；我们三条候选 a/b/c |
| LAB 11 | [提议的 RealityView-aligned DriveRender：慢上下文 + 快去噪 + 可选像素 refiner](11-proposed-architecture.svg) | 940 | 25,865 | 85 | 3 | HYPOTHESIS only：V15 几何条件 backbone + 慢上下文 encoder（H+G+R 每窗一次）+ 快 decoder（每步 Z）+ 显式 G/R adapter + 可选 Wan-decode 后 pixel refiner；分阶段多目标与 gates |
| LAB 12 | [路线图：从 Q3 与 S1 的实跑，到受 DLSS 启发的像素级未来——默认仍不切换](12-roadmap-dlss.svg) | 940 | 26,118 | 90 | 3 | DLSS 式像素网络+几何缓冲+时域复用只作概念类比；六阶段 roadmap：Q3→S1→S2→轨迹/可分离→bounded refiner→causal online；默认不切 |

合计：**12 张**，**317,249 字节**，**1204 个 `<text>` 元素**，**38 个 `<animate>` / `<animateMotion>` 元素**；自检 `files=12 problems=0`。

## 证据等级（图中四色点与脚注同名）

- **实跑 · Q/S log / 本地输出**（teal）：`docs/training-special/Q-S-training-log.md`（2026-12-20）、`output/q/`、`output/s/`、`benchmarks/v22.json`、`docs/atlas/V22-experiment.md`。
- **论文 · PDF / 原表**（blue/purple）：`papers/training-special/` 中的 MeanFlow、iMF、AnyFlow、AnyFlow 2.0、FlashRender、Waypoint-2、GenOne、PixelDiT、PixelFlow、PixelMeanFlow；以及 `docs/training-special/notes/{flow-family,render-world,pixelwise}.md` 的精读整理。
- **假设 · 未验证 / 未实跑**（violet）：第 11 图全部、第 10 图的 b/c 候选、第 12 图 P3–P5、各处标 HYPOTHESIS 的迁移判断。不是论文结论，也不是已实现代码。
- **风险 / 阴性 / 反例**（rose）：Q1 网格伪影、S1 质量 gate 失败、S2 无最终成片、V22 真实前摄回退、Table 1 Short ±3m 的 ReCam FVD 反例、Table 5 Window-wise 114 帧 NTA 反例等。
- **外部（未验证第三方）**：Tesla FSD 等外部说法只作生态对照，未核实，不采用为证据。**DriveRender 是 HKUST + DeepRoute 研究**，与 Tesla 量产系统无关；DLSS 只是概念类比（依据 `notes/pixelwise.md` 汇整的 NVIDIA 官方页面/博客/Streamline 指南，非本机验证、非 NVIDIA 一手规格）。

## 逐图 claim → source 对照

| 图 | 主要 claim（图内可核对） | 依据 / 锚点 |
|---|---|---|
| 01 训练地图 | 默认未切换；Q1 视觉失败、Q2 方向可行、Q3–Q5 三 seed pilot（约 −5.4% MAE / −5.9% LPIPS）；S1 endpoint MSE 0.06717→0.01787、teacher MAE 12.04/.8615；S2 step40 后中断；前沿论文未复跑。 | Q-S-training-log.md；output/q/q3-r8-b26-29-s40/best-step0040.safetensors；output/s/s1-r16-b20-29/best-step0175.safetensors；output/s/s2-self-b20-29/best-step0040.safetensors |
| 02 速度–质量 | V15 教师=定义上界 0/1.0000；raw 20.93/.7850；V21 一步 15.46/.8084；V21 混合 12.37/.8496（3 NFE）；S1 12.04/.8615（2 NFE）；Q3 是两步真实前摄另一把尺。V22 两步残差 11.51/.8728 但真实前摄回退。 | Q-S-training-log.md（Q3 三目标表、S1/S2 段、V22）；docs/atlas/V22-experiment.md；D02 主图为同一灰阶 MAE/edge F1 口径 |
| 03 少步谱系 | 一致性蒸馏 / DMD / 端点回归 S1 / MeanFlow+iMF / AnyFlow+DTR / FlashRender 的监督对象、学生状态、教师、any-step 与本机实跑差异；MeanFlow 3.43、iMF 1.72、AnyFlow 84.05@4→84.41@32。 | anyflow/anyflow2/meanflow/improved-meanflow/flashrender PDF 与 notes/flow-family.md；rCM/DMD 为 AnyFlow/AnyFlow2 综述；S1 来自 Q-S log；notes 提醒 S1 可视作单点 flow-map 平均速度监督 |
| 04 MeanFlow × AnyFlow | MeanFlow Eq3/5–8/9–11、JVP 一次额外 backward/无高阶开销 <20%、Alg2 采样；AnyFlow Eq4 两次前向有限差、g=0.25 Eq6/7、Eq8 组合、Alg2 三跳、Eq5 DMD 反传；AnyFlow VBench 证据。 | meanflow-2505.13447.txt（Eq.3–11, Alg.1–2, p.4–5）；anyflow-2605.13724.txt（Eq.4–8, Alg.1–2, p.6–10）；notes/flow-family.md（S1 单点 flow-map 视角 + z5/6 第二区间只是待验证假设） |
| 05 AnyFlow 2.0 DTR | Eq1 曲率基/K=128/2 queries；Eq2 xθ(q)；Eq3–5 L_VR + L_DM 同 q；parameterized fake score 条件(t,q)+local re-noising；Wan14B 4NFE VBench 85.02 vs AnyFlow 85.06，V-JEPA2 L2 25.41 vs 22.55；16×GB200/LoRA r256/1,000 iters/5.6B–33B。 | anyflow2-2612.05524.txt（§3.2 Eq.1–5, Tables 2–5,7）；notes/flow-family.md；本机未复跑（明确标） |
| 06 FlashRender | RETA L_RETA 余弦对齐冻结 VGGT 目标特征、λ=.1、8th block；S1 CFM+RETA 20k → S2 MeanFlow 20k → S3 on-policy 5k；固定 4 步 timesteps .249/.499/.749；B200 480×832 0.2 min=12 s；MS 6.5 min；NFE 100→4=25×，表值比≈32.5×（0.2 四舍五入）；8×RTX PRO 6000 约两周。 | flashrender-2609.03563.txt（§4.1–4.3, Table 1–2, App A）；notes/render-world.md 给出 RETA 不参与推理、25× 与 32.5× 的精确区别；与 DriveRender Eq2 明示对照 |
| 07 Waypoint-2 SCD | encoder 30L/0.78B 每帧一次+KV；decoder 16L/0.45B 每步当前帧；1.49B trainable；512 tokens/潜帧；Table3 N=4 6.04 vs 25.20 TFLOPs；5090 89.80/74.62 FPS，3060 14.28/11.72 FPS@720p；四阶段 + 4-step蒸馏。 | waypoint2-2612.08135.txt（Abstract, §5–6, Tables 3–5, Fig.6）；notes/render-world.md 指出不是相机 NVS、3060 11.72 FPS 与单/两步收益缩小；迁移全列为 HYPOTHESIS |
| 08 GenOne | ONE shared scene latent→N views；per-view 102k vs GenOne 25k tokens，35 步 29:14→2:49；Table7 1→7 views sampling 恒 168.96s、RGB decode 6.40→44.84s；0.78B gFID19.25/gFVD82.05；固定 7 相机 rig、33帧、已知未来3D框；1×H20 vs Cosmos 8×H20。 | genone-2611.41524.txt（§3–4, Tables 3–7, §9.2）；notes/render-world.md 纠正 GPU 并行口径（GenOne/per-view 各1×H20，Cosmos 各8×H20），强调不是单请求墙钟；对 RealityView 仅 HYPOTHESIS |
| 09 PixelDiT | latent Wan token 账（480×832→60×104→30×52=1,560/潜帧，5=7,800；320×192→20×12=240/潜帧，5=1,200）；PixelDiT patch-level N=26 + pixel PiT M=4（D=1152, Dpix=16, 797M）；FID 1.61@256 /1.81@512；GenEval .74/DPG 83.5@1024²；GFLOPs 311→7147；背景编辑 MSE .001522 vs FLUX .009105。 | pixeldit-2511.20645.txt（§3, Tables1–3,14–16）；notes/pixelwise.md；Wan token 数沿用 paper_code 06 图与官方 VAE 比例算术 |
| 10 Pixel landscape | 三条已读路线：PixelDiT dual-level、PixelFlow cascade、pMF one-step latent-free；定义：direct pixel diffusion / pixel-level refiner（PiT/DiP 已验证该类别，但我们的 Wan+refiner 是 HYPOTHESIS）/ per-pixel output-space（PiD/Video-PiD 生成式解码，DLSS 实时神经渲染非扩散）；a/b/c 与决策矩阵。 | pixeldit/pixelflow/pixelmeanflows PDF；notes/pixelwise.md（三个 pixel-wise 区分、DLSS 官方页/博客/Streamline 指南、PiD/Video-PiD/DiP 仅 notes 提及未精读原文）；bounded refiner 与 per-pixel 对接是假设 |
| 11 Proposed architecture | 整页 HYPOTHESIS / 未实现 / 未训练：保留现有几何+Plücker 栈与 V15 主干；慢 encoder 每窗一次（H+G+R）→ C/KV；快 decoder 每步当前 Z；显式 G/R adapter；可选 Wan-decode 后 bounded pixel refiner；训练按 Q3→S1→S2→轨迹/可分离→refiner；G0–G3 gates，默认不切。 | lead synthesis，非论文、非已实现代码；Q3/S1/S2 现状只引 Q-S log；MeanFlow/AnyFlow/DTR/FlashRender/Waypoint-2/PixelDiT 仅作论文线索；未测延迟/显存/质量 |
| 12 Roadmap × DLSS | DLSS 式概念：当前像素+depth+motion+intrinsics+jitter+history → 轻量像素网络 → 输出；仅类比、非 NVIDIA 规格、非本机验证。六阶段路线：Q3 pilot → S1 一步（质量 gate 失败）→ S2 部分（无最终成片）→ P3/P4/P5 未跑/假设；默认 V15/V21 不切。 | Q-S-training-log.md；docs/versions/V22-experiment.md；notes/flow-family.md、render-world.md、pixelwise.md；NVIDIA 公开 DLSS 概念经 notes/pixelwise 整理；Tesla 等未验证第三方不用于证据 |

## 来源与锚点约定

- **Q/S 实跑**：[`docs/training-special/Q-S-training-log.md`](../../../docs/training-special/Q-S-training-log.md)。关键输出：`output/q/q3-r8-b26-29-s40/best-step0040.safetensors`（Q3 seed23001）、`output/s/s1-r16-b20-29/best-step0175.safetensors`（S1 best step175）、`output/s/s2-self-b20-29/best-step0040.safetensors`（S2 仅 step40，无最终成片评估）。默认仍：V15 两步 + refs 质量锚点 / V21 全一步最快自研默认 / V21 首窗一步+续窗两步折中；**不切新模型**。
- **新精读 notes（本轮核对后修正）**：[`flow-family.md`](../../../docs/training-special/notes/flow-family.md)（S1 可视为 flow-map 在单点 t=1→0 的平均速度监督；用 V15 的 z5/6 做第二固定区间 flow-map-lite LoRA 是分析中的低成本下一步，未实跑）、[`render-world.md`](../../../docs/training-special/notes/render-world.md)（FlashRender 的 25× 是 NFE 计数、表值比≈32.5×；RETA 不参与推理；GenOne 与 per-view 是 1×H20，Cosmos 才是 8×H20；Waypoint-2 3060 11.72 FPS 与 1.49B 口径）、[`pixelwise.md`](../../../docs/training-special/notes/pixelwise.md)（三个 pixel-wise 区分、PiD/Video-PiD/DiP、DLSS 公开概念来源）。
- **论文 PDF/文本**：[`papers/training-special/`](../../../papers/training-special/)：`meanflow-2505.13447.pdf`、`improved-meanflow-2512.02012.pdf`、`anyflow-2605.13724.pdf`、`anyflow2-2612.05524.pdf`、`flashrender-2609.03563.pdf`、`waypoint2-2612.08135.pdf`、`genone-2611.41524.pdf`、`pixeldit-2511.20645.pdf`、`pixelflow-2504.07963.pdf`、`pixelmeanflows-2601.22158.pdf`。图内简写 `MF`/`AF`/`AF2`/`FR`/`WP2`/`GO` 对应 notes 记号。
- **DriveRender 论文/官方代码**：`paper.txt` 与 `driverender_github/DriveRender-official/DriveRender`（1179cbd）仍为本报告背景；本训练特辑的 11、12 图把「现有 V15/Q3/S1 证据」与「论文架构线索」严格分栏。

## 动效、无障碍与校验

- 每图都有内联 `@keyframes` CSS 虚线流 `.flow`、顺序高亮 `.seq`、呼吸环 `.halo` 等，以及 SMIL `<animateMotion>` 光点（01 三轴流转、02 raw→V21→S1、04 轨迹光点与公式曲线、05 backbone→query 光点、06 顶栏、07 encoder→decoder、08 同一 scene latent 流、09 像素流、10 顶卡流、11 decoder→采样、12 DLSS 像素网络流）和 `<animate>` beacon。
- `@media (prefers-reduced-motion: reduce)` 停用全部 CSS 动画并隐藏 `.motion-dot`；静态图面自带全部信息。根元素 `role="img"`、`lang="zh-CN"`、`aria-labelledby`、非空 `<title>`/长 `<desc>`；所有 id 唯一。
- 生成器 `--check`：12/12 可 `xml.etree.ElementTree` 解析；无 `http` 外链、无 `script`/`image`/`foreignObject`/`href=`/`iframe`/`@import`；含 `@keyframes`、`<animate*>`、`prefers-reduced-motion`、`role="img"`；text 元素 25–420；所有字号 ≥10.5px；viewBox 宽 1280、高 820–950。布局审计：文本保守测宽/折行、`audit_layout` 查两两重叠/越界与卡片溢出。
- Chrome headless 截图 QA：`--headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1280,1000`，逐张 `file:///.../reports/training_special/svg/NN-*.svg`（PNG 仅在 `%TEMP%\ts_qa`，不入库）；3×5→3×4 contact sheet 检查整体；并重看 01–12 全尺寸，逐项核对标签、颜色、图例与脚注。

## 该报告**不**主张什么

- 不主张「一步达到 V15 画质」：S1 只证明 2→1 端点回归把 teacher 一致 MAE 降到 12.04/.8615（两窗 2 NFE），质量 gate 明确失败；V21 混合 12.37/.8496 仍需 3 NFE。
- 不主张 Q3 是默认或 V23：它是 3 seed、40 步、最后4块 rank8 的 pilot；尚未原生 832×480、更多路线、长视频验证。
- 不主张 S2 有改进结论：仅 step40，内部端点 MSE .02716→.02648，宿主机 numpy 分配失败后无最终成片证据；先补评估。
- 不主张前沿论文（MeanFlow/iMF、AnyFlow/2.0 DTR、FlashRender、Waypoint-2、GenOne、PixelDiT/PixelFlow/PixelMeanFlow）已在本机复跑；它们全部是 PAPER 或 HYPOTHESIS。其 FID/VBench/速度/参数均为原论文与 notes 口径，不是 DriveRender 实测。
- 不主张像素空间 refiner、可分离 encoder/decoder、causal online 已实现；第 11 图全部与第 10/12 图相关条目标 HYPOTHESIS/未实现。
- 不引用 Tesla FSD 作为证据；不声称 DLSS 是扩散模型或与 DriveRender 指标可比。

---
生成器：`reports/src/training_special_diagrams.py`（仅标准库；确定性排版）。README 由生成器用 `--check` 同等逻辑重新统计写入；修改图或数据后重跑即可刷新。
