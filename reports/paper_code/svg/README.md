# DriveRender 论文 × 官方代码精读 · 15 张动态 SVG 图版

本目录是《DriveRender 论文 × 官方代码精读》的配图：**15 张全新、自包含的动态 SVG**，均为 1280 宽（高 820–940，按内容需要），由 [`reports/src/paper_code_diagrams.py`](../../src/paper_code_diagrams.py) 纯 Python 标准库生成。

题图是象牙纸底 × 技术蓝图的混排：**论文依据/公式 = 蓝 `#2457c5`**，**官方代码/实测 = 橙 `#c45a22`**，**已验证/一致 = 绿 `#1b7f67`**，**缺口/风险/阴性 = 玫红 `#ad3f5c`**；深海军蓝面板用于关键机制。与旧 `reports/svg/` 的暖绿全脉络图版是两套独立产物，不复用旧 SVG 作为底图或嵌入。

## 一眼看完 15 张图

| 图 | 标题 | 高 | 字节 | text 元素 | 动画元素 | 主问题 / 核心 |
|---|---|---:|---:|---:|---:|---|
| 01 / 15 | [DriveRender 阅读地图：论文、官方代码与自研 V1–V22](01-reading-map.svg) | 900 | 35,760 | 137 | 3 | 四副眼镜：论文 / 代码 / 实测 / 15 图路线 |
| 02 / 15 | [一张图看全 DriveRender：推理五段链路与四段训练目标](02-pipeline-overview.svg) | 860 | 29,763 | 96 | 3 | 推理链（视频→几何→四流→AR→解码）vs 四段训练目标 |
| 03 / 15 | [坐标系与机位：从记录像素到目标轨迹的 follow / orbit](03-geometry-cameras.svg) | 820 | 25,934 | 76 | 3 | Eq1 任务 / Eq2 覆盖感知 warping + follow & orbit 常量 |
| 04 / 15 | [Coverage-aware warping：从点云泼溅到自车进入条件](04-coverage-warping.svg) | 880 | 37,252 | 95 | 3 | render.py：splat 两遍 → Eq2 选择性填洞 → 512ch mask → 自车先入条件 |
| 05 / 15 | [训练数据从哪里来：三库记录、两套重投影与 78,876 条增强视频](05-training-data.svg) | 880 | 30,909 | 109 | 2 | 798+700+97 条记录 → 两套重投影增强 → 78,876 条训练视频 |
| 06 / 15 | [四流 DiT：H、Z、G、R 如何在同一序列里联合去噪](06-four-stream-dit.svg) | 880 | 29,339 | 107 | 2 | Eq4 [H;Z;G;R] token、1,560/patch 网格、DiTBlock 四子层与 target-only 速度 |
| 07 / 15 | [位置与视线：Eq6–8 的 3D RoPE 时间表与 Plücker 射线](07-rope-plucker.svg) | 840 | 28,994 | 100 | 3 | Eq6–8 3D RoPE 时间位置 + Plücker (o×d,d) 射线逐块加和 |
| 08 / 15 | [自回归窗口：17 / 20 帧公式、双噪声首窗与流式 VAE 缓存](08-autoregressive-window.svg) | 880 | 29,215 | 84 | 3 | window_plan 17/20 公式 · 首窗双噪声 · 末 3 潜帧回灌 · 4Lz−3/4Lz VAE 流式 |
| 09 / 15 | [联合引导蒸馏：一次前向把文本与几何两种 CFG 内化](09-joint-guidance.svg) | 840 | 25,179 | 75 | 3 | Eq3：同一噪声/历史，教师三分支 full / no-text / no-geo → 学生一次全条件前向 |
| 10 / 15 | [PSR：32→16→8→4→2→1，把两步教师的净位移压进学生一步](10-psr.svg) | 880 | 27,960 | 79 | 3 | Eq9 渐进减步：32→16→8→4→2→1；教师两步 → 学生一步；本地 V19–V22 对照 |
| 11 / 15 | [几何锚定 rollout DMD：在 15 个生成潜帧上学一步的方向](11-rollout-dmd.svg) | 900 | 28,275 | 88 | 3 | Eq10：3 窗/15 潜帧 · 冻结双向教师 + 辅助去噪器 · detach 历史 · exit step 共享 |
| 12 / 15 | [训练配方总表：步数、学习率与六项 dropout 概率](12-training-recipe.svg) | 900 | 28,294 | 89 | 2 | 监督 30k 步 · 蒸馏各阶段 · 6 项 dropout / 扰动 · 全量配方一页查 |
| 13 / 15 | [推理运行时：官方 RealityView 流式路径、缓存与加速开关](13-inference-runtime.svg) | 900 | 28,826 | 90 | 3 | 官方入口 → 投影缓存 → 加载与缓存 → 去噪 → 流式解码；加速开关与计时口径 |
| 14 / 15 | [实验证据地图：五张主表告诉你什么、又没告诉你什么](14-experiments.svg) | 900 | 35,985 | 186 | 2 | Table 1 质量、Table 2 效率、Table 3 长时、Table 4 参考消融、Table 5 蒸馏消融 + caveats |
| 15 / 15 | [论文 × 代码边界：能复现推理，不能凭空复现训练](15-paper-code-gaps.svg) | 940 | 30,778 | 110 | 2 | 论文主张 ↔ 官方 1179cbd 证据 ↔ 状态；自研 V1–V22 可声称与不可声称；V22 阴性教训 |

合计：**15 张**，**452,463 字节**，**1521 个 `<text>` 元素**，**40 个 `<animate>` / `<animateMotion>` 元素**；当前自检结果 `files=15 problems=0`。

## 读图顺序（以及每张该看什么）

1. **01 阅读地图** — 四副眼镜：论文/官方代码/自研 V1–V22/15 张图路线。先读这页再读其余。
2. **02 系统总览** — 上排是推理五段链（视频 → 几何 → 四流 → DiT×NFE → 流式解码，带 `output[:,:,-3:]` 回灌）；下排是四段训练目标（监督 → Eq3 → Eq9 → Eq10）。
3. **03 坐标系与机位** — Eq1 任务、Eq2 覆盖感知 warping、`follow`/`orbit` 相机常量 7.6 m / 6.1 m / 27° / K，以及像素→世界→目标像素矩阵链和 Pi3X 基线尺度。
4. **04 Coverage 投影** — 官方 `render.py` 逐行拆解：`splat()` 两遍 z-buffer + 4 邻域；`project()` owner 表/孔洞/源序/静态点；`pack_masks()` 的 512ch 掩码；`vehicle.py + composite()` 自车先入条件。
5. **05 训练数据** — 798 Waymo + 700 nuScenes + 97 PandaSet → 78,876 条 480×832；8 个水平偏移双重重投影、跨前向三摄、Qwen3-VL-8B 描述。
6. **06 四流 DiT** — Eq4 `[H;Z;G;R]` token 的长度与顺序（每潜帧 30×52=1,560；满窗 23,400）；adaLN/联合 self-attn/文本 cross-attn/FFN；最后一层 target-only 查询与 64 值/token 输出头。
7. **07 RoPE × Plücker** — Eq6–8 的时间位置尺：H 0–2，Z/G 3–7，R 16,20；`get_freqs()` 拼接与缓存；Plücker `(o×d, d)` 六维射线逐层加到 token。
8. **08 自回归窗口** — `window_plan` 的 `p0=max(0,4z0−3), p1=4z1−3`：37 帧→17/20 两窗；首窗同 seed 双噪声；末 3 潜帧回灌；流式 VAE `4Lz−3=17 / 4Lz=20` 与 `generate_windows` 状态机。
9. **09 联合引导** — Eq3 的 full / no-text / no-geo 三个冻结教师分支；`wt=2.0, wg=1.5 → α=4/7` 的展开；单次全条件学生 + stop-grad MSE。
10. **10 PSR** — Eq9 与 32→16→8→4→2→1 链；每级 teacher=前级 2M、student=M；附录 C 明写的 1,000 步只到 4；附自研 V19–V22 本地输出层对照。
11. **11 Rollout DMD** — Eq10；S=3 连续窗/15 潜帧；冻结双向教师 ẑψ 与辅助去噪器 ẑϕ；生成历史、z̃ 与教师输出 detach；一次 rollout 共享 exit step；400 步 / lr 2e-6 / 辅助 200 预热后 5×。
12. **12 训练配方** — 一页查：监督 20k@384×672 + 10k@480×832、AdamW lr1e-5 wd0.01；各段蒸馏步数与学习率；6 项 dropout/扰动（text/点云/相机 0.20、两参考联合 0.15、首窗历史 0.80、点云潜变量 0.50×0.1）。
13. **13 推理运行时** — 官方入口 `realityview.inference` / `realityview.streaming`；投影缓存与 ProjectedWindows、固定 PROMPT 的文本 KV、PointCache；`fused_rope`/`compile_dit`/`dit_cuda_graph`/`vae_cuda_graph` 开关；计时口径 caveat。
14. **14 实验证据** — Table 1 的代表数值与反例、Table 2 H20 效率和 1.3B/14B 取舍、Table 3 55 s 长时、Table 4 参考消融、Table 5 蒸馏策略消融；底栏 S1–S5 与 caveats。
15. **15 论文 × 代码边界** — 七行对账表（结构/几何/权重已对齐；Eq3/PSR/DMD 训练、78,876 数据、FID/FVD 评估为缺口；固定 PROMPT 只在代码里）；自研 V1–V22 能声称/不能声称；**V22 首步残差注入：真实前摄回退，不替换默认**。

## 设计系统

| 角色 | 色值 | 用法 |
|---|---|---|
| 象牙纸底 | `#f3ecdc` / 面板 `#faf7ec` / 深版 `#112b3c` | 全图背景、点阵蓝图底、深色机制窗 |
| 论文蓝 | `#2457c5`（浅底 `#eaf0fb`） | 论文命题、公式、章节引用、公式面板 |
| 代码橙 | `#c45a22`（浅底 `#fcefe4`） | 官方代码、实测数字、代码证据、PSR 2/1 级未列步数 |
| 已验证绿 | `#1b7f67`（浅底 `#e7f2ee`） | 对齐结果、已发布权重、实验中的启用参考改善 |
| 缺口玫红 | `#ad3f5c`（浅底 `#fae9ef`） | 未发布训练代码、数据、评估；V22 阴性回退 |

- 字体：`Microsoft YaHei`/`Noto Sans SC` 为主，等宽代码用 `Consolas`；全部系统字体，无外链字体。
- 标题 32px，副题 14.1px；主信息面板正文通常 11–14.6px；密集表格单元 10.5–11.6px，来源行/微标注 10.5–11.2px。**没有小于 10.5px 的文本**（生成器 `--check` 强制）。
- 每张都是独立的页面 chrome：`PAPER × CODE READING ATLAS · 图 NN/15 · 栏目`、双层切线、右上角深色图号章、点阵网格与四角定位标、Evidence Ledger 指标带、三栏脚注（图例 / 读图要点 / 证据边界）与来源行。图内组件各不相同（投影条、tensor 表、token 条、时间轴、公式窗、漏失矩阵、对账表、实验表），不是同一张卡片套 15 次。

## 来源与证据约定

- **论文**：[`paper.txt`](../../../paper.txt)（1642 行；正文 + 参考文献 + Supplementary）。图内用 `paper.txt:Lxxx-Lyyy` / `§` / `Eq n` 标注；主方法在 `L194-L479`，结构附录 `L1120-L1244`，训练配方 `L1322-L1385`，Table 1–5 在 `L480-L775`，Table S1–S5 在 `L1367-L1542`。
- **官方代码**：[`driverender_github/DriveRender-official/DriveRender`](../../../../driverender_github/DriveRender-official/DriveRender) 在提交 `1179cbd` 的磁盘状态；canonical 是内层 `driverender/` 包与 `realityview/`。图内写 `文件:行号` 时省略此前缀；根目录同名 `models/`、`rollout.py` 等是兼容层，不优先引用。
- **自研实验**：`docs/versions/V19.md`–`V21.md`、[`docs/atlas/V22-experiment.md`](../../../docs/atlas/V22-experiment.md)、`reports/11-official.html`。V19–V22 均为本地 1.3B 两步冻结主干上的输出层实验，不是官方蒸馏复现。
- 生成器只做确定性排版与文字转录，**不在构建时读取/修改论文、官方仓库或旧图**；引用行号是人工核对后的证据锚点。改原文后如行号漂移，需重新核对生成器。

## 动效与无障碍

- **CSS**：`@keyframes dr-flow` 让数据流/反馈路径的虚线前进；`dr-seq` 让多条路径按延时依次亮起；`dr-halo` 呼吸环；`dr-breathe`、`dr-dot` 呼吸点。
- **SMIL**：`<animateMotion>` 光点沿主链/回灌路径运动（如 01 的三栏流转、03 的 orbit 轨迹、08 的窗口回灌、10 的 Eq9 区间）；`<animate attributeName=opacity/r>` 的 beacon 呼吸点。
- **减弱动效**：每张都有 `@media (prefers-reduced-motion: reduce)`，停用全部 CSS 动画并 `.motion-dot { display:none }`；静态信息仍由文本、路径与图例完整承载。
- **语义**：根元素 `role="img"`、`lang="zh-CN"`、`aria-labelledby`，含非空 `<title>` 与长 `<desc>`；所有文本元素有字号、所有 id 唯一。无 `foreignObject`、无 `script`、无 `image`、无 `href=`、无 `@import`、无 `http(s)` 外链（生成器 `--check` 逐项验证）。

## 生成与校验

```powershell
cd F:\AgenticRobot\DriveRender
python -X utf8 reports/src/paper_code_diagrams.py           # 重新生成 15 张 SVG + 本 README
python -X utf8 reports/src/paper_code_diagrams.py --check   # 只读解析/校验已有文件
python -X utf8 reports/src/paper_code_diagrams.py --list    # 列出图版
```

- 生成器只用 Python 标准库（`xml.etree.ElementTree`、`pathlib`、`re`、`argparse`）。
- **布局审计**：`Plate` 按保守字宽（中文/全角≈1em，西文≈0.6em）折行并登记包围盒；`audit_layout` 检查两两文字重叠、越界与卡片溢出，`card` 按行高检查高度并在溢出时报错，不会悄悄压叠。
- **结构校验**：`files=15 problems=0`；每张单独 `xml.etree.ElementTree.fromstring` 解析；确认含 `@keyframes`、`<animate*>`、`prefers-reduced-motion`、`role="img"`、`<title>`/`<desc>`、正确 viewBox；`text` 元素 24–420；所有字号 ≥10.5px；id 唯一；禁用内容零命中；无 http 外链。
- **截图目检**：本机 Chrome（`--headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1280,1000`）逐张 `file:///.../reports/paper_code/svg/NN-*.svg` 截图（PNG 放 `%TEMP%`，未入库），并制作 3×5 contact sheet 检查整体一致性；对 01、03、14、15 等重读全尺寸。

## 证据边界（先读再引用）

- **可核对/可复现推理**：四流 DiT 结构、patch/掩码拼法、RoPE 位置、Plücker 射线、`splat/project/composite`、coverage warping、窗口计划与流式 VAE，均能在公开代码里逐行核对；1.3B Euler 2/4 步与 14B dmd 1/2/4 步权重在 models.json 有索引。
- **不能仅凭仓库复现**：Eq3 联合引导、Eq9 PSR、Eq10 rollout DMD 的训练循环，双向教师、辅助去噪器、78,876 条增强数据与描述、训练日志/随机性均未发布；README News（19-12-2026）明说 training code & dataset-building tools future update。`realityview/evaluate.py` 只评估 LiDAR 锚点深度 AbsRel，不含 FID/FVD/NTA/NTL/CLIP。
- **数字口径**：Table 2 为 H20、121 帧 12 s、不含 VAE 编解码，NFE 计 CFG 分支；Table 3 是内部数据 55 s（15 条前向），Table 5 仅 17 个 WOD 难例；Table 1 的 Short ±3m 上 ReCamDriving FVD 374.28 低于 Ours 466.40，是论文自己的反例。
- **自研 V19–V22**：是 RTX 3060 12GB、1.3B 两步冻结主干、320×192 左右的输出层/调度实验；V22 首步残差注入两步：跟车教师 MAE 15.46→11.51、F1 0.8084→0.8728，但真实前摄 LPIPS 0.2347 vs V21 0.2057（约 +14.1%）、MAE 22.73 vs 22.44，且耗时 5.687 s ≈ 两步教师 5.693 s。**不替换默认；教师一致性 ≠ 实拍质量。**
- **注释**：V19–V22 的评测为本地多轮输出层实验，不是官方复现；本 README 与图版不声称在本地跑过论文 Table 1–5 的全部 benchmark，也不声称下载/验证过 HF 权重或原始数据许可。

---
生成器：`reports/src/paper_code_diagrams.py`（纯标准库，固定随机性，纯转录）。图内所有证据引用以生成器中的文本为准；重新运行 `--check` 可复核无外链、XML 可解析与字体下限。
