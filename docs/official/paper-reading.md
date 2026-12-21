# DriveRender 论文逐章精读证据档（v3）

> **论文**：DriveRender: Geometry-Grounded Autoregressive Generative Rendering for Driving Scenes  
> **版本/来源**：arXiv:2611.40556v3 [cs.CV]，2 Dec 2026（`paper.txt:L1-L7,L81`）；本轮直接逐行阅读 `F:\AgenticRobot\DriveRender\paper.txt` 全 1642 行，含正文、参考文献与 Supplementary A–F。仅用论文文本和本机同一论文 PDF 的文本层核对表格数字，不访问外网、不调用外部模型 API、不把论文叙述当作官方代码已实现的证据。

**引用约定**：`paper.txt:Lx-Ly / p.n Table N` 中 `p.n` 是 **PDF 物理页码**。附录 PDF p.12–p.20 对应 Supplementary 印刷页码 p.1–p.9（相差 11）；正文 p.1–p.11。`paper.txt` 的 `----PAGE n----` 标记给出了行号—页码映射。`[论文声称]` 是作者主张，`[表值]` 是论文表格报告值，`[本档推算]` 是本档算术/推断，均不冒充独立复现实验。机器可读版见同目录 [paper-facts.json](./paper-facts.json)。

## 目录

1. [一页速览：问题、三挑战、贡献与证据等级](#1-一页速览问题三挑战贡献与证据等级)
2. [逐节精读：摘要、引言与相关工作（Abstract、Sec 1–2）](#2-逐节精读摘要引言与相关工作abstractsec-12)
3. [逐节精读：任务、几何条件与蒸馏（Sec 3、Eq 1–10、App. B）](#3-逐节精读任务几何条件与蒸馏sec-3eq-110app-b)
4. [模型结构与三阶段训练配方（App. B.1、B.2、C）](#4-模型结构与三阶段训练配方app-b1b2c)
5. [实验：设置、全部主表与消融（Sec 4，Table 1–5）](#5-实验设置全部主表与消融sec-4table-15)
6. [附录额外定量、相机与合成数据（App. D–E，Table S1–S5）](#6-附录额外定量相机与合成数据app-de-table-s1s5)
7. [附录定性可视化与 60 秒说法的准确口径（App. F）](#7-附录定性可视化与-60-秒说法的准确口径app-f)
8. [关键结论：可以引用什么、不能过度引用什么](#8-关键结论可以引用什么不能过度引用什么)
9. [疑点、未报告项与边界清单](#9-疑点未报告项与边界清单)
10. [本档算术核对与交叉表核对](#10-本档算术核对与交叉表核对)

---

## 1. 一页速览：问题、三挑战、贡献与证据等级

**一句话定位**：DriveRender 把记录驾驶视频及其重建点云当作持续存在的场景锚点，在 Wan2.1-T2V 扩散 Transformer 上构造覆盖感知的投影几何条件、几何感知参考帧条件与自回归历史，并通过“联合引导蒸馏 → 渐进减步 → rollout DMD”把推理压到约 1–4 次去噪评估。它不是自由生成世界模型，而是受源场景约束的驾驶新视角视频渲染器。

### 1.1 问题与三项挑战

- **任务**：给定记录视频 $I$、目标相机轨迹 $P^{tar}$、文本 $c_{\text{text}}$，合成沿新轨迹并保留场景几何、外观和动态的视频 $\hat V$（`paper.txt:L238-L249 / p.3 Sec 3.1`）。
- **[论文声称] 三挑战 ① Scene fidelity**：视频生成先验可能幻觉或几何不一致，不能忠实保留记录场景（`paper.txt:L120-L125 / p.2 Sec 1`）。
- **[论文声称] ② Long-horizon consistency**：既有生成式 NVS 常只能短窗工作；自回归外推会累积误差，导致外观/结构时间漂移（`paper.txt:L125-L129 / p.2`）。
- **[论文声称] ③ Rendering efficiency**：高质量迭代去噪开销大，序列越长越难承受（`paper.txt:L129-L133 / p.2`）。

### 1.2 主张的贡献

| 贡献 | 含义 | 位置 |
|---|---|---|
| 覆盖感知几何 warping + 几何感知参考 | 多源点云只补初始最近帧尚未覆盖的像素，运动点只用当前对应帧；参考帧补外观/语义，经 Plücker ray 与相机位姿成为视点感知条件 | `paper.txt:L145-L162,L273-L398 / p.3–4` |
| 联合文本–几何引导蒸馏 | 分别加权文本与几何 CFG 方向，把三评估教师指导蒸到单次全条件评估学生 | `paper.txt:L163-L168,L400-L422 / p.5、p.13` |
| 渐进步数压缩 PSR | 每一步学生模拟冻结教师两步，将预算逐级减半，形成少步初始化 | `paper.txt:L423-L433,L1223-L1248 / p.5、p.13` |
| 几何锚定 rollout DMD | 在扩展自回归 rollout 上取 $S=3$ 连续窗，用双向教师与辅助去噪器的分布差监督学生；历史与目标截梯度长时优化 | `paper.txt:L168-L179,L434-L468,L1249-L1285 / p.5、p.13` |
| 多数据经验验证 | WOD 质量/效率、内部 55s、nuScenes 18s、合成 XLD、相机轨迹与消融 | `paper.txt:L180-L191,L480-L750,L1386-L1572` |

### 1.3 先看证据等级：头号结论不等于每个表每格 SOTA

- **效率**：Table 2 给出真实 trade-off 点；蒸馏 14B 4 NFE 的 FID/FVD 14.88/135.89 是表内最佳，但五组 Ours 配置并非都击败所有基线；1.3B、2 NFE 相对 StreetCrafter 是“FID 更好、FVD 略高（称为 comparable）、约 33× 更快”（`paper.txt:L572-L587 / p.7 Table 2`；本档核对见 §10）。
- **质量例外**：作者自己承认 ReCamDriving 在 short ±3m 的 FVD 更低、Difix3D+ 的 NTL-IoU 略高（`paper.txt:L550-L557 / p.6–7`）。表值还显示 long ±3m Difix3D+ 的 NTA 也更高；Difix 的 NTL 只在四个设置中的两个高于 Ours。
- **蒸馏取舍**：Table S2 里 4 NFE 相对未蒸馏 150 NFE 教师，多个设置 FID/FVD 变差，同时 IQ 等抬高；“without sacrificing fidelity”不能改写为所有分布指标单调无损（`paper.txt:L1420-L1438,L1504-L1519 / p.15–16 Table S2`）。
- **长时范围**：公开 WOD 定量为 50/152 帧（约 5s/15s）；内部 55s 是定量但数据不公开；公开 nuScenes 定量到 18s；**60s 仅内部四场景定性**（`paper.txt:L495-L500,L635-L642,L1493-L1501,L1561-L1572`）。
- **证据缺口**：PSR 的 2→1 训练步数未说明；无代码验证、无误差条/多seed；Table 2 的 121 帧/12s 与 VAE 排除、参数与 NFE 口径必须保留（详见 §9）。

---

## 2. 逐节精读：摘要、引言与相关工作（Abstract、Sec 1–2）

### 2.1 Abstract（`paper.txt:L66-L92 / pp.1–2`）

- **动机段**：NVS 能在新相机轨迹上做真实仿真，但 3DGS 路线仍受 per-scene parameter estimation 与大视角可见性限制；视频扩散先验是替代路线，却有迭代去噪成本，自回归生成还会积累外观漂移（`L67-L75`）。
- **核心洞见段**：“explicit geometric conditioning from point-cloud projections strictly constrains scene structure, allowing aggressive denoising step reduction without sacrificing fidelity.” 作者把显式几何条件视作减少采样预算的前提（`L75-L83`）。
- **方法—结果段**：coverage-aware warping + staged distillation 保长时一致性；在多样驾驶数据声称 1–4 步高质量、时间一致新轨迹，用于下游数据生成（`L84-L92`）。这里的“多样数据”仅能从后文 WOD/内部/nuScenes/XLD 理解，摘要本身未单列每套数据规模。

### 2.2 Sec 1 Introduction（`paper.txt:L93-L191 / pp.2–3`）

1. **受控驾驶 NVS 的定义和用途**（`L94-L103`）：记录驾驶可沿替代轨迹重用，避免重复采数；要求保留原场景 geometry、appearance、dynamics。
2. **重建路线与困难**（`L104-L119`）：NeRF/3DGS 在大视点变化时多视观察不足；已有生成先验修复重建，或直接以几何条件视频扩散生成未观察外观。问题是现有工作多停于短时、有限大小场景。
3. **三挑战正式提出**（`L120-L136`）：见 §1.1；要求同时 scene-faithful、长期 temporally consistent、computationally efficient。
4. **总体方案**（`L137-L144`）：预训练视频扩散 + 记录视频的几何/外观线索，沿新轨迹逐块自回归。
5. **保真条件的设计逻辑**（`L145-L162`）：投影几何给像素级对应；多帧点云聚合有冲突、只单帧有大空洞，因此“基础最近帧 + 只填补未覆盖区”的 coverage-aware warping；投影由遮挡/重建误差不完整并缺纹理语义，因此补参考帧，并将参考视点几何编码进 shared-coordinate Plücker rays。
6. **效率与长时训练设计**（`L163-L179`）：联合 text–geometry guidance distillation + progressive step reduction；“Unlike general autoregressive video generation… renderer continuously receives geometric and appearance anchors from recorded scene”，因此从 extended AR rollout 取短连续段，用 bidirectional teacher 在相同场景条件下联合监督，教师无需看完整历史，减轻外观漂移。
7. **实验概述**（`L180-L191`）：声称在驾驶数据集上改质量/一致性、显著降成本，使几何接地的扩散模型可用于记录环境，1–4 步高效率。

### 2.3 Sec 2 Related Work（`paper.txt:L192-L235 / pp.2–3`）

- **2.1 Driving NVS**（`L193-L211`）：神经场/高斯重建需足够观察；生成先验可增强外推。直接几何条件生成代表有 FreeVS、StreetCrafter（投影 LiDAR），ReCamDriving（3DGS 渲染 + 跨轨迹监督），GEN3C（point-cloud cache 的持久几何指导），GeoV2V（LiDAR/深度几何 + 源视频）。作者评价：仍没兼顾高效与长时一致外观（`L208-L211`）。
- **2.2 扩散加速与自回归蒸馏**（`L212-L235`）：列出 progressive/guidance distillation、consistency、DMD、teacher–student、on-policy、few-step、记忆/压缩与 improved training。Helios 是通用长视频 few-step 的例子，但驾驶渲染拥有更强空间约束；直接套用会细节模糊/漂移，因此 DriveRender 先保少步细节，再以 self-generated histories 适应长时窗间一致（`L224-L235`）。

**读法提示**：相关工作不是本文实验证据；“更强空间约束允许更激进减步”是方法动机/假设，必须由 §5 的消融与取舍表检验，而非逻辑上自动成立。

---

## 3. 逐节精读：任务、几何条件与蒸馏（Sec 3、Eq 1–10、App. B）

### 3.1 Sec 3.1 任务与框架（`paper.txt:L236-L272 / p.3`）

源视频记为 $I=\{I_i\}_{i=1}^{N}$，目标相机轨迹 $P^{tar}=\{P_t^{tar}\}_{t=1}^{T}$（`L238-L244`）。

$$
\hat V=\mathcal R_{\theta}(I,P^{tar},c_{\text{text}}). \tag{Eq1}
$$

- $I$：记录驾驶视频，同时是内容来源、几何估计来源、参考帧来源；$\mathcal R_\theta$：生成渲染器（参数 $\theta$）；$P^{tar}$：用户指定目标轨迹；$c_{\text{text}}$：全局文本条件；$\hat V$：合成的新轨迹视频。$N,T$ 分别是源与目标的序列记号，公式没有要求两者同长（`L238-L249`）。
- 几何脚手架：先用 **Pi3X** 从源视频估计 **colored 3D point clouds**（`L250-L252`）。注意附录 C 训练管线另讲 LiDAR 对齐深度重建，见 §9 A9，不可无说明地混为同一估计步骤。
- 每生成窗输入三种互补信息（`L253-L265`）：① 与记录场景像素对齐的几何投影；② 给外观/语义的参考帧；③ 已生成历史以维持时间连续。输出窗写回历史供下窗用，形成 continuous synthesis。

### 3.2 Sec 3.2 几何条件构造（`paper.txt:L273-L398 / pp.3–4`）

#### （a）Coverage-aware geometric warping：Eq 2

**问题**（`L281-L288,L353-L355`）：一次聚合多源帧点云会叠加不完美重建/跨帧对齐引起的冲突观测 → ghosting；只投影时间最近源帧一致性好，但目标轨迹明显偏离时大片未覆盖。

**算法**（`L356-L371`）：

1. 先投影 **temporally closest source frame** 到目标视角，得初始 warped image $G_t$ 与 validity mask $M_t$。
2. 逐步纳入更多源帧；每个新源帧 $i$ 投到目标 $t$ 为 $W_{i\to t}$，按 Eq 2 原位更新：

$$
G_t\leftarrow M_t\odot G_t+(1-M_t)\odot W_{i\to t}. \tag{Eq2}
$$

- $M_t=1$ 的已覆盖像素保留旧 $G_t$；仅 $M_t=0$ 的先前未覆盖像素取新投影 $W_{i\to t}$。$\odot$ 逐像素乘法；“$\leftarrow$”表示更新后 $M_t$ 也随覆盖增长更新（`L357-L366`）。论文未说明 $M_t$ 是硬二值还是软值、阈值为何、投影是 z-buffer 还是 splatting。
- **动态策略**（`L368-L371,L1294-L1297`）：dynamic points 只保留 temporally corresponding frame/当前帧；来自其他帧的只准用 static points，以免运动物体形成鬼影或运动拖尾。训练数据里静态观察来自 current frame 与至多 5 个 preceding frames，动态仅 current。正文表述为“use static points from other frames”；是否允许未来源帧的静态点、额外源帧的遍历顺序/停止准则未报告。
- **作用**：增加几何覆盖同时减少多帧投影冲突，不是对多帧像素做平均或置信度加权。Fig 3 只是定性（`L378-L384`）。

#### （b）Geometry-aware reference conditioning：外观补全与 Plücker rays

- **为何要参考**：几何投影即便像素对应，仍可因遮挡/重建误差碎片化、缺失，丢掉物体细外观与语义；从记录视频选 reference frames 提供更完整视觉证据（`L372-L386`）。
- **视点问题**：参考帧来自不同相机视点，不与目标视频直接对齐。作者给 **每个 reference token** 配一个由该相机 **intrinsics + pose** 计算的 **Plücker ray embedding**；参考 rays 与 target-view rays 表在同一坐标系，给模型每份观察的视线方向与相机位置几何线索（`L387-L394`）。
- **注入位置**：ray embeddings project 到 hidden feature space，并在 **each transformer block** 的 self-attention **之前**加到 token features（`L394-L397`）。这不同于只在输入端拼接；B.1 又说明 reference viewpoints 另由 camera embeddings 表达（`L1191-L1201`）。论文没有写出 Plücker 具体坐标约定/公式，也未给 ray 投影 MLP 维度。
- **训练配置**：每窗 2 reference images；参考仍属 geometry-related conditions，会在几何引导的 negative 以及 0.15 联合 random omit 中被移除（`L1213-L1215,L1326-L1343`）。如何选这 2 张参考图（按时间/不同相机/随机）未说明。

### 3.3 Sec 3.3 联合文本–几何引导蒸馏：Eq 3 的精确符号与方向（`paper.txt:L407-L422 / p.5`；补充 `L1208-L1222 / p.13`）

冻结教师为 $v_\psi$，$c_{\text{text}}$ 为文本，$c_g$ 为 geometry-related conditions。论文明确 $c_g$ 包含 projected geometry、camera information、reference images（`L1213-L1215`）。定义：

$$
\hat v_\psi
= v_{\text{base}}
+ w_{\text{text}}\bigl[v_\psi(c_{\text{text}},c_g)-v_\psi(\varnothing,c_g)\bigr]
+ w_g\bigl[v_\psi(c_{\text{text}},c_g)-v_\psi(c_{\text{text}},\varnothing)\bigr],
$$

$$
v_{\text{base}}=\alpha\,v_\psi(\varnothing,c_g)+(1-\alpha)\,v_\psi(c_{\text{text}},\varnothing),\qquad
\alpha=\frac{w_{\text{text}}}{w_{\text{text}}+w_g}. \tag{Eq3}
$$

**必须保留的方向/符号**：

| 项 | 条件 | 含义 |
|---|---|---|
| 全条件 $v_\psi(c_{\text{text}},c_g)$ | 文本 + 几何（投影、相机、参考） | 两路 residual 的共同正项 |
| **文本 guidance residual** | $v_\psi(c_{\text{text}},c_g)-v_\psi(\varnothing,c_g)$ | full 减“只有几何、无文本”；由 $w_{\text{text}}$ 加权 |
| **几何 guidance residual** | $v_\psi(c_{\text{text}},c_g)-v_\psi(c_{\text{text}},\varnothing)$ | full 减“只有文本、无几何”；由 $w_g$ 加权 |
| $v_\psi(\varnothing,c_g)$ | 去文本，保留几何/相机/参考/历史 | 不是零向量；用于文本方向和 base |
| $v_\psi(c_{\text{text}},\varnothing)$ | 去几何相关条件，保留文本/历史 | 用于几何方向和 base |
| $v_{\text{base}}$ | 后两项按 $\alpha$ 混合 | $\alpha$ 给 geometry-only；$1-\alpha$ 给 text-only |

- 三个 teacher 评估共享 **同一 noisy target、同一 diffusion timestep**，且**保留 historical context**（`L1208-L1213`）。实验中取 $w_{\text{text}}=2.0,w_g=1.5$（`L1351-L1353`），故 `[本档推算]` $\alpha=2/3.5=4/7\approx0.5714$，$v_{\text{base}}=\frac47v_\psi(\varnothing,c_g)+\frac37v_\psi(c_{\text{text}},\varnothing)$。不要因 $\alpha$ 分子是 $w_{\text{text}}$ 就误以为它给 text-only 加权。
- **学生学什么**：学生接收 full conditioning，输出预测速度；训练目标为与 guided teacher $\hat v_\psi$ 的 **velocity mean squared error**。教师保持冻结；学生将两路 guidance 合进一次评估，供 PSR 初始化（`L420-L422,L1216-L1222`）。因此一步 guidance distill 把每步的**三次教师评估 → 一次学生评估**；不等于整个流水线总耗时只除三。

### 3.4 渐进步数压缩 PSR：Eq 9 的目标速度（`paper.txt:L423-L433 / p.5`；`L1223-L1248 / p.13`）

- **动机**：直接从多步模型蒸到极少步可能损细节；作者 progressively halve budget（`L423-L433`）。主文概括 32→1；B.2 的完整链是
  **32 → 16 → 8 → 4 → 2 → 1**（`L1223-L1225`）。
- **每阶段设置**（`L1225-L1228`）：前一 checkpoint 成 **frozen teacher**；学生由教师权重初始化；两者相同 scene conditions + **ground-truth histories**。训练是“student 的 M 步”模拟“teacher 的 2M 步”，具体单个学生更新匹配教师 **两步** 的净位移。
- **采样/前向**（`L1229-L1235`）：每训练样本从学生采样 schedule 取区间 $[\tau_j,\tau_{j+1}]$，把 GT target 加噪到 $z^{\tau_j}$；教师从该 latent 在同一区间执行 **两次 denoising updates** 到 $z^T_{j,2}$。
- **目标速度**：

$$
v_j^{*}=\frac{z^{\tau_j}-z^{T}_{j,2}}{\sigma_{\tau_j}-\sigma_{\tau_{j+1}}}. \tag{Eq9}
$$

  $v_j^*$ 为学生的目标 velocity；$z^{\tau_j}$ 是区间起点 latent；$z^T_{j,2}$ 是教师两次更新终态（上标 T 表 teacher，非扩散时刻 $T$）；$\sigma_\tau$ 为 noise level，分母是端点噪声水平差。学生只做一个更新预测的速度用 MSE 回归此目标（`L1235-L1244`）。
- **嵌套 schedule**：teacher 与 student 的 schedules nested，使区间端点 coincide（`L1244-L1248`）；即 Eq 9 的有限差是一步 student 到达两步 teacher 净位移的朴素 Euler 速度目标。论文未展开 $\sigma(\tau)$ 参数化或具体离散 schedule。
- **训练量关键缺口**：附录 C 只写 “progressively halve … across 32, 16, 8, and 4 steps for 1,000 steps per stage”（`L1353-L1357`），而 B.2 所需最终链还含 2→1；未见 2→1 阶段训练步数/预算的明确数字。详见 §9 A1。

### 3.5 Sec 3.4 几何锚定自回归 rollout 蒸馏：Eq 10（`paper.txt:L434-L468 / p.5`；`L1249-L1285 / p.13`）

1. **为何可简化**（`L441-L447`）：一般开放视频需长上下文维护记忆，但驾驶 NVS 的 geometry/reference conditions 来自记录场景、每窗独立成立；它们减少对生成历史维持场景一致的依赖，故可只监督短片段而仍把学生暴露在长 rollout 的累计误差中。
2. **生成 extended rollout**：学生自回归生成，每窗 prior generated latent 回填历史，于是暴露自身的累积误差（`L448-L451,L1249-L1252`）。
3. **抽连续段**：随机采样 $S=3$ 个 **连续**窗，拼接 latent 成单个 video segment。每窗 $L_z=5$ latents，B.2 写共 **15-latent segment** $\tilde z$（`L452-L454,L1249-L1253`；`[本档推算]` $3\times5=15$）。
4. **教师/学生/辅助角色**（`L454-L463,L1254-L1278`）：
   - **学生**：仍逐窗 autoregressive，受更新的是这个 generator。
   - **冻结的双向教师 $\psi$**：一次性联合处理整段 15 latents（不受因果窗间限制），条件为该段目标视角对齐的 geometry projections、posed reference images、preceding generated history。它给 whole-segment scene-grounded supervision，不必处理整条 rollout。
   - **辅助去噪器 $\phi$**：随 DMD 使用的 auxiliary denoiser，**单独在 detached student outputs 上用 flow-matching objective 训练**；与 teacher 同样处理噪声段，输出 clean latent 预测。它不是冻结的 bidirectional teacher，也不是生成学生本身。
5. **Eq 10 的归一化方向**：对段 $\tilde z$ 加噪后两网络预测 clean latent $\hat z_\psi$（教师）、$\hat z_\phi$（辅助）：

$$
g_{\text{DMD}}=\frac{\hat z_\phi-\hat z_\psi}{\operatorname{mean}\bigl(|\tilde z-\hat z_\psi|\bigr)}. \tag{Eq10}
$$

   **分子顺序**是 $\hat z_\phi-\hat z_\psi$；**分母**为每个样本内部 latent elements 上 teacher 残差绝对值均值，得标量归一化因子（`L1266-L1274`）。不要把 mean 理解成对每个元素逐项相除，也不要倒置分子符号。

6. **学生损失与梯度控制**（`L1274-L1285`）：学生朝**已 detach 的目标** $\tilde z-g_{\text{DMD}}$ 用 mean-squared-error surrogate 训练；auxiliary 的训练数据 detached student outputs，教师永不更新。生成 histories 在窗间 **detached**；每条 rollout **采一个 denoising exit step 并在各窗共享**，取其 clean-latent estimate 作为窗输出；**只有 supervised windows 的 exit-step evaluations 保留梯度**，故教师可监督跨窗一致而不必反传整条自回归历史。
7. **训练量**（`L1362-L1385 / p.14`）：rollout DMD 400 steps，generator 与 auxiliary 均 AdamW lr $2\times10^{-6}$；aux 先 warm-up 200 steps，之后 **每 1 次 generator update 做 5 次 auxiliary-denoiser updates**。论文未报 expanded rollout 总长、随机取段分布或 exit-step 抽样分布。

---

## 4. 模型结构与三阶段训练配方（App. B.1、B.2、C）

### 4.1 B.1 四流、patch embedding 与条件注入（`paper.txt:L1121-L1143 / p.12 Supp p.1`）

模型由 **frozen causal video VAE + text encoder + pretrained video diffusion transformer (DiT)** 组成（`L1122-L1124`），基座为 Wan2.1-T2V-1.3B/14B（`L471-L473`）。窗 $k$ 的四流 latent：近期历史 $h_k$、噪声当前块 $z_k^\tau$、投影几何 $g_k$、参考图 $r_k$；patchify 后

$$
X_k^{\tau}=[H_k;Z_k^{\tau};G_k;R_k]. \tag{Eq4}
$$

- **patch embedding 规则**（`L1133-L1137`）：history、target、geometry 各用**独立** embedding；reference 图**共享 history 的 embedding**。每张参考图独立经 VAE 编码为 **一个 latent frame**。
- **mask**：rendering-validity mask 与 motion mask 被嵌入后 **加到 geometry tokens**（`L1136-L1138`）；不是直接加到目标 latent。
- **注意力/更新**（`L1138-L1143`）：joint self-attention 在四流 token 间融合；cross-attention 注入文本；DiT 只预测 **目标 latent 的速度场**；sampler 只更新 $z_k^\tau$，所有 conditioning latents 在整段去噪固定。本档据 `L1124-L1132` 以大写下标给 Eq4 token 流，小写为输入 latent；注意 Eq4 的 history token 流 $H_k$ 与 RoPE 的标量历史帧数 $H_k$ 同形不同义，阅读时靠上下文区分。

### 4.2 自回归历史 Eq 5 与 causal VAE cache（`paper.txt:L1144-L1169`）

$$
h_{k+1}=\operatorname{Tail}_{L_h}\bigl([h_k;\hat z_k]\bigr). \tag{Eq5}
$$

- $\hat z_k$：窗 $k$ 生成完后的 clean latent chunk；$\operatorname{Tail}_{L_h}$ 保留最新 $L_h$ latent frames，不足则全保留（`L1144-L1156`）。正文配置 $L_h=3$（three history latent frames）且每窗 $L_z=5$（`L1324-L1327`）。**生成 latent 直接作为下窗历史，不 decode 后 re-encode**（`L1153-L1157`），避免反复 VAE 误差与开销。
- **两个独立 causal VAE caches**（`L1158-L1163`）：一个用于 geometry encoding（几何帧可增量编码），一个用于 generated-video decoding（生成块随到随解），保持跨窗时间连续。
- **VAE 帧数核算**（`L1163-L1169`）：encoder 将第一视频帧编码为 1 latent frame，其后每 **4 个视频帧**编成另 1 latent frame。decoder 从 sequence head 用**空 cache** 解一个 $L_z$-latent chunk 得 **$4L_z-3$ 视频帧**；随后用保留 cache 解**满 chunks** 每块得 **$4L_z$ 帧**。`[本档推算]` 代入 $L_z=5$：首块 $4\times5-3=17$ 帧、后续满块 $20$ 帧。论文没有用此式解释 50/121/152 帧评测如何切窗、补尾/裁剪或丢重叠；不能擅自从 17/20 推出评测窗数。

### 4.3 Frame-aligned 3D RoPE：Eq 6–8（`paper.txt:L1170-L1201`）

对拼接 tokens 指定结构化三维旋转位置（temporal + spatial patch $u,v$）。令 $H_k$ 为窗 $k$ 可用历史 latent 帧数，零基索引：

$$
p_k^{\text{hist}}(i,u,v)=(i,u,v), \tag{Eq6}
$$

$$
p_k^{\text{tgt}}(j,u,v)=p_k^{\text{geo}}(j,u,v)=(H_k+j,u,v), \tag{Eq7}
$$

$$
p_k^{\text{ref}}(m,u,v)=(H_k+L_z+\Delta_b+m\Delta_r,u,v),\qquad \Delta_b=8,\quad \Delta_r=4. \tag{Eq8}
$$

- **history**（Eq6）：历史 latent frame 索引 $i$ 紧贴时间原点，$u,v$ patch 空间位置（`L1173-L1178`）。
- **target/geometry**（Eq7）：$j$ 为窗内 latent frame 索引，两流共享相同坐标；目标窗紧跟历史，因此同帧同 patch 的 target 与 geometry 相对 RoPE offset 为 **0**，是像素/帧对齐先验。两流可区分靠不同输入特征与独立 patch embedding，不是靠位置（`L1179-L1190`）。
- **reference**（Eq8）：$m$ 参考索引，$L_z$ 每窗 latent frames（配置 5），$\Delta_b=8$ 将参考与视频 context 分开，$\Delta_r=4$ 间隔各参考（`L1191-L1201`）。这些 temporal coordinates 只是 **reference slots 的结构化索引，不对应 captured timestamps**；参考真实不同视角/时刻由各自 camera embeddings 表达。若 $m$ 零基则两参考位置是 $H_k+L_z+8$、$H_k+L_z+12$；论文只在 history 句总述零基，未单独声明 reference 的 $m$ 起点，作为小推断。

### 4.4 Appendix C：数据、监督训练与蒸馏完整配方（`paper.txt:L1286-L1385 / pp.13–14 Supp pp.2–3`）

#### （a）数据来源、点云与描述

- **训练序列**：Waymo **798**、nuScenes **700**、PandaSet **97**，合计 **1,595** 条源序列；含 **Waymo 全部 5 相机、nuScenes 与 PandaSet 全部 6 相机**（`L1287-L1290`）。
- **点云/动态规则**（`L1290-L1297`）：用对齐 LiDAR 测量的 predicted depth 重建 dense clouds，再由 camera calibration/poses 转到共享世界系。静态聚合 current frame + up to five preceding frames；动态仅 current，防运动 trails。
- **文本描述**（`L1317-L1321`）：**Qwen3-VL-8B-Instruct** 为 **每个 source camera sequence** 写 **一条短描述 + 一条详细描述**；训练随机选其一。最终训练数据 **78,876 augmented video sequences**。
- `[本档推算]` source camera slot 数 $798\times5+700\times6+97\times6=3990+4200+582=8772$；$78876/8772=8.9918$，约为 8.99×但不是整数（若9×应78948，差72）。论文未给精确增广乘数/筛选规则，不能臆造每条被扩成9份。

#### （b）如何造训练条件对（两种互补策略）

1. **随机横移 + double reprojection**（`L1298-L1308`）：从 **8 个 camera-local horizontal translations 候选** $\{\pm1,\pm2,\pm3,\pm4\}$m 随机选偏移，施加到记录相机轨迹。对每个 sampled offset：从 shifted viewpoints 渲染重建几何 → 把有效 rendered pixels **back-project 到 3D** → 再 **reproject 回 original camera views**。这样 geometric conditioning videos 带 viewpoint-dependent missing regions / rendering artifacts，而原始 RGB 视频作为对齐监督。注意这是两次重投影链条，不是简单平移图片。
2. **跨相机训练对**（`L1308-L1312`）：将重建点云在 **three front-facing cameras** 间重投影，以 corresponding target cameras 的 RGB 视频为监督。未列出各数据集具体三个前向相机编号。
3. **统一处理**（`L1313-L1317`）：所有视频按 **480×832** 处理，并配 camera intrinsics、camera-to-world poses、rendering-validity masks、dynamic-region masks。主文监督训练初段是 **384×672**（`L1333-L1335`），与“所有视频480×832处理”的具体 resize/crop 流程未细化。

#### （c）监督训练（Supervised flow-matching）

| 项目 | 论文精确设置 | 位置 |
|---|---|---|
| 基座/尺度 | pretrained Wan2.1-T2V-1.3B 与 Wan2.1-T2V-14B | `L1322-L1324` |
| 训练窗 | 每组 **3 个连续自回归窗** | `L1324-L1325` |
| 每窗 latents | **5** video latent frames | `L1325-L1326` |
| History | **3** history latent frames | `L1326-L1327` |
| References | **2** reference images | `L1327` |
| 教师强制 | subsequent windows 用 **clean ground-truth histories**；三窗平均 flow-matching loss | `L1327-L1330` |
| 冻结/更新 | text encoder + VAE frozen；只优化 diffusion transformer | `L1330-L1332` |
| 优化器/lr/wd | **AdamW，lr $10^{-5}$，weight decay 0.01** | `L1331-L1333` |
| 阶段1 | **384×672，20k steps** | `L1333-L1335` |
| 阶段2 | **480×832，additional 10k steps** | `L1334-L1335` |

**条件 dropout 与噪声增强**（`L1335-L1349`）逐项：

| 条件/操作 | 概率 | 精确做法 |
|---|---:|---|
| text prompt | **0.2**，独立 drop | 空字符串替换 dropped prompt |
| rendered point-cloud conditioning | **0.2**，独立 drop | dropped point-cloud latents 替换为 Gaussian noise，并 clear 对应 masks |
| camera conditioning | **0.2**，独立 drop | dropped camera embeddings 置零 |
| two reference images | **0.15** per window | **两张联合** omitted（不是分别0.15） |
| first-window history | replicate initial frame；再以 **0.8** 概率加噪 | 用复制的初始帧构造首窗历史，原文“replace it with Gaussian noise”；具体指代/噪声幅度见 §9 A11 |
| point-cloud latent perturbation | **0.5** | 用 **noise interpolation coefficient 0.1** 扰动；论文没有写插值方程 |

**解读**：dropout 是为 classifier-free guidance 与不完全条件鲁棒性（`L1335-L1339`）；训练时学生见各种降质条件，但推理最终采用 distilled single-pass fully-conditioned student，这与 Eq 3 teacher 所需三条件是不同阶段。首窗通常无真实 prior history，因此用首帧复制/强噪声模拟冷启动。

#### （d）蒸馏阶段细化（`L1350-L1385`）

1. **Joint text & geometry guidance distillation**：guidance scales **2.0（text）与 1.5（geometry）**；蒸成 single-pass student **800 steps**；lr **$5\times10^{-6}$**；保留 **ground-truth history conditioning** 与同监督训练的 **first-window history / reference dropout probabilities**（`L1350-L1361`）。是否也保留 text/geometry/camera 各0.2及点云0.5扰动没有在本段逐项重述（A11）。
2. **PSR**：C 明写预算 **32、16、8、4**，每阶段 **1,000 steps**；每学生从前一 checkpoint 初始化并匹配 frozen teacher 两步（`L1353-L1358`）；与 joint 同 lr **$5\times10^{-6}$**，保留 GT history（`L1358-L1361`）。B.2 链还包含2与1，其训练量缺口见 A1。
3. **Geometry-anchored rollout distillation**：**400 steps**，用 **student-generated autoregressive histories** 与 frozen bidirectional teacher；generator 与 auxiliary denoiser 均 **AdamW lr $2\times10^{-6}$**；auxiliary 先 **200 warm-up steps**，之后每次 generator update 跟 **5 次 auxiliary updates**（`L1362-L1385`）。S=3、15 latents、Eq10、detach/exit-step 详见 §3.5。

---

## 5. 实验：设置、全部主表与消融（Sec 4，Table 1–5）

### 5.1 基线、数据与指标（`paper.txt:L469-L558 / pp.5–7`）

- **七种基线**：
  - 优化重建：**EmerNeRF**（解耦 dynamic/static neural fields + scene flow）、**Street Gaussians**（静态背景与动态物体的3DGS）。
  - 扩散式：**Difix3D+**（单步 diffusion 修复粗糙 rendering）、**FreeVS** 与 **StreetCrafter**（彩色 LiDAR point projections 条件）、**GEN3C**（depth-derived 3D cache renderings）、**ReCamDriving**（source-video conditioning + camera trajectories + target 3DGS renderings）（`L481-L494`）。
- **WOD 设置**（`L495-L500 / p.5`；Table 1 `p.6`）：**20 diverse scenes** from **Waymo Open Dataset test split**；横移从 subtle **1m** 到 large **3m**（Table 列 ±1m/±3m）；short **50 frames (nearly 5s)**，long **152 frames (nearly 15s)**。Table 2 是独立效率设置：**121 frames (12s)**，不是152/50，见 §5.3。
- **指标**（`L536-L544`）：FID、FVD、IQ 为 visual quality；NTA-IoU 为 target-view agent 几何对齐，NTL-IoU 为 target-view lane 对齐，按 DriveDreamer4D 计算；CLIP-V 为 frame-wise CLIP similarity 测跨视角语义一致，按 ReCamDriving。FID/FVD/IQ均以↓/↓/↑为方向；NTA/NTL/CLIP-V ↑。
- **缺测**：ReCamDriving long rows omitted，因固定 temporal positional embeddings 无法生成超出支持窗（`L547-L550`）；其 short rows保留。没有给 task-specific fine-tuned baselines、CI 或 significance。

### 5.2 Table 1：WOD 质量—一致性主结果（`paper.txt:L502-L531 / p.6 Table 1`）

**关键最好数字（Ours 行）**：

- Short ±1m：FID **23.85**、FVD **230.74**、IQ **70.25**、NTA **0.562**、CLIP-V **94.73** 最优；NTL **52.88** 略低于 Difix3D+ 的 **52.92**（`L512-L520`）。
- Short ±3m：FID **35.84**、IQ **70.27**、NTA **0.526**、NTL **52.84**、CLIP-V **92.58** 表内最好；**FVD 466.40 高于 ReCamDriving 374.28，非最佳**（`L512-L520`）。
- Long ±1m：Ours FID **13.56**、FVD **129.08**、IQ **69.69**、NTA **0.594**、NTL **51.25**、CLIP-V **94.76**，六项为表内最好；ReCamDriving未列（`L524-L531`）。
- Long ±3m：Ours FID **20.17**、FVD **227.25**、IQ **69.70**、CLIP-V **92.78** 最好；Difix3D+ NTA **0.571** 高于 Ours **0.563**，NTL **51.40** 高于 Ours **51.32**。正文仅明说 Difix 的 NTL 略高，未单独指出此 NTA 例外（`L529-L531,L554-L556`；本档表值核对）。
- **模型尺度标注**：Table 1 只写 Ours；其四组数值与 Table S2 **14B Distilled 4 NFE** 行全部相同（`L520,L531,L1430,L1436`），故后续可将 Table 1 Ours 识别为 14B 四步配置；Table 1 自身未明示尺度/步数。

### 5.3 Table 2：效率与质量 trade-off（`paper.txt:L560-L587 / p.7 Table 2`）

- **口径**：Params 是 backbone sizes（B；1.3B/14B 等）；NFE 为 **每 generation window 的去噪网络评估次数，逐项计 classifier-free guidance branches**；Time 为 **121帧(12s)** 生成，**NVIDIA H20 GPU**，**excluding VAE encoding and decoding**（`L560-L565`）。
- **重点**：
  - Ours-1.3B、**2 NFE**：25.00s，FID16.84，FVD159.86；相对 FreeVS 两指标均好；相对 StreetCrafter FID 更好（16.84 vs24.57），FVD略差（159.86 vs153.34，约+4.25%），时间约 **33×** 快（824.61/25.00=32.98）（`L567-L581`）。
  - Ours-1.3B、**4 NFE**：46.74s，FID **15.78**、FVD **147.46**，表内好于全部基线（基线最好 FID18.64、FVD153.34），仍比多数快（ReCamDriving 1576.58s，StreetCrafter824.61s）。
  - Ours-1.3B、**1 NFE**：14.35s，FID25.16、FVD222.01，两指标胜过 GEN3C（36.72/434.47）且 substantially lower runtime（`L584-L586`）；但1步不是表内绝对FID/FVD最佳。
  - Ours-14B、**4 NFE**：269.94s，FID **14.88**、FVD **135.89**，为全表 listed configurations 最佳两项质量指标；1/2 NFE 分别为 FID23.72/18.61、FVD219.28/183.70（`L574-L576`）。所以“1–4步高保真”是质量—效率前沿，不是每一步都击败全部对照。

### 5.4 Table 3：内部 55s 长时（`paper.txt:L612-L654 / p.7 Table 3`）

- **协议**：内部数据集 **15** 条独立 front-view sequences；valid trajectories 左/右横移 **2m** 后返回原轨迹；完整 **55 seconds**；**所有 generative models 都用 pretrained checkpoints，未在 internal dataset 上训练或微调**；FID/FVD 在生成序列上计算，**排除最初10帧**（`L635-L642`）。
- **基线**：Epona 与 HorizonDrive；前者解耦 temporal dynamics 与视觉生成并整合轨迹预测，后者用 scheduled rollout recovery + teacher rollout DMD（`L607-L634`）。
- **结果**：Ours(14B) 左2m-return FID **23.08**/FVD **112.74**，右2m-return FID **24.67**/FVD **125.97**，大幅低于 Epona/HorizonDrive 两指标（全表见 §5.6）。这些是作者自述定量优势；内部数据分布、采集、FID/FVD特征细节未公开。
- Fig 5 定性展示 5/20/41/55s，作者称 Ours 保持结构与细节而其他方法随时间显现伪影（`L625-L629`）。这是定性辅助，不是另一个定量表。

### 5.5 Table 4 与 Table 5：消融（`paper.txt:L655-L750 / pp.7–8`）

**Table 4 Reference conditioning**（`L699-L702`）：Disabled FID68.32/FVD669.03/CLIP-V83.59/NTL63.72；Enabled(Ours) FID**32.23**/FVD**377.57**/CLIP-V**91.23**/NTL**73.75**。作者据此称参考条件持续改善视觉质量与时间一致，提供互补外观/场景信息（`L656-L698`）。但表未给具体 subspace/horizon/shift/checkpoint/NFE，Enabled 的 FID32.23 不是 Table1 Ours 的23.85，不能把二者当作同一评测点。

**Table 5 Distillation strategy**（`L718-L750`）：**17 challenging WOD scenes**、随机横移 **3–4m**、评前 **114** 与 **190** 帧；Prefix sampling=只用 **initial three-window rollout**；Extended=含 prefix 之后段；Joint=把 **three consecutive windows** 一起监督（`L718-L723`）。`[表值]`最终 **Ours=PSR + Extended + Joint** 两项时域三指标全表最佳：114帧 FVD **595.76**/CLIP-V **88.09**/NTA **0.430**；190帧 FVD **420.15**/CLIP-V **87.16**/NTA **0.478**（`L730-L734`）。

**必须保留的 NTA 非单调性**（`L730-L739`；本档核对）：

- 114帧：After PSR **0.418** → Prefix-only DMD **0.422** ↑ → Window-wise DMD **0.415** ↓ → Joint full Ours **0.430** ↑。
- 190帧：After PSR **0.470** → Prefix-only **0.477** ↑ → Window-wise **0.473** ↓ → Ours **0.478** ↑。
- 原文明说 Window-wise DMD 比 Prefix-only “improves FVD and CLIP-V … but reduces NTA”；即视觉/时间分布分数改善不保证几何 NTA。另一方面 Window-wise 的 FVD/CLIP 确实两时域都优于 Prefix-only（114：601.44<619.80、87.93>87.66；190：461.13<489.12、87.01>86.89）。
- 原文其他结论表值可核：CD Init+DMD 替换为 PSR 初始化后，两时域 FVD降、CLIP-V升、NTA升；Prefix-only DMD 比 After PSR 三项全面改善；Joint Ours 比 Window-wise 三项全面改善（`L707-L745`）。CLIP-V 从114到190的下降：After PSR 85.21→81.45（−3.76），Ours 88.09→87.16（−0.93），支持作者“smaller decline / reduced appearance drift over longer rollouts”（`L744-L746`）。
- Fig 6：左称 CD Init 低步模糊、PSR 一步仍锐；右为 steps–FID 曲线，有 S1 direct/S1 50-step reference 等标签（`L689-L692`）。Fig 7 是策略定性比较（`L693-L696,L741-L744`）。两图无原始数值表，不能读出精确曲线点。

### 5.6 主实验表全量数值转录

以下由同目录 JSON 的数值生成，避免手工抄录误差；每行方向按表头。所有数值来自 `paper.txt` 对应表；“–/未列”不填入臆测值。

#### Table 1 全量 | WOD 质量与一致性

来源：`paper.txt:L502-L531 / p.6 Table 1`。方法类别：优化=优化重建，扩散=扩散式。

**Table 1 · Short (50 frames) · lateral shift ±1m**

| 方法 | 类别 | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EmerNeRF | 优化 | 33.19 | 283.63 | 52.94 | 0.442 | 51.09 | 94.07 |
| Street Gaussians | 优化 | 42.48 | 561.24 | 63.03 | 0.537 | 49.86 | 91.23 |
| FreeVS | 扩散 | 31.72 | 321.5 | 61.58 | 0.537 | 52.62 | 89.22 |
| StreetCrafter | 扩散 | 30 | 273.87 | 59.9 | 0.557 | 52.26 | 92.31 |
| Difix3D+ | 扩散 | 29.63 | 314.67 | 70.1 | 0.56 | 52.92 | 91.31 |
| GEN3C | 扩散 | 46.55 | 488.37 | 55.39 | 0.38 | 50.71 | 90.93 |
| ReCamDriving | 扩散 | 26.62 | 245.95 | 65.94 | 0.548 | 52.54 | 94.34 |
| Ours | 扩散 | 23.85 | 230.74 | 70.25 | 0.562 | 52.88 | 94.73 |

**Table 1 · Short (50 frames) · lateral shift ±3m**

| 方法 | 类别 | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EmerNeRF | 优化 | 48.64 | 598.81 | 49.78 | 0.348 | 50.43 | 91.33 |
| Street Gaussians | 优化 | 92.38 | 1115.65 | 60.95 | 0.483 | 48.35 | 85.13 |
| FreeVS | 扩散 | 41.29 | 556.97 | 61.97 | 0.522 | 52.62 | 86.96 |
| StreetCrafter | 扩散 | 41.64 | 522.34 | 60.24 | 0.501 | 52.39 | 90.02 |
| Difix3D+ | 扩散 | 41.05 | 542.9 | 69.7 | 0.525 | 52.71 | 89.39 |
| GEN3C | 扩散 | 59.47 | 683.1 | 54.93 | 0.276 | 49.46 | 89.21 |
| ReCamDriving | 扩散 | 37.01 | 374.28 | 66.04 | 0.524 | 51.3 | 92.01 |
| Ours | 扩散 | 35.84 | 466.4 | 70.27 | 0.526 | 52.84 | 92.58 |

**Table 1 · Long (152 frames) · lateral shift ±1m**

| 方法 | 类别 | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EmerNeRF | 优化 | 20.38 | 178.23 | 52.92 | 0.499 | 49.82 | 94.41 |
| Street Gaussians | 优化 | 23.87 | 351.25 | 62.27 | 0.557 | 49.06 | 92.19 |
| FreeVS | 扩散 | 19.23 | 161.55 | 60.6 | 0.577 | 51.07 | 89.05 |
| StreetCrafter | 扩散 | 18.25 | 143.09 | 59.54 | 0.593 | 50.86 | 92.43 |
| Difix3D+ | 扩散 | 17.84 | 156.29 | 69.08 | 0.592 | 51.23 | 91.66 |
| GEN3C | 扩散 | 34.96 | 409.12 | 56.41 | 0.438 | 49.81 | 90.73 |
| Ours | 扩散 | 13.56 | 129.08 | 69.69 | 0.594 | 51.25 | 94.76 |

**Table 1 · Long (152 frames) · lateral shift ±3m**

| 方法 | 类别 | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EmerNeRF | 优化 | 30.07 | 412.38 | 50.11 | 0.424 | 49.42 | 91.97 |
| Street Gaussians | 优化 | 61.73 | 827.07 | 60.33 | 0.503 | 47.93 | 87.15 |
| FreeVS | 扩散 | 24.85 | 274.22 | 61.25 | 0.561 | 51.16 | 86.81 |
| StreetCrafter | 扩散 | 24.85 | 264.11 | 59.8 | 0.561 | 50.95 | 90.2 |
| Difix3D+ | 扩散 | 24.22 | 259.13 | 69.62 | 0.571 | 51.4 | 89.79 |
| GEN3C | 扩散 | 44.9 | 537.61 | 55.74 | 0.307 | 49 | 88.86 |
| Ours | 扩散 | 20.17 | 227.25 | 69.7 | 0.563 | 51.32 | 92.78 |

注：long 两块的 ReCamDriving 在原表未报告（固定时间位置嵌入不支持超出原时间窗，`paper.txt:L547-L550`；Table S1 caption `L1369-L1370`）。

#### Table 2 全量 | 效率与质量（121 frames / 12s，NVIDIA H20，时间排除 VAE）

来源：`paper.txt:L560-L576 / p.7 Table 2；说明 L577-L587`。

| 方法 | Params/backbone (B) | NFE↓ | Time (s)↓ | FID↓ | FVD↓ |
| --- | --- | --- | --- | --- | --- |
| FreeVS | 1.5 | 50 | 188.42 | 56.12 | 168.74 |
| StreetCrafter | 1.5 | 100 | 824.61 | 24.57 | 153.34 |
| GEN3C | 7 | 70 | 1122 | 36.72 | 434.47 |
| ReCamDriving | 1.3 | 50 | 1576.58 | 18.64 | 164.39 |
| Ours-1.3B | 1.3 | 1 | 14.35 | 25.16 | 222.01 |
| Ours-1.3B | 1.3 | 2 | 25 | 16.84 | 159.86 |
| Ours-1.3B | 1.3 | 4 | 46.74 | 15.78 | 147.46 |
| Ours-14B | 14 | 1 | 70.71 | 23.72 | 219.28 |
| Ours-14B | 14 | 2 | 137.37 | 18.61 | 183.7 |
| Ours-14B | 14 | 4 | 269.94 | 14.88 | 135.89 |

#### Table 3 全量 | 内部数据完整55s（左/右2m返回）

来源：`paper.txt:L612-L654 / p.7 Table 3；设置 L635-L642`。15条独立前视序列；全部预训练权重且未在内部数据训练/微调；指标排除最初10帧。

| 方法 | Left 2m return FID↓ | Left FVD↓ | Right 2m return FID↓ | Right FVD↓ |
| --- | --- | --- | --- | --- |
| Epona | 214.97 | 2267.75 | 170.93 | 1392.92 |
| HorizonDrive | 92.29 | 616.03 | 100.33 | 545.58 |
| Ours (14B) | 23.08 | 112.74 | 24.67 | 125.97 |

#### Table 4 全量 | 参考图像条件消融

来源：`paper.txt:L699-L702, discussion L655-L698 / p.8 Table 4`。

| 设置 | FID↓ | FVD↓ | CLIP-V↑ | NTL↑ |
| --- | --- | --- | --- | --- |
| Disabled | 68.32 | 669.03 | 83.59 | 63.72 |
| Enabled (Ours) | 32.23 | 377.57 | 91.23 | 73.75 |

#### Table 5 全量 | 蒸馏三轴消融（17 challenging WOD scenes，shift 3–4m）

来源：`paper.txt:L718-L750 / p.8 Table 5`。Prefix=仅初始三窗；Extended=还含之后的自生成 rollout 段；Joint=联合监督三连续窗。

| Setting | Init. | Rollout sampling | DMD supervision | 114帧 FVD↓ | 114帧 CLIP-V↑ | 114帧 NTA↑ | 190帧 FVD↓ | 190帧 CLIP-V↑ | 190帧 NTA↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CD Init + DMD | CD Init | Extended | Joint | 684.49 | 83.92 | 0.423 | 523.42 | 83.8 | 0.471 |
| After PSR | PSR | – | – | 656.08 | 85.21 | 0.418 | 528.63 | 81.45 | 0.47 |
| Prefix-only DMD | PSR | Prefix | Joint | 619.8 | 87.66 | 0.422 | 489.12 | 86.89 | 0.477 |
| Window-wise DMD | PSR | Extended | Window-wise | 601.44 | 87.93 | 0.415 | 461.13 | 87.01 | 0.473 |
| Ours | PSR | Extended | Joint | 595.76 | 88.09 | 0.43 | 420.15 | 87.16 | 0.478 |

#### Table S1 全量 | WOD 相机轨迹精度（MegaSaM估计）

来源：`paper.txt:L1367-L1383 / p.14 Supp p.3 Table S1；度量与讨论 L1392-L1410`。RErr单位度↓，TErr单位米↓，不做scale fitting。

**Table S1 · Short (50 frames)**

| 方法 | ±1m RErr↓ | ±1m TErr↓ | ±3m RErr↓ | ±3m TErr↓ |
| --- | --- | --- | --- | --- |
| StreetCrafter | 0.55 | 9.439 | 0.566 | 9.672 |
| Difix3D+ | 0.502 | 9.485 | 0.729 | 10.956 |
| ReCamDriving | 0.403 | 12.943 | 0.93 | 13.011 |
| Ours | 0.323 | 7.601 | 0.46 | 7.886 |

**Table S1 · Long (152 frames)**

| 方法 | ±1m RErr↓ | ±1m TErr↓ | ±3m RErr↓ | ±3m TErr↓ |
| --- | --- | --- | --- | --- |
| StreetCrafter | 1.022 | 28.518 | 0.894 | 27.133 |
| Difix3D+ | 0.803 | 30.103 | 0.887 | 31.269 |
| Ours | 0.491 | 25.109 | 0.592 | 22.764 |

#### Table S2 全量 | 14B：150 NFE vs 4/2/1 NFE（WOD）

来源：`paper.txt:L1420-L1438 / p.15 Supp p.4 Table S2；讨论 L1504-L1519`。NFE逐项计CFG分支；Undistilled=150 NFE，Distilled=4/2/1 NFE。

**Table S2 · Short (50 frames) · lateral shift ±1m**

| Model | NFE↓ | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Undistilled | 150 | 19.99 | 151.51 | 69.35 | 0.564 | 52.76 | 95.09 |
| Distilled | 4 | 23.85 | 230.74 | 70.25 | 0.562 | 52.88 | 94.73 |
| Distilled | 2 | 28.42 | 309.37 | 71.08 | 0.556 | 52.89 | 94.07 |
| Distilled | 1 | 34.21 | 365.54 | 71.69 | 0.547 | 53.16 | 93.44 |

**Table S2 · Short (50 frames) · lateral shift ±3m**

| Model | NFE↓ | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Undistilled | 150 | 35.42 | 343.75 | 69.59 | 0.531 | 52.87 | 92.79 |
| Distilled | 4 | 35.84 | 466.4 | 70.27 | 0.526 | 52.84 | 92.58 |
| Distilled | 2 | 38.04 | 525.02 | 70.85 | 0.538 | 52.89 | 92.01 |
| Distilled | 1 | 42.4 | 545.46 | 71.37 | 0.529 | 53.17 | 91.42 |

**Table S2 · Long (152 frames) · lateral shift ±1m**

| Model | NFE↓ | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Undistilled | 150 | 12.08 | 103.41 | 68.84 | 0.598 | 51.16 | 94.58 |
| Distilled | 4 | 13.56 | 129.08 | 69.69 | 0.594 | 51.25 | 94.76 |
| Distilled | 2 | 17.12 | 176.24 | 70.5 | 0.582 | 51.3 | 94.23 |
| Distilled | 1 | 22.01 | 211.9 | 71.25 | 0.587 | 51.62 | 93.77 |

**Table S2 · Long (152 frames) · lateral shift ±3m**

| Model | NFE↓ | FID↓ | FVD↓ | IQ↑ | NTA-IoU↑ | NTL-IoU↑ | CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Undistilled | 150 | 21.23 | 208 | 68.97 | 0.566 | 51.4 | 92.24 |
| Distilled | 4 | 20.17 | 227.25 | 69.7 | 0.563 | 51.32 | 92.78 |
| Distilled | 2 | 22.83 | 263.73 | 70.29 | 0.575 | 51.34 | 92.22 |
| Distilled | 1 | 26.62 | 289.08 | 71.6 | 0.565 | 51.6 | 91.73 |

#### Table S3 全量 | 合成 XLD，不 fine-tune

来源：`paper.txt:L1451-L1462 / p.15 Supp p.4 Table S3；讨论 L1411-L1450`。

| 方法 | 类别 | 1m PSNR↑ | 1m LPIPS↓ | 2m PSNR↑ | 2m LPIPS↓ | 4m PSNR↑ | 4m LPIPS↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Instant-NGP | NeRF-based | 23.44 | 0.346 | 22.37 | 0.386 | 20.95 | 0.443 |
| NeRFacto | NeRF-based | 23.49 | 0.314 | 21.64 | 0.379 | 20.82 | 0.412 |
| 3DGS | Gaussian-based | 23.26 | 0.334 | 22.01 | 0.396 | 19.17 | 0.46 |
| GaussianPro | Gaussian-based | 22.61 | 0.338 | 21.26 | 0.383 | 18.75 | 0.445 |
| Ours | diffusion | 25.56 | 0.211 | 23.74 | 0.223 | 21.86 | 0.265 |

#### Table S4 全量 | 公开 nuScenes 18s shift-and-return

来源：`paper.txt:L1493-L1501 / p.15 Supp p.4 Table S4；protocol L1463-L1492`。20 held-out scenes；46 scene–trajectory pairs；FID/FVD对 recorded source-view reference distribution。

| 方法 | Left 1m FID↓ | Left 1m FVD↓ | Left 3m FID↓ | Left 3m FVD↓ | Right 1m FID↓ | Right 1m FVD↓ | Right 3m FID↓ | Right 3m FVD↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Epona | 93.58 | 1178.99 | 102.84 | 1418.24 | 76.88 | 927.72 | 69.26 | 885.53 |
| HorizonDrive | 74.86 | 844.27 | 71.31 | 798.48 | 47.45 | 532.72 | 49.29 | 525.48 |
| Ours | 23.48 | 320.26 | 33.68 | 574.95 | 18.13 | 292.67 | 24.82 | 430.7 |

#### Table S5 全量 | Stage 1联合引导权重（表内仅Waymo/nuScenes）

来源：`paper.txt:L1534-L1542 / p.16 Supp p.5 Table S5；讨论 L1520-L1533`。Text CFG只放大text residual但保留geometric inputs；其余行两路guidance。

| Setting | w_text | w_g | Waymo FVD↓ | Waymo CLIP-V↑ | nuScenes FVD↓ | nuScenes CLIP-V↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Text CFG | 3 | – | 612.38 | 88.02 | 282.33 | 87.62 |
| Joint | 1 | 2 | 404.95 | 90.49 | 201.97 | 90.06 |
| Joint | 2 | 1 | 382.98 | 91.34 | 194.58 | 90.2 |
| Ours | 2 | 1.5 | 368.83 | 91.26 | 187.69 | 90.31 |


---

## 6. 附录额外定量、相机与合成数据（App. D–E，Table S1–S5）

### 6.1 D.1 相机轨迹精度（`paper.txt:L1392-L1410 / p.14 Table S1`）

- **评估方式**：用 **MegaSaM + known camera intrinsics** 从生成视频估相机位姿；50与152帧分别处理；估计与目标轨迹各相对自己的第一帧表达，并在余下帧计误差（`L1393-L1398`）。
- **度量**：RErr = corresponding rotations 的平均测地距离，单位**度**；TErr = corresponding camera centers 的平均欧氏距离，单位**米且不做 scale fitting**（`L1399-L1402`）。所以这是“生成视频可否被独立位姿估计器恢复出规定相对运动”的代理，不是对真实新轨迹的地面真值直接测。未报估计器失败率/不确定性。
- **结果**：Ours 在两长度×两横移所有格 RErr/TErr 最低：short ±1m **0.323°/7.601m**，±3m **0.460°/7.886m**；long ±1m **0.491°/25.109m**，±3m **0.592°/22.764m**（`L1371-L1383`）。ReCamDriving 只评 short，因不支持152帧（`L1369-L1370`）。
- **声称下降核对**：152帧 ±1m 相对每指标最强基线 RErr降 **38.9%**、TErr降 **12.0%**；±3m RErr降 **33.3%**、TErr降 **16.1%**（`L1403-L1410`）。本档复算一致，见 §10；最佳基线各指标不同：±1m RErr基线 Difix3D+0.803°、TErr基线 StreetCrafter28.518m；±3m RErr基线 Difix3D+0.887°、TErr基线 StreetCrafter27.133m。

### 6.2 D.2 合成 XLD 新视角质量（`paper.txt:L1411-L1462 / pp.14–15 Table S3`）

- **协议**：在 **synthetic XLD** 上评估，**不做 fine-tuning**；与 Instant-NGP、NeRFacto（NeRF类）及 3DGS、GaussianPro（Gaussian类）比较，对 GT target-view images 计算 PSNR↑与 LPIPS↓（`L1411-L1416,L1451-L1454`）。
- **结果**：Ours 三偏移全部 PSNR最高/LPIPS最低：1m **25.56 / 0.211**；2m **23.74 / 0.223**；4m **21.86 / 0.265**（`L1462`）。相对各偏移最强基线，PSNR高 **2.07 / 1.37 / 0.91 dB**；LPIPS相对降 **32.8% / 41.2% / 35.7%**（`L1439-L1445`）；本档核算一致。作者承认 lateral offset 增大性能下降，但仍保优势，且称无需 dataset-specific fine-tuning 可迁到合成驾驶场景（`L1445-L1450`）。未报 Ours 尺度、NFE 或具体 XLD 轨迹数。

### 6.3 D.3 公开 nuScenes 的18s长时（`paper.txt:L1463-L1501 / p.15 Table S4`）

- **协议**：nuScenes **validation split** 的 **20 held-out scenes** 之前视相机视频；**46 scene–trajectory pairs**；四 maneuvers：左/右横移 **1m或3m** 后回 source trajectory；三种方法对相同 pairs 生成 **18 seconds**（`L1467-L1477,L1493-L1497`）。
- **基线权重**：Epona/HorizonDrive 用 **released nuScenes-trained checkpoints** 与 native conditioning interfaces（`L1475-L1477`）。本表未重述 DriveRender checkpoint/尺度/步数；附录 C 表明训练集合包含700条 nuScenes **训练**序列，故不能称此表 Ours 是 nuScenes zero-shot。
- **度量**：以记录源视角视频作为 reference distribution；对单帧算 FID，对18s rollout 的 **non-overlapping clips** 算 FVD（`L1477-L1480`）。四类 shift 中 Ours 两指标都最低（`L1481-L1483,L1497-L1501`）：L1 **23.48/320.26**；L3 **33.68/574.95**；R1 **18.13/292.67**；R3 **24.82/430.70**（顺序 FID/FVD）。
- 作者观察：随 lateral displacement 增大，对 HorizonDrive 的 **FID advantage remains substantial**，但左右两向的 **relative FVD advantage narrows**（`L1483-L1486`）。Fig S1 末帧可辨 white vehicle/roadside buildings 是定性补充（`L1486-L1492,L1591-L1594`）。

### 6.4 E：采样预算消融与联合引导权重（`paper.txt:L1502-L1542 / pp.15–16`）

**A. Table S2：14B 采样预算**（`L1420-L1438,L1504-L1519`）

- 比较 **undistilled 14B 150 NFE** 与 distilled 14B **4/2/1 NFE**；四个 WOD 设置（short50/±1、±3；long152/±1、±3），每格 FID/FVD/IQ/NTA/NTL/CLIP-V 全表见 §5.6。NFE 逐项计 CFG branch（`L1420-L1422`）。
- **核心报告**：150→4 = **37.5×** 去噪评估削减（150/4=37.5）。4 NFE 在四设置是蒸馏变体中最低 FID/FVD；±3m 下 short FID almost match undistilled **35.84 vs35.42**（略差0.42），long FID **20.17 vs21.23** 更好（`L1504-L1514`）。
- **取舍不要省略**：4 NFE 相对未蒸馏教师的 FID/FVD在 short±1（23.85 vs19.99；230.74 vs151.51）、short±3 FVD（466.40 vs343.75）、long±1（13.56 vs12.08；129.08 vs103.41）、long±3 FVD（227.25 vs208.00）回退；只有少数如 ±3 short FID接近、long±3 FID改善。2/1 NFE 相对4 NFE两指标继续变差。作者称 **2与1 NFE在全部四设置 IQ与NTL-IoU 都高于150 NFE教师**，且 **1 NFE 这两指标全表最高**（`L1513-L1519`）。**表值核对**：1 NFE 的 IQ/NTL 四格都高于参考并最高；2 NFE 的 IQ 四格都高于参考，但 long±3m、2 NFE 的 NTL-IoU **51.34 低于 undistilled 的 51.40**（差0.06），是作者“both/all”总括的一处轻微表文不一致，其余三设置确高于参考（`L1435-L1438`；见 §9 A19、§10 CT4）。正因如此，蒸馏的目标并非使每个分布保真指标单调提升，而是低NFE下保持总体质量并强化多数感知/对齐指标。

**B. Table S5：Stage 1 guidance formulation**（`L1520-L1542`）

- 对照：**Text CFG (3.0,–)** 保留 geometry inputs 但只放大 text residual；**Joint** 同时使用 text与 geometry guidance directions。表中 $w_t,w_g$ 为两路权重，结果：
  - Text CFG (3.0,–)：Waymo FVD612.38、CLIP-V88.02；nuScenes FVD282.33、CLIP-V87.62。
  - Joint (1.0,2.0)：404.95/90.49；201.97/90.06。
  - Joint (2.0,1.0)：382.98/91.34；194.58/90.20。
  - **Ours (2.0,1.5)：368.83/91.26；187.69/90.31**（`L1537-L1542`）。
- 原文称相对 Text CFG，Ours降FVD **39.8%、33.5%、34.9%**（Waymo、nuScenes、**ArgoVerse2**）并提高 frame-aligned CLIP-V（`L1525-L1528`）。前两降幅由表值复算吻合；**Table S5 只列 Waymo/nuScenes，无 ArgoVerse2 数值**，第三降幅及 “lowest FVD on all benchmarks” 中的第三数据集不可从表核验，见 A8。
- 权重趋势：joint variants 从 (1.0,2.0)→(2.0,1.0) 两数据集 FVD、CLIP-V 均改善；继续将 $w_g$ 调到1.5得表内最低 FVD，Waymo CLIP略降0.08（91.34→91.26），nuScenes CLIP反而升0.11（90.20→90.31），故作者称 minimal CLIP trade-off 基本是就 Waymo/总体趋势而言（`L1529-L1533`；表值核对）。

---

## 7. 附录定性可视化与 60 秒说法的准确口径（App. F）

> 这一整节是 **qualitative visualizations**，不是新增定量表，也没有人评均值/显著性。可用作说明作者展示的现象，不可写成“已定量证明”。

- **F.1 Temporal Consistency Across Methods**（`paper.txt:L1544-L1554 / p.16`；Fig S2图注 `L1612-L1615 / p.18`）：对两条长达 **20s** 的驾驶轨迹在 start/middle/end 比较本方法与全部基线。作者描述 SCENE013 中本方法车道标线在接近路口随镜头变化仍连续、前车最后视图轮廓清楚；SCENE047 本方法从树荫驶入阳光时保持路面树影，而部分基线在相应 views 给路面亮斑/条纹。Fig S2 标注部分基线 **“Unsupported”/“Beyond supported sequence length”**，说明并非每个基线都能产生全部20s端点；这是定性样例，不能据此给各方法20s总体排名。
- **F.2 High-Fidelity Rendering in 1–4 Denoising Steps**（`L1555-L1560 / p.16`；Fig S3图注 `L1622-L1623 / p.19`）：四个驾驶场景、相同 **3m lateral shift**，对比1与4步（也展示2步）；作者称1步与4步结果的 lane markings、vehicle outlines、roadside trees 视觉相近，强调一步也可综合高保真新视角。没有该图的PSNR/LPIPS/FID数字，也未在该段说明四个场景来自哪套数据。
- **F.3 Long-Horizon Novel View Synthesis**（`L1561-L1572 / p.16`；Fig S4图注 `L1640-L1641 / p.20`）：评估 **60-second sequences from our internal driving dataset**，四场景：接近信号交叉口、弯路、分隔高速、临停车辆城市街。作者抽样称生成视图跟随变化道路布局并保留可辨特征（弯路护栏、城市街成排停车）；措辞是 “These examples suggest that our method can preserve … over a 60-second horizon”。**只有内部数据、四例、定性图；没有60s公开定量、FID/FVD表或统计用户研究。**

**长时证据分层（最容易被误引）**：

| 时长/范围 | 数据 | 证据类型 | 来源 |
|---|---|---|---|
| 50≈5s、152≈15s | WOD 20 scenes；short/long | FID/FVD/IQ/NTA/NTL/CLIP-V 定量 | `L495-L500,L502-L531 / p.6 Table1` |
| 12s、121帧 | WOD efficiency subset | NFE/time/FID/FVD定量，非同一长度 | `L560-L576 / p.7 Table2` |
| 18s | nuScenes val 20 held-out、46 pairs | FID/FVD定量；FigS1定性 | `L1463-L1501 / p.15 TableS4` |
| up to20s | 两条示例轨迹 | 仅定性 FigS2 | `L1544-L1554,L1612-L1615` |
| **55s** | **内部**15条前视序列、左右2m return | 定量FID/FVD（排除首10帧） | `L612-L654 / p.7 Table3` |
| **60s** | **内部**四场景 | **仅定性FigS4** | `L1561-L1572,L1640-L1641` |

另外 Fig 1 overview 的 “1–4 denoising steps”“up to60 seconds”“质量–效率 trade-off”是总览宣传图（`L8-L65 / p.1`），读具体证据要回到 Table 2/3/S2 与 Fig S4，不能用 overview 替代协议。Sec 5 Conclusion 的总括也属作者结论（`L751-L769 / pp.8–9`）；Sec 6 仅声明用 ChatGPT 做英文润色、作者审校负责（`L770-L774`），不提供方法证据。

---

## 8. 关键结论：可以引用什么、不能过度引用什么

1. **核心研究问题是同时保真、长时一致、计算高效**，而非单纯图像质量。三挑战分别对应 scene fidelity、long-horizon consistency、rendering efficiency（`paper.txt:L120-L133 / p.2`）。方法把几何/参考锚点贯穿到蒸馏与 rollout，这是最有辨识度的设计。
2. **最扎实的可引用定量点（作为 paper-reported）**：
   - Table 1：short ±1 Ours FID23.85/FVD230.74；short ±3 FID35.84；long ±1 FID13.56/FVD129.08；long ±3 FID20.17/FVD227.25；并在多数但不全指标最好（`L512-L531 / p.6 Table1`）。
   - Table 2：Ours-1.3B 2 NFE 25.00s/FID16.84/FVD159.86；1.3B 4 NFE 46.74s/15.78/147.46；14B 4 NFE 269.94s/14.88/135.89（H20、121帧12s、不含VAE）（`L566-L576 / p.7 Table2`）。
   - 内部55s Table3 Ours14B 23.08/112.74、24.67/125.97；nuScenes18s TableS4四类全部最低（`L612-L617,L1497-L1501`）。
   - 对照 guidance 权重 TableS5：Waymo/nuScenes FVD368.83/187.69、CLIP91.26/90.31；TableS3 XLD三偏移PSNR25.56/23.74/21.86、LPIPS0.211/0.223/0.265（`L1462,L1537-L1542`）。
3. **机制结论的支持强度**：
   - coverage-aware warping + reference conditioning 有定性 Fig3/4 与 Table4消融，Table4差幅大（FID68.32→32.23），但单表没有完整协议；不能把去掉参考后的差全部因果归给 Plücker rays，因为“reference images”是组合干预（图像+rays+相机），没有单独拆 rays。
   - 蒸馏三阶段的组件作用有 Table5/S5/S2：最终 Ours 在 Table5 两 horizon×三指标最好；但 NTA 非单调、S2 保真指标对未蒸馏教师有回退、S5 Argo 数字缺表。因此“每个模块在每项指标都提升”不成立，“总体设计在报告设置更优”成立。
4. **效率结论要带协议**：1–4步的 NFE 是每窗、计 guidance branches；Ours蒸馏后单次评估所以 NFE=步数，未蒸馏教师150 NFE很可能50步×3评估（本档推断）；时间不含VAE，不能直接与含VAE端到端系统或不同硬件比较。约33×快对应 StreetCrafter 824.61s / Ours-1.3B2NFE25.00s ≈32.98；FVD是略差4.25%的 comparable，而非更优。
5. **泛化/长时结论**：没有公开60s定量；内部55s、公开nuScenes18s、合成XLD是三个不同证据层；TableS1位姿精度依赖MegaSaM估计器；TableS3未明示模型尺度；TableS4 Ours并非声明zero-shot。
6. **复现成熟度**：论文把数据、dropout、LR、阶段步数写到较细，但 PSR 2→1量、低层网络/噪声细节、rollout采样分布、代码与误差条缺失；本档能作为**忠实论文解读和待复现规格证据**，不能作为“代码已验证/独立复现成功”的证明。

---

## 9. 疑点、未报告项与边界清单

| ID | 疑点/缺口 | 论文说了什么、为何重要 | 证据 |
|---|---|---|---|
| **A1** | **PSR 2→1 训练量未明** | B.2需32→16→8→4→2→1；C只明列32/16/8/4 each 1,000 steps，joint800、lr5e-6。无2→1的数字，不能假定最终1-step也用1000；32等标签按teacher还是student budget也未显式编码 | `paper.txt:L1223-L1248,L1350-L1361` |
| **A2** | **无代码实现证据** | 本档仅据论文；逐层维度、patchify核/stride、VAE空间压缩、噪声schedule、精确损失/扰动公式缺失。不能以论文公式替代官方实现验证 | `L1121-L1201,L1286-L1385` |
| **A3** | **Table2 121帧/12s与时间口径** | 单张H20、121 frames(12s)、排除VAE enc/dec；未写fps/尾块/重叠、Time是否整段总时长，未说明是否含几何构建/文本编码/后处理，无显存/多seed/CI。121帧也不能直接从 $L_z=5$ 的17/20首后块序列得出，切窗细节未报 | `L560-L576,L1158-L1169` |
| **A4** | **1.3B/14B参数量与各表模型归属** | Params为backbone sizes（1.3/14等B），未说是否含frozen encoder/VAE；Table1 Ours只写Ours，由TableS2匹配可认为14B4NFE；Table3/S2明确14B，但Table4/5/S1/S3/S4均未明示Ours尺度，不能默认全部14B | `L560-L576,L520,L531,L612-L617,L699-L734,L1367-L1383,L1451-L1462,L1493-L1501` |
| **A5** | **NFE逐项含CFG分支** | S2 Explicitly counts each CFG branch；Unguided150=很可能50×3(推断)，Ours4=4次最终学生。NFE不是纯步数同尺度更非时间：不同网络规模、分支数、VAE/后处理造成差异 | `L560-L565,L1420-L1422,L1504-L1508` |
| **A6** | **WOD benchmark protocol不完整** | 仅20个WOD test scenes、50/152帧、±1/3m；未称官方榜单，未给场景清单、轨迹生成/采样、评测帧分布、参考集、FID/FVD backbone版本、baseline权重/调参、统计显著性或重复实验；不同表/长度绝对值不能横比 | `L495-L500,L502-L531,L536-L544,L560-L565` |
| **A7** | **例外与Table5 NTA非单调** | 承认ReCam short±3m FVD更低（374.28<466.40）；承认Difix略高NTL。表值还示Difix NTL在short±1m52.92>52.88与long±3m51.40>51.32更高，long±3m Difix NTA0.571>0.563正文没单列；Table5 Window-wise较Prefix-only NTA下降：114帧.415<.422、190帧.473<.477 | `L550-L557,L520,L529,L531,L730-L739` |
| **A8** | **ArgoVerse2缺表值** | 正文给FVD降39.8/33.5/34.9% acrossWaymo/nuScenes/ArgoVerse2，前两与表值吻合；S5表只Waymo、nuScenes，第三降幅/设置/all benchmarks不可核验 | `L1525-L1542` |
| **A9** | **点云来源与几何构造细节** | Sec3.1称Pi3X估colored point clouds；C称由LiDAR对齐predicted depth重建dense clouds；可能分别为推理脚手架/训练数据管线但未连接。M_t二值/软值、投影z-buffer/遮挡/splat、额外源帧顺序与停止条件未给 | `L250-L252,L281-L371,L1290-L1305` |
| **A10** | **参考选择/Plücker/相机嵌入细节** | 只知训练2参考、0.15联合drop；未说明如何选哪两帧/视角、推理是否固定、Plücker分量约定与坐标归一化、projection网络维度、camera embeddings构成；Eq8的m是否0起未单说 | `L387-L397,L1171-L1201,L1326-L1327,L1342-L1343` |
| **A11** | **首窗history/点云扰动精确操作与蒸馏复用** | 点云latent扰动只给prob0.5、noise interpolation coefficient0.1，无公式；“replicate initial frame and replace it with Gaussian noise prob0.8”未给方差/替换对象细节；蒸馏只明确保留GT history及same first-window history and reference dropout，text/geometry/camera各0.2与点云0.5是否沿用未逐项重述 | `L1335-L1361` |
| **A12** | **Rollout DMD训练协议缺项** | 扩展rollout总窗长/时长、随机取S=3位置分布、exit-step分布及每rollout多少监督窗、aux结构/初始化、aux额外计算成本均未报；无组件方差/CI | `L448-L468,L1249-L1285,L1362-L1385` |
| **A13** | **蒸馏保真主张范围** | S2 4NFE相比150NFE教师多格FID/FVD回退，虽IQ/NTL常更好；不应把without sacrificing fidelity解释成所有保真指标≥教师/全基线。作者附录明确报告trade-off | `L75-L90,L1429-L1438,L1504-L1519` |
| **A14** | **60s只有内部定性** | 摘要可称up to60s，但定量内部55s15序列，公开nuScenes18s；60s为内部四例FigS4，无定量。内部数据不可从论文复采 | `L63-L65,L612-L654,L1493-L1501,L1561-L1572` |
| **A15** | **跨数据集公平性/内部数据不透明** | C训练包括700 nuScenes训练序列；D.3仅说明两基线用released nuScenes-trained checkpoints，Ours权重/是否nuScenes微调未重述，不能称Ours zero-shot；D.2 XLD不fine-tune但未明示尺度/步数；内部55s只称未在内部训练/微调，采集分布不可得 | `L635-L642,L1287-L1290,L1463-L1478,L1411-L1416` |
| **A16** | **数据总数无法精确还原增广倍率** | 798×5+700×6+97×6=8772源相机槽；报告78,876 augmented≈8.99×非整数，差72于9×。未说明筛选/如何计数trajectory-camera pairs，不能猜成严格9× | `L1287-L1321` |
| **A17** | **统计稳健性材料缺** | 无随机种子/重复训练/误差棒/置信区间/显著检验/用户评分；qualitative为作者展示；Table4子集未知；S1依赖MegaSaM；S4源视频作参考分布 | `L502-L531,L560-L576,L655-L750,L1392-L1402,L1477-L1480` |
| **A18** | **小笔误/提取边界** | S2正文L1512写150-frame sequences但表是152；主文384p/480p对应附录384×672/480×832；所有视频480×832预处理与初训384×672的resize/crop未细化。paper.txt Table1个别数字粘连（如52.9291.31），本档按同一论文PDF文本层与数值列核对分列（52.92、91.31；374.28、66.04；51.40、89.79） | `L476-L478,L520,L529,L1313-L1316,L1333-L1335,L1512` |
| **A19** | **S2正文对2NFE的NTL总括有一格表值例外** | 正文称2与1 NFE都在全部四设置IQ/NTL高于150NFE参考；1NFE两项表值确成立且最高；2NFE IQ四格成立，但long±3m NTL=51.34<51.40（差0.06），其余三设置高于参考。不能悄悄用“both/all”覆盖表值 | `L1435-L1438,L1516-L1519` |

**如何把这些缺口用于后续工作**：若要建网页/图表，可用本档的协议字段、数值与不确定性标签；若要写复现代码或声称再现，先向作者/官方代码核实 A1–A3、A9–A12；若要写论文综述/竞品对比，必须同时引用 Table2口径、Table1例外、S2取舍和60s证据等级，不能只摘摘要。

---

## 10. 本档算术核对与交叉表核对

以下均为本档对论文报告值的复算，不是额外实验；JSON `arithmetic_checks` 与 `cross_table_checks` 有同一内容的结构化版本。

| 编号 | 核对 | 结果/解释 | 来源 |
|---|---|---|---|
| AC1 | $\alpha=2.0/(2.0+1.5)$ | $4/7=0.5714286$；$v_{\rm base}=4/7\,v_\psi(\varnothing,c_g)+3/7\,v_\psi(c_{\rm text},\varnothing)$，与Eq3权重定义一致 | `paper.txt:L415-L420,L1351-L1353` |
| AC2 | $S=3$、每窗 $L_z=5$ latent | $3\times5=15$，与B.2“15-latent segment”一致 | `L1249-L1253,L1324-L1327` |
| AC3 | $L_z=5$代入VAE公式 | 首块 $4L_z-3=17$帧，后续满块 $4L_z=20$帧；论文未说明评测帧数切窗细节 | `L1158-L1169` |
| AC4 | 150 NFE / 4 NFE | **37.5×**，与“37.5× reduction”完全一致 | `L1420-L1438,L1504-L1508` |
| AC5 | Undistilled 150 NFE含义 | 三评估/步×50步=150合理推断，与L415-L422三评估一致；原文没逐字写50×3，标为推断 | `L415-L422,L1429,L1504-L1508` |
| AC6 | 824.61/25.00；FVD差 | $32.9844\approx33×$；“comparable FVD”对应Ours159.86 vs StreetCrafter153.34，Ours读数高6.52，即相对基线+4.25%，并非更低 | `L567-L573,L579-L582` |
| AC7 | 相机槽总数 vs78,876 | 8772源槽；$78876/8772=8.99179$，约8.99×，非整数倍；论文未解释映射 | `L1287-L1290,L1320-L1321` |
| AC8 | S5降幅 | Waymo $(612.38-368.83)/612.38=39.766\%\to39.8\%$；nuScenes $(282.33-187.69)/282.33=33.519\%\to33.5\%$，吻合正文；ArgoVerse2的34.9%无表值不可核对 | `L1525-L1528,L1537-L1542` |
| AC9 | S1 four reductions | ±1m：$1-0.491/0.803=38.85\%$；$1-25.109/28.518=11.95\%$。±3m：$1-0.592/0.887=33.26\%$；$1-22.764/27.133=16.10\%$。与38.9/12.0/33.3/16.1%一致；分母取各指标最强基线 | `L1371-L1383,L1403-L1410` |
| AC10 | S3 PSNR差/LPIPS相对降 | PSNR：25.56−23.49=2.07；23.74−22.37=1.37；21.86−20.95=0.91dB。LPIPS分别相对最低基线：$(.314-.211)/.314=32.80\%$；$(.379-.223)/.379=41.16\%$；$(.412-.265)/.412=35.68\%$。全部与正文相符 | `L1439-L1445,L1454-L1462` |
| CT1 | Table1 Ours ↔ TableS2 Distilled4 | 四设置的FID/FVD/IQ/NTA/NTL/CLIP逐项相同，支持14B4NFE识别；Table1自身未标 | `L520,L531,L1430,L1436` |
| CT2 | 蒸馏前后NFE口径 | Table2 Ours1/2/4 NFE=步数；S2未蒸馏150。37.5×是评估次数比，非墙钟；正文时间还排除VAE | `L560-L576,L1420-L1438` |
| CT3 | Table5各组件与NTA | 全方法六格最好；但Window-wise NTA在114/190帧都较Prefix-only下降，修正“每组件每指标单调提升” | `L730-L739` |
| CT4 | S2“2/1 NFE都超过参考”与表值 | 1NFE的IQ/NTL四格均高于参考且最高；2NFE的IQ四格成立，但long±3m NTL51.34<参考51.40，仅此格反例；其余2NFE NTL三格高于参考 | `L1435-L1438,L1516-L1519` |

---

### 校验与可追溯说明

- 本文所有具体数值均由 `paper.txt` 逐表转录；其中 `paper.txt` 中被提取器粘连的 Table 1/2 少数数字，用同一本地 `paper.pdf` 的文本层及原始列语义核对分列（未联网、未调用外部模型）。表 1–5 与 S1–S5 的全部数值单元格另经脚本去掉方法名中的数字后规范化比对，逐项一致（447 个数值槽为笼统计数：同一行共享的 NFE 在两个 shift 复用、S5 权重列也计入；最终复核无数据不一致）。
- 配套 [paper-facts.json](./paper-facts.json) 为 UTF-8 JSON，含 `meta`、`sections`、`contributions`、`equations`（Eq1–Eq10 的 paper_lines/latex/meaning/variables）、`architecture`（四流、RoPE、VAE cache、流程图 nodes/edges）、`training_config`、`experiments`（Table1–5与S1–S5全量数据）、`qualitative_claims`、`glossary`、`arithmetic_checks`、`cross_table_checks`、`critical_takeaways`、`ambiguities`（19项）。完成时已用 Python `json.loads` 校验语法并检查 Eq1–10、各表行列数、唯一ID、有限数值与引用字段；Markdown 的24张表列宽一致，无占位标记。
- 本档只读论文与本地 PDF 文本层；未修改其他文件、未写代码实现、未运行模型或评测。论文页眉/参考文献仅用于溯源，未将参考文献内容当作本文实验证据。
