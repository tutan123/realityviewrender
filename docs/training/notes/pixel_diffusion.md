# 像素空间生成模型与 DriveRender 技术评估

> **调研日期**：2026-12-20。**范围**：六篇本地论文的 PDF 正文/附录，以及 NVIDIA 官方 DLSS 4、DLSS 4.5 技术页面和 SDK 文档快照。机器可读版见 [pixel_diffusion.json](./pixel_diffusion.json)。
>
> **证据约定**：`p.n` 为 PDF 物理页码；`§` 为论文自身章节号。论文中的 FID 均为 ImageNet-1K **类别条件**、50K 样本的**作者报告**（除非另注），不是独立复现。不同论文的采样步数、CFG、FLOPs 统计口径不同，不能把表中数字当作严格同条件排名。NVIDIA 数字是厂商报告，未独立测速。

## 0. 结论摘要

1. **“像素空间”不等于“没有压缩/没有预训练”**。PixelFlow、JiT、DiP、PixelDiT、pMF 都在 raw RGB 上建模、无需单独训练 VAE；但 PixelDiT/DiP 仍使用冻结 DINOv2 表征对齐，pMF 加 LPIPS/ConvNeXt 感知损失，PiD 更是直接以 1.3B PixelDiT 图像先验为初始化。它们消除的是**生成主干的 VAE 瓶颈**，不是所有外部组件。
2. **高维像素的关键不是蛮力全像素 attention，而是“粗网格做全局语义，轻量路径补局部细节”**：PixelFlow 用级联多分辨率共享权重；JiT 用超大 patch + x-prediction；PixelDiT 用 patch-DiT + 低宽 PiT 像素块与 token compaction；DiP 用大 patch DiT + 每 patch 的卷积 U-Net Detailer。它们都能取得有竞争力的 ImageNet FID（1.61–2.22）；PixelFlow 为 1.98，JiT 为 1.82、PixelDiT 为 1.61、DiP 为 1.79、pMF 为 2.22（均 256²，见各表）。
3. **低步数真正走到 1-NFE 的是 pMF**：它把网络输出放在近似干净图像的 x 空间，把监督放在 MeanFlow 平均速度空间，用 JVP 训练，1-NFE 达 FID 2.22 @256、2.48 @512。代价是类别条件 ImageNet、JAX/TPU 主实现、JVP 训练和高维感知损失，**没有证明文本/几何/视频条件可直接替代**。
4. **PiD 最接近 DriveRender 的“解码器/细节瓶颈”问题**：把 VAE/RAE 潜变量解码与 4×/8× 上采样合并成一个带噪声 latent 条件的 4 步像素扩散解码器；512² latent→2048² 在 RTX 5090 上约 0.98 s、编译后峰值显存 13.0 GB（GB200 约 0.21 s）。但它是**静态图像、单帧独立**的解码器，13 GB 已超过 3060 12 GB，且视频一致性完全未验证。
5. **所有六篇都是静态图像工作**：除 PixelFlow、PixelDiT、PiD 涉及文本到图像外，都没有相机位姿、几何投影、参考视角、时序历史或运动矢量条件，也没有视频 FID/闪烁/跨窗漂移结果。因此它们能提供**结构思路、目标函数和 12GB 下的否定性边界**，不能直接当作 DriveRender 的现成视频渲染器。
6. **DLSS 4/4.5 不是扩散模型**。SR/RR 是带历史帧、运动矢量、深度/相机参数等引擎缓冲的**学习式时空重建/超分辨率**；MFG 是在两个已渲染帧间做**学习式帧插值**。它们把低成本渲染结果恢复成高分辨率、高帧率输出，不是从噪声迭代生成新场景。可迁移的是“用几何运动信息 + 置信度/遮挡处理 + 前馈轻量增强”的工程思想；不可迁移的是其闭源权重、游戏引擎缓冲合同与“替代缺失视角生成器”的期待。
7. **对 DriveRender 的建议**：近期**不要**把 Wan 主干整体改成像素空间视频扩散，也不要把 PiD 当作即插即用的实时解码器。优先做 profiling 与一个小规模、冻结 Wan 的**像素域单步细节/几何条件残差精修器**对照实验；只有确认 Wan VAE 解码/上采样占显著时延且 12GB 有明确系统方案后，才立项 PiD 式的**带时序条件的潜变量→像素生成解码器**。

---

## 1. 概念边界：像素空间、潜在空间与像素扩散

### 1.1 两种生成路径

- **潜在扩散（LDM）**：先用预训练 VAE 把图像/视频 `x` 编码为低维、感知上近似等价的 `z = E(x)`，在 `z` 上加噪、学习反向/流匹配，再由 `D(z)` 解码。优点是序列短、显存和计算低，能用成熟的高分辨率生成配方；缺点见 PixelDiT p.3 §2.1、§4.4：有损编码器使高频细节（小字、细纹理）在进入扩散前已损坏，重建目标与生成目标错位，解码延迟也随分辨率上升。PixelFlow p.1–2、p.8 同样把 VAE 的信息瓶颈、非端到端训练与低层伪影列为动机。
- **像素空间生成**：网络直接在 `H×W×3` 干净图像 `x`（或其 patch）上定义噪声路径并预测干净图像/噪声/速度；输出本身就是 RGB，不需要最后的 VAE 解码。好处是端到端、没有独立 VAE 的信息瓶颈（PixelDiT p.3 §3；JiT p.1–2；DiP p.1–2；pMF p.1–4）。代价是每个 token 的维度可能极高：JiT 的 16×16×3=768 维/ patch，32×32×3=3072，64×64×3=12288（JiT p.5 §4.1、p.9 §A）。直接全像素自注意力是 `O((HW)^2)`，在 megapixel 上不可承受（PixelDiT p.9 §4.5.2；p.17 Table 16）。
- **“像素扩散”不要求网络在像素序列上做全局 attention**。本组方法的共同答案是分层/分块：先在低维或大 patch token 上做全局语义，再用像素级支路、pixel-wise 调制、局部卷积或超分重构细节。读懂这一点是判断 DriveRender 适配性的关键。

### 1.2 生成参数化要分清“网络输出空间”和“损失空间”

JiT 给出的统一框架（p.3–4、Table 1、p.7 Eq.6）是：对同一带噪样本 `z_t`，可以令网络直接输出 `x`、`ε` 或 `v`，也可在任一种空间定义损失；九种组合中只有两种数学等价。**高维 raw patch 下，“直接输出干净 `x`”与“输出带噪的 `ε`/`v`”不是等价的工程选择**：若网络直接输出 `xθ` 而用 `v-loss`，监督是 `‖((xθ−z_t)/(1−t))−v‖²`，本质上是对 x 误差做依赖 `t` 的重加权；直接输出仍是干净数据，能用有限容量拟合低维流形。JiT 的 `Table 2`（p.6）中，JiT-B/16 在 256² 下 `ε/v-pred` 无论配哪种损失都灾难性失败（FID ~96–395），而 x-pred 配三种损失均可行（最好 v-loss 8.62）；64²、patch 仅 48 维时各组合差距小（`ε/v` 预测并不崩）。后续 PixelDiT、pMF 分别采用速度匹配和 x→mean velocity 参数化，不要混写为“都直接预测速度场”。

### 1.3 本文比较指标的口径

- FID 不是驾驶几何保真度，也不测时序一致性。PiD 的结果主要是无参考图像质量与 MLLM 偏好，根本没有 ImageNet FID 同口径数字。
- GFLOPs 不是同一口径：PixelDiT Table 15（p.17）明确按“一次乘加=2 FLOPs”，因此它给 JiT-G/16 的 766 GFLOPs 是 JiT 自报 383 的 2 倍；pMF Table 6 也按自己的单次前向定义。**只在同一论文内比较缩放趋势**，不要把原始数值直接排成跨论文排行榜。
- “参数量”有的含文本编码器/解码器，有的不含。下表尽量注明来源。

---

## 2. 六篇论文的紧凑对照

| 方法 | 全局/局部架构（原始设置） | 训练目标核心 | 256² FID ↓（报告值） | 参数/单次前向算力（论文口径） | 步数/条件 | 开放情况 |
|---|---|---|---|---|---|---|
| **PixelFlow** | 单一 XL DiT 权重、多分辨率**级联 flow**；pixel patch p=4、2D RoPE、resolution embedding；Flan-T5-XL 文本编码器通过每层 cross-attn 注入 T2I 分支 | 相邻分辨率阶段间线性插值条件的 flow matching；MSE 速度；序列 packing；逐阶段 CFG 调度 | **1.98**（Dopri5 + stage-wise CFG；Table 3/4，p.5–7） | 论文仅称 XL；官方 README：class 677M、T2I 882M。JiT Table 7 引其最细层单次前向 2909 GFLOPs | 多步（每阶段约 30 Euler；自适应 Dopri5 更优）；T2I 512² 报告值，另有 1024 样例；class/text 两类图像 | 代码 + HF class/T2I 权重 |
| **JiT** | 极简 plain ViT 直接吃大 patch 的 raw RGB；默认 p=16 @256、32 @512、64 @1024；SwiGLU/RMSNorm/RoPE/qk-norm、bottleneck patch embedding、32 个 in-context class token | 网络直接 **x-prediction**，再转成 v 计算 L2 loss；无额外损失、无生成预训练 | **1.82**（JiT-G/16，600 ep）；B/L/H：3.66/2.36/1.86；512² G/32 **1.78** | G/16 2B、**383 GFLOPs/前向**；B 131M、25 GFLOPs；512² 成本几乎不增 | 50-step Heun、CFG（主要 ImageNet 256/512 类别条件；无 T2I） | 官方 PyTorch/GPU 重实现 + Dropbox 权重 |
| **PixelDiT** | **双层纯 Transformer**：N=26 patch-DiT（D=1152, p=16）产语义 token；M=4 PiT 块处理逐像素 token（Dpix=16），pixel-wise AdaLN 每像素独立 scale/shift/gate；patch 内 token compaction 压缩 `p²` 倍后全局 attention | 像素空间 rectified-flow 速度 MSE + 冻结 DINOv2 的 REPA 对齐（class 模型 λ=0.5；T2I 1024 阶段禁用对齐）；T2I patch 层用 MM-DiT、Gemma-2 文本编码器 | **1.61**（XL，320 ep，FlowDPMSolver 100 步）；80 ep 2.36；512² **1.81**；T2I 1024² GenEval 0.74/DPG 83.5 | XL 797M、**311 GFLOPs**；B 184M、L 569M；T2I 1.3B @1024²，0.33 samples/s（A100, fp16） | class 100 步，T2I 25 步；图像/类别/文本；无蒸馏 | 代码 + HF ImageNet/T2I 权重 |
| **DiP** | 大 patch **DDT/DiT 主干**做全局（26 层、1152 维、p=16）；后接与主干**联合训练**的轻量卷积 U-Net “Patch Detailer Head”（4 下采样/4 上采样，利用噪声 patch 像素 + 全局上下文）恢复局部 | 主干预测噪声；v3 Appendix C 称遵循 DDT 的 flow-matching 目标并加 representation alignment（与正文噪声表述有出入，见 §3.4） | **1.79**（XL/16，600 ep，100×2 NFE 含 CFG）；160 ep 2.16、320 ep 1.98；512² **2.31** | XL 631M（Detailer 仅增 0.3%）；无同口径 GFLOPs 报告；作者报单图 0.92 s（100 步、未说明 GPU） | Euler 100 步、interval-CFG [0.11,0.97]；仅 ImageNet 类别条件；作者列 T2I/T2V 为未来工作 | 代码 + ImageNet256 权重；README 仅列 256 checkpoint |
| **pMF（Pixel Mean Flows）** | iMF 架构变体（DiT 式大 patch ViT）；网络输出 `xθ(z_t,r,t)`，由 `x→u→V` 转换：`uθ=(z_t−xθ)/t`，`Vθ=uθ+(t−r)·stopgrad(JVP)`；预测含 CFG 条件的平均速度 | **v-loss + x-prediction**：`‖Vθ−v‖²`；可选 VGG-LPIPS/ConvNeXt-V2 感知损失（t≤阈值）；Muon 优化器 | **2.22** 1-NFE（H/16，360 ep）；B/L 3.12/2.52；512² **2.48**；1024² B/64 4.58（160 ep） | H/16 956M、**271 GFLOPs**；L 411M/117，B 119M/34 | **真正 1-NFE**（CFG 条件内化，不额外双前向）；仅 ImageNet 类别条件；从零训练、非蒸馏 | 官方 JAX/TPU + PyTorch 分支、HF B/L/H 权重（MIT） |
| **PiD** | 预训练 1.3B PixelDiT 像素先验；新增 ControlNet 式 2D 卷积 latent adapter，把**带噪 latent** 按 σ 调制注入每两个 DiT block；不改 PiT 分支；用 NTK-aware RoPE | 像素空间 rectified-flow；先训练/微调高阶像素先验（2K），冻结或联合微调 adapter；**DMD2 蒸馏** 4 步学生（含 CFG 蒸馏） | **不是生成 FID 对照**：512² latent→2048²  perceptual/IQA 多数最优；MLLM 两轮偏好胜多数基线；老师 4 步最差、蒸馏学生反超多步老师 | 1.3B＋adapter；2048² 编译后 979 ms（RTX5090，13.0 GB decoder peak）/209 ms（GB200）；4 步 | 静态图像解码+4×/8× 上采样；可选早停 LDM 后解部分去噪 latent；无视频结果 | 官方代码/权重；README 记录 2026-07 训练代码、v1.5；Apache-2.0 |

> 来源：PixelFlow p.3–8 Table 1–5；JiT p.5–9 Table 5–9；PixelDiT p.3–7 §3–4、p.12 Table 7、p.17 Table 15–16；DiP p.3–8 §3–4；pMF p.3–8 §4–6；PiD p.5–15 §3–4；官方仓库 README（见 §5）。PixelFlow 参数量、`0.33 samples/s` 等来自官方 README/论文原文，未将其伪装成正文表值。

---

## 3. 逐篇深读

### 3.1 PixelFlow：用一套权重串起多个分辨率阶段

- **问题与思路**（p.1–3）：raw pixel 高分辨率全局 attention 昂贵，因此不一次在所有分辨率上去噪；把图像递归降采样 2× 为 S 个尺度，高噪声阶段在低分辨率去噪，随时间推进逐步升采样，到最后一阶段才在目标分辨率生成。生成全程端到端训练，**同一组参数**跨所有尺度，不是传统“低分 diffusion + 独立高分 upsampler”两阶段。
- **训练**（p.3 §3.2 Eq.2–5）：对第 s 阶段，起点是更粗尺度带噪图 `Up(Down(x1,2^{s+1}))`，终点是本尺度带噪图 `Down(x1,2^s)`；在该分辨率下两点线性插值，网络预测 flow 速度 `v=x_end−x_start`，MSE。阶段边界保留噪声并插值，推理跨阶段用 **renoising** 缓解 jumping point。所有尺度均匀采样、用 sequence packing 合批。
- **架构**（p.3–4 §3.3）：DiT-XL 级 Transformer；pixel patchify（默认 p=4，256² 实验）；2D-RoPE；把 patch 后特征图绝对分辨率编码为 resolution embedding；文本 T2I 在每层 self-attn 后加 cross-attn，Flan-T5-XL 文本特征。无独立 VAE。
- **推理与结果**（p.4–7 §3.4–4.5、Table 3–5）：推理用 Euler 或 Dopri5，逐阶段 CFG 从 1 增加。256² 上，全局 CFG 1.5 时 FID 2.43；阶段 CFG 最大 2.4 时 **1.98**；Dopri5 优于 Euler。T2I 在 LAION 子集 256² 预训练后，512² 高审美数据微调；报告 512² 的 GenEval **0.60**（无提示词改写）/0.64†、DPG **77.93**、T2I-CompBench color 0.7689†/shape 0.5059†/texture 0.6273†（†为提示词改写；p.7 Table 5）。1024² 仅给样例（p.9 Fig.6），没有同口径大规模基准。
- **代价与限制**（p.8 §Limitations）：虽不是全程目标分辨率计算，**最后全分辨率阶段仍占约 80% 总推理时间**；序列变长后训练收敛变慢。高频高步数不是低步方案：默认每阶段 30 Euler，最佳 FID 使用自适应 Dopri5 与阶段 CFG，成本更高。官方 README 给 **8 GPU 训练命令**但未列小时数；class 677M / T2I 882M、HF 权重可用。
- **对 DriveRender 的启示**：可以“按阶段分配分辨率/计算”，但若将 Wan 潜空间扩散改成多分辨率像素流，需要重训主干、改视频时间维与因果窗；在当前 320×192 下像素数很小，级联的主要收益不成立，且最终高分阶段成本会重新成为瓶颈。

### 3.2 JiT：大 patch 上“直接输出干净图像”足以支撑原生像素扩散

- **核心论证**（p.1–5 §1、§3）：`ε`/速度都是带噪量，不在低维数据流形上；网络容量有限时，在高维 `16×16×3=768` 维 patch 上回归它们需要保留全部噪声信息。Toy 实验（p.4–5 Fig.2）及 ImageNet 消融（p.6 Table 2）显示高维时只有 x-prediction 可行。x-pred 可以配 x/ε/v 任一损失；v-loss 最好，但**主因是直接输出 x，不是损失重加权本身**（p.6）。
- **架构**（p.5 §4.1、p.7 §4.4）：raw RGB 不重叠 patch→线性嵌入→普通 Transformer 堆叠→线性层输出 `p×p×3`，adaLN-Zero + 扩展的 SwiGLU/RMSNorm/RoPE/qk-norm、低秩 bottleneck patch embedding（128/256 维）、32 个 in-context class token。默认每个 patch 隐维远小于像素维（如768 隐维对3072/12288 维 patch）；说明容量不必与观测维匹配（p.6 Fig.4、p.7）。
- **算法**（p.7 Algorithm 1–2、Eq.6）：`z_t=t·x+(1−t)ε, v=x−ε`；网络 `netθ→xθ`，再算 `vθ=(xθ−z_t)/(1−t)`，以 `‖vθ−v‖²` 训练；分母下限 clip 0.05。采样把 x 预测转回 v，50-step Heun。512²/1024² 分别把噪声 scale 2×/4× 以维持 SNR，其余不变（p.9 §A）。
- **效果与缩放**（p.7 Table 5–6、p.8 Table 7–8）：固定 16×16=256 个 patch，随分辨率把 p 从16→32→64，B 模型 256/512/1024 FID **4.37/4.64/4.82**、GFLOPs **25/26/30**、参数 131/133/141M；容量放大：JiT-L/H/G 在 256² 为 2.36/1.86/1.82，512² 为 2.53/1.94/1.78（2B G，600 epoch）。也就是说，它靠 aggressive patch 抑制算力，而不是以固定 patch 在 raw pixel 上硬算；代价是每 token 输入维暴增，且高分辨率质量不是无代价的 SOTA（JiT-G 1.82 vs PixelDiT-XL 1.61）。
- **限制/开放**：论文只做 ImageNet 类别条件（256/512/1024），**无文本/几何/视频**，50 步 Heun 不是低步。官方 `LTH14/JiT` README 是 PyTorch/GPU 重实现，训练脚本注明测试于 8×H200，预训练权重在 Dropbox；无商用许可结论（本档未审）。
- **对 DriveRender 的启示**：若将来做像素输出头，**应把“直接预测干净像素/残差”作为优先消融**，不要再默认 v/ε 输出；但在 Wan 的文本/射线/历史条件下是否也成立，是待验证假设，不可直接外推。

### 3.3 PixelDiT：patch 级全局 + 低维逐像素路径，兼顾训练收敛与细节

- **双级架构**（p.3–5 §3.1–3.2，Fig.2–3）：输入 image 切成 p×p patch（默认 p=16）→patch token 由 N 层 DiT 处理（XL: N=26，D=1152）；得到的语义 token `s_N` 加 timestep 后作为像素路径的条件。像素路径为每个像素一个 `Dpix=16` 维 token，经 M=4 个 **PiT block**，每块包含：(i) **pixel-wise AdaLN**：用一个线性投影把每个语义 token 变为 `p²` 组独立的 6 组 scale/shift/gate（非在 patch 内广播同一组参数）；(ii) **pixel token compaction**：每个 patch 的 `p²` 个像素 token 压成一个大 token 做全局 attention，再展开回像素，残差与逐像素调制绕过压缩瓶颈。压缩把 attention 序列从 `HW` 降到 `(H/p)(W/p)`，理论 attention 成本降 `p⁴` 倍（p=16→256 倍，p.5）；但像素运算仍保留在线性/逐像素路径中，**不是用 VAE 压缩来省掉所有像素计算**。
- **条件与目标**（p.5–6 §3.3–3.4）：Rectified Flow 像素速度 MSE `‖fθ(x_t,t,y)−v_t‖²`；class 模型再加 `λ·REPA`（λ=0.5，第8个 patch block 与冻结 DINOv2 对齐）；T2I 把 patch 路径换成 MM-DiT 双流（图像/文本 token 独立 QKV，Gemma-2 文本编码器），**文本 token 不直接进入像素路径**，只经语义 token 传过去。1024² T2I 阶段按 Table 8 禁用 REPA 对齐。
- **结果**（p.5–7 Table 1–4、p.9 §4.5）：XL 797M；80 epoch 已 2.36 gFID，320 epoch **1.61**、sFID 4.68、IS 292.7、recall 0.64；512² **1.81**。T2I 1.3B（14 patch blocks+2 PiT blocks，隐维1536）：512² GenEval **0.78**/DPG **83.7**、1024² **0.74/83.5**；A100 fp16 单卡吞吐 **1.07 samples/s @512²、0.33 @1024²**（100/25 步 FlowDPMSolver、未计文本编码等全流水线细节）。在 FlowEdit 图像编辑示例中，无 VAE 的 PixelDiT 保留小字，而 SD3/FLUX 的 VAE 重建已经把小字损坏（p.7 §4.4，定性）。
- **效率消融**（p.8–9 Table 5–6、p.17 Table 16）：无 token compaction 的双层变体在训练规模 **OOM**，其估算 82,247 GFLOPs vs 完整模型 311 GFLOPs；完整 PixelDiT XL @256² 311 GFLOPs、@512² 1352、@1024² **7147**（p=16），即像素面积变 16 倍时单次前向算力增约 23 倍；在 1024² 把 p 从8→16 可省 **7.4×**、16→32 再省 **3.1×**（p.17）。这证明“全像素二次复杂度”是真实的，只是被分块/压缩/低宽像素路径治理；同时其分辨率上升会在某个点重新遇到显存/时延墙。
- **限制**：不是严格“无预训练”：class 模型依赖 DINOv2 对齐，T2I 依赖冻结 Gemma-2；产物是静态图像、100 步（class）/25 步（T2I），没有 1–4 步蒸馏。T2I 训练用约 26M 图像文本对、400K@512² + 100K@1024²（p.6–7），对 12GB 单卡完全不可行。论文/官方 README 明示权重/训练/推理代码已开放（ImageNet、T2I 1.3B HF），README 后续还新增 PixelDiT2（2026-09，本文未评估其结论）。

### 3.4 DiP：用极小的局部卷积 Detailer 补大 patch 的缺陷

- **洞察与设计**（p.3–5 §3.2–3.4，Fig.3–6）：单张图过拟合 toy 显示 patch-level DiT 只能恢复布局/色块，边缘和纹理糊，因为一个 `p×p×3` patch 被压成一个 token，缺少局部归纳偏置。DiP 在标准大 patch DiT（DDT 变体，26层/1152维/16头/p=16）后接 **Patch Detailer Head**：一个对每个 patch 独立、可并行处理的浅卷积 U-Net（4 次下采样+4 次上采样，通道 3→64→128→256→512；1×1 输出），输入是该 patch 的原始带噪像素与全局语义 `s_i`（在 bottleneck 通道拼 `512+1152→512`），输出是该 patch 的预测噪声。**后置放置**可把 DiT 视为黑盒、便于复用预训练权重（p.4–5）；Intermediate/Hybrid 注入也都有效，但后置最简单且表现最佳/稳定。
- **参数/结果**（p.5 Table 1、p.7 Table 2–3、p.18 Table 4）：Detailer 仅 **+0.3%** 参数（DiT-only 629M→631M）。160 epoch **2.16** gFID，320 epoch **1.98**，600 epoch **1.79**；512² **2.31**。Table 2 报 DiT-only 26层/1152 维 629M 训练成本 84×8 GPU-hours、FID 5.28；卷积 U-Net Detailer 92×8 GPU-hours、FID 2.16（同样的相对训练预算下）；增大主干宽度到 1536 虽 FID 2.83，但参数/训练成本/时延大幅上涨，反衬局部归纳偏置的高性价比。推理 Table 1：100×2 NFE、0.92 s/图 FID 1.79（GPU 型号与 batch 未给）；75×2 NFE、0.70 s FID 1.98。**“0.92 s”是作者特定环境结果，不可拿来预测 3060。**
- **目标函数与版本注意**：正文 §3.1 复习 DDPM/Flow Matching，§3.3 描述 Head 预测噪声；v3 Appendix C（p.18）写明“follows DDT 的 training objectives… flow matching… regularized using representation alignment”。因此可把真实配方理解为 **flow-matching + representation alignment**，而正文噪声预测是噪声参数化/概述，存在表述不统一。**本档不把 0.3% 参数增长误写成“只训 Detailer”**——它是 co-trained 的。
- **限制**：仅 ImageNet 256 类别条件；T2I/T2V 明确列为未来工作（p.8 Conclusion）。官方 GitHub 给出代码和 256² XL/16 631M 权重；README 指向的 L2P 是另一工作，不是本文 T2I 证据。未报告 FLOPs 与 GPU 型号，训练数据只能用 ImageNet。

### 3.5 pMF：把 x-prediction 接入平均速度，把一步生成变成可训练目标

- **难题**（p.1–4 §1、§3–4）：MeanFlow 学平均速度 `u(z_t,r,t)=1/(t−r)∫_r^t v(z_τ,τ)dτ`，一步采样需要 `u`，但 `u` 是带噪高维量，直接 u-pred 在高维像素上崩；JiT 的 x-pred 适合高维，但不是一步模型。pMF 令网络直接输出一个**两时间索引的近似干净图像场** `xθ(z_t,r,t)=netθ`，再由恒等式定义 `uθ=(z_t−xθ)/t`，并用 JVP 构造 `Vθ=uθ+(t−r)·stopgrad(d/dt uθ)` 去回归瞬时速度 `v=ε−x`；损失 `LpMF=‖Vθ−v‖²`，即 Table 1 的 `x→u→v`、`x-pred + v-loss`。当 `r=t` 时 x 退化为 JiT 的干净图预测；当 `r=0` 时为 ODE 端点。如此 x 输出保持在（近似）低维图像流形上，而 MeanFlow 的时间关系仍可用。
- **训练实现**（p.4 Algorithm 1、p.5 §4.4、p.11 §A.1）：采样 `(t,r)`，`z=(1−t)x+tε`，`u_fn=(z−net)/t`，`v=u_fn(z,t,t)`，`JVP(u_fn,(z,r,t),(v,0,1))`，`V=u+(t−r)stopgrad(dudt)`。可用 VGG-LPIPS + ConvNeXt-V2 感知损失，只在 `t≤t_thr` 时对 `xθ` 与真图施加（默认 0.8；更长训练改 0.6）；λ 为 0.4/0.1（Table 8）。Table 3 消融：无预条件 x-pred 3.53，EDM/sCM 式预条件 14.43/13.81；只在 `r=t`、只在 `r=0` 或两线并用都崩（0≤r≤t 才行）。**JVP 是训练成本核心，不是普通一次前向。**
- **速度和结果**（p.6–8 Table 2–7）：Muon 比 Adam 明显更快/更好（320ep 8.71 vs 11.86）；加 LPIPS/ConvNeXt 后 1-NFE FID 从 9.56 降至 5.62/3.53（仅B/16，160ep）。最终：B/L/H 1-NFE **3.12/2.52/2.22** @256²（320/320/360ep），H/32 **2.48** @512²；1024² B/64 **4.58**（160ep）。Table 5 显示 H 956M、271 GFLOPs；256→1024 用 p16→64 保持 256 token，所以 FLOPs 几乎不涨，但 patch 维从768升到12288仍可工作。它从零训练，不靠蒸馏；文中称 CFG 用 guidance token 内化在 1-NFE 中（Alg.2），所以“1-NFE”是含 guidance 的，不是二倍前向。
- **限制**：仅 class-conditional ImageNet，无 T2I/文本/几何/视频；官方主实现 JAX+TPU（README 称另有 PyTorch 分支），训练需二阶/JVP 与巨大批量（batch1024、B/L/H 320/320/360ep），3060 训练不现实；感知损失依赖 VGG/ConvNeXt。MIT + HF B/L/H 权重，是与 DriveRender 最远的“一步化”参考，但其 **x 输出/速度损失解耦** 的思想值得用于任何新的像素输出头。

### 3.6 PiD：把解码和超分统一成带噪 latent 条件的像素扩散

- **定位**（p.1–2、p.5–6 §3.1–3.2）：传统 `z→VAE/RAE decode→独立 SR` 的 decoder 只为重建编码器、不能合成新细节，megapixel 上 VAE decoder 变慢；RAE 语义 latent 更缺细节。PiD 直接建模目标分辨率图像分布 `pθ(x0|z,c)`，把 s=4 或 8 的放大与解码合成一个条件 pixel diffusion。无 VAE 不代表无先验：其主干是从官方 **1.3B PixelDiT T2I checkpoint** 扩展到 2K 的像素先验。
- **关键机制**（p.6–7 §3.2）：(i) **noisy latent conditioning**：`z̃σ=(1−σ)z+σξ, σ~U(0,0.8)`，让 decoder 不盲信 latent、能生成细节，也支持来自早停 LDM 的部分去噪 latent；(ii) ControlNet 式 **latent projection adapter**：2D 卷积+4 residual blocks 输出每 block token，nearest 对齐到 image patch grid，再每两层 DiT 注入；(iii) **σ-aware gate**：`g_i=sigmoid(Linear([h_i,l_i])−ασ)`，σ 越大越弱化注入；注入头零初始化，训练从预训练像素先验平滑开始；(iv) NTK-aware RoPE 支持高分辨率外推。文本仍由冻结 Gemma-2-2B-it 提供，PiT 像素路径不改。
- **训练三阶段**（p.7–9 §3.3–4.2）：2K 像素先验用 rectified-flow 继续微调（timestep shift 6，1.3B，20K iter、batch128，128×H100 约1天）；加 adapter 联合/部分冻结微调（30K iter、batch64，64×H100 约半天；对 DINOv2/SigLIP 视觉编码器 latent 冻结主干以减少色偏）；最后 **DMD2** 蒸馏 4 步学生并蒸入 CFG，schedule `{0.999,0.866,0.634,0.342}`，3K iter、2h 128×H100、context parallel 8。数据 2.6M 高质量、多长宽比中心裁切（2048²等）。
- **早停与 4 步证据**（p.8–11 §3.4、4.3、Table 2；p.14 Fig.8）：LDM 进行到第 M/N 步后把当前带噪 latent 给 PiD，省去后段 LDM；FLUX.1（28 步）最后 **3–5 步**终止质量更好（p.14 §4.6）；teacher 从50→4步单调变差（FID 无，MUSIQ 71.79→68.32，NIQE 4.92→7.00），但 **4步 DMD2 学生** MUSIQ 73.26、NIQE 3.50，IQA 多项最好；小字重建上学生 PSNR 24.19/SSIM 0.964 低于部分多步老师，但 LPIPS 0.09 更好——**感知更锐不等于像素保真更高**。Table 1：FLUX.1(24/28) 与多基线在 8 个无参考指标，PiD 多数最优；GB200 编译时延约 206–214 ms，而 SeedVR2-3B 等 cascaded 基线约 725–1238 ms。**这是无参考 IQA，不是同 GT 的 PSNR/保真。**
- **时延/显存**（p.14 Table 3）：编译后 PiD RTX5090 256² **52.5 ms/10.3 GB**，2048² **979.3 ms/13.0 GB**，4096² **9238 ms/22.5 GB**（4096²未编译 OOM）；GB200 2048² **208.8 ms**（eager 505.1），4096² 1927.3 ms。原 FLUX.1 VAE 2048² 未编译 37.0 GB，编译 16.7 GB，4096² OOM；不是“每处都更省显存”，但在 2K/4K 目标下 PiD 内存标度更平缓。12GB 3060 上 2048² 的 13.0 GB decoder peak 就放不下；256² 的 10.3 GB 也几乎占满整卡。
- **限制**：图像、无时间维、无运动/遮挡条件，4 步不代表 3060 上的实时，评价全部静态。官方项目页/仓库确有代码+权重（HF `nvidia/PiD`）；README 后续（2026-07）新增训练代码、多 backbone 和 v1.5（更偏 2K→4K、颜色/网格伪影），这些为论文后的更新，**不外推为本论文证据**。与“视频 latent 解码器”还差 temporal attention/3D latent 适配、跨帧稳定性与动态物体一致性。

---

## 4. 横向判断：高分辨率、低步数与质量—成本取舍

### 4.1 算力不是“像素数一涨就必然 O(N²) 全失效”

- 纯单层全像素 attention 的 token 数 = HW，成本 O((HW)²D)；PixelDiT 无 compaction 的 256² 双层变体估算 **82,247 GFLOPs**，压缩后 **311**（p.9 Table 6）。但在 patch-level 下，token 数是 HW/p²；固定 p 时，self-attention 部分随分辨率二次增长、线性/MLP 部分只随面积增长，故**总计算常近似超线性而非严格四次方**：PixelDiT-XL/p16 实测 256² 311 → 512² 1352（4.35×）→ 1024² 7147 GFLOPs（约为 256 的 23×，像素面积为 16×；p.17 Table 16）。
- **更大 patch 能压平曲线**：JiT 固定 256 个 token，把 p 从16随分辨率拉到32/64，B 模型 GFLOPs 25→26→30、FID 4.37→4.64→4.82；pMF 类似，B p16→p32→p64，1-NFE FID 3.53→4.06→4.58（p.7 Table 4）。PixelDiT 1024² p8→p16→p32，GFLOPs 52,634→7,147→2,298（p.17 Table 16）。**省算力的代价**是每 patch 的输入维/生成难度上升、细节/收敛可能下降；PixelDiT 指出 p 很小时质量/收敛好，但 XL 规模 p8 与 p16 最终趋同（p.9 §4.5.3）。因此并不存在免费“像素空间=高保真”。
- **最终高分辨率瓶颈不会消失**：PixelFlow 最后一阶段占约 80% 推理时间（p.8）；DiP/ PixelDiT 用局部支路把细节成本从全局 attention 转移出来，但像素级密集计算仍随面积线性增长；PiD 的 4K 4096² 在 5090 上编译后仍需 9.2 s/22.5GB（Table 3）。高分辨率只能靠**多尺度 + 分块/压缩 + 局部卷积/低秩像素支路 + 少步蒸馏**叠加解决。

### 4.2 低步数与高分辨率是不同轴，不能混谈

| 目标 | 代表 | 靠什么 | 证据边界 |
|---|---|---|---|
| 少步（1-NFE） | pMF | 从零训练 MeanFlow 平均速度；x→u→v；JVP；CFG 内化 | 仅 ImageNet 类别条件、JAX/TPU、B/L/H 大模型；非视频/几何条件 |
| 4 步且高压解码 | PiD | 强像素先验 + DMD2 + CFG 蒸馏 + σ 自适应 latent gate | 静态图像，2K+ 才显现解码优势；依赖 1.3B 先验和大量 H100 训练 |
| 高分辨率少算力 | JiT/pMF 大 patch、PixelDiT compaction、DiP Detailer、PixelFlow cascade | 降低全局 token 数或把全分辨率时间前移/局部化 | FID 是 ImageNet 分布指标；高步采样和/或大模型仍在；视频时序未测 |
| 高质量多步 | PixelDiT-XL、DiP-XL、PixelFlow | 充分训练/多尺度/局部细节支路 | 成功以训练天数/大批量/额外表示对齐为代价，不适合低资源复现 |

**不要直接把 PiD 的 4 步当作 pMF 式 1 步**：PiD 是在高分辨率 decoder 端蒸 4 步并保留文本/视觉先验；pMF 是在生成式类别主干上 1 步。两者目标不同、训练范式不同、评价不同。

### 4.3 证据缺口（所有论文共同）

1. **无视频**：没有时间 attention、跨帧不一致指标、长序列漂移、动态物体遮挡/运动条件实验。静态图像上“细节清楚”不能证明视频上不闪。
2. **固定 ImageNet 类别/单一文本条件**：没有 DriveRender 所需的相机位姿、Plücker rays、投影几何、参考图、自回归历史或运动矢量。PiD 的 latent 条件与 Wan latent 不兼容，其 adapter 是在**自有 T2I latent**（FLUX/SD3/FLUX.2/DINOv2/SigLIP）上训练的，不能直接接 Wan 的时空因果 latent。
3. **训练/推理资源巨大且不等价**：论文大多在 32–128+ 张 H100/B200 或 TPU 上训练，3060 12GB 仅可做推理/小型消融；少数给 latency 的论文未说明硬件（DiP）或只在 A100 上报吞吐（PixelDiT T2I）。复现前必须把“论文结果”与“本机可行实验”分开。
4. **评价偏分布/无参考**：PiD 的 8 个无参考 IQA 与 MLLM 偏好无法检验几何忠实度，且模型可能生成看似合理但不真实的细节；其小字重建学生降低 LPIPS 却降低 PSNR/SSIM 是直接警示。DriveRender 需独立的几何/身份/时间指标，不能以 FID/美观代替。

---

## 5. 代码、权重与复现边界（截至 2026-12-20 的官方仓库页面）

| 论文 | 代码 | 权重/数据 | 主要不可迁移项 |
|---|---|---|---|
| PixelFlow | [ShoufaChen/PixelFlow](https://github.com/ShoufaChen/PixelFlow)：训练/采样/app 脚本、8 GPU torchrun | [PixelFlow-Class2Image](https://huggingface.co/ShoufaChen/PixelFlow-Class2Image)（677M）、[PixelFlow-Text2Image](https://huggingface.co/ShoufaChen/PixelFlow-Text2Image)（882M） | 独立图像、Flan-T5-XL 条件、默认多阶段多步；非视频/几何 |
| JiT | [LTH14/JiT](https://github.com/LTH14/JiT)：作者 PyTorch/GPU 重实现；原为 JAX+TPU；README 训练脚本测于 8×H200 | 作者 Dropbox 目录，JiT-B/L/H 预训练权重；README 有 256/512 评测命令 | 仅 ImageNet 类别条件，无 T2I/几何/时序；高显存训练 |
| PixelDiT | [NVlabs/PixelDiT](https://github.com/NVlabs/PixelDiT)：训练/推理代码；README 后续含 PixelDiT2（另行工作，不属本报告） | [PixelDiT-ImageNet](https://huggingface.co/nvidia/PixelDiT-ImageNet)、[PixelDiT-1300M-1024px](https://huggingface.co/nvidia/PixelDiT-1300M-1024px) | 图像；Gemma-2 文本编码器、class 模型需 DINOv2 REPA；非视频 |
| DiP | [NJU-PCALab/DiP](https://github.com/NJU-PCALab/DiP)：训练/预测配置 | [DiP-XL/16 ImageNet256](https://huggingface.co/zhen-nan/DiP) 631M（README 只列 256） | 仅 256 类别条件；无 T2I/T2V 发布；T2I 引用的 L2P 不是本文 |
| pMF | [Lyy-iiis/pMF](https://github.com/Lyy-iiis/pMF)：官方 JAX/TPU；README 指 PyTorch 分支与 HSDP 分支 | [Lyy0725/pMF](https://huggingface.co/Lyy0725/pMF)：B/L/H @256 与 B/L/H @512 的 inference/full checkpoint；MIT | 仅 class-conditional ImageNet；JVP/JAX/TPU 训练细节多 |
| PiD | [nv-tlabs/PiD](https://github.com/nv-tlabs/PiD)：训练/推理；README 标注 2026-07-09 添加训练代码、多个 backbone、v1.5 | [nvidia/PiD](https://huggingface.co/nvidia/PiD)：FLUX/FLUX.2/Z-Image/SD3/SDXL/DINOv2/SigLIP 等；Apache-2.0 | 2D 图像 decoder；需适配 video latent/时序；2K 13GB、4K 22.5GB（5090、编译）；v1.5 是论文后更新 |

**复现边界**：论文中的训练预算（PiD：1.3B 先验 128×H100 约1天、adapter 64×H100 约半天、DMD2 128×H100 约2小时；PixelDiT T2I 约26M图像文本对；pMF JAX TPU）远超单张 RTX 3060。上述仓库可用性来自 2026-12-20 抓取的 README；README 可能在论文后新增功能，不应倒灌为论文当时的实验事实。

---

## 6. NVIDIA DLSS 4 / 4.5：它是什么，不是什么

### 6.1 官方资料与快照

官方原文（本地原样快照均在 [web/](./web/)，文件名与哈希见 JSON `web_snapshots`）：

- **DLSS 4 技术报告**：NVIDIA ADLR，*DLSS 4: Transforming Real-Time Graphics with AI*，<https://research.nvidia.com/labs/adlr/DLSS4/> → [dlss4_adlr_research.html](./web/dlss4_adlr_research.html)。§2 Multi Frame Generation、§3 Transformer Ray Reconstruction、§4 Transformer Super Resolution、§5 Reflex Frame Warp。
- **DLSS 4 GeForce 技术新闻（2025-01-06）**：<https://www.nvidia.com/en-us/geforce/news/dlss4-multi-frame-generation-ai-innovations/> → [dlss4_geforce_news.html](./web/dlss4_geforce_news.html)。
- **DLSS 4.5 GeForce 技术新闻（2026-01-06）**：<https://www.nvidia.com/en-us/geforce/news/dlss-4-5-dynamic-multi-frame-gen-6x-2nd-gen-transformer-super-res/> → [dlss45_geforce_news.html](./web/dlss45_geforce_news.html)。
- **DLSS 4.5 NVIDIA 开发者技术博客（2026-01-14）**：<https://developer.nvidia.com/blog/nvidia-dlss-4-5-delivers-super-resolution-upgrades-and-new-dynamic-multi-frame-generation/> → [dlss45_developer_blog.html](./web/dlss45_developer_blog.html)。
- **DLSS 4.5 开发者集成博客（2026-04-30）**：<https://developer.nvidia.com/blog/build-ai-powered-games-with-nvidia-dlss-4-5-rtx-and-unreal-engine-5/> → [dlss45_build_blog.html](./web/dlss45_build_blog.html)。
- **DLSS SDK 编程指南**：*NVIDIA DLSS Super Resolution 310.6.0 Programming Guide*（2026-03）→ [NVIDIA_DLSS_Programming_Guide.pdf](./web/NVIDIA_DLSS_Programming_Guide.pdf)；*DLSS Frame Generation SDK 310.7.0*（2026-06）→ [NVIDIA_DLSS_FG_Programming_Guide.pdf](./web/NVIDIA_DLSS_FG_Programming_Guide.pdf)。指南也有官方源：<https://github.com/NVIDIA/DLSS>、<https://github.com/NVIDIA-RTX/Streamline>。
- [dlss_rtx_page.html](./web/dlss_rtx_page.html) 是 DLSS 产品页快照，只作交叉核对。

### 6.2 四条机制拆开看

| 部件 | 它解决什么 | 输入/依赖 | 关键官方事实 | 和扩散的关系 |
|---|---|---|---|---|
| **DLSS Super Resolution（SR）** | 低分辨率渲染→高分辨率、抗锯齿、细节恢复 | 低分彩色帧、**逐像素运动矢量**（当前帧→上一帧）、深度、相机投影/抖动等引擎数据及历史帧；指南 §3.1 要求在 tone mapping 前的后处理早期、尽量接近渲染起点处执行（p.9）；§3.6（p.16）把 MV 称为核心输入，错误/低精度 MV 是最常见伪影源 | DLSS 4 首次在 SR、RR、DLAA 用 vision Transformer；自注意力跨全帧像素且跨多帧评估重要性；原 CNN 模型 2× 参数；DLSS 4.5 二代 Transformer 用 **5× 计算**、扩展高保真训练集，优化像素采样和运动矢量的利用，提升时序稳定/抗锯齿/运动清晰度（开发者博客、GeForce 4.5） | **不是扩散**：一次/每帧前馈重建，没有噪声时间步、反向迭代去噪、随机采样轨迹；依赖渲染器提供几何缓冲 |
| **Ray Reconstruction（RR）** | 把低采样、低分辨率、带噪光追缓冲，联合去噪并（在统一管线中）上采样 | 噪声光追/路径追踪样本、法线/反照率/深度等场景引导与历史；多样的采样图案；DLSS 4 Transformer 跨时空聚合稀疏样本 | ADLR 技术报告 §3：此前 CNN 随训练数据增大出现 ghosting、painterly、时序不连贯；Transformer 在相似帧预算下约 4× 计算、2× 参数，FP8 训练/推理，针对 Ada/Blackwell Tensor Core 优化 | 是神经重建/去噪，不是生成式扩散；无迭代扩散链；输出被约束于现有渲染信号 |
| **Multi Frame Generation（MFG，DLSS 4）** | 每个传统渲染帧间生成最多 **3 个额外帧**（4× 输出） | 当前+上一帧彩色、深度、逐像素 MV 当前→上一帧、相机矩阵/视锥参数、可选 UI hints 等（FG 指南 p.2–3、p.19–21 的 Required Input Engine Data）；工程上必须成对拿到未来渲染帧后按时间顺序输出 | DLSS 3 使用每帧需 Optical Flow Accelerator＋模型的硬件光流；DLSS 4 MFG 用更高效 AI 光流模型替代硬件光流，**2.2 节称网络拆两半**：一半每个输入帧对跑一次并可复用，另一半（小得多）每个生成帧跑一次；官方报告 4K 每额外帧约 **1 ms**（RTX 5090，发布时）对比 DLSS3 生成单帧 3.25 ms（RTX4090）；FG 指南强调生成 1.5 帧必须等帧 2，会引入排队/显示时延，需 Reflex/节奏控制 | 学习式**帧插值**，预测中间时刻；不是从噪声生成下一场景状态，不能减少首帧延迟，不产生输入帧里没有的新视角/物体；Interpolation 不是 extrapolation/novel-view synthesis |
| **DLSS 4.5：Dynamic MFG / 6× MFG** | 帧倍率从最高 **4×→6×**（每个渲染帧最多 **5 个生成帧**）；Dynamic 按 GPU 余量/显示刷新率实时升降倍率 | 与上一代相同的渲染/帧数据；MFG 6×/Dynamic 面向 RTX 50 系列，通过 Streamline Multi Frame Generation 插件交付 | GeForce 4.5：4×→6× 在 4K path-traced 标题上帧率最高 +35%；Dynamic 在负载重时升倍率、负载轻时降倍率，以显示刷新率为目标；新增帧生成模型更新可利用更多引擎数据改善静态 UI 的清晰度；DLSS 4.5 SR 二代 Transformer 对所有 GeForce RTX 开放（通过 NVIDIA app override），**M/L preset 针对 Performance/Ultra Performance，K 用于其余模式**；RTX 20/30 无原生 FP8，M/L 的性能代价更重，可能更适合 Model K | 仍不是扩散。**注意：“5× compute”说的是 DLSS 4.5 SR 二代 Transformer；“6×”说的是 MFG 的帧倍率（1 渲染帧+5 生成帧），两者不可混写。** |
| Reflex Frame Warp（参考） | 用最新输入在显示前重投影已渲染帧、降输入延迟 | 最新相机/输入、G-buffer、历史帧、预测渲染/补洞 | ADLR §5：预测渲染 + 重投影 + 历史/G-buffer 补洞；外部报道延迟降幅为厂商场景数字 | 是 reprojection/inpainting 的延迟优化，不是生成新轨迹的视频渲染器 |

### 6.3 为什么 DLSS 不是扩散，必须明确区分

1. **输入合同不同**：DLSS SR/FG 的输入是游戏引擎已经生成的当前/前一帧彩色、深度、精确的逐像素 MV、相机矩阵、投影/抖动等（FG 指南 p.2–3、p.19–21；SR 指南 p.9、p.16）。它优化的是对已有渲染的**重建/插值**。扩散生成器（如 DriveRender/Wan）的输入是噪声、文本、几何投影/参考、历史；它要生成没有渲染器输出的目标视角画面。两者的优化目标、错误模式和可验证性不同。
2. **没有多步随机去噪**：DLSS 的 SR/RR 每次评估得到重建帧；MFG 对每个中间帧索引评估一次（或使用拆分网络的缓存），没有显式噪声水平/反向 SDE/ODE 轨迹，也不是通过 classifier-free guidance 采样。DLSS 4.5 的“5× compute”只说明网络更重，不能证明其生成机制是扩散。
3. **时间性来自游戏运动场与历史缓冲**：Transformer 的跨帧注意力/光流预测解决时间一致性，仍以引擎的渲染和运动信息为中心。ADLR 报告 §2.1 指出运动矢量对镜面高光、反射、UI 不准确，深度对透明/粒子也不完整，系统必须**学习何时信任这些引导、何时补全**；这正说明它不是“有 MV 就自动完美”，对错误引导同样敏感。
4. **产物边界**：MFG 只生成两个真实渲染帧之间的中间时刻，必须等待帧 2，不降低输入延迟；不能创造缺失的相机视角、遮挡后长期内容、不存在的车体结构。SR 增强会改变高频细节，对需几何/证据保真的驾驶重建可能是幻觉来源，而不是真值来源。
5. **闭源/硬件绑定**：DLSS 通过 NGX/Streamline SDK 集成，只有编译后的 SDK/驱动模型，没有可下载的训练权重/训练代码；MFG 6×/FP8 依赖 RTX 50 系列（DLSS 4.5 SR 可在 20/30 系跑但 FP8 代价高）。RTX 3060 12GB 可运行部分 DLSS SR，但不能照搬 5090 的 MFG/6×或 13GB PiD 结果。

### 6.4 哪些思想可迁移到 DriveRender，哪些不可

| 可迁移（需本地验证） | 不可直接迁移/应避免 |
|---|---|
| 像 SR/FG 一样显式把**屏幕空间运动场、深度/可见性、相机矩阵、遮挡/置信度**作为辅助条件，而不是仅 RGB/文本；DriveRender 已有目标/参考 Plücker rays、投影几何和静态点缓存，可进一步加 2D flow/visibility confidence、动态物体 mask 与遮挡图 | 不能调用 DLSS 来替代 DriveRender 的生成主干：没有游戏引擎实时渲染缓冲/真值 MV/每像素深度，Wan 是离线或窗口式生成；DLSS 也没有 DriveRender 的相机轨迹/点云条件协议 |
| “**几何可信处用对齐/累积，几何不可信处用生成先验**”的思想：对应 ADLR 报告 §2.1 的 motion trust 问题；DriveRender 可据此对高置信静态投影区域做确定性复用，对低置信/遮挡/动态区域才让扩散补全 | 不能把帧生成理解为“免费 2× 帧率/零延迟”：FG 指南 p.2–3 明说需要未来帧、插入会带来时延；DriveRender 的观测延迟是采集/窗口等待，不是渲染排队，不能靠插帧消除 |
| **前馈轻量时序超分/细节增强器**：以当前低分生成帧、前帧、投影流动、置信度为条件，低延迟输出高分辨率增强帧；先离线测质量—时延，再谈实时 | 不能拿“DLSS 4.5 SR 5× compute/1ms MFG”当 3060 的预算：这些是 RTX4090/5090、FP8/Tensor Core、闭源固定管线结果；3060 没有原生 FP8 加速 |
| **缓存/拆分网络**的工程思路：每个输入帧对算一次重部分、每输出帧算轻部分（ADLR §2.2.1）；对应到 DriveRender 可分离窗口级几何/历史编码与逐帧轻量细化，避免每输出帧重算全条件 | 不能把 DLSS 的“补洞/光流”当成新视角生成；它只补帧间遮挡小块/插值，不重建未观察的车体/道路结构；DriveRender 当前主要失败是跟车缺车、重影、结构不对，需几何/多视角，不是帧插值 |

---

## 7. 对 DriveRender 的严谨判断与建议

### 7.1 当前约束（项目证据）

- [README](../../../README.md#L13-L25) 记录：默认质量锚点为 **V15 两步**，**V21 全一步**的质量仍有下降（对 V15 教师 MAE 15.98 vs 两步/加参考 6.70）；测试平台为 **RTX 3060 12 GB**；主流实验/视频分辨率是 **320×192**（以及 640×368 的早期 V8 对照）；37 帧约 4–6 秒（不含投影/模型加载/传输/写盘；“实时”尚不能宣称）。[TODO](../../../TODO.md#L25-L30) 的近期目标是先稳定 5 张新图/秒，再验证 10–20 张/秒，并强调真实采集延迟、因果历史与 60 秒漂移。
- 当前是 **Wan2.1 因果视频 VAE + 文本/几何/参考/历史四流 DiT**，在 latent 空间做去噪；[论文精读档](../../official/paper-reading.md) 指出 VAE 编码/解码的因果缓存和首块 17 帧/后续 20 帧的窗口结构。任何像素方案都要么替换整个 latent 主干（代价极高），要么**先把已有 latent 解码成像素再处理**（保留 Wan 主干的输出，做增强/解码研究）。
- 图像质量失败模式（README/TODO）：旁车车顶横纹、车尾融进路面、边角与旁车变形、缺车/重影。**这些主要是几何条件/遮挡/动态对应与模型表征的问题，不是单纯 VAE 解码分辨率不足**。像素空间生成不会自动解决缺车/重影；反而可能生成更锐利的错误结构，必须用几何/多视角证据约束。

### 7.2 像素建模可能帮到哪里（按风险从低到高）

**A. 输出端像素细节/伪影修复（最值得先做小实验）**
- 做法：冻结 Wan 与 VAE，在解码后的 320×192（或某个 2×/4× 显示尺寸）上训练一个**轻量单步条件残差精修器**（可借鉴 DiP 的局部 U-Net + 全局特征条件、PixelDiT 的低维逐像素调制；暂不把整篇 pMF 搬来）。输入可包含：VAE 解码帧、Warp 投影 RGB/valid mask、源图高置信区域、相机/射线特征、前窗历史/运动场；输出残差只作用于低置信/VAE 伪影区域，几何高置信区域用确定性 warp 保底。
- 监督：离线可用 V15 两步教师画面、同段高质量参考、或源相机真实帧在有效投影区的重投影误差作辅助；**不要把单步输出当唯一真值**。先训练 1 步，保持 Wan 输出不变，做消融：不加几何条件 vs 加；只在低置信 mask 加 vs 全图。
- 为什么合理：DiP 证明 0.3% 参数的卷积 Detailer 在 co-train 时可把大 patch DiT 的高频细节从 FID 5.28→2.16（同样有限训练预算；p.7 Table 2）；PixelDiT 证明逐像素低维路径+压缩可把 XL 像素模型做到 1.61。DriveRender 已有比 ImageNet 类别更强的几何/参考像素条件，理论上比“无条件补真实细节”更可控。
- 关键风险：若精修器只追感知锐度，会强化旁车横纹/生成不存在的车顶；须以几何保真/身份稳定为否决指标。**Post-hoc 修复不参与 Wan 去噪，无法修复 VAE latent 已丢的结构信息**（如小字/远车），只能处理解码后的高频/纹理；对 VAE 信息丢失的上限要有预期。

**B. 用带噪 latent 条件的像素生成解码器统一“解码+上采样”（中期研究，不是短期生产）**
- 做法：在 Wan 因果 VAE latent 上训练 PiD 式 adapter，但需改两点：时间维——把 latent 的因果时间窗/缓存纳入条件，解码器须加时序注意力/跨帧一致性正则；条件维——保留 DriveRender 的几何投影/参考/位姿条件，而不是只保留 PiD 的文本条件。可先考静态整窗解码，后考窗间缓存。
- 可能收益：如果目标输出分辨率提高到 640×368/1280×720，VAE 解码器 + 独立 SR 的串联时延/显存会增长；PiD 的 512² latent→2048² 只需 4 步、约 1 s（5090）、约 13 GB，且用 σ-gate 可利用提前终止的 latent。这比训练整段 video pixel diffusion 更接近现有部署形态。
- 关键阻碍：
  1. **video 未验证**：PiD 只有单帧；每帧独立解码会产生高频闪烁，尤其车体边缘/纹理，违背 DriveRender 的 37 帧/60 秒连续性要求。
  2. **条件与先验不匹配**：PiD 从像素 T2I 先验起，DriveRender 是驾驶几何条件、几乎没有高质量目标视角 GT；不能只加载 nvidia/PiD 权重。
  3. **训练成本**：论文 1.3B parser 先验 + adapter + DMD2；128×H100 级训练，12GB 单卡只能小规模 LoRA/推理，不等于可复现。
  4. **显存**：2048² decoder peak 13.0 GB（5090、编译），超过 3060 12GB；4096² 22.5GB。即使在 320×192/640×368，需重测 adapter 激活与共存，不能按比例乐观。

**C. 真正把生成主干改成 latent-free pixel video diffusion（不建议近期做）**
- 必要性低：现有 320×192 下 token 数很小（将像素 p=16 与 Wan 典型 latent 8× stride + patch2 相比，patch token 数同阶；瓶颈更可能是 1.3B/14B 主干与多步/NFE，而非 VAE 分辨率）。从零像素视频扩散需要重训时间注意力/因果窗/四流条件，且六篇论文没有视频证据。
- 若未来要做，应直接继承已验证架构组件：PixelDiT 式**两层低宽像素路径+token compaction**、DiP 式**局部卷积细节支路**、JiT 式**x-prediction + v-loss**、PixelFlow 式**按分辨率分配计算**（离线/批处理场景）；但先用小模型在真实驾驶窗口上验证时序与几何，不可先训练大模型。

### 7.3 12GB RTX 3060 的现实预算与红线

- **训练**：PixelDiT-XL 797M、1.3B T2I、pMF-H 956M、PiD 1.3B 的完整 AdamW 训练/微调都放不进 12GB；即使用 LoRA/梯度检查点，时间注意力/像素路径的激活也可能超出。可行的先导实验是**冻结主干、只训 <10M–50M 的局部残差头**，或蒸馏/推理验证；任何“复现论文 FID”承诺都不现实。推理可尝试量化/分块，但量化是否破坏 1-NFE 稳定性须测。
- **时延**：PixelDiT T2I 在 A100 fp16 也仅 **0.33 samples/s @1024²（25步）**；pMF 1-NFE 是 **1 次网络前向**，不是“总时延 1 ms”；PixelFlow 最后阶段占 80%；PiD 的 4 步是 4 次高分辨率像素网络评估，5090 上 2048² 约 0.98 s，3060 会更慢。任何关于实时 10–20 张/秒的承诺必须先在目标分辨率、batch=1、含 VAE/条件编码/显示回执的端到端计时中成立。
- **显存**：PiD 在 256² decoder 已 10.3 GB（编译），2048² 13.0 GB；3060 上同时驻留 Wan、文本编码、几何条件、CUDA Graph/缓存会 OOM。可行路径是分段卸载/CPU offload 或将像素模型作为离线后处理，但会增加时延并破坏流式；不要引用 5090 13GB 作为“3060 可跑”的依据。
- **分辨率**：320×192 下全像素 p=16 只有 20×12=240 个 patch（若沿用 PixelDiT XL 的 311 GFLOPs@256² 不可直接缩放，因为通道/文本不同；但对 DriveRender 而言应先用 320×192 做 proof-of-concept，再考虑 640×368；直接上 1024² 没有部署意义且成本按 §4.1 超线性增长）。
- **评测红线**：不能以 ImageNet FID、无参考 MUSIQ/NIQE 或视觉“更锐”作为替换默认的依据。最低门槛应是：同一当前/历史/相机/种子下，与当前基线比较 _几何重投影误差、遮挡/动态对应、非幻觉（源证据不一致区）、成对 MAE/LPIPS/边缘 F1、帧间闪烁/长时漂移、端到端时延与显存_；对含缺失证据的区域单独统计，不以整体均值掩盖。

### 7.4 建议的最小实验顺序（带 go/no-go）

1. **先量化瓶颈（0）**：在 V21 或 V15 两步流程中分别计 Wan 去噪、VAE 解码、Wan 编码、条件处理、显示的 GPU 中位/P95 时间与峰值显存；统计现有 VAE 解码的伪影类型与占比。若 VAE 解码不是主要时延/画质瓶颈，PiD 式 decoder 的 ROI 很低，应停止该分支。
2. **离线像素细节器（1，冻结 Wan）**：固定 Wan/V15，单帧/窗口级 1 步残差细节器（受几何/参考/置信度条件，低维 PiT 或小 U-Net），只用已存在的高置信数据/教师输出训练；先在 5 个工程窗口上对 V15 两步教师做盲评。Go：成对几何误差不升、感知/边缘改善、时延增加 <10–15%；No-go：感知升但几何/重影指标退化，则不进入视频流程。
3. **因果/长时验证（2）**：若 (1) 过门，用连续 37 帧和 60 秒回放看闪烁/漂移；加前窗历史（latent 或 decoded feature）而不改变 Wan 的生成 latent。此步通过前不写“实时”。
4. **只有 (0)–(2) 都过，且确认要上采样到 ≥2× 显示分辨率**，才评估 PiD 式 decoder：先把 PiD 官方代码在 12GB 上试运行 256²/512² 的显存/时延（仅作预算），再评估视频 temporal adapter 的训练数据与算力。否则保留 Wan VAE + 轻量确定性/回归式上采样，不引入第二套扩散模型。

---

## 8. 关键出处清单

**本地 PDF（均已用 pypdf 验证可读；页码为物理页）**

- **PixelFlow**：Shoufa Chen et al., *PixelFlow: Pixel-Space Generative Models with Flow*, arXiv:2504.07963v1，2025-04-10，12 页；[本地 PDF](../papers/pixelflow_2504.07963.pdf)；[原文](https://arxiv.org/abs/2504.07963)；[代码](https://github.com/ShoufaChen/PixelFlow)。重点：p.3–4 §3.2–3.4（级联/架构）、p.5 Table 3（步数/CFG）、p.7 Table 4–5、p.8 Limitations。
- **JiT**：Tianhong Li, Kaiming He, *Back to Basics: Let Denoising Generative Models Denoise*, arXiv:2511.13720v2，2026-01-07，18 页；[本地 PDF](../papers/jit_2511.13720.pdf)；[原文](https://arxiv.org/abs/2511.13720)；[代码](https://github.com/LTH14/JiT)。重点：p.3–4 §3（x/ε/v 与损失空间）、p.5–7 §4（架构、Table 2、Alg.1–2、Table 5–6）、p.8 Table 7–8、p.9 附录。
- **PixelDiT**：Yongsheng Yu et al., *PixelDiT: Pixel Diffusion Transformers for Image Generation*, arXiv:2511.20645v2，2026-04-16，25 页；[本地 PDF](../papers/pixeldit_2511.20645.pdf)；[原文](https://arxiv.org/abs/2511.20645)；[代码](https://github.com/NVlabs/PixelDiT)。重点：p.3–5 §3.1–3.2、p.5–6 §3.4/Table 1–4、p.8–9 §4.5、p.12 Table 7–8、p.17 Table 15–16。
- **DiP**：Zhennan Chen et al., *DiP: Taming Diffusion Models in Pixel Space*, arXiv:2511.18822v3，2026-03-26，25 页；[本地 PDF](../papers/dip_2511.18822.pdf)；[原文](https://arxiv.org/abs/2511.18822)；[代码](https://github.com/NJU-PCALab/DiP)。重点：p.3–5 §3、p.5 Table 1、p.7 Table 2、p.8 Table 3、p.18 Appendix C。
- **pMF**：Yiyang Lu et al., *One-step Latent-free Image Generation with Pixel Mean Flows*, arXiv:2601.22158v3，2026-05-09，13 页；[本地 PDF](../papers/pixel_mean_flows_2601.22158.pdf)；[原文](https://arxiv.org/abs/2601.22158)；[代码](https://github.com/Lyy-iiis/pMF)。重点：p.3–4 §4.1–4.3、p.4 Alg.1、p.5 §4.4、p.6–8 Table 2–7、p.11 Table 8。与 `F:\AgenticRobot\driverender_github\Pixel Mean Flows.pdf` 的 SHA-256 完全相同（本档验证），故不另作版本。
- **PiD**：Yifan Lu et al., *PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion*, arXiv:2605.23902v1，2026-05-22，22 页；[本地 PDF](../papers/pid_2605.23902.pdf)；[原文](https://arxiv.org/abs/2605.23902)；[项目页](https://research.nvidia.com/labs/sil/projects/pid/)；[代码](https://github.com/nv-tlabs/PiD)；[权重](https://huggingface.co/nvidia/PiD)。重点：p.5–7 §3、p.8–9 §4.2、p.10 Table 1、p.11 Table 2、p.14 Table 3/§4.6、p.15 Fig.9。

**NVIDIA 官方资料**：见 §6.1 的官方链接、题目和 [web/](./web/) 下对应本地快照；本地 PDF 指南的物理页引用：SR 指南 p.9 §3.1、p.16 §3.6；FG 指南 p.2–3（overview/MFG）、p.19–21（MV/Depth/必需的相机数据）。ADLR DLSS4 技术报告 §2.1–2.2（帧插值难点、拆分架构）、§3.1（Transformer RR 4×计算/2×参数、FP8）、§4（Transformer SR）、§5（Frame Warp）。

**DriveRender 本地背景**：[README](../../../README.md#L13-L25)、[TODO](../../../TODO.md#L25-L30)、[官方论文精读](../../official/paper-reading.md#L187-L211)（四流/因果 VAE 缓存）；本报告未重新运行 DriveRender，所有项目数值均来自这些现有记录。
