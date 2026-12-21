# FlashRender、Waypoint-2、GenOne：少步渲染、可分离去噪与一次生成多视角

> **范围与证据口径（截至 2026-12-20）**：本档直接通读三篇本地论文全文（含附录、补充材料），并把论文陈述、表格报告值、本档算术与仓库核对分开标注。**FR**＝FlashRender（物理 PDF 页码 pp.1–24）；**WP2**＝Waypoint-2（pp.1–15）；**GO**＝GenOne（pp.1–19）。三篇均为 arXiv v1 预印本，不是本档独立复现。涉及 DriveRender 的现状，只引用本仓库已有精读/实验记录或公开仓库可核对事实，不改参考代码、不把论文主张当成已发布能力。机器可读数据见同目录 [render-world.json](render-world.json)。  
> **本地论文**：[FlashRender](../../../papers/training-special/flashrender-2609.03563.pdf)、[Waypoint-2](../../../papers/training-special/waypoint2-2612.08135.pdf)、[GenOne](../../../papers/training-special/genone-2611.41524.pdf)。**本档结论均针对这三份快照**；仓库状态是网页/临时克隆核对，可能随时间变化。

## 0. 结论先行

1. **FlashRender 的核心不是“更精细的几何 warping”，而是把隐式生成式渲染的源视频表示先“搬到目标视角”，再蒸馏。** 它是 implicit 路线：不反投影深度、不构造点云、不做像素级重投影或覆盖掩膜；推理时只用源视频潜变量、目标相机轨迹和文本。所谓 RETA 用冻结 VGGT 的**目标真值视频特征**作训练期对齐监督，把源流中间特征拉向目标视角，以减轻“采样步数一变，实际相机运动/物体落点就变”的现象；RETA 网络不参与推理（FR p.2–5 §4.1、p.15–16 §A、p.19 §C.3；仓库 `inference.py`/`vggt_alignment_loss.py`）。
2. **FlashRender 的 4-NFE 速度是真实但口径很窄的 B200 离线成片数字。** 480×832、单卡 B200：49 帧弧线右移 5 s、81 帧弧线左移 10 s、121 帧拉远 21 s（FR p.1 Fig.1）。主表 0.2 min 相对多步 FlashRender-MS 的 6.5 min 约 32.5×，论文的“25× lower sampling cost”精确对应每步 CFG 的 2×50＝100 次网络评估降到 4 次；0.2 min 是四舍五入值，且表格只计视频生成模型、不等同于包含定轨/字幕/加载的端到端时延（FR p.7 Table 1 注）。没有消费级 GPU、流式首帧或相机到屏幕延迟数据；作者明确 2-NFE 会明显退化（FR p.20 §C.4）。
3. **Waypoint-2 给出目前最清楚的可分离“上下文一次编码、去噪反复调用浅解码器”实证，但它不是相机受控 NVS。** 30 层上下文编码器每潜帧只跑一次并维护因果 KV 缓存，16 层解码器每步只看当前帧；4 步蒸馏下编码器＋解码器 6.04 TFLOPs/潜帧，对比同 46 层单流的 25.20 TFLOPs（4.2×）。RTX 5090 上 720×1280、含解码 74.62 FPS（75 为四舍五入）；但 RTX 3060 只有 11.72 FPS，且单步/两步的收益分别只剩约 1.4×/2.5×（WP2 p.6–9 Tables 3–5、Fig.6）。模型吃文本、键鼠/滚轮和帧率，不吃目标相机位姿，也没有几何投影或参考视图。
4. **把它迁移到 DriveRender 四流几何 DiT，不是改几行代码。** DriveRender 每窗联合去噪 5 个目标潜帧，并让目标流在每一层与历史 H、投影几何 G、参考 R 直接自注意力；SCD 的收益恰来自把这些跨帧/上下文交互移出每步瓶颈。要保留几何锚定，必须证明压缩后的上下文足够支撑像素级约束；还要重新训练四流模型，且把“当前帧”改成逐潜帧生成会改动现有 17/20 帧窗口与联合时间一致性。更现实的近期动作是保留现有主干、继续缓存每窗固定条件、加入少步一致性的诊断与训练正则；完整 SCD 四流分支只能作为有算力时的长期研究，不能宣称“装上即 4.2×”。
5. **GenOne 的“生成一次、渲染多视角”是共享场景潜变量，不是先做显式 3D 重建再投影。** 冻结 Wan 2.2 VAE 特征经 Q-Former 压成一条与相机数无关的全局场景 token 序列 Z（33 帧、7 机位时 25,515×48），射线与时间戳只在编码调制及目标视角查询时进入；新训练一个 0.78B 条件流匹配 DiT 生成 Z，场景解码器再把同一 Z 解码到任意请求机位的潜变量。7 路同窗输出从 102,060 降到 25,515 个噪声 token，35 步采样 29 min 14 s→2 min 49 s，是作者最干净的**同模型、同架构 per-view profile 对照，10.4×**（GO p.3–4 §3、p.7 Table 3、p.12–13 §6.1–6.4）。
6. **但 GenOne 的 27 min/10 min/2 min 不是可横向当作墙钟的“谁更快”。** 表 3 明说时间是**所用 GPU 的时间之和**：Cosmos 2.5-MV、Cosmos 3-MV 各用 8×H20，GenOne 与同模型 per-view profile 各用 1×H20。按聚合 GPU 时间，27:02/10:48/02:49 对应约 9.6×、3.8×、10.4×；换算到单次墙钟，8 卡并行的对手要再除以约 8，论文测的是吞吐成本而非单请求延迟。GenOne 自身 3 s、7 机位片段仍需 2:49 采样、3:35 总计，35 步，不是实时/因果/闭环模型（GO p.2、p.7 Table 3、p.14 §9.1）。
7. **GenOne 的共享表示对多相机一致性有合理收益，但不能直接解决 RealityView 的任意高机位轨道。** 训练与生成评估是固定 7 相机 rig 的校准视角：3 路 t=0 作上下文，另外 4 路是同一 rig 的留出相机；还额外给定覆盖整个片段的**未来 3D 车辆框/类别**。作者把“更多灵活相机布局、长时、流式、闭环”列为未来工作（GO p.13 §6.3、p.14 §9.2）。共享 Z 是射线条件查询的软约束，不是投影/遮挡的硬几何约束；其解码器加 VAE 的 RGB 解码反而随视角数线性增长：1→7 视角，采样恒定 168.96 s，RGB 解码 6.40→44.84 s，占新增 38.83 s 中的 38.43 s（GO p.8 Table 7）。
8. **公开可得性必须纠正一个传闻：** FlashRender 已有官方 PyTorch 代码、三阶段训练脚本、三个 HF 权重与 Apache-2.0；Waypoint-2 在核对时未找到官方 2 代码/权重；题面所给 `lty2226262/GenOneView` 返回 HTTP 404，官方项目页指向的是 `lty2226262/GenOne`，其仓库到快照只有 README，明说 “Code and checkpoints are coming soon”。见 §2.7、§3.7、§4.5。

---

## 1. 三个系统分别在解决什么

| 维度 | FlashRender（FR） | Waypoint-2（WP2） | GenOne（GO） |
|---|---|---|---|
| 任务 | 任意长度源视频＋目标相机轨迹→同长度新视角 retake，保留场景动态并补不可见区 | 文本＋键鼠/滚轮→实时交互式下一帧；游戏/第一人称视频世界模型 | 多相机驾驶视频：初始若干相机帧→共享场景表示→一次性解码 7 路同步视频 |
| 输入是否完整视频 | 是；离线非因果，整段源视频同时可见 | 否；自回归只用过去上下文和当前动作/提示 | 生成时只给 t=0 的 3 路帧＋全片段未来车辆框；非流式 |
| 相机/动作条件 | 目标机位轨迹＋源机位；Plücker、RoCE、逐帧相对位姿 | 逐 RGB 帧的按键掩码、鼠标位移、滚轮；无相机位姿 | 编码器输入各源机位 rays/timestamps；解码器查询目标机位 rays/timestamps |
| 几何来源 | 隐式：RETA 训练时对齐 VGGT 目标视频特征；**无显式点云/深度/投影** | 无显式 3D 几何；游戏引擎/第一人称先验只在数据分布里 | 学的全局 scene tokens＋车辆框投影高斯掩膜；**无显式 BEV/占用/3DGS** |
| 生成骨干 | 微调 Wan2.1 1.3B camera-control DiT，源/目标潜变量联合自注意 | 30 层上下文编码器＋16 层帧内解码器，SCD | 场景编码/解码各 12 层×768；0.78B 的 20 层×1536 流匹配 DiT 生成 Z |
| 推理预算 | 最终 4 NFE；多步基线 2×50 NFE | 每潜帧 1 次编码＋N=4 次解码＋1 次 VAE 解码 | 35 步 DPM-Solver++(2M)＋1 次共享 Z 的渲染＋逐视角 VAE 解码 |
| 主要卖点 | 少步下相机一致性与画质接近多步；训练三件套互补 | 消费者 GPU 720p 实时；容量可主要放在一次编码器 | 生成成本与输出相机数解耦；同 Z 可换射线、分辨率、视角数 |
| 最大边界 | 仅离线成片，要求整段输入；非显式几何；2 NFE 退化；B200 | 非驾驶/非相机控制；上下文窗口有限；小卡骤降；不保证 3D 一致 | 分钟级离线片段；固定 rig 与未来框；代码/权重未发布；额外视角贵在解码 |

**读法。** 三篇不是同一任务的三个“更强基线”：FR 直接改 DriveRender 相近的 camera-controlled generative rendering 的**少步训练**；WP2 提供的是**推理计算重排的架构证据**；GO 提供的是**跨相机共享随机变量的表示学习证据**。下面逐篇拆开，最后统一回到 RealityView。

---

## 2. FlashRender：隐式相机重拍的少步化

### 2.1 精确任务、隐式路线与“采样步数依赖的相机控制”

**任务。** 给定源视频 `V_src` 和目标相机轨迹 `P_tgt`，生成沿新轨迹的 `V_tgt`，既要换视角，又要保留原视频中物体的动态、补出遮挡/不可见区域。应用包括电影/虚拟制作、把相机放到物理上难以拍摄的位置、稳定抖动素材（FR p.2 §1）。它是视频到视频的 camera-controlled generative rendering，不是从零文生视频，也不是纯几何重建。与 FR 最接近的显式路线先用单目深度/点云沿目标轨迹 warp 再生成修复，质量受深度和重投影误差制约；隐式路线直接在（源视频、目标轨迹、目标视频）三元组上训练，相机与源潜变量联合条件（FR p.2–3 §2）。FR 明确选择隐式路线，**没有 Warp 模块**。

**要解决的不是普通少步模糊，而是采样步数改变相机语义。** 作者报告：同一源视频和同一目标轨迹，改变采样步数（如 4/12/50）会改变生成视频的视角幅度、场景尺度、动态物体落点及新视野内容；他们把这一现象称为 *sampling-step-dependent camera control*，并视作多步生成模型粗离散化的关键表现。对应地，干净源 token 与带噪目标 token 的几何对应在每个去噪时刻都要重新建立，轨迹更弯，MeanFlow 的少步平均速度更难学（FR p.2 §1、p.4 §4.1、p.16–19 Appendix B/C.3）。Fig.7–8 是定性及 pairwise PSNR 证据：不同步数输出间的一致性 FlashRender-MS 最好；Fig.3/8(b) 是训练轨迹曲率下降。因此“RETA→低曲率→MeanFlow”是一条经验可测的因果链，而不是仅凭命名推断。

### 2.2 源视频表示与相机条件：论文写法及仓库核对

- **基座与分辨率。** 论文写从预训练 **Wan2.1-1.3B-CamCtrl** 微调；训练视频统一 81 帧、480×832；8×RTX PRO 6000、global batch 8、三阶段约两周（FR p.4 §4.1、p.15 §A）。仓库实际配置的基座更具体：`PAI/Wan2.1-Fun-V1.1-1.3B-Control-Camera`，HF config 的 `base_model` 为 `alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control-Camera`，加载前先用 `adjust_to_FlashRender` 改 DiT。本地临时克隆的源码配置显示 30 层、hidden 1536、12 heads、FFN 8960、patch `[1,2,2]`、`in_dim=32`、24 通道 camera adapter。**论文没有报告新增相机/对齐模块后的总可训练参数，只说 1.3B 基座；不能把“1.3B”当成含所有适配器的精确总数。**
- **Plücker 相机条件。** 目标相机参数转成 Plücker ray，经 camera adapter 做 token 级条件；仓库 `ray_condition` 计算 6 维 `(o×d, d)`，`SimpleAdapter` 用 pixel-unshuffle、卷积和残差块把 24 通道 ray/pose 输入嵌入到 DiT 维度。融合方式沿用 camera-control 的 RoCE（rotary camera encoding）：每块自注意力的 Q/K/V 加相机依赖的旋转相位，目标/几何等空间对齐 token 共享 3D RoPE 索引（FR p.4 §4.1、Fig.2；仓库 `diffsynth/models/wan_video_camera_controller.py`、`wan_video_dit.py`）。这不是 DriveRender 的“每 token 加 Plücker 线性嵌入”；两者的具体注入算子不能混名。
- **双流与相对位姿。** 论文：源、目标潜变量沿 token 维拼接，在自注意力里共享 3D RoPE；两流都使用由**目标**轨迹条件化的 RoCE，使位置相位对齐；再给源流每个潜帧加源→目标相对位姿 `P_src^{-1}P_tgt` 的嵌入。源位姿可给定，也可由 ViPE 估计（FR p.4–5 §4.1、Fig.2；p.15–16 §A）。实际推理代码对 `.mp4`/目录先 BLIP-2 取字幕、ViPE 取源位姿，再用 JSON 相机轨迹构造目标位姿和 `rel_poses` 后调用 Wan pipeline。**这些都是生成前成本，不在论文生成模型 runtime 内。**
- **文本不是本文主贡献。** 正/负提示经 UMT5 文本编码器进入交叉注意力；评测时用 BLIP captioning，多步 CFG=5；仓库默认负提示是中文质量负面词。最终 4 步 `inference_mode=any` 每步只前向一次，CFG 在蒸馏目标里被烘焙。

> **仓库与论文差异提示。** 论文把基座简称为 Wan2.1-1.3B-CamCtrl；仓库与 HF 权重卡明确是 PAI/Wan2.1-Fun-V1.1-1.3B-Control-Camera，并同时有 target 与 source 的 Plücker/camera latent 输入。论文 Fig.2 为清晰省略了 text/timestep/AdaLN 细节。若做严格复现，以固定 commit 的代码与配置为准并报告差异，不能把论文简化图当成全部算子。

### 2.3 RETA：表示转换与对齐，为什么能消除步数依赖

**定义。** 设生成 DiT 第 8 块的源流隐藏特征为 `x_src=f_θ(V_src)`，冻结 VGGT 对**训练目标视频** `V_tgt` 提取、再经带相机 token 的单层全局自注意力增强的特征为 `y_tgt=sg(f_VGGT(V_tgt))`。用轻量 3D 卷积 `h_φ` 投影源特征后做逐 token 余弦相似度对齐（FR p.5 §4.1 Eq.8）：

`L_RETA(θ,φ) = −E[ (1/N) Σ_n sim(h_φ(x_src[n]), y_tgt[n]) ]`，`sim` 为余弦相似度；Stage 1 总损失 `L_1 = L_CFM + 0.1 L_RETA`。

**为什么。** 没对齐时，源 token 保持源视角结构（干净、与时间步无关），目标 token 却是带噪的且随 denoising timestep 改变；模型每步都要重新建立同一对几何对应，导致采样步数改变实际相机控制。RETA 直接改变**源**隐藏表示，使其已经带有目标视角结构，再让目标流去读取它；这样对应关系尽量不依赖当前噪声级别。作者称其为“把源→目标转换内化到源流”，并显示 PCA 中源特征结构真正改变；VideoREPA 主要改善目标表示、源流变化小，性能甚至不如无对齐（FR p.5、p.8 Table 2、p.19 §C.3、Fig.14）。这不是把 VGGT 点云喂给推理，而是用目标视角语义/几何特征作训练教师。RETA 还在 Stage 2 保留（用来稳住已学表示）；Stage 3 学生/fake-score 训练时两者都不用 RETA，仅依赖已训练好的权重与蒸馏损失（FR p.6 §4.2–4.3、p.16 §A）。推理 `adjust_to_FlashRender(..., training=False)` 不建 `alignment_loss`，保存权重时也只留下可训练 DiT 子集，VGGT 不进入成片网络。

**实现核对。** 官方仓库 `flashrender_utils/vggt_alignment_loss.py` 用 `VGGT.from_pretrained("facebook/VGGT-1B")`，`Conv3d(dim, vggt_model.embed_dim, kernel_size=(1,3,3), padding=(0,1,1))`；输入目标帧先双线性缩到 518×518，再 `shortcut_forward(..., num_layers=1)`，取 patch 特征并时间上插值到潜帧网格；源特征和目标特征 L2 归一化后取负内积均值。`model_fn_wan_video` 在 `i == alignment_layer_index-1` 时截取第 8 块特征。**这些具体实现细节是仓库事实，论文只需给出 Eq.8 的高层描述。** 论文没有报告对齐损失的收敛值、VGGT 变体或各块层敏感性，只做第 8 层与 VideoREPA/无 RETA 对照。

### 2.4 MeanFlow 与 on-policy flow-map 蒸馏

**平均速度。** MeanFlow 学有限区间 `[r,t]` 的平均速度 `u(z_t,r,t)=1/(t−r)∫_r^t v(z_τ,τ)dτ`，恒等式 `u(z_t,r,t)=v(z_t,t)−(t−r)∂_t u(z_t,r,t)`；从 `z_t` 一步跳到 `z_r=z_t−(t−r)u_θ(z_t,r,t)`。训练目标把瞬时速度用 JVP 展开，视频大模型用有限差分近似 JVP（论文给 δt≈0.005），并采用 iMF 的稳定化/自适应权重（FR p.3–6 §3、§4.2 Eq.2–11；p.15–16 Algorithm 1）。具体：用两个独立 `U(0,1)` 经 shift `s=5` 变换后排序得到 `t≥r`，另以 0.5 概率设 `r=t`、0.1 概率设 `r=0`；`t` 的嵌入用 `e_{r,t}=0.75 emb_t(t)+0.25 emb_r(r)`，`emb_r` 从 `emb_t` 初始化；CFG scale ω=5 的目标速度按 Eq.11 烘焙进回归目标，避免推理双前向。**Stage 2 是续训 20k 步，不是新网络。**

**Stage 3 固定四步。** teacher 是 Stage 1 多步流模型，student 是 Stage 2 MeanFlow。与 AnyFlow 的任意步目标不同，FR 只优化推理实际用的固定 schedule：4 个区间由 `(t1,t2,t3)=(0.249,0.499,0.749)` 与端点 0/1 构成（FR p.6 §4.3 Eq.12；Algorithm 2）。从高斯噪声按 4 次平均速度更新得到自 rollout `ẑ0`，再按随机 t 加噪；用 teacher 与可训练 fake-score 的 score 差做 DMD/VSD 更新 student，同时加 DMD2 式对抗损失：teacher 冻结块特征输入判别器，真假特征由同一带噪方式得到，`L_GAN=E softplus(−D(f_fake))`，λ_GAN=0.03。fake-score 由 teacher 初始化并在 student 自生成样本上做 CFM；每 4 次 fake/discriminator 更新配 1 次 student 更新、lr=1e-5、5k 步（FR p.6 §4.3、p.16 §A；仓库 `configs/base.yaml` 给出 `student_update_freq:5`、feature_indices `[15,22,29]`、R1 等工程细节）。论文 Appendix C.2/Table 4 还显示把 AnyFlow 式 `L_DMD+L_MF` 换成 `L_DMD+L_GAN` 有增益；这不是“只有 MeanFlow”，而是平均速度预训练＋分布匹配/对抗精修。

### 2.5 主表、消融与泛化：数字和作者主张逐项核对

**设置。** DAVIS 50 个源视频×ReDirector 10 条目标轨迹＝500 例；视觉质量用 VBench Aesthetic/Imaging，生成帧间几何一致性 Dyn-MEt3R（越高越好），与输入/多视角一致性 MEt3R（越低越好），相机控制 TransErr、RotErr（越低越好）。多步比较为 2×50 NFE（CFG 双前向），少步为 4 NFE；多步 FlashRender-MS 就是 Stage 1 RETA 模型。DyCheck 取前 81 帧、给定相机轨迹，评估 OOD（FR p.6 §5.1、p.7–9）。

**Table 1（FR p.7）—DAVIS 主结果**

| 方法 | 类型/NFE | Runtime min | Aesthetic↑ | Imaging↑ | Dyn-MEt3R↑ | MEt3R↓ | TransErr↓ | RotErr↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CogNVS | 显式 2×50 | 2.2 | .2160 | .4300 | .6845 | .4036 | .0768 | 10.878 |
| TrajectoryCrafter | 显式 2×50 | 1.9 | .5046 | .6071 | .7338 | .3272 | .0697 | 9.115 |
| Vista4D | 显式 2×50 | 75.9 | .5095 | .6527 | .7812 | .3123 | .0223 | 2.371 |
| ReCamMaster | 隐式 2×50 | 6.5 | .5064 | .6461 | .7857 | .3472 | .0292 | 2.347 |
| ReDirector | 隐式 2×50 | 6.5 | .5149 | .6668 | .8477 | .3073 | .0165 | 1.666 |
| GeoAlign | 隐式 2×50 | 6.5 | **.5250** | .6683 | .8532 | .3111 | .0149 | 1.495 |
| FlashRender-MS | 隐式 2×50 | 6.5 | .5214 | .6625 | .8491 | .3059 | .0143 | 1.486 |
| NeoVerse | 显式 4 | 0.5 | .5012 | **.6715** | .7523 | .3619 | .0343 | 3.495 |
| ReDirector-FS† | 隐式 4 | 0.2 | .5038 | .6437 | .8351 | .3492 | .0179 | 1.746 |
| GeoAlign-FS† | 隐式 4 | 0.2 | .5083 | .6478 | .8465 | .3161 | .0158 | 1.528 |
| **FlashRender** | 隐式 4 | **0.2** | .5182 | .6654 | **.8571** | .3071 | **.0122** | **1.236** |

† FR 把自家 MeanFlow/on-policy 配方套到这两个基线的少步变体。**关键核对：** FlashRender 4 步的 Aesthetic .5182 低于多步 GeoAlign .5250，也低于自家 MS .5214；Imaging .6654 低于 NeoVerse .6715、多步 GeoAlign .6683 和自家 MS .6625；MEt3R .3071 略差于自家 50 步 MS 的 .3059。它真正的优势是 **Dyn-MEt3R .8571、Trans Err .0122、RotErr 1.236 全表最佳**，以及相对多步在相机控制上更好而非全面碾压。作者的结论大意也是“几乎全部指标最佳、与 MS 接近且相机控制显著更好”。不能写成“4 步全面超过 2×50 步”。

**Table 2（FR p.8）—消融**

| 变体 | Aesthetic↑ | Imaging↑ | Dyn-MEt3R↑ | MEt3R↓ | TransErr↓ | RotErr↓ |
|---|---:|---:|---:|---:|---:|---:|
| FlashRender-MS + DMD2 | .5166 | .6629 | .8447 | .3190 | .0129 | 1.544 |
| FlashRender-MS + DMD2 + DFD | .5213 | .6535 | .8556 | .3138 | .0126 | 1.324 |
| **FlashRender（全配方）** | .5182 | .6654 | .8571 | .3071 | .0122 | 1.236 |
| RETA→VideoREPA | .5079 | .6434 | .8451 | .3390 | .0163 | 1.514 |
| w/o RETA | .5150 | .6558 | .8513 | .3367 | .0139 | 1.685 |
| w/o MeanFlow（跳 Stage 2） | .5132 | .6312 | .8444 | .3215 | .0128 | 1.294 |
| w/o distillation（跳 Stage 3） | .5140 | .6580 | .8564 | .3119 | .0143 | 1.311 |

结论应精确：去掉 RETA 后 MEt3R .3071→.3367、TransErr .0122→.0139、RotErr 1.236→1.685，输入内容保持与相机变差；换 VideoREPA 更差（MEt3R .3390、RotErr1.514），支持“要对齐的是源→目标视角转换，不是泛语义特征”。去掉 Stage 2 主要伤 Imaging .6654→.6312 与 Dyn-MEt3R；去掉 Stage 3 在固定 4 步下 RotErr/TransErr/MEt3R 变差，说明平均速度预训练和 on-policy 分布修正互补。以上均为作者单种子表值，无方差/置信区间。Appendix C.3 的步数扫描（Fig.11、13）显示 RETA 与 MeanFlow 在多个步数下组合最好，且无 RETA 的 MeanFlow 仍有步数依赖退化。

**DyCheck（FR p.9 Table 3）**：只比较隐式法（显式法要 LiDAR 等额外尺度对齐）。FlashRender 4 NFE Aesthetic .4454/Imaging .7487/Dyn-MEt3R .8424/MEt3R .3323，优于所列多步及少步隐式基线；PSNR 10.47 低于多步 ReDirector 10.82，作者归因于场景尺度与真值不一致，仍称在少步法里 fidelity 最好（LPIPS .669 对比 ReDirector-FS .684、GeoAlign-FS .680）。这说明泛化到新目标轨迹有一定证据，但不是全局最优保真，也没有真实任意用户轨迹的延迟/失败率统计。

### 2.6 速度、硬件与 NFE：21/10/5 s 到底说明什么

- **原始数字。** Fig.1（FR p.1）：480×832、单张 NVIDIA B200、只用 4 NFE；49 帧输入配弧线向右（arc right）生成 5 s，81 帧弧线向左 10 s，121 帧拉远 21 s。折算平均成片吞吐约 9.8、8.1、5.76 RGB 帧/s（本档算术：帧数/秒数）；这是离线整段成片，不是逐帧流式延迟，也不是首帧等待。Table 1 的 `0.2 min` 与 81 帧约 10–12 s 同一量级；表中只计视频生成模型（多步为 2×50 次评估），因此不具备“总时延”含义。
- **25× 的正确来源。** 多步 2×50 NFE（正负 CFG 两次）→4 个单次 flow-map 更新，评估次数 100/4=25。墙钟表值 6.5 min 对 0.2 min 约 32.5×，但 0.2 min 只有一位小数，不能把 32.5× 当更精确的实测加速；25× 是采样成本的理论计数。Stage 3 把 CFG 蒸进单次预测，所以最终推理没有额外负分支。
- **硬件边界。** 作者只在图中给了 B200 的秒数、表 1 也只列上述 GPU 运行时间，没有 RTX 3060/4090/5090 的 FlashRender 复现数字；B200 属数据中心 GPU，显存/内存带宽/支持算子与 DriveRender 本机 12 GB RTX 3060 不可比。本文也没有编码器/VAE/解码各段占比、冷启动、加速框架、峰值显存或 CUDA Graph 数据。
- **质量边界。** Appendix C.4（p.20）明确极低预算退化：2-NFE 时 MeanFlow 已难消离散化误差，后续 on-policy 也受限（Fig.13）；动态物体定位在移动输入相机下仍弱于专门 4D 重建；未来工作才是接入自回归流式生成。因此 4 步是论文实证的甜点，不能推论 1–2 步保持同等质量或实时可部署。

### 2.7 训练数据、代码与权重：实际公开到什么

- **公开代码。** 官方 `https://github.com/byeongjun-park/FlashRender` 在 2026-12-20 可访问；本档临时克隆 HEAD `fb8ac6b21a80e3d3befc9a0b664648b791e6ee75`（2026-09-08）。包含 `inference.py`、`evaluate.py`、`train.py`、`train_meanflow.py`、`train_onpolicy.py`、`configs/base.yaml`、`flashrender_utils/`、依赖与 Apache-2.0 LICENSE。README 标记 ICLR 2027 official implementation；论文 PDF 本身只标 Preprint，本档未独立核会。 
- **权重。** Hugging Face `byeongjun-park/FlashRender` 提供三份 `.safetensors`：Stage 1 `epoch_20.safetensors`（约 1.54 GB）、Stage 2 `meanflow_epoch_20.safetensors`（约 1.58 GB）、Stage 3 `onpolicy_epoch_5.safetensors`（约 1.66 GB，默认最终模型）；模型卡明说**只含可训练参数子集，不是独立 diffusers checkpoint**，bf16（相对位姿 token 与每块 RoPE phase MLP 为 fp32），须用仓库代码 patch 基座后 `strict=False` 加载。基座从 ModelScope/HF 另外下载。许可 Apache-2.0。
- **训练。** 论文：MultiCamVideo＋SynCamVideo；8×RTX PRO 6000，global batch 8，81 帧 480×832，总计约 2 周；Stage 1 20k 步、lr 1e-4，只更新相对位姿/RoPE 相位/自注意与交叉注意等；Stage 2 20k 步、lr 3e-5；Stage 3 5k 步、lr 1e-5（FR p.15–16 §A）。仓库 `configs/base.yaml` 取 `max_epochs:20/20/5`、每 epoch 1000 steps，和 20k/20k/5k 对得上；训练数据目录与下载链接、可选 BLIP-2 caption、特征抽取脚本均公开。实际数据主体不随仓库分发，使用者的数据/基座/第三方权重许可须分别核对；本档未下载数据或运行训练。

---

## 3. Waypoint-2：可分离因果扩散（SCD）

### 3.1 任务定位与输入输出

WP2 是 Overworld 的实时交互视频世界模型，目标是在**消费级 GPU** 上从文本和低层键鼠输入自回归生成 720p 游戏/第一人称视频。作者强调许多世界模型用相机 pose 作动作，不能表达“不移动相机但改变世界”的交互；WP2 直接学逐帧按键掩码、2D 鼠标位移、滚轮，并支持可变的文本提示（WP2 p.2 §1、p.3 §3 Eq.1）。每个潜帧对应 **4 个连续 RGB 帧**；每个 RGB 帧配一个动作向量，拼成该潜帧的 4 个 control tokens。它**没有**目标相机位姿、刚体保持、多视角一致性或显式几何条件，因此不是 DriveRender 的替代，而是“如何把反复去噪做便宜”的方法参考。

### 3.2 高压缩因果视频自编码器

单独训练的自定义视频 AE：编码器对 4 帧 720×1280 的 chunk **独立**编码，不跨 chunk 做时间压缩，得到 `15×32×128` latent，通道 RMS 归一化，相对 RGB 总标量压缩 180×；解码器因果地以上一重建 chunk 的**最后一帧实际重建**为条件，blend 到每个解码层，循环输出实现跨 chunk 高保真细节，而非只看上一潜帧。原因是他们观察到既有 chunk-causal 编码器 latent 跨块冗余、去掉时间处理几乎不损重建；让解码器看自己的前次重建可补回丢失高频（WP2 p.3–5 §4、Fig.2）。损失为平滑 L1/StopGrad 归一化像素项＋DINOv2 ViT-B/14 感知特征损失，λ=0.2；先带随机噪声训练编码器，再冻结编码器只微调解码器。Table 2（p.5）：5000 个 33 帧 held-out clips 上 WP2 AE PSNR 34.70/SSIM .9354/LPIPS .1005/FVD 4.530；Waypoint-1.5 用 TAEHV、先下采样到 512×1024 再回 720p，为 31.01/.8956/.1058/16.95。**这是重建，不是生成画质；180× 压缩也不是无损。** 作者亦承认更少时间冗余可能提高潜空间内在维度、增加世界模型读取历史难度。

### 3.3 SCD 到底分离了什么：一次上下文编码 vs 每步帧内去噪

**公式。** 把流匹配速度网络分解为 `h_t=E(x_<t, a_≤t, c_≤t)` 与 `v̂_t=D(x_t^σ, σ, h_t)`（WP2 p.5 §5 Eq.5）。编码器每生成一个潜帧只处理一次最新帧，用**帧因果注意力**并把它对应的 keys/values 追加到缓存，输出归一化上下文嵌入；解码器接收当前带噪帧 token、条件 token 和该嵌入，在**严格帧内注意力**下每个去噪步预测速度 `ε−x_t`。历史、动作/提示、过去噪声信息都由 h_t 携带，解码器自身不保留跨帧 KV，不每步重读过去画面。条件包括：Qwen3.5-4B 冻结文本编码器（取 9 层 hidden）＋4 层连接器（64 个 thinking registers、28 个输出 registers）压成固定 text tokens/global vector；每 RGB 帧控制 token；源帧率嵌入；噪声级（编码器看 context 噪声级，解码器经 AdaLN 看当前噪声级）；可学习 BOS embedding 供无历史的 T2I/首帧（WP2 p.5–7 §5、Table 4）。
 
**配置与缓存。** 总可训练 1.49B（Table 4 注明不含冻结文本编码器与自编码器）：编码器 30 层、width 1536、24 query/12 KV heads、0.78B；解码器 16 层、width 1536、12 heads、0.45B，带 8 条 U-Net 式 long skip 和 value residual；总 46 层。每潜帧 512 tokens＝480 spatial＋28 text＋4 control；latent 覆盖 4 RGB 帧。编码器跨帧注意力是全上下文缓存 **64 个潜帧＋4 个 pinned 帧**，即定长帧因果 KV cache，不是无限历史、不是压缩成固定向量后丢弃全部记忆。解码器无跨帧 KV，仅靠 h_t 调制并只在当前 480 个空间 token 内注意。Stage IV 的位置编码会把 pinned 帧的时间位置重映射到窗口内以免越界（WP2 p.6–8、Table 4、§6）。**参数占比小注：** p.7 正文说编码器/解码器/“其余为 autoencoder”，Table 4 又把 autoencoder 排除在 1.49B 之外；两处口径不够一致，本档只引用明确列出的 .78B/.45B 与 1.49B，不推算自编码器精确参数量。

**成本分解。** 每潜帧推理是一次编码器前向＋N 次解码器前向＋一次 AE 解码，`C_SCD=C_E+N C_D`；单流如 WP1.5 每步都把全深度跑在全历史上。作者在满 64+4 上下文下数矩阵乘：一次编码器 4.08 TFLOPs，其中 80% 花在缓存注意力；单步解码 0.49 TFLOPs。Table 3（WP2 p.7）：

| N（每潜帧去噪步） | 1 | 2 | 4 | 8 | 16 | 48 |
|---|---:|---:|---:|---:|---:|---:|
| SCD 总 TFLOPs | 4.57 | 5.06 | **6.04** | 8.00 | 11.92 | 27.58 |
| 同 46 层单流 TFLOPs | 6.30 | 12.60 | **25.20** | 50.39 | 100.79 | 302.36 |
| 单流/SCD 比值 | 1.4× | 2.5× | **4.2×** | 6.3× | 8.5× | 11.0× |
| 同等成本下可容纳的单流层数 | 34 | 19 | 11 | 7 | 5 | 4 |

这不是“模型免费快 4×”，而是用等深/等宽反事实说明：SCD 可在同一帧预算内放更多容量；实际部署用不用满由画质决定。TFLOPs 只数 Transformer 矩阵乘，不含 AE。实测 latency（Fig.6）四步解码器约占 25%，编码器 63–66%，AE 解码约 10%，和 68% encoder FLOPs 占比相符。**对于 DriveRender 最要紧的是表中 N=1/2/4 的收益梯度。** 官方 1.3B 两步与一步分支面对的正是 N=1–2：理论杠杆约 1.4×/2.5×（同深比较），不是白拿 4.2×。 
 

### 3.4 五段训练：T2I 解码器→双向视频→因果→长上下文→少步蒸馏

论文 p.2 摘要列四阶段课程，p.8 §6 单列 Distillation 为最后步骤；Table 9（p.14）给每阶段步数/窗口：

1. **Stage I：T2I 解码器预训练。** 配对图文，encoder 留作未初始化且不提供上下文，解码器只吃可学习 BOS 与文本，等价于 T2I DiT；让同一套 DiT 参数先学视觉去噪与图文对应。加 Chefer 等的自蒸馏损失（EMA teacher 在较低噪声输入上提取中间特征对齐）。350k steps，单帧，global batch 64，K=1 decoder draw，Self-Flow token ratio 0.2。Table 6：50 Euler steps、CFG 5 下 FID 10.29、SigLIP2 8.55，对比真图经 AE 的 FID 1.49、SigLIP2 7.51；作者指 CFG 偏重提示遵循，可能抬 FID（p.9）。 
2. **Stage II：双向视频预训练。** 加入编码器，零初始化其 AdaLN gates 与输出投影使初始无跨帧信息；所有帧取双向注意力，编码器输入加噪（前缀最多 2 个干净 seed 帧）。输入时间前移一格，即 t−1 帧 token 映射给解码器生成 t。视频 clip 从 8→64 潜帧；text/control dropout 独立，便于分开 guidance。阶段步数 short 425k＋long 50k。Table 7 显示此阶段在 256 个 2 s held-out 游戏片段上生成分布质量最佳（如 text+controls KDD/JEDi .39/.09，越低越好），但它是非因果双向教师。 
3. **Stage III：因果适配。** 编码器改为 frame-causal 掩码，teacher forcing，过去帧交干净潜帧；不再给 seed 帧。由于解码器每步便宜，训练时一次 encoder 前向生成 h_t 可服务多份独立噪声的 decoder draw（短/长两档 K=4），摊薄编码成本；关闭 Self-Flow 辅助损失。short 25k、long 50k steps。Table 7 此阶段 raw 质量明显变差（text+controls KDD/JEDi 1.43/.18）。注意中间变差不等于最终模型差：后面有长上下文与自生成蒸馏。 
4. **Stage IV：滚动窗口＋pinned 帧长上下文。** 按推理缓存布局训练：旧帧滑出 64 潜帧窗口，BOS 加最初几帧永久 pinned，并重映射其时间位置；序列长度从 144 增到 256 潜帧（作者称约 17 s 视频），50k steps。阻止长 rollout 漂移。作者在 p.11 Fig.9 还量化：窗口满后 BOS 获约平均缓存帧 1.4×注意力，其他 3 个 pinned 各约半；多数来自前 4 层，类似 attention sink。这是“pinned 有用”的机制证据，不是新相机几何。 
5. **少步蒸馏。** 最终把因果教师蒸成每潜帧 4 步的学生：先 MeanFlow 损失，目标里同时**烘焙文本与控制的 CFG**，所以每步单次前向，不需常规双分支；再像 Self-Forcing 做 on-policy 自回归 rollout，用 DMD 对冻结因果教师＋可训练 critic 精修。为吞吐，采样 rollout 时不保存梯度，再并行重处理开梯度（借鉴 Solaris），而非逐帧反向。论文没给这部分步数、batch、学习率或耗时。**不要把“SCD”与“MeanFlow”混成一个东西：SCD 是推理时编码器/解码器分离；MeanFlow 是最后少步化的训练目标。**
6. 优化器：矩阵多用 NorMuon（lr 1e-3，momentum .95，wd .01），零/一维参数、embedding、输入输出投影用 AdamW（lr 1e-4，β=(.9,.95)，wd .01）。数据只说是游戏与第一人称现实录像，加上互联网文/图/视频；**没有数据集名称、小时数、过滤/版权规则、训练硬件/加速器小时**。 

### 3.5 720p 75 FPS 的口径、GPU 横向结果与画质

**Table 5（WP2 p.9）—BF16，生成帧/秒。** “Generation only”两列均从空缓存起、排除解码，WP1.5 数值取自其论文；最后一列是 WP2 满上下文、包含自编码器解码：

| GPU | WP1.5 generation only | WP2 generation only | WP2 with decoding |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell | 87.76 | 123.42 | 101.04 |
| **RTX 5090** | 66.28 | 89.80 | **74.62**（摘要取整 75） |
| RTX 4090 | 66.60 | 71.67 | 59.08 |
| RTX 3090 | 21.60 | 35.12 | 28.58 |
| RTX 3070 | 14.45 | 20.50 | 16.87 |
| RTX 3060 | 8.80 | 14.28 | **11.72** |
| H200（数据中心参考） | 168.86 | 234.80 | 151.53 |

- **口径。** 摘要/贡献写“RTX 5090 720p 75 FPS including decoding”：精确为 74.62，即每潜帧对应 4 RGB 帧的满上下文解码吞吐。WP1.5 是 512×1024、1.28B、63 FPS（Table 1 旧引用）而 WP2 为 720×1280、1.49B；比较主证据是 Table 5 的 generation-only。作者“在每张 GPU 都比 1.5 快”指前两列同口径生成（16.87 vs14.45 等）；若把 WP2 含解码列去比 WP1.5 不含解码列，4090 上 59.08<66.60，不是同一口径。WP1.5 没有给出含解码的对应数字；不能把 WP2 的 74.62 与 WP1.5 的 66.28 当作同模型/同分辨率的端到端对照。任务 Table 1 的其他世界模型 FPS 来自不同模型/硬件，作者自己注明不可直接横比。
- **延迟。** Fig.6 每潜帧总延迟 H200 约26.4 ms、PRO6000约39.6、5090约53.6、4090约67.7、3090约139.9；60 RGB fps 预算 66.7 ms。这些是稳态吞吐分解，不含冷启动、调度、显示、输入设备。消费者实时成立的前提是强 RTX 40/50 或 RTX PRO 级 GPU；3060 只有约 11.7 RGB fps，不能外推“消费级都实时”。 
- **控制保真（Table 8 p.10）。** 104 个 4 s 真游戏窗口，用 inverse dynamics model 从生成视频反推键鼠、Depth Anything 3 反推相机旋转。真视频 Key F1 .86、鼠标方向误差 2.0°、旋转一致性 .88；WP1.5 .88/4.3°/.64；WP2 .91/1.8°/.87。数字支持键鼠条件在游戏分布内很贴近真游戏；它不是绝对轨迹误差，也不能证明生成器真的是 3D 一致世界或能泛化到驾驶相机。 
- **画质 Table 7（p.10）。** KDD/JEDi 越低越好，Distilled text+controls .45/.09，接近双向 Stage II 的 .39/.09；带 inference engine 的 WP2 为 .67/.10，WP1.5 engine controls only .66/.22。Table 7 的 “Distilled model” 与 “inference engine” 是不同测量条目，后者是该推理引擎下的质量报告，数值略退；不能把蒸馏模型的离线数字自动当作最终引擎无代价。Text-only/controls-only/seedless 也都给出，均差于双条件；seedless distilled1.50/.24 明显差于有 seed 的 .45/.09，说明初帧/历史条件影响很大。 
- **算力披露缺口。** 论文未报训练总 GPU 时、数据规模、蒸馏迭代数、模型显存或 p95 延迟；只能核到架构、课程超参与上述作者测量的吞吐/质量。 

### 3.6 对 DriveRender 四流几何 DiT 的适配判断

**现状（本仓库精读，不冒充本档新测）。** DriveRender 官方 1.3B/14B 是 Wan2.1 自回归视频渲染器，每窗维护历史 H、噪声目标 Z、投影几何 G（含 alpha/motion 掩码）、可选参考 R，四流拼成一条自注意力序列 `[H;Z;G;R]`，每步整网联合去噪约 5 个目标潜帧，只输出 Z 速度；每窗的条件嵌入只在 denoise 外准备一次，但所有 Transformer 层仍随 NFE 重算。官方 RealityView 预览是 reference-free，R 为空；自研 V15+refs 的离线窗首尾参考（含未来窗尾）是画质锚点但不是因果条件。[DriveRender 精读 §4.1–4.3](../../official/paper-reading.md)、[release gaps §6 D10](../../official/release-and-gaps.md)、[A1 实测](../../experiments/A1-official-runtime.md)、[A2 契约](../../experiments/A2-geometry-reference.md)。

| 迁移问题 | 论文给的事实 | 对 DriveRender 的判断 |
|---|---|---|
| 能否把已有 H/G/R 的每步重算换成一次编码？ | WP2 编码器每潜帧一次、解码器仅当前帧每步；容量多数在编码器；N=4 才 4.2×，N=1/2 约 1.4×/2.5×（Tables 3–4） | **不是 drop-in。** 现有 Wan 权重在每层联合注意 H/Z/G/R 上学到条件交互；强行拆开丢的是几何-噪声对齐能力。要保留 G 的像素级约束，至少要把 G/H/R 的 K/V 或紧凑条件保留给浅解码器，并重新训练全部交互层。 |
| DriveRender 的“5 个目标潜帧/窗”能直接当“当前帧”吗？ | WP2 的 current frame 是单个潜帧（4 RGB）；一次只生成下一个潜帧，h_t 来自前文 | **时间粒度不同。** 现有窗联合去噪 5 潜帧（首窗 17、后续 20 RGB 帧），若逐潜帧 SCD 会改变联合时间建模、VAE 缓存节拍与误差累积；把 5 个潜帧和四流当一个“大帧”则解码器内部仍重算全部条件，省不到核心成本。 |
| 质量/漂移代价？ | 因果 Stage III raw KDD/JEDi 比双向 Stage II明显差，靠长上下文、自生成 on-policy DMD 才把分布拉回；长上下文之后 raw Stage IV 也未全面优于 Stage III，蒸馏后 seed/no-seed 差大；30 s 仅定性，记忆/小卡/长 rollout 是作者未来工作（p.10–12） | SCD 的吞吐收益与“浅解码器+压缩上下文能否保几何细节/动态车、长期不漂”耦合。DriveRender 的主要质量矛盾是遮挡/动态/侧向覆盖，不是通用游戏纹理；没有针对驾驶 NVS 的 MEt3R、投影对齐、误车率验证前不能假设 SCD 不伤几何。 |
| 哪些思想可低成本借鉴？ | ① 容量放一次编码器、重复部分做浅；② 固定冻结上下文用 KV/embedding 缓存；③ pinned 初始锚防漂移；④ 训练时摊薄 encoder、最终 on-policy 少步化 | ① 是长期分支；② 现有每窗缓存可继续 profile，但静态条件嵌入缓存不等于跳过 Transformer 层；③ 可做“首窗生成锚帧始终可见”的消融，但要改掩码/RoPE 并验证不挤占短窗 token；④ 与现有 DMD/rollout 方向一致，单列对照。 |
| 资源现实？ | 1.49B 模型四阶段预训练、游戏/互联网大规模数据，训练算力/数据未披露；论文只证明消费级**推理**快 | 本机 12 GB 3060 适合推理/小规模 LoRA，不适合从零复刻 SCD 四流基座。最佳姿态是把 WP2 当架构与测量先例，不是本周工程任务。 |

**小结。** SCD 真正启发的是“把与噪声无关、只在脑中算一次的东西从 NFE 环里拿出去”，而非简单砍层。DriveRender 已有**每窗**固定条件准备一次的缓存（本仓库报告），这已是同方向的小步；继续沿此方向应先在现有前向里做阶段计时，明确每步 attention 中 H/G/R 占多少、哪些 K/V 可跨 NFE 复用、能否用 FlashAttention KV cache 重排而不改变数学。若计算图/权重结构不变，这些只能省部分投影/编码，不能宣称 WP2 的 4.2×。若重写联合注意力则必须重新训练并经多窗、长时、动态车和几何一致性验收。 

### 3.7 公开可得性（2026-12-20）

论文只给项目页 `https://over.world/waypoint-2`，无代码/权重可用性声明。本档与[同日现有核查](../../training/notes/driving_world.md)一致：Overworld 的官方 `Overworldai/world_engine` 远程 tags 最高 `1.5.6`，Hugging Face `Overworld` 模型列表仅到 Waypoint-1/1.1/1.5 系列，没有 Waypoint-2 权重；项目页当前能打开但未给出可下载的 2 实现。论文未披露训练数据名、时数、教师来源、蒸馏超参或训练算力。**因此可以引用其架构/测量，不可当作可立即微调的公开基座。**

---

## 4. GenOne：一次生成共享场景，再按相机渲染

### 4.1 问题与核心变量

常规多相机生成维护 N 条相机特定视频潜序列，在扩散每步做跨视角注意；所有相机看同一道路/车辆，重复合成。N 路 self-attention 随 N² 增长，且必须额外机制维持一致性。GenOne 用一个全局共享的**时序化 scene-token 序列** `Z∈R^{K×d}` 取代 N 条生成变量；固定片段时长时 K 与相机数 N 无关，denoiser self-attention 对 N 为 O(1)。每个相机只是对同一个 Z 发查询，输出更多视角只增加场景解码与 VAE 解码（GO p.1–3 §1–3.1、Fig.1–2）。这与“每相机独立隐变量然后交换注意/做同步”不同；也不是先显式建 BEV/3DGS 再渲染，而是 Stage 1 用多视角重建目标**学出来的**紧凑潜空间。

### 4.2 Stage 1：Q-Former 场景编码器＋射线/时间查询解码器

**编码器。** 每路相机视频先过冻结 Wan2.2 VAE，得到 48 通道潜帧（空间 /16、时间 /4）；33 帧→9 个潜时间步。场景编码器 12 块、width 768、12 heads。将潜时间步分组：第一个单独一组，其余每两个一组，共 G=1+(T_lat−1)/2=5 组；每组用固定数量 learned queries 经 Q-Former 多视角汇总，得到时序排列的 Z。33 帧配置各组 query 预算为 2,835（首组）、5,670（后四组），K=25,515，d=48。输入潜特征受对应相机的 ray embedding 与 timestamp 经 AdaLN 调制；编码器输出对角高斯后验，训练时采样，KL 项保持稳定、可扩散；论文只明确训练时采样与生成时对 Z 加噪做 flow，未说明生成时是否取后验均值、随机采样或温度，属于缺口。（GO p.3–4 §3.2–3.3、p.12 §6.1–6.2、Fig.3、Table 8。）

**Region-aware capacity allocation。** 这不是分配不同 token，而是在固定预算下给车辆区域更大影响：将标注的 3D 物体框投到各相机视图，以框投影中心的 2D 高斯、按投影点估计协方差，每像素取各框高斯最大值得软障碍 mask M。mask 与 VAE 潜变量拼在通道维输入编码器（训练时 10% 样本把输入 mask 置零），同时用 M 加权像素重建 L1：`L_obj=Σ M·ℓ1(x̂,x)/Σ M+δ`（GO p.4 §3.3 Eq.1）。由于编码器已经压成少量 queries，mask 用来把有限容量导向动态车而不是显式扩充 token。Table 6（p.8）：前景 PSNR 无 mask 27.96、二值 bbox 29.52、Gaussian heatmap 29.78 dB；同一 checkpoint 的推断时 token 预算消融（p.7–8）：只用 75%/50%/25% queries 时 PSNR 平均下降 0.65/1.53/2.89 dB。说明固定预算并非无损，车辆前景与总 token 数是主要取舍。

**解码器与重建目标。** 场景解码器同样 12 块×768×12 heads；对每个目标视角，将**校准的 ray maps**（6 通道：3D 方向＋3D 原点）与时间戳嵌入成 query，对 Z 做 cross-attention，输出该视角视频 VAE 潜变量，再由冻结 Wan VAE 还原 RGB。训练：冻结 VAE，联合优化编码器与解码器，Encoder 预测对角高斯后验，采样后重建多视角；Stage 1 损失（补充 Eq.3）：`3L_rec+2L_LPIPS+3L_obj+2L_Haar+0.15L_GAN+1e−7 L_KL`，其中 L_rec 为有效像素 RGB 平方误差、L_LPIPS 用 VGG 感知、L_obj 为上式车区加权 L1、L_Haar 为一级 Haar 高频 L1、L_GAN 为 PatchGAN（判别器 masked hinge）、KL 朝标准正态。权重经 MGDA/层级分析选。Stage 1 用 8-bit AdamW、最终 lr 3e-5，分辨率从 96×192 渐升 480×864，单帧到最多 129 帧；训练 384 张 PPU-ZW810E、390.3 h（本档算术 384×390.3≈149,875 加速器小时）。（GO p.12–13 §6.1–6.2、p.5 §4.1。）

**与 3D 重建的关系。** 相机内参/外参通过输入 rays 与目标 query rays 显式进入，但场景内容只存在于学习到的隐式全局 token 与跨视角重建监督中；没有深度图、体素、BEV、点云、高斯原语或显式可见性 z-buffer。它更接近 SRT/LVSM 式的 geometry-free neural scene representation，受 3D 标注/Calibration 辅助，但并非从视频反解出可测量的米制 3D 场景。重建评测能支持“学到的 latent 保留多视角一致性”，不能支持“恢复真实几何/深度”的强主张。

**重建数字。** Table 1（GO p.5）对比 queryable baseline：GenOne floats/pixel 1.28e−2（静态），PSNR 30.52/SSIM .86/LPIPS .17，动态 PSNR 29.07/SSIM .86/LPIPS .16；SceneTok 1.52e−2 压缩相近但 PSNR 21.88/.59/.43 静态；MoVieS 10.74、PSNR25.92；4DGT75.0、20.26。表也列“上界”非 queryable 的 GAE 34.84/34.09、Cosmos3 33.97/32.77——**GenOne 虽优于可查询基线，仍低于重建上界约 4 dB 级，是有损瓶颈表示，不应宣称无损 3D 重建**。Table 2（p.6）跨视角 MEt3R（越低越好）：静态/动态 GenOne .5601/.5303，优于 MoVies .5909/.5693、SceneTok .6161（无动态）、GLD .7801/.7804、4DGT .7558/.7526。MEt3R 以 DUSt3R 几何与 DINOv2 特征两两度量，从特征一致性支持其共享 Z 的作用。 

### 4.3 Stage 2：在场景 token 空间做条件流匹配

**冻结 Stage 1。** 只训练一个 0.78B DiT 速度网络（20 层×1536、12 heads、输入 d=48；参数含 DiT 和 3D box/class 编码器，不含冻结的 scene encoder/decoder/VAE）。对训练片段的教师 Z 加噪 `Z_s=(1−s)Z+sε`，回归 `v_θ(Z_s,s,C)` 到 `ε−Z` 的 μ MSE，附加 `0.05 L_REPA`：将第 10 块 1536 维特征投到 48 维，对齐 stop-gradient 的 scene-token 目标特征（GO p.4 §3.4 Eq.2、p.13 §6.3 Eq.4）。AdamW lr 8e-4；训练 clip 长度随机取 {9,17,25,33}，概率 {.2,.2,.2,.4}；Stage 2 用 384 张 PPU-ZW810E、195.3 h＝74,995.2 加速器小时（补充 §9.1；本档对 Stage1 的乘积是算术，不是论文原文总数）。

**条件 C 很关键，不能省略。**
- 初始图像：默认 33 帧生成，给 t=0 的**三路相机**（left、front、rear-right）观测；冻结场景编码器把它们压成条件 token，与带噪目标 Z token 拼接，二者在 DiT self-attention 里交互，但 velocity 只读目标 token。因此是“从指定初始视角和未来布局合成世界”，不是从纯噪声无锚生成。
- 物体控制：**整段 33 帧的 3D boxes＋类别标签，包括未来时刻**；投到校准相机里编码类别、投影几何、框内射线，每潜时间步跨相机池化成 object token；解码场景 token 只通过**同一潜时间步**的 gated cross-attn 访问这些 object token（GO p.13 §6.3）。因此它近似“给定未来 3D 轨迹的驾驶场景合成”，不是因果动作条件世界模型。评估时所有基线都收到相同 3D boxes；GenOne 若缺这些标注，论文未提供可用退化结果。 
- 解码视角：目标相机的 rays/timestamps 不送进主 flow DiT 的 C 公式，而是冻结 scene decoder 查询 Z 时使用；所以一次 Z 采样后，可换目标相机射线求不同视角，不重跑 flow（GO p.4 §3.4）。 
- 训练时两种条件各以 0.1 独立丢弃；推理用 compositional CFG：`v_guided=v_U+w_o(v_O−v_U)+w_s(v_SO−v_O)`，`w_o=3.0,w_s=1.5`；U 无任何条件，O 仅物体条件，SO 两者都有。默认 35 步 DPM-Solver++(2M)。补充 §6.3（p.13）Eq.5。 

### 4.4 生成质量、速度与可扩展性：论文数字＋必要批判

**Table 4（GO p.7）—生成跨视角一致性。** MEt3R↓/VGGT depth align↓/RGB align↓：GenOne .58/.41/.13；Cosmos2.5 .60/.46/.14；Cosmos3 .60/.45/.14；MagicDrive-v2 .60/.49/.16。优势为小幅但方向一致，作者称与 Cosmos on par。未提供误差条；评测将每视角中心裁方、缩224×224，再对6对重叠视角算，VGGT 用双向投影，MEt3R 用 DUSt3R/DINOv2（补充 p.13 §6.4）。因此是对生成 RGB 的度量，不是真实驾驶安全或米制轨迹精度。 
**Table 5（p.7）—质量与参数。** GenOne 0.78B gFID 19.25/gFVD 82.05；HorizonDrive 1.42B 19.33/188.83；MagicDrive-v2 2.04B（在同训练集微调）30.01/203.81。gFID/gFVD 将全部片段、全部7视角、t=0 之外32帧池化，每片只采1样本；HorizonDrive 这里只作单视角参考基线，并非同口径多相机生成器。作者自述“competitive”，不是全面 SOTA；Magidrive-v2 数字显著差但模型与预训练不同，不能据此证明架构单独造成差距。 

**Table 3（GO p.7；补充 p.13 §6.4）—35 步采样/总推理的聚合 GPU 时间：**

| 方法 | 噪声潜 token 数 | 采样聚合 GPU 时间 | 总推理聚合 GPU 时间 | 设备 |
|---|---:|---:|---:|---|
| Cosmos 2.5-MV，35 步 | 408k | 27 min 02 s | 31 min 09 s | 8×H20 |
| Cosmos 3-MV，35 步 | 102k | 10 min 48 s | 12 min 46 s | 8×H20 |
| HorizonDrive，4 步 DMD | 408k | 3 min 19 s | 3 min 52 s | 1×H20（补充） |
| GenOne per-view-token profile，35 步 | 102k | 29 min 14 s | 31 min 32 s | 1×H20 |
| **GenOne 共享 Z，35 步** | **25,515** | **2 min 49 s** | **3 min 35 s** | **1×H20** |

- **数字自洽。** 102,060＝7×9×30×54 是七路 Wan VAE 潜格的 token 总数；共享 Z 25,515≈其 25%。2:49=168.96 s；3:35=215 s 与 Table7 七视角总计214.91 s 对上。相对 Cosmos2.5 采样 1622/169≈9.6×、相对 Cosmos3 648/169≈3.8×、相对同模型 per-view 1754/169≈10.4×（本档算术）。作者摘要的“10.4×”只取同模型 per-view 采样对照，最稳固，因为它共享同一 0.78B DiT 架构和 token 处理实现；对手是不同规模/预训练系统。 
- **聚合 GPU 时间≠用户等待。** 8 卡并行时 Cosmos2.5 理想墙钟约27:02/8≈3.38 min（采样），GenOne 2.82 min；Cosmos3 理想约1.35 min，墙钟反而可能比 GenOne 快，但消耗8倍硬件。论文没有给通信/扩展效率，不能把聚合时间除8当作已实测墙钟，只能说明“总计消耗的 GPU 时间”与硬件占用不同，不能宣传成单请求比所有对手快多少倍。计时从模型加载完、张量就绪开始，到输出视频张量，不含读数据、写文件、输入编码/预处理、模型加载；所有时间平均到 clips。 
- **同模型 per-view profile 未训练收敛。** 补充 §9.1 明说它只用于测采样成本，为 102,060 token、与 GenOne 同0.78B 骨干，直接复用共享 Z 训练出的权重/架构做长序列 profile；不是独立训练到匹配算力质量的 per-view 模型。因此该对照证明“短 token 序列在同一实现下显著省采样”，**不证明质量相同于训练充分的 per-view token 模型**，也不隔离质量随 token 压缩的变化。质量比较是与外部系统的 system-level 证据。 
- **视角扩展代价（Table 7 p.8）：** 同一 sampled Z 解码1/3/5/7个训练rig视角：采样恒168.96 s；scene decoder .71/.87/.99/1.11 s；RGB VAE解码6.40/19.21/32.03/44.84 s；总176.08/189.04/201.98/214.91 s。1→7新增38.83 s，其中38.43 s是潜→RGB解码、0.40 s是 scene→per-view latent，成本几乎全在 RGB decoder。本文固定7视角时RGB解码44.84 s占总数约21%；即使 flow 步数降下来，逐视角VAE解码会成为“多视角高分辨率”的新瓶颈。不要把“denoiser O(1) in N”写成“总时延 O(1)”。 

### 4.5 训练数据、算力、限制与发布状态

- **数据与算力。** NVIDIA PhysicalAI Autonomous Vehicles training split：153,625 个20秒训练 clips、约853.5小时原始视频；从训练留出99 clips评测。默认评测33帧、7相机、10 FPS、每视角480×864、匹配 FOV。Stage1/2 各384张 PPU-ZW810E、分别390.3/195.3小时墙钟；Stage2≈74,995加速器小时、Stage1≈149,875（本档乘积），训练总计约22.5万加速器小时量级，非小工程。Waymo/Argoverse 只是对 Stage1 做了各2,500步重建微调并展示定性结果，不是生成泛化定量。 
- **作者承认的边界。** 生成仅评估33帧片段；依赖**固定相机 rig、校准内外参、3D框标注，且未来物体布局已知**；Stage2 per-view baseline未训练到收敛；不同系统的规模/预训练/条件机制不同；更长时/流式/闭环是未来工作（GO p.14 §9.1–9.2）。任意浮动虚拟相机、真实新车/行人未经标注未覆盖、遮挡/反射/细结构压缩损失、depth/轨迹准确性均没有充分量化。Stage1重建展示可到96帧仅定性；Stage2只33帧。 
- **发布状态。** 官方项目页 `https://lty2226262.github.io/genone/` 的 Code 链接指向 `https://github.com/lty2226262/GenOne`，不是题面说的 `GenOneView`；后者本档 HTTP 404。`GenOne` 仓库在临时克隆 HEAD `576cb1089e771e664d1c728a2c2fa499ace36ab9`（2026-12-08）**只有 README.md**；README 徽章 Checkpoints “Coming Soon”，正文：“Code and checkpoints are coming soon! … developing GenOne v2 with faster pixel-space decoder … plan to open-source in future release”。未找到权重、训练代码、数据集或 LICENSE。论文开源承诺不能当作已可用。 

### 4.6 对 DriveRender / RealityView 多相机与轨道目标的意义

**为何共享潜变量有吸引力。** DriveRender 现在的生成变量是每窗、每目标相机的一条视频潜序列 Z；H/G/R 提供历史、显式几何和可选源图参考。若 RealityView 或后续多相机数据想要**同一时刻多个相机/多个轨道视角**的输出，独立去噪会产生重复但不完全一致的车、路缘和遮挡；GenOne 用一个 Z 让所有视角的查询在生成阶段就共享同一随机结果，理论上提高 cross-view coherence 并摊薄生成成本。GO Table2/4 的 MEt3R/depth/RGB alignment 小幅改善及 Table6 车辆掩膜前景增益，给出了合理证据；对统一多相机数据合成、离线教师、共享表示预训练是值得参考的方向。 

**哪里与 DriveRender 的几何约束相冲突，为什么不能直接替换。**
1. **硬几何 vs 软查询。** DriveRender 的 G 流是记录场景点云沿目标相机 Warp 得到的像素对齐投影，含覆盖/动态掩膜；它在每个去噪步直接与 Z 自注意力，可视作硬观测支持。GenOne 的 Z 是学习瓶颈，目标射线只作为 decoder cross-attention 的查询，不检查遮挡、深度、米制尺度或一致性；MEt3R .58 只比 .60 的基线好，不能承诺任意轨道不穿模、不漂车。把 G 去掉换 Z 会丢 DriveRender 最大强项——记录场景锚定。
2. **固定 rig 内插/留出 vs 任意高机位。** GenOne 的 “novel cams” 是同一训练相机 rig 的其余四路（例如 front-tele、rear-left 等），且初始三路与目标七路均有标定；不是训练外任意 360° 轨道。RealityView 的追车/环绕机位显著离开原车路相机外参和视野，车辆侧面、车顶、遮挡背面更多依赖先验生成，压缩共享 Z 没有见过的证据；其网络没有任何硬几何把生成拉回。作者明确把灵活相机布局、仿真泛化留作未来工作（GO p.14 §9.2）。
3. **动态车辆与 token 瓶颈。** 共享压缩越是省算，越考验有限 token 对多车、小目标、遮挡和快速运动的保留。GenOne 必须用投影车辆框的软高斯 mask 与前景加权重建专门救前景（Table6 +1.82 dB 前景），且25% token 会掉2.89 dB；其条件还直接给了整段未来3D框。DriveRender RealityView 输入只有点云/动态mask/可选过去前摄，无未来3D真值标注。把 GenOne 的“共享场景变量”用于真实部署，车辆运动监督/标注条件不可想当然获得。 
4. **离线分钟级 vs 实时窗口。** GenOne 一次35步、单H20采样2:49；7视角VAE解码再加44.84 s，且没有自回归缓存/流式滚动。DriveRender 官方基线虽也非真实流式，但按10 Hz短窗、少步、流式VAE缓存设计，目标是交互预览。直接换成 GenOne 主链会把延迟拉回分钟级，与 RealityView 交互目标相反。
5. **训练代价。** GenOne 0.78B DiT 只是 Stage2；还必须先有冻结的 Stage1 encoder/decoder和 Wan2.2 VAE，两阶段共约22.5万 PPU/GPU 小时级、数亿级token/固定数据管线。本机3060无法从头承担；也没有官方代码/权重可微调。 

**可落地的借鉴层级（本档分析）。**
- **近期（无需新大模型）：** 把“共享随机性改善跨视角一致性”的思想用于评估：若一个训练片段能产生多路输出，报告 MEt3R、VGGT depth/RGB alignment、动态车误出/漏出；保持现有几何流。GenOne 的 region-aware 前景加权损失可先在现有微调/头训练上小规模试（车辆投影mask来自现有几何），并同时看背景是否退化——这是本仓库既有路线里成本最低、可证伪的一条。 
- **中期（新训练但保留四流）：** 把多个目标视角的同源潜变量/共享表示作为**辅助目标或离线教师**，而生成仍由每视角 Z 配 G/R。可让共享 scene tokenizer只做表示学习，再对齐到 DriveRender 隐空间；需要验证共享表示是否真的提高多视角一致性而非只省算。 
- **长期（新架构）：** 若官方 GenOne 代码/权重/许可可用，离线生成额外相机伪数据做蒸馏教师可以研究，但必须保留真实标定/几何投影筛选，且**不得把生成器自己合成的目标视角当最终真值**；这是本仓库既有的数据治理原则。单虚拟轨道视角的 RealityView 当前没有必要为“多视角生成效率”改主链；最大收益更可能来自小规模 RETA/相对位姿/少步正则和推理缓存，而不是复制一个尚无代码的离线多相机系统。 

---

## 5. 横向综合：对 DriveRender RealityView 的三条可证伪路线

### 5.1 三者对“少步/实时/多视角”的贡献不同层次

| 目标 | 最相关的论文机制 | 证据强度 | DriveRender 能用在哪 | 不能推断什么 |
|---|---|---|---|---|
| 少步仍保相机准确 | FR RETA→MeanFlow→on-policy DMD/GAN | 单数据集主表＋消融＋OOD；代码/权重开放 | 训练期对齐源/参考特征到目标视角、低曲率 MeanFlow 配方、固定步 on-policy 精修 | B200 21 s≠3060实时；4 NFE≠1 NFE；离线配对源≠在线因果 |
| 每步去噪更便宜 | WP2 SCD 编码一次/浅解码每步＋缓存 | 架构FLOPs＋多GPU吞吐＋消融阶段；权重未开放 | 未来若重训可把静态上下文移出 NFE；近期先做条件缓存/阶段计时 | N=2仅约2.5×同深理论；当前四流架构不能直接套；非相机控制 |
| 多相机不重复生成 | GO 共享 Z＋Q-Former/射线解码＋region mask | 同模型token/采样强；外部质量对照弱于系统级；代码未开 | 长期多视角/离线共享表示与辅助损失、前景加权监督 | 固定rig留出≠任意orbit；35步分钟级；额外视角RGB解码线性涨；非显式3D |

### 5.2 给项目的建议（区分“已有事实”与“待做实验”）

1. **先做零训练的诊断：测“步数敏感”是否也是 DriveRender 少步化的主要瓶颈。** 对现有 1.3B 两步/四步或自研一步输出，在同源视频、同目标轨迹、同几何/参考条件下，比较不同 NFE（已有1/2/4步实验或教师中间步）的相机误差/重投影/动态车定位，以及 denoising 轨迹曲率（FR Eq.16可操作化）。若不同步数画面尺度/物体位置发散，RETA式源流对齐和采样步数一致目标值得投入；若现有 G 已让各步一致，RETA 的边际价值更低。**这是假设驱动的测量，论文没有在驾驶数据上报过。**
2. **近期可试的训练正则：目标视角特征对齐放在现有隐空间训练里，而不是推理时加 VGGT。** DriveRender 训练有 GT target video；可把中间源/参考/历史流特征投到冻结视觉几何特征空间做余弦对齐（FR Eq.8），先在小规模 LoRA/flow-matching 实验里与无对齐、随机投影、仅目标对齐等对照，检查是否降 curvature、提高少步相机/动态定位。注意：FR 是视频到视频 retake，源与目标时序有近似对应；DriveRender 的 G 是像素对齐投影、H/R是不同时刻/相机。对齐分支、层位、权重须重新设计；在3060 12GB上 VGGT-1B训练显存/时间可能不可行，需外部算力或换更轻教师（换教师就不再是论文复现）。在验证前不要把 RETA 写进结果声明。 
3. **继续已有少步蒸馏主线，别把 FR 当白拿加速。** 现有 DriveRender 已有引导蒸馏→PSR→rollout DMD 的论文/训练资产与本地 Q/S 实验；FR 对这条线的增量启发是：①先做表示对齐降低轨迹曲率，再学平均速度；②在真实固定少步 schedule 上自 rollout 做 on-policy 修正；③MeanFlow预训练与DMD/GAN互补（FR Table2/4）。可在已有云端实验条件允许时把“曲率/步数一致性”作为诊断和消融，而不是替换现有已验证目标。 
4. **SCD 只在测量后考虑“上下文侧缓存重排”。** 先 profile DriveRender 一次 NFE 里 H/G/R 的 KV 计算、attention 与 VAE 解码各占多少；把每窗固定条件准备已有缓存列清楚。若固定条件 per-step attention 占主导且四流交互并非学到不可拆，可研究把静态 G/R/H 编码为每层 K/V cache 供目标 query 每步读取，保留直接几何对齐；这其实仍需改注意力实现/可能微调，不能直接宣称 SCD。若 NFE 已降到1–2，WP2 Table3警示收益上限小；优先把 VAE 编解码/预处理/流式延迟优化好，比从零复制 SCD 更现实。 
5. **pinned 锚帧是相对便宜的长期漂移对照。** WP2 Stage IV 证实用固定初帧保留可防漂，注意力机制也有 BOS-sink 证据，但只在游戏生成、且需训练。DriveRender 已有“滚动尾 histories”；可先以推理时在可用 token 预算内额外保留首窗锚（需要RoPE位置/掩码正确）做消融，测长片误差累积、边界跳变和动态车；若 OOD/质量退化则停。不能把 BOS sink 直接外推到几何条件四流。 
6. **GenOne 只作为长期多视角/共享表示参考。** 单虚拟轨道摄像机当前主诉不是多相机生成冗余；把目标潜变量改成共享 Z 会丢硬几何和现有权重兼容性，收益只在小幅MEt3R且分钟级成本。近期最多借其“前景加权损失/投影软mask”和“多视角一致性评估”；完整共享场景 branch 留给有训练代码、权重、许可和足够算力之后。若未来做多相机 RealityView/环绕，要报告新增视角的 RGB 解码成本，并把 MEt3R/深度对齐/重投影作为验收，不只是flow token数。 

### 5.3 本档不能替读者越过的缺口

- **FR：** 未报告新增模块总参数量、VGGT对齐层/VGGT变体敏感性（论文只第8层）、多种子误差条、消费卡延迟、编码/解码分段、端到端时延、真实任意轨迹成功率；RETA在Stage3不使用，最终权重依赖教师/伪分数模型，训练配方总成本（含对齐 VGGT）未给完整显存/GPU时；4NFE外推1/2NFE不成立。数据虽有链接但下载量/许可/许可兼容未在本档审计。 
- **WP2：** 数据名称/小时/权利、训练总成本、蒸馏超参与步数、峰值显存、p50/p95延迟、长于30秒定量质量、3D/几何一致性、源码权重许可都缺；Table4与正文参数占比口径有歧义；轨迹/相机控制与驾驶任务未测。 
- **GO：** 官方 GenOneView URL错误/不存在；唯一官方仓库仅README，代码权重未发；没有训练后编码器采样温度、显存、峰值内存、多种子方差、任意相机轨迹、动态障碍物除车辆外标注、实时流式；Table3聚合GPU时间不能还原墙钟，per-view同模型仅性能profile不是训练收敛等价质量，外部基线规模/预训练不同；Stage1重建仍低于非瓶颈上界。 
- **DriveRender 对照：** 本档不运行其推理或训练；引用其现状均为本地精读/实验档案，截至快照。其正式论文速度（H20 121帧1/2/4 NFE 14.35/25.00/46.74 s，去噪阶段、省略VAE/上游几何）与FlashRender（B200 4 NFE 121帧21 s，离线成片）是不同芯片/实现边界，不能拿来做芯片归一化加速结论；本机3060实测（原生17帧冷24.838 s、稳态20.590 s；compact320×192 37帧5.693 s）见 [A1](../../experiments/A1-official-runtime.md)，只是不同分辨率/窗口的工程基线，不是论文复现。 

---

## 6. 来源索引

**论文（全部本地 PDF 已核对全文；引用页码为物理页）**
- Byeongjun Park, Byung-Hoon Kim, Hyungjin Chung. *FlashRender: Few-Step Generative Rendering via Camera-Controlled Video MeanFlow*. arXiv:2609.03563v1 [cs.CV], 3 Sep 2026. EverEx / Yonsei University / Korea University. [本地 PDF](../../../papers/training-special/flashrender-2609.03563.pdf), SHA-256 `4405863e693371e53a7eb877a4c2ac5505ffc028966787512d9cdcf16757bffa`, 24 pp. 关键：p.1 Fig.1；p.2–4 §1–3；p.4–6 §4 Eqs.2–14；p.6–9 §5 Tables1–3；p.15–16 §A；p.16–20 §B–C；p.20 §C.4。 
- Jerry Xiong, Rajit Rajpal, Andrew Lapp, Shahbuland Matiana, Mithun Hunsur, Liew Wei Pyn, Anmol Agarwal, Ryan Craig, Scottie Fox, Chris Foster, Elizabeth DaCruz, Carson Poole, Irene Park, David Rossi, Spencer Frazier, Louis Castricato（Overworld）. *Waypoint-2: A Separable Causal Video World Model for Real-Time Streaming on Consumer Devices*. arXiv:2612.08135v1 [cs.CV], 1 Dec 2026. [本地 PDF](../../../papers/training-special/waypoint2-2612.08135.pdf), SHA-256 `2d5dc3c865b75bf1a5288b57abf3f8d7518644368f7199a6b35cbfbebe745055`, 15 pp. 关键：p.2 Table1；p.3–5 §3–4；p.5–7 §5 Tables3–4/Fig.4；p.7–9 §6/Table9；p.9–10 Tables5–8/Figs6–8；p.10–13 §8/参考文献；p.14 §A。 
- Tianyu Liu, Kunming Luo, Weitao Xiong, Yingshuang Zou, Jiahao Lu, Jiayi Xu, Zekai Gu, Haiping Wang, Wei Wu, Maosheng Ye, Tongyi Cao, Yuan Liu, Ping Tan（HKUST / DeepRoute.AI / Tsinghua）. *GenOne: Generate Once, Render Multiple Views for Multi-Camera Driving Video Generation*. arXiv:2611.41524v1 [cs.CV], 30 Nov 2026. [本地 PDF](../../../papers/training-special/genone-2611.41524.pdf), SHA-256 `dc12826fd1957f8ee2a1d72942b2550a892482c11615ddc8e46e1ca27fa287d8`, 19 pp. 关键：p.1–4 §1–3/Fig.1–3；p.4 Eq.1；p.4–5 §3.4 Eq.2；p.5–8 §4 Tables1–7；p.12–14 补充 §6–9；p.14 §9.2。 

**公开仓库/模型卡（网页核对日 2026-12-20）**
- FlashRender：[GitHub 仓库](https://github.com/byeongjun-park/FlashRender)（HEAD `fb8ac6b21a80e3d3befc9a0b664648b791e6ee75`）、[README](https://github.com/byeongjun-park/FlashRender/blob/main/README.md)、[configs/base.yaml](https://github.com/byeongjun-park/FlashRender/blob/fb8ac6b21a80e3d3befc9a0b664648b791e6ee75/configs/base.yaml)、[inference.py](https://github.com/byeongjun-park/FlashRender/blob/fb8ac6b21a80e3d3befc9a0b664648b791e6ee75/inference.py)、[vggt_alignment_loss.py](https://github.com/byeongjun-park/FlashRender/blob/fb8ac6b21a80e3d3befc9a0b664648b791e6ee75/flashrender_utils/vggt_alignment_loss.py)、[model_utils.py](https://github.com/byeongjun-park/FlashRender/blob/fb8ac6b21a80e3d3befc9a0b664648b791e6ee75/flashrender_utils/model_utils.py)、[HF 权重页](https://huggingface.co/byeongjun-park/FlashRender)、[HF config.json](https://huggingface.co/byeongjun-park/FlashRender/raw/main/config.json)。Apache-2.0；权重为 partial trainable subset。 
- Waypoint-2：[项目页](https://over.world/waypoint-2)、[Overworld world_engine](https://github.com/Overworldai/world_engine)（tag 最高 1.5.6，仅作公开状态核对）、[Overworld HF 模型列表](https://huggingface.co/api/models?author=Overworld)。未发现 Waypoint-2 源码/权重。 
- GenOne：[官方项目页](https://lty2226262.github.io/genone/)、[官方仓库 lty2226262/GenOne](https://github.com/lty2226262/GenOne)（HEAD `576cb1089e771e664d1c728a2c2fa499ace36ab9`，仅 README.md）、[README raw](https://raw.githubusercontent.com/lty2226262/GenOne/main/README.md)。`lty2226262/GenOneView` 核对为 404。 

**DriveRender 仓库内对照（只读引用，本档未改）**
- [官方论文精读 §4.1–4.3](../../official/paper-reading.md)：四流 Eq.4、history Eq.5、因果 VAE 缓存、RoPE、训练/蒸馏证据。
- [release-and-gaps §6 D10 等](../../official/release-and-gaps.md)：RealityView 默认无 R 流、early preview、公开推理路径。 
- [A1 官方运行时实测](../../experiments/A1-official-runtime.md)：本机3060口径、native17帧冷/稳态、compact速度与边界；[A2 几何/参考契约](../../experiments/A2-geometry-reference.md)：窗尾离线参考与因果参考的区别、源相机内参必须用源 K；[realtime.md](../../realtime.md)：H20论文速度/本机阶段计时与流式风险；[driving_world.md](../../training/notes/driving_world.md)：同日Waypoint-2/GenOne公开状态交叉核对（本档独立重核了论文和主要链接）。
- 更早的项目笔记 [one_step.md](../../training/notes/one_step.md)、[perceptual notes](../../training/notes/pixel_diffusion.md) 与 [official improvement plan](../../official/our-improvement-plan.md) 可作为把上述研究转成实验卡的背景，但其中训练/推理结论仍以各自日期与配置为准。 

**判断标记。** 文中“作者报告/论文称”均来自论文正文或表值，未独立复现；“本档算术”只做除法/乘积/换算；“本档分析/建议”是对 DriveRender 的推断，不是三篇论文的实验结论，也不是本档已跑通的结果。 
