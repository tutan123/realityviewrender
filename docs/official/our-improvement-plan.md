# 自研 DriveRender 工程：基于论文×官方代码精读的改进计划

[论文×代码精读报告](../../reports/13-paper-code.html) · [自研版本通史](../../reports/12-atlas.html) · [当前 TODO](../../TODO.md)

**范围与状态**：本文件是对我们自己的 `F:\AgenticRobot\DriveRender` 工程的建议，不是作者官方声明。建议来自对 arXiv:2611.40556v3、官方参考代码 `1179cbd` 与自研 V1–V22 记录的交叉核对；本文件不表示 A1–A6 已经完成，执行结果必须重新落盘到 `benchmarks/`。

## 结论先行

1. **先校准基线，再谈加速。** 我们过去的“官方适配版”由 `rvr/official/official_v12.load_pipe` 手工构建 `WanModel(..., attention_backend='sdpa')`，没有调用官方 1179cbd 的 `driverender.loading.load_pipeline`，因此没有默认启用 fused RoPE、compiled DiT blocks、CUDA Graph、VAE Graph/channels-last、text KV/point cache 等运行时优化。V21 表中“官方两步 5.076 s / 7.29 FPS”是旧适配路径的实测，不能称为作者完整开源运行时性能。**A1 是第一优先级。**
2. **把几何与流式基础设施统一到官方引擎。** 官方已有 `realityview.render/project` 的 Eq.2 工程实现、camera/vehicle 合成、Pi3X/GMOS-S/LiDAR 对齐、流式缓存与 worker 的完整路径。继续维护另一套自研投影去参与复杂比较，既增加变量也消耗维护时间。**A2 紧随 A1。**
3. **最值得投入的差异化是“参考条件”。** 论文 Appendix B.1 支持 posed references，Table 4 的 FVD 669.03→377.57 表明其价值；但官方 1179cbd 的 RealityView 类型在 `driverender/dataset.py:L161-L195` 将 `history_video` 设为 `None`，因而 `driverender/rollout.py:L93-L104` 不选择任何参考图，发布的 RealityView 路径没有 R 流。我们自己的 V15 加参考实验曾看到实拍前摄 LPIPS 0.2405→0.2129（旧六路投影），但用了窗尾未来图，不适合因果实时。**A3 = 把参考图做成因果可控的侧向/前摄输入，并用训练解决分布差异。**
4. **输出头不是训练。** 官方开源权重是论文三阶段训练（监督流匹配→联合 guidance→PSR→rollout DMD）的结果；仓库 README 明确训练代码与数据构建器未发布。我们 V19–V21 只拟合线性/岭回归读出残差，V22 把它塞回两步首步得到的是阴性（详见 [V22 实验记录](../atlas/V22-experiment.md)）。如果目标是在所有场景而不是在单一小图跟车窗口逼近官方，必须补真正可训练的 DiT 核心与数据/评测闭环。**A4 是大成本但高上限的方向，排在 A1–A3 后。**
5. **实时是另一张答卷。** 官方 streaming 是窗口级生产/消费流水线：按窗口切投影、复用 cache、spawn Pi3X worker、按顺序写出 MP4；论文 Table 2 排除 VAE，README 不报告采集→显示 P50/P95、丢帧或 60 秒定量漂移。我们自己的“实时”验收仍要按 A6 独立建立。

## 行动登记表

| ID | 优先级 | 依赖 | 主要改动 | 成本 | 首先落盘的门槛 |
| --- | --- | --- | --- | --- | --- |
| A1 | P0 | 无 | 用官方完整默认运行时重测基线，旧适配器与官方原生分开 | 低 | 官方完整运行时表 + 旧适配表同机对照；若无加速即撤回口号 |
| A2 | P0 | A1 | 统一官方几何/投影/流式入口，旧自研只做消融 | 低–中 | 同一 scene 投影/掩码/相机/射线数值对齐；版本不再并行两套语义 |
| A3 | P1 | A2 | 因果侧向/前摄参考 + 正确 camera rays，训练对齐参考分支 | 中 | 独立真实前摄改善且不读未来；跟车旁车人工事件改善 |
| A4 | P1 | A2/A5 | 真实监督流匹配→PSR→rollout DMD 的最小可训练核心 | 高 | 独立路线多种子赢过 V21 线性头；任何代理不冒名论文 DMD |
| A5 | P1 | 可并行 | 独立跟车验收集、实拍留出、相机/几何/长时多指标 | 中 | 固定 scorecard，路线/日期隔离，多指标不矛盾才通过 |
| A6 | P1–P2 | A2/A3 | 官方流式结构借鉴 + 自研真实端到端时延/长时漂移 | 中–高 | 连续 60 秒、P50/P95/最大、新图/秒、漂移与失车 |

## A1 · 重新校准基线：官方完整运行时 vs 旧适配器

**为什么必须做**

- 官方 `driverender/cli.py` 的 `add_generation_options` 默认：`--attention-backend auto`、`--fused-rope` 开、`--compile-dit` 开、`--dit-cuda-graph` 开、`--inference-cache` 开；RealityView 由固定 prompt 检测后还会默认打开 VAE CUDA Graph 与 channels-last。`load_pipeline` 会缓存固定 text embedding 与整段点云 latent，并调用 `configure_vae/configure_dit`。
- 我们 `rvr/official/official_v12.load_pipe` 自己构建 DiT（`attention_backend='sdpa'`），手动用 `stream_weights` 分块加载权重；`rvr/official/v15.load_aligned` 调它；`rvr/official/japan_official.adapted` 自行写窗口循环。`rg` 在 `rvr/` 中找不到对 `configure_dit`、`configure_vae`、`torch.compile`、CUDA Graph 的调用。V21 的对比因此只说明“我们的官方组件封装路径”有多快，不是官方完整默认栈。
- 论文 Table 2（H20、121 帧、排除 VAE）与 RTX 3060 320×192 的 37 帧计时不是一回事；不能因旧表称“我们比官方快 18.5%”而忽略基线实现差异。

**执行步骤**

1. 固定官方 canonical 包与 commit（`1179cbd`），在 3060 上用官方 `load_pipeline` 加载同规格权重，先跑 17 帧 RealityView `161` 预制输入或等价小片段 smoke；记录 compile/capture 冷启动与稳态分开。
2. 明确三个 baseline：
   - **B0 官方原生 832×480 2-step**（如果 12 GB 可行；不可行则记录 OOM/降低 batch 也不能冒名原生）；
   - **B1 官方完整默认优化 + 我们 320×192 适配**（若需要修改模型输入，须清楚称“自研紧凑适配”并保留优化开关）；
   - **B2 我们当前 `rvr/official/v15` 旧 SDPA 路径**（作为历史对照）。
3. 计时统一：加载/编译/warmup 与稳态分开；三轮旋转或至少三次重复；报总耗时、首帧、峰值；若只用 37 帧，标明两窗 17+20。
4. 把结论回写：README 主表、`reports/12-atlas.html` 的头条数字与本计划。

**验收门（G1）**：有一个仓库命令/脚本能在当前机器复现 B0（若可行）/B1/B2 三行，原始 JSON 入 `benchmarks/`。如果 V21 一步相对 B1 不再更快，或官方 B1 达到相近/更短时间，立刻撤回“比官方快”的表述，不得保留旧基线。

**注意事项**：官方默认权重表只列 1.3B 2-step 与 14B 1/2/4-step；`configs/models.json` 中还有 `1.3b_4step.safetensors` 登记。不要把本地自研根下已有的 `1.3b_4step.safetensors` 当作 README 已支持官方发布。官方 loading 要求完整 `patch_embedding.weight`；我们的 LoRA/输出头适配器需要另走适配，不在 A1 同次改。

## A2 · 统一到官方几何 / 流式引擎

**事实依据**

- 官方 `realityview/render.py` 已实现当前帧 splat、最近深度、Eq.2 洞筛选与历史静态补洞、动态点权重、车网格深度/遮挡与有效/运动 mask 合成；`realityview/prepare.py` 的离线投影流默认启用 coverage warping。
- `realityview/prepare.py` / `trajectory.py` 提供 follow 固定机位和 orbit 的相机 intrinsics/poses、覆盖投影流；`streaming/` 提供窗口切分、Pi3X worker、projection cache、reconstruction→generation 编排。**但 `streaming/__main__.py:L71` 强制 `cfg["coverage_warping"]=False`**，且 `streaming/reconstruction.Projector` 把 `motion_frames` 全置 False（只有可见车体通过 composite 成为 motion），所以流式预览是“逐时间戳独立重建 + 单当前帧投影 + 无 GMOS-S 历史动态掩码”。统一前必须先决定目标条件：离线 prepare 的完整 Eq.2/GMOS 与 streaming 的简化单帧投影是两个不同基线，不能都叫“官方几何”。
- 我们 V15 的入口是一套自写 `rvr/official/*.py` + 旧 `six_project`/自研 depth/project；它们为历史研究提供了重要消融，但不应同时充当生产训练的“真值几何”。

**执行步骤**

1. 对每条要比较的官方路径分别建基线：**B-geo-full** 用离线 `realityview.prepare/render`（`coverage_warping=True`，Eq.2 完整补洞、causal history10、GMOS-S + LiDAR + exposure）；**B-geo-stream** 用 `realityview.streaming`（`coverage_warping=False`、独立逐帧投影、无 GMOS-S、运动仅可见车体）。不要用其中一个的数字冒充另一个。
2. 选一条已经许可的固定片段（品川或公开样例），用官方 RealityView 预处理/投影生成输入；记录配置（`orbit` 为 YAML 默认，若要 follow 需显式 `--trajectory follow`；注意官方 orbit 的 `i=2t` 是固定绝对帧、不随 clip 长度归一，80 帧会在约 t=76 后停住；streaming `single_frame=True` 固定 history0/causal，且随后强制关闭 coverage）。
3. 对比每条官方路径的投影 RGB、valid/alpha、dynamic/motion、目标 pose/intrinsics、Plücker rays 与我们的旧数组；对照指标用逐像素差、mask IoU/不一致数量、ray 最大绝对差。
4. 生产评估入口只保留经决定的官方 `realityview` 路径；将 `rvr/data/six_project.py` 等改为“研究-only”，不在报告中混合使用“同一 geometry”的标记。
5. 对我们历史结果（V15–V21）标注它们实际使用的几何版本、相机来源、分辨率与缓存；不要静默重标。

**验收门（G2）**：同一 scene 的官方/自研核心输入一致性测试通过（相机与射线全等或给出量化差异）；README/实验脚本明确列 B-geo-full 与 B-geo-stream 两个不同条件，生产质量基线只选其一；旧几何目录加注 `legacy ablation`。

## A3 · 因果参考条件：侧向源图 + 各自射线

**事实依据**

- 论文 Section 3.2 / Appendix B.1：参考图提供几何投影丢失的外观/语义，每张参考图独立 VAE 编码为一个 latent frame，按其 intrinsics/cam_c2w 生成世界系 Plücker rays，在每块 self-attention 前注入 camera embedding；与目标共享世界坐标。
- 论文 Table 4：禁用→启用参考图，FID 68.32→32.23，FVD 669.03→377.57，CLIP-V 83.59→91.23，NTL 63.72→73.75。
- 官方 1179cbd `driverender/dataset.py:L161-L195` 对 RealityView 类型返回 `history_video=None`；`rollout.py:L93-L104` 因而不选 `reference_indices`，`DriveRenderPipeline` 收不到 R 流。RealityView 预览不是论文参考条件的展示；lane-change 数据若提供 `frames_src`/`source_cam_c2w` 才有参考分支。
- 自研 V15 记录的「固定提示两步」加前摄参考后对实拍普通前摄 LPIPS 0.2405→0.2129（旧六路投影），但旧 `rvr/official/japan_official.front_refs` 每窗取 `[lo, hi-1]` 包含窗尾未来图，是离线教师候选，不可用于实时声明。官方 `rollout.encode_references` 每个 window 随机抽 2 帧（带 seed），同样可抽到窗内未来时间；实时路径要改。

**执行步骤**

1. 输入：选前摄/侧向相机（B 柱等）在同一时间/过去时间戳的源 RGB；保留每张图的 source_cam_c2w 与独立 K。不得用目标未来图作为条件输入。
2. 用官方 `encode_references` 的接口语义：每张参考图独立 `pipe.vae.encode` 成 1 latent frame；对齐到 target 场景锚点（官方 `load_sample` 将 target/source c2w 同乘 target[0]^-1）。注意官方此函数传的是 `sample["target_intrinsics"][indices]` + `source_cam_c2w[indices]`，因为它服务的是同镜头/同内参的 Waymo 移位源视频；扩到 B 柱等不同镜头时必须传入各自标定的 source K，不能照抄 target intrinsics。
3. 训练适配：如果新参考来自侧向，模型输入分布与官方初始训练（参考可来自源视频不同时刻/相机）不同；先冻结原权重做 LoRA/输出头小试验，并记录是否需要在更广数据上重新监督 R 流。
4. 对照五臂：无参考（官方 RealityView 现状）、因果前摄参考、因果侧向参考、因果前摄+侧向、旧离线窗尾参考（仅作上界/历史参考）。训练/评估路线隔离。
5. 观察项：真实前摄留出 LPIPS/MAE/边缘/上角；跟车旁车 ROI 的人工标注（失车、错形、重影、车顶色、轮廓断裂）；时序跨窗抖动；无参考锚点回归。

**验收门（G3）**：至少一条独立真实前摄留出路线改善，且不读取任何未来帧/未来位姿；跟车人工事件数下降，不牺牲静态道路/车道；报告含失败段例子与无参考成本。

## A4 · 真正可训练的核心：先监督流匹配，再 PSR，最后 rollout DMD

**事实依据与边界**

- 官方发布只有推理：搜索官方包无 `optimizer/AdamW/backward` 训练循环，无双向 teacher/auxiliary denoiser；README:L32-L35 说训练代码与数据集构建工具后续发布。`flow_match.py` 的 `dmd` 是 14B 的推理采样器（clean 估计再噪），不是论文 Stage 3 的训练实现。
- 论文完整配方：1595 原始序列→78,876 条增强视频；数据构建复杂（Qwen3-VL 描述、8 个横移、双重重投影、前 3 相机互投）；监督流匹配 384×672 20k→480×832 10k；条件 dropout 全面；之后 Stage1 800 步、PSR 32/16/8/4各 1000（2→1步数未单列）、rollout 400步/warmup200/5:1。复现整条链的成本高，我们需分级投入。

**执行步骤**

1. **评估可训练性与数据规模后设定目标。** 目标不是 1:1复刻 78,876 条。若我们只有几十条路线，优先训练一个有监督的局部适配（LoRA/部分块）并明确 scoped；若要论文级泛化，先立项数据工程与独立采集/授权，不用小数据冒充。
2. **Stage 0 监督流匹配最小闭环**：写独立 `train_flow.py`，冻结 VAE/text，冻结或解冻选定 DiT 块；只训练一个窗口的 velocity 预测（输入 Z~N(0,1)、条件来自官方几何/因果参考/GT history），用 target endpoint 或 flow-matching loss。加入梯度可导性检查、显存预算、混合精度与可重现 seed。
3. **Stage 1（论文式）Joint Guidance Distillation**：只有在我们有自己的多步监督教师、能运行三条件评估后实现 Eq.3；先用小规模验证三个 guidance 方向与符号（full − geometry-only 与 full − text-only），别把标准 text CFG 当成等价。
4. **Stage 2 PSR**：实现嵌套采样区间和 Eq.9 endpoint 目标速度，将学生从 2M 步教师权重初始化；保存每阶段 checkpoint。明确写出 2→1 采用多少步/步长，如论文未披露就自己消融并报告预算。
5. **Stage 3 Rollout DMD**：只有 Stage 0–2 稳定后再做；先实现 2 窗短回放检查梯度/detach，再扩 3 窗15 latent、冻结 bidirectional teacher 与独立 auxiliary denoiser；严格按 Eq.10 的归一化方向、detach history、共享 exit step；如果拿不到合适双向教师，只用自生成历史的监督/一致性目标，不要命名 DMD。
6. 实验账本：每阶段保存训练数据版本、种子、GPU 时、参数量/可训练参数、holdout 日期/路线，训练损失不是报告的唯一证据。

**验收门（G4）**：小规模 smoke 过拟合若干窗（loss降且输出合理）；独立路线、独立种子、与 V21 线性头同预算比较在真实前摄与跟车人工事件上均改善；无泄题；失败可回滚到 V15 两步。

**可训练参数量的现实差距**：读自 `output/v21/follow.safetensors`，V21 三个头 `first / self_history / teacher_history` 各 `(64,1536)=98,304` 参数，共 `294,912`；V20 的 `delta_weight` 为 `98,304`。与 1.493B 主干相比这些只是 0.02% 级的读出层，因此“加训输出头”的收益不能代表“全网络微调/LoRA”的潜力。A4 要显著扩大可训练范围（至少注意力投影/FFN 的多层 LoRA，必要时更多层或整块），并诚实记录可训练参数与 GPU 预算；12GB 3060 上需梯度检查点/部分层冻结/offload 或更大显存，不能照搬全参数 AdamW。

## A5 · 评测升级：和论文一样先问“量的是什么”

**现状**：自研主要数字多为三段跟车对官方/教师 MAE、边缘 F1、少量真实前摄 LPIPS/MAE；V21 三条跟车路线曾参与 V20 拟合或选型，属于已见路线再评测，不是盲测；跟车新机位没有同步实拍 GT。FID/FVD 等分布指标我们没有本地复现。

**执行步骤**

1. **数据隔离**：按采集日期/地点/路线划分 train/val/blind；盲测只在候选冻结后跑一次并登记哈希。建立 at least one 未参与任何选型的日间与夜间跟车路线（现实允许后再扩）。
2. **分层的真实指标**：
   - 真实前摄留出：LPIPS-Squeeze、MAE、上角 MAE、边缘 F1（保持同预处理）。
   - 跟车：每帧人工/半自动标注旁车实例、失车、重形、重影、上角拉伸、车道线抖动；不以检测框数量冒充真实召回。
   - 位姿/几何：静态地标重投影漂移（有标定位姿时）、生成视频估计相机轨迹 RErr/TErr（只作估计误差，不冒充真 GT）。
   - 分布：样本量足时 FID/FVD/IQ，报告样本量、抽取规则与置信区间；小样本不硬算或只作探索图。
3. **长时协议**：先复刻 50/152帧等价 WOD 长短评测；再做至少 60秒连续回放，记录窗口边界、累计漂移、断轨/复现；论文 60秒仅内部定性（Appendix F），我们的 60秒必须给定量与失败帧。
4. **速度账本**：区分 A1 的生成稳态、首帧、端到端预处理/采集→显示、缓存命中/重建。每个数附代码路径与时间起止。

**验收门（G5）**：固定 `scorecard.json` 模板与脚本；所有对外结论可定位到一个版本化评估集哈希；任何单指标改善若伴随另一关键指标显著退化，要显式列出而不能写全面领先。

## A6 · 实时与长时：借鉴官方流式工程，但独立测端到端

**事实依据**：官方 `realityview.streaming` 已经做了部分工程：缓存键 hash、投影窗口原子写、队列/按序通知、Pi3X worker、`generate_windows` 预取、VAE 流式缓存、compile/CUDA Graph。但它仍是窗口级：从配置到输出的是整段 MP4；论文 Table 2 不含 VAE；README 不提供端到端延迟分布或 60 秒定量稳定性。官方 `FlowMatchScheduler` 是推理采样器，不改善等待未来窗口的问题。

**执行步骤**

1. **先移植工程结构而非重写数值**：采用 cache 配置签名/原子写/Pi3X与生成分区/下一窗预取/停止回滚；测量各部分开销。
2. **真实在线回放**：按原始采集时间戳送入四路/六路录像，无未来读取；记录每阶段时刻：采集→重建→投影→排队→生成→显示；输出 P50/P95/最大、积压、新图/秒、预览帧/秒、丢帧/跳过率。
3. **因果短窗学生**：训练输入只含过去与当前；模拟丢帧、不规则间隔、历史来自上一轮预测误差；先 1/3 latent短窗小范围验证，再扩；跟踪画面崩坏率。
4. **长时**：带标定位姿 ≥60秒；静态地标世界坐标与重投影误差、车辆跨窗重连与漏出；达到稳定 5 张新图/秒后再评估 10–20 张/秒。

**验收门（G6）**：完整端到端 60秒运行日志可复查；没有读取未来帧（由输入 trace/代码路径证明）；“实时”只在 P95 和长时条件达标后使用；离线 FPS 与端到端 FPS 分栏。

## 本轮不该继续做的事

- 不要在没有 A1 重测前，继续以“官方两步 5.076 s”为靶子刷速度或写宣传标题。
- 不要继续只训练最后输出层线性头并称作“复现 PSR/DMD”；V22 已给出阴性结果，值得保留为失败经验而非主推新版本。
- 不要把官方 1.3B RealityView 预览当作论文完整参考条件系统，也不要把其失败等同于论文失败。
- 不要在样本只有几十帧时报告与论文同级的 FID/FVD 或抄 H20 的 25.00 s。
- 不要在没有独立路线与多种子前把一次 37 帧改善升级为默认模型。

## 最小可执行下一步（建议顺序）

1. **A1 基线校准**（1–2 天）：官方完整 runtime smoke → 同条件三轮计时表；更新对外结论。
2. **A2 几何统一**（2–3 天）：官方 prepared scene 与自研输入做数值对齐；冻结一套默认几何。
3. **A5 评测模板先行**（可与 A1/A2 并行）：锁定盲测路线、人工跟车标注表、指标脚本。
4. **A3 因果参考 pilot**（1–2 周）：先不训练/或只训练小适配，验证真实前摄和跟车旁车事件。
5. **A4/A6 立项**：只有在 A1–A3 的门槛、预算与数据都清楚后，才投入大 GPU 天训练或实时因果学生。
