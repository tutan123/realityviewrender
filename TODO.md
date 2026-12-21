# 下一步

[全脉络档案 V1–V21 + V22 实验](reports/12-atlas.html) · [V22 实验记录](docs/atlas/V22-experiment.md) · [V21 最新已发布版本](docs/versions/V21.md) · [官方对照](reports/09-base.html#v21) · [V20 实验与复现](docs/versions/V20.md) · [V7–V19 交接存档](docs/roadmap-v19.md)

每次发布先填[三方对照模板](docs/versions/TEMPLATE.md)。同输入比较官方、上一版和新版的画质、速度、首帧与端到端时延，列明原理和架构差异，按[发布约定](reports/README.md)更新 README、02 和 09。

## 训练特辑与 Q/S 实跑（2026-12-20）

两份入口：[15 · 总览版训练特辑](reports/15-training-special.html) 与 [14 · 深度研究/实跑版](reports/14-training-special.html)；本地13篇 [论文库](papers/training-special/README.md)、逐页 [精读笔记](docs/training-special/notes/)、[Q/S 实跑记录](docs/training-special/Q-S-training-log.md)。

**现状：A1/A2 已实跑；Q 有 3 个成功 seed 的小胜，Q1 被视觉否决；S1 全网络一步学生优于既有 fastest 但仍未达 V15 质感；默认未切换。** Q3 三 seed 真实前摄 MAE/LPIPS 约降5%–6%，跟车近基线；S1 对V15两步教师跟车MAE12.04/edge.8615（原raw one-step20.93/0.785，V21全一步15.46/.8084），但车辆纹理/白车结构仍不如V15。权重：`output/q/q3-r8-b26-29-s40/best-step0040.safetensors`（第一轮候选）、`output/s/s1-r16-b20-29/best-step0175.safetensors`（一步候选）、`output/s/s2-self-b20-29/best-step0040.safetensors`（仅消融）。

下一步研究优先级见14号报告第10章：①扩Q3数据/路线/原生分辨率，不加大rank盲目堆步；②S1加轻量区间条件做固定两区间 **flow-map-lite**（非any-step/MeanFlow）；③修S2评估/混合history；④真实前摄/分段计时后再做步数条件几何适配；⑤冻结主干的1–8M ROI确定性像素细化器并行；可分离上下文/噪声解码与GenOne式共享场景潜变量为有算力的长期假说，不当作本周生产改造。

### 12-21 第二轮实跑：Q80 三 seed 扩大、S2 补齐成片、S1 双 seed 复现（默认不动）

完整记录见 [Q-S 第二轮实跑](docs/training-special/Q-S-round2.md) · 汇总数字 [q_s_round2.json](benchmarks/q_s_round2.json)。

- **Q6–Q8（Q3同容量最后4块 rank8，80步，三 seed）**：三个真实前摄平均 MAE **21.74→18.60–19.08（降12%–14%）**、平均LPIPS **.2101→.1774–.1796（降约15%）**；额外两个推理seed上三站全部继续改善。抽帧无Q1网格，但跟车相对V15教师MAE由Q3约4升到约10、亮度略暗，**没有跟车实拍真值，不能宣称跟车画质提升**。三个seed均保留，主候选 `output/q/q6-r8-b26-29-s80/best-step0080.safetensors`（对照seed q7/q8）。
- **Q9（Q6→120步，lr半）**：前摄MAE仅再微降（平均18.53），LPIPS一项回退、跟车漂移更大；**停止延长**。当前结论：80步是甜点，下一步扩路线/原生832×480，而不是继续堆步。
- **S2 step40 成片补齐**：跟车教师一致性小幅好于S1（平均MAE12.04→11.82、edge略升、ROI 19.24→18.87），但**三个真实前摄MAE/LPIPS全部变差**；不晋升，只作自历史消融。
- **S3（Q6初始化→末4块rank8 PSR）+同配置无初始化对照**：同容量下Q6初始化让三个真实前摄LPIPS/MAE全部略好，跟车基本持平（14.17 vs14.20）；但仍差于更大容量的S1（12.04）。Q6→一步有温和信号，容量更关键。
- **S1第二种seed复现**：跟车教师平均MAE **12.018**（首seed12.04）、edge约.86；真实前摄MAE略差、LPIPS仍好于V15。**“全网络2→1优于线性头/raw、仍不达V15质感”跨seed复现。**
- **S4/S4b（Q6-80当两步教师→全网络2→1一步；两个seed）**：真实前摄 MAE18.13–20.19、LPIPS .157–.187，明显优于S1（21.19–22.64，.185–.206）；对Q6教师跟车MAE约9.9（S1对Q6约12.9），两seed逐项复现。**证明更好的两步教师能把真实前摄收益传进全网络一步**；但相对V15教师差异更大、跟车白车仍不如Q6两步，未达V15质量门。checkpoints `output/s/s4-q6teacher-r16-b20-29/best-step0200.safetensors`、`output/s/s4b-q6teacher-r16-b20-29/best-step0200.safetensors`，新teacher targets在 `tmp/s/targets_q6/`（不改旧V15 targets）。

**决策：默认仍 V15两步+refs（画质）/ V21首窗一步+续窗两步（折中）/ V21全一步（速度）。** Q6–Q8 80步作为待扩数据验证的真实前摄质量候选；S1/ S1b为最快一步研究候选；S2/S3只作消融。下一步优先：扩独立数据/原生分辨率/长窗；不要用小数据结果直接切默认。

### 12-21 第三轮：Q6 LoRA强度Pareto + q6→s4 混合调度（默认仍不动）

记录见 [Q-S 第三轮](docs/training-special/Q-S-round3.md) · 汇总 [q_s_round3.json](benchmarks/q_s_round3.json)。

- **Q6 LoRA scale扫描**（推理时缩放delta，不重训）：前摄质量/跟车漂移呈单调Pareto。**scale0.5 是甜点**：三前摄平均MAE 21.74→20.08（约−7.6%）、LPIPS .210→.189（约−10%），跟车对V15 MAE仅5.49、edge .939；满强度Q6是18.89/.178但跟车漂移9.95。scale0.25接近Q3但漂移更小（3.08），scale0.75质量更好但漂移7.78。scale0.5仍需换seed/新盲测验证；它不是加速（仍4 NFE两窗）。
- **同3 NFE的窗口调度**（新 `rvr/experiments/mix_eval.py`，S4+Q6同包装切换）：**Q6两步首窗 → S4一步续窗**显著好于反向——前摄平均MAE18.839/LPIPS .17735，跟车对V15 MAE11.481/edge .8719；S4全一步14.287/.8327，Q6全两步9.951/.8962，S4首→Q6续13.064/.8515。它同成本(3 NFE)且数字上优于此前同协议记录的V21 mixed 12.37/.8496，但V21 mixed尚未同进程重测，不能当严格同场结论。S4 all逐像素一致；union q6_all与原生Q6有轻微rank填充数值差，表内用同harness q6_all。
- **下一步**：同进程重跑V21 mixed严格基线；scale0.5与q6→s4多推理seed/新盲测/原生832×480/三窗验证；通过前不改默认、不叫V23。默认仍 V15两步+refs / V21首窗一步+续窗两步 / V21全一步。

### 12-21 推理 profiling：VAE 是大头，落地两项 bit-exact 优化

记录见 [推理 profiling 与优化](docs/experiments/inference-profile.md)；数据 `benchmarks/profile_v15_*.json`；脚本 `rvr/experiments/profile_infer.py`。

- **V15两窗6.5s（带同步计量）里 DiT约3.60s（55%），VAE/参考编码约2.87s（44%）**：点云encode1.03s + decode1.69s + 参考encode.16s。S4一步总约4.26s时VAE固定成本更高（约2/3）。只盯DiT/NFE会漏掉大瓶颈。
- **已默认：VAE逐latent-group解码并尽早`writer.append_data`**（`japan_official._decode_streaming_chunks`，`chunked_decode=True`）。第一帧到writer 3.24→2.51s（−0.73s，−22.5%），总耗时不变，**像素逐字节相同**。注意这是写入writer的首帧，不是端到端显示；上层需实时消费chunk才能变成体感延迟。
- **已落地opt-in：`adapted(cache={})` 静态条件缓存**（text/KV、参考latents+rays、点云latents；`mix_eval.py`已复用跨schedule）。预热后 V15 6.51→5.36s（−17.7%），首帧2.52→1.89s，**逐字节相同**；只对同输入多adapter/scale/seed评估有效，第一轮冷启动仍付编码钱，不改默认单次生成。
- 未采用：VAE channels_last单独更慢（6.14 vs6.03）；cuDNN benchmark可快约3–5%但改像素（最大89–139、MAE1.7）且跨进程hash不稳；为保 Q/S 同口径只留实验，不进默认。
- 下一步：实时消费chunk显示、磁盘条件缓存、开发机试LightVAE/VAE专用加速并重测画质、研究VAE decode与下一窗DiT的CUDA stream重叠。默认模型仍不变；173测试待重跑后提交。

### 14B 教师方案（2026-12-21，待开发机执行）

见 [14B 当教师：可行性调研与开发机执行方案](docs/training-special/14B-teacher-plan.md)。官方 HF 已发布 `14b_1step/2step/4step` 各约30.70GB（DMD sampler；HF revision `2bf75383…`，官方 repo `1179cbd`）。**首选教师候选是 14B-4step，不是1步；但必须先在我们同条件输入/参考/种子上与 V15、Q6–Q8 bake-off；论文的通用得分不等于我们跟车结果。** 3060 不加载14B：只在大显存开发机冻结推理生成 endpoint 缓存（每窗约0.3MB，56窗约17–34MB），拷回3060训练1.3B学生 S5（最后10块rank16、6.31M参数、峰值约6.37GB），同seed与S1/S4对照。考虑容量差与14B为独立DMD few-step权重，先用 Eq.9最后一级2→1 endpoint PSR，不把它当连续flow teacher，不先上flow-map/JVP/DMD训练。默认不动。

### 12-21 main 最新版 vs New V1（原始 PandaSet 001）

记录见 [new-v1-comparison.md](docs/experiments/new-v1-comparison.md)、报告 [16-new-v1-compare.html](reports/16-new-v1-compare.html)。

- 原始 prepared PandaSet 001 前37帧、832×480、seed0、1.3B 2-step、官方提示无extra refs。main `6aa2c54` 的 V15 native path vs new-v1 `cd38513`。
- **New V1 只提前首帧，不改画质/总吞吐**：同轮 official 24.879→NewV1 20.659s（−4.22s，−17.0%）；总耗时50.548→50.527s（噪声内）；FPS .732→.732。NewV1 自带记录25.828→21.663s（−4.165s，−16.1%），总52.828→52.656。仍非实时（首帧仍等首窗17帧去噪，20.66s；37帧50.5s）。
- 像素：NewV1 与同轮 official **raw RGB hash 完全一致**；main 开启相同 `channels_last` 后也与 NewV1 **逐字节相同**。main 默认（标准VAE布局）对NewV1 MAE0.844/255、PSNR43.72、LPIPS.00379，仅数值路径差异，肉眼不可分；不是质量升级。
- 结论：NewV1 是 latency-only 候选，若要进 main 原生路径需移植 early frame，不要当V15/V21升级。默认未动。产物 `reports/new_v1_compare/`、`benchmarks/new_v1_comparison.json`、`rvr/experiments/compare_newv1_main.py`。

## 官方精读后的第一优先（2026-12-20，待做）

完整理由、动作与验收门见 [论文×官方代码精读报告](reports/13-paper-code.html)、[A1–A6 改进计划](docs/official/our-improvement-plan.md) 与 [V15 路线复核/训练与 pipeline 方案](docs/official/v15-route-analysis.md)。当前画质锚点是 V15 两步（加源参考最好）；速度最佳是 V21 全一步；综合折中是 V21 首窗一步+续窗两步；V22 阴性不替换默认。

- [x] **A1 · 官方基线重测完成。** 官方默认在本机torch2.8/triton-windows因Inductor静态launcher OverflowError不可执行；可执行官方子集在紧凑V15上稳态5.697 vs旧5.745 s（约0.8%，未推翻结论），原生17帧冷调用24.84 vs旧29.85 s（约16.8%），原生37 OOM。详 [A1报告](docs/experiments/A1-official-runtime.md) / [benchmarks/a1_runtime.json](benchmarks/a1_runtime.json)。对外引用需注明不是官方full default。
- [x] **A2 · 输入契约已核。** mask与官方pack_masks相等；独立rays/RoPE差在FP32舍入；V15参考用源相机K+raw-target锚，与官方encode_references语义在提供源K时latent/ray最大差0。详 [A2报告](docs/experiments/A2-geometry-reference.md) / [benchmarks/a2_contract.json](benchmarks/a2_contract.json)。
- [ ] **A3 · 因果参考条件。** 官方 RealityView 预览为 reference-free；它留下 R 流缺口。用只含当前/过去的前摄与侧向源图、各自相机 K/c2w 的 Plücker rays；官方 `encode_references` 的 target_intrinsics 只适用于同镜头位移，侧摄须用其自身 K；重训/适配分布变化。
- [x] **A4 · 训练Q/S第一轮已实跑（研究候选，未达切换门）。** Q3最后4块rank8、1.26M参数40步三seed改善真实前摄约5%；Q1大更新出现网格，视觉否决。S1最后10块rank16、6.31M参数200步全网络2→1，教师一致MAE12.04优于V21全一步/混合，但成片未达V15质感。S2部分完成、缺最终成片评估。下一步flow-map-lite、自历史评估、扩数据及冻结主干ROI像素细化（详见14号报告）。不把输出头/代理DMD当复现。
- [ ] **A5 · 独立评测升级。** 路线/日期隔离盲测、真实前摄留出、跟车旁车人工事件、相机/地标漂移、分布指标与置信边界；当前 V21 三条跟车路线曾参与 V20 拟合/选型，不是盲测。
- [ ] **A6 · 实时/长时独立测。** 借鉴官方 streaming cache/prefetch/VAE cache，但自测采集→显示 P50/P95/最大、新图/秒、丢弃率与 ≥60 秒漂移；没有这些数据不写“实时”。

## P0　先让跟车画面可信

- [ ] **建立跟车验收集。** 新增未参与训练和选型的行程，覆盖侧向超车、护栏、树木、转弯和夜间。逐帧标记失车、错误车形、重影和上角拉伸。品川第 18–25 帧保留作回归样例。
- [ ] **V23 · 修复旁车交接。** 分离激光点的可见表面、遮挡与无证据的背面。先加侧方源图及各自相机射线，比较仅侧图、仅遮挡清理与两者组合；用实例关联和运动补偿比较当前帧与历史点云，限制过期车轨和车顶错色。不能只按补洞像素数决定上线。
- [ ] **扩大跟车训练与连续窗评估。** V21 已实现首窗与续窗分开拟合。下一轮加入侧方源相机、更多机位和第三窗以后的滚动误差，跟踪连续失车和重影时长。
- [ ] **查清去噪长停顿。** 分离 CPU 提交时间、GPU 内核时间、显存压力与队列等待。在同机交替运行全量条件和稀疏条件，记录 P50、P95、最大值与超过一秒的事件。

## P1　面向实时交付

- [ ] **V24 · 用真实采集间隔训练因果学生**，混入丢帧和前一轮的预测误差。跟踪画面崩坏率，保留固定噪声对照。
- [ ] 带标定位姿连续跑 60 秒，按静态地标重投影量化累计漂移，独立检查动态车辆断轨和重连。
- [ ] 记录从观测到显示的延迟、每秒新图数和丢弃率。先争取稳定 5 张新图/秒，再验证 10–20 张/秒。

## V22 已做（阴性实验，不替换默认）

- [x] 只用 V21 输出层残差，不改主干、不新增训练：每窗两次 Euler 评估，只在第一步加回 `first` / `self_history` 残差。实现见 `rvr/experiments/v22.py`，动机和逐次评估表见 [实验记录](docs/atlas/V22-experiment.md)。
- [x] 三条跟车窗口对两步教师：V22 MAE 11.51、边缘 F1 0.8728，优于 V21 全一步 15.46 / 0.8084，仍差于无源图官方两步 6.70 / 0.9257；品川 37 帧中位耗时 5.687 s，与两步加参考教师 5.693 s 相同。
- [x] 两条真实前摄留出：V22 LPIPS 0.2347，差于 V21 全一步 0.2057、两步加参考教师 0.2084；MAE 22.73、边缘 F1 0.7013、上角误差 24.35 均弱于 V21。夜间 jp18277 LPIPS 从 0.1960 退到 0.2430。
- [x] 原始评分 `benchmarks/v22.json`、四轮轮换计时 `benchmarks/compare22.json`、动态四格 `output/v22/*.mp4` 与关键帧、回归测试 `tests/test_v22.py` 全部落盘。结论：不替换 V15 两步或 V21 混合步数。第一步被残差推离教师中间状态，续窗残差又训练于 V21 一步历史而非 V22 两步历史，是待验证的机理线索。
- [ ] 仅在继续这一支时：按窗口/单步拆分残差来源，验证分布外中间状态；先证明真实前摄不退化，不再堆训练或调默认。

## V21 已做

- [x] 首窗、教师历史续窗、学生历史续窗各拟合 12 组，按训练与对照行程隔离。
- [x] 三条跟车行程测试去掉源参考、只换去噪历史、混合一步和两步的影响。提供独立推理入口与对照视频。

## V20 已做

- [x] 用同一时刻的六路前景和雷达补点，同时复测原两步与原一步。局部有改善，未达到替换基线的条件。
- [x] 分测历史、射线、全量条件、Tiny 与 Wan 编解码。保留全量条件选项做质量对照。
- [x] 将 PSR 输出层拟合从 3 组扩大到 12 组。验证四组真实历史续写及三段无实拍历史的连续生成。
- [x] 整理代码、测试、版本记录与报告入口。
