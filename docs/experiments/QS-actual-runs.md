# Q / S 第一轮真实训练记录（2026-12-20，RTX 3060 12GB）

配套：[训练特辑 · 论文、架构与训练路线](../../reports/15-training-special.html) · [A1 官方运行时](A1-official-runtime.md) · [A2 输入契约](A2-geometry-reference.md) · [补充论文库](../../papers/training-special/README.md)

> **默认状态：未切换。** V15 两步 + 源参考仍是画质锚点；V21 全一步仍是最快已发布默认；V21 首窗一步+续窗两步仍是正式折中。以下 Q/S 都是研究候选。

## Q：两步 V15 的 continued flow-matching LoRA

初始化官方 V15 `1.3b_2step`；冻结完整 Wan VAE / UMT5；条件来自 V16 的两窗 V15 缓存（320×192、含源参考、离线 teacher-forced history）。目标为真实前摄 RGB 经同一 Wan VAE 编码的干净 latent；损失是 rectified-flow 速度回归 `xσ=(1−σ)x0+σε, v*=ε−x0`，只采样 σ∈{1,5/6}。只训练 jp15367-front、jp2144-front 四窗；jp1341-front 内部验证；jp3525-front、jp18277-front 留出；跟车合成域只做回归。不是 PSR，不是 DMD，不是新线性头。

### Q1：大更新的反例（一票否决）

- 最后10块 rank16，**6,307,840** 个可训练参数（80 个线性层），120步，213.2 s，峰值6402 MiB。
- 验证速度MSE 0.12673→0.07192；真实前摄指标大幅降：如 jp18277-front MAE 22.34→12.90、LPIPS .214→.166。
- **成片失败：** 跟车右侧白车变成黑点阵，真实前摄树木/建筑边大面积网格；从车体到背景的结构破坏。`output/q/q1-r16-b20-29/` 保留作失败证据。自动指标（包括LPIPS）变好不等于画质变好。

### Q2–Q5：小容量的可复制小胜

最后4块 rank8，仅 **1,261,568** 参数（32个LoRA线性层），AdamW lr2e-5 warmup5、40步约69 s、峰值4441 MiB。Q2为20步低容量试跑；Q3/Q4/Q5为三种子40步：

| 真实目标相机（37帧，两步，同条件） | V15 基线 MAE/LPIPS | Q3 seed23001 | Q4 seed23002 | Q5 seed23003 |
| --- | --- | --- | --- | --- |
| val jp1341-front | 21.415 / .21358 | 20.222 / .20146 | 20.231 / .20208 | 20.136 / .20064 |
| 留出 jp3525-front | 21.471 / .20233 | 20.294 / .18964 | 20.341 / .18973 | 20.274 / .18873 |
| 留出 jp18277-front | 22.341 / .21446 | 21.167 / .20183 | 20.902 / .20210 | 21.424 / .20144 |

三 seed 三目标全部 MAE、LPIPS、上角、边界改善或持平；约 MAE −5.4%～−6.0%、LPIPS −5.2%～−6.7%。Q3 逐帧核对三个视频37/37帧 MAE 改善（单帧最大1.45–1.78，少数帧仍小幅变差<0.9；Q4/Q5未逐帧全检）。跟车对 V15 教师一致 MAE：Q3 3.52–4.53、Q4 3.50–4.52、Q5 3.46–4.29，三站 edge F1 .9475–.9574；抽帧和六帧条带视觉极近，无Q1网格。**结论：克制型LoRA在极小数据上的pilot质量候选，未上线；需要原生832×480/更多路线/长窗。**

保留：`output/q/q3-r8-b26-29-s40/best-step0040.safetensors`（Q3，val最优），q4/q5为独立seed复现；`output/q/eval/`有原帧与指标。训练代码：`rvr/experiments/q_train.py`、评估`q_eval.py`、LoRA `rvr/training/q_lora.py`。

## S：全网络 2→1 endpoint/PSR 末级 + 自历史

### 教师端点

`s_make_targets.py`把 V15 两步的精确 clean endpoint 冻结：重算第一步 v1，Euler 到 z5/6，重算第二步 v2，Euler 到clean；与 V16 缓存 `terminal`（最终pipeline latent，不是速度）校验最大差0。训练56窗（V16 train labels去掉内部holdout jp2144-front/follow四窗），验证4窗；测试 jp3525/jp18277 不参与。

### S1 · teacher-forced history

- V15原权重 + 最后10块 rank16 LoRA，**6,307,840** 参数；冻结VAE/text。
- 目标：Eq.9最后区间固定 `σ:1→0`：`v*=(noise−clean_T0)/(1−0)=noise−clean_T0`；一步学生σ=1一次前向；无DMD、无辅助去噪器/fake score。
- AdamW lr5e-5 warmup10 wd.01 clip1，200步，约1.58 s/步，峰值6369 MiB；val endpoint MSE **0.06717→0.01787（−73.4%，best step175）**，最后0.01883；val速度MAE 0.1860→0.0951。
- 一步生成、37帧、两窗自生成历史，对V15两步教师的教师一致：

| 跟车目标 | 对V15两步教师MAE | edge F1 |
| --- | ---: | ---: |
| jp1341 | 13.18 | .8525 |
| jp3525 | 12.70 | .8698 |
| jp18277 | 10.24 | .8621 |
| **平均** | **12.04** | **.8615** |

对比：raw one-step平均20.93/.785；V21全一步平均15.46/.8084；V21首窗一步+续窗两步平均12.374/.8496（后者两窗需3次DiT评估）。S1只需2次，实测37帧总时延约4.14–4.29 s（同一步基线；非端到端实时结论）。**S1成为新的最快一步研究候选，但视觉仍明显不如V15两步：白车灰化/条纹，车体结构仍弱，未达“V15质量的一步”gate。**

S1真实前摄：MAE相对V15基线互有胜负（val21.19 vs21.41略好；jp3525 21.69 vs21.47略差；jp18277 22.64 vs22.34略差）；LPIPS全面更低（.203/.185/.201 vs .214/.202/.214），edge F1也略高。速度备选成功，质量上限失败。保留 `output/s/s1-r16-b20-29/best-step0175.safetensors`、评估 `output/s/eval/`。

### S2 · on-policy 自历史（只完成部分）

当前 S1 滚出首窗最后3潜帧作为第二窗history；把LoRA delta临时归零，让V15两步教师在这份**学生历史**上给第二窗clean endpoint；学生从同噪声/条件/历史一步回归；refresh每20步。内部 jp2144 两seed endpoint MSE **0.02716→0.02648**（first .03475→.03369；second .01956→.01927）。随后宿主机numpy分配失败，从step40续训时GPU OOM，对step40的六站独立成片评估未完成。保留 `output/s/s2-self-b20-29/best-step0040.safetensors`，**仅消融，不计成绩，不进候选默认**。S2不是Eq.10 DMD：只有history分布刷新，无分布匹配/fake score。

## 研究结论与下一步（与训练特辑一致）

1. 默认不切；Q3为pilot质量候选（真实前摄约5%–6%，非数量级），S1为最快一步候选但未到V15质感。
2. 先扩数据/多路线与原生分辨率，不盲目加大rank/步数；Q1证明自动指标会奖励网格伪影。
3. S1是flow-map在固定单点(1→0)的平均速度监督；下一步用V15中间z5/6加第二个固定区间目标做**flow-map-lite**，不是完整MeanFlow/any-step；不要直接加JVP/128基曲率头/DMD。
4. 像素路线先冻结主干做1–8M参数几何引导ROI确定性残差U-Net（1 NFE），不先整帧像素扩散；参考PixelDiT/PixelFlow/DiP/PiD/Video-PiD与DLSS官方事实，不将DLSS当扩散实时性证据。
5. Tesla公开说法（Musk 2026-11-22 X帖）是公司自述非论文、非可复现recipe、与DriveRender(HKUST+DeepRoute)无隶属；最接近的启发是共享特征/条件少步/上一帧加噪/noise-in-pixels-out与轻量decoder，但仍需独立设计实验。

