# 文档索引

[回到首页](../README.md) · [当前任务](../TODO.md) · [HTML 报告](../reports/README.md) · [代码地图](../rvr/README.md)

## 按问题阅读

| 问题 | 入口 |
| --- | --- |
| 从官方实现到 V1–V21 的全脉络、逐版动图与媒体 | [全脉络档案](../reports/12-atlas.html) · [技术时间线](atlas/timeline.md) · [基准核算](atlas/benchmark-synthesis.md) · [V22 阴性实验](atlas/V22-experiment.md) |
| 官方论文 v3 × 官方开源代码逐行/逐式精读与我们的改进计划 | [论文×代码精读](../reports/13-paper-code.html) · [论文笔记](official/paper-reading.md) · [源码笔记](official/code-generator.md) · [改进计划](official/our-improvement-plan.md) |
| 训练前沿调研：13 篇论文、Pixel-space/DLSS 专题与 G0–G5 训练路线 | [训练特辑报告](../reports/15-training-special.html) · [论文下载](training/papers/) · [笔记](training/notes/) · [资料索引](training/README.md) |
| A1/A2 与 Q/S 第一轮真实训练结果、失败与下一步 | [A1 报告](experiments/A1-official-runtime.md) · [A2 契约](experiments/A2-geometry-reference.md) · [Q/S 实跑记录](experiments/QS-actual-runs.md) · [补充论文库](../papers/training-special/README.md) |
| 深读论文、像素扩散专题与架构假说（12 张动态 SVG 的实跑读本） | [14 · 从两步教师到实时神经渲染](../reports/14-training-special.html) · [深度笔记](training-special/notes/) |
| 作者与本地实现在哪些环节不同 | [全流程复核](AUDIT.md) · [59 项对比](../reports/09-base.html) |
| 为什么旁车消失，PSR 能否替代两步 | [V20 实验与限制](versions/V20.md) · [V21 分窗与三方对照](../reports/09-base.html#v21) |
| 每次发布要测什么 | [版本记录模板](versions/TEMPLATE.md) · [发布约定](../reports/README.md) |
| 如何准备视频和运行单图、四路或六路 | [早期样片和操作指南](legacy.md) · [东京数据](Tokyo.md) · [跨数据集](Cross-eval.md) |
| 一步、实时和蒸馏分别测什么 | [一步方案](one_step.md) · [实时路线](realtime.md) · [早期架构](architecture.html) |
| 以前计划过什么 | [按时间保留的交接清单](roadmap-v19.md) |

## 按版本阅读

| 版本 | 主题 |
| --- | --- |
| [V21](versions/V21.md) | 跟车首窗与续窗、教师历史与学生历史、混合步数 |
| [V20](versions/V20.md) | 补点、滚动历史、全量条件、编解码、12 组 PSR |
| [V19](versions/V19.md) | 官方对照、PSR 首轮、停顿复测 |
| [V17–V18](versions/V17-V18.md) | 浏览器实时回放、解码与车辆交接 |
| [V16](versions/V16.md) | 短窗口训练与 DMD 对照 |
| [V15](versions/V15.md) | 作者两步推理、六路重建、固定提示 |
| [V14](versions/V14.md) · [V13](versions/V13.md) | 因果短窗和早期蒸馏 |
| [V12](versions/V12.md) · [V11–V12](versions/V11-V12.md) | 接入作者代码、比较各阶段 |
| [V9–V10](versions/V9-V10.md) · [V8](versions/V8.md) | 早期学生模型、几何和速度 |
| [V1–V21 进展](../reports/02-progress.html) | 从单图重建到多摄像头跟车与一步训练 |

文档中的命令从仓库根目录执行。旧版 HTML 是当时的快照，旧脚本名可通过 `python run.py 名称.py` 启动。
