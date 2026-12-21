# DriveRender 训练特辑：材料、论文与路线

主报告：[DriveRender 训练特辑 · 论文、架构与训练路线](../../reports/15-training-special.html)（中文，离线打开；15 张动态 SVG，独立 Pixel-wise Diffusion 与 DLSS 章节）。

本目录保存这次训练调研的**可审计原料**，与自研工程实测、官方 DriveRender 1179cbd 材料分开：

| 路径 | 内容 |
| --- | --- |
| [papers/](papers/) | 13 篇 arXiv 原始 PDF（共约 319 MiB）与逐页抽取文本 `.txt`；SHA-256、页数、字节见 [manifest.json](manifest.json) |
| [notes/one_step.md](notes/one_step.md) · [json](notes/one_step.json) | MeanFlow、iMF、AnyFlow、AnyFlow 2.0、FlashRender 的公式、训练、算力、结果与代码核验 |
| [notes/driving_world.md](notes/driving_world.md) · [json](notes/driving_world.json) | Waypoint-2、GenOne、Tesla Reality View 公开声称/证据等级、两个开源复现 |
| [notes/pixel_diffusion.md](notes/pixel_diffusion.md) · [json](notes/pixel_diffusion.json) | PixelFlow、JiT、PixelDiT、DiP、Pixel Mean Flows、PiD 的架构与对照；DLSS 4/4.5 辨析；DriveRender 专题建议 |
| [notes/repos.md](notes/repos.md) · [json](notes/repos.json) | 16 条仓库审计：许可证、训练/推理代码、权重、硬件要求、README 声明、时间戳 |
| [notes/web/](notes/web/) | 2026-12-20 保存的 NVIDIA DLSS 官方技术页/开发者博客 HTML 快照与 SR/FG 编程指南 PDF |
| [manifest.json](manifest.json) | 13 篇论文的 arXiv 号、题名、作者、主题、下载日期、文件名、页数、字节、SHA-256、Web 快照清单 |

## 13 篇下载论文

**一步／少步／蒸馏**：MeanFlow（2505.13447）、iMF（2512.02012）、AnyFlow（2605.13724）、AnyFlow 2.0（2612.05524）、FlashRender（2609.03563）。

**驾驶／世界模型**：Waypoint-2（2612.08135）、GenOne（2611.41524）。

**Pixel-space／像素解码**：PixelFlow（2504.07963）、JiT（2511.13720）、PixelDiT（2511.20645）、DiP（2511.18822）、Pixel Mean Flows（2601.22158）、PiD（2605.23902）。

> 用户提到的“MeaFlow”按上下文映射为 **MeanFlow**（2505.13447）；未检索到另一篇同名扩散论文。DLSS 不是论文，也不是扩散模型；对应 NVIDIA 官方网页与 SDK 快照在 `notes/web/`，正文在报告第 05 章。

## 复现与引用边界

1. 论文数字均为作者在其数据/硬件设置下报告；本机没有复现其训练。FID 跨数据集/跨论文不直接排名。
2. 仓库审计基于 2026-12-20 的 GitHub API/raw README/tree；未 clone、未构建、未训练、未 benchmark。仓库和权重可用性可能变化。
3. **不能直接复制的旗舰训练规模**：AnyFlow 2.0 主实验 16×GB200；FlashRender 8×RTX PRO 6000 约两周；Waypoint-2 训练数据和代码未发布；GenOne 仅 README placeholder；PiD 1.3B 像素解码在 2048² 约 13GB（RTX 5090）。
4. **许可证**：FlashRender、AnyFlow、PiD 等为 Apache-2.0；PixelDiT 为 NVIDIA NSCLv1（非商业）；DiP/GenOne/mini-reality-view 缺 repo license；Waypoint-2 论文 CC BY-NC-ND 4.0；open-revisualizer 代码 MIT 但数据/生成组件非商业。实际采用前查 [repos.md](notes/repos.md) 与每个来源的最新 LICENSE。
5. Tesla Reality View 只有 Musk/工程师 X 帖、媒体转述与独立分析，无 Tesla 论文、代码、权重、独立延迟测量。36fps 是显示/输出率；8 块/36fps、4 周期/18Hz 的 0.222s 是算术一致，不是实测端到端延迟，也不是 36 次模型前向/秒。
6. 本工作**没有**调用 GPT/OpenAI/Codex 或其他外部 LLM API；没有下载模型权重或在 3060 上运行训练；没有改官方参考源码或自研默认模型。报告提出的 G0–G5 均待做。

生成与校验入口：

```powershell
python -X utf8 reports/src/training_special_final_build.py
python -X utf8 reports/src/training_special_final_qa.py
python -X utf8 reports/src/training_special_diagrams.py --check
```
