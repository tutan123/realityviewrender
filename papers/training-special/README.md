# DriveRender 训练特辑 · 本地论文库

下载核验日期：2026-12-20（Asia/Shanghai）。这些是公开发布的论文 PDF，只供本地研究阅读；论文/权重/数据各有自己的许可，下载不等于获得训练数据或模型权重授权。`text/` 是前7篇已抽取的纯文本，仅便于检索，以PDF为准；NVIDIA DLSS官方材料与新增像素论文的抽取文本在 `../../docs/training-special/sources/pixelwise/`。

主报告：[15 · DriveRender 训练特辑：论文、架构与训练路线](../../reports/15-training-special.html)。配套精读笔记：[docs/training/notes](../../docs/training/notes/)；Q/S 第一轮实跑：[QS-actual-runs.md](../../docs/experiments/QS-actual-runs.md)。

| 本地文件 | 论文 / 版本 | 首页机构 | SHA-256 前16位 |
| --- | --- | --- | --- |
| `anyflow-2605.13724.pdf` | AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation · arXiv:2605.13724v1 | NVIDIA / Show Lab NUS / MIT | `5c868d02d9b18855` |
| `anyflow2-2612.05524.pdf` | AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression · arXiv:2612.05524v1 | NVIDIA | `43a17816de3579f0` |
| `flashrender-2609.03563.pdf` | FlashRender: Few-Step Generative Rendering via Camera-Controlled Video MeanFlow · arXiv:2609.03563 | EverEx / Yonsei / Korea University | `4405863e693371e5` |
| `waypoint2-2612.08135.pdf` | Waypoint-2: A Separable Causal Video World Model for Real-Time Streaming on Consumer Devices · arXiv:2612.08135v1 | Overworld | `2d5dc3c865b75bf1` |
| `genone-2611.41524.pdf` | GenOne: Generate Once, Render Multiple Views for Multi-Camera Driving Video Generation · arXiv:2611.41524v1 | HKUST / DeepRoute.AI / Tsinghua | `dc12826fd1957f8e` |
| `meanflow-2505.13447.pdf` | Mean Flows for One-step Generative Modeling · arXiv:2505.13447v1 | CMU / MIT | `23e601b476d6c32f` |
| `improved-meanflow-2512.02012.pdf` | Improved Mean Flows: On the Challenges of Fastforward Generative Models · arXiv:2512.02012v2（CVPR 2026） | CMU / MIT / Adobe / THU | `19a2a27ed86cc813` |
| `pixeldit-2511.20645.pdf` | PixelDiT: Pixel Diffusion Transformers for Image Generation · arXiv:2511.20645v2 | NVIDIA / Rochester | `72de48b44936dc51` |
| `pixelflow-2504.07963.pdf` | PixelFlow: Pixel-Space Generative Models with Flow · arXiv:2504.07963v1 | HKU / Adobe | `6c15f0751e67f7ec` |
| `pixelmeanflows-2601.22158.pdf` | One-step Latent-free Image Generation with Pixel Mean Flows · arXiv:2601.22158v3 | MIT / CMU | `eeb12d58cad22202` |
| `dip-2511.18822.pdf` | DiP: Taming Diffusion Models in Pixel Space · arXiv:2511.18822v3（CVPR 2026） | NJU / Tencent Youtu / NUS | `0a855dcd2383d36b` |
| `pid-2605.23902.pdf` | PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion · arXiv:2605.23902v1 | NVIDIA | `a75fe0a840f20339` |
| `videopid-2612.01206.pdf` | Video-PiD: One-Step High Resolution Streaming Pixel Diffusion Renderer for Video World Models · arXiv:2612.01206v1 | USTC / 阿里 / 上交 / 浙大 | `053eef011085064d` |

## 名称核对与未包含项

- **“MeaFlow”**：截至2026-12-20未在 arXiv/公开网页找到生成模型领域名为 MeaFlow 的论文；很可能指 **MeanFlow**（本库已收原文及 iMF 后续）。本报告按 MeanFlow→iMF→AnyFlow→AnyFlow2 族解读，未把不存在的同名论文当事实。若另有所指，需补链接再核。
- **DriveRender** 原文已存在于项目根 `paper.pdf` / `paper.txt`，不在此重复下载；作者为 HKUST + DeepRoute，**不是 Tesla FSD 的实现论文**。
- **Waypoint-2 / GenOne** 论文可下载，但截至该日官方代码/权重未发布（GenOne仓库只有README；旧`GenOneView`链接404）。GenOne论文中的速度是聚合GPU时间且固定7机位、给全片未来3D框，不能当单请求实时或DriveRender即用模型。
- AnyFlow2/FlashRender有官方代码/权重/训练配置，但训练规模分别约16×GB200、8×GPU多日，本机RTX3060 12GB没有复现其训练。PixelDiT权重为NVIDIA非商业研究/评估许可；FlashRender/Apache-2.0基座另取；各模型权重的许可要分别核对。
- 本库不包含模型权重、数据集或第三方代码拷贝；任何实验均未调用 GPT/OpenAI 云端模型 API。
