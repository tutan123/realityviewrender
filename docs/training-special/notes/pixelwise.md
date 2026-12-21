# 像素级扩散与实时神经渲染：PixelDiT、PixelFlow 及后继工作对 DriveRender 的启示

> 证据截止：2026-12-20。阅读对象为 PixelDiT v2，以及新下载的 PixelFlow、pixel MeanFlow、DiP、PiD、Video-PiD；NVIDIA DLSS 只使用官方页面、开发者博客与 Streamline 编程指南。文中的“本报告推断”“粗算”均非论文实测。指针代号见文末；页码是 PDF 页脚页码，表号按原文。
>
> 选文口径：只收直接建模原始像素、在像素空间做细化，或把 latent 到 RGB 的生成式解码作为核心的工作；不把一般视频超分、纯 Transformer 解码器或与像素生成无关的实时渲染工作充数。

## 0. 先厘清三个“pixel-wise”

“逐像素扩散”在中文讨论里常把三件不同的事混在一起。第一是**像素空间生成**：扩散或 flow 的状态就是 RGB，不用 VAE 自编码器；PixelDiT、PixelFlow、pMF 属于此类。第二是**像素级局部细化**：全局仍由粗粒度 patch/Transformer 建模，另设小分支或局部头恢复高频；PixelDiT 的 PiT、DiP 的 Patch Detailer Head 属于此类，但它们整体仍在像素空间端到端训练。第三是**渲染输出端的图像空间预测**：主生成器仍在 latent 空间，像素模型只负责条件解码、上采样、补细节，甚至只是逐帧神经渲染；PiD、Video-PiD 属于生成式解码，DLSS 属于实时神经渲染，后者并无证据是扩散模型。

因此，“pixel-wise”描述的是**计算发生在哪个空间、模型输出什么、在管线哪一级工作**，不是一种单一算法。一个模型可以是“pixel-space diffusion”，却不做逐像素独立采样；也可以是“one-step pixel renderer”，但推理时根本没有迭代去噪。

> **【盒内洞察｜细边缘值得押注，整帧像素扩散不应是第一招】**
>
> 在**小车轮廓的细边、画面内小字、细碎反射与高光过渡**上，像素分支有可信的技术理由胜出：它不经过 VAE 的 8× 空间下采样瓶颈，也不把 16×16 区域先压成一个语义向量；PixelDiT 在编辑实验里把未编辑背景 MSE 降到 FLUX 的约 1/6，并直接展示小场景文字被两种 VAE 先破坏 [PD 图1、表14]；PiD 的生成式像素解码对小字把 LPIPS 降到 0.09，而多步教师为 0.16–0.21 [PiD 表2]。但这证明的是“高频生成了、感知更锐”，不等于逐字保真，更不证明驾驶场景安全。
>
> 对 DriveRender，**480×832 比 320×192 多 6.5 倍像素、每潜帧多 6.5 倍 token**；PixelFlow 式 4×4 像素 patch 在 480×832 每 RGB 帧有 24,960 个 token，自注意力对数为 320×192 的 42.25 倍。PixelDiT 的 16×16 全局压缩虽把序列降回 1,560，逐像素 PiT 分支仍需处理 399,360 个位置；按原文表16 的 1024²/16 的 7,147 GFLOPs 做面积粗算，一个前向约 2.7 TFLOPs，尚未计 CFG 与多步。**单张 RTX 3060 12 GB 上，先做“冻结主干 + 少量像素参数的 ROI 残差细化器/一步解码头”比从零训练整帧像素扩散合理得多；后者应留在离线研究分支。** DLSS 的可迁移物是几何引导、运动反馈、单帧确定性和局部控制，不是“DLSS 成功所以像素扩散能实时”的因果结论。

---

## 1. 为什么 latent 先赢，PixelDiT 又补上了什么

### 1.1 Latent 的胜利是成本曲线，不是“latent 必然更清晰”

Latent diffusion 把去噪从百万级 RGB 标量搬到压缩表示，使全局注意力、激活和 KV 缓存的规模都降到可训练、可推理的范围 [PD §1–2.1]。按 PixelDiT 表15 的统一口径（一次乘加计 2 FLOPs），DiT-XL/2、SiT-XL/2 的单次前向约 238 GFLOPs，而 PixelFlow-XL/4 为 5,818 GFLOPs；PixelDiT-XL 把像素模型压到 311 GFLOPs，FID 1.61，才明显改变“像素空间必然很贵”的叙事 [PD 表15、§4.5]。所以早期选择 latent，本质是 VAE 用一次有损压缩换来了多步生成的可负担性；代价是扩散被绑在“重建目标”的编码器上，且最后仍要付解码器的时间。pMF 甚至指出，标准 SD-VAE 解码器在 256²、512² 单独就要 310、1,230 GFLOPs，已超过其整个单步生成器的 33–272 GFLOPs [pMF 表6–7、§6.3]。当生成器变少步后，原本可忽略的解码器不再是免费午餐。

DriveRender 一侧的经验也一致：本机 3060 的一次 57 帧、640×368 分段计时中，VAE 编解码合计 15.66 s，去噪 27.62 s [DR-realtime L69]；即使去噪减半甚至免费，串行 VAE 仍会压住吞吐。这解释了为什么 2026 年的新工作开始把“解码 + 放大 + 细节合成”当作一个生成问题，而不是一个固定重建器。

### 1.2 VAE 的信息损失：PixelDiT 给出的硬证据与边界

PixelDiT 的论证分两层。第一层是**目标错位**：VAE 的重建损失只部分对齐下游生成目标，压缩越激进，高频纹理、细结构越容易被抹掉；潜空间的纹理平滑或色偏又需要扩散模型去补偿 [PD §2.1]。第二层是**可观察的误差累积**：先用 FlowEdit 做“自行车→摩托车”的局部编辑，再展示 SD3、FLUX 的 VAE 直接重建图——在进入扩散前，墙上的小场景文字已经被编码器损坏；随后的 latent 编辑保留不住这些背景细节。PixelDiT 不含 VAE，直接像素去噪，在相同编辑中保住了小字 [PD 图1(b)、§4.4]。

PixelDiT 还做了量化：FlowEdit 的 281 对样本，用 SAM3 取编辑框，只比较框外背景，PixelDiT 的 MSE 0.001522、SSIM 0.8628；SD3 为 0.004349、0.8400；FLUX 为 0.009105、0.8254 [PD 表14]。也就是 MSE 比 FLUX 低约 6.0 倍（0.009105/0.001522≈5.98），SSIM 从 0.8254 升到 0.8628。**边界**：这不是“所有 VAE 都会把字写错”的普适定律，文中只给了一个高压缩 tokenizer 条件下的编辑案例和背景统计，并未报告每像素互信息、统一重建 PSNR 或驾驶图像上的损失；低压缩 VAE、更强 tokenizer 会改变结论。它足以证明“VAE 瓶颈会在细字/细纹理上变得可见”，不足以证明“像素扩散在整体图像质量上必然超过 latent”。PixelDiT 自己也承认像素模型与最佳 latent 仍有差距，并把原因归于像素分布更难、训练配方尚不成熟 [PD §5、§I]。

PiD 从解码侧补了同一问题的另一面：重建导向的 VAE 解码器“只恢复 latent 里已有的东西”，会原样传递甚至放大 latent 的伪影，不会合成缺失纹理；它展示小字已经被 VAE 编解码损坏，而生成式解码可重建出更锐的笔画 [PiD §1、图5]。但生成式重建也可能“编造出看起来像字的笔画”，后面必须区分感知锐度与事实保真。

### 1.3 PixelDiT 的结构：双尺度建模，不是“把 ViT patch 调小”

PixelDiT 把像素建模拆成两条通路 [PD §3.1–3.2、图2–3]：

1. **Patch-level DiT**：把图像切成不重叠的 $p\times p$ patch，默认 $p=16$，投影到宽度 $D$，经 $N$ 层 DiT 做全局语义。T2I 时这里换成 MM-DiT，图像与冻结 Gemma-2 给出的文本 token 分路做联合注意力 [PD §3.3]。256² 下表里是 16×16=256 个 patch token；到了我们 480×832 即 30×52=1,560 个。
2. **Pixel-level DiT（PiT）**：先用线性层把**每个像素**的 RGB 投成 $D_{\rm pix}=16$ 维像素 token，再按 patch 重排为 $p^2$ 个一组。它不是只算每个 patch 一个向量，而是每个像素都有隐藏状态。若一次注意力直接作用于 $H\times W$ 个像素 token，复杂度和显存是 $O((HW)^2)$，不可行。
3. **Pixel-wise AdaLN**：每个 patch 的语义 token 经线性映射 $\Phi:\mathbb{R}^{D}\to\mathbb{R}^{p^2\cdot 6D_{\rm pix}}$，为 patch 内**每个像素分别**产生注意力和 MLP 的六组 scale/shift/gate。它让同一 patch 内不同像素收到不同的全局上下文调制，而不是像普通 AdaLN 那样整图共享，或只把 patch 条件广播给 $p^2$ 个像素 [PD 式(2)–(7)、图3]。
4. **Pixel Token Compaction**：进入跨 patch 自注意力前，先把每个 patch 内的 $p^2\times D_{\rm pix}$ 个像素 token 线性压成 1 个宽 token，参加全图注意力，再线性展开回像素 token，并与残差支路结合。它只缩短**全局注意力**的序列，不把像素级计算删除；压缩长度从 $HW$ 降到 $L=(H/p)(W/p)$，注意力对数为 $p^4$ 倍下降（$p=16$ 时降 256 倍）[PD §3.2]。

几个消融把“哪里有用”钉得很清楚。纯 patch 的 Vanilla DiT/16 在 80 epoch 只有 9.84 gFID；加 RoPE/RMSNorm 是 8.53；加双级但不做 compaction 直接 OOM；加 compaction 到 3.50；再加 pixel-wise AdaLN 到 2.36（80 epoch）、1.61（320 epoch）[PD 表5]。无 compaction 的变体据表6 达 82,247 GFLOPs 并 OOM，完整模型为 311；去掉 PiT 中的自注意力可降到 279 GFLOPs，但同预算下更差（80 epoch 2.56 vs 2.36；160 epoch 2.22 vs 1.97）[PD 表6]。所以结论不是“像素分支越深越好”，而是**少量局部层 + 正确的跨 patch 信息交换 + 逐像素调制**才划算；只加 MLP 刷细节不够。

另一个必须写清的限定：PixelDiT 虽不用 VAE，却不是完全“从零只用像素”。class 模型用冻结 DINOv2 的中间特征做 REPA 对齐（XL 在第 8 个 block，权重 0.5）；T2I 用冻结 Gemma-2 文本编码器，1K 阶段关闭 REPA [PD §3.3–3.4、表7–8]。REPA 很关键：去掉后 80 epoch FID 从 2.36 变 6.58、IS 从 282.3 变 165.96；160 epoch 从 1.97 变 4.33、IS 从 299.4 变 242.4 [PD 表11]。这说明“去掉重建 VAE”不等于“去掉所有预训练表征”；它依赖语义/文本先验和特征对齐来稳定高维优化。

### 1.4 目标、训练规模、采样与数字

PixelDiT 采用 Rectified Flow 的**速度匹配**：学习网络直接预测像素空间的速度场 $v_t$，最小化 $\|f_\theta(x_t,t,y)-v_t\|_2^2$，再加 REPA 项 [PD 式(8)、§3.4]。它不是 flow 与 diffusion 的折中说法游戏：训练目标确为速度 MSE，采样用适配 Rectified Flow 的 FlowDPM-Solver（DPM-Solver++ 的修改版），bf16 精度 [PD §4.1]。分类条件默认 100 步、T2I 默认 25 步；**PixelDiT 本身没有蒸馏、没有一致性/MeanFlow 训练，也不是一步模型**。它用更长训练和双级架构换质量，而不是靠少步换速度。

模型规模：B 184M、L 569M、XL 797M；XL 为 $N=26$、$M=4$、$D=1152$、16 头、$D_{\rm pix}=16$。T2I 为 1.311B，$N=14$、$M=2$、$D=1536$、24 头、$D_{\rm pix}=16$ [PD 表3、表7–8]。ImageNet 256 的 XL 训练 1.6M iter、batch 256（约 4.096 亿次样本抽取）、EMA 0.9999、AdamW、bf16、logit-normal 时间采样；512² 从 320 epoch 的 256² 权重再微调 530 epoch [PD §4.1、表7]。T2I 汇集约 2,600 万图文对（1024² 多宽高比），先在 512² 训练 400K iter、batch 1024，再在 1024² 微调 100K iter、batch 768；约合计 4.864 亿次图文样本抽取 [PD §4.1、表8]。**论文没有给 GPU 数量、GPU 小时或墙钟时间**，这些抽取量是我们的乘法换算，不能当作能耗。

| 指标 | 结果 | 口径与指针 |
|---|---|---|
| ImageNet 256² | gFID **1.61**、sFID 4.68、IS 292.7、P/R 0.78/0.64 | XL/16，320 epoch，100 步 [PD 表1、表9] |
| ImageNet 512² | gFID **1.81**、sFID 5.61、IS 278.6、P/R 0.78/0.67 | 256² 权重后 +530 epoch [PD 表2、表18] |
| T2I 512² | GenEval **0.78**、DPG-Bench **83.7** | PixelDiT-T2I，25 步 [PD 表4] |
| T2I 1024² | GenEval **0.74**、DPG-Bench **83.5** | 1.311B，约 26M 图文对 [PD 表4，摘要] |
| 单前向算力 | 311.19 / 1,352.24 / 7,147.17 GFLOPs | XL/16 在 256²/512²/1024²；乘加=2 FLOPs [PD 表16] |
| 推理吞吐 | 1.07 样本/s @512²；0.33 样本/s @1024² | 单张 A100、fp16、25 步、1.3B T2I [PD §4.3 表4] |

补充：80 epoch 的 XL 已达 gFID 2.36、IS 282.3；继续到 800 epoch 为 1.54 [PD 表17]。这说明架构收敛快，但官方主结果用的是长训练。对 PixelFlow-XL（1.98）等像素基线，PixelDiT 的优势主要是 320 epoch 时的 FID 与多样性权衡，不是小数据/单卡可复现的结论。

**限制与失败尝试**也值得照抄到研究计划里：作者称 1.3B T2I 对几何和纹理都复杂的手、精细建筑仍会失手；速度预测在更深、更长训练时容易出现 loss spike，缓解手段有 x-prediction、梯度裁剪等，但“不牺牲效率地彻底消除”仍开放 [PD §I、附录 G]。低频谱基的 AdaLN 不如全逐像素 AdaLN；Haar 小波分解无增益；cross-attention/拼接条件更差；x-prediction 可减 spike 但未超过直接速度预测 [PD 附录 G.1–G.3]。因此把 PixelDiT 当“可直接改到 3060 的配方”会低估其训练不稳定性和算力门槛。

### 1.5 能否与一步/少步结合？

要分三层回答，不能混淆证据：

- **PixelDiT 原文没有蒸馏**，也没有报告 1/2/4 步质量；其主结果是 25–100 步。把它说成“少步像素模型”不准确 [PD §4.1]。
- **pMF 证明“从零训练的 latent-free 一步像素生成”可行**：它沿用 JiT/iMF 的大 patch Transformer，把网络输出设为 $x$，用 MeanFlow 的 $(r,t)$ 平均速度约束训练，ImageNet 256 一步 FID 2.22 [pMF 摘要、§4–6]。但它的骨干不是 PixelDiT，也未迁移到 PixelDiT 的 PiT；不能写成“PixelDiT + MeanFlow 已被验证”。
- **PiD 证明 PixelDiT 系骨干可以蒸馏到少步**：它从官方 1.3B PixelDiT-T2I 权重出发，把高分辨率 T2I 先验改成条件像素解码器，再用 DMD2 蒸出 4 步学生，同时把 CFG 蒸进学生 [PiD §3.3–3.4、§4.2]。这里像素扩散/flow 确实与少步蒸馏合用了，但对象是“latent 条件下的解码器”，不是无条件/文生图的 PixelDiT 生成器。

**本报告判断**：若要把 PixelDiT 做成 1–4 步 DriveRender 模块，最短路是“先冻结/蒸馏再落地”（DMD2 类分布匹配、或从多步教师做学生），而不是直接给原模型换 MeanFlow 损失；需要先验证 PiT 的逐像素速度/去噪场在中间时刻是否可靠，否则少步蒸馏会把高频先验压成平均模糊。若只做后解码细化，甚至不必先上生成模型：确定性残差学习可能已拿到大部分 VAE 去模糊收益，成本低一个量级。

---

## 2. 关键新论文：它们分别推进了哪一格

### 2.1 PixelFlow（2025-04）：同权重跨分辨率级联的像素 flow

PixelFlow 的准确身份是 Shoufa Chen、Chongjian Ge、Shilong Zhang、Peize Sun、Ping Luo，香港大学与 Adobe，arXiv:2504.07963v1（2025-04-10），代码 <https://github.com/ShoufaChen/PixelFlow> [PF 首页、脚注；arXiv 元数据]。它与 PixelDiT 是不同团队、不同路线，不应混称。

方法是**在原始像素上做多尺度 flow matching**：目标图递归 2× 下采样成多个分辨率；每个阶段定义相邻两个尺度的含噪起止图像，在阶段内对时间重标定并回归速度场；所有阶段共享同一套 DiT-XL 权重。训练时从各尺度均匀抽阶段，使用 sequence packing 混不同分辨率样本，2D RoPE、分辨率 embedding；采样从最低分辨率纯噪声开始，逐级去噪、放大、重加噪衔接。T2I 用 Flan-T5-XL、块内加交叉注意力 [PF §3.2–3.4]。它和 PixelDiT 的关键差别是：**PixelFlow 依靠“在低分辨率多做、到高分辨率少做”的级联调度省算力，PixelDiT 依靠双级 transformer 和逐像素调制在单个网络内分工**；前者不需要单独的 VAE 或 upsampler 网络，但最终阶段仍是全分辨率计算。

默认 patch 4×4、起始为 8×8 个 token（即 32×32 图像），256² 实验为 4 个阶段；常用每阶段 30 步，论文也用了自适应 Dopri5 与逐阶段递增 CFG。DiP 表1 按统一口径把 PixelFlow-XL/4 记为 120×2 NFE（CFG 使前向翻倍）[PF §4.2–4.3；DiP 表1]。结果：256² ImageNet FID **1.98**、sFID 5.83、IS 282.1、P/R 0.81/0.60；参数量 677M，T2I 版 0.9B [PF 表4；PD 表1、表4、表15]。T2I 512² 的 GenEval 为 0.60（带提示词改写为 0.64†），DPG 77.93；T2I-CompBench 颜色/形状/纹理为 0.7578/0.4529/0.6006（改写后 0.7689/0.5059/0.6273）[PF 表5]。按 PixelDiT 表4 在单 A100、fp16、512² 的统一测量，吞吐 0.05 样本/s；DiP 表1 的对比延迟为 7.50 s/样本（256²，两者的计时硬件在本文中未具名）[PD 表4；DiP 表1]。原文**没有公布 GPU 数量/小时**，不能拿 320 epoch 反推具体能耗。

它的贡献是证明“单一模型、无 VAE/无外置超分器”的像素 flow 也能端到端达到 1.98；局限则是：最后全分辨率阶段占总推理时间约 **80%**，且 conv/attention 序列越长收敛越慢 [PF Limitations]。所以它很适合说明“级联能把平均算力摊低，却不能消除最大分辨率的账单”，而 DriveRender 的 480×832 比 256² 多 6.1 倍像素，恰好踩在这个账单上。

### 2.2 pixel MeanFlow（pMF，2026-01）：把一步像素生成从零做出来

pMF 的作者为 Yiyang Lu、Susie Lu、Qiao Sun、Hanhong Zhao、Zhicheng Jiang、Xianbang Wang、Tianhong Li、Zhengyang Geng、Kaiming He（MIT/CMU），arXiv:2601.22158v3（首版 2026-01-29，v3 2026-05-09），代码 <https://github.com/Lyy-iiis/pMF> [pMF 首页；arXiv 元数据]。核心不是“又一种像素网络”，而是**把网络输出空间与损失空间分开**：网络直接输出近似干净图像的 $x_\theta$，经 $x(z_t,r,t)\triangleq z_t-t\,u(z_t,r,t)$ 换算成平均速度 $u_\theta=(z_t-x_\theta)/t$，再用 MeanFlow 恒等式与 JVP 在瞬时速度 $v$ 空间回归。这样网络不必直接预测高维、充满噪声的 $u$，而是输出位于低维图像流形附近的 $x$；在 256²、patch 16 的消融里，同为 B/16、160 epoch，$x$ 预测 1-NFE FID 9.56，直接 $u$ 预测则是 164.89，差距是灾难性的 [pMF §4、表2]。由于网络直接吐出像素图像，它还能直接加 LPIPS/ConvNeXt 感知损失；B/16 消融中 MSE 9.56→加 LPIPS 5.62→再加 ConvNeXt-V2 3.53 [pMF §4.4、图3]。

最终 pMF-H/16 以 956M、271 GFLOPs、**1 NFE** 在 ImageNet 256² 达到 FID **2.22**、IS 268.8；pMF-H/32 以 959M、272 GFLOPs 在 512² 达到 FID **2.48**、IS 284.9 [pMF 表5–7]。它是**从零训练，不做蒸馏**，训练用 JAX/TPU、Muon 优化器、batch 1024、H 型 360 epoch，并保留 50% 的 $r\ne t$ 采样；没有给出 TPU 数量、小时数和推理墙钟 [pMF 表8、致谢]。它的意义是给“像素空间必须多步”提供了反例；但范围仅限 ImageNet 类条件，无 T2I/视频，也未证明优于一步 latent：同表 iMF-XL/2 为 1.72 FID，生成器 175 GFLOPs（括号内所含解码器 310 GFLOPs）的一步 latent 基线 [pMF 表6]。所以它是**存在性证明**，不是 3060 上实时驾驶的方案。

### 2.3 DiP（2025-11 首发，CVPR 2026）：一个 0.3% 参数的局部卷积头能做什么

DiP 的作者为 Zhennan Chen、Junwei Zhu、Xu Chen、Jiangning Zhang、Xiaobin Hu、Hanzhen Zhao、Chengjie Wang、Jian Yang、Ying Tai（南京大学、腾讯优图、NUS），arXiv:2511.18822v3（2026-03-26），代码 <https://github.com/NJU-PCALab/DiP> [DiP 首页；arXiv 元数据]。它和 PixelDiT 同属“端到端像素扩散”，但结构更直接：DDT 变体的 DiT 在 16×16 大 patch 上建全局结构；每个大 patch 再由一个**轻量 4 下采样、4 上采样的卷积 U-Net Patch Detailer Head** 处理，输入是原始含噪像素 patch 与 DiT 给出的该 patch 全局特征，输出该 patch 的噪声预测。关键是它**不是后处理美颜**：头与主干联合训练，在每个去噪步预测噪声，只是位置放在最后一个 DiT block 之后，便于保持主干黑盒 [DiP §3.3–3.4、图5–6、附录C]。

参数量 631M，比无头的 629M 只多约 0.3%（约 2M）。ImageNet 256² FID：**1.79**（600 epoch，100×2 NFE）、1.98（320 epoch，75×2 NFE）、2.16（160 epoch，100×2 NFE）；512² 用 patch 32 的 DiP-XL/32 为 **2.31** [DiP 表1、表3]。速度上，论文报告 256² 的 DiP 100 步 **0.92 s/样本**，75 步 **0.70 s**；达到 PixelFlow-XL 的 1.98 FID 时比其 7.50 s 快 10× 以上，比 DiT-XL 的 2.09 s 也更快 [DiP 表1、§4.2]。其计时说明是“同一硬件环境实测，未具名型号”，对比时不能补写 A100/H100。训练成本方面，160 epoch 的卷积头版本为 **92×8 GPU 小时**（约 736 GPU·h，硬件型号未报）；把 DiT 从 26 层加到 32 层只从 5.28 改善到 4.91，而加头到 2.16；把宽度加到 1536 得 2.83，但参数到 1.1B、延迟从 0.88 到 1.49 s [DiP 表2、§4.3]。这组消融对 DriveRender 最有价值：**局部卷积归纳偏置比继续堆大全局 Transformer 更划算**。

局限与未证：仅 ImageNet 类条件，作者把 T2I/视频列为未来工作；Patch Detailer 是“每个 patch 独立并行”的局部细化，虽以 DiT 特征为条件，却没有显式的跨边界像素交互，因此不能保证跨越 16×16 边界的细长结构连续 [DiP §3.3–3.4、§5]。它证明 FID 和全局感知质量提升，不等于小字、车牌、薄车柱一定保真。

### 2.4 PiD（2026-05，NVIDIA）：把 latent 解码改写成条件像素扩散

PiD 的作者为 Yifan Lu、Qi Wu、Jay Zhangjie Wu、Zian Wang、Huan Ling、Sanja Fidler、Xuanchi Ren（NVIDIA），arXiv:2605.23902v1（2026-05-22），项目页 <https://research.nvidia.com/labs/sil/projects/pid/> [PiD 首页；arXiv 元数据]。它的定位对 DriveRender 最贴近：**不替换 latent 生成器**，而把 latent→像素的解码改成条件生成。做法是以 1.3B PixelDiT-T2I 为像素先验，扩到 2K（用 NTK-aware RoPE），加一个 ControlNet 风格的轻量卷积适配器：把**加噪的 latent** $\tilde z_\sigma$ 对齐到 patch token 网格，每两个主干 block 注入一次，并用 sigma-aware 门控控制信任程度；$\sigma\in[0,0.8]$，训练时让解码器见到不同噪声水平的 latent，因此能接住基础 LDM 提前停止后尚未完全去噪的 latent。最后用 **DMD2 蒸馏为 4 步学生**，并把 CFG 蒸进去 [PiD §3.2–3.4]。它统一了“512² latent → 2048² 图像”的解码与 4× 上采样；对语义 latent 还做 8× [PiD §3.1、§4.3]。

结果：FLUX.1[dev] 的 PiD(24/28) 即基础 LDM 只走 28 步中的 24 步，再由 4 步像素解码，NIQE 从最佳对比的 4.04 降至 3.50，Unipercept-IAA 66.21 高于最佳对比 64.12，GB200 单卡 `torch.compile` 延迟约 **211 ms**；2048² 在 RTX 5090、编译后 **979.3 ms、13.0 GB**，GB200 208.8 ms，H100 446.0 ms；编译后的 4K 在 RTX 5090 需要 9.238 s、22.5 GB [PiD 表1、表3]。摘要称 512→2048 “1 秒内、13 GB、RTX 5090”，与表3一致；它比 SeedVR2-3B、TSD-SR、InvSR 等 cascade 快约 3–6×，但 Real-ESRGAN 的 62.2 ms 仍更快，只是质量更低 [PiD §4.3、图7]。训练规模很硬：2.6M 高质量图；2K 像素先验在 128 张 H100 上约 1 天（20K iter、batch 128），latent 适配器联合微调在 64 张 H100 上约半天（30K iter、batch 64），DMD2 在 128 张 H100 上约 2 小时（3K iter、batch 16）[PiD §4.1–4.2]。**这不是本机可直接复制的训练配置；2K 推理的显存也已超过 12 GB（RTX 5090 实测编译后 13.0 GB）。**

它的贡献是把 VAE 解码器从“重建器”升级成“生成式解码 + 超分 + 细节合成”，并让基础模型可提前退出。局限：早期停止会“想象出额外细节”，可能与原 latent/原场景不完全一致；学生模型小字 PSNR 24.19 低于多步教师 25.00，SSIM 0.964 也低于 0.965，只是 LPIPS 0.09 更好 [PiD 表2、§4.4]——**感知更锐不等于笔画更忠实**。评测以无参考 IQA 和多模态大模型成对偏好为主，不是逐像素真值；高分辨率仍离不开 5090/GB200 级硬件。对 DriveRender 应借其“加噪 latent 条件 + 门控 + 一步/少步解码头”的思想，不应直接搬 1.3B 权重和 128×H100 训练。

### 2.5 Video-PiD（2026-12，USTC/阿里/上交/浙大）：流式、一步、每块前向的像素渲染器

Video-PiD 的作者为 Xijun Wang、Yizhen Zhang、Zanwei Zhou、Yuchi Xu、Liangyu Yuan、Yicheng Ji、Wenbo Su、Xin Li、Zhibo Chen、Bo Zheng（USTC、阿里、上海交大、浙大），arXiv:2612.01206v1（2026-12-01）[VP 首页；arXiv 元数据]。它把 PiD 的单图条件解码推到**视频世界模型的输出端**：输入是上游视频生成器的**最终去噪 latent**（Wan2.1、Wan2.2、MiniMax H3，各配一个轻量因果接口），不是 RGB 视频，也不修改上游。渲染器是 Visual DiT（3D RoPE、局部空间窗口 + block-causal 时间掩码，缓存有界 KV）与并行因果卷积 U-Net 的混合体，卷积支路保留多尺度空间细节；每个 chunk 一次前向，直接输出目标分辨率速度，在 $t=1$ 一步反推 RGB，即一次前向完成解码、放大、细节合成 [VP §3.1–3.2、图2–3]。

训练不是直接拿成对 HQ 监督：先从干净图像/视频做像素退化、冻结 VAE 编码和潜变量扰动，按“单帧 480p 空间恢复→25 帧双向时序→480p 到 2K 多分辨率→49 帧 block-causal 流式→一步时空对抗后训练”五阶段建立先验；数据约 2070 万图像候选、1120 万视频记录，再加 **156,556** 对生成输入（45,540 个合成 RGB 片段、111,016 段原生 Wan2.1 latent 序列）配离线超分伪 HQ 目标；用 DINOv2 做帧级、V-JEPA-2.1 做片段级的对抗头 [VP §3.3–3.4、§4.1、图3]。在 GenRender-300、2560×1440、五个上游生成器上，它相对“原生 VAE 解码 + FlashVSR Plus Turbo”使四个感知指标全部提升，MUSIQ 提高 **1.9–3.4** 分；完整 latent→RGB 后端时间 12.11–12.42 s 对 24.99–25.61 s，即 **2.06–2.09×** 加速，峰值显存降 **8.1–11.2%**（27.04–31.03 GiB 对 30.44–33.76 GiB），单张 H800 测 200 帧 2K 视频 [VP 表1、§4.2]。相对更重的 SeedVR2-3B cascade 为约 20.2–20.9× 加速且质量有竞争力 [VP §4.2]。

**关键限定**：论文没有报告参数量、训练 GPU 数量/总小时；200 帧/12.1–12.4 s 折算约 16–16.5 帧/s，是 H800 上 2K 后端的**总时间**，不是 3060 上的实时 30 fps；显存约 27 GiB 也远超 12 GB。它的一步是“流匹配先验 + 对抗后训练”的一步渲染，不是少步扩散采样的通用证明；输入仍是“最终去噪 latent”，不利用未完成去噪的中途 latent（这一点与 PiD 不同）[VP §3.1、摘要]。但其**有界状态流式 + 混合 Transformer/卷积 + 多 latent 接口**的设计，是 DriveRender 若做像素解码头时最该参考的系统骨架，而非其规模。

### 2.6 横向对照（统一说明：跨论文数字不可直接当同一硬件排名）

| 工作（版本/日期） | 分辨率、任务 | 骨干 | 参数量 | NFE/步数 | 质量结果 | 硬件→延迟或吞吐 | 训练规模（原文所报） |
|---|---|---|---|---|---|---|---|
| **PixelDiT** v2 2026-04 | 256²/512² ImageNet；512²/1024² T2I | patch-DiT + PiT + 逐像素 AdaLN/压缩 | 797M（XL）；1.311B（T2I） | 100（ImageNet）/25（T2I）；无蒸馏 | FID 1.61/1.81；GenEval 0.78/0.74、DPG 83.7/83.5 | 单 A100 fp16、25 步：1.07/s@512²、0.33/s@1024² [PD 表4] | XL 1.6M iter×256；T2I 400K×1024 + 100K×768；GPU 小时未报 |
| **PixelFlow** v1 2025-04 | 256² ImageNet；512² T2I | 同权重像素级联 flow，DiT-XL/4 | 677M；T2I 0.9B | 4 阶段×30 步，CFG 翻倍≈240 NFE（DiP 表1统一口径） | FID 1.98；GenEval 0.60（改写 0.64†）、DPG 77.93 | 单 A100：0.05/sample/s@512² [PD 表4]；256² 7.50 s [DiP 表1，硬件均未具名于 PF] | 320 epoch 级（[PD 表1]口径）；GPU 数/小时未报 |
| **pMF** v3 2026-05 | 256²/512² ImageNet 类条件 | iMF 风格大 patch DiT，$x_\theta$ + MeanFlow JVP | 956M（H/16）；959M（H/32） | **1**；从零训练、无蒸馏 | FID 2.22 / 2.48；GFLOPs 271 / 272 | JAX/TPU；延迟/TPU 数未报 | H：360 epoch、batch 1024、Muon；TPU 小时未报 |
| **DiP** v3 2026-03（CVPR 2026） | 256² ImageNet；512²（2.31，p=32） | DDT/DiT-16 + 4 下/4 上局部卷积 U-Net 头 | 631M | 100×2（或 75×2）；CFG 另计 | FID 1.79@600ep；1.98@320；2.16@160 | 256² 0.92 s（100 步）/0.70 s（75 步）；型号未具名 | 160ep 版 92×8 GPU·h；最佳 600ep 小时数未单列 |
| **PiD** v1 2026-05 | latent 512²→2048²（也做 4K）；条件解码+4×/8× 放大 | PixelDiT-T2I 先验 + ControlNet 适配器 + DMD2 学生 | 1.3B 先验；适配器另计 | **4**（基础 LDM 提前在 24/28 等） | FLUX.1 NIQE 3.50 对最佳基线 4.04；多项 IQA 领先 | RTX 5090 编译：979.3 ms、13.0 GB@2048²；GB200 208.8 ms；H100 446.0 ms [表3] | 2.6M 图；128×H100·约1天 + 64×H100·约半天 + 128×H100·约2h |
| **Video-PiD** v1 2026-12 | 上游 latent→2560×1440 视频 | Visual DiT（3D RoPE）+ 因果卷积 U-Net；多 latent 接口 | 未报告 | **每个 chunk 1 次前向**；一步对抗后训练 | 五生成器 MUSIQ +1.9–3.4；四指标全胜 VAE+FlashVSR+Turbo | 单 H800：200 帧 2K 后端 12.11–12.42 s，峰值 27.04–31.03 GiB | 约 20.7M 图像候选、11.2M 视频记录、156,556 生成对；GPU 数/小时未报 |

（这张表只对齐论文公开量；“未报告”不填猜测。PixelFlow 的延迟来自 DiP 的复测口径，吞吐来自 PixelDiT 的复测口径，硬件均不是统一实验。†为提示词改写结果。）

从表中能抽出四条规律。第一，**纯像素生成仍在用规模换质量**：PixelDiT 的 FID 1.61 不是 3060 能复制的小模型故事；一步 pMF 也仍有 956M。第二，**效率突破来自分工而非端到端大小**：PixelDiT 的双级、DiP 的局部头、PixelFlow 的级联、PiD/Video-PiD 的生成式解码，都在“全局用粗、细节用细/小”。第三，**像素模型的收益主要体现在末端高频与生成式锐度**；整体语义和布局仍可交给 latent/Transformer。第四，**真正贴近实时的是 Video-PiD 的流式渲染而非整帧扩散**：它主打的是一步、有界状态、GPU 毫秒预算，不是把 25–100 步像素采样搬到 3060。

---

## 3. NVIDIA DLSS 的官方事实核查：灵感从哪来、哪里不能类比

### 3.1 DLSS 4 与 4.5：Transformer、光线重建、帧生成是三件事

NVIDIA 官方把 DLSS 定义为“由 GeForce RTX Tensor Cores 驱动的神经渲染技术套件”，目标包括提帧率、降延迟、提高画质 [DLSS4]。DLSS 4（2025-01-06）首发 **Multi Frame Generation（MFG）** 与用于 **DLSS Ray Reconstruction、DLSS Super Resolution、DLAA 的 Transformer 模型**；官方称这是图形行业首个实时 Transformer 应用，参数约为原 CNN 的两倍，利用自注意力跨整帧及多帧评估每个像素的重要性，改善时序稳定性、减少鬼影、提高运动细节 [DLSS4]。**“用了 Transformer”是骨干事实，不等于“用了扩散”。**

- **Super Resolution**：从低分辨率输入输出高分辨率帧，融合多个低分辨率历史样本、运动数据与历史反馈。Streamline 指南列出的必需资源是深度、运动矢量、渲染分辨率输入色和最终输出色；曝光可由外部纹理提供或自动曝光；jitter 偏移在常量中按像素空间传入，投影矩阵不应包含 jitter；另有运动矢量缩放规则 [DLSS-tech；SL-SR L225、L641–645]。因此“Motion vectors + depth + color + jitter + exposure + history”都有官方依据；**albedo/normals 不是该指南列出的 SR 必需输入**，把它们混写成 SR 的日常输入会失准。
- **Ray Reconstruction**：用 AI 网络替换人工调节的去噪器，在稀疏采样光线之间生成质量更高的像素，提高光照精度、运动清晰度和时序稳定性；DLAA 则复用 SR 技术在原生分辨率做抗锯齿 [DLSS-tech]。RR 的 Streamline 指南列出的输入包括 diffuse albedo、specular albedo、法线、粗糙度、噪声输入色、运动矢量、深度，以及可选/替代的镜面运动矢量或镜面命中距离等 [SL-RR §4.1]。所以“albedo/normals/roughness 作为几何与材质引导”的表述对 **RR** 是成立的，对 DLSS 5 则另有官方措辞。
- **Frame Generation / MFG**：在既有渲染帧之间生成额外帧。DLSS 4 发布稿说 MFG 在 RTX 50 系列与第五代 Tensor Cores 上、每个传统渲染帧最多生成 **3 个额外帧**，与整套 DLSS 合用最高可把帧率提高 8×（Cyberpunk 2077 例）；新帧生成模型比上代快 40%、少用 30% VRAM，并且每个渲染帧只运行一次即可生成多帧；它用运动矢量和深度等游戏数据，DLSS 3 时代还用光学流 [DLSS4]。**版本注意**：当前 DLSS 技术页在 DLSS 4.5 语境写“每渲染帧最多生成 5 帧”，这不是与首发稿同一版本的表述，引用时必须带版本 [DLSS-tech]。兼容性表明确：Frame Generation 支持 RTX 40/50，MFG 与 Dynamic MFG 只支持 RTX 50；Super Resolution、Ray Reconstruction、DLAA 支持 RTX 20/30/40/50 [DLSS-tech]。**RTX 3060 12 GB 是 RTX 30 系，能谈 SR/RR，不能谈 MFG 或 DLSS 5 的硬件加速。**

### 3.2 DLSS 5：官方确认什么，又没有确认什么

DLSS 5 于 **2026-03-16** 发布，主打 **3D-Guided Neural Rendering（3D 引导神经渲染）**；**2026-09-01** 官方宣布随 NBA 2K27 上线，支持全部 GeForce RTX 50 系桌面与笔记本 GPU（以及 GeForce NOW Ultimate 的云端 RTX 5080 实例）[DLSS5-A；DLSS5-B]。官方给出的技术与边界如下：

1. **定位是最终渲染阶段，不是替代引擎**：以游戏引擎渲染出的帧（含作者设计的几何、纹理、光照缓冲）为“不可动摇的基础”，在原有渲染之上添加光照与材质细节，和光栅化、光线追踪、路径追踪协作；可独立于 SR/MFG/RR 开关，也可与它们联用 [DLSS5-B；DLSS5-dev]。它提升的是亮度/材质响应，如皮肤次表面散射、毛发/植被透光、接触阴影与环境遮蔽；不是给游戏生成额外中间帧，也不是单纯提高分辨率 [DLSS5-B]。
2. **输入**：官方反复写的是“每帧的颜色与运动矢量”（color and motion vectors）。NBA 2K27 详解进一步说模型通过训练识别引擎数据，如颜色、表面反照率（surface albedo）、细致光照与表面法线；分析单帧中的物体、材质、空间关系和光源 [DLSS5-A；DLSS5-B]。这里的 albedo/normals 是**训练目标中帮助识别引擎语义的数据**，并不等于运行时像 RR 那样把 albedo/normal 纹理作为列出的输入缓冲；也不能反过来说它直接用 DLSS 5 的 mask 控制几何。开发端另有结构强度、色调强度、语义 AI 遮罩与引擎资产组遮罩，让美术决定“哪里可改、改多少” [DLSS5-B]。
3. **时序**：官方称 DLSS 5 是严格**一帧进、一帧出**的帧级模型，利用引擎运动矢量保证确定性、时间稳定，避免多帧 chunk 视频模型的漂移/闪烁；原文强调 deterministic（相同输入得到一致输出）和“根植于引擎帧”，并非从文字提示随机生成 [DLSS5-B；DLSS5-dev]。训练时进行端到端学习场景语义；推理在单张 RTX 50 上本地跑、最高 4K [DLSS5-A]。
4. **硬件进展**：2026-03 公布时曾说从双 RTX 5090 起步；2026-09 上线稿称六个月内性能提升 5×，已能在单张 RTX 50 上跑，支持全部 RTX 50 GPU [DLSS5-B]。但官方兼容表仍把 DLSS 5 列为仅 RTX 50 系 [DLSS-tech]，不能外推到 RTX 3060 或其他 RTX。官方没有公开模型参数量、训练数据规模、网络层数、损失函数或权重。

**DLSS 5 是扩散模型吗？** 官方材料没有用 diffusion、score matching、flow matching 或 denoising steps 指称它；相反，NBA 2K27 详解明确把“标准扩散模型”当作反例——同一文本提示给十次会得到十个不同结果，认为其随机性不适合游戏，而 DLSS 5 强调确定性、单帧进出、紧凑专用网络 [DLSS5-B]。因此**按官方公开口径，DLSS 5 不应被描述为“迭代去噪扩散模型”；它是有生成能力的实时神经渲染器，和图像扩散共享学习像素/光照统计这一宽泛思想，不能据此说它是 diffusion，也不能在不知道内部结构时绝对断言“绝无任何扩散派生组件”。** 同样，DLSS 4 的 Transformer 是 SR/RR 的骨干事实，不可写成“DLSS 是 Transformer 扩散”。任何把 DLSS 5 说成扩散、或用其营销帧率证明像素扩散可实时，都是超出官方证据的推断。

### 3.3 “神经着色/神经材质”不是 DLSS 5 的同义词

NVIDIA 的 **RTX Neural Shaders / 神经着色**指把小型可训练网络放进着色器/图形管线，运行在 Tensor Cores 等 AI 硬件上，用于神经纹理压缩、神经材质、神经辐射缓存、近似光照等；神经材质是把复杂多层材质的原始着色器代码/纹理蒸馏为紧凑网络，以便实时运行 [NS；RTXKit]。**它与 DLSS 5 都属于神经渲染大伞，但作用层级不同**：神经着色是游戏资产/着色器级的小网络（材质、纹理、光照近似），DLSS 5 是输出端的单帧图像神经渲染阶段；官方从未把二者说成同一模型，也没有说 DLSS 5 内部运行神经材质网络。写报告时应将“神经材质/神经着色”“DLSS 5 的 3D 引导神经渲染”“DLSS SR/RR/帧生成”分成四个条目，不要互相代称。

> **【盒内洞察｜DLSS 类比是启发，不是技术等价】**
>
> 可借用的是**方法论**：用几何/运动缓冲约束像素预测；用历史帧与运动矢量保时序；把最贵的高频合成放在末端但限制在需要的位置；保留基础渲染的结构与美术控制；用确定性/时间一致性的工程门槛验收。不能借用的是**结论**：DLSS 5 是 RTX 50 专属的专用单帧网络，内部结构未公开；官方没有把它描述为扩散，并明确对比了标准扩散的随机性；它拥有真实游戏引擎提供的深度、运动、光照/材质等稳定缓冲与数十年图形工程配套。DriveRender 没有游戏引擎法线/albedo G-buffer，只有带误差的投影几何、深度/跟踪/相机射线和生成 latent；RTX 3060 也不支持 DLSS 5。把“DLSS 好”当作“整帧像素扩散在 3060 可行”的证据，是错误类比。

---

## 4. 回到 DriveRender：token 账、边界与可落地的混合路线

### 4.1 先把账算清：小图、原生长宽、VAE token 不是一回事

据官方代码说明，本机 480×832 经 Wan VAE 得到 60×104 的 latent 网格、16 通道、时间压缩 4；生成器再把 2×2×1 邻域投影成 30×52=**1,560 个 DiT token/潜帧**，每 token 对应原图 16×16 区域；320×192 对应潜网格 40×24，生成器 token 20×12=**240/潜帧**。五潜帧的生成器序列分别为 **7,800** 与 **1,200** token [DR-Code L63–65、L314、L329；题目给定尺寸]。注意流式 VAE 首窗把 5 个潜帧解成 $4L-3=17$ 个 RGB 帧，因此“5 潜帧”不等于“5 张独立 RGB 图”；下文像素账单按每个 RGB 帧列，避免低估 4× 时间展开 [DR-Code L65、L329]。

| 计量对象（每 RGB/潜帧，除注明外） | 320×192 | 480×832 | 倍增/说明 |
|---|---:|---:|---|
| 原图 RGB 标量 | 184,320 | 1,198,080 | 6.5× |
| Wan VAE 网格标量（16×H/8×W/8） | 15,360 | 99,840 | 6.5×；相对 RGB 仅空间就压 12×，再算时间 4×约 48× |
| 现生成器 DiT token/潜帧 | 240 | 1,560 | 6.5×；5 潜帧为 1,200 / 7,800 |
| PixelDiT **patch 流** token/RGB 帧（p=16） | 240 | 1,560 | 与生成器 DiT token 数同构，但每 token 的输入是 16×16×3=768 个原始 RGB 值 |
| PixelDiT **逐像素 PiT** 位置/RGB 帧 | 61,440 | 399,360 | 每个位置有 $D_{\rm pix}=16$ 维隐藏；单帧隐藏标量 0.98M / 6.39M |
| PixelFlow patch 流 token/RGB 帧（p=4） | 3,840 | 24,960 | 16× 于 240/1,560；自注意力对数是其 256× |
| PixelDiT 逐像素 AdaLN 值/帧/单个 PiT 层（T2I 配置） | 5.90M | **38.34M** | 每 patch $p^2\cdot6D_{\rm pix}=256\times96=24,576$ 个调制值，再乘 patch 数 [PD 式(7)、表8] |

上表的“逐像素 AdaLN 值”不是参数数量，而是每个块在单帧上产生的调制标量数（$240\times24576=5,898,240$；$1560\times24576=38,338,560$）；它揭示为什么 PixelDiT 即便压缩了注意力，仍需对 $HW$ 个像素做投影、调制、门控与 MLP。`Dpix=16` 也不等于每像素只算一个数：线性层、AdaLN 的六组系数、压缩/展开和残差都在放大隐藏状态。这再加上 $M$ 层循环，是其“像素质流”的真实来源，不应只看 1,560 的序列长度。

把首窗时间展开一起看会更直观：17 个 RGB 帧若每帧用 p=16 的 patch 流，是 17×240=4,080（小图）与 17×1,560=26,520（原生）token；PixelFlow 的 p=4 将是 65,280 与 **424,320** token。后一个数字已接近把整段视频当作一张大图做全局注意力的规模，任何“全帧、全时域、多步”的方案都必须先回答这组数 [本报告按 DR-Code 首窗 4L−3=17 与 patch 数计算，非论文实测]。

### 4.2 算力与显存：为什么全像素扩散在单张 3060 上不可能是第一招

PixelDiT-XL 表16 给的是 1024²/16 为 7,147.17 GFLOPs、256²/16 为 311.19。若仅按像素面积作一阶外推（并假设 1024² 数可作上界参照，**不是 480×832 或 T2I 版实测**）：

- 480×832：399,360/1,048,576=0.381，得约 **2.72 TFLOPs/前向**；320×192 约 **0.42 TFLOPs**，相差 6.5×。按 T2I 的 25 步、CFG 两条分支粗算，分别约 136 TFLOPs 与 21 TFLOPs/样本，这是纯网络前向，不含显存搬运、注意力实现低效与 VAE 解码。
- 1.3B 的全参数 AdamW 混合精度训练状态本身就超过 12 GB：bf16 权重约 2.6 GB，再叠加 fp32 主权重、梯度、一阶/二阶动量，通常 >20 GB，尚未计激活、KV 缓存或 480×832 的像素激活；797M XL 也约 12.75 GB 只算 16 B/参数，同样放不进 12 GB [本报告按 1.3B/797M×16 B 粗算，非论文测量]。这还没有计 100 步采样的时间。因此单张 3060 **可以**微调百万级适配器/卷积细化器（冻结主干，优化器只覆盖新增参数），**不可以**做 PixelDiT 规模的全参数训练；推理方面，PixelDiT 并未报告 480×832 或 3060 的显存，不能拍脑袋给“能/不能”，但其 A100 25 步 0.33 样本/s 的 1024² 吞吐、以及 PiD 在 5090 2048² 编译后 13.0 GB 的占用，足以要求先做实测而不是先承诺实时 [PD 表4；PiD 表3]。

与此相对，DiP 的局部头只增约 2M 参数，但它 160 epoch 版所报的 736 GPU·h 也不是个人单卡周末实验，不能直接照搬；可迁移的是“小局部头而非大主干”的容量设计，先以 1–8M 参数、子集数据做小规模验证。PiD 的 128×H100 天、Video-PiD 的 27 GiB 峰值，则是明确超出本机预算的门槛 [DiP 表2；PiD §4.2；VP 表1]。这也是本报告建议把“像素扩散”拆成**小型像素细化/解码器**与**完整像素生成器**两条路线的原因。

### 4.3 像素空间到底可能在哪些地方赢？

**有直接证据的部分**：

- **小字/背景高频保真**：PixelDiT 图1(b) 的编辑小字对比与表14 的背景 MSE/SSIM 是最强证据；它说明在“必须保留未编辑背景”的目标下，无 VAE 的像素去噪比经压缩 latent 的模型更占优 [PD 图1、表14]。对 DriveRender，这对应原分辨率下路牌/车身标识/远处文字及生成前后不应漂移的背景。
- **细纹理与局部边缘**：PixelDiT 在 ImageNet 256/512 的 gFID 1.61/1.81，优于同场像素基线；DiP 用局部卷积头在 160 epoch 把 FID 从 5.28 拉到 2.16，并报告特征空间中类内更紧；PixelFlow 的定性图展示毛发/纹理；pMF 加感知损失把 FID 从 9.56 拉低至 3.53（消融设置）[PD 表1–2、§4.5；DiP 表2、§4.3；PF 图5–6；pMF 图3]。这些支持“局部归纳偏置 + 逐像素监督有利于细结构”，但都是自然图生成指标或示例，不是对我们车体掩码的度量。
- **反射/高光**：物理上细亮的镜面线、环境反射的高频纹理属于 VAE 下采样最容易抹平的一类；像素分支没有 VAE 瓶颈，且可直接输出 RGB 边缘，所以在**渲染质量**上值得优先试验。但反射是视角相关、跨帧可能不服从漫反射 warp；像素模型没有几何感知本身不会自动解决反射的 3D 一致性，甚至可能生成更锐但不随相机变化的“贴图式高光”。它需要相机/射线或参考条件，不能仅靠像素 GAN 风格对抗压出来。

**不能直接外推的部分**：PixelDiT/PiD 的数字来自自然图像生成或编辑；没有 DriveRender 的像素级对齐 GT、车辆实例边缘、雨雾/夜间/遮挡评测，也没有“更锐即更正确”的判据。生成式像素解码在小字上更低的 LPIPS 可能伴随 PSNR/SSIM 不升（PiD 表2 的教师/学生小字例子），即它会把模糊笔画补成“像字”的笔画，而不是恢复原字。对交通场景，这会带来标识/车牌/信号误读风险。**本报告建议把“文字/标识区域”列为保真优先于生成锐度的区域：在这些位置优先用真实高清参考或几何约束，而不是让生成式像素先验自由发挥。**

### 4.4 建议的混合架构：冻结 latent 主干，把像素预算花在刀刃上

**总体原则**：保留 DriveRender 已训练好的 latent 生成器、几何条件和两步/一步能力；不把 480×832 整帧取代为像素扩散。像素空间工作分为 A（确定性细化，先做）、B（条件一步生成解码，后做）、C（全像素扩散，研究）。这样既继承 latent 的全局布局/语义与少步性，又只在高频最值钱的地方付像素计算。

**A. 首选：几何引导的 ROI 残差像素细化器（不是扩散）**

```
z_t (latent 16ch) ---> 冻结 Wan VAE decoder ---> x_vae (480x832 RGB)
   |                                                   |
   +--> 上采样/卷积特征 ---> [ 小型残差 U-Net R_phi ] <--- 几何/渲染条件 g:
                                              投影深度、可见性/遮挡、车体/道路实例 mask、
                                              相机射线、参考帧 warp、置信度/时序误差
x_hat = x_vae + m_roi * ΔRGB,   ΔRGB = R_phi(x_vae, z_t, g, warp(history))
```

- **参数与放置**：冻结生成器与 VAE，只在 RGB 解码后接 3–8 层、3 尺度、宽度 32–96 的 gated conv U-Net（约 1–8M 可训练参数，最终层零初始化，初始等价于恒等映射），以 FiLM/门控注入 mask、深度、相机射线和时序特征；输出残差而非重建整图，训练更稳、天然保底。DiP 的局部 U-Net/逐像素监督、PixelDiT 的像素级高频路径都说明局部卷积归纳偏置有效 [DiP §3.4、§4.3；PD §3.2]。
- **为什么先不做扩散**：若目标只是消除 VAE 解码的过平滑、拼接线、轻微 8× 网格/彩边与投影错位，监督式 L1/SSIM/LPIPS 残差学习已能直接给出答案，NFE=1、无需噪声调度、无随机性和幻觉；它也能在 3060 上以分块激活/梯度检查点训练。扩散或 flow 的随机性只有在“同一 z 下存在多种合理高频细节”且需要生成式补全时才必要。先把确定性的基线打出来，才知道生成项是否真正增益。
- **训练目标（建议）**：
  $$\mathcal L_A=\lambda_{\rm rec}\mathcal L_{\rm Charb}(\hat x,x^*)+\lambda_{\rm ssim}(1-\mathrm{SSIM})+\lambda_{\rm lpips}\mathrm{LPIPS}(\hat x,x^*)+\lambda_{\rm temp}\sum_{\rm occ}w_{t\to t-1}\|\mathrm{warp}(\hat x_t,F)-\hat x_{t-1}\|_1+\lambda_{\rm edge}\mathcal L_{\rm edge/mask}+\lambda_{\rm ref}\mathcal L_{\rm ref}.$$
  其中 $x^*$ 为真实高质量序列或更强离线教师；warp 用前向运动/光流与遮挡权重，**反射/去遮挡不匹配处置零**；`edge/mask` 重点加权车体轮廓带、路沿、交通标识等；参考一致性只监督由参考帧覆盖的区域。训练时先冻结所有大模型，仅用少量新增参数；先跑 320×192 基线，再在 480×832 原生数据上验证是否值得。禁止把不可见的车牌/文字用生成损失“编出来”：这些区域若没有真值/参考，应使用不可辨识性/保守损失或降低置信度。
- **验收**：除整图 PSNR/SSIM/LPIPS 外，必须按区域报告车体轮廓带（边界 F1 / chamfer / 梯度误差）、小字区域（OCR 字符正确率而非仅 LPIPS）、反射高光带、时序 warp error/flicker；同时量 3060 单帧端到端毫秒、峰值 VRAM、首帧/续窗。若误差归因显示增益是 0 或主要来自投影/跟踪错位（像素头无法修复），就应停止而非扩大模型。**小字、车牌等高危语义维持原有可解释/可校验路径，不用生成式像素锐度替代事实。**

**B. 若 A 达标但“缺失高频”仍明显：条件一步像素解码头（PiD/Video-PiD 思想的小型化）**

- 在 A 的同一位置让 $R_\phi$ 从确定性残差升级为**条件 one-step flow**：输入加噪目标像素 $x_t$、时间 $t$、latent 条件 $z_t$（可带 $\sigma$ 噪声，采用 sigma-aware gate），预测速度 $v$ 或干净残差；推理从噪声一步得到 $\hat x_0$。若基础 LDM 能提前停 3–5 步（PiD 的观察），可让该头直接消费中途 latent 并接替末尾细解；但它必须先在低分辨率或**离线**证明像素保真不降，再讨论集成 [PiD §3.2–3.4、§4.6]。
- 训练先做**从真实高质量图构造条件**的 perturbation-conditioned 课程（降质、裁剪、VAE 瓶颈、不同噪声级别），再加生成式损失 $\mathcal L_{\rm flow}=\|v_\theta(x_t,t,z,g)-(\epsilon-x_0)\|^2$ 与感知/对抗项。Video-PiD 的五阶段（单帧空间→时序→多分辨率→causal→一步）表明时间项要逐步加，不能一开始全分辨率端到端；但它是从零训练大模型，我们只借课程结构，不复制规模 [VP §3.3]。只有一步头在 480×832 上过时延与安全门槛，才考虑 DMD2/一致性蒸馏；不要在 3060 上直接做 128×H100 的 DMD2。
- 这一步的价值主要在**高度不确定的反射/材质高光/被遮挡细节**；对需要忠实复现的结构/文字仍用 A 的监督约束或保留原解码。可选“硬门控”：生成速度只允许在 ROI 置信度低且非文字/非交通标志区生效，其他区回退到 A/VAE 输出。先量化生成方差和内容漂移，再决定是否启用。

**C. 整帧像素扩散：仅作为离线研究对照**

若论文目标是比较架构而非交付 DriveRender，可训练一个 `320×192` 小尺寸 PixelDiT/DiP 型模型作为上限探针（完整训练也要大显存卡与长算力，单 3060 做完整对照不现实；至少先承认 12GB 放不下全参数训练状态）。它应被明确定位为“研究对照/质量上限/教师”，而不是本机实时管线。在 480×832 原生全帧、多步像素扩散达到可接受画质和时延前，不把它接入产品路径。用它的失败模式（如手/复杂结构失败、loss spike、跨 patch 接缝）反过来指导 A/B 的 ROI 设计与数据采集 [PD §I、附录 G]。

### 4.5 与仅做端到端少步 latent 的对照实验设计

要让“像素空间是否值得”可证伪，建议同数据、同真实高质量 GT、同条件做四组：①现 latent 生成器 + Wan VAE 解码；②latent 生成器 + 更轻/更好的 decoder（甚至现有 LightVAE 基线）；③①+ROI 残差微型细化器（A）；④③再加条件一步像素头（B，仅在离线或小图先测）。对 320×192 与 480×832 分别测，并报告总时间/VRAM，不只报 FID；加入“仅 VAE 重建上界”以分离编码损失与生成误差。判据应先写死：如果③相对①在车体轮廓带/文字区无显著提升，或时延增量超过预算/帧率不可接受，就停止加码。这个顺序比先训练一个像素扩散大模型更能回答 DriveRender 的问题，也符合表2.6 中 DiP“小局部头胜过大主干”的成本教训。

---

## 5. 结论：把“像素扩散”当作工具，不是信仰

2025–2026 的进展确实推翻了“像素空间只能做低质量玩具”的旧判断：PixelFlow 用端到端多尺度 flow 达到 1.98 FID，PixelDiT 用双级 DiT + 逐像素 AdaLN/压缩把 256²/512² 拉到 1.61/1.81，pMF 用一步、从零、无 latent 达到 2.22，DiP 用 0.3% 参数的局部头拿到 1.79，PiD/Video-PiD 则把像素扩散改造成 latent 之后的生成式解码/流式渲染阶段 [PF 表4；PD 表1–2；pMF 表5–7；DiP 表1；PiD 摘要；VP 摘要]。但它们的共同点不是“把整帧 RGB 都交给扩散就完了”，而是**分工**：全局、语义、长期一致性在粗尺度/latent 上解决；高频只在末端、在像素空间、以受约束的局部计算解决；速度用少步蒸馏、提前退出、流式有界状态和确定性工程换。

对 DriveRender，最重要的不是复刻 1.3B 的 PixelDiT，而是三件事：第一，承认 480×832 比 320×192 多 6.5×像素，p=4 全像素流与逐像素 AdaLN 的账单会把“看起来小”的图放大成真正的 token 洪流；第二，利用已有 latent 与投影几何，不推倒重来，用小型 ROI 残差/条件解码头去争细边、小字、反射的感知质量，同时把安全语义与无参考幻觉风险隔离；第三，借用 DLSS 的**条件引导、运动/深度/历史约束、单帧确定性、分层控制**，但不宣称“DLSS 就是扩散”或“DLSS 5 证明 3060 可跑整帧像素扩散”。DLSS 是启发，不是技术等价；PixelDiT 是存在证明，不是部署配方。

---

## 来源与指针

- **[PD]** Y. Yu, W. Xiong, W. Nie, Y. Sheng, S. Liu, J. Luo. *PixelDiT: Pixel Diffusion Transformers for Image Generation*. NVIDIA / University of Rochester. arXiv:2511.20645v2，2026-04-16。本地 [PDF](<../../../papers/training-special/pixeldit-2511.20645.pdf>)；要点：§2–4、表1–18、附录 G/I。
- **[PF]** S. Chen, C. Ge, S. Zhang, P. Sun, P. Luo. *PixelFlow: Pixel-Space Generative Models with Flow*. HKU / Adobe. arXiv:2504.07963v1，2025-04-10；代码 <https://github.com/ShoufaChen/PixelFlow>。本地 [PDF](<../../../papers/training-special/pixelflow-2504.07963.pdf>)；§3–4、表1–5、Limitations。
- **[pMF]** Y. Lu et al. *One-step Latent-free Image Generation with Pixel Mean Flows*. MIT / CMU. arXiv:2601.22158v3，2026-05-09；代码 <https://github.com/Lyy-iiis/pMF>。本地 [PDF](<../../../papers/training-special/pixelmeanflows-2601.22158.pdf>)；§3–6、表2–8、图3。
- **[DiP]** Z. Chen et al. *DiP: Taming Diffusion Models in Pixel Space*. Nanjing University / Tencent Youtu / NUS. arXiv:2511.18822v3，2026-03-26（CVPR 2026）；代码 <https://github.com/NJU-PCALab/DiP>。本地 [PDF](<../../../papers/training-special/dip-2511.18822.pdf>)；§3–4、表1–4、附录 C。
- **[PiD]** Y. Lu, Q. Wu, J. Z. Wu, Z. Wang, H. Ling, S. Fidler, X. Ren. *PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion*. NVIDIA. arXiv:2605.23902v1，2026-05-22；项目页 <https://research.nvidia.com/labs/sil/projects/pid/>。本地 [PDF](<../../../papers/training-special/pid-2605.23902.pdf>)；§3–4、表1–4、图8–9。
- **[VP]** X. Wang et al. *Video-PiD: One-Step High Resolution Streaming Pixel Diffusion Renderer for Video World Models*. USTC / Alibaba / SJTU / Zhejiang University. arXiv:2612.01206v1，2026-12-01。本地 [PDF](<../../../papers/training-special/videopid-2612.01206.pdf>)；§3–4、表1–4、图3。
- **[DLSS5-A]** NVIDIA GeForce News, Henry Lin, “NVIDIA DLSS 5 Delivers AI-Powered Breakthrough In Visual Fidelity For Games,” 2026-03-16. <https://www.nvidia.com/en-us/geforce/news/dlss5-breakthrough-in-visual-fidelity-for-games/>。
- **[DLSS5-B]** NVIDIA GeForce News, Henry Lin, “DLSS 5 Available Now: 3D-Guided Neural Rendering Debuts In NBA 2K27…,” 2026-09-01. <https://www.nvidia.com/en-us/geforce/news/dlss-5-3d-guided-neural-rendering/>。
- **[DLSS5-dev]** NVIDIA Technical Blog, “What’s New for Game Developers: DLSS 5 with 3D-Guided Neural Rendering…,” 2026-09-22. <https://developer.nvidia.com/blog/whats-new-for-game-developers-dlss-5-with-3d-guided-neural-rendering-nvidia-ace-updates-and-new-rtx-kit-capabilities/>。
- **[DLSS4]** NVIDIA GeForce News, H. Lin & A. Burnes, “NVIDIA DLSS 4 Introduces Multi Frame Generation & Enhancements For All DLSS Technologies,” 2025-01-06. <https://www.nvidia.com/en-us/geforce/news/dlss4-multi-frame-generation-ai-innovations/>。
- **[DLSS-tech]** NVIDIA, “DLSS Technology,” 官方技术/兼容性页（检索于 2026-12-20，页面含 DLSS 4.5/5 说明）. <https://www.nvidia.com/en-us/geforce/technologies/dlss/>。
- **[SL-SR]** NVIDIA Streamline, *Programming Guide — DLSS*（官方 GitHub 文档；检索于 2026-12-20）. <https://github.com/NVIDIAGameWorks/Streamline/blob/main/docs/ProgrammingGuideDLSS.md>。
- **[SL-RR]** NVIDIA Streamline, *Programming Guide — DLSS-RR*（官方 GitHub 文档；检索于 2026-12-20）. <https://github.com/NVIDIAGameWorks/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md>。
- **[NS]** NVIDIA Technical Blog, “How to Get Started with Neural Shading for Your Game or Application,” 2025-11-13. <https://developer.nvidia.com/blog/how-to-get-started-with-neural-shading-for-your-game-or-application/>。
- **[RTXKit]** NVIDIA Technical Blog, “Get Started with Neural Rendering Using NVIDIA RTX Kit.” <https://developer.nvidia.com/blog/get-started-with-neural-rendering-using-nvidia-rtx-kit/>。
- **[DR-Code]** 本仓库 `docs/official/code-generator.md`：Wan VAE 网格、流式 4L−3 帧、生成器 1560/240 token 的代码核查（L63–65、L314、L329）。
- **[DR-realtime]** 本仓库 `docs/realtime.md` L69：本机 RTX 3060 12 GB 的 VAE 编解码/去噪分段计时（旧实验口径，非本报告新测）。

> 注：本地下载的论文 PDF 与抽出的读文（`docs/training-special/sources/pixelwise/`）仅用于本次调研；PDF 校验与元数据见 `pixelwise.json`。所有网页与论文皆为外部资料；本报告中的“建议/推断/粗算”已显式标注。 
