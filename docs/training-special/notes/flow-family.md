# 流映射家族精读：MeanFlow → iMF → AnyFlow → AnyFlow 2.0

**写作日期**：2026-12-20。**范围**：本机四份 PDF（三份既有 + 本次新增 iMF）全文；DriveRender 官方论文、本地 Q/S 实跑记录；AnyFlow、MeanFlow、iMF 官方仓库的 README 与权重页公开元数据。**方法**：读 abstract / method / 算法框 / 训练设置 / 结果 / 消融 / limitations / 附录；公式以 PDF 页面渲染逐条核对，避免纯文本抽取的符号丢失；官方代码与权重只在 2026-12-20 用 GitHub raw README 与 Hugging Face URL 核验（仅 HEAD/GET，未下载权重），未调用任何云端模型 API。**所有页码为 PDF 物理页；公式编号沿用原论文。**

**一句话结论（分析）**：这四篇属于同一个"把概率流 ODE 的转移算子显式学出来"的谱系，但真正能搬到 DriveRender 现有 1.3B 两步教师 + RTX 3060 12GB + 56 个训练窗上的，不是完整的 JVP/DMD 训练，而是三件事：(a) **S1 实际上是 flow-map 在单点 $(t=1,r=0)$ 的平均速度监督**，可用这个视角检查它的补全方向；(b) 用 V15 两步的中间状态 $z_{5/6}$ 做第二个固定区间的目标，可以低成本做"多区间 flow-map-lite"的 LoRA 消融；(c) **S2 的 on-policy 只做了历史分布刷新，尚未做任何 distribution matching**，应先补齐独立成片评估，再决定是否投入。完整 MeanFlow/iMF/AnyFlow/AnyFlow 2.0 训练在我们的硬件与数据上不可复现，且其 FID/VBench 证据不能直接映射到驾驶感知。

---

## 0. 来源、元数据与证据约定

| 记号 | 标题 | 作者 / 机构 | arXiv 与日期 | 发表信息 | 页 | 本地 PDF |
| --- | --- | --- | --- | --- | ---: | --- |
| **MF** | Mean Flows for One-step Generative Modeling | Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He；CMU、MIT [MF p.1] | arXiv:2505.13447v1，2025-05-19 [MF p.1 脚注] | 本机 PDF 未标注会议；iMF p.13 参考文献 [12] 与 AF2 p.15 参考文献 [4] 记作 NeurIPS 2025 | 16 | `papers/training-special/meanflow-2505.13447.pdf` |
| **iMF** | Improved Mean Flows: On the Challenges of Fastforward Generative Models | Zhengyang Geng*, Yiyang Lu*, Zongze Wu, Eli Shechtman, J. Zico Kolter, Kaiming He；CMU、MIT、Adobe、THU [iMF p.1] | arXiv:2512.02012；v1 2025-12-01，v2 2026-05-09，本机为 v2 [arXiv abs] | CVPR 2026, pp. 30467–30476 [CVF 页面] | 13 | `papers/training-special/improved-meanflow-2512.02012.pdf`（本次新增） |
| **AF** | AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation | Yuchao Gu, Guian Fang, Yuxin Jiang, Weijia Mao, Song Han, Han Cai*, Mike Zheng Shou*；NVIDIA、Show Lab (NUS)、MIT [AF p.1] | arXiv:2605.13724v1，2026-05-13 [AF p.1 脚注] | 论文稿；官方 README 自称 ECCV 2026 Spotlight（仓库元数据，非论文正文） | 19 | `papers/training-special/anyflow-2605.13724.pdf` |
| **AF2** | AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression | Yuchao Gu† … Han Cai*（18 位作者，前六位同等贡献）；NVIDIA [AF2 p.1] | arXiv:2612.05524v1，2026-12-03 [AF2 p.1 脚注] | 论文稿 | 18 | `papers/training-special/anyflow2-2612.05524.pdf` |

**其他来源记号**：**DR** = `paper.pdf`（DriveRender 官方论文，辅助用 `docs/official/paper-reading.md`）；**QS** = `docs/training-special/Q-S-training-log.md`（本地 Q / S 实跑记录，2026-12-20）；**GH-AF** = <https://github.com/NVlabs/AnyFlow>（`README.md`、`AnyFlow1.0/README.md`、`AnyFlow2.0/README.md`）；**GH-MF** = <https://github.com/Gsunshine/meanflow>；**GH-iMF** = <https://github.com/Lyy-iiis/imeanflow>；**HF-AF** = <https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers> 等 4 个 AnyFlow 权重；**HF-AF2** = <https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections>；**HF-iMF** = <https://huggingface.co/Lyy0725/iMF>。

**证据约定**：正文中 `[MF p.4 Eq.6]` 一类标注是论文原文事实（作者实验/定义/主张）；标 **【分析】** 的段落是本报告基于这些事实对 DriveRender 的推断或建议，不是论文结论。`README` 元数据（发布时间、资源、链接）单独标为 B 级证据，不冒充论文正文。所有"官方声称"都保留为作者主张，不写成已独立验证的定论。

---

## 1. 谱系总览：四篇各自改了什么

| 方法 | 学的对象 | 输入依赖 | 训练目标核心 | 需要教师？ | 任意步？ | 规模与主要证据 |
| --- | --- | --- | --- | --- | --- | --- |
| MeanFlow [MF p.5 Eq.9–12] | 区间**平均速度** $u(z_t,r,t)$ | 单网络 $u_\theta(z_t,r,t)$，两时间条件 | MeanFlow identity 的 stop-grad 回归 | 否，从零训练 | 理论支持任意一步；主推 1-NFE | ImageNet 256；131M–676M；1-NFE FID 3.43 |
| iMF [iMF p.3–5 Eq.8–12] | 与 MF 同一个 $u$，但重新参数化为 **v-loss** | $u_\theta$ + 边界 $u_\theta(z,t,t)$ 或辅助 $v$-head；CFG 尺度 $\omega$ 变成条件 | 对瞬时速度 $e-x$ 的回归；目标不再含网络自己的 JVP | 否，从零训练 | 1-NFE；$\omega$ 可在推理时调 | ImageNet 256；89M–610M；1-NFE FID 1.72 |
| AnyFlow [AF p.5–10] | **flow map** $f_\theta(z_t,t,r)\to z_r$（等价于 $z_t-(t-r)u_\theta$） | 在 Wan2.1 DiT 加第二个时间 $r$；中心有限差分（两次额外前向） | Stage1：MeanFlow 式目标 + 多项后训练适配；Stage2：**flow-map backward simulation + DMD** | 是：Stage1 用 14B 合成数据；Stage2 冻结教师 + fake score | 是（作者称"首个基于 flow map 的 any-step 视频蒸馏"） | Wan2.1 1.3B/14B T2V 与 FAR 因果模型；4→32 NFE |
| AnyFlow 2.0 [AF2 p.5–9] | **连续曲率头** $v_\theta(q)$、$x_\theta(q)$，$q\in[r,t]$；同状态联合 VR + DM | 在 Wan/H3 等加 $K=128$ 个速度基与 $r$ 条件；在线 fake score | **DTR**：同一 on-policy 查询状态上 $\mathcal L_{\rm VR}+\lambda_{\rm DM}\mathcal L_{\rm DM}$；参数化 fake score + 局部重加噪 | 是：强预训练教师作 real score；在线 fake score | 主推 4-NFE；未系统研究 1–2 NFE | 5.6B–33B（FLUX、Wan 14B、H3 33B、SolarWM/Renderer）；16×GB200 |

**谱系读法（分析）**：MeanFlow 把"平均速度"从定义变成可训练恒等式；iMF 指出原目标的 target 依赖网络自身、且 guidance 被固定，于是改成标准回归并把 guidance 显式条件化；AnyFlow 把 MeanFlow 应用到预训练视频模型，用有限差分绕开 JVP 的 FSDP 问题，再用 on-policy DMD 修少步误差；AnyFlow 2.0 则反过来**放弃"区间平均速度"这一参数化**，改回在步内多个查询点上回归瞬时速度（曲率头），并用分布匹配直接修 student 状态的分布。因此这条线的终点（目前）并不是"更纯的 MeanFlow"，而是"把轨迹监督与分布监督对齐到同一 on-policy 状态"。

---

## 2. MeanFlow：平均速度、恒等式与 1-NFE 从零训练

### 2.1 设定与定义

Flow Matching 采用线性路径 $z_t=(1-t)x+t\epsilon$，条件速度 $v_t=\epsilon-x$，边际速度
$$v(z_t,t)\triangleq\mathbb E_{p_t(v_t\mid z_t)}[v_t]\quad\text{[MF p.3 Eq.1]},\qquad \frac{d}{dt}z_t=v(z_t,t)\quad\text{[MF p.3 Eq.2]} .$$
对 $1\ge t\ge r\ge0$，**平均速度**定义为沿从 $(z_t,t)$ 出发的真实 ODE 轨迹、从 $t$ 积到 $r$ 的位移除以区间长度：
$$u(z_t,r,t)\triangleq\frac{1}{t-r}\int_r^t v(z_\tau,\tau)\,d\tau\qquad\text{[MF p.3 Eq.3]} .$$
作者强调 $u$ 是 $v$ 的泛函/诱导场，不是单独的训练目标网络；它与位移的关系是 $(t-r)u(z_t,r,t)$；$r\to t$ 时 $u\to v$；且满足加法律 $(t-r)u(z_t,r,t)=(s-r)u(z_s,r,s)+(t-s)u(z_t,s,t)$ [MF p.3–4]。**这个加法律是真实场的性质，不是损失项**；作者称网络若学好恒等式，就会自然近似满足它 [MF p.4]。

### 2.2 MeanFlow Identity 与 JVP

对 $(t-r)u(z_t,r,t)=\int_r^t v(z_\tau,\tau)d\tau$ 关于 $t$ 求导（$r$ 视为独立于 $t$）得 [MF p.4 Eq.4–6]：
$$u(z_t,r,t)=v(z_t,t)-(t-r)\frac{d}{dt}u(z_t,r,t).\tag{MF-6}$$
全导数按链式法则展开：$z_t$ 的导数是 $v(z_t,t)$，$r$ 的导数为 0，$t$ 的导数为 1，于是 [MF p.4 Eq.7–8]
$$\frac{d}{dt}u(z_t,r,t)=v(z_t,t)\,\partial_z u(z_t,r,t)+\partial_t u(z_t,r,t).$$
作者指出这是 $u$ 的 Jacobian $[\partial_z u,\partial_r u,\partial_t u]$ 与切向量 $[v,0,1]$ 的 **Jacobian-vector product（JVP）**，可用 `torch.func.jvp` / `jax.jvp` 计算 [MF p.5]。

### 2.3 训练目标、stop-gradient 与算法

网络 $u_\theta(z_t,r,t)$ 最小化 [MF p.5 Eq.9–11]：
$$\mathcal L(\theta)=\mathbb E\big\|u_\theta(z_t,r,t)-\mathrm{sg}(u_{\rm tgt})\big\|_2^2,\qquad
u_{\rm tgt}=v_t-(t-r)\big(v_t\,\partial_z u_\theta+\partial_t u_\theta\big),\quad v_t=\epsilon-x .$$
这里把边际速度 $v(z_t,t)$ 换成条件速度 $v_t=\epsilon-x$；target 中的 $\partial u$ 用参数化 $\partial u_\theta$ 替代；`sg` 使 JVP 项在反传时视为常数，**因此只需一次额外的 backward，不做二阶优化** [MF p.5]。作者给出的算法就是：采样 $t,r$，加噪得 $z_t$，$v=\epsilon-x$，`u, dudt = jvp(fn,(z,r,t),(v,0,1))`，`u_tgt=v-(t-r)*dudt`，对 `u - stopgrad(u_tgt)` 取回归 [MF p.5 Alg.1]。**$r=t$ 时第二项为零，目标退化为标准 Flow Matching** [MF p.5]。JVP 开销：B/4 在 v4-8 TPU 上每 iter 从 0.045 s 到 0.052 s，约 **+16% wall-clock** [MF p.16 §B.4]；正文称 JAX 实现总训练时间开销 **<20%** [MF p.5]。

### 2.4 采样与 guidance

采样直接把积分换成平均速度外推 [MF p.5 Eq.12]：
$$z_r=z_t-(t-r)u_\theta(z_t,r,t),\qquad 1\text{-step: } z_0=z_1-u_\theta(z_1,0,1),\ z_1=\epsilon\sim p_{\rm prior}.$$
作者把 CFG 后的速度场当作一个新的 ground-truth 场 $v_{\rm cfg}(z_t,t|c)=\omega v(z_t,t|c)+(1-\omega)v(z_t,t)$，并学习它对应的平均速度 $u_{\rm cfg}$ [MF p.6 Eq.13–15]。目标写成 [MF p.6 Eq.17–19]
$$u_{\rm tgt}=\tilde v_t-(t-r)\big(\tilde v_t\partial_z u_\theta^{\rm cfg}+\partial_t u_\theta^{\rm cfg}\big),\qquad \tilde v_t=\omega v_t+(1-\omega)\,u_\theta^{\rm cfg}(z_t,t,t),$$
采样时直接用 $u_{\rm cfg}$ 一步出结果，不需要在推理时做两次 CFG 前向，保持 **1-NFE** [MF p.6]。附录进一步给出 $\kappa$ 混合类条件/无条件目标的改进 Eq.20–21：固定有效 $\omega'=2.0$ 时，$\kappa=0$ 的 FID 20.15、$\kappa=0.9$ 最优 18.63 [MF p.15 Table 5]。默认类别条件 dropout 10% [MF p.6]。

### 2.5 设计选择与消融（B/4，80 epoch，1-NFE FID）

- $r\ne t$ 的比例：0%（=FM）328.91；25% **61.06**；50% 63.14；100% 67.32 [MF p.8 Table 1a]。即 **75% 的 batch 仍在做普通 FM**。
- JVP 切向量：正确 $(v,0,1)$ 61.06；错误 $(v,0,0)$ 268.06、$(v,1,0)$ 329.22、$(v,1,1)$ 137.96 [MF p.8 Table 1b]。**JVP 必须是沿 ODE 切线的方向导数**。
- 时间条件：$(t,t-r)$ 61.06 最佳；$(t,r)$ 61.75；$(t,r,t-r)$ 63.98；只用 $t-r$ 63.13 [MF p.8 Table 1c]。
- $(r,t)$ 采样器：uniform 65.90；logit-normal $(-0.4,1.0)$ **61.06** 最佳 [MF p.8 Table 1d]；默认先独立采样再令 $t=\max,\ r=\min$ [MF p.7 §4.3]。
- 损失权重 $p$（$w=1/(\|\Delta\|_2^2+c)^p$）：$p=0$（纯 L2）79.75；$p=0.5$ 63.98；$p=1$ **61.06**；$p=1.5$ 66.57；$p=2$ 69.19 [MF p.8 Table 1e；MF p.7 §4.3]。
- CFG 有效尺度 $\omega$（80 epoch B/4）：1.0 61.06；1.5 33.33；2.0 20.15；3.0 15.53；5.0 20.75 [MF p.8 Table 1f]。

### 2.6 结果、规模与训练配置

- ImageNet 256×256，1-NFE：MeanFlow-B/2 131M 6.17；M/2 308M 5.01；L/2 459M 3.84；**XL/2 676M 3.43**（均 240 epoch；XL/2+ 1000 epoch）[MF p.9 Table 2；p.14 Table 4]。
- 2-NFE：MF-XL/2 2.93；**MF-XL/2+ 2.20** [MF p.9 Table 2]。CIFAR-10 1-NFE FID **2.92**（约 55M U-Net，800K iter）[MF p.9 Table 3；p.14]。
- 配置：VAE latent 32×32×4；DiT 主干；batch 256；Adam lr 1e-4 常数；(0.9, 0.95)；EMA 0.9999；默认 $(t,t-r)$ 条件、lognorm(-0.4, 1.0)、$r\ne t$ 25%、$p=1$；2026 年本机 PDF 未报告 GPU/TPU 数量，只在致谢中感谢 Google TPU Research Cloud，并在 v4-8 TPU 上测 JVP 开销 [MF p.10；p.14 Table 4；p.16 §B.4]。

### 2.7 作者主张 vs 本报告分析

**作者主张**：(i) 这是从零训练的自包含 one-step 框架，不需要预训练、蒸馏或 curriculum [MF p.1]；(ii) $u$ 有 ground-truth 场，最优解原则上不依赖具体网络 [MF p.2]；(iii) 平均速度建模"不需要在推理时显式逼近时间积分" [MF p.4]。**分析**：成本并未消失，而是转移到了训练期的两时间条件网络与 JVP（正确性要求高：错误切线使 FID 从 61 崩到 268）；而且默认 25% $r\ne t$ 说明 FM 锚点仍是训练稳定的核心。它没有视频结果，也没有教师/蒸馏设定，**不能当作"在已训好的两步模型上换个损失"来读**。

---

## 3. iMF：把 MeanFlow 改写成 v-loss，并把 guidance 变成条件

### 3.1 两个被识别的问题

(i) 原 MF 的目标 $u_{\rm tgt}$ 依赖网络自身的 JVP，不是标准回归 [iMF p.1；p.3 §4.1]；(ii) 原 MF 在训练前固定 CFG 尺度 $\omega$，推理时不能调；而最优 $\omega$ 随模型强度、训练时长、NFE 改变 [iMF p.5 §4.2, Fig.4]。对应两个改动：**v-loss 重参数化**与**flexible guidance**，外加为多条件设计的 **in-context conditioning**。

### 3.2 MeanFlow as v-loss（Eq.8–12）

把恒等式改写成 $v(z_t)=u(z_t)+(t-r)\frac{d}{dt}u(z_t)$ [iMF p.3 Eq.8]，将右侧整体用 $u_\theta$ 重参数化为
$$V_\theta\triangleq u_\theta(z_t)+(t-r)\operatorname{JVP}_{\rm sg}\big(u_\theta;v_\theta\big)\qquad\text{[iMF p.4 Eq.12]},$$
再对瞬时速度 $e-x$ 做标准回归：$\mathbb E\|V_\theta-(e-x)\|^2$ [iMF p.3 Eq.10；p.4 Eq.12]。作者证明这与原 MF 的 (6)(7) **完全等价**，但目标变为网络无关的 $e-x$ [iMF p.3]。问题在于：如果用条件速度 $e-x$ 作为 JVP 的切向量，$V_\theta$ 就不只依赖 $z_t$，而是 $V_\theta(z_t,e-x)$——不是合法回归函数；且条件速度的方差会被 JVP 放大（Fig.3 显示原 MF loss 高方差且不下降）[iMF p.4–5]。两种得到边际 $v_\theta$ 的方法：

1. **边界条件**：$v_\theta(z_t,t)\equiv u_\theta(z_t,t,t)$，不加参数；w/CFG 下 B/2 从 6.17→5.97，XL 从 3.43→2.99 [iMF p.4；p.7]。
2. **辅助 v-head**：与主干共享大部分层，只在最后 $L=8$ 层分叉；附加 FM 损失 $\|v_\theta-(e-x)\|^2$ 训练未被主损失触及的分叉层；**只在训练时存在，推理不用** [iMF p.9 §A]。w/CFG 从 6.17→5.68 [iMF p.7 Table 1a]。

无 CFG 时：orig MF 32.69；边界 29.42；辅助头 30.76 [iMF p.7 Table 1a]。**分析**：最关键的教训不是 JVP 本身，而是"回归目标必须与网络参数无关；若在 target 里用网络自己的输出，方差会叠加"。这对我们未来做两时间头是直接的设计约束。

### 3.3 Flexible guidance 与训练目标

把 guidance 以 $\omega$（以及 CFG interval 的 $t_{\min},t_{\max}$，合记 $\Omega$）作为网络输入：$V_\theta(\cdot|c,\omega)\triangleq u_\theta(z_t|c,\omega)+(t-r)\operatorname{JVP}_{\rm sg}$ [iMF p.5 Eq.15]。训练目标 [iMF p.9 §A Eq.17；Alg.2]：
$$v_{\rm tgt}=(e-x)+\Big(1-\frac1\omega\Big)\big[v_c-v_u\big],$$
其中 $v_c=u_\theta(z_t,t,t\,|\,c,\omega)$、$v_u=u_\theta(z_t,t,t\,|\,\varnothing,\omega)$，JVP 用 $(v_c,0,1,0,0)$ 作切向量。训练时 $\omega\sim p(\omega)\propto\omega^{-\beta}$，范围 $[1.0,8.0]$，$\beta=1$ 或 2；$\Omega$ 条件的 interval 采样 $t_{\min}\sim U[0,0.5]$、$t_{\max}\sim[0.5,1.0]$，$t$ 落在区间外时置 $\omega=1$ [iMF p.9 §A]。

消融（B/2，1-NFE FID，w/o CFG / w/ CFG）[iMF p.7 Table 1b]：最佳固定 CFG 30.76 / 5.68；仅 $\omega$ 条件 25.15 / 5.52；$\Omega$ 条件 **20.95 / 4.57**。作者强调 $\Omega$ 条件使推理时可用 CFG interval，且 $\omega=1$ 时可退化为无 CFG，单个模型支持多个 guidance 尺度 [iMF p.7]。**分析**：这是"把引导强度当作条件变量"的通用方法；对我们，如果将来要让一个学生头同时覆盖不同文本/几何 guidance 权重，这是比固定蒸馏尺度更省的路线，但需要重训并把 $\omega,t_{\min},t_{\max}$ 编码成条件。

### 3.4 In-context conditioning 与规模结果

iMF 把每个条件（$r,t,c,\Omega$）编码成多个 token（class 8 个；其余每条件 4 个），拼接在 latent token 序列轴上，取代 adaLN-zero；并去掉 adaLN-zero，模型参数从 133M 降到 **89M（约 1/3）**，1-NFE FID 从 4.57→4.09；再加 SwiGLU/RMSNorm/RoPE 到 3.82；640 epoch 到 3.39（B/2）[iMF p.6 §4.3；p.7 Table 1c]。最终系统结果 [iMF p.7 Table 2]：iMF-B/2 89M 1-NFE **3.39**；iMF-M/2 174M 2.27；iMF-L/2 409M 1.86；**iMF-XL/2 610M 1.72**；2-NFE 1.54 [iMF p.8]。训练配置：batch 256（消融）/1024（最终），学习率 1e-4，240→800 epoch，$r\ne t$ 比例 50%，$(t-r)$ 条件，logit-normal(-0.4, 1.0)，辅助头深度 8 [iMF p.9 Table 4]。官方代码 <https://github.com/Lyy-iiis/imeanflow>（JAX；PyTorch 分支），README 提供 B/M/L/XL 的推理与完整 checkpoint 下载 [GH-iMF]；MeanFlow 官方 JAX 实现 <https://github.com/Gsunshine/meanflow> 提供 MF-B/4 checkpoint（期望 FID 11.4）[GH-MF]。

**作者主张 vs 分析**：iMF 仍是 **从零训练**（"no distillation"），没有视频、没有教师；其三个改动的价值在 ImageNet 类条件 1-NFE 上最强。**分析**：对我们的直接意义是 (a) 若引入两时间头，应回归瞬时速度而不是带自己 JVP 的 $u$；(b) 引导权重作为条件比"固定烘焙"更灵活；(c) in-context 要改 Transformer 结构，Wan DiT 不是 Plug-and-play，不建议在本地尝试。

---

## 4. AnyFlow：flow-map 的工程化与 on-policy flow-map 蒸馏

### 4.1 正式定义与两条 Stage

令 $z_t$ 满足 PF-ODE $\dot z_t=v(z_t,t)$ [AF p.5 Eq.1]。精确 flow map $\Phi_{r\leftarrow t}$ 把 $t$ 时刻状态送到 $r$：$\Phi_{r\leftarrow t}(z_t)=z_r$，满足恒等 $\Phi_{t\leftarrow t}(z)=z$ 与复合 $\Phi_{q\leftarrow r}\circ\Phi_{r\leftarrow t}=\Phi_{q\leftarrow t}$ [AF p.5]。网络学 $f_\theta(z_t,t,r)\approx z_r$（$1\ge t>r\ge0$），边界 $f_\theta(z_t,t,t)=z_t$ [AF p.5 Eq.2]；用平均速度参数化 $f_\theta=z_t-(t-r)u_\theta(z_t,r,t)$ [AF p.5]。训练目标仍是 MeanFlow 式 Eq.3，但作者不用 JVP，而用**中心有限差分** [AF p.6 Eq.4]：
$$\frac{du_\theta(z_t,r,t)}{dt}\approx\frac{u_\theta(z_t+\Delta_t\,v,r,t+\Delta_t)-u_\theta(z_t-\Delta_t\,v,r,t-\Delta_t)}{2\Delta_t},$$
理由是 JVP 在 FSDP 下难扩展，而该近似每步只需**两次额外前向** [AF p.4；p.6]。DMD 的梯度则在学生自 rollout 的 $z_0$ 上加噪后，用 real/fake score 差给出 [AF p.6 Eq.5]：
$$\nabla_\theta\mathcal L_{\rm DMD}=-\mathbb E_{t,z}\Big[\big(s_{\rm real}(z_t,t)-s_{\rm fake}(z_t,t)\big)\frac{\partial f_\theta(z)}{\partial\theta}\Big].$$

**Stage 1（forward flow map training）** 在 Wan2.1 上用 256K 条由 Wan2.1-T2V-14B 合成的 prompt–video 对（≤81 帧、480×832）微调 [AF p.12 §5.1]。相对原始 MeanFlow 的后训练适配 [AF p.8–9]：

- **插值时间条件**：$\mathrm{emb}_{r,t}=g\cdot\mathrm{emb}(t)+(1-g)\cdot\mathrm{emb}'(r)$，$\mathrm{emb}'$ 从预训练 $\mathrm{emb}$ 初始化，$g=0.25$；避免新加 embedding 的范数爆炸导致过饱和 [AF p.8；Fig.11]。这比 TMD 式零初始化更稳。
- **guidance-fused training**：预测 $u=\frac1g\big(u_c-(1-g)\,\mathrm{sg}(u_\varnothing)\big)$ [AF p.8 Eq.6]，把 CFG 融进预测端而非 target 端，以对齐预训练 guidance 尺度 [AF p.8]。
- **时间采样**：$t,r$ 先均匀采样再取大小序；再加权 $w(t)=\mathrm{Beta}(2,1.5)$（最优）[AF p.8；p.14 Fig.10]。
- **自适应损失重加权**：50% batch 取边界 $t=r$；$t=r$ 权重 1，$t\ne r$ 权重 $\mu_{t=r}/(\|\Delta\|_2^2+c)$，$\mu_{t=r}=\mathbb E_{t=r}\|\Delta\|_2^2$，把非边界损失尺度对齐到已学好的瞬时速度场 [AF p.9 Eq.7]。

**Stage 2（on-policy flow-map distillation）**：从 Stage1 checkpoint 开始联合优化 forward flow-map 与 DMD。流程 [AF p.8 Alg.2；p.9–10 §4.2.2]：采 inference 预算 $s\sim U\{1..T\}$、梯度步 $t\sim U\{1..s\}$、$r=t-T/s$；从 $z_T$ 出发，**三段都带梯度**：
$$z_t=f_\theta(z_T,T,t),\qquad z_r=f_\theta(z_t,t,r),\qquad z_0=f_\theta(z_r,r,0),$$
再在随机 $\tau$ 将 $z_0$ 重加噪，算 DMD 损失（fake score 在学生自 rollout 上训练）。**关键**：$T\to t$ 与 $r\to0$ 用学习到的 shortcut，$t\to r$ 是目标步长；改变 $s$ 可"同一训练成本模拟不同 NFE 预算"[AF p.10]。作者称这比 consistency backward simulation 省：16 步时训练时延从 93.8/96.6 s/iter 降到 53.1/51.2（causal/bidirectional，−43.4%/−47.0%）；4 步时反而贵 +15.7%/+22.5% [AF p.16 Table 5]。

### 4.2 结果与消融

**关键消融（VBench Overall，bidir / causal）**[AF p.5 Table 2]：

| 行 | 4 NFE | 32 NFE |
| --- | --- | --- |
| Flow Matching Training | 74.64 / 76.80 | 83.83 / 83.50 |
| Consistency ODE-Init | 80.44 / 73.97 | 82.86 / 77.55 |
| Flow Map Training（仅 Stage1） | 81.75 / 80.48 | 83.40 / 83.13 |
| Flow Map Training + Consistency Backward Simulation | 83.55 / 82.99 | 82.96 / 83.49 |
| **Flow Map Training + Flow Map Backward Simulation** | **83.48 / 83.54** | **83.96 / 83.96** |

读法：4 NFE 时 flow map 初始化比 FM 高约 7 分、比 ODE-Init 高约 1.3 分；但 Stage2 的 DMD 贡献更大（81.75→83.48）。一致性 backward simulation 在 32 NFE 时反而退化（83.55→82.96），flow-map backward 保持提升 [AF p.5 Table 2]；作者据此论证"any-step 需要 trajectory-consistent 的 on-policy 模拟"。

**主结果（VBench Overall，除注明外均重评同协议）**[AF p.12 Table 3]：Wan2.1-T2V-1.3B teacher 50×2 NFE 83.24；rCM-1.3B 4-NFE 82.51；**AnyFlow-1.3B 4-NFE 83.48、32-NFE 83.96**。14B：teacher 83.74；rCM 4-NFE 83.73；**AnyFlow 4-NFE 84.04、32-NFE 84.10**。因果 FAR 1.3B：4-NFE 83.54、32-NFE 83.96；FAR 14B：**4-NFE 84.05、32-NFE 84.41**（Krea-Realtime-14B 4-NFE 83.25）[AF p.12 Table 3]。I2V：AnyFlow-FAR-14B 4-NFE **87.87**，与 Wan2.1-I2V-14B 50×2 的 87.71 相近 [AF p.12 Table 4]。注意 1.3B 从 4→32 只 +0.48、14B +0.06；**"any-step 可伸缩"在数字上是单调但收益很小**，且在 32 NFE 已超过 teacher 的 32-step 报告值（83.41，bidir）[AF p.2 Fig.1]。

**实现/成本**：Diffusers Wan2.1；Stage1：1.3B 6000 iter、global batch 32；14B 4000 iter、batch 16；lr 5e-5；Stage2 800 iter、lr 2e-6；两阶段 LoRA rank **256**；AdamW [AF p.12–13 §5.1]。训练时延实测（Wan2.1-1.3B，batch 16，单节点 **8×H100**）[AF p.16 Table 5]：FM 5.8/9.7 s/iter（causal/bidir），+guidance 7.8/12.3，+guidance+有限差分 10.4/16.8。

### 4.3 局限与发布

作者 Limitations：依赖外部数据集做 flow-map 训练；即使合成数据，训练分布仍可能偏离基模型，带来"更平滑纹理"等轻微分布偏移；未来需更稳的 forward flow-map 训练 [AF p.17]。**分析补充**：Stage1 需要 **256K 合成视频**与 14B 教师，Stage2 需要在线 fake score 与整条反向图；1.3B LoRA r=256 在 8×H100 上仍以小时计（6000+800 iter），3060 12GB 不具备条件。论文没有报告推理 wall-clock 加速比，只有 NFE 与训练时延 [AF p.16 Table 5]。

发布（B 级，README）：<https://github.com/NVlabs/AnyFlow>（Apache-2.0）包含 `AnyFlow1.0/` 与 `AnyFlow2.0/` 两套代码、训练与测试配置、demo；HF 提供四个 1.0 权重：`nvidia/AnyFlow-Wan2.1-T2V-{1.3B,14B}-Diffusers`、`nvidia/AnyFlow-FAR-Wan2.1-{1.3B,14B}-Diffusers`（1.3B 的 `model_index.json` URL 2026-12-20 HTTP 200 已核）[GH-AF；HF-AF]。

---

## 5. AnyFlow 2.0：DTR、连续曲率头与参数化 fake score

### 5.1 动机：AnyFlow 联合目标的状态错位

AnyFlow 2.0 的作者认为，AnyFlow 等"联合轨迹+分布"蒸馏仍有 **diversity loss**：轨迹目标主要约束**数据/教师推导状态**上的转移端点，而分布匹配作用在**学生自 rollout** 上，两者不在同一状态；在 4 NFE 的容量限制下，纯 velocity regression 无法完全拟合教师速度场 [AF2 p.1；p.3–4 §3.1]；DMD 的 mode-seeking 会降低多样性 [AF2 p.3]。其证据来自 H3-T2VA-33B 的**中间状态特征 MMD²**（学生 vs 教师）：VR 从 16 NFE 到 4 NFE，MMD² 从 −0.74 升到 10.46，VBench 85.03→85.38（注意 VBench 未降）；线性头 4 NFE 加 DTR 后 MMD² 7.81、VBench 85.54；曲率头 4 NFE + VR MMD² 12.82、VBench 85.13；曲率头 + DTR MMD² **7.24**、VBench **85.72** [AF2 p.4 Table 1]。**分析**：曲率头单独加容量反而更差，这是"容量不是免费午餐"的直接证据；只有与分布监督配对才有收益。

### 5.2 连续曲率头（Continuous Curvature Head）

一次主干评估 $h_\theta=F_\theta(x_t,t,r,c)$ 产生 $K$ 个速度基 $b_{\theta,k}=H_{\theta,k}(h_\theta)$，对任意查询 $q\in[r,t]$ [AF2 p.5 Eq.1–2]：
$$v_\theta(q)=\sum_{k=1}^{K}\varphi_k(q)\,b_{\theta,k},\qquad
x_\theta(q)=x_t+(q-t)\sum_{k=1}^{K}\bar\varphi_k(t,q)\,b_{\theta,k},$$
其中 $\varphi_k$ 是均匀中心的固定三角基函数，$\bar\varphi_k(t,q)=\frac1{q-t}\int_t^q\varphi_k(s)\,ds$。$K=1$ 退化为线性步；$K=128$、每个 transition 采样 2 个 query（Table 4）[AF2 p.5；p.7]。$x_\theta(q)$ 与 $v_\theta(q)$ 满足路径积分关系；推理时输出投影可融合成一个 head，不增加每步主干评估 [AF2 p.6]。

### 5.3 DTR：同一 on-policy 状态上的 VR + DM

$$\mathcal L_{\rm DTR}=\mathcal L_{\rm VR}+\lambda_{\rm DM}\mathcal L_{\rm DM}\qquad\text{[AF2 p.6 Eq.3]},$$
$$\mathcal L_{\rm VR}=\mathbb E\Big\|v_\theta(q)-v_\varphi\big(\mathrm{sg}[x_\theta(q)],q,c\big)\Big\|_2^2\qquad\text{[AF2 p.6 Eq.4]},$$
$$\nabla_\theta\mathcal L_{\rm DM}=\mathbb E\Big[w_{\rm DM}\Big(\frac{\partial\tilde x_u}{\partial\theta}\Big)^\top\mathrm{sg}\big[s_\psi(\tilde x_u,u)-s_\varphi(\tilde x_u,u)\big]\Big]\qquad\text{[AF2 p.8 Eq.5]}.$$
VR 把教师查询状态 detach，只经 $v_\theta(q)$ 更新学生；DM 保留对 $x_\theta(q)$ 的梯度，直接纠正查询状态分布 [AF2 p.6；p.8]。$\lambda_{\rm DM}$ 在 Table 4 中为 0.2（FLUX.1）、1.0（FLUX.3、Wan）、2.0（H3 两任务）；student:fake 更新 1:1，fake warmup 200 [AF2 p.7 Table 4]。

**参数化 fake score（Sec 3.2.3）**：标准 DMD fake-score 有两个问题：外推误差（把中间学生状态用预测速度外推到 clean endpoint，忽略后续学生步的修正）与来源混合（不同步/不同查询的 clean 估计被混在一起学）[AF2 p.8]。做法：对查询 $q$，先算 $\hat x_0^{t,q}=x_\theta(q)-q\,\bar v_\theta(t,q)$，其中 $\bar v_\theta(t,q)=[x_\theta(q)-x_t]/(q-t)$；再重加噪 $\tilde x_u=(1-u)\hat x_0^{t,q}+u\epsilon$，但限制 **$u\in(r,t)$**（当前学生步内）以减小外推误差；fake 网络 $v_\psi^{\rm fake}(\mathrm{sg}[\tilde x_u],u;t,q,c)$ 以速度回归训练到 $\epsilon-\mathrm{sg}[\hat x_0^{t,q}]$，其条件含来源外推区间 $(t,q)$ [AF2 p.8 Eq.6]。消融 [AF2 p.6 Table 3，Wan-T2V-14B]：Standard/Full Overall 84.13；Standard/Local 84.63；Parameterized/Local **85.02**；同时多样性（V-JEPA L2）26.80→26.46→25.41 略降。

### 5.4 训练设置与结果

- **数据与配置** [AF2 p.7 Table 4–5]：FLUX.1-Dev 12B、FLUX.3-Base 5.6B（T2I，1024²，batch 32，3000 iter）；Wan2.1-T2V-14B（832×480，81 帧，batch 16，1000 iter）；H3-T2VA-33B / H3-Ref2VA-33B（768×1344，124 帧，batch 16，1000 iter）；student 与 fake 都是 **LoRA r=256**；AdamW 5e-5；**16×GB200**；主结果均 **4 NFE**。README 给的时长（B 级）：FLUX.1 ~3.4 h、FLUX.3 ~4.3 h、Wan-14B ~8.0 h、H3 T2VA ~14.0 h、H3 Ref2VA ~53.6 h（均 1000–3000 iter，16×GB200）[GH-AF `AnyFlow2.0/README.md`]。
- **T2V**（Table 7）[AF2 p.10]：Wan2.1-T2V-14B teacher（50×2 NFE）Overall 83.58、V-JEPA2 L2 29.03；rCM 84.81/22.65；AnyFlow 85.06/22.55；PDD 84.73/23.71；SMD 84.84/20.71；**AnyFlow 2.0 85.02/25.41**。Data-Free 一列：rCM ✗、AnyFlow ✗、PDD ✓、SMD ✓、AnyFlow 2.0 ✓。
- **T2I**（Table 6）[AF2 p.9]：FLUX.1-Dev：teacher 65.69/84.03/43.73（GenEval/DPG/OneIG），AnyFlow2 4 NFE **71.06/84.81/42.51**；FLUX.3-Base：teacher（32×2）89.46/87.60/56.46，AnyFlow2 4 NFE 88.39/87.52/56.23（GenEval 低于 PDD 的 89.95）。
- **Omnimodal**（Table 8）[AF2 p.11]：H3-T2VA-33B：teacher 84.95，PDMD 85.72，SMD 85.38，PTD 85.23，AnyFlow2 85.45；H3-Ref2VA-33B：teacher 65.95，SMD 65.74，AnyFlow2 65.90（T-DINO 0.8448）（此处 teacher 为 32 NFE，学生 4 NFE）。
- **视频世界模型 / 流式渲染**（Table 9–10）[AF2 p.13–14]：SolarWM-H3 4 NFE 因果初始化 Orbia Overall：Causal Forcing 62.75、AnyFlow 63.55、**AnyFlow2 65.77**；双向 refine 后 74.30 / 72.41 / **76.37**。SolarRenderer 因果 4 NFE Elo 1312→**1404**（双向 4 NFE 1413）。
- **AR 后训练** [AF2 p.8 Fig.5；p.7 Table 5]：沿用 Causal Forcing 的三阶段：Stage1 因果教师（teacher forcing）→ Stage2 用 DTR 替代 ODE init（SolarWM 1000 iter；SolarRenderer 50 iter）→ Stage3 bidirectional refinement（Asymmetric DMD，800 / 350 iter）。**因此"single-stage"只描述双向数据无关蒸馏；AR 应用仍是三阶段，只是把 Stage2 换成 DTR。**

### 5.5 作者主张、边界与批判性阅读

**作者主张**：DTR 在 text-to-image、text-to-video、omnimodal（5.6B–33B）上取得"state-of-the-art data-free distillation"，同时在 AR 后训练中提供更好的 trajectory initialization / streaming rendering [AF2 p.1]；"data-free" 指**不使用 ground-truth 目标媒体、也不使用预计算的教师轨迹数据集**，只用任务条件输入（文本，及 Ref2VA 的 reference）[AF2 p.9 §3.3]。

**必须注意的边界**：

1. **不是 teacher-free**：real score 是冻结的强预训练教师；训练仍要 16×GB200、1000–3000 iter、LoRA r=256、额外 fake score [AF2 p.7–9]。其"无数据"只是不用目标视频/图像，不是不用模型、提示或算力。
2. **"single-stage"只对双向蒸馏成立**；AR 视频仍是三阶段（见上）。
3. **规模**：评测最小 5.6B（FLUX.3），Wan 为 14B，H3 为 33B；**没有 1.3B 结果**，也没有 480×832 以下或 320×192 的验证 [AF2 p.4–14]。
4. **只系统评估 4-NFE**；作者在 Limitations 明确说没有系统研究 1–2 NFE 的质量/多样性/轨迹保持 [AF2 p.14]。
5. **SOTA 是任务相关的**：在 H3-T2VA 上 PDMD Overall 85.72 高于 AnyFlow2 85.45；FLUX.3 GenEval 低于 PDD 89.95 [AF2 p.9, p.11]。论文也写明对比方法的部分 checkpoint 是**通过目视挑选**的（可能与基准分数偏好不同）[AF2 p.10 §4.1]。
6. **多样性仍低于教师**（V-JEPA2 L2 25.41 vs teacher 29.03），且比 AnyFlow 提升的是特征距离类多样性指标，不是人工判定的感知多样性 [AF2 p.10 Table 7]。
7. **成本**：作者承认 DTR 因在线 fake score 比纯 velocity regression 更贵 [AF2 p.14]；Table 2 的纯 DM 训练成本 23.94 s/iter，低于 VR 的 28.88，却伴随多样性显著下降（V-JEPA2 L2 19.40），说明"便宜"的纯分布匹配不是我们要的 [AF2 p.5 Table 2]。

**发布（B 级）**：`AnyFlow2.0/` 代码、5 个训练配置、demo、Slurm 脚本均在论文仓库；HF 的 `dc-ai/AnyFlow2-LoRA-Collections` 含 FLUX.1-Dev、FLUX.3-Base、Wan2.1-T2V-14B、H3-T2VA-33B、H3-Ref2VA-33B 的 4-step LoRA（Wan 文件 2.46 GB；URL HEAD 200 已核）[GH-AF；HF-AF2]；数据集 `dc-ai/AnyFlow2-Dataset` 与预计算样本亦在 README 中列出 [GH-AF]。**没有 1.3B 版本。**

---

## 6. 概念辨析：几个容易混的点

| 概念 | 学什么 | 条件变量 | 训练所需 | 典型失效/代价 |
| --- | --- | --- | --- | --- |
| Consistency model（背景） | $z_t\mapsto z_0$ 的端点映射 | 单时间 $t$ | 教师轨迹/自一致性；curriculum | 多步反复加噪偏离 ODE；AnyFlow 称其随 NFE 变差 [AF p.1；Fig.1–2] |
| MeanFlow 平均速度 | 区间平均速度 $u_\theta(z_t,r,t)$ | 两时间 $(r,t)$ | 对 $u_\theta$ 的 JVP（正确切向量） | JVP 难 FSDP；target 依赖网络自身 [AF p.4；iMF p.3] |
| AnyFlow Stage1 flow map | $f_\theta(z_t,t,r)\to z_r$（等价 $u$） | 两时间 $(r,t)$ + guidance | 预训练主干 + 第二时间条件 + 中心差分 | 需外部数据；仅轨迹监督不够，需 Stage2 [AF p.9–10] |
| AnyFlow 2.0 DTR | 步内连续轨迹 $v_\theta(q),x_\theta(q)$，$q\in[r,t]$ | $(t,r)$ + 查询 $q$ + 来源区间 $(t,q)$ | 冻结教师速度、fake score、分数差 | 成本更高；仅 4-NFE；依赖强教师与大规模 [AF2 p.14] |
| 我们的 S1 | 固定区间 [1,0] 的**单点平均速度** | 无 $(r,t)$；固定 σ=1 | 冻结两步教师 clean endpoint（离线/在线） | 只覆盖一个区间；无 any-step；教师是蒸馏图而非 PF-ODE [QS；DR Eq.9] |
| 我们的 S2 | 学生自历史的 on-policy **数据刷新** | 历史窗来源 | 学生 rollout + 教师端点 | 无分布匹配、无 fake score；不等于 DMD [QS] |

- **"on-policy"不是同一个轴**：AnyFlow 的 on-policy 是**扩散时间轨迹上的学生自 rollout**（Stage2 反向模拟的 $z_T\to z_0$）；我们的 S2 的 on-policy 是**自回归窗口历史**上的学生自 rollout。前者修的是少步离散化误差，后者修的是 train–test 历史分布不一致。两者可叠加，但不能互称：S2 不是 Eq.10 的 DMD [QS；AF p.9–10]。
- **"average velocity"≠"两步教师净位移/区间"**：数值上，DriveRender Eq.9 的 $v_j^*=(z_{\tau_j}-z^T_{j,2})/(\sigma_{\tau_j}-\sigma_{\tau_{j+1}})$ 就是"两步教师数值映射在 [τ_j, τ_{j+1}] 上的净位移速度"，与 MeanFlow 的平均速度**同型**；但真正的平均速度是沿 PF-ODE 的积分平均，两步教师是一个被蒸馏出来的离散映射，不能假定它就是某个概率流 ODE 的精确 $v$ 的积分 [DR p.13 Eq.9；MF p.3 Eq.3；分析]。这一定性差别决定了我们不能直接把 V15 当作"任意 t 的瞬时速度 oracle"。
- **"data-free"≠"不需要强教师"≠"无数据"**：AF2 的无目标媒体训练仍用 ~250K 提示/参考输入、强预训练教师与 16×GB200 [AF2 p.9 §3.3；p.7 Table 4；GH-AF2]。此外 AR 后训练的 DTR 使用 SolarWM 的训练数据，不是 data-free（Table 5 的 "Training data SolarWM-Data"）[AF2 p.7 Table 5]。
- **any-step 到底买什么（分析，基于论文数字）**：买的是"同一套权重在不同 NFE 之间的可切换性"，不是每个 NFE 都更强。AnyFlow 1.3B 从 4→32 NFE 只 +0.48 VBench、14B +0.06，但 4-NFE 已比 rCM 高约 1 分；固定一步学生的优势区间通常是 1–2 NFE，代价是每换预算要再训一个模型、且无法在部署时按窗口难度重分配步数 [AF p.12 Table 3；分析]。我们当前最有价值的"any-step"形态是"首窗/续窗不同步数 + 按几何难度选步"，不是 32-NFE 的展示 [分析；§8.2]。

---

## 7. 对 DriveRender 的对照：哪些能用、哪些不能、为什么

### 7.1 我们手里的事实（均为本地可核）

- **V15**：不训练新权重；原版 `1.3b_2step.safetensors` + 作者固定提示 + 完整条件；Euler 1→5/6→0 两步；是画质锚点 [QS；`docs/versions/V15.md`]。
- **Q（两步 V15 的 continued flow-matching LoRA）**：初始化 V15，冻结 VAE/文本；真实前摄参考经同一 Wan VAE 编码成 clean latent；训练目标 $x_\sigma=(1-\sigma)x_0+\sigma\epsilon,\ v^*=\epsilon-x_0$，**只采样 $\sigma\in\{1,5/6\}$**；teacher-forced histories；无 PSR/DMD；训练路线仅 jp15367-front 与 jp2144-front 的 4 窗，jp1341-front 内部验证，jp3525/jp18277 留出 [QS]。**Q3–Q5 三个 seed** 用最后 4 块 rank 8（1,261,568 参数），40 步（Q3 计时约 69 s、峰值 4441 MiB）；三目标前摄 MAE/LPIPS 改善约 5%，跟车教师一致 MAE 3.46–4.53、edge F1 0.9475–0.9574，抽帧无 Q1 类网格 [QS]。**Q1**（最后 10 块 rank16，6,307,840 参数）自动指标下降但成片出现大面积网格/点阵，跟车严重退化，被视觉 gate 否决 [QS]。
- **S1（全网络 2→1 PSR 末级）**：冻结 V15 精确 clean endpoint 作教师（由缓存初始噪声重算第一步、第二步并校验最大差 0）[QS]；V15 原权重 + LoRA 最后 10 块 rank16（**6,307,840 参数**，80 个线性层）；损失即**最后一级 2→1 endpoint 的等价速度回归** $v^*=(noise-clean\_endpoint)/(1-0)=noise-clean\_endpoint$；一步学生在 σ=1 一次前向；**无 DMD、无辅助去噪、无 fake score**；AdamW 5e-5、warmup 10、200 步、约 1.58 s/步、峰值 6369 MiB；初始 val endpoint MSE 0.06717，best step175 0.01787（−73.4%），最后 0.01883 [QS]。结果：一步、37 帧、两窗自生成历史，对 V15 两步教师的跟车 MAE 平均 **12.04**、edge F1 平均 0.8615；raw one-step 20.93/0.785；已有 V21 全一步 15.46/0.8084；优于 V21 一步接两步的 12.37/0.8496，且 S1 两窗只需 **2 次 DiT 评估**、后者 3 次；实测 37 帧总时延 4.14–4.29 s [QS]。真实前摄对 V15 的 MAE 互有胜负（21.19 vs 21.41；21.69 vs 21.47；22.64 vs 22.34），LPIPS 全面更低，但**跟车成片仍明显不如 V15 两步**（白车灰化/条纹、边车结构弱）[QS]。
- **S2（on-policy 自历史）**：S1 滚出第一窗取最后 3 潜帧；关闭 LoRA delta，让 V15 两步教师在这份**学生历史**上给第二窗 clean endpoint；学生从同一噪声/条件/历史一步回归；每 20 步刷新学生历史与教师目标 [QS]。跑到 step40 时内部 jp2144 两 seed on-policy endpoint MSE 0.02716→0.02648（first 0.03475→0.03369；second 0.01956→0.01927）；之后宿主 numpy 分配失败、续训 OOM、六站独立成片评估中断；已有 `best-step0040.safetensors`，但**无最终独立成片证据**，不进入候选默认 [QS]。

### 7.2 逐方法的可用性判断

| 方法 | 论文要求 | 我方现状 | 结论（分析） | 可借的最小集合 |
| --- | --- | --- | --- | --- |
| MeanFlow 完整训练 | 两时间网络 $(r,t)$ + JVP；从零训练；ImageNet 级数据与算力 [MF p.14] | 1.3B 冻结中文 T2V→驾驶模型；3060 12GB；56 窗；无 JVP 经验 | **不做**。S1 是它在 $(t=1,r=0)$ 的单点特例；JVP 与二阶图在 12GB 上不现实，且错误 JVP 有崩坏证据 [MF p.8 Table 1b] | 平均速度视角；保留 $r=t$ 的 FM 锚点（对两时间头） |
| iMF | 同上 + v-loss + 辅助 v-head + guidance/interval 条件 + in-context 结构 [iMF p.4–6] | 同上；Wan DiT 非 in-context 结构 | **完整不做**。v-loss 的"target 不要依赖网络自身"是设计原则；CFG 条件化留作以后多 guidance 头 [iMF p.7] | v-loss 原则；guidance-as-condition（可选） |
| AnyFlow Stage1 | 在 Wan DiT 加 $r$ 条件；两次额外前向做中心差分；256K 合成视频；LoRA r=256；8×H100 计时 [AF p.12–16] | 1.3B 可用 LoRA；无 256K 合成数据/14B 教师；3060 | **完整不做**。但"中心差分 + 插值时间条件 + 自适应权重"可借到两时间小头上；V15 只能提供两个固定区间，不足以叫真 any-step | 插值时间条件 $g\,emb(t)+(1-g)\,emb'(r)$；差分/自适应权重思路 |
| AnyFlow Stage2 | 冻结教师 + fake score + 全链反传 DMD；反向模拟 3 段带梯度 [AF p.8 Alg.2] | 教师 V15 是两步蒸馏图，不是强双向/score 教师；已有本地 DMD 不稳定（V13/V16）；12GB | **不做**。我们的 S2 只是 on-policy 数据刷新，不是 DMD；不要把它包装成 DMD 收益 | 把 S2 评估补齐；历史混合/DAgger 式刷新 |
| AnyFlow 2.0 DTR | 连续曲率头 $K=128$、teacher velocity 查询、在线 fake score、分布匹配；16×GB200、5.6B–33B、4 NFE [AF2 p.7 Table 4] | 1.3B Wan；56 窗；无 14B 教师；无 fake score | **完整不做**。但"纯加曲率头会变差（Table 1）"是一条重要负面先验：小数据下先加容量很可能只过拟合 | "容量 + 分布对齐"必须成对；同状态联合监督的问题意识 |
| 两步教师当 MeanFlow/AnyFlow 教师 | 需要教师给出任意 $(t,r)$ 的 PF-ODE 速度/轨迹或 score | V15 只定义 1→5/6→0 的两步；另有 4-step 权重（未在本次评估使用） | **只在固定区间上可用**。S1 已把这用于 2→1；不能直接把 V15 在任意 σ 的查询当作真实速度 | 用中间状态 $z_{5/6}$ 做第二区间目标（见 §8.1） |

**要对齐论文还需要补的架构/训练（分析）**：(a) **第二时间输入**：$u_\theta$ 或曲率头必须条件于 $r$（或 $t-r$），并在预训练 checkpoint 上新建 embedding；AnyFlow 用插值初始化，否则 embedding 范数爆炸 [AF p.8]；(b) **对 $t$ 的导数**：JVP（MeanFlow/iMF）或每步两次额外前向的中心差分（AnyFlow）；(c) **教师轨迹/速度 oracle**：MeanFlow 的 $v$ 可来自条件速度 $e-x$（从数据构造），AnyFlow 与 AnyFlow2 的 post-training 则依赖冻结多步/强教师（14B–33B）在任意 $(t,r,q)$ 上返回速度或 score；我们只有 1.3B 两步蒸馏图，且它只在两个 schedule 点上有定义；(d) **fake score（分布匹配）**：一个在 student 自生成样本上在线训练的辅助去噪器（AnyFlow 1 的 Stage2；AnyFlow2 的 $v_\psi^{\text{fake}}$ + 局部重加噪 + 来源条件）；需要额外显存、稳定训练与足够数据；(e) **on-policy 反向图**：梯度要穿过 student 自 rollout 的多个 transition（AnyFlow 3 段；AR 还要跨窗口 history detach/exit-step 选择）[AF p.8 Alg.2；DR p.13]；(f) **强双向教师**（仅当采用 DMD 类目标）：DriveRender 官方 Eq.10 用的是冻结双向教师 + 辅助去噪器 [DR p.13]，V15 两步模型不是这个角色。上述 (a)–(f) 没有一项是我们的 3060 + 56 窗环境能完整承担的；**能借的是 (a) 的插值时间条件与 (b) 的差分思路做固定 2 区间小实验，而不是整条链**。

### 7.3 为什么完整路线不现实：算力、数据与教师三重错配

- **算力**：MeanFlow/iMF 用 JAX/TPU、batch 256–1024、ImageNet 600M 级模型、240–800 epoch [MF p.14；iMF p.9]；AnyFlow 训练计 8×H100、Stage1 6000 iter（1.3B）+ Stage2 800 iter + 256K 合成视频 [AF p.12–16]；AnyFlow2 16×GB200、1000–3000 iter，每步 4 NFE [AF2 p.7 Table 4；GH-AF2]。相较本地：S1 200 步 ×1.58 s、峰值 6369 MiB；Q 40 步约 69 s、4441 MiB；S2 续训 OOM [QS]。
- **数据**：S1 只有 56 窗训练（内部 holdout 为 jp2144 的 4 窗），Q 只有 2 条路线各 4 窗、留出 2 条测试路线 [QS]；论文的 256K 视频对、VidProM 248K 提示、t2i 3M 提示都不可比 [AF p.12；AF2 p.7 Table 4]。
- **教师**：AnyFlow 的 real score 是 Wan2.1-T2V-14B，AnyFlow2 是 14B/33B 级教师；其 1.3B 学生比 14B 教师小 10×，有"强教师—小学生"的差距可蒸馏 [AF p.12；AF2 p.10]。我们的 S1 教师 V15 也是 1.3B、且是两步蒸馏图，既不是更大模型，也不是 score 模型；DMD 的 real/fake score 差没有可靠语义 [分析]。DriveRender 官方 Eq.10 也是用冻结**双向教师** + 辅助去噪器、段级 15 latent [DR p.13]，不是 V15 两步这种因果生成教师。
- **任务差距**：论文的 VBench Overall / FID / IS / Elo 衡量 T2V 画质、语义与音频同步；我们关心的是真实前摄的逐像素 MAE/LPIPS、跟车结构、边缘 F1、遮挡/动态物体几何。论文的"多样性提升"对我方甚至可能是负面的（条件 NVS 不应凭空生成第二辆白车）[分析]。因此**不能把 AF2 的 V-JEPA2 多样性或 VBench 提升直接换算成我们的画质**。

### 7.4 可以立即做的"低风险三件事"

1. **把 S1 视为固定区间平均速度，而不是失败的一步模型**：$u_\theta(z_1,0,1)$ 在 $(r,t)=(0,1)$ 匹配两步教师净位移；S1 的 teacher-consistency 已优于 V21（12.04 vs 15.46 MAE）[QS]。**下一步不是换损失，而是问：同一个 LoRA 能否同时学 $u(1,5/6)$ 与 $u(5/6,0)$？** 见 §8.1。
2. **补齐 S2 的独立成片评估，再决定是否扩量**：S2 的内部 MSE 只从 0.02716 降到 0.02648（约 2.5% 相对）；没有成片前不能把它当作 on-policy 收益 [QS]。若补齐后仍只有微小改善，说明瓶颈在首窗/单窗质量而非历史分布，应把算力投入 S1 的数据/区间覆盖和 Q3 的多种子质量，而不是 DMD。
3. **用视觉 + 多指标 gate 固化 Q1 的教训**：Q1 的自动指标改善但成片点阵化；这与 AF2 论文"按视觉挑 checkpoint"一致，说明单一自动指标会选错 [QS；AF2 p.10 §4.1]。任何 flow-map-lite 头必须过：三路线留出 + 多 seed + 真实前摄 MAE/LPIPS + 跟车教师一致 MAE/edge F1 + 逐帧/条带人工抽检 + 同 seed 的 V15 两步对照。

---

## 8. 面向相机条件潜视频的研究建议（均为分析/提案，非论文结论）

### 8.1 最低成本的第一步：多区间 flow-map-lite（固定 2–4 个区间）

**提案**：在 S1 LoRA 上增加一个轻量区间条件（例如对 $r$ 的 sin/cos 嵌入或离散 interval embedding），用 V15 的两步中间状态 $z_{5/6}$ 同时监督两个固定区间：
$$u^*(z_1,5/6,1)=\frac{z_1-z_{5/6}}{1-5/6},\qquad u^*(z_{5/6},0,5/6)=\frac{z_{5/6}-z_0}{5/6}.$$
训练目标仍是 MSE 到这两者（加上原来的 $u^*(z_1,0,1)$ 锚点）；推理时既可用原一步 $z_1-u_\theta(z_1,0,1)$，也可用两步复合 $z_1-u_\theta(z_1,5/6,1)\cdot(1/6)$ 再走 $(5/6)u_\theta(z_{5/6},0,5/6)$，并检查两者是否一致。**成本**：教师路径可由已有 V15 缓存/重算得到；新增的只是一个 $r$ 条件嵌入与若干 LoRA 参数；数据与优化器沿用 S1（200 步量级），3060 上可跑。**它能回答的问题**：(i) 单网络多区间是否会损害原一步的教师一致 MAE？(ii) 两步复合能否恢复到 V15 两步的成片质量（哪怕部分）？(iii) 加区间条件后，对真实前摄/跟车是否比 S1 更好？**限制（必须写明）**：这是"教师两步映射的多区间拟合"，不是 MeanFlow 恒等式（无 JVP、无连续 $[t,r]$），因此不能声称 any-step 或 flow-map 理论；它只是用最低成本验证"多区间共享是否值得"。（提案，非论文）

### 8.2 若 8.1 有信号：给“区间”而不是“步数”做条件，并做几何自适应预算

- 若官方 4-step 权重可用，用其扩散时间的 3 个中间状态在 V15 的 1→0 之外构造更多固定区间（具体 σ 由该 checkpoint 的训练 schedule 决定）；否则本线只停留在 V15 的 2 个区间。模型学 $u_\theta(z_t,\Delta)$ 的离散条件版本。**只有在**这一步的 1/2/4 步画质都过 gate 后，才谈"any-step"。
- **几何自适应预算**：从投影有效像素比例/遮挡面积/自车与目标相机平移旋转大小算一个难度分，高重叠小运动用 1 步，大转角/遮挡用 2 步。any-step 产品的真实价值是"每个窗口按难度选步数"，而不是固定 4 步展示（提案）。先测端到端时延：V21 的一步并没有带来稳定总提速（4.136 vs 4.148 s，首窗反而慢约 5 ms），说明条件处理/VAE/回传会吃掉 DiT NFE 的收益 [one_step.md §6.2 引 `docs/versions/V21.md`]。
- **不要单加曲率头**：AF2 Table 1 显示纯 VR 下曲率头反而更差（MMD² 10.46→12.82；VBench 85.38→85.13）[AF2 p.4]；我们只有 56 窗，增加 128 个基函数毫无数据支撑。若要做，先 1–4 个基或 2 层小 MLP，与线性头同参数量对比。

### 8.3 历史轴：把 S2 做成“历史来源条件”的稳健训练

S2 的问题不是想法错，而是只做了一种 on-policy 分布、且没有评估。建议：

- **混合历史训练**：对续窗条件分别喂 teacher-forced 历史、学生自生成历史、加噪/扰动历史；在输入侧加一个"历史来源"离散条件或直接作为 domain randomization。这样学生不必在单一历史分布上过拟合，也能减少刷新频率（当前每 20 步刷新会引入波动与内存失败）[QS]。
- **续窗暴露偏差的直接度量**：同一初始噪声/场景，比较 teacher-forced 历史 vs 学生历史的第二窗输出差异；如果差异主要来自第一窗误差（S1 的 known gap），那么 on-policy 训练第二窗收益有限，应优先提升首窗。S2 的内部 MSE 只降 2.5% 已暗示这一点 [QS]。
- **不要用 DMD 作为下一步**：没有稳定 fake score 与强双向教师时，DMD 会引入新的不稳定；本地 V13/V16 的 DMD 负结果也支持谨慎 [one_step.md §7.3；DR §3]。如果将来要试，最小版本是 DriveRender 官方 Eq.10 式的"段级监督 + 冻结双向教师 + 辅助去噪器"，而不是 AnyFlow 的全链 DMD [DR p.13]。

### 8.4 与相机/几何条件结合的两个方向（更远）

1. **几何锚定的评价而非损失**：AF2 的 SolarWM 结果（给定首帧+记录相机路径预测未来，4 NFE；AnyFlow2 的 Orbia 65.77 vs AnyFlow 63.55，并称更好保持相机运动与场景布局）[AF2 p.13 Table 9, p.13–14] 是"流映射对相机条件有潜在价值"的最接近证据；但模型是 33B 级 H3、数据、任务与指标都不同（Orbia/SANA-WM 自动指标，不是我们的前摄 MAE）。我们可以把 **相机位姿误差 / 投影重投影误差 / 遮挡一致性** 作为新增评价，而不是照搬 VBench。若未来有更强几何条件，可尝试把"前摄投影覆盖"作为 flow-map 时间区间的条件（提案）。
2. **保真优先，拒绝无条件的多样性目标**：AF2 的 diversity 是 V-JEPA2/VideoMAE 特征距离；对条件驾驶视频，"更多样"可能意味着凭空生成车/改结构。我们的优化目标应是：在固定场景/相机下更接近真实前摄 + 与 V15 两步成片一致 + 不新增结构；多样性只应出现在确有不确定性的动态物体处 [分析]。

### 8.5 明确不做的清单

- 不在 3060 12GB 上复刻 MeanFlow/iMF 的 JVP/TPU 训练或 AnyFlow/AnyFlow2 的 8×H100/16×GB200 训练；不下载/加载 14B–33B 教师；不引入第二个 1.3B fake score 去占显存 [MF p.14；iMF p.9；AF p.16；AF2 p.7]。
- 不把 V15 两步蒸馏图当"连续时间 PF-ODE 教师"；不在没有多区间教师轨迹时声称 any-step [分析；DR Eq.9]。
- 不把 Q1 的自动指标改善当画质改善；不用单一 VBench/FID 语言描述本地前摄结果 [QS]。
- 不在 56 窗数据上训练分布匹配/DMD 或 128 基曲率头；先扩大数据与补齐评估 [QS；AF2 p.4]。

---

## 9. 核验结果、缺口与关键引用

**已直接核验（本次）**
- 四篇 PDF 的 abstract、method、算法框、训练设置、结果表、limitations 全文；公式以 150 dpi 页面渲染与文本双向核对（MeanFlow Eq.3–12、iMF Eq.8–12/17、AF Eq.1–8、AF2 Eq.1–6）。
- iMF 精确定位：arXiv:2512.02012（v1 2025-12-01，v2 2026-05-09；本机 PDF 为 v2），CVPR 2026 pp. 30467–30476，作者/机构/arXiv 链接来自 CVF 页面与 arXiv abs；新 PDF 已保存为 `papers/training-special/improved-meanflow-2512.02012.pdf`，文本抽取在临时目录、未写入仓库。
- 官方仓库（2026-12-20 HTTP 200）：NVlabs/AnyFlow 的 `README.md`、`AnyFlow1.0/README.md`、`AnyFlow2.0/README.md`；AnyFlow1.0 四个 HF 权重链接；AnyFlow2 LoRA 仓库及 Wan 14B `AnyFlow2-Wan2.1-T2V-14B-4step.pt` URL；iMF HF `iMF-B-2.zip` URL；AnyFlow 1.3B `model_index.json` URL。
- 本地事实：QS 全文；DR Eq.9–10（`paper.txt` 1223–1285 行）与官方蒸馏附录；V15/V21 的结论在本报告只作背景（经 one_step.md 转引），不作为主证据。

**未核验/需注意的缺口**
- AnyFlow 的 ECCV 2026 Spotlight 只来自官方 README，未查会议论文集；AnyFlow2 的 README 训练时长（3.4–53.6 h）来自仓库而非论文；均标为 B 级。
- 本次只对 HF URL 做 HEAD/GET 的 HTTP 200 核验，**未下载大权重、未运行其代码**；AnyFlow2 的 "no 1.3B" 是依据 Table 4–5 与 README 模型列表的文档结论，不排除未列出的内部版本。
- MeanFlow/iMF 的权重只核验到官方 README 链接（MF-B/4 Google Drive；iMF 的 Hugging Face `Lyy0725/iMF`），未下载；它们是 ImageNet 256 图像模型，不能用于我们视频。
- 本地没有对 V15 两步图做"它是否是某个 PF-ODE 的数值解"的验证；本报告把它当作教师定义的离散映射（DR Eq.9 的用法），而非真实 ODE 速度场。**这是任何 MeanFlow 式解释的边界。**
- S2 的完整成片评估在记录时尚未完成（宿主分配失败/OOM），本报告中 S2 的任何"MSE 改善"仅为内部验证数字，不能外推成片质量 [QS]。

**关键引用（按论文定位）**
- MF：p.3–5 §3、§4.1 Eq.1–12、Alg.1–2；p.6 §4.2 Eq.13–19；p.7–8 §4.3、Table 1；p.9 Table 2–3；p.14 Table 4；p.15 §B.1 Eq.20–21；p.16 §B.4。
- iMF：p.3–5 §4.1 Eq.8–12、Alg.1；p.5 §4.2 Eq.15；p.6 §4.3；p.7 Table 1、Table 2；p.8 §5.3、Table 3；p.9 Table 4、Alg.2、§A；p.10 脚注 2。
- AF：p.1 摘要；p.3–4 §2.2–2.4；p.5 §3.1 Eq.1–3；p.6 Eq.4–5；p.7–9 §4.2.1、Eq.6–7、Alg.1；p.8 Alg.2；p.9–10 §4.2.2、Eq.8；p.12–13 §5.1、Table 3–4；p.14 Fig.10；p.16 Table 5；p.17 Limitations。
- AF2：p.1 摘要/引言；p.4 Table 1；p.5 §3.2、Eq.1、Table 2；p.6 Eq.2–4、Table 3；p.7 Table 4–5；p.8 Eq.5–6、Fig.5；p.9 §3.3；p.10 Table 7、§4.1；p.11 Table 8；p.13–14 Table 9–10；p.14 Limitations。
- DR：p.13 §B.2 Eq.9–10；p.13–14 §C 训练流程（800 / 4×1000 / 400 iter；2→1 步数未报告，不引用）。
- QS：Q/S 全部本地数字与 gate；`docs/training-special/Q-S-training-log.md`。

---

### 附：给下一轮的三条可证伪假设（分析）

1. **H1（可低成本检验）**：若在 S1 LoRA 上加入 V15 中间状态 $z_{5/6}$ 的第二区间速度目标，两步复合的成片质量应至少不低于 S1 的一步、且第一步（首窗）不退化。若 H1 不成立，说明两步教师的中间状态监督的收益被一步平均速度监督主导，后续不应再在"多区间"上投入。（§8.1）
2. **H2（先补数据）**：S2 的内部 MSE 改善（2.5%）若在独立成片与留出路线 MAE 上不能复现，则 on-policy 历史刷新的边际价值低于"增加训练窗/覆盖更多场景"；若复现，则应把它做成低频率、混合历史的稳定版本，而不是继续每 20 步刷新。（§8.3）
3. **H3（指标方向）**：任何新的 flow-map-lite/on-policy 方案，若真实前摄 LPIPS 改善但跟车 MAE 或人工抽检变差，按 Q1 的先例一票否决；候选晋升必须同时满足教师一致 MAE、真实前摄 MAE/LPIPS、跟车 edge F1、端到端时延与多 seed 复现。（§7.4）
