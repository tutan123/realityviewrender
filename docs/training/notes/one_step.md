# 一步/少步蒸馏文献精读：MeanFlow、iMF、AnyFlow、AnyFlow 2.0、FlashRender

日期：2026-12-20。范围：仅用本机 `docs/training/papers/` 的五份 PDF 与 `paper.pdf` 精读；官方代码状态按 2026-12-20 抓取的 GitHub raw README、GitHub API 文件树及 Hugging Face 文件 HEAD 核验。未调用外部 LLM API，未运行论文代码。所有 PDF 页码为物理页码；公式编号沿用论文编号。

**一句话结论**：这五篇都是“改变整个去噪网络/训练目标”的少步生成方法，没有一篇给出可在 RTX 3060 12 GB 上直接复刻其完整训练的设置。对 DriveRender 当前最有借鉴价值的是 (i) PSR Eq.9 的“教师两步净位移 = 学生一步”监督信号可做成冻结主干的输出头实验；(ii) AnyFlow 2.0 的连续曲率头提示“只加输出头容量、不做分布纠正并不够”；(iii) FlashRender 的步间相机控制一致性与 RETA 提醒我们，先修条件端的步间不一致，再谈蒸馏。完整 AnyFlow/FlashRender/AnyFlow 2.0 训练分别要 8×H100、8×RTX PRO 6000（约两周）、16×GB200。

---

## 0. 对本地条件的速览

| 方法 | 完整训练所需资源（论文/README） | 与本地 V15 两步 / V21 输出头的关系 | 3060 12GB 可行性 |
| --- | --- | --- | --- |
| MeanFlow | ImageNet 256 从零训练；DiT-XL 676M、240–1000 epoch、batch 256；JAX/TPU；论文未报 GPU/TPU 数 | V21 只是冻结主干上的岭回归头，不是 MeanFlow；两者共享“学平均速度”的概念但训练成本天差地别 | 完整训练不现实；其“步长区间平均速度”思想可用于设计监督头 |
| iMF | ImageNet 256 从零训练；iMF-XL 610M、800 epoch、batch 1024；JAX/TPU | 不适用；只借其“把 CFG 当条件变量”和“v-loss 更稳”两点经验 | 完整训练不现实 |
| AnyFlow 1.0 | Wan2.1 1.3B：6k iter、全局 batch 32；14B：4k iter、batch 16；Stage 2 800 iter；LoRA r=256；8×H100 计时；256K 合成 prompt-video 对 | Eq.9 PSR 是“两步教师位移回归”，AnyFlow 是带两时间条件的 flow-map 回归 + on-policy DMD；V21 冻结主干，连 JVP/二阶条件都没有 | 完整训练不现实；其 Stage 2 比 Stage 1 更像 DriveRender Eq.10 |
| AnyFlow 2.0 | 16×GB200；FLUX 5.6B–12B、Wan 14B、H3 33B；每任务约 1,000–3,000 iter、batch 16–32、LoRA r=256 | V21 线性头 ≈ 它的“linear head + velocity regression”基线；它说明加曲率头后仍需分布匹配，且纯 VR 下加曲率头反而更差 | 仅可借鉴“头容量”与“同状态联合监督”的问题意识；DTR 训练不现实 |
| FlashRender | 8×RTX PRO 6000，global batch 8，81帧 480×832，三阶段共约两周（20k+20k+5k iter） | 与 DriveRender 同属驾驶/相机 NVS，但它是隐式图像条件；DriveRender 是显式点云投影+自回归。V21 的线性头没有 RETA、MeanFlow 或 GAN | 完整训练不现实；RETA 思想与“检查步间一致性”值得低成本验证 |
| DriveRender（基准） | 1.3B 与 14B；三阶段蒸馏 800 + 4×1000 + 400 iter；训练数据 1,595 段、78,876 增广序列；未报 GPU 数 | 本地 V15 冻结原版两步；V21 只拟合 3 个线性残差头（36 次拟合、共 1,200 行） | V21 已是可在 3060 上运行的现实训练形态 |

---

## 1. MeanFlow（meanflow_2505.13447.pdf）

**问题**：Flow Matching 学瞬时速度，粗步长数值积分在弯曲的边际流上有离散化误差；目标是从零训练一个单函数评估（1-NFE）的生成模型（p.1 摘要；p.3 §4.1）。作者把“平均速度”定义为瞬时速度在时间区间上的积分平均（p.3 §4.1 Eq.3）：

$$u(z_t,r,t)=\frac{1}{t-r}\int_r^t v(z_\tau,\tau)\,d\tau .$$

对 $t$ 求导得 **MeanFlow Identity**（p.4 Eq.5–6）：

$$u(z_t,r,t)=v(z_t,t)-(t-r)\frac{d}{dt}u(z_t,r,t),\qquad
\frac{d}{dt}u=v\,\partial_z u+\partial_t u .$$

`d/dt u` 是函数 $u$ 的雅可比与切向量 $(v,0,1)$ 的 **JVP**（p.4–5 Eq.7–8）。

**训练目标与 stop-grad**。令 $z_t=(1-t)x+t\epsilon$，条件速度 $v_t=\epsilon-x$（论文默认；p.5）。网络 $u_\theta(z_t,r,t)$ 最小化（p.5 Eq.9–11）：

$$\mathcal L(\theta)=\mathbb E\left\|u_\theta(z_t,r,t)-\operatorname{sg}(u_{\rm tgt})\right\|_2^2,\qquad
u_{\rm tgt}=v_t-(t-r)\big(v_t\,\partial_z u_\theta+\partial_t u_\theta\big).$$

- 没有教师—学生、没有预训练或蒸馏；是单网络从零训练，目标里的 $u_\theta$ 通过 **stop-gradient** 当作常数，避免对 JVP 二阶求导（p.5）。
- $t=r$ 时退化为标准 Flow Matching；默认仅 25% 样本取 $r\ne t$（p.7–8 Table 1a）。正确地解 JVP 是必要的：错切向量 `(v,0,0)` 的 FID 为 268.06，正确 `(v,0,1)` 为 61.06（p.8 Table 1b）。
- 训练实现用 `jvp` 一次；其“反向”只回传到输入，不回传参数，因此不增加参数梯度的高阶图；JAX B/4 上单 iter 0.045→0.052 s，约 16% 开销（p.16 §B.4；p.5 写 JAX 实现 <20%）。
- 步长采样：$(r,t)$ 先独立采样后重排为 $t>r$，默认 logit-normal(−0.4,1.0)、25% $r\ne t$（p.7 §4.3；p.14 Table 4）。采样 $z_r=z_t-(t-r)u_\theta(z_t,r,t)$，一步即 $z_0=\epsilon-u_\theta(\epsilon,0,1)$（p.5 Eq.12）。
- **Guidance**：不是采样时做 CFG，而是把 CFG 后的速度场 $v_{\rm cfg}=\omega v(\cdot|c)+(1-\omega)v(\cdot)$ 当作新 ground-truth 场，学其平均速度 $u_{\rm cfg}$（p.6 §4.2 Eq.13–19）；训练目标 $u_{\rm tgt}=\tilde v_t-(t-r)(\tilde v_t\partial_z u_\theta+\partial_t u_\theta)$，$\tilde v_t=\omega v_t+(1-\omega)u_\theta(z_t,t,t)$（Eq.18–19）。因此 1-NFE 即含 CFG。另有 $\kappa$ 混合类条件/无条件目标的改进（p.15 Eq.20–21）。

**架构**：不改 DiT block；把 $r,t$ 分别做位置编码、2 层 MLP 后相加（默认用 $(t,t-r)$ 条件），adaLN-Zero 保持（p.7 §4.3；p.14 Table 4）。

**数据/算力/结果**：ImageNet 256×256 从零训练（p.7 §5；p.14 Table 4）：DiT-XL/2 676M、240 epoch、batch 256，1-NFE FID **3.43**；2-NFE FID 2.20（p.9 Table 2）。XL+ 训练 1000 epoch。CIFAR-10 1-NFE FID 2.92（p.9 Table 3）。论文只致谢 Google TPU Research Cloud（p.10），**未给出 GPU/TPU 数量**；JVP 基准在 v4-8 TPU 上（p.16 §B.4）。

**局限/注意**：(i) 从零预训练规模，1-NFE 3.43 仍差于多步 SiT-XL/2+REPA 的 1.42（p.9 Table 2）；(ii) 论文没有 Limitations 章节；(iii) 默认输出 1-NFE，但 2-NFE 更高质量，说明一步并非无损；(iv) 只有图像类条件，未验证视频/文本到视频。

**官方代码/权重**：PDF 未给代码 URL。iMF 论文脚注 2 指认的 MeanFlow 公共代码是 <https://github.com/Gsunshine/meanflow>（JAX；iMF p.9 脚注 2；GitHub API 2026-12-20 显示 633★，“JAX implementation of MeanFlow”）。未在 PDF 中找到官方预训练权重链接；全部实验 from scratch。

---

## 2. Improved MeanFlow / iMF（imf_2512.02012.pdf）

**问题**：原始 MeanFlow 有两处问题：(i) 目标 $u_{\rm tgt}$ 依赖网络自己预测的 JVP，不是标准回归；(ii) CFG 尺度 $\omega$ 训练时固定，推理不能调。iMF 改为 v-loss 重参数化并把 guidance 变成显式条件（p.1 摘要；p.3 §4.1–4.2）。

**核心公式（p.3–5 §4.1 Eq.8–12）**：

$$V_\theta(z_t)\triangleq u_\theta(z_t)+(t-r)\operatorname{JVP}_{\rm sg}(u_\theta;v_\theta),\qquad
\mathcal L=\mathbb E\|V_\theta(z_t)-(e-x)\|_2^2 .$$

- 与原始 MF 目标数学等价，但回归目标变成网络无关的瞬时速度 $e-x$；$v_\theta$ 是边际速度估计，不再用高方差的条件速度 $e-x$ 做 JVP 切向量（p.4–5）。
- 实现 $v_\theta$ 两种方式：边界条件 $v_\theta=u_\theta(z_t,t,t)$（不加参数，w/CFG 6.17→5.97）；或训练时用辅助 v-head（共享主干、最后 8 层不共享，另加 Flow-Matching 辅助损失），w/CFG 6.17→5.68（p.7 Table 1a；p.9）。推理不用辅助头。
- **Stop-grad 仍保留**：$\operatorname{JVP}_{\rm sg}$ 对 JVP 输出截梯度，但它在 $V_\theta$ 内部而非目标内；作者说理论上非必须，实践上去掉会引入高阶梯度、更难优化（p.5）。
- **Flexible guidance**：网络输入增加 guidance 条件 $\Omega=\{\omega,t_{\min},t_{\max}\}$；$V_\theta(\cdot|c,\omega)\triangleq u_\theta(z_t|c,\omega)+(t-r)\operatorname{JVP}_{\rm sg}$（p.5 Eq.15）。训练目标 Eq.17：$v_{\rm tgt}=(e-x)+(1-1/\omega)[u_\theta(z_t,t,t|c,\omega)-u_\theta(z_t,t,t|\varnothing,\omega)]$（p.9 §A；Alg.2）。$\omega$ 与 CFG 区间分别编码；不同训练时长的最优 $\omega$ 会移动（p.5 Fig.4）。
- **架构**：用多 token **in-context conditioning** 取代 adaLN-Zero：每类条件复制成 token（class 8 个，时间、guidance、interval 各 4 个）拼到图像 token 序列（p.6 §4.3；p.9 Table 4）。B 模型参数 133M→89M（1/3 缩减），FID 4.57→4.09；再加 SwiGLU/RMSNorm/RoPE 到 3.82；640 epoch 到 3.39（p.7 Table 1c）。仍保留 zero-residual 初始化。

**数据/算力/结果**：ImageNet 256×256 从零训练；iMF-XL/2 610M，1-NFE FID **1.72**（800 epoch），iMF-B 89M FID 3.39（640 ep）（p.7–8 Table 2–3；p.9 Table 4）；默认 batch 256（消融）/1024，lr 1e-4，Adam(0.9,0.95)，10 epoch warmup（p.9）。JAX/TPU 实现，论文未报 GPU/TPU 数量；致谢 TPU Research Cloud（p.10）。无 Limitations 章节；仅在 ImageNet 类条件验证。

**官方代码/权重**：使用 MeanFlow 公共代码库 <https://github.com/Gsunshine/meanflow>（p.9 脚注 2）；GitHub 仓库 <https://github.com/Lyy-iiis/imeanflow> 的简介为“Official Implementation of iMF”（2026-12-20 GitHub API，374★）。PDF 未给权重链接，未核验到官方 ImageNet 权重。

---

## 3. AnyFlow 1.0（anyflow_2605.13724.pdf）

**问题**：一致性蒸馏学 $z_t\to z_0$ 的端点映射，多步采样时反复加噪会偏离 PF-ODE 轨迹，NFE 增加反而变差；AnyFlow 学任意时间区间 $(t\to r)$ 的 **flow map**，目标是 any-step video diffusion（p.1 摘要；p.3 Fig.2；p.5–6 §3.1）。

**核心公式与训练**：

1. **Flow map**：$f_\theta(z_t,t,r)\approx z_r$，$1\ge t\ge r\ge0$，边界 $f_\theta(z_t,t,t)=z_t$（p.5 Eq.2）。用平均速度表示 $f_\theta(z_t,t,r)=z_t-(t-r)u_\theta(z_t,r,t)$，训练目标仍是 MeanFlow 式 $\|u_\theta-\operatorname{sg}(u_{\rm tgt})\|^2$（p.5 Eq.3）。
2. **不计算 JVP，改用中心有限差分**：$\frac{d}{dt}u\approx[u(z_t+\delta_t v,\ r,\ t+\delta_t)-u(z_t-\delta_t v,\ r,\ t-\delta_t)]/(2\delta_t)$（p.6 Eq.4；实现 `compute_central_difference`，AnyFlow1.0 `trainer_wan_anyflow_pretrain.py` L235–251）。论文称只需两次前向且兼容 FSDP；原 JVP 在 FSDP 下难扩展（p.4 §2.2，p.5–6）。
3. **Stage 1 forward flow-map training**（p.7–9 §4.2.1；p.8 Alg.1）：
   - 插值时间条件 $g\cdot\mathrm{emb}(t)+(1-g)\cdot\mathrm{emb}'(r)$，$g=0.25$，$\mathrm{emb}'$ 从预训练时间嵌入初始化（p.8）。不是 zero-init（zero-init 会使 embedding norm 大、过饱和；p.15 Fig.11）。
   - 时间 $t,r$ 均匀采样后排序；默认损失时权 $w(t)=\mathrm{Beta}(2,1.5)$（p.14 Fig.10）。
   - **Guidance-fused prediction**：$u=\frac1g(u_c-(1-g)\operatorname{sg}(u_\varnothing))$，把 CFG 融进预测，测试时可不再两次前向（p.8 Eq.6）。
   - **自适应重加权**：50% 样本取 $t=r$；$w_{t,r}=1$（$t=r$），$=\mu_{t=r}/(\|\Delta\|^2+c)$（$t\ne r$）（p.9 Eq.7）。用边界损失尺度稳住已学好的瞬时速度。
4. **Stage 2 on-policy flow-map distillation**（p.9–10 §4.2.2；p.8 Alg.2；p.6 Eq.5）：从 Stage 1 checkpoint 出发，联合优化 forward flow-map 与 DMD。**Flow Map Backward Simulation**：采 inference 步数 $s$、梯度步 $t\sim U(1..s)$，$r=t-T/s$，依次
   $z_t=f_\theta(z_T,T,t)$，$z_r=f_\theta(z_t,t,r)$，$z_0=f_\theta(z_r,r,0)$（每段 **with grad**），再把 $z_0$ 在随机 $u$ 加噪，用 DMD 的 real/fake score 差回传（p.8 Alg.2；p.6 Eq.5）。论文强调梯度穿过整条链（p.10）。相对地，一致性 backward simulation 需要反复加噪且步数增多时更贵；在 16 步时 flow-map 反向模拟把训练时间从一致性方法的 93.8→53.1 s/iter（causal，−43.4%）和 96.6→51.2（bidirectional，−47.0%）（p.16 Table 5）。4 步时 flow-map 模拟反而贵 +15.7%/+22.5%。
   - 角色：学生 = 由预训练视频扩散初始化的 flow-map 网络；real-score 教师 = 冻结的预训练 Wan2.1 视频扩散（causal 设置用双向教师，p.6 §3.2）；fake score 辅助模型在学生的自 rollout 样本上训练（经典 DMD；p.6 Eq.5）。
5. **架构/模型**：Diffusers 版 Wan2.1；LoRA rank 256（p.12–13 §5.1）。causal 版基于 FAR：前 3 个 chunk 用标准 patchify kernel 2 全 token，其余用 kernel 4 压缩；chunk 大小首块 1、后续 3；训练时缓存复用 KV（p.10–11 §4.3）。

**数据/算力/结果**：256K 条 **Wan2.1-T2V-14B 合成的 prompt–video 对**，最多 81 帧 480×832（p.12 §5.1）。Stage 1：1.3B 6,000 iter、global batch 32、lr 5e-5；14B 4,000 iter、batch 16；Stage 2：800 iter、lr 2e-6；两阶段 LoRA r=256（p.12–13）。Table 5 的计时为 Wan2.1-1.3B、batch 16、**单节点 8×H100**（p.15–16）：forward 标准 FM 5.8（causal）/9.7（bidir）s/iter；+guidance 7.8/12.3；+有限差分 10.4/16.8；on-policy 4 步 53.1/51.2 s/iter。主结果（VBench Overall，p.12 Table 3）：AnyFlow-Wan2.1-T2V-1.3B 4-NFE **83.48**、32-NFE 83.96（rCM-1.3B 4-NFE 82.51）；14B 4-NFE **84.04**、32-NFE 84.10；AnyFlow-FAR-14B 4-NFE 84.05、32-NFE **84.41**；I2V 14B 4-NFE VBench-I2V **87.87**，与 Wan2.1-I2V-14B 50×2 NFE 的 87.71 相当（p.12 Table 4；p.1 摘要）。

**局限/注意**：(i) 依赖外部数据集（这里为合成数据）做 flow-map 训练，分布偏移可带来纹理更平滑（p.17 Limitations）；(ii) 核心结果是 VBench 自动指标，合成数据来自作为教师的 14B，本身有继承偏差；(iii) 在 1.3B 上 4→32 步并非每项都单调改善（Table 3 中 4 步 85.24→32 步 85.70 是 Overall），但 1.3B rCM 对照等有不同；(iv) 方法需要 fake score 与全链反传，显存/算力明显大。

**官方代码/权重（已核验）**：<https://github.com/NVlabs/AnyFlow>（Apache-2.0）含 `AnyFlow1.0/`：四个 trainer、`scheduler/scheduling_flowmap_euler_discrete.py`、12 个训练/测试 YAML、`demo.py`、LoRA 合并转换脚本；HEAD `4574824f...`（2026-12-20）；README 指向 Hugging Face 权重 `nvidia/AnyFlow-FAR-Wan2.1-{1.3B,14B}-Diffusers`、`nvidia/AnyFlow-Wan2.1-T2V-{1.3B,14B}-Diffusers`；HEAD 请求确认 `AnyFlow-Wan2.1-T2V-1.3B-Diffusers/model_index.json` 可下载。

---

## 4. AnyFlow 2.0（anyflow2_2612.05524.pdf）

**问题**：AnyFlow 轨迹监督在数据/噪声插值状态上做，DMD 分布在学生自己的状态上做，状态不对齐且大步长内 guidance 不足，仍有 diversity loss。AnyFlow 2.0 提出 **Distributional Trajectory Regression (DTR)**：在同一个 on-policy 学生查询状态上，同时做教师速度回归与分布匹配（p.1 摘要；p.4–5 §3.1）。

**核心组件与公式**：

1. **Continuous Curvature Head**（p.5–6 §3.2.1 Eq.1–2）：一次主干评估得到 $h_\theta=F_\theta(x_t,t,r,c)$；K 个速度基 $b_{\theta,k}=H_{\theta,k}(h_\theta)$，对任意 $q\in[r,t]$，
   $$v_\theta(q)=\sum_{k=1}^K\varphi_k(q)b_{\theta,k},\qquad
   x_\theta(q)=x_t+(q-t)\sum_{k=1}^K\bar\varphi_k(t,q)b_{\theta,k},$$
   其中 $\varphi_k$ 为固定三角基，$\bar\varphi_k(t,q)=\frac1{q-t}\int_t^q\varphi_k(s)ds$。$K=1$ 退化为线性步；配置 $K=128$、每个 transition 2 个 queries（p.7 Table 4）。查询复用同一次主干结果；推理可将输出投影按区间融合，不增加每步推理成本（p.6）。训练时主干共享，头部用小 LoRA/可训练参数。
2. **DTR 总目标**（p.6 Eq.3–5）：
   $$\mathcal L_{\rm DTR}=\mathcal L_{\rm VR}+\lambda_{\rm DM}\mathcal L_{\rm DM},\qquad
   \mathcal L_{\rm VR}=\mathbb E\left\|v_\theta(q)-v_\varphi(\operatorname{sg}[x_\theta(q)],q,c)\right\|_2^2,$$
   $$\nabla_\theta\mathcal L_{\rm DM}=\mathbb E\left[w_{\rm DM}\Big(\frac{\partial\tilde x_u}{\partial\theta}\Big)^\top \operatorname{sg}\big[s_\psi(\tilde x_u,u)-s_\varphi(\tilde x_u,u)\big]\right].$$
   教师查询状态被 detach（只通过 $v_\theta(q)$ 更新学生）；分布项保留对查询状态 $x_\theta(q)$ 的梯度，使查询回到教师分布。$\varphi$ = 冻结教师，$\psi$ = 辅助 fake score。Wan-T2V-14B 的 DM weight=1.0，fake-score warmup 200，student:fake 更新 1:1，学生/fake 均 LoRA r=256、lr 5e-5、1000 iter、global batch 16、AdamW β=(0.9,0.95)、16×GB200（p.7 Table 4）。
3. **Parameterized Fake Score + 局部重加噪**（p.8 §3.2.3 Eq.6）：对学生查询 $q$ 先做外推 $\hat x_0^{t,q}=x_\theta(q)-q\bar v_\theta(t,q)$，$\bar v_\theta=(x_\theta(q)-x_t)/(q-t)$；再加噪 $\tilde x_u=(1-u)\hat x_0^{t,q}+u\epsilon$，但限制 $u\in(r,t)$（当前学生步内）以减小外推误差。fake 模型 $v_\psi^{\rm fake}(\operatorname{sg}[\tilde x_u],u;t,q,c)$ 用速度回归训练到 $\epsilon-\operatorname{sg}[\hat x_0^{t,q}]$；它用连续曲率头以 $(t,q)$ 区分来源分布（Eq.6）。表 3 显示标准→局部重加噪 VBench 84.13→84.63，再加 parameterized fake score 到 85.02（diversity 略降，p.6 Table 3）。
4. **Causal 三阶段**（p.7 Table 5；p.8 Fig.5；p.9–10 §3.3）：沿用 Causal Forcing：Stage 1 训练 causal teacher（teacher forcing）；Stage 2 用 DTR 初始化 causal student（替代 ODE init）；Stage 3 用 asymmetric DMD 做 bidirectional refinement。SolarRenderer 流式渲染的设置：Stage 2 50 iter、Stage 3 350 iter，均为 16×GB200（p.7 Table 5）；文本用 Gemini-3.5-Flash 改写（p.7 Table 4）。

**结果**：4 NFEs，数据无关的双向蒸馏（p.9–14）：FLUX.1-Dev 12B GenEval 71.06、DPG-Bench 84.81、OneIG-EN 42.51（p.9 Table 6）；Wan2.1-T2V-14B VBench Overall 85.02（AnyFlow 85.06，rCM 84.81），但 diversity 比 AnyFlow 好（p.10 Table 7）；H3-T2VA-33B Overall 85.45（teacher 32 NFE 84.95；PDMD 85.72 仍更高，p.11 Table 8）；H3-Ref2VA-33B Overall 65.90（teacher 65.95，p.11 Table 8b）；Video World Model Orbia Overall 76.37 vs AnyFlow 72.41（p.13 Table 9）；Streaming Generative Rendering Gemini Elo 1404 vs causal SolarRenderer 1312，接近 4-NFE bidirectional SolarRenderer 1413（p.14 Table 10）。Table 1（p.4）：Linear head 4 NFE + VR MMD² 10.46、VBench 85.38；Linear+DTR 7.81、85.54；Curvature+VR 12.82、85.13；Curvature+DTR 7.24、85.72。**曲率头单独配 VR 反而比线性头差**。

**算力与局限**：所有主实验 16×GB200（p.10 §4.1；p.7 Table 4–5）。README 给的实际时长：FLUX.1-Dev ~3.4 h（3000 iter）、Wan2.1-14B ~8.0 h（1000 iter）、H3 Ref2VA ~53.6 h（1000 iter）。局限（p.14）：DTR 因需在线训练辅助 fake-score，训练成本高于纯 velocity regression；只系统评估 4-NFE，没有系统研究 1–2 NFE；作者还说明对比基线时部分 checkpoint 是按视觉人工挑选的（p.10 §4.1），存在选择偏差。Table 2 中纯 DM 的 diversity 明显下降（V-JEPA L2 从 3.54→2.26），说明不加轨迹约束的分布匹配会丢多样性（p.5 Table 2）。

**官方代码/权重（已核验）**：同一仓库 `AnyFlow2.0/`：`trainer_{flux1,flux3,wan,minmax_h3,minmax_h3_ref2va}_anyflow2.py`、连续曲率头模型文件 `transformer_*_anyflow2_model.py`、5 个训练 YAML、demo、Slurm 启动脚本；HEAD `4574824f...`。README 指向 Hugging Face **LoRA 集合** `dc-ai/AnyFlow2-LoRA-Collections`（FLUX.1-Dev、FLUX.3-Base、Wan2.1-T2V-14B、H3-T2VA-33B、H3-Ref2VA-33B 的 4-step `.pt`，已 HEAD 验证 Wan 文件 2.46 GB 可下载）和数据集 `dc-ai/AnyFlow2-Dataset`；没有 1.3B 版本。

---

## 5. FlashRender（flashrender_2609.03563.pdf）

**问题**：多步生成式重渲染（给定源视频 + 目标相机轨迹，生成 target retake）NFE 太高；粗采样时 **相机控制随采样步数改变**，是离散化误差的突出表现；作者假设并测量到，这种不一致来自/伴随更高的去噪轨迹曲率（p.1 摘要；p.4–6 §4.1–4.3；p.17 §B Eq.16）。

**三阶段训练**（p.4–6 §4.1–4.3；p.15–16 App.A）：

- **Stage 1：多步 FlashRender-MS + RETA**。从 Wan2.1-1.3B-CamCtrl 微调（隐式生成渲染，无显式点云）。架构：
  - 相机参数 → Plücker 射线 token 条件；源/目标视频 latent 在 token 维拼接，自注意力共享 3D RoPE，共享 target camera trajectory 的 RoCE；
  - 在源 latent 加逐帧相对位姿 $P_{\rm src}^{-1}P_{\rm tgt}$（p.4–5 §4.1）；
  - **RETA（Representation Transformation and Alignment）**：取中间层（第 8 个 DiT block，p.15）源视频表示 $x_{\rm src}=f_\theta(V_{\rm src})$，用轻量 3D 卷积 $h_\phi$ 投影；与 **冻结 VGGT 编码器**对 GT 目标视频提取、再经一层带相机 token 的 global self-attention 得到的特征 $y_{\rm tgt}=\operatorname{sg}(f_{\rm VGGT}(V_{\rm tgt}))$ 做逐 token 余弦相似度对齐（p.5 Eq.8）：
    $$\mathcal L_{\rm RETA}(\theta,\phi)=-\mathbb E\,\frac1N\sum_{n=1}^N\operatorname{sim}\big(h_\phi(x_{\rm src}^{[n]}),y_{\rm tgt}^{[n]}\big),\qquad \mathcal L_1=\mathcal L_{\rm CFM}+\lambda\mathcal L_{\rm RETA},\ \lambda=0.1.$$
    目标特征 stop-grad、VGGT 冻结；对齐分支需 GT 目标视频，是训练期几何/表示对齐，不是推理时新条件。论文报告 RETA 降低 50 步去噪轨迹曲率（p.5 Fig.3；p.17 Fig.8b）。Stage 1：20k iter，lr 1e-4，更新 relative camera pose encoding / self-attn / cross-attn，文本条件 dropout 0.1。
- **Stage 2：MeanFlow 微调**（p.5–6 §4.2 Eq.9–11）：
  - 插值时间条件 $\mathrm{emb}_{r,t}=g\,\mathrm{emb}_t(t)+(1-g)\mathrm{emb}_r(r)$，g=0.75（Eq.9）；
  - 用 Eq.4 的中心有限差分近似 JVP，$\delta_t$ 例 0.005；$\delta_t$ 位移 latent $z_t\pm\delta_t u_\theta(z_t,t,t|c)$（p.4 Eq.4；p.5–6）；
  - iMF 式 v-loss：$v_\theta(z_t,r,t)\triangleq u_\theta+(t-r)\frac{d}{dt}u_\theta$（Eq.10）；**CFG 烘焙进目标** $v_{\rm tgt}=(\epsilon-x)+(1-1/\omega)[u_\theta(z_t,t,t|c)-u_\theta(z_t,t,t|\varnothing)]$，$\omega=5$（Eq.11）；$\Delta=v_\theta-v_{\rm tgt}$，自适应权重 $w=1/(\|\Delta\|^2+C)$，$C$=目标 latent 维度，$\mathcal L_{\rm MF}=\operatorname{sg}(w)\|\Delta\|^2$，$\mathcal L_2=\mathcal L_{\rm MF}+\lambda\mathcal L_{\rm RETA}$；
  - 时间采样按 shift $s=5$ 的 $\sigma_i=s u_i/(1+(s-1)u_i)$ 取 $t=\max,r=\min$；额外 50% 取 $r=t$，10% 取 $r=0$（p.16 Eq.15）；Stage 2 20k iter，lr 3e-5，更新 timestep embedding、相对位姿编码、self/cross-attn。
- **Stage 3：固定 4 步 on-policy flow-map 蒸馏**（p.6 §4.3 Eq.12–14；p.8 Alg.2）：
  - 学生 = Stage 2 的 MeanFlow；教师 = Stage 1 的冻结多步模型（p.6；p.16：fake-score 从教师初始化并在学生自 rollout 上用 CFM 微调；Stage 3 学生和 fake-score 训练时不用 RETA）；
  - **用推理时相同 4 步 schedule** 生成 $(t_1,t_2,t_3)=(0.249,0.499,0.749)$（Eq.12），四段 $T^\theta$ 全部带梯度（Alg.2）；
  - 对自 rollout $\hat z_0$ 与真实样本 $x$ 在随机 $t$ 加噪，用 **冻结教师特征** $F_{\tilde\theta}$ 抽 $f_{\rm real},f_{\rm fake}$（Eq.13）；DMD 损失 Eq.7（real/fake score 差）；再加 **DMD2 式对抗损失**：$\mathcal L_{\rm GAN}=\mathbb E[\mathrm{softplus}(-D_\psi(f_{\rm fake}))]$，$\mathcal L_D=\mathbb E[\mathrm{softplus}(-D_\psi(f_{\rm real}))+\mathrm{softplus}(D_\psi(f_{\rm fake}))]$（Eq.14）；$\mathcal L_3=\mathcal L_{\rm DMD}+0.03\,\mathcal L_{\rm GAN}$；
  - Stage 3 5k iter，lr 1e-5；每 4 次 fake/discriminator 更新做 1 次学生更新（p.16）。

**数据/算力/结果**：MultiCamVideo + SynCamVideo；全部 81 帧、480×832；**8 张 RTX PRO 6000，global batch 8**，三阶段合计约 **两周**（p.15 App.A）。Stage 1 20k + Stage 2 20k + Stage 3 5k iter（p.15–16）。评测：DAVIS 50 源视频 ×10 目标轨迹=500 例；DyCheck；指标 VBench Aesthetic/Imaging、Dyn-MEt3R、MEt3R、TransErr/RotErr（p.6 §5.1）。Table 1（p.7）4-NFE FlashRender：Aesthetic 0.5182、Imaging 0.6654、Dyn-MEt3R 0.8571、MEt3R↓0.3071、TransErr↓0.0122、RotErr↓1.236；对照 FlashRender-MS（2×50-NFE）0.5214/0.6625/0.8491/0.3059/0.0143/1.486，ReDirector-FS 4-NFE 0.5038/0.6437/0.8351/0.3492/0.0179/1.746，NeoVerse 4-NFE Imaging 0.6715（比 FlashRender 高，p.7 Table 1）。生成耗时 0.2 min（4-NFE）vs 6.5 min（多步 2×50-NFE），单 B200、480×832 测（p.1；p.7 Table 1）。消融（p.8 Table 2）：去 RETA、去 Stage 2 或 Stage 3 都变差；DMD2、DFD 替代 Stage 3 也更差；Stage 3 用 AnyFlow 式 $\mathcal L_{\rm DMD}+\mathcal L_{\rm MF}$ 不如 $\mathcal L_{\rm DMD}+\mathcal L_{\rm GAN}$（p.18 Table 4）。

**局限/注意**：p.20 §C.4 明确说 2-NFE 时性能显著下降，MeanFlow 在极低预算下缓解离散化误差的能力不足，也限制后续 on-policy 蒸馏；动态物体定位仍差于 4D 重建方法。训练数据要求大而多视角（两个数据集，81帧 480×832），全流程约两周 8 卡。评测主要是 DAVIS/DyCheck 生成质量与相机几何，非驾驶自车多视角/遮挡场景。

**官方代码/权重（已核验）**：<https://github.com/byeongjun-park/FlashRender>（Apache-2.0，HEAD `fb8ac6b2...`，2026-12-20；19★）包含完整 `train.py`、`train_meanflow.py`、`train_onpolicy.py`、`inference.py`、`evaluate.py`、VGGT 代码、`configs/base.yaml`、数据集与特征脚本；README 给 `torchrun --nproc-per-node=8` 三阶段命令。Hugging Face `byeongjun-park/FlashRender` 提供三份 checkpoint：`epoch_20.safetensors`（1.54 GB）、`meanflow_epoch_20.safetensors`（1.58 GB）、`onpolicy_epoch_5.safetensors`（1.66 GB），HEAD 均 200（2026-12-20）。`download_model.py` 可下基础模型。

---

## 6. 与 DriveRender 官方 Eq.9/10、本地 V15/V21 的逐项对照

| 维度 | DriveRender 官方（paper.pdf） | AnyFlow 1.0 / 2.0 | FlashRender | 本地 V15 / V21 |
| --- | --- | --- | --- | --- |
| 基本目标 | 多步视频扩散 → 少步自回归驾驶新视角渲染 | 任意步视频扩散 flow-map | 4 步相机控制隐式渲染 | 官方 1.3B 两步推理；V21 线性头一步 |
| 一步监督信号 | **PSR Eq.9**：$v_j^*=(z^{\tau_j}-z^T_{j,2})/(\sigma_{\tau_j}-\sigma_{\tau_{j+1}})$，学生一步 MSE 回归冻结教师两步净位移；端点由嵌套 schedule 对齐（paper.pdf p.5 §3.4；p.13 App.B.2 Eq.9；p.13–14 App.C） | MeanFlow 平均速度 + 中心差分（AnyFlow1 Eq.3–4）；AnyFlow2 连续曲率头 + DTR（Eq.1–6） | Stage2 同 iMF v-loss + 有限差分（Eq.4, 9–11）；Stage3 固定 4 步 DMD+GAN | V15 无训练，两步 1→5/6→0；V21 在冻结两步主干特征上拟合线性岭回归残差头 |
| 教师/学生 | 前一 checkpoint 为冻结教师，学生由教师权重初始化；相同场景条件 + GT 历史；主链 32→16→8→4→2→1（p.5；p.13） | Stage1 用 14B 合成数据；Stage2 学生 flow-map，real score=冻结预训练视频扩散教师，fake score 辅助 | 学生=Stage2 MeanFlow；教师=Stage1 多步（也初始化 fake score）；判别器接冻结教师特征 | V15 教师=官方 1.3b_2step；V21 教师用教师历史和自己的学生历史两个续窗头，学生主干与教师完全相同 |
| Stop-grad / 反传 | Eq.9 对目标 stop-grad 做 MSE。Eq.10 用 detached 目标 $\tilde z-g_{\rm DMD}$；**生成历史窗口间 detach**，只对选中窗口的 exit-step 保留梯度（paper.pdf p.13 App.B.2；`paper.txt` L1274–1285） | MeanFlow/AnyFlow flow-map 对 `u_tgt` stop-grad；AnyFlow1 有限差分目标 stop-grad；Stage2 **反向模拟全链带梯度**（AnyFlow p.8 Alg.2；p.10） | Stage2 对 `dudt` stop-grad、对 `vtgt` stop-grad；Stage3 全 4 步带梯度，fake score 对输入 stop-grad | V21 纯岭回归闭式，无梯度反传、无 stop-grad 技巧 |
| JVP / 曲率 | **不显式用 JVP**；Eq.9 是有限差分的净位移速度，无需两时间条件 | AnyFlow1 明确用有限差分替代 JVP（Eq.4）；AnyFlow2 用 K=128 连续曲率头显式建模步内速度变化 | 有限差分（δt≈0.005，Eq.4）+ iMF v-loss；RETA 降低轨迹曲率 | 无 JVP、无曲率头；V21 只是每窗口输出残差权重 |
| 分布匹配 | **Eq.10 rollout DMD**：取学生自回归 rollout 的 S=3 连续窗拼 15 个 latent；冻结双向教师与辅助去噪器 $\phi$ 预测 clean latent $\hat z_\psi,\hat z_\phi$；$g_{\rm DMD}=(\hat z_\phi-\hat z_\psi)/\mathrm{mean}(|\tilde z-\hat z_\psi|)$，学生回归 detached $\tilde z-g_{\rm DMD}$；辅助去噪器在学生 detached 输出上用 FM 单独训练（p.13 App.B.2；p.13–14 App.C：400 iter，2e-6，5 次 aux/1 次生成器，aux warmup 200） | AnyFlow1 Stage2 DMD 用 real/fake score 差（Eq.5）+ 全链反传；AnyFlow2 DTR 在同一查询状态加 $\lambda_{\rm DM}$ score 差项 + parameterized fake score（Eq.3–6） | Stage3 DMD（Eq.7）+ DMD2 式 GAN（Eq.13–14，λ=0.03）；每 4 次 fake/disc 更新 1 次学生 | V21 明确 **没有用 DMD**；V13/V16 早期本地 DMD 试验未得到稳定收益（见 V15/V16 文档） |
| Guidance | 先联合 text+geometry guidance 蒸馏 800 步（w_text=2.0,w_g=1.5，3 次教师评估→1 次学生）；后期仍可从冻结教师获取条件 | AnyFlow1 把 guidance 融进预测 $u=\frac1g(u_c-(1-g)\mathrm{sg}(u_\varnothing))$；AnyFlow2 教师 guidance=5（Wan） | Stage2 把 CFG 烘进 $v_{\rm tgt}$，ω=5；Stage1 多步用 CFG=5 | V15 固定作者提示；V21 用带源参考两步教师做对齐实验的监督 |
| 时序/自回归 | 自回归窗历史、几何投影+参考图，Eq.10 用生成历史暴露累积误差 | 单向因果版本用 KV cache/FAR；双向版本无自回归；Eq.10 无对应实现 | 单次双向目标视频 retake；无自回归 | 5 latent 窗；首窗 17 帧、续窗 20 帧；V21 区分首窗/续窗头 |

### 6.1 Eq.9 PSR 与 MeanFlow/AnyFlow 平均速度的关系

- DriveRender 的 Eq.9 本质上就是一个**给定教师两步 Euler 数值解的有限区间平均速度**：$(z^{\tau_j}-z^T_{j,2})/(\sigma_{\tau_j}-\sigma_{\tau_{j+1}})$。与 MeanFlow 的平均速度定义在代数上同型，但 DriveRender **不需要**对 $u_\theta$ 求 $t$ 的导数、不需要 JVP/有限差分、不需要两时间嵌入；因此 PSR 的实现和显存门槛比 MeanFlow/AnyFlow 低一个量级。其代价是每一步都要教师**两步前向**生成训练目标，且只监督一个固定短区间，不是连续 flow map（paper.pdf p.13 §B.2；`docs/official/paper-reading.md` §3.4–3.5）。
- DriveRender PSR 的渐进链在附录只给了 “32,16,8,4 each 1,000 steps” 和最终 400 步 DMD；**2→1 阶段的训练步数没有报**（paper.pdf p.13–14 App.C；`paper-reading.md` §9 也标了这个缺口）。本地不要引用不存在的 2→1 预算。
- Eq.10 的 rollout DMD 与 AnyFlow 的 on-policy DMD 都使用自生成样本的 real/fake score 差，但 DriveRender 版本针对驾驶 NVS 做了三处简化：① 监督对象是 3 个连续窗拼成的 15-latent 段（S=3），不是全轨迹；② 冻结**双向**教师能看到整段与场景锚点（投影/参考），因此只需段级联合评估；③ 只对选中窗口的 exit-step 评估保留梯度，**生成历史窗间 detach**（`paper.txt` L1279–1285）。这比 FlashRender Stage 3 的全 4 步反传 + GAN 轻，也更贴近我们可复制的“段级教师 + 学生历史”结构。
- 但 Eq.10 仍需要冻结教师、辅助去噪器及其独立训练，且教师必须是双向教师（原版 1.3B 两步不是双向 teacher 角色；若用它当 Eq.10 教师，只能得到弱得多的监督）。在 12 GB 上 trainer 侧至少要容纳 teacher、student、aux denoiser 三套前向/激活中的一部分；用本地 1.3B 完整权重直接做 Eq.10 不现实。

### 6.2 本地 V15 / V21 的定位

- **V15**：不训练新权重；原版 `1.3b_2step.safetensors`（951 个 DiT 张量）+ 作者固定提示 + 完整条件；Euler 时间表 1→5/6→0，两步；可显式 `--refs` 加输入前摄/宽前摄参考。它是对齐基准和两步画质上限（`docs/versions/V15.md` §结论与选择、§逐项对齐范围）。V15 文档记录强行一步 LPIPS 0.2432 / MAE 28.89，两步 0.2405 / 23.39（旧六路投影；同 seed/条件）。三步步数、不同几何不是同一验证条件，不要混用。
- **V21**：冻结原版 1.3B 两步主干；只拟合 **三个线性岭回归速度残差头**：首窗头、教师历史续窗头、学生历史续窗头。两条跟车路线×六个种子、每个头 12 组 → 共 **36 组、1,200 行特征**；学生历史来自拟合过同一训练集合的首窗头；续窗教师与对应学生用相同历史；增量直接加到原权重。**没有 DMD，没有更新主干**（`docs/versions/V21.md` §这次改了什么）。结果：三条行程等权全一步 RGB 误差 V20 16.06→V21 15.46，但品川首窗 16.00→16.22；计时 V21 4.136 s vs V20 4.148 s（37 帧 320×192，热模型），首帧反而多约 5 ms，不能判为稳定提速（`V21.md` §本轮结论）。V21 还显示 V21 一步接两步 13.43 MAE 优于纯 V21 一步 15.98（对官方口径），说明一步头并未完全替代两步。
- **V9/V10** 提供过本地可训练性的直接证据：冻结前缀、缓存最后一层 FFN 输入，只训练 266,304 个参数（rank-16 低秩 FFN 更新 + 输出层），60 个窗口、840 次 AdamW 更新，单卡 3060 训练峰值仅 3,097/2,939 MiB、用时 114.4/101.3 s（`docs/versions/V9-V10.md` §训练与网络）。这是现实可行的“冻结主干 + 小模块”路线，不是全模型 JVP/flow-map 训练。

---

## 7. RTX 3060 12 GB + 有限数据：能做什么、不能做什么

### 7.1 现实可做

1. **保持 V15/V21 的冻结主干 + 预计算特征 + 小型输出头**。这已被本地反复验证（V9/V10 排 16 LoRA 量级；V21 岭回归 36 组）。优先做数据/验证协议而不是增加参数：按路线划分训练/留出，匹配首窗与续窗分布；V21 的“学生历史头用学生历史训练”已验证必要性。
2. **把 Eq.9 当作监督头目标做最小实现**，而不是复刻完整 PSR：
   - 对一批真实训练窗，用冻结的 1.3B 两步（本地已有）从同一 $z^{\tau_j}$ 生成两步终点 $z^T_{j,2}$，按官方 schedule 得分母 $\sigma_{\tau_j}-\sigma_{\tau_{j+1}}$，得目标速度 $v_j^*$；
   - 用缓存的主干特征拟合 **线性岭残差头**（V21 风格）预测 $v_j^*$；保持固定条件、固定历史、固定噪声；对留出路线比较它和 V21 现有端点目标。
   - 这是“固定两步教师 + 输出头的 PSR-target 回归”，不是论文的完整 PSR（不更新主干、不做 32→1 链、没有真 GT latent 加噪到每个 $\tau_j$）；结论只能作方向性证据。论文的 Eq.9 目标从 GT target latent 在 $\tau_j$ 加噪，教师再去噪两步；我们若没有 GT latent，可用真实窗或现有可重建的窗，需明确这是弱化版。
   - Eq.9 不要求 JVP、不要求额外时间嵌入、不要求概率流场教师。生成 teacher 两步 endpoint 可以**离线缓存**，这是 3060 条件下最可行的 PSR 迁移。
3. **低秩/非线性输出头小范围试探**（2 层 MLP、低秩基质、少量基函数）：AnyFlow 2.0 的 Table 1 提醒：纯 VR 下把线性头换成 128 基曲率头，MMD² 10.46→12.82、VBench 85.38→85.13，反而更差；必须搭配分布匹配才 85.72。我们只有 1,200 行、少量路线时，加容量先验上更可能过拟合。若要试，先从 1–4 个基/小 hidden 开始，严格留出路线，不直接上 128 基。
4. **把 FlashRender 的“步间一致性/曲率”诊断当作零成本体检**：对同一背景/同一 source-target 条件，比较 1/2/4/8 步或不同调度下的输出差异、轨迹曲率（Eq.16 思路），先确认我们的瓶颈是“两步教师端点监督不足”还是“条件本身随步数漂移”。若教师本身步间不一致，训练学生去匹配它只会固化问题。
5. 若要做一点 on-policy 信号：优先复用 Eq.10 的“生成历史窗间 detach、只选 1–3 个窗段级监督”的结构。V21 已经是把训练历史换成学生历史的极简 on-policy 近似；先扩大其数据覆盖，再考虑 fake-score。不要在没有稳定辅助去噪器时直接引入 DMD。

### 7.2 很可能必须多卡/大数据/全模型训练

- **MeanFlow / iMF 的完整训练**：从零 ImageNet 级预训练，batch 256–1024、600M 级 DiT、800 epoch 级；JVP（或有限差分）要常驻主干激活与二阶计算图。论文无视频结果；其目标也不是给冻结网络只换头。3060 上不现实。
- **AnyFlow 1.0 Stage 1/2**：需要给 Wan2.1 增加 $r$ 条件、LoRA r=256、对每步做骨干 $t\pm\delta$ 两次额外评估、256K 合成 480×832 81 帧视频；单是 Stage1 batch 16–32 的 global batch 与 8×H100 计时已说明规模。3060 12 GB 即使 LoRA + 梯度检查点也很难容纳 480×832×81 帧的反传，更不用说 on-policy 全链反传和 fake score teacher。
- **AnyFlow 2.0 DTR**：16×GB200，14B–33B，连续曲率头 + fake score + 分布匹配，README 最短 FLUX 也要约 3.4 小时 16×GB200；其 Table 1 表明没有分布匹配时曲率头无益。只可借“linear vs curvature head 的容量问题”做小规模冻结头消融，不能借其完整训练配方。
- **FlashRender**：8×RTX PRO 6000 ×约两周，81帧 480×832，三个 1.3B 级模型角色（student、teacher、fake-score+discriminator 的特征），还要 VGGT 特征和 20k+20k+5k iter。RETA 需要 GT 目标视频特征；本地驾驶数据是否具备多视角、多轨迹、逐帧对应、文本标注及计算预算均不匹配。完整复刻不现实。
- **DriveRender 官方三阶段**：1595 段、78,876 增广序列，1.3B 与 14B 模型，Stage1 两分辨率 20k+10k、guidance 800、PSR 4×1000、DMD 400 iter，且没报 GPU 数。我们的 V21 只覆盖极小子集，不能声称复现任何官方蒸馏阶段。

### 7.3 不要盲目照抄的点

- **不要因“MeanFlow/flow map 名称”就直接上 JVP/有限差分**：MeanFlow Table 1b 显示错误 JVP 切向量让 FID 从 61 崩到 268；AnyFlow/FlashRender 都是因为大模型 FSDP/显存才改用中心差分（并且要同时改 guidance 在 $t\pm\delta$ 处的处理）。本地固定两步教师已能提供干净的 Eq.9 目标，先做这一步，比手写 `torch.func.jvp` 稳得多。
- **不要把 CFG 直接烘进目标而不监控 $\omega$**：iMF p.5 Fig.4 显示最优 $\omega$ 随训练时长/NFE 移动；MeanFlow 固定 $\omega$ 是为单 NFE 特设的妥协。我们的 V15 固定提示、两步参考；若把 guidance 烘进一步头，必须单独验证不同 $\omega$ 在留出路线上的表现，而不是默认越大越好。
- **不要只看曲率头/更大输出头**：AnyFlow 2.0 的 Curvature+VR 在没有分布匹配时比 Linear+VR 差（Table 1）；FlashRender 的 RETA 才是降低曲率的前提，单改 MeanFlow 没有相机步间一致性时 Stage 2/3 收益有限（FlashRender Table 2 的 w/o RETA 与 w/o MeanFlow 消融）。在我们的系统里“几何条件/源参考/历史分布”是否已经稳定，应先行验证。
- **不要在没有 fake score、足够样本与教师类型匹配时做 DMD**：AnyFlow/FlashRender 的 DMD 都需要训练辅助模型，AnyFlow 2.0 的 DM-only 明显丢多样性（Table 2）。DriveRender Eq.10 的 teacher 是冻结**双向**教师，且段级几何锚点；本地原版一步网络不是双向教师。V13/V16 本地 DMD 已给过负面/不稳定证据（V15 文档：两步学生并不保证在 σ=5/6 正确；V16 对齐新教师后 DMD 的 LPIPS 好但多数帧 MAE 更差）。不要把“用了 DMD”当成收益证据，必须做同 seed、同协议 A/B。
- **不要把“冻结主干线性头”当 1-NFE 免费加速**：V21 计时说明 4.136 vs 4.148 s，首帧还慢约 5 ms；瓶颈包含条件处理/VAE/去噪/回传，NFE 从 2 降到 1 的收益被其他开销吃掉。任何蒸馏方案应先测端到端，包括条件预处理、VAE、回传与模拟延迟，而不是只报 DiT NFE。
- **不要把论文的定量 VBench/DAVIS 指标与我们 320×192 的跟车结果直接横比**：任务是不同数据（Wan T2V、DAVIS retake、DriveRender 自回归驾驶 NVS）；本地表是相对官方两步的 MAE/LPIPS，不能与 VBench Overall / FID 直接比。

---

## 8. 可执行的最小试验清单（3060，按优先级）

1. **固定评估协议**：沿用 V15 两步+源参考作为教师/画质上界，三路线等权+每路线多 seed；主表区分首窗/续窗、对官方 MAE、边缘 F1、耗时。保持 V21 的留出路线不参与拟合。
2. **缓存与基线**：对每条训练窗，缓存当前 V15 特征的 shape、原输出、两步教师中间 latent $z^{1}$ / $z^{5/6}$ / 终点、以及两窗历史特征。确认现有 V21 特征矩阵与 1,200 行可复用（不重训主干）。
3. **Eq.9-target 线性头**：用同一个 $z^{\tau_j}$ 配冻结两步教师，计算 $v^*=(z^{\tau_j}-z^T_{j,2})/(\sigma_j-\sigma_{j+1})$；拟合线性岭头（或 rank-8 低秩残差）与 V21 endpoint 头，在留出路线比较。用 2–3 个 seed 检查方差，报告参数量/拟合时间/峰值显存。
4. **小容量非线性头**：2 层 MLP 或 2–4 个三角基曲率头，控制参数量（对比 V9/V10 的 266k 规模），看是否改善边缘/动态区域；若不如线性，记录失败并停止。
5. **诊断项（不做训练）**：对同一窗比较 1/2/4 步和不同截断的潜变量差异，计算局部轨迹曲率（FlashRender Eq.16 思路）；若条件/几何步间漂移主导，先修几何或条件，而不是继续换蒸馏损失。
6. **只在这些都通过后**：再评估缓存前缀 LoRA（V9/V10 式）加 Eq.9 监督是否能超过岭回归头；完整 Eq.10 DMD/MeanFlow/AnyFlow/FlashRender 训练不列入 3060 近期路线。

---

## 9. 主要引用与核验记录

**本地 PDF（页码—定位）**
- `meanflow_2505.13447.pdf`：p.3–6 §4.1 Eq.3–12；p.6 §4.2 Eq.13–19；p.7 §4.3；p.8 Table 1；p.9 Table 2–3；p.10 致谢（TPU）；p.14 Table 4；p.16 §B.4。
- `imf_2512.02012.pdf`：p.3–5 §4.1 Eq.8–12、Alg.1；p.5 §4.2 Eq.15–17；p.6 §4.3；p.7 Table 1；p.8 Table 2–3；p.9 Table 4、脚注 2、Alg.2；p.9–10 §A。
- `anyflow_2605.13724.pdf`：p.1 摘要；p.3 Fig.2；p.5–6 §3.1 Eq.1–5；p.7–9 §4.2.1、Alg.1、Eq.6–7；p.9–10 §4.2.2、Alg.2、Eq.8；p.12 §5.1、Table 3–4；p.15–16 Table 5；p.17 Limitations。
- `anyflow2_2612.05524.pdf`：p.1 摘要；p.4 Table 1；p.5–6 §3.2.1 Eq.1–2；p.6 §3.2.2 Eq.3–5、Table 3；p.7 Table 4–5；p.8 §3.2.3 Eq.6；p.9–14 Table 6–10；p.14 Limitations。
- `flashrender_2609.03563.pdf`：p.1 摘要；p.3–4 §3 Eq.1–7；p.4–5 §4.1 Eq.8；p.5–6 §4.2 Eq.9–11；p.6 §4.3 Eq.12–14；p.7 Table 1；p.8 Table 2；p.9 Table 3；p.15–16 App.A、Alg.1–2、Eq.15；p.17 §B Eq.16；p.18 Table 4；p.20 §C.4。
- `paper.pdf`（DriveRender）：p.5 §3.3–3.4；p.7 Table 2（H20 计时）；p.12–13 App.B.1–B.2（Eq.9 Eq.10）；p.13–14 App.C（800/4×1000/400、5 aux:1 gen、200 warmup）。本文件另参照 `docs/official/paper-reading.md` 与 `docs/official/paper-facts.json` 的定位。
- 本地基线：`docs/versions/V15.md`（两步默认、1→5/6→0、无新权重）；`docs/versions/V21.md`（三个线性头、36 组/1,200 行、计时结论）；`docs/versions/V9-V10.md`（266,304 参数、60 窗、840 更新、约 3 GB 峰值）。

**Web（2026-12-20 核验）**
- <https://github.com/NVlabs/AnyFlow>：仓库 639★、Apache-2.0、HEAD `4574824f514fbd34db6e67e4e80ba52dd31e254c`；`README.md`、`AnyFlow1.0/README.md`、`AnyFlow2.0/README.md`；文件树内含 `AnyFlow1.0/anyflow/trainers/trainer_wan_anyflow_pretrain.py`（`compute_central_difference` L235–251、guidance-fused L292–300）与 `AnyFlow2.0/anyflow/trainers/trainer_wan_anyflow2.py`（`distribution_loss` L237–248、`fake_loss` L250–254、`curve` / `query_timesteps` L157–216）；1.0 权重 `https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers` 的 `model_index.json` HEAD 200；2.0 LoRA 集合 <https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections>（Wan2.1-T2V-14B 的 4-step `.pt` HEAD 200，2,460,773,611 B）；数据集 <https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset>。
- <https://github.com/byeongjun-park/FlashRender>：19★、Apache-2.0、HEAD `fb8ac6b21a80e3d3befc9a0b664648b791e6ee75`；`README.md`、`configs/base.yaml`、`train.py`、`train_meanflow.py`、`train_onpolicy.py`、`vggt_alignment_loss.py`、`inference.py`；`https://huggingface.co/byeongjun-park/FlashRender` 三个 safetensors HEAD 200（1,543,319,280 / 1,582,672,592 / 1,657,823,568 B）。
- MeanFlow 公共 JAX 实现：<https://github.com/Gsunshine/meanflow>（iMF p.9 脚注 2；GitHub API 633★）；iMF 官方仓库：<https://github.com/Lyy-iiis/imeanflow>（GitHub API 简介“Official Implementation of iMF”，374★）。两者权重未在 PDF 中给出链接，未核验到官方权重。
