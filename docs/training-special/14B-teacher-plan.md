# 14B 当教师：可行性调研与在开发机执行的方案

日期：2026-12-21。结论先行：**官方确实发布了 14B 的 1/2/4-step 权重；若只选一个教师候选，优先测 `14b_4step`（默认 sampler=dmd），其次用 `14b_2step` 做成本对照，不用 `14b_1step` 当教师首选。**但论文上的 14B 优势不能直接当作我们 V15+refs / 跟车视角的结论，必须先做同条件教师 bake-off，再决定是否用它生成蒸馏目标。**RTX 3060 12GB 不参与 14B 前向；教师在大显存开发机上离线生成 endpoint/velocity 缓存，学生 1.3B 仍在 3060 上训练。**

## 1. 已核实的官方 14B 资产（2026-12-21）

来源：[官方仓库](https://github.com/XUjiayi777/DriveRender) commit `1179cbdd0229e3dc89946d66f1fa25508086a627`；[Hugging Face `jxugl777/DriveRender`](https://huggingface.co/jxugl777/DriveRender)，repo revision `2bf753832547b2f66eebcdae7bf3099f6dc4fbe8`（HF API，lastModified 2026-12-18T02:23:38Z）。文件大小来自 HF API `siblings[].size`，不是本地估算。

| HF 文件 | 大小（字节 / GB） | 官方 `models.json` 配置 | 官方 README | 当教师候选 |
| --- | ---: | --- | --- | --- |
| `14b_4step.safetensors` | 30,699,855,856 / **30.70 GB** | 14b → sampler **dmd** / 4 steps | 已列，支持 | **首选画质教师候选** |
| `14b_2step.safetensors` | 30,699,855,856 / **30.70 GB** | 14b → sampler **dmd** / 2 steps | 已列，支持 | 成本/收益对照；可用第二教师候选 |
| `14b_1step.safetensors` | 30,699,855,856 / **30.70 GB** | 14b → sampler **dmd** / 1 step | 已列，支持 | 不作为首选教师；作为 1-step 画质下限参照 |
| `1.3b_2step.safetensors`（已有） | 2,987,079,232 / 2.99 GB | 1.3b → sampler euler / 2 steps | 已列 | 当前 V15 权重 |

三个 14B 文件是独立权重（HF blob id 不同），不是一个权重从 4 step 卸载成 2/1 step。官方 `model_configs.py`：14b = DiT `dim=5120, ffn_dim=13824, num_heads=40, num_layers=40`；1.3b = `dim=1536, ffn_dim=8960, num_heads=12, num_layers=30`。相同的 Wan2.1 VAE、UMT5 文本编码器/tokenizer。权重为 BF16 文件（30.70GB ÷2 bytes≈15.35B 元素，包含模型存储的全部张量，不等同“恰好14B参数”）。**官方仓库只有推理代码；没有训练代码/权重训练数据；`--sampler dmd` 只是 14B 推理采样器，不是可训练的 DMD。**

> 注意：`driverender/configs/models.json` 还登记了 `1.3b_4step.safetensors`，但当前 HF 仓库没有该文件，README 也只列 1.3b 2-step；不能把本地其他来源的 1.3b4 当做官方已发布权重。14B 三个步数在 HF 与 README 均已列。

官方 README 同时明确：DriveRender 尚未在 RealityView 数据上大规模训练，发布的权重与 RealityView 结果应视为 **early preview**。所以 14B 的论文得分并不自动等于我们的跟车新视角结果。

## 2. 14B 是否“更好”？先把证据分层

### 2.1 论文给的支持信号

DriveRender 论文 Table 2（H20、121帧、不含VAE解码的计时口径）报告的通用质量：

| 官方权重 | NFE | FID ↓ | FVD ↓ |
| --- | ---: | ---: | ---: |
| 1.3B 2-step | 2 | 16.84 | 159.86 |
| 14B 1-step | 1 | 23.72 | 219.28 |
| 14B 2-step | 2 | 18.61 | 183.70 |
| **14B 4-step** | 4 | **14.88** | **135.89** |

所以从作者报告看：**14B-4step 是明显最强的画质候选；14B-2step 并没有比 1.3B-2step 更好（FID/FVD都略差），14B-1step 更差。**不能笼统说“14B 都比 1.3B 好”，必须是4步的14B才值得当画质教师。

### 2.2 但我们的“V15”不是论文的 1.3B2 原样

我们 V15 是官方 `1.3b_2step` + 固定黑车提示 + 源参考 + 自己的日本六路几何（320×192）；第一轮 Q3 已经在真实前摄上比原 V15 再降约5%–6%，Q6–Q8（80步）再降到约12%–15%；S4 把 Q6 教师收益传到 1.3B 一步，真实前摄接近 Q6 两步。**因此教师候选不是简单的“14B vs 原 V15”，而是“14B4 / 14B2 vs 已训练 Q6–Q8 / V15+refs”。** 如果 14B4 在**我们的输入、参考条件、同 seed** 上不能赢 Q6/V15，就没有必要用它。

### 2.3 教师好 ≠ 学生一定好：容量与轨迹鸿沟

- 14B 有约 10× 的 DiT 参数/权重字节；14B4 对 V15 两步又是 2× NFE，粗略 10–20× 教师推理代价（需实测）。
- 14B 是独立的 few-step 蒸馏权重（DMD sampler），不是“同一轨迹的4步教师”。它的多步路线由 dmd 采样器与随机重加噪定义；不能直接把它当作可任意查询 σ 的确定性连续流教师，也不能假设 `14b_1step/2step/4step` 是互相嵌套的轨迹。
- **最稳妥的传递目标仍是我们已跑通的 Eq.9 最后一级 2→1 endpoint PSR**：冻结 14B4 教师，对同初始噪声 `ε` 生成 clean endpoint `z_T0`；1.3B 学生从 `ε` 一次预测 `v*=(ε−z_T0)/(1−0)=ε−z_T0`。这只需要教师的最终 clean endpoint，不依赖 DMD 的中间重加噪，也不需要 fake score、aux denoiser 或 JVP。
- 学生 1.3B 的容量可能吃不下 14B 的全部细节；如果 S5 endpoint MSE 下降但真实前摄/跟车成片不升，说明教师提升未转化为学生可学收益。**只有学生独立指标改善才算“14B 教师有用”。**

## 3. 算力/显存/磁盘的现实账

| 项目 | 账 | 建议 |
| --- | --- | --- |
| 14B 权重 | 每个 **30.70GB** BF16；4-step+2-step = **61.4GB**；三个全下92.1GB | 先只下 `14b_4step`；需要对照再下 `14b_2step`。留足 HF 缓存/临时空间，建议≥100GB空闲磁盘 |
| 其他必需模型 | 同一个 Wan2.1 VAE、UMT5-XXL 文本编码器/tokenizer（与1.3B相同，可复用已有） | 官方 README 的公共依赖先准备好；不要重复下载 |
| 推理显存 | 权重之外还有文本编码器、VAE、激活/CUDA Graph/编译缓存 | **80GB单卡最稳**（A100/H100）；48GB 卡需关闭/减少 graph/compile 等优化实测；40GB危；24GB（3090/4090）装不下BF16 14B；3060 12GB 明确不行 |
| 多卡小显存 | 官方主要是单卡路径；朴素 device split/CPU offload 可能改变速度并增加失败面 | **不推荐用多张24GB做教师**；优先租/用单张48–80GB，或80GB+ |
| 训练 14B | 全参数 AdamW 远超30GB权重本身（+梯度+FP32一/二阶）；LoRA 还需长序列激活 | **不训练 14B**。14B只当冻结教师；能做的是训练 1.3B 学生 |
| 学生训练 | 本机已实测：S1 rank16 最后10块 6.31M 参数、峰值6.37GB；Q6 rank8 最后4块 1.26M、4.44GB | 3060只跑1.3B学生；把14B生成的目标缓存拷回3060，训练预算与现有S1/S4同量级 |
| 传输 | 目标缓存只存 endpoint/velocity latent，不存30GB教师 | 每个窗口的张量是16×5×24×40 BF16≈0.15MB/张；现有 `tmp/s/targets` 每窗4张、约0.59MiB，56窗约33MB；即使只存 endpoint+target 也仅约17MB；拷回3060很方便 |

**开发机建议**：一张 80GB 的 A100/H100（或本机若已有≥48GB的专业卡，先实测峰值）；CPU RAM ≥64GB；100GB+磁盘。用 BF16；不要量化教师权重（4-bit/8-bit会改变教师分布，除非先证明与学生训练目标一致）。若只有24GB卡，用云端/实验室大卡跑教师缓存即可：14B 无需留在开发机长期部署。

## 4. 推荐方案（按顺序，不要跳）

### D0 · 下载与官方冒烟（开发机，半天）

1. 固定 HF revision：`jxugl777/DriveRender@2bf753832547b2f66eebcdae7bf3099f6dc4fbe8`，先下载 `14b_4step.safetensors`，核对大小30,699,855,856 字节与 SHA。需要 2-step 对照时再下载。
2. 在官方仓库根用官方推荐入口跑一个已有 Waymo/lane-change 最小例子：`--model 14b --steps 4`（采样器由 models.json 自动设为 dmd）；确认 14B checkpoint 能严格加载、输入预处理、文本/VAE/采样器都通。再跑 `--steps 2`/`--steps 1` 各一个同例作 sanity。
3. 用 `nvidia-smi`/PyTorch `max_memory_allocated` 记录：加载峰值、稳态峰值、一个窗口（320×192 和 832×480 如都能）的秒数；关/开 compile、CUDA Graph分别测。**没有这组数字之前不要估“14B要跑多久”。**
4. 记录许可证：官方代码 Apache-2.0；Hugging Face 模型卡当前无专门 License 字段、README 说“模型权重/数据集适用各自条款”，仓库也没有复现训练数据。用于研究/公司生产前确认权重许可证；**不要把它提交到 GitHub/LFS**。

### D1 · 同条件教师 bake-off（关键 gate；1–2 天）

所有教师用**同一批输入、同一 noise seed、同一 reference/几何条件、同一 320×192 设置**；不要拿不同条件/不同 NFE 的官方美图比。

| 候选 | 角色 | 理由 |
| --- | --- | --- |
| V15（1.3B 2-step+refs） | 现画质锚点 | 已有指标/成片 |
| Q6-80（1.3B LoRA） | 当前最强真实前摄候选 | 真实前摄 MAE/LPIPS 约−12%–15%，但跟车对V15漂移约10 |
| Q7/Q8-80 | 已复现种子的对照 | 防止选单 seed |
| **14B 4-step（dmd）** | 主教师候选 | 论文 FID/FVD最好；最可能提供更干净的 endpoint |
| **14B 2-step（dmd）** | 成本对照 | 论文并不比1.3B2好，验证是否值得2步教师或只是更快 |
| 14B 1-step | 仅下限参照 | 论文弱于1.3B2；不优先当教师 |

**共同评测**：

- 三个真实前摄目标：jp1341-front（开发内部 val）、jp3525-front、jp18277-front（留出）的 MAE、LPIPS、edge F1、上角/边界；每个 37帧、同 2-step（14B按各自步数）生成；至少两个推理 seed（57000+site 与+1000）、三种子。
- 跟车 jp1341/jp3525/jp18277：无真实追车真值，不能报“质量提升”；做盲抽帧/条带与指标三方对照：相对 V15 的漂移、相对 Q6 的漂移、亮度/颜色偏移、相邻帧平滑度；单独报告，不与真实前摄混平均。
- 记录：秒/窗、峰值显存、NFE、能否在48GB/80GB、冷启动/稳态。
- **Gate T（教师）**：14B4 必须在至少两个真实前摄（最好三个）上同时优于 V15+refs 和同 seed 的 Q6-80 的 MAE 与 LPIPS，且跟车无肉眼级灾难；否则停止，V15/Q6 已够用（或者只当上界诊断）。

### D2 · 用胜出的教师生成学生目标缓存（开发机，数小时根据 D0 实测）

- 只在 **train 56窗 + 内部 val jp2144** 上生成，测试留出 jp3525/jp18277 **不能参与教师选择/学生早停**。保留现有 `tmp/s/targets`（V15）与 `tmp/s/targets_q6`（Q6）两个旧目录，不覆盖。
- 新目录建议 `tmp/s/targets_14b4/`；每窗存 `endpoint` 与 `target_velocity=(noise.float()-endpoint.float())`，路径按原 `train/{label}/{NN}.safetensors`；记录 teacher checkpoint SHA、sampler、steps、随机种子、仓库 commit、代码版本。
- 用同一 seed schedule 作为学生 `noise`：S1/S4 的缓存 noise 已固定，14B 教师应对**同一个 noise**生成 endpoint；不要换 seed，否则蒸馏目标与你后续学生输入噪声不再是同一条件。 
- 14B4 的采样器是 dmd：只取它的最终 clean endpoint，不把 dmd 的随机重加噪中间步当作 Eq.9 的 teacher 时间轨迹。若以后想做 flow-map-lite，必须另文验证“可查询教师时间轨迹”，当前阶段不做。

### D3 · 在 3060 上训练 1.3B 学生 S5（不用加载14B）

- 初始化：官方 V15 `1.3b_2step`；冻结 Wan VAE/UMT5；LoRA 最后10块（20:30）rank16，6,307,840 参数（与 S1/S4 相同）；VAE/text冻结；`v*=(noise−endpoint_14B4)/1.0`，一步 σ=1 前向；teacher-forced histories。
- 优化：AdamW lr5e-5、warmup10、wd.01、grad clip1、200步、seed 35001；另跑 seed35002 复现。峰值应仍在约6.37GB（3060安全）。
- 对照：S1/S1b（V15教师）、S4/S4b（Q6教师）、S5/S5b（14B4教师）**相同 56窗、相同噪声、相同学生容量/步数**，唯一变量是教师。
- 评测：按 D1 同口径六个站点，真实前摄↑、跟车相对教师/相对V15、亮度/时序、抽帧；不要只报对教师 MSE。
- **Gate S**：S5 必须至少同时超过 S4/S4b 和 Q6 的真实前摄 MAE/LPIPS 才证明“14B教师更有用”；如果只更接近14B教师但真实前摄不升，则判定“14B蒸馏不成立/学生容量瓶颈”，停。跟车无真值则看人工/漂移，门槛不达标不能宣称追上V15。

### D4 · 只在一个 gate 通过后扩展（可选）

- 重复 seed、扩大独立真实前摄/路线、原生 832×480、2窗→长窗/60秒；若结果只在320×192小数据成立，不升级默认。
- 若 S5 真实前摄提升但跟车视觉变差 → 尝试 Q6→S5初始化（用Q6权重在校验过的对应 LoRA rank下扩展）或混合教师（Q6+14B4），但要和同预算单教师对照。
- Flow-map/MeanFlow/JVP、Progressive PSR、DMD/aux denoiser 仍是后置研究；**当前不要因为14B是4step就把它当“轨迹教师”**。

## 5. 预期结果与停止条件

- **最可能成功**：14B4 在真实前摄上比 Q6 更好 → 生成目标缓存 → S5 在真实前摄上超过 S4/Q6 → 进入数据扩展/原生分辨率，仍不立即切默认。
- **常见失败1**：14B4 在我们条件上不如 Q6（因为其训练域/无自定义参考/早期 preview）→ 记录负结果，保留 Q6 当教师，不花更多 GPU。
- **常见失败2**：14B4 教师更好但 S5 学不到（容量瓶颈）→ 可尝试更宽LoRA/多教师或更大模型学生；不要在3060继续加步数。
- **不接受的证据**：只看训练 loss、只对教师 MSE、只报通用 FID/FVD、只抽一张图、拿不同seed/条件比。

## 6. 给开发机的最短命令清单

```powershell
# 只下主教师；需要对照时再下 2-step。不要下载进本仓库 Git。
hf download jxugl777/DriveRender 14b_4step.safetensors --local-dir checkpoints
# 官方冒烟（在官方仓库根；按 README 的 lane-change 例子）
python inference.py --shift-m -3 --scene 001 --model 14b --steps 4

# 本仓库现有 1.3B 教师缓存生成（旧的 V15）；14B 目标缓存需在开发机上
# 用等价的 14B pipeline 生成到独立目录，不要直接覆盖 tmp/s/targets。
# 学生训练（3060；示例为 S1 相同配置，仅 --targets-root 换 14B 目录）
python -m rvr.experiments.s_train --name s5-14b4teacher-r16-b20-29 `
  --steps 200 --rank 16 --alpha 32 --blocks 20:30 --lr 5e-5 --warmup 10 `
  --seed 35001 --eval-every 25 --valid-max 16 `
  --val-labels jp2144-front,jp2144-follow --targets-root tmp/s/targets_14b4
```

> 现有 `rvr.experiments.s_make_targets` 只支持加载 V15 的 `load_aligned` 和 1.3B LoRA adapter；**14B 教师的目标生成脚本需要在开发机加一个独立的14B loader（官方 `DIT_CONFIGS['14b']`/默认 dmd sampler）**，不要在3060的旧 `load_aligned` 里硬塞14B。学生端代码已经支持 `--targets-root`，只需把生成好的缓存拷回即可。14B教师结果写回本项目后再更新本方案与训练记录。

**最终建议：先租/用80GB单卡验证 `14b_4step` 与Q6/V15的同条件对比；若赢，只把它当离线目标教师生成 endpoint，再把小缓存拿回3060训练 1.3B 学生。不要训练14B，不要让3060加载14B，不要用 14B-1step 当教师，不要把 `dmd` 采样的中间随机步当成连续轨迹。**
