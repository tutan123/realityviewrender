# A1 · 官方 1179cbd 完整运行时重测（RTX 3060 12 GB）

日期：2026-12-20 · 官方代码 `1179cbdd0229e3dc89946d66f1fa25508086a627` 未改动 · 数值：[benchmarks/a1_runtime.json](../../benchmarks/a1_runtime.json)

## 结论先说

1. **官方“全默认”在这台机器上跑不起来。** `torch.compile` 路径在补齐 MSVC 环境后成功编译，但运行 Inductor 生成的 Triton kernel 时在 `_StaticCudaLauncher._launch_kernel` 抛 `OverflowError: Python int too large to convert to C long`；这是 Windows / Python3.13 / torch2.8 / 自带 triton-windows 3.4.0.post21 与官方要求的 torch2.10 的环境差，不是 DriveRender 数学错误。原生默认未产生视频。
2. **能运行的最强官方配置是：DiT eager（不 compile）＋DiT CUDA Graph＋fused FP32 RoPE＋channels-last Wan VAE，VAE CUDA Graph 关闭**。在这台机器 320×192 紧凑 V15 教师配置上，稳态中位数 **5.697 s**（含两次参考编码/VAE，37 帧两窗），对比旧 `rvr.official.v15.load_aligned` 的 **5.745 s**，只快约 **0.8%**；原生 832×480 17 帧冷启动 **24.838 s** vs 旧适配 **29.850 s**，快约 **16.8%**。GPU 显存只允许 17 帧原生预览；37 帧原生在官方和旧 wrapper 都 OOM。
3. **因此之前 V21 的紧凑速度结论没有被推翻。** 旧适配的 5.740 s 不是被漏掉的大幅优化；可执行官方配置在紧凑 V15+refs 上几乎一样，只要按相同 seed/输入。此前报告说的“未走官方完整默认运行时”需要持续标明，不能把不可执行的 full default 当作已测速度。对外主表不需要改写，但应在速度脚注写明本机 full default 不可执行、旧数字属于可执行子集/旧适配。
4. **数值对齐是有条件的**：官方 `noaccel`（SDPA、FP64 RoPE、无 channels-last）在紧凑输入上与旧 wrapper 的 uint8 视频 **逐字节相同**；一开官方 fused FP32 RoPE，输出不再逐位相同（紧凑 MAE 1.679、PSNR 38.16 dB；原生 MAE 0.870、PSNR 43.70 dB）。fused 输出自身在多次调用间稳定、hash 相同。因此之后 Q/S 的质量对比必须固定 RoPE 数值路径；V15 的“逐像素 V15 对齐”身份对应 no-fuse 路径，改 fused 是一个需单独验收的数值变体。

## 环境与可复现资产

- GPU：NVIDIA GeForce RTX 3060 12 GB，驱动 621.47；测试时桌面占用约 3 GiB，可用约 9 GiB。Python 3.13.14，torch 2.8.0+cu128（官方 README 自测 torch 2.10），CUDA 12.8。
- 官方仓库没有改动；为了走官方 `load_pipeline`，用 `rvr/experiments/a1_runtime_assets.py` 在 `tmp/wan15_official/` **本地生成官方格式的 `Wan2.1_VAE.pth`**（从已有 diffusers 权重逐一逆映射 194 tensors，SHA-内容核验），硬链接已有 11.4 GB UMT5 权重和 tokenizer；将已有经核验的 UMT5 `context` 转成官方 `inference_cache` 的 checksum 键 cache（`tmp/a1/inference-cache/prompt/`），未下载、未改模型权重。
- 运行依赖：`tmp/v7/deps` 提供 ftfy/regex 等；`tmp/tesla/v4/moge/deps` 提供本机已有的 triton-windows 3.4.0.post21；`tmp/a1/deps/imageio_ffmpeg` 仅是为官方 CLI 输出 mp4 借用的既有包（未在 echoavatar 重装，避免覆盖 numpy）。官方 `check_environment.py` 因缺 imageio_ffmpeg 报错，补入该路径前先确认 numpy 未被遮蔽。
- 计时边界：每个变体独立进程；`load_pipeline` 与调用分开计时；先 `torch.cuda.synchronize`，收集 `writer.append_data` 首帧时刻；`call0` 含首次 LAZY/CUDA Graph/缓存构建（compile 若启用则在此发生）；后续 call 为稳态。compact：jp1341 follow 37帧/320×192/seed58341/两窗尾前摄参考一致；native：官方 `realityview/examples/argoverse2/161_preview` 17帧/832×480/orbit/无参考/seed58341。计时包括 VAE 编解码与参考编码，不含预处理/落盘；与论文 H20/121 帧口径不可直接比较。

## 失败矩阵（为何不能报 full-default 秒数）

| 尝试 | 结果 |
| --- | --- |
| 官方默认原生17：auto/sdpa, fused, compile, dit graph, vae graph, channels-last；未给编译器 | Triton driver 编译 `cuda_utils.c` 报 `Failed to find C compiler` |
| 同上，加载 VS2022 `vcvars64.bat`、`CC=cl` | 编译成功，但 Inductor 静态 CUDA launcher 报 `OverflowError: Python int too large to convert to C long`；无视频 |
| 官方默认紧凑（同 MSVC） | 同一 launcher OverflowError；无视频（换分辨率不解决） |
| 原生17：no compile，DiT graph，fused，VAE graph ON | GPU OOM，VAE forward 申请 366 MiB 失败，CUDA Graph 私有池占约1.3 GiB |
| 原生17：no compile，DiT graph，fused，VAE graph OFF | GPU OOM，VAE forward 申请440 MiB失败（可用1.25GiB仍碎片化失败） |
| 原生17：no compile，DiT graph OFF，fused TRUE，channels-last FALSE | GPU OOM in VAE normalize |
| 原生37：no compile，no graph，fused，channels-last；或官方 noaccel；或旧 wrapper | 均在 VAE forward OOM；本机可用显存不足 |
| 原生17：no compile，DiT graph OFF，VAE graph OFF，fused TRUE，channels-last TRUE | **成功**：24.838 s冷调用；同进程第二次 20.590 s（PointCache复用），hash两次一致 |

**注意**：`native_old_wrapper` 在本机连续两次 17 帧调用 hash 不同（d252…→6295…），第一次29.850 s、第二次32.345 s；旧 wrapper 的多次重复稳定性本身需保留为风险。原生速度对比只能用同一“首次冷调用”口径；稳态对比使用官方确定性数据，不拿旧 wrapper 的第二次当可靠稳态。紧凑旧 wrapper 三次 hash一致，可用。

## 可执行测定

### 紧凑 320×192，jp1341 follow，V15两步+两窗尾参考，37帧（seed58341）

| 变体 | 首次 s | 稳态各次 s | 稳态中位 s | FPS（37/中位） | 峰值 MiB | 备注 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 旧 `load_aligned` wrapper | 6.218 | 5.743, 5.745 | **5.744** | 6.44 | 3983 | 原始 V15 FPS≈6.45 复现 |
| 官方 noaccel（sdpa/no fused/no graph/channels off） | 6.379 | 5.713, 5.720 | 5.713 | 6.48 | 3984 | **与旧 wrapper bit-exact** |
| 官方 no compile，fused，channels-last，无 graph | 6.893 | 5.743, 5.754, 5.732 | 5.743 | 6.44 | 3870 | 与旧输出不同，因 fused RoPE |
| 官方 no compile，DiT graph，fused，channels-last，VAE graph OFF | 6.672 | 5.689, 5.697 | **5.693** | 6.50 | 3976 | 本表最快可执行官方配置；输出hash与上一致 |
| 官方 no compile，DiT graph，fused，channels-last，VAE graph ON | 6.481 | 5.838, 5.834 | 5.836 | 6.34 | 3966 | VAE graph在此尺寸反而更慢 |
| 官方默认 compile+graphs（MSVC） | — | — | — | — | — | launcher OverflowError，无结果 |

紧凑结论：官方可执行最佳相对旧适配稳态 **5.744→5.693 s，约0.9%**；与运行间波动同量级，不能说“官方完整栈已大幅提速”。若只允许与旧结果逐像素对齐的 no-fuse，则 steady5.713~5.744几乎相同。

### 官方原生 832×480，argoverse2/161 preview，orbit，无参考，17帧（seed58341）

| 变体 | 冷调用 s | 后续 s | 备注 |
| --- | ---: | ---: | --- |
| 旧 `load_aligned` wrapper（no fuse；输出跨调用不稳定） | 29.850 | 32.345 | 只有首冷调用可作对照；两次hash不同 |
| 官方可执行子集：no compile/no graphs，fused=true，channels-last=true | **24.838** | 20.590 | hash一致，官方PointCache命中 |

冷调用官方快 **5.012 s（16.8%）**。原生17帧与先前37帧 compact 数字不可混写；37 native 在当前12GB/桌面占用下不能完成。

## 对外口径应如何改

- `reports/13-paper-code.html` 与 `docs/official/our-improvement-plan.md` A1 的结论应保持：“旧适配不是官方完整运行时”；现在补实测：官方 full default 在本机因 torch2.8/triton-windows 不兼容不可执行；在可执行官方子集上，compact **没有推翻 V21 headline**，native冷调用约快17%，但 native37不能本地复现。
- 不能把“官方可执行子集 24.838 s/17帧”写成官方默认/论文速度，也不能仍把“V21比官方快18.5%”的“官方”当作完整默认；应注明官方对照是旧适配/官方子集。若继续对外引用 V21 表，必须补上这个口径脚注。
- Q/S 训练与验收固定 RoPE/VAE 数值路径。比较旧 V15 时用 no-fuse 或重新生成同路径基线；采用 fused 时要把它作为独立数值变体重新检查独立质量指标。

## 下一步（自动进入 A2）

1. 冻结 A1：保留 JSON、日志和 `output/a1/*/first_frames.npy`，不再改权重。
2. A2：用官方 `noaccel` 与旧 wrapper bit-exact 的输出作进入训练的契约；几何/参考以官方完整离线几何为准；同时明确 V15+refs 的窗尾参考属于离线，未来在线仅允许因果参考。
3. Q 训练只用 compact 320×192、V15 no-fuse数值路径/相同固定条件开始；若为省时采用 fused，则所有 baseline必须同 fused重生成。训练优化/推理加速再评估官方可执行子集。

