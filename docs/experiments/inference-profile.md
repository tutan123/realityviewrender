# 推理 profiling 与两项已落地优化（2026-12-21，RTX 3060 12GB）

日期：2026-12-21。对象：V15 紧凑 follow 路径，jp1341、37帧、320×192、两窗、V15 2-step + 两窗首尾参考、同 seed、无 fuse。数据：`benchmarks/profile_v15_*.json`，原始帧 `output/profile_v15_*.npy`（忽略 Git）。**质量/默认未变；本轮只改推理执行/评估效率。**

## 1. 先看时间花在哪

用新增 `rvr/experiments/profile_infer.py` 在各阶段插入 `torch.cuda.synchronize()` 计时（会加少量量测开销；基线总计约6.5s，此前无同步稳态约5.7s，比较只用同一量测设置）。

| 阶段（warm，jp1341 两窗） | 秒 | 占比（约） |
| --- | ---: | ---: |
| text/KV prepare | .015 | 0.2% |
| 参考图 VAE encode（两窗共4张） | .157 | 2.4% |
| 目标点云 latent VAE encode（两窗 streaming） | 1.029 | 15.8% |
| camera tokens | .003 | 0% |
| **DiT（2窗×2步）** | **3.602** | **55.4%** |
| **VAE streaming decode** | **1.686** | **25.9%** |
| 帧 append 等 | .005 | 0.1% |
| **合计** | **6.499** | 100% |

**结论：V15 的 6.5s 里 DiT 只有约3.6s；所有 VAE 加参考编码约2.87s，占约44%。** 对 S4一步学生（同样两窗总约4.26s，DiT只约1.6s），VAE 固定成本更高，约三分之二。之前只盯 DiT/步数是不完整的；下一步大收益在 VAE/decode 或条件缓存。

## 2. 已落地优化 A：VAE 解码按 latent group 及早交付 writer（bit-exact）

官方 `streaming_decode` 把5个 latent group 全部解完、`torch.cat` 后才返回，因此第一帧时间包含整段解码。`rvr/official/japan_official._decode_streaming_chunks()` 复制同一内部算法（scale→`conv2`→逐latent `_decode`），但每组解出即 yield 给 `writer.append_data`；`adapted(..., chunked_decode=True)` 成为默认。

|  | 首帧到达 writer | 总耗时（warm，两 reps） | 输出 |
| --- | ---: | ---: | --- |
| 整段 decode 后一并返回（旧） | 3.242 / 3.243 s | 6.491 / 6.499 s | hash `c09687be…` |
| **逐组 decode（新）** | **2.511 / 2.524 s** | 6.514 / 6.523 s | **hash 同一，`np.array_equal=True`** |

**收益：首帧缓冲早约0.73s（−22.5%）；总耗时不变；像素逐字节相同。** 注意：这是“首帧写入 writer 的时间”，不是显示器端到端；实际播放器必须在渲染循环中持续消费 writer 才能变成体感延迟。如果上层仍等完整 `writer.images` 才输出，就只得到计时字段改善、体感不变。要真正让 live 输出更快，需要将该 chunk 流接到显示端（下一项）。

## 3. 已落地优化 B：静态条件缓存（同输入多 adapter/seed 评估，bit-exact）

`adapted(..., cache={})` 可缓存：`text`（prompt KV）、`references`（`front_refs` 的两窗参考 latent/rays）、每窗 `points`（点云 VAE latent）。这些只依赖输入场景和 prompt，不依赖 LoRA/scale/seed/步数；在 `mix_eval.py` 的四个 schedule 间已复用。

同一进程、同 V15/gp1341、逐组 decode 下：

|  | 稳态总耗时 | 首帧到 writer | 输出 |
| --- | ---: | ---: | --- |
| 无 cache（每次重新 enc refs+points） | 6.514 / 6.523 s | 2.511 / 2.524 s | hash `c09687be…` |
| **cache 预热后（不重算静态 VAE）** | **5.373 / 5.348 s** | **1.882 / 1.888 s** | **exact，`np.array_equal=True`** |

**收益：稳态约省1.16s（−17.7%），首帧早约0.63s（−25%），逐字节一致。** 第一轮生成仍需付费编码；它不缩短单次冷启动的物理必要计算，但把 `q_eval`/`mix_eval` 这类多 adapter/scale/seed 的研究迭代提速，且可作为后续预计算/磁盘缓存的基础。当前 cache 仅进程内，不自动落盘、不改变默认单次生成调用。

## 4. 已测但不采用（会改数值）

| 变体（V15 base 对照） | 总耗时（该轮） | 输出差异 | 决定 |
| --- | ---: | --- | --- |
| 官方 VAE `channels_last` 权重 | 6.14 vs base 6.03 | hash 不同（未量化） | **不默认**：本次更慢；且非逐位一致 |
| `torch.backends.cudnn.benchmark=True` | 5.835 vs 6.032（约−3%） | 对 base 最大89/255、MAE1.67（PSNR38.2） | **不默认**：算法选择改变输出；需重新验收全部Q/S |
| channels_last+benchmark | 5.715 vs6.032（−5%） | 最大139、MAE1.78（PSNR37.4） | 不默认；只可作速度模式实验 |

各变体重复运行 hash 也不完全固定（cuDNN benchmark 算法可能随进程变化），因此不能把它们的数字并入 V15/V21 同口径比较。若只追求速度，可在 **新名字的变体** 下用这些开关，再跑独立质量门；当前默认保持 bit-exact 路径。

## 5. 下一步值得做的工程/架构优化（按收益/成本）

1. **实时展示真正消费 chunk**：把 `_decode_streaming_chunks` 的每帧接到显示/写视频端，把“写入 writer”的0.7s提前变成端到端前摄体验；要单独测首帧、稳态、P95。
2. **持久化条件缓存**：把每个站点/窗口的 points/refs/text 存盘（现cache只在进程内）；评估同场景多 seed/多 adapter 时跳过约1–2s/次；输入或模型变化时按哈希失效。不能用于未见过的新输入。
3. **VAE 专用加速/轻量解码器**：本轮没改 Wan 解码器，因会改画质。下一步在开发机测官方 `--vae light-decoder` 或 VAE-only compile/TensorRT 等，必须看 LPIPS/边缘/时序/幻觉而不仅是速度；当前3060的 full-default compile 因 triton/Windows 失败。
4. **多流重叠**：第一窗 `output` 得出后，第二窗只需 history latent 即可启动 DiT；VAE decode 可在另一个 CUDA stream 与第二窗 DiT 重叠（12GB显存余量约4–5GB，需实测峰值/流依赖）；理论可藏掉部分解码时间，比继续压DiT更划算。
5. **只在稳定/重复条件做缓存**，不要缓存动态目标窗口的生成 latent；缓存键包含 source/condition hash、prompt、VAE/RoPE 版本。不要把优化 A/B 的差异混入质量比较。

**当前已验证并保留：A 逐组 decode（默认，bit-exact，首帧−0.73s）；B 静态条件缓存（opt-in，repeat评估约−1.16s，bit-exact）。** 改动文件：`rvr/official/japan_official.py`, `rvr/experiments/profile_infer.py`, `rvr/experiments/mix_eval.py`；数据 `benchmarks/profile_v15_{base_c,chunked,chunked_cached,channels,cudnn,both}.json`。
