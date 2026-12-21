# 当前 main 最新版 vs New V1（原始 PandaSet 001）

日期：2026-12-21。问题：在 New V1 使用的原始 prepared PandaSet 001 前37帧上，比较当前 main 最优质量默认（`run.py v15` 原生路径，commit `6aa2c54`）和独立 `new-v1` 分支（`cd38513`，基于官方 `1179cbd`）。

**一句话：New V1 没有改模型/几何/画质，只提前首帧交付；同配置输出与官方/纯 main 逐字节相同。首帧快约4.2–4.7s（17–18%），总耗时和吞吐无实质提升。**

## 输入与设置

- New V1 原始场景：`F:\AgenticRobot\DriveRender-NewV1\realityview\examples\pandaset\001`（原官方 prepared project，80帧；比较只取前37帧）。
- 37帧，832×480，seed 0，Euler，1.3B 2-step，官方固定提示，无 extra refs；RTX3060 12GB，Windows，torch2.8+cu128。
- main `6aa2c54`：用 **默认 V15 native path**：加载同一 `1.3b_2step` + 官方来源；`load_case(case,37)` → `rvr.official.v15.render`。它走官方 `driverender.rollout.generate` 的整窗交付。
- new-v1 `cd38513`：同一官方源 + `new_v1.py` 的 early frame/逐组 VAE decode，官方设置 SDPA/BF16、vae_channels_last=True、无 Triton/compile/CUDA Graph。
- 比较原始帧：保存 main 的 `uint8`帧 `output/new_v1_compare/main_latest.npy`，以及 new-v1 自己的 raw `newv1_raw.npy`。

## 首帧/总耗时/显存（同一轮 warm，排除加载/写盘/显示）

| 系统 | 首帧交付 s | 总耗时 s | FPS | PyTorch peak MiB | raw RGB hash |
| --- | ---: | ---: | ---: | ---: | --- |
| New V1 自带（官方，median2轮） | 25.83 | 52.83 | .700 | 7495 | 7385abed… |
| New V1 自带（New V1，median2轮） | 21.66 | 52.66 | .703 | 7465 | 7385abed… |
| 本次复跑 official（official baseline） | 24.88 | 50.55 | .732 | 7495 | 7385abed… |
| 本次复跑 New V1 | **20.66** | 50.53 | .732 | 7465 | 7385abed… |
| main 最新，channels_last（与New V1同数值配置） | 24.96 | 50.53 | .732 | 7498 | **7385abed… = NewV1** |
| main 最新默认（标准 VAE layout） | 24.30 | 49.11 | .753 | 8228 | 2a635aad…（数值略不同） |

- 本次复跑的 NewV1：paired official 24.879→NewV1 20.659，**首帧−4.220s（−17.0%）**，总耗时50.548→50.527（−0.02s，噪声内），FPS .732→.732。
- main同配置（channels_last）对 NewV1：24.957→20.659，首帧−4.298s（−17.2%），总耗时50.534→50.527（−0.007s），FPS一样。
- NewV1 自带记录：25.828→21.663，首帧−4.165s（−16.1%），总耗时52.828→52.656（−0.33%，两轮噪声）。
- 不同独立进程的绝对时间差约±1.5s，不能拿 A 轮 main 的 49.11s 对 B 轮 NewV1的50.53s 当稳定吞吐结论；看同轮/同配置差。main 默认用了不同 VAE layout，peak 8228MiB 比 NewV1 7465高（不能当作 clear win/loss；是配置不同）。

## 像素与画质

- new-v1 raw frames hash `7385abed1c965112657136c2732af274167bcae46de2ecbf7383e2825da6c10e`；同轮 official `different_rgb_values=0`；main 用相同 `channels_last` 后也是**完全相同 hash，`np.array_equal=True`**。
- main 默认（未 channels_last）vs new-v1：全37帧 MAE **0.84394/255**，PSNR **43.716 dB**，max abs 83，changed pixels51.34%（多数很小），LPIPS **0.003786**。这是 VAE 卷积布局/数值路径差异，不是 New V1 改画质；切到 channels_last 后差为0。
- 画面肉眼一致：第0帧街角/白车；第21帧左侧建筑衣服和招牌涂抹、近处蓝色车拉伸、远处车重影；第36帧中央黑车扭曲/模糊与背景非刚性漂移；这些官方 1.3B 2-step基线已经存在，NewV1没修也没新增。
- 这不是实时：NewV1首帧仍来自整个第一窗17帧的去噪+第一个解码 group，20.66s；37帧总50.5s (~.73FPS)。NewV1只减少 first-RGB latency，不是逐帧实时，也没提升吞吐。

## 产物

- 视觉/视频：`reports/new_v1_compare/contact.jpg`、`main_latest.mp4`、`new_v1.mp4`、`frame21_*`、`frame21_diff_x8.png`；报告 `reports/16-new-v1-compare.html`。
- 数据：`benchmarks/new_v1_comparison.json`、`output/new_v1_compare/newv1_recheck/results.json`（gitignore 的 out；资产已复制到 reports）。
- 复跑脚本：`rvr/experiments/compare_newv1_main.py`、`rvr/experiments/save_newv1_frames.py`、`rvr/experiments/newv1_compare_assets.py`。

## 判断

- New V1 值得作为 **首帧 latency-only** 候选：同画质早约4.2s；但对吞吐和画质无收益。
- 若纳入 main 的原始 native 路径，移植其 `early_frames`/逐组 VAE 交付逻辑并保留 main 默认；不要把它当 V15/V21 质量升级或新模型。
- main 的 V15 紧凑训练候选（Q6/S4/V21）是在另建的320×192、带源图/窗口尾参考的 follow 评测域，不应当拿来声称“原始 PandaSet 001 的默认模型已经换过”。没有改任何默认。
