# DriveRender · New V2（第一阶段：原生尺寸诊断）

状态：**诊断层已落地，生成默认与权重未改。** 依据 [New V2–V5 计划](NEW_V2-V5.md)，先完成 V2 的设备独立计时、原生分辨率分阶段测量、有限队列实时预览和按帧诊断面板；没有做 CUDA Graph / TensorRT / Triton，也没有开始 V3 投影修改或 V4/V5 训练。

## 已实现

| 文件 | 作用 |
| --- | --- |
| `driverender/diagnostics.py` | `PhaseTrace`：只依赖时钟和可选同步回调；CPU 无需 CUDA。`span` 记录阶段，`scope(window=…)` 给内部 span 加窗号，`note` 记首帧等里程碑，`summary`/`write` 输出 JSON。同步只在显式开启 tracing 时发生。 |
| `driverender/rollout.py` | `generate(..., trace=None)` / `generate_windows(..., trace=None)`。不改默认调用；记录 `window_read`（后台读图线程真实耗时）、`window_wait`、`points_encode`、`camera_tokens`、`denoise`、`denoise_step`、`vae_decode_emit` 等。 |
| `driverender/pipelines/wan_video_driverender.py` | `forward(..., trace=None)`；区分 `prepare_window` 和每个 Euler `denoise_step`（含 step、timestep、window）。 |
| `driverender/live_display.py` | `LatestFrameInbox(max_items=…)` 有界丢旧帧队列，写入不反压；`LiveWindow` 用 OpenCV 后台窗口显示最新帧并记录“真正显示”的时间。 |
| `new_v2.py` | 诊断入口：同一官方 1.3B 2-step、同一场景/种子；记录输入检查/装载、文本 KV、读图、编码、去噪、解码交付、面板生成。保存 `report.json`、`frames.npy`、`generated.mp4`、可选 `panels/`。 |
| `tests/test_v2_diagnostics.py` | 4 项纯 CPU 测试：PhaseTrace（含 fake clock/同步调用计数）、开启 tracing 不改输出帧/清缓存次数、窗口/步骤字段、有界队列丢旧行为。 |

### 怎么运行

```powershell
python new_v2.py --input realityview/examples/pandaset/001 `
  --max-frames 37 --seed 0 --panels --output output/new-v2/pandaset001
```

可选：`--display` 打开持续刷新的 OpenCV 窗口（需要桌面）；`--whole-window` 恢复整窗交付；`--point-cache` 使用官方完整点云缓存（仅测重复回放收益）；`--no-frames` 不落盘 44MB `frames.npy`。模型权重仍走原官方 loader；本机用 `--wan-dir`/`--checkpoint` 指向原权重。没有修改 V1 的 `new_v1.py` 默认行为。

## 原生 832×480 实测（RTX 3060 12GB，37帧，seed 0，2-step，channels_last，V2 tracing 开启）

所有数据均为原本的 prepared RealityView 输入，未使用旧项目训练的权重或改写几何。带 tracing 时每个 span 前后显式 CUDA 同步，绝对值不能直接与未同步的 V1 计时混用；应比较同次 span 结构。

| 场景 | 首帧到调用方 | 总耗时 | DiT 去噪总耗时 | 点云 VAE 编码 | VAE 解码+交付 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PandaSet 001 | 19.49 s | 47.99 s | 33.23 s (69.3%) | 5.33 s (11.1%) | 9.01 s (18.8%) |
| Argoverse 2 / 161 | 20.84 s | 48.46 s | 33.43 s (69.1%) | 5.59 s (11.5%) | 8.96 s (18.5%) |
| Argoverse 2 / 353 | 19.59 s | 47.58 s | 32.79 s (69.0%) | 5.33 s (11.2%) | 8.98 s (18.9%) |
| nuScenes / 000 | 19.54 s | 47.23 s | 32.46 s (68.8%) | 5.32 s (11.3%) | 8.99 s (19.0%) |

其余：`input_inspect+load <0.1s`、`text_kv_prepare≈0.15s`、`camera_tokens≈0.04s`、`window_wait≈0.12–0.15s`；`window_read` 实际读图约 0.26–0.32s，部分与计算重叠，所以不能与 wait 相加。完整每事件时间见 `measurements/v2/<case>/report.json` 与 [`summary.json`](measurements/v2/summary.json)。

**读法**

- 原生 832×480 下 VAE 编码+解码合计仍约 **29–31%**，DiT 约 **69%**。旧 320×192 紧凑剖析的 44% VAE 占比不能搬到原生数据上；这里重新测过后 DiT 是更大头。若只把两步 DiT 减半、VAE 不变，理想 Amdahl 上限约 `1/(1-0.69/2)=1.53×`，离 10 FPS 所需约 14×仍很远，架构/VAE/缓存必须一起动。
- 四个场景的耗时结构几乎一致，说明这是模型/分辨率的固定成本，不是 PandaSet 特例。
- **回归验证**：PandaSet 001 输入输出 hash 仍为 `7385abed1c965112657136c2732af274167bcae46de2ecbf7383e2825da6c10e`，与 New V1 37帧输出完全相同；CPU 测试 41 项通过（7项CUDA/权重相关跳过）。tracing 是 opt-in 的，观测本身不改生成。

## 旁车/损失定位面板

`new_v2.py --panels` 会在生成结束后写 `panels/frame_XXXX.png`，每个选中帧同时给出：

1. `source camera`（若输入带 history_video；**官方 RealityView prepared 样例没有源相机帧，此处明确标 N/A，不伪造**）；
2. `projection input`（模型真正看到的稀疏投影 RGB）；
3. `valid mask` 灰 + `motion` 红；
4. 投影图经过同一 Wan VAE 的 `encode→decode` 重建（只用于定位 VAE 自重建损失，不代表生成质量）；
5. 最终生成帧。

当前四个新系列样例（PandaSet/AV2/nuScenes）均只有 prepared projection，没有原始相机图，因此“原始相机→投影”的损失在这一步无法还原；要覆盖该栏需要把原相机帧一并放入 input 或走带 `history_video` 的 prepared case。帧面板可先回答：**输入投影里已经缺/糊的旁车、VAE 重建中进一步损失的细节、生成后才出现的错位** 分别发生在哪一步。

示例（PandaSet 001，第21帧；有效掩码覆盖87.4%，运动区域6.8%）：

![New V2 diagnostic PandaSet frame 21](measurements/v2/pandaset001/frame_0021.png)

四个场景的 alpha/motion 覆盖率每帧数值保存在 `report.json` 的 `panels` 字段。例：PandaSet 001 alpha 覆盖最低79.0%（第4帧）、最高90.4%，motion 最高8.8%（第9帧）；AV2/353 alpha最低79.0%（第34帧）；nuScenes/000 alpha最低68.6%（第12帧）。这些只是输入信息覆盖指标，**不是**“旁车丢失率”；还缺实例跟踪/人工标注。

## 还没做的 V2 项

- **日本六路和两条留出前摄**：不在 `DriveRender-NewV1` worktree 的官方 prepared 样例中，未用旧项目数据混充；跨设备基准目前覆盖 PandaSet/AV2×2/nuScenes 四个官方样例。需要先以新线格式准备这些输入再测。
- **原始相机/真实目标相机**：目前 RealityView prepared 样例只有投影；需补源相机帧或非-RealityView prepared case 才能把“源相机→投影→VAE→生成”的完整链可视化。缺失的 target follow ground truth 仍不可用于画质绝对评价。
- **自动旁车实例/失车事件**：本轮没有做检测器或人工标注；面板与 alpha/motion 覆盖曲线是人工复核入口，不得把 alpha 覆盖率称为失车率。
- **持续显示窗口真机验证**：`LatestFrameInbox` 已 CPU 测试（有界/丢旧/最新等待）；`--display` 的 OpenCV 窗口本轮未在交互桌面上实测，因此不宣称已验收实时显示。计时中 `rgb_to_caller` 来自 writer 时间，`--display` 开启后会另存 `shown_relative`。
- **跨设备后端**：计时抽象已与 CUDA 解耦，可在 CPU 小张量运行；目前只在 RTX 3060 实跑，非 CUDA 的目标设备尚未接入，不能把本表当其它硬件性能。
- 未改默认模型、权重或几何；V3/V4/V5 未开始。

## 复现数据

- 四个案例的完整事件和 summary：`measurements/v2/<case>/report.json`；聚合：`measurements/v2/summary.json`。
- 每案例保存了 frame 0/21/36 的诊断面板 PNG；完整帧/视频在 ignored 的 `output/new-v2/`。
- 运行：`new_v2.py`；原始 V1 对照见 [NEW_V1.md](NEW_V1.md)、[measurements/pandaset001.json](measurements/pandaset001.json)。
