# CARLA 1.0：六路车载输入 + 第七路高位跟车真值

**完整图文方案（内嵌 SVG、实际预览图与 CARLA 介绍）**：[CARLA_CLIP_DATASET.html](CARLA_CLIP_DATASET.html)

## 结论

在 RTX 3060 上用 CARLA 1.0 / Unreal Engine 5.8 实际跑出了 3 条同步 clip，证明可以生成「六路车载 RGB 输入 + 第七路高位后方跟车监督」的配对数据。第七路 `TARGET_FOLLOW` 只用于 loss/评价，不作为模型输入。

每条 clip：24 帧、10Hz 仿真时钟（`fixed_delta_seconds=0.1`）、832×480 RGB；包含 6 路车载相机、1 路目标相机、与目标相机对齐的 depth/semantic PNG 和 raw bytes、逐帧 ego/相机位姿、车辆/行人 3D 框与速度、相机内参/外参。当前 3 条共 72 帧、504 张 RGB、801 个文件、约 525 MiB。

| clip | 天气 | 帧数 | 实际写盘耗时 | 观测速度 |
|---|---|---:|---:|---:|
| `clip000_town10_clear_noon` | ClearNoon | 24 | 27.0 s | 0.889 帧/s |
| `clip001_town10_hardrain_noon` | HardRainNoon | 24 | 26.7 s | 0.899 帧/s |
| `clip002_town10_clear_sunset` | ClearSunset | 24 | 28.8 s | 0.832 帧/s |

观测速度是“写盘帧数 / 实际耗时”，包含传感器回传与 PNG 写盘；不是显示 FPS，也不是训练 FPS。仿真时钟 10Hz，但当前硬件+9 个传感器是离线采集节奏，不是实时。

## 环境与地图

- CARLA 1.0 解压于本机 `G:\CARLA_1.0\Carla-1.0-Win64-Shipping`，SHA256 `8463AD587DFE247EDB0B4AAD1EF4A69865E86129D09633D4924808ABDE87B51B`；Python client 为 `carla-1.0-cp313-cp313-win_amd64.whl`，装在仓库本地 `.local/carla_py`。
- 正确 Windows `AdditionalMaps_1.0` 已经官方 `Tools\carla_pack.py` 检查并安装：`Compatible: yes`，35 个文件 checksum 通过，新增 12 张地图。
- 2026-12-22 重探得到 16 张可用地图：`Town10HD_Opt, EmptyMap, Town12, Town15, Town01_Opt–Town07_Opt, Mine_01, Town11, Town13, Town_C, Eixample`。
- 3 条 clip 实际都采自 `Town10HD_Opt`；安装地图包后只做了 probe，多地图再采一条尚未验证。

## 复现

启动服务器（CARLA 包根目录）：

```powershell
.\CarlaUnreal.exe -RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=2000
```

采集一条（需要仓库本地 Python client 和已启动的 RPC；默认输出 `<repo>/output/carla_pilot/`）：

```powershell
python scripts/carla/collect_carla_pilot.py `
  --clip clip000_town10_clear_noon --weather ClearNoon --frames 24 `
  --traffic 8 --seed 7
```

- 采集器：[scripts/carla/collect_carla_pilot.py](../scripts/carla/collect_carla_pilot.py)。使用 synchronous mode；每个 `world.tick()` 后等待全部 9 个传感器的同 frame 回调；18 个 warmup tick 不保存；结束后销毁该条 actors 并恢复 world settings。`--out` 可指定输出根。
- 探测脚本：[scripts/carla/probe_carla.py](../scripts/carla/probe_carla.py)。需要 `PYTHONPATH` 指向 `.local/carla_py`。
- manifest：[doc/carla_pilot/manifest.json](carla_pilot/manifest.json)。完整原始 clip 留在本地 `output/carla_pilot/clips/`（被 `.gitignore` 忽略），不进 Git；仓库保存方案 HTML、图片、manifest 和脚本。

## 实际图

- [七路相机 + depth + semantic 预览](carla_pilot/contact_clip000_town10_clear_noon.jpg)
- [三条 clip 的 TARGET_FOLLOW 时间序列](carla_pilot/target_sequence_contact.jpg)
- [雨天预览](carla_pilot/contact_clip001_town10_hardrain_noon.jpg) · [ClearSunset 预览](carla_pilot/contact_clip002_town10_clear_sunset.jpg)

## 已验证边界

- 只成功采了 1 个地图（Town10HD_Opt）。早先尝试 `client.load_world('Town15')` 时 RPC 超时；崩溃上下文是 `OutOfMemory / D3D12RHI`，当时另有占用约 11GB commit/9.7GB 显存的 `japan_v3` 任务。之后内存空出、安装地图包并重启，probe 确认 16 张地图可见，但没有再采多地图 clip。
- pilot 未采 LiDAR、instance segmentation、normals、optical flow。
- `target_depth_raw` 是 BGRA uint8 原始字节，`target_semantic_raw` 是 raw RGBA uint8；对应 PNG 是官方 ColorConverter 的可视化输出。raw 还没解码成米制深度或 class ID，也没做量化校验，不能直接当训练标签。
- 还没有训练结果；目前只证明能采到有真值的配对数据，未证明对实拍跟车质量有效。

## 参考

- [CARLA 1.0 发布页](https://carla.org/2026/11/17/release-1.0/)
- [CARLA UE5 文档](https://carla-ue5.readthedocs.io)
