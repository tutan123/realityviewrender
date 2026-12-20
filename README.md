# realityviewrender

**[官方、V15 与 V18 全链路对照](reports/13-chain.html)** · [复现与取舍](AUDIT.md) · [全部张量分组](benchmarks/audit.json)

跟车画质优先看官方两步与 V15，V18 保留作速度实验。本地打开 `output/audit/index.html`，可逐帧对照三条日本行程、品川原相机和噪声试验。公开页保留技术流程和数字，影像仅在本机。

**[V19 · 官方对比、PSR 和速度复测](reports/09-base.html)** · [复现和取舍](V19.md) · [后续任务](TODO.md)

本机打开 `output/base15/study.html`，看 52 秒官方与 V18 对照和 30 秒 V19 试验。公开版保留汇总数据。V19 的五潜变量 PSR 与当前帧融合是两条独立实验，默认入口保持不变。

**[官方技术链路与源码索引](reports/11-official.html)** · [官方与当前方案逐项对比](reports/09-base.html) · [V16 逐时刻配对误差](benchmarks/v16-pairs.json)

**[V17 与 V18 · 刷新率、双解码和六路车辆交接](reports/12-v18.html)** · [复现与边界](V17-V18.md) · [下一阶段](TODO.md)

四路 RTX 3060 实测，最新观测模式每秒交付 2.66 张一步生成画面，双解码融合为 2.61 张。补洞预览刷新 9.59 Hz，其中模型只完成 2.38 次生成/秒。保留默认入口与 V15 两步画质对照，V16 仅终点作为本轮测试权重。本机视频在 `output/v18/index.html`。

**[V16 · 短窗口一步后训练与 DMD](reports/10-v16.html)** · [训练与回放](V16.md) · [逐场景结果](benchmarks/v16.json) · [下一步](TODO.md)

V15 保留两步画质基准。V16 从 V14-still 初始化，比较仅终点监督与额外加入 DMD 的两组短窗口学生。两组仅使用当前及历史观测，完整影像留在本机 `output/v16/index.html`。

**[V15 · 为什么作者的画面更清楚](reports/09-base.html)** · [逐项指标](benchmarks/base15.json) · [两段新日志](benchmarks/base15-holdout.json) · [复现实验](reports/README.md)

学习页按八组 67 项核对作者实现与项目分支，另列 V17 与 V18 的调度、解码和匹配试验。日本六路已接入 Pi3X、激光雷达局部校正、可选分割和静态历史。含视频与 V16 盲看的本机版在 `output/base15/study.html`。

**[V15 · 作者推理对齐与一步、两步对照](V15.md)** · [原生入口](v15.py) · [六路几何](japan_geometry_v15.py) · [分路线实测](benchmarks/v15.json)

高画质回放用 V15 加原始两步权重。V10、V13 继续使用训练时的一步设置。旧东京表的“官方”组使用空提示，V15 按作者的 RealityView 固定提示单列对照。

**[东京六路 · 原版与 V9–V14 对比](reports/08-japan.html)** · [推理、训练与画质取舍](Tokyo.md) · [按场景查看数据](benchmarks/japan-v14.json) · [V15–V17 路线图](TODO.md)

**[V14 · 四路到浏览器连续 62 秒](reports/07-causal.html)** · [短窗训练、两步教师和实测边界](V14.md) · [逐次延迟与指标](benchmarks/v14.json)

**[V13 · 3060 上的一步 DMD 实验](reports/06-dmd.html)** · [训练方法、显存和复现](V13.md) · [训练与评测数据](benchmarks/v13.json)

**[V12 四路遮挡与新路线实测](reports/05-v12.html)** · [DMD、深度对照与复现](V12.md) · [实验数据](benchmarks/v12-next.json)

**[官方源码审计与 V1–V12 复盘](reports/04-official.html)** · [本机推理网页与 V11、V12 运行说明](V11-V12.md) · [V11 指标](benchmarks/v11.json) · [V12 控制实验](benchmarks/v12.json)

**[东京七摄样本、nuScenes 追加回放和实拍对照](Cross-eval.md)** · [逐段指标](benchmarks/cross-v9-v10.json)

**[V9 与 V10 训练、复现和局限](V9-V10.md)** · [离线对比报告](reports/03-students.html) · [逐窗指标](benchmarks/v9-v10.json)

把多路行车记录仪视频转换为车外跟车视角的离线实验。自车为程序化渲染，遮挡与视野空缺由生成模型补画。

**[V8 画质与一步后训练](V8.md)** · [两组对比视频](examples/v8-compare.mp4) · [几何评测](benchmarks/v8-geometry.html) · [训练记录](benchmarks/v8-head.json)

**[V7 结果、复现命令与下一台机器的 TODO](TODO.md)** · [旁车交接对比视频](examples/v7-handoff.mp4) · [逐项指标](benchmarks/v7.json)

## 离线阅读

克隆后打开 `reports` 目录，双击任一 HTML 即可离线阅读。早期报告含公开样片。V12 至 V14 的私人对照视频只嵌入本机导出的报告。GitHub 对大文件可能只显示下载入口。

| 文件 | 内容 |
| --- | --- |
| [01-realtime.html](reports/01-realtime.html) · 约 7.4 MB | RTX 3060 实测、延迟模拟、一步后训练、论文对照、数据要求、参数预算和运行命令 |
| [02-progress.html](reports/02-progress.html) · 约 35.2 MB | V1 到 V6 的迭代回顾、长片与深度对照、遗留问题、17 项开发记录和下一轮验收计划 |
| [03-students.html](reports/03-students.html) | V9、V10 一步训练和独立回放 |
| [04-official.html](reports/04-official.html) | 官方代码与 V1–V12 实现对照 |
| [05-v12.html](reports/05-v12.html) | 四路遮挡、东京新路线、三种深度模型、DMD 和两步生成速度 |
| [06-dmd.html](reports/06-dmd.html) | 3060 共享主干训练、分布匹配与终点回归对照、跨路线实拍评分 |
| [07-causal.html](reports/07-causal.html) | 仅看历史与当前输入的短窗、四路回放帧率与浏览器延迟 |
| [08-japan.html](reports/08-japan.html) | 东京原版两步、四步、本地推理与后训练对照，320×192 和 832×480 两组 |

## 跟车样片

[![六路公开道路跟车视角](examples/chase.jpg)](examples/v5-da3.mp4)

**[观看跟车样片](examples/v5-da3.mp4) · [上角修复](examples/v5-corners.mp4) · [DA3 与 MoGe-3](examples/v5-models.mp4) · [31.7 秒连续生成](examples/v4-rolling.mp4) · [全部 12 段样片](examples/README.md)**

下载或克隆仓库后，在浏览器打开根目录的 `architecture.html`。请保留旁边的 `examples` 目录。播放公开样片无需 GPU 或模型。样片来自 cfahlgren1 的 [Tesla FSD Drive](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），经裁切、重投影、生成和合成。

## 多相机实验

[V6 速度与延迟实验](architecture.html#speed) 对比 640×368、448×256、320×192 的生成开销。查看[一步后训练与消费级实时路线](one_step.md)、[完整分辨率对照](examples/v6-speed.mp4)和[低分辨率与短窗失败案例](examples/v6-window.mp4)。原始两步推理仍为默认。

[V5 上角与深度对照](architecture.html#corners) 可切换同一时刻的深度图、DA3、MoGe-3 和边缘细化版。网页默认播放公开六路视频。在本机检测到额外的实验素材时，页面会显示四路对照和其他实验入口。

V4 的 [31.7 秒连续测试](architecture.html#long) 和 [一步蒸馏、GenOne 与实时化路线](realtime.md) 记录了本机实测与限制。只提供离线可视化，物体可能消失或变形。

[效果评估](architecture.html#evaluation) 给出了分区投影覆盖率和实时化目标。私人录像、遥测、个人路径、第三方源码和模型大文件留在本地。

- `scene_features.py` 提取 Video Depth Anything Small 相对逆深度和 Mask R-CNN 分割轨迹，`da3_features.py` 使用 DA3-Large 估计短序列几何。
- `road_cameras.py` 提供径向畸变估计和双目棋盘标定。外参候选需另行验收。`road_motion.py` 用静态特征、速度和可用航向建立平面自车运动。
- `road_view.py` 将这些观测投到目标视角，输出可由 `infer.py` 或 `stream_render.py` 读取的场景文件。内置机位近似参数仅适用于本地实验，不能当作通用标定。
- `stream_render.py` 接收一个或多个已准备的 NPZ。模型在进程内复用，视频之间重置缓存。可用 `python stream_render.py first.npz second.npz --steps 2`。仅支持未分块的 Wan 2.1 VAE 和 diffusers 0.36.0；仍需离线准备输入。

可选实验依赖包括 SciPy、Numba、torchvision、einops、omegaconf、addict 和 easydict。用 `python -m unittest -v test_geometry test_road test_stream test_surround test_view_support test_v7 test_v8` 测试。VAE 数值对照需有本地权重和 CUDA。

### V5 可见性修复与 MoGe-3 对照

原上角补图会从画面外镜像采样，并把未知的树木、路牌和车辆错误标成实拍。现在所有模式只在前摄画幅内、四邻域有远处静态深度时才按方向采样。`--edge-history` 会在上方两侧额外使用第 6～18 帧前的静态观测。它服从当前与近期观测优先的规则，未知区域留给生成器。旧版 V4 对照沿用修复前的本地结果，新运行不会再产生镜像。

先按下面的长片流程准备前摄数组、车速、DA3、VDA 和运动掩码。另行配置 MoGe-3 环境，权重与 Windows 兼容记录在 [模型验证](realtime.md#本机的-moge-3-关键帧验证)。从项目目录运行以下 PowerShell 示例，假设本地权重放在 `models/moge-3-vitl/model.pt`。前 75 帧包含 18 帧预热。比较期间不更换录像、采样点或相机标定。

```powershell
$base = "tmp/tesla/long"
$work = "$base/v3/public"
python moge_probe.py models/moge-3-vitl/model.pt "$base/v2/public/front.npy" "$work/moge3.npz" --count 75
$opts = @("public", "--root", "$base/v3", "--align", "--rolling", "--v4", "--complementary", "--edge-history", "--frames", "57")
python road_view.py @opts --depth da3
$ref = "da3_aligned_v4_rolling_both_v5_57"
python road_view.py @opts --depth moge --lock-to $ref
python road_view.py @opts --depth hybrid --lock-to $ref
$a = "$work/$ref"
$b = "$work/moge_aligned_v4_rolling_both_v5_locked_57"
$c = "$work/hybrid_aligned_v4_rolling_both_v5_locked_57"
python check_depth.py $a $b $c
python stream_render.py "$a/scene.npz" "$b/scene.npz" "$c/scene.npz" --steps 2 --seed 42
```

- 如需与已生成的 V4 完全对齐，三次投影均使用 `--lock-to da3_aligned_v4_rolling_both`。此时 DA3 输出目录也以 `_v5_locked_57` 结尾。本轮六路用的是这个设置，四路使用 `express` 和 `da3_aligned_v4_rolling`，去掉 `--complementary`。锁定模式校验原始前摄 RGB 并复用参考轨迹、焦距、运镜、视觉里程结果和畸变参数。请保持车速文件和尺度开关一致。
- `moge` 消费每帧前摄的 MoGe-3 深度。缺失像素和高置信度的极远天空用 VDA 补充，侧后摄处理不变。`hybrid` 只在静态深度边缘提取相对 DA3 的局部变化，抑制尺度偏差、离群值以及近处路面的改动。默认仍是 DA3。
- `front_z.npy` 保存输入投影前、路面尺度归一后的前摄深度（含预热）。`check_depth.py` 在相同的前摄静态光流匹配上测量重投影误差，适用于没有执行径向矫正的滚动尺度样本。使用的运动尺度源于 DA3，结果用于判断现有流程下的匹配程度，不能作为各模型绝对深度精度的排名。

### V4 长片复测

以下命令以 [cfahlgren1 / Tesla FSD Drive](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) 的本地导出为例。原始数据为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，实验做了抽帧、裁切、投影、生成及自车合成。目录 `data` 下放 `sync.csv`、`speed.csv` 和 `clip_02/<camera>.mp4`。CSV 列见 `sync_public.py`，相机名见下面的命令。数据预设为每秒 36 个共享帧号，输出 10 fps。选择空的输出目录。每段含 18 帧预热和 17 + 20k 帧输出。

以下假设在 `tmp/tesla/v3` 备好了 DA3-Large 的 `config.json`、`model.safetensors`、`Depth-Anything-3-main/src`，Video Depth Anything 的 `Video-Depth-Anything-main`、`video_depth_anything_vits.pth` 和 torchvision 的 `maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth`（本地命名 `mask.pth`）。额外依赖可放到该目录的 `deps`。各项目许可独立。生成阶段另需下文的 Wan VAE 和 DriveRender 权重。

```powershell
$base = "tmp/tesla/long"
$models = "tmp/tesla/v3"
python sync_public.py data "$base/v2/public" --start 139 --frames 317
python scene_features.py tracks public --root "$base/v3" --models $models --cameras front left_pillar right_pillar left_repeater right_repeater back
python scene_features.py vda public --root "$base/v3" --models $models --cameras front left_pillar right_pillar
python da3_features.py public --root "$base/v3" --models $models
python road_view.py public --root "$base/v3" --depth da3 --align --v4 --rolling
$scene = "$base/v3/public/da3_aligned_v4_rolling"
python stream_render.py "$scene/scene.npz" --steps 2
python check_drive.py $scene --src "$base/v2/public"
python check_projection.py "$base/v3" public da3_aligned_v4_rolling
python ego_overlay.py "$scene/scene_stream.mp4" "$scene/poses.npz" output/public.mp4
```

- 去掉 `--rolling` 即可复测固定尺度版，目录名去掉 `_rolling`。车速可用时才使用 `--align`。滚动更新只缩放历史投影的相邻位移。整套前处理仍读取未来帧。
- `--v4` 在后摄重叠区域进行颜色匹配，尝试关联前摄和 B 柱边缘的车辆。复测保留双路互补区域的方案可追加 `--complementary`，目录名再追加 `_both`。关联需要时间上的重叠，转到后侧镜头的车辆仍可能丢失。
- `check_drive.py` 的黄线检测仅适用于本次公路和视角。里程误差对照使用相同的速度来源，不能推断绝对定位精度。`check_projection.py` 使用前摄下半画面的静态光流，当前仅支持没有执行径向矫正的样本。
- `ego_overlay.py` 需要 FFmpeg，使用场景中的车外相机姿态渲染程序化车身，保留输入帧率。最后一步仅供展示，评测使用原始生成帧。
- 可选的 `python moge_probe.py model.pt front.npy probe.npz` 需要独立准备 [MoGe-3 源码与依赖](https://github.com/microsoft/MoGe) 和 [ViT-L 权重](https://huggingface.co/microsoft/moge-3-vitl)。默认执行 3 轮稀疏细化，`--refine 0` 只测粗估计。V4 只做关键帧检查，V5 已支持将连续深度用于生成。

本机 MoGe-3 兼容记录见 [实时化与模型验证](realtime.md#本机的-moge-3-关键帧验证)。

## 单相机推理

DriveRender 1.3B 非官方推理实现，支持 2 步和 4 步权重。

这是根据 [论文](https://arxiv.org/pdf/2611.40556) 附录 B.1、B.2、C、公开权重和 [Wan2.1](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py) 写的独立实现。最初开发时作者尚未发布源码。2026-12-19 已核对[官方首版](https://github.com/XUjiayi777/DriveRender/tree/5606c4dc33fd4ea7671cb765049fb8624f28efdc)，另提供可选的 V12 桥接，V1–V10 仍保留原始实验条件。此实现仅适合研究和离线试验，不能作为真实交通场景的测量结果。

## RTX 3060 12 GB 实测

场景由论文图 S3 的单帧源图构造，虚拟相机原地向右转 5°，几何覆盖率为 94.25%。右边的空白由模型生成，局部树枝、标识和路边车辆有变形。没有真实横移轨迹的真值。

| 模型 | 输出 | 纯去噪 | 各阶段合计 | PyTorch 峰值分配 / 保留 |
| --- | --- | --- | --- | --- |
| 2 步 | 832×480，17 帧 | 21.57 秒 | 34.50 秒 | 4632 / 6152 MiB |
| 4 步 | 832×480，17 帧 | 42.41 秒 | 52.18 秒 | 4632 / 6152 MiB |
| 2 步双窗口 | 336×192，37 帧 | 3.84 秒 | 14.58 秒 | 3065 / 3408 MiB |

合计含加载权重、编解码及去噪，不含 Python 启动、准备输入及写视频。前两项同一进程顺序测试，第二次加载已预热。显存数字仅统计 PyTorch 分配器，桌面和驱动另占显存。每个模型实测加载 951 个张量，共 1,493,491,264 个参数。

默认相机设置为 `--camera post`，即在自注意力前加射线编码，在自注意力输出端做投影。用 336×192 无旋转静态输入、噪声历史、相同种子和 2 步采样测试，post 的逐通道像素平均绝对误差为 6.69/255，pre 为 32.18/255。该选择有实验依据，仍需对照作者实现。

## 快速开始

在仓库根目录使用 PowerShell。需要 Python 3.11 或更高版本、支持 BF16 的 NVIDIA 显卡和 curl.exe。以下命令使用 CUDA 12.8 版 PyTorch。首次下载两个模型和 VAE 约需 6.5 GB 流量，分块合并期间建议留出 10 GB 磁盘空间。

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python fetch.py
curl.exe -fL -C - -o vae/diffusion_pytorch_model.safetensors https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/main/vae/diffusion_pytorch_model.safetensors
```

将自己的街景照片保存为仓库根目录下的 `sample.jpg`，也可以用 `--image` 指定路径。权重、论文图片和生成视频均未随仓库发布。模型下载完成后可离线运行。`run.cmd` 默认调用当前环境的 Python。可通过 `DRIVERENDER_PYTHON` 环境变量或本地文件 `python.local.txt` 指定解释器的完整路径。

```powershell
.\run.cmd --steps 2 --yaw 5 --height 480 --width 832 --out output\my_2step.mp4
.\run.cmd --steps 4 --yaw 5 --height 480 --width 832 --out output\my_4step.mp4
```

默认大小 336×192，以 10 fps 输出 17 帧。每次运行同时写出中间帧 PNG 和分阶段计时、显存统计 JSON。有转动时附带 `_warp.mp4` 作为几何输入对照。相同输出名会覆盖，比较不同设置请指定不同文件名。

单图或普通视频可以做原地旋转试验。下面的例子读前 37 帧，共 2 个窗口。脚本会缩放画面，已知水平视场角时可用 `--hfov` 指定，默认约 53.1°。普通视频模式忽略真实车身运动，假设光心不变、无动态掩码，按帧进行单应变换。只适合测试旋转、画面补全和跨窗口衔接。横向移动相机时需要深度和标定数据。

```powershell
.\run.cmd --video road.mp4 --steps 2 --windows 2 --yaw 4 --height 384 --width 672 --out output\road.mp4
```

## 输入有深度和轨迹的真实数据

```powershell
python geometry.py source.npz scene.npz
.\run.cmd --scene scene.npz --steps 2 --out output\novel.mp4
```

`source.npz` 用 NumPy 的 `savez` 写入以下数组，不使用 pickle。T 为 17、37、57 等，H 和 W 均为 16 的倍数。推荐优先试 384×672，论文最终训练尺寸为 480×832。所有 RGB、深度和内参都需对应同一像素网格。坐标轴按 OpenCV 约定，向右为 x 正方向，向下为 y 正方向，向前为 z 正方向。

| 字段 | 形状 | 内容 |
| --- | --- | --- |
| rgb | T,H,W,3 | 源视频，RGB uint8 |
| depth | T,H,W | 相机 z 深度，米，非正值或非有限值表示无效 |
| K | 3,3 或 T,3,3 | 源相机内参 |
| c2w | T,4,4 | 源相机到公共世界坐标的刚体变换，平移单位米 |
| target_c2w | T,4,4 | 目标相机到同一世界坐标的变换 |
| target_K | 同 K | 可选，默认复用源内参 |
| dynamic | T,H,W | 可选，1 指动态区域，默认全静态，会有拖影风险 |

例如将每帧目标相机沿局部右方向平移 1 米，可以设 `target_c2w = c2w.copy()`，再执行 `target_c2w[:, :3, 3] += c2w[:, :3, 0]`。这是虚拟相机轨迹，无需改变车辆的物理运动。

`geometry.py` 将 RGB-D 反投影为点云，再投影到目标相机。先用当前帧，冲突处保留最近点，再用前五帧的静态点从近到远补洞。已有渲染结果可跳过这步，直接构造 `scene.npz`，保留 rgb、K、target_K、c2w、target_c2w，加入目标视角的 warp（RGB uint8）、valid 和 motion（均为 T,H,W 的 0/1 掩码）。这个单相机入口需要自备深度、位姿和掩码。上面的实验脚本可接入外部模型。

## 模型和假设

- [DriveRender 两个模型](https://huggingface.co/jxugl777/DriveRender/tree/855676dfc9df14343b7d2b7de4f4a2a01607b078) 各自独立使用。BF16 严格加载，30 层、宽度 1536、12 头。每个窗口只更新 5 帧目标潜变量，条件为 3 帧历史、5 帧投影几何和 2 张单独编码的参考图。目标与几何共用时空 RoPE，参考图位置间隔按论文取 8、4。
- 使用 [Wan2.1 的因果视频 VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/main/vae) 和其配置中的归一化参数。先编码，再移到 CPU，去噪结束后释放 DiT，再解码。短片一次性编码和解码，保留跨窗口因果关系。长视频的内存占用会随帧数增加，这个入口未使用 VAE 缓存。需要按窗口生成时使用 `stream_render.py`。可用 `--tile` 减少高分辨率 VAE 占用。
- 默认文本是空字符串。为节省下载与显存，从 [公开的 Wan umT5 缓存](https://huggingface.co/huiwon/wam_wan22_robocasa300_umt5_text_cache) 的空文本条目按字节范围取出有效的一个 BF16 token，经 CRC 校验后转存为 float32 NPY，再补零到 512。它来自 Wan2.2 所用的 umT5，未与作者编码逐值核对。需要自定义提示词时，可用本地 Wan2.1 Diffusers 的 tokenizer 和 text_encoder 目录运行 `python encode_prompt.py WAN目录 "A road in daylight" --out prompt.npy`，推理时传 `--text prompt.npy`。该可选脚本需在有 transformers 和 torch 的环境中运行。未另行下载大文本模型。
- 以下为旧基线。作者源码确认了默认 post、力矩在前和 ct 掩码顺序。官方 1.3B 两步使用 shift=5、整段首帧为坐标原点、历史射线填零，RealityView 不额外输入首尾帧。仅调整 shift 无法复现整条路径。可调参数有 `--shift` 或 `--sigmas 1,0.75,0`、`--camera pre|post|add|off`、`--direction-first`、`--mask-layout ct|tc`、`--swap-masks`、`--clean-context`、`--history noise|source|warp`。参考图选窗口首尾源帧，相机位姿以本窗口首个目标视角为基准，潜帧取每组末帧位姿。每步按预测速度进行 Euler 更新，无额外 CFG。
- 输出质量和视角遵循程度需要在有真值的场景上核对。静态自重建误差只能用于排查明显错误，无法说明真实横移效果或复现论文指标。

## 本地复核

```powershell
python -m unittest -v test_geometry
python fetch.py
Get-FileHash .\vae\diffusion_pytorch_model.safetensors -Algorithm SHA256
```

`fetch.py` 用 Python 3.11+ 和 curl.exe，对照 tree.json 中的 LFS SHA-256 校验现有文件，缺失时分段下载。VAE 的 SHA-256 应为 `d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793`。使用的推理环境有 PyTorch 2.8.0+cu128、Diffusers 0.36.0、safetensors 0.6.2、OpenCV 4.12 和 NumPy 2.2.6。
