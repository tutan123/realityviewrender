# realityviewrender

## 多相机实验

[架构与实验记录](architecture.html) 可在浏览器本地打开。仓库只提供代码、文档和测试。视频、预览图、遥测、个人路径、第三方源码和模型大文件留在本地。页面中的媒体需要本地实验输出。

- `scene_features.py` 提取 Video Depth Anything Small 相对逆深度和 Mask R-CNN 分割轨迹，`da3_features.py` 使用 DA3-Large 估计短序列几何。
- `road_cameras.py` 提供径向畸变估计和双目棋盘标定。外参候选需另行验收。`road_motion.py` 用静态特征、速度和可用航向建立平面自车运动。
- `road_view.py` 将这些观测投到目标视角，输出可由 `infer.py` 或 `stream_render.py` 读取的场景文件。内置机位近似参数仅适用于本地实验，不能当作通用标定。
- `stream_render.py` 接收一个或多个已准备的 NPZ。模型在进程内复用，视频之间重置缓存。可用 `python stream_render.py first.npz second.npz --steps 2`。仅支持未分块的 Wan 2.1 VAE 和 diffusers 0.36.0；仍需离线准备输入。

可选实验依赖包括 SciPy、Numba、torchvision、einops、omegaconf、addict 和 easydict。用 `python -m unittest -v test_geometry test_road test_stream` 测试。VAE 数值对照需有本地权重和 CUDA。

DriveRender 1.3B 非官方推理实现，支持 2 步和 4 步权重。

这是根据 [论文](https://arxiv.org/pdf/2611.40556) 附录 B.1、B.2、C、公开权重和 [Wan2.1](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py) 写的独立实现。2026-12-17 检查时，[作者的仓库](https://github.com/XUjiayi777/DriveRender) 仅包含 README 和展示素材。此实现仅适合研究和离线试验，不能作为真实交通场景的测量结果。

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

`geometry.py` 将 RGB-D 反投影为点云，再投影到目标相机。先用当前帧，冲突处保留最近点，再用前五帧的静态点从近到远补洞。已有渲染结果可跳过这步，直接构造 `scene.npz`，保留 rgb、K、target_K、c2w、target_c2w，加入目标视角的 warp（RGB uint8）、valid 和 motion（均为 T,H,W 的 0/1 掩码）。本项目不含单目深度估计、相机跟踪或动态分割模型。

## 模型和假设

- [DriveRender 两个模型](https://huggingface.co/jxugl777/DriveRender/tree/855676dfc9df14343b7d2b7de4f4a2a01607b078) 各自独立使用。BF16 严格加载，30 层、宽度 1536、12 头。每个窗口只更新 5 帧目标潜变量，条件为 3 帧历史、5 帧投影几何和 2 张单独编码的参考图。目标与几何共用时空 RoPE，参考图位置间隔按论文取 8、4。
- 使用 [Wan2.1 的因果视频 VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/main/vae) 和其配置中的归一化参数。先编码，再移到 CPU，去噪结束后释放 DiT，再解码。短片一次性编码和解码，保留跨窗口因果关系。长视频的内存占用会随帧数增加，未实现论文的在线 VAE 缓存。可用 `--tile` 减少高分辨率 VAE 占用。
- 默认文本是空字符串。为节省下载与显存，从 [公开的 Wan umT5 缓存](https://huggingface.co/huiwon/wam_wan22_robocasa300_umt5_text_cache) 的空文本条目按字节范围取出有效的一个 BF16 token，经 CRC 校验后转存为 float32 NPY，再补零到 512。它来自 Wan2.2 所用的 umT5，未与作者编码逐值核对。需要自定义提示词时，可用本地 Wan2.1 Diffusers 的 tokenizer 和 text_encoder 目录运行 `python encode_prompt.py WAN目录 "A road in daylight" --out prompt.npy`，推理时传 `--text prompt.npy`。该可选脚本需在有 transformers 和 torch 的环境中运行。未另行下载大文本模型。
- 论文没有给出蒸馏采样的确切 sigma 序列、相机投影层所在位置、射线六维顺序和掩码的打包顺序。可调参数有 `--shift` 或 `--sigmas 1,0.75,0`、`--camera pre|post|add|off`、`--direction-first`、`--mask-layout ct|tc`、`--swap-masks`、`--clean-context`、`--history noise|source|warp`。参考图选窗口首尾源帧，相机位姿以本窗口首个目标视角为基准，潜帧取每组末帧位姿。每步按预测速度进行 Euler 更新，无额外 CFG。
- 输出质量和视角遵循程度需要在有真值的场景上核对。静态自重建误差只能用于排查明显错误，无法说明真实横移效果或复现论文指标。

## 本地复核

```powershell
python -m unittest -v test_geometry
python fetch.py
Get-FileHash .\vae\diffusion_pytorch_model.safetensors -Algorithm SHA256
```

`fetch.py` 用 Python 3.11+ 和 curl.exe，对照 tree.json 中的 LFS SHA-256 校验现有文件，缺失时分段下载。VAE 的 SHA-256 应为 `d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793`。使用的推理环境有 PyTorch 2.8.0+cu128、Diffusers 0.36.0、safetensors 0.6.2、OpenCV 4.12 和 NumPy 2.2.6。
