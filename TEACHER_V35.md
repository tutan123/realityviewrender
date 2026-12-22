# New V3.5 · 开发机教师验证与训练交接

**2026-12-23 更新**　[01 数据合成与隔离](doc/REALITYVIEW_DATA.md) → [02 训练计划](doc/REALITYVIEW_TRAINING.md) → [03 实验与验收](doc/REALITYVIEW_EXPERIMENTS.md)。四步小模型使用独立命令，原有三组脚本参数不变。

> **2026-12-21 执行位置**　14B 推理与后续训练放到另一集群的云端开发机。本机 RTX 3060 12 GB 显存不足以常驻当前完整 14B 权重，只做输入预检和 1.3B 对照。待云端 Agent 回填实际命令、指标及失败案例，详见 [New V3 日志](doc/NEW_V3_LOG.md)。

[云端 Agent 预处理交接](CLOUD_PREPROCESS.md) · [总计划](NEW_V2-V6.md) · [New V1 实测](NEW_V1.md) · [对比入口](teacher_v35.py) · [官方模型配置](driverender/configs/models.json)

分支已包含 [New V2 第一阶段](NEW_V2.md)。本次可执行范围包括输入检查、官方单模型或多教师推理、保存视频和运行参数。V3.5 的自动打分、训练潜变量导出、V4–V5 训练器和 V6 设备验证仍是待开发项。脚本没有调用旧项目。以下命令在开发机运行，无需在 RTX 3060 上加载 14B。

**输入边界**　以下命令从预制投影开始。要复现原始六路链路，先按[预处理交接](CLOUD_PREPROCESS.md)跑 A 离线投影，把含 `frames_pc/`、`masks.npz`、`camera_pose.npz` 的场景目录传给 `--inputs`。脚本不会调用 nuScenes SDK、Pi3X、GMOS-S 或 GLB 合成。流式窗口缓存不能作为此入口的输入。nuScenes test 仅用于复现和评估，教师筛选与训练另用独立验证集和训练集。

## 1. 获取代码与预检

新目录单独拉取，保留已有 main 和 new-v2 工作区。

```bash
git clone --single-branch --branch Vnew https://github.com/tutan123/realityviewrender.git DriveRender-Vnew
cd DriveRender-Vnew
python -m pip install numpy pillow pyyaml
python teacher_v35.py --inputs realityview/examples/pandaset/001 realityview/examples/nuscenes/000 --models small large cost --seeds 0 1000 --frames 37
```

已有本分支时执行 `git pull --ff-only origin Vnew`。预检通过代表官方入口接受了场景、参数与模型名。默认不会下载或加载权重，也不运行 GPU。相同场景若不足指定帧数，官方入口只取实际帧数，比较时核对日志。

## 2. 准备推理环境与官方权重

可复用已经跑通官方 RealityView 的环境。新建环境建议使用 Python 3.12 和 [官方安装说明](README.md)，在仓库根目录执行 `conda env create -f environment.yml` 和 `conda activate driverender`。需要可用的 NVIDIA BF16 推理环境。脚本禁用编译、融合 RoPE 和两种 CUDA Graph，使用完整 Wan、SDPA 和相同 VAE 布局。当前官方推理入口仍要求 CUDA，跨后端执行属于后续计划。

[模型仓库](https://huggingface.co/jxugl777/DriveRender/tree/2bf753832547b2f66eebcdae7bf3099f6dc4fbe8)的单份 14B 权重约 30.7 GB。建议先在 48 GB 或更大显存的开发机测峰值。实际需求取决于窗口、后端和其他驻留进程。先下载 1.3B 两步和 14B 四步，按需增加 14B 两步。

```bash
hf download jxugl777/DriveRender 1.3b_2step.safetensors 14b_4step.safetensors --revision 2bf753832547b2f66eebcdae7bf3099f6dc4fbe8 --local-dir checkpoints
hf download Wan-AI/Wan2.1-T2V-1.3B Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth google/umt5-xxl/spiece.model google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json google/umt5-xxl/special_tokens_map.json --local-dir checkpoints/Wan2.1
```

可选成本对照使用 `hf download jxugl777/DriveRender 14b_2step.safetensors --revision 2bf753832547b2f66eebcdae7bf3099f6dc4fbe8 --local-dir checkpoints`。已有文件可改用 `--checkpoints` 和 `--wan-dir` 指定两个目录。不要把权重、缓存或行程视频加入版本控制。

## 3. D0 最小推理和 D1 对照

如需先复测 V2 的原生阶段耗时，在 FFmpeg 可用的环境中运行 `python new_v2.py --input realityview/examples/pandaset/001 --max-frames 37 --seed 0 --panels --output output/new-v2/pandaset001`。开发机无桌面时不要传 `--display`。V2 入口固定使用 1.3B，以下教师对比另走官方入口。

```bash
python teacher_v35.py --models small --frames 17 --output output/v35-smoke-small --execute
python teacher_v35.py --models large --frames 17 --output output/v35-smoke-large --execute
python teacher_v35.py --inputs realityview/examples/pandaset/001 realityview/examples/nuscenes/000 --models small large --seeds 0 1000 --frames 37 --output output/v35-paired --execute
```

每个模型和种子启动一个独立进程。固定提示缓存复用，点云缓存按任务隔离。输出示例为 `output/v35-paired/large/seed-0/pandaset_001/generated.mp4` 和 `output/v35-paired/large/seed-0/run.json`。日志含实际参数、权重字节数、视频路径和推理子进程墙钟时间。此时间包含加载及视频编码，不可直接换算成模型 FPS。重复运行选新目录，脚本拒绝覆盖已有任务。私有原始多相机视频须先转换为官方准备好的场景目录，不能把 MP4 当作 `--inputs`。

| 名称 | 教师候选 | 采样器 | WOD FID ↓ | WOD FVD ↓ |
| --- | --- | --- | ---: | ---: |
| small | 1.3B 两步 | Euler | 16.84 | 159.86 |
| four（[独立入口](doc/REALITYVIEW_EXPERIMENTS.md)） | 1.3B 四步 | Euler | 15.78 | 147.46 |
| large | 14B 四步 | DMD | 14.88 | 135.89 |
| cost | 14B 两步 | DMD | 18.61 | 183.70 |

[论文表 2](https://arxiv.org/html/2611.40556v3)提供候选排序依据。这里列的是作者实验数据，不能代替本项目跟车实测。14B 的 DMD 采样器会给中间结果重新加噪，和论文后训练的 DMD 损失是两件事。相同 seed 不保证中间状态一致。

**通过条件**　同一任务固定输入、掩码、目标机位、首窗历史规则、种子和尺寸。先比较官方不加额外参考的结果。再加入 V3 两步候选。用同步留出实拍前摄做 MAE、LPIPS、边缘 F1、时序误差。虚拟跟车做同帧盲评，标注旁车失踪、重复车辆、重影、路沿和角落畸变。品川第 18–25 帧是回归样例，另加未参与选择的行程。不能用训练路线上的改善决定最终教师。若 14B 跟车退步或优势无法跨种子复现，就保留原 1.3B 教师。

## 4. D2 批量缓存与 V4 训练接口（待实现）

按行程和日期划分训练、调参与最终测试，再切窗口。先做一小批试导出，验证可完全重放，再批量运行。原始 latent 应从去噪器最终输出取得，不能从压缩视频重新编码成训练标签。

| 字段 | 要求 |
| --- | --- |
| 样本标识 | 路线、片段、帧号、时间戳、数据分组、相机与位姿约定 |
| 来源 | 官方提交、权重摘要、采样器、实际时间表、精度、尺寸、提示、VAE 版本 |
| 输入 | 投影、有效与运动掩码、内外参、参考图编号、初始噪声、重加噪记录或可复现的随机状态 |
| 窗口 | 首窗与续窗标记、有效长度、补齐位置、历史潜变量及其来源、前一窗标识 |
| 监督 | 最终干净潜变量、可用的真实留出目标、可见区域和动态物体标注 |
| 校验 | 输入与标签摘要、形状、非有限值检查、相同条件重放差异、是否含未来信息 |

**V4.0**　先适配通过验证的 1.3B，优先四步，保留两步。V4.1–4.2 做因果短窗和计算复用。V4.3 再测试冻结 14B 辅助监督，不能把 DMD 采样中间更新直接当作 Euler 速度。

**V5**　同容量四步到两步、两步到一步分开验证，记录三个以上窗口的滚动误差。端点缓存无法替代 DMD 的双向教师与辅助去噪器，也无法满足 DTR 的连续时间查询。

**开发机应交回**　代码提交号、环境版本、运行命令、每个候选的结果表、首帧和稳态测量、显存峰值、失败帧和视频对照、教师选择依据。完成 D1 后再决定是否投入大规模推理和训练。后续按[总计划](NEW_V2-V6.md)分别验收。
