# Reality View Render

用同步行车影像、相机位姿和深度生成车外跟拍视频。这是基于 [DriveRender](https://github.com/XUjiayi777/DriveRender) 的独立实验。画面会缺车、重影或补出不存在的结构，仅用于研究与离线回放。

**[全脉络档案 · 官方实现 → V1–V21 → V22 实验](reports/12-atlas.html)**：逐版技术链路、22 张动态 SVG 架构图、逐版视频/截图、可复算的速度—画质对照和 V22 阴性实验结果。配套原始长文 [技术时间线](docs/atlas/timeline.md)、[独立基准核算](docs/atlas/benchmark-synthesis.md) 与 [V22 实验记录](docs/atlas/V22-experiment.md)。

**[论文 × 官方代码精读 · 从 Eq.1 到 rollout.py](reports/13-paper-code.html)**：15 张细致动态 SVG，逐章对照官方论文 v3 与参考源码的几何条件、四流 DiT、自回归/流式推理、三阶段蒸馏训练、实验证据和发布缺口；并根据结论给出我们自研工程 A1–A6 改进计划（[精读报告](reports/13-paper-code.html) · [改进计划](docs/official/our-improvement-plan.md) · [源码/论文笔记](docs/official/)）。

**[训练特辑 · 论文、架构与训练路线](reports/15-training-special.html)**：15 张新动态 SVG，综述 MeanFlow/iMF、AnyFlow 2.0、FlashRender、Waypoint-2、GenOne、Pixel-space diffusion 六篇、DLSS 4–4.5 与 Tesla Reality View 公开说法；附独立的 Pixel-wise diffusion 专题、[13 篇原始论文下载](docs/training/papers/)、[深读笔记](docs/training/notes/) 和 [G0–G5 训练路线](docs/training/README.md)。

**训练实跑补充**：[A1 官方运行时重测](docs/experiments/A1-official-runtime.md) · [A2 输入契约](docs/experiments/A2-geometry-reference.md) · [Q/S 第一轮训练记录](docs/experiments/QS-actual-runs.md)：Q3 三 seed 真实前摄约5%改善、Q1 视觉否决、S1 一步候选、S2 部分完成；默认未切换。另见 [补充论文库](papers/training-special/README.md)（含 PixelFlow/pMF/DiP/PiD/Video-PiD 原文）与 [14 · 深度研究/实跑读本](reports/14-training-special.html)（12 张动态 SVG）。

**[项目进展与视频](reports/02-progress.html#v21) · [官方与各版对照](reports/09-base.html#v21) · [作者原理和代码](reports/11-official.html) · [下一步](TODO.md)**

## 当前结论

画质仍看 **V15 两步**。V21 重新训练了跟车首窗和续窗的一步输出层。与 V20 相比，旁车所在区域的像素差下降了，但白车车顶仍有横纹，车尾会融进路面。品川第 18–24 帧改用续窗两步时，能看清更多车门和车窗。

| 方法 | 三段对官方 MAE ↓ | 品川 37 帧耗时 | 首帧等待 | 离线吞吐 |
| --- | ---: | ---: | ---: | ---: |
| 官方两步 · 无额外源图 | 基准 | 5.076 秒 | 2.454 秒 | 7.29 帧/秒 |
| V15 两步 · 加源图 | 6.70 | 5.740 秒 | 2.900 秒 | 6.45 帧/秒 |
| V20 一步 | 16.56 | 4.148 秒 | 2.072 秒 | 8.92 帧/秒 |
| V21 一步 | 15.98 | 4.136 秒 | 2.077 秒 | 8.95 帧/秒 |
| V21 首窗一步、续窗两步 | 13.43 | 4.922 秒 | 2.063 秒 | 7.52 帧/秒 |

- **画质**　使用相同投影和同种子，比较三段 320 × 192 跟车画面。官方行使用作者组件和本地尺寸适配。MAE 表示与官方无参考输出的差异，跟车视角缺少对应实拍。与加参考两步对照的误差另列在 [V21 报告](reports/09-base.html#v21)。
- **速度**　RTX 3060 12 GB，预热后五组在品川轮换三轮，取中位数。总耗时含条件处理、编解码和去噪，排除投影、模型加载、传输及写盘。V20 与 V21 一步的总耗时只差 12 毫秒，未观察到可靠提速。
- **时延**　首窗 17 帧需要段尾参考。10 Hz 采集时还需等待 1.6 秒才收齐，整窗吞吐不能代表实时响应。实际浏览器交付见 [V17–V18](reports/02-progress.html#v17)。

[运行 V21](docs/versions/V21.md) · [画质数据](benchmarks/v21.json) · [三轮计时](benchmarks/compare21.json) · [官方逐站对照](reports/09-base.html#flowaudit)

## 按目标开始

| 目标 | 入口 |
| --- | --- |
| 先跑通基础推理 | [快速开始](#先跑一个小例子) |
| 复现官方机位和两步质量 | [V15 环境与输入](docs/versions/V15.md) |
| 测试最新跟车模型 | [V21 后训练与推理](docs/versions/V21.md) · `python run.py v21 --help` |
| 准备四路或六路输入 | [多相机准备](docs/legacy.md) · [浏览器回放](docs/versions/V17-V18.md) |
| 找源码、旧实验或复现说明 | [代码地图](rvr/README.md) · [版本索引](docs/README.md) · [报告索引](reports/README.md) |

## V1 到 V21 分别改了什么

早期版本按实验记录回溯。每行写出当时改动、结果和遗留问题。不同输入、分辨率、预热和显示方式下的速度不能直接排名。

### V1–V8　从单图到多路跟车

| 版本 | 相比之前做了什么 | 实测与取舍 |
| --- | --- | --- |
| [V1](reports/02-progress.html#v1) | 依据论文和权重实现单图、相机射线、Wan 编解码和采样。 | 跑通旋转视角，无法用单图验证平移视差和遮挡。 |
| [V2](reports/02-progress.html#v2) | 同步四路、六路相机，用深度和估算标定投到同一跟车视角。 | 看到了车外道路。比例不一致、旁车错位和空洞成为主要问题。 |
| [V3](reports/02-progress.html#v3) | 用车速和视觉里程计约束位姿，加入 DA3、时序深度、动态掩码和 VAE 缓存。 | 让深度与运动使用相同尺度。相机标定和转弯误差仍会影响结果。 |
| [V4](reports/02-progress.html#v4) | 连续处理 317 帧，跨窗保留缓存。V4.2 增加后摄校色和镜头交接。 | 在约 891 米路段回放 31.7 秒，覆盖 15 个窗口边界，仍缺连续地标真值。 |
| [V5](reports/02-progress.html#v5) | 去掉画外镜像，利用历史静态点补洞。V5.1 比较 DA3、MoGe-3 和混合深度。 | 上角重复物体减少。公开六路前摄静态误差中位数为 DA3 1.05 px、MoGe-3 1.21 px，保留 DA3。 |
| [V6](reports/02-progress.html#v6) | 精简末层查询、历史和参考条件，保留投影几何，试验轻量编解码器。 | 两步预览 320 × 192 达 12.37 帧/秒。过度裁剪丢近车，缩窗出现彩色碎块。 |
| [V7](docs/roadmap-v19.md) | 检查前摄到 B 柱镜头的交接，对比四路、六路和运动补偿。 | 分开看原始投影与生成结果。靠自车位姿搬运旧点会把移动目标留在错误位置。 |
| [V8](docs/versions/V8.md) | 修正路沿和邻车几何，首次对比直接跳步与拟合一步输出层。 | 640 × 368 上对两步结果的 LPIPS 从 0.154 降至 0.112，仍有额外车辆框。 |

### V9–V16　训练学生，与官方实现对齐

| 版本 | 相比之前做了什么 | 实测与取舍 |
| --- | --- | --- |
| [V9](docs/versions/V9-V10.md) | 扩大教师配对数据，加入 LoRA 与训练回放，独立评测留出场景。 | nuScenes mini 两场景 LPIPS 从 V8 的 0.1868 降到 0.1508，生成 8.56 帧/秒。 |
| [V10](docs/versions/V9-V10.md) | 压缩一步模型的执行路径并导出独立推理权重。 | 同组生成 24.16 帧/秒，首批 0.94 秒，LPIPS 回到 0.1868。只能作为速度候选。 |
| [V11](docs/versions/V11-V12.md) | 接入浏览器回放，在 V10 结果上增强高可信静态区域，保留动态与无效区域。 | 四路短片模型 22.03 帧/秒，含叠车和 JPEG 接收解码约 16.19 帧/秒。增强不反馈进模型。 |
| [V12](docs/versions/V12.md) | 接入作者源码，复查网络、掩码、调度器、相机和深度校正。 | 预投影六路 317 帧约 6.57 帧/秒。区分官方组件和自研近似路径。 |
| [V13](docs/versions/V13.md) | 在 3060 上比较仅终点训练与额外 DMD 更新。 | 东京 LPIPS 由 0.24950 降到 0.24550，但像素差由 24.22 升到 24.42，收益不一致。 |
| [V14](docs/versions/V14.md) | 只输出当前潜帧，区分输入时间、模型生成和浏览器回执。 | 缩短观测依赖。小规模微调贡献有限，仍需要跟踪丢帧和最新画面延迟。 |
| [V15](docs/versions/V15.md) | 采用作者两步、固定提示、完整 Wan 与跟车机位，接入 Pi3X 和雷达对齐。 | PandaSet 001 的 29 帧入口校验逐像素一致。保留为跟车画质基线，边角和旁车仍会变形。 |
| [V16](docs/versions/V16.md) | 在短窗学生上重新对齐教师噪声，对比仅终点与 DMD。 | DMD 在日本前摄改善感知差异，但 20 张中 19 张的 MAE 更高。后续速度试验采用仅终点权重。 |

### V17–V21　最新画面、时延与跟车历史

| 版本 | 相比之前做了什么 | 实测与取舍 |
| --- | --- | --- |
| [V17](docs/versions/V17-V18.md) | 优先处理最新输入，测量排队、GPU 分段耗时和浏览器交付。 | 四路最新观测模式约 2.66 张新图/秒。缓存的预览更新不能计入扩散生成次数。 |
| [V18](docs/versions/V17-V18.md) | 同一潜变量做流式与独立两次解码，融合当前投影，检查跨镜头车辆交接。 | 约 2.61 张新图/秒。品川白车在投影稀疏时消失，跟车画质低于 V15。 |
| [V19](docs/versions/V19.md) | 复测停顿，拆开解码与融合，用三组真实历史续窗试验 PSR 一步输出层。 | 配对误差下降。未检验从噪声首窗开始的连续生成，长尾停顿仍需定位。 |
| [V20](docs/versions/V20.md) | 扩至 12 组前摄条件，分别测试真实生成历史、全量条件、Wan 与 Tiny、激光补点。 | 三段整窗离线吞吐 9.02 帧/秒，首帧约 2.06 秒。训练只覆盖有实拍历史的续窗，跟车旁车仍变形。 |
| [V21](docs/versions/V21.md) | 改用跟车数据，分别拟合首窗、教师历史续窗和学生历史续窗，支持混合步数。 | 对带参考两步教师的 MAE 从 16.06 降至 15.46。边缘 F1 几乎不变，品川车窗与车门在续窗两步时更清楚。 |

后续版本沿用[对照与发布约定](reports/README.md)，记录相同输入的官方基线、上一版和本版，以及不能直接比较的条件。

## 先跑一个小例子

下面用 Windows PowerShell 和支持 BF16 的 NVIDIA 显卡验证基础推理。需要 Python 3.11+、curl.exe 和约 10 GB 可用磁盘。`fetch.py` 会下载并校验两份 1.3B 权重。

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python fetch.py
curl.exe -fL -C - -o vae/diffusion_pytorch_model.safetensors https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/main/vae/diffusion_pytorch_model.safetensors
.\run.cmd --image examples/chase.jpg --steps 2 --height 192 --width 320 --yaw 4 --out output/demo.mp4
```

这个例子只验证单图旋转和模型读取。复现跟拍效果还需标定、投影和作者固定提示。按 [V15 准备说明](docs/versions/V15.md) 配好官方源码、环境和提示缓存后，从仓库根目录运行以下命令。

```powershell
python run.py v15 --official $env:DR_OFFICIAL --case "$env:DR_OFFICIAL/realityview/examples/pandaset/001" --out output/v15/panda
```

## 项目入口

```powershell
python run.py --list
python run.py v15 --help
python run.py geometry --help
python -m unittest discover -v
```

- 保留 `infer.py`、`fetch.py`、`live_view.py`、`run.cmd` 和 `start_live.cmd`。原来单独执行的实验脚本改用 `python run.py 脚本名 参数`，也接受带 `.py` 的名称。比如 `python run.py six_eval.py --help`。
- [rvr/](rvr/) 按用途组织代码，[tests/](tests/) 放回归测试，[assets/](assets/) 放下载清单、文本缓存和实时页。基础依赖只覆盖单图入口，多相机、评测和训练另需各版本文档列出的环境。
- [reports/](reports/) 中的 HTML 请克隆后直接用浏览器打开。[examples/](examples/) 只含早期公开样片。V21 四格对照在本机 `output/v21/official.mp4`，完整影像版在 `output/base15/study.html`，其余本地输出在 `output/`，中间缓存放在 `tmp/`。私人录像、模型权重和训练产物不入库。
