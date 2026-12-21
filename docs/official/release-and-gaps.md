# 官方 DriveRender 发布完整性 / 论文 ↔ 代码差异独立审计

> 审计角色：独立审计员（gap-auditor）  
> 审计日期：2026-12-20  
> 写入范围：仅本文件 `docs/official/release-and-gaps.md` 与 `docs/official/release-and-gaps.json`。未改其他文件，未改官方参考 checkout，未访问外网或模型 API。

## 0. 审计对象、路径约定与结论摘要

### 0.1 对象与路径约定

| 对象 | 路径 / 标识 | 说明 |
| --- | --- | --- |
| 官方外层 repo | `F:\AgenticRobot\driverender_github\DriveRender-official` | `git rev-parse HEAD` = `1179cbdd0229e3dc89946d66f1fa25508086a627`；`origin` = `https://github.com/XUjiayi777/DriveRender.git`；`main` 最新提交 `1179cbd Simplify README`；外层 `git ls-files` 共 745 个文件。 |
| 外层 repo 内的嵌套 clone | `...\DriveRender-official\DriveRender` | 自带 `.git`，**同一 commit `1179cbdd...`、同一 origin**；`git ls-files` 同为 745 个文件；外层 `git status` 将整个目录列为 untracked。它是本地 checkout 的嵌套副本，不是官方额外一版代码。 |
| 独立的 `realityviewrender` 参考目录 | `F:\AgenticRobot\driverender_github\realityviewrender` | commit `dd42a46d8d76b638221baff60f1e19662bab6d11`，origin = `https://github.com/tutan123/realityviewrender.git`。它是**我们自己的 GitHub 仓库快照**，不是官方 DriveRender。 |
| 我们的自研工程 | `F:\AgenticRobot\DriveRender` | HEAD `e54161445fbe520c1f2f2a9136769eedf2d0d51d`（V21 相关提交），origin 同为 `tutan123/realityviewrender`。其中 `1.3b_2step.safetensors`、`1.3b_4step.safetensors` **仅属于本工程**，不是官方 repo 内文件。本报告不评价、不重做 V1–V22。 |
| 论文纯文本 | `F:\AgenticRobot\DriveRender\paper.txt` | 1642 行；arXiv:2611.40556v3（见 `paper.txt:81`）。本报告中的 `paper.txt:<行>` 都指此文件。 |

**路径/行号引用约定：** 下文的 `README.md`、`LICENSE`、`THIRD_PARTY_NOTICES.md`、`driverender/...`、`preprocess/...`、`realityview/...`、`scripts/...`、`tests/...` 都以**外层官方 repo 的 git 跟踪路径**（canonical path）为准，行号与本地可直接读取的物理别名一致。由于 Windows 大小写不敏感，本机上外层 tracked `driverender/` 与嵌套 clone 根目录 `DriveRender/` 合并：例如 canonical `driverender/cli.py` 在本机物理上读作 `DriveRender-official/DriveRender/cli.py`；而嵌套 clone 自己的包副本在 `DriveRender-official/DriveRender/driverender/cli.py`。我已逐文件 SHA-256 比较：外层 `driverender/` 下 28 个 tracked 文件与嵌套 clone 的 `driverender/` 包内容一致；外层 `driverender/cli.py` 等物理落在合并目录中的副本与内层对应文件也一致。**这是本地 checkout 布局/大小写碰撞，不是上游重复代码缺陷。**（证据：外层与内层 `git ls-files` 均为 745 项；外层 `git status --short` 列出 `?? DriveRender/...`；内层 `git status --short` 把合并进其根目录的外层文件列为 untracked；`git diff --stat` 两者均为空；逐文件 SHA-256 全等。）

**本地验证口径：** 本次没有官方权重随 repo 下载，也没有外网下载；完整 GPU 推理、论文指标复现和训练均**未执行**。只做了 CPU 级 CLI dry-run 与单元测试（使用的是本机 `F:\anaconda\envs\echoavatar\python.exe`，Python 3.13.14 / torch 2.8.0+cu128 / numpy 2.2.6 / scipy 1.16.2 / cv2 4.12.0，并非官方 pin 的 Python 3.12 / torch 2.10.0 环境；测试时设置 `CUDA_VISIBLE_DEVICES=-1`、`PYTHONDONTWRITEBYTECODE=1`、`NUMBA_CACHE_DIR` 指向临时目录，未改官方源文件）。详细结果见 §9。

### 0.2 最重要的 10 条发现

1. **官方 repo（commit `1179cbd`）是“推理发布”，不是可复现训练的发布。** README 明确说训练代码和建数据集工具“future update”（`README.md:34`）。对全部 tracked `.py` 做关键词检索：`optimizer`、`guidance`、`PSR`、`distill`、`teacher`、`loss`（训练意义）均为 0；仅存在推理加载、去噪前向和采样器；README 的“1–4 步”是使用已蒸馏好的 checkpoint 推理，不是训练。 
2. **论文的三个训练核心全部缺失：** Eq.3 联合 text+geometry guidance distillation（`paper.txt:407-422,1208-1222`）、Eq.9 progressive step reduction（`paper.txt:423-433,1223-1248`）、Eq.10 geometry-anchored rollout DMD / 双向 teacher / auxiliary denoiser（`paper.txt:434-468,1249-1285`）。没有任何训练 loss、teacher 权重加载、optimizer、DDP/checkpoint 恢复或训练数据加载器。
3. **`--sampler dmd` 是推理采样调度，不是论文的 DMD 训练。** `driverender/configs/models.json:4-18` 指定 `14b -> dmd`、`1.3b -> euler`；`driverender/cli.py:39-43` 只是选择器；`driverender/diffusion/flow_match.py:5-26` 的 `dmd` 仅做“干净估计 + 重新加噪”的逐步推理公式。不能据此声称官方发布了 DMD 训练/Teacher。 
4. **`realityview.streaming` 是真实实现的流式推理入口，不是只有离线预处理。** 它连接 Pi3X 逐时间戳重建 worker、投影 cache、`driverender.rollout.generate_windows` 和因果 VAE 状态（`realityview/streaming/__main__.py:13-96`、`streaming/pipeline.py:112-154`、`streaming/reconstruction.py:79-121`、`driverender/rollout.py:124-227`、`driverender/models/wan_video_vae.py:292-345`）。在 canonical 内层 clone 根目录实测 `python -m realityview.streaming ... --dry-run` 退出码 0（见 §9）。
5. **但该 streaming 路径刻意放弃多帧 coverage-aware warping：** `realityview/streaming/__main__.py:71` 直接 `cfg["coverage_warping"] = False`，只对当前时间戳独立投影；论文 Eq.2 的“先最近帧、再逐步填补缺口”的完整实现位于离线 `realityview.prepare` 的 `render.project()`（`realityview/render.py:117-151`，`realityview/prepare.py:34-75`）。因此“官方有 Eq.2 实现”与“streaming 默认跑 Eq.2”是两回事。
6. **RealityView 的发布推理路径是 reference-free 的。** `driverender/dataset.py:185-194` 对 RealityView 设 `history_video=None`；`driverender/rollout.py:32-34,91-104` 仅当 `history_video is not None` 才选 0–2 张参考帧，所以 RV 的 examples/streaming 实际没有参考帧 token；Waymo shifts 路径才有每窗随机 2 张参考帧。加上 README 自述权重“尚未在 RealityView 数据上大规模训练、early preview”（`README.md:89`），不能把官方 RV 输出当成论文完整“geometry + reference”系统在 RV 上的等质结果。
7. **Checkpoint 清单存在文档/配置/论文三方不一致：** README 下载表只列 `14b_1step/2step/4step` 与 `1.3b_2step`（`README.md:84-98`）；`driverender/configs/models.json:12-17` 和 `tests/test_realityview_streaming.py:63-76` 还列了 `1.3b_4step.safetensors`；README 的视觉对比图注也写“1.3B results at 2 and 4 steps”（`README.md:330`）。反过来，论文 Table 2 报告了 **1.3B 的 1/2/4 步**（`paper.txt:571-576`），但 config 没有 `1.3b_1step`。README 未给 1.3B 4-step 的下载命令，HF 上是否实际可下无法在离线审计中确认。
8. **官方 checkout 中没有任何权重二进制、没有 model card。** `git ls-files` 无 `.safetensors/.pth/.pt/.ckpt`，磁盘上也没有；权重只以 HF `jxugl777/DriveRender` 链接/下载命令出现（`README.md:23,84-110`）。README 的 early-preview/LightVAE 软化细节是仓库内唯一“模型限制”表述（`README.md:89,307`）；仓库无 `MODEL_CARD.md`、`CITATION` 外的模型卡文件。**本地权重仅属于我们的工程**：`1.3b_2step.safetensors` 与 `1.3b_4step.safetensors`（仅作旁证，见 §3.3）。
9. **`realityview/evaluate.py` 不是论文的生成质量评测。** 它只在单个场景的 Pi3X 原始 depth 缓存上，对静态 LiDAR anchor 像素按 4:1 划分 train/held-out，比较 raw depth 与 KNN 校正 depth 对 LiDAR 的 mean absolute relative error（`realityview/evaluate.py:17-76`）。仓库没有 FID/FVD/IQ/NTA-IoU/NTL-IoU/CLIP-V/PSNR/LPIPS/RErr/TErr 或 NFE/耗时的生成评测实现；对 tracked `.py/.md` 检索这些指标名只命中 `evaluate.py`/`alignment.py` 中的 `absrel`（`realityview/evaluate.py:62-76,97`；`realityview/preprocessing/alignment.py:164-180`）。因此论文 Table 1–5、S1–S5 的生成质量结果**不能仅凭 release 本地复现**。
10. **官方强项在几何/数据基础设施，而非训练可复现性；代码测试只到单元/回归层。** 已发布：四套原始数据 converter（Waymo/nuScenes/AV2/PandaSet，`preprocess/cli.py:8-32`）、Pi3X 深度+LiDAR KNN、GMOS-S 运动 mask、曝光、相机轨迹、Eq.2 投影、黑车 mesh 合成（`realityview/prepare.py:25-157`、`realityview/render.py:117-163`、`realityview/vehicle.py:104-154`）；但训练所需 78,876 条“随机 8 个候选横向位移 × 双重重投影 + 跨相机对 + Qwen 描述随机选择”的构建器（`paper.txt:1287-1321`）不存在。7 个测试文件共 35 个测试方法，多为 CLI/mock/CPU 小模块测试，7 处 `skipUnless` 依赖 CUDA 或本地 VAE 权重（`tests/test_acceleration.py:119,135,149,171,187`；`tests/test_vae_options.py:93-96,136`）。本地 CPU 跑得 27 pass / 7 skip / 1 fail（唯一 fail 是 Windows `Path` 反斜杠与测试硬编码 `argoverse2/161/` 的比较，`tests/test_realityview_streaming.py:95-103`）。

---

## 1. 官方发布范围（release inventory）

### 1.1 文本/配置/安装元数据

| 项目 | 事实与证据 |
| --- | --- |
| 项目定位 | 标题 “DriveRender: Geometry-Grounded Few-Step Generative Rendering for Driving Scenes”；声明合成 1–4 步去噪（`README.md:1,30`）。README 说 2026-12-19 发布首版代码与权重（`README.md:34`）。 |
| 安装说明 | `conda create -n driverender python=3.12`，`pip install -r requirements.txt`；需 BF16 NVIDIA GPU；测试过 PyTorch 2.10 + CUDA 12.8（`README.md:50-58`）。`environment.yml:1-10` 指定 Python 3.12 + pip `-r requirements.txt`。 |
| 构建元数据 | `pyproject.toml:1-49`：包名 `driverender` 0.1.0，`requires-python >=3.12,<3.14`；依赖 `torch==2.10.0,torchvision==0.25.0` 等；入口 `driverender = driverender.cli:main`、`driverender-preprocess = preprocess.cli:main`（`pyproject.toml:30-32`）；打包 `driverender*`, `preprocess*`, `realityview*`（`:37-39`）并声明配置/数据 package-data（`:41-49`）。 |
| 依赖 pin | `requirements.txt:1-23`：`torch==2.10.0`, `torchvision==0.25.0`, `triton==3.6.0`（仅 `linux` + `x86_64`，`:3`）, `numpy==1.26.4`, `opencv-python-headless==4.11.0.86`, `scipy==1.17.1`, `transformers` 由 `pyproject.toml:20` pin `4.57.6` 等；末尾 `-e .`。README 另要求用户 clone/安装 Pi3、gmos 到 `3rdparty/`（`README.md:74-80`）。 |
| 安装/检查脚本 | `scripts/check_environment.py:10-44` 检查 NVIDIA CUDA、BF16 小矩阵和 fused RoPE；`scripts/install.py:77-142` 可选安装/构建 FlashAttention（自动优先 FA3 Hopper/FA2 其他），`--attention-only` 可复用基础依赖（`:145-175`）。脚本从 GitHub 下载源码/构建，不在本次离线审计执行。 |
| 许可 | 源码 Apache License 2.0（`LICENSE:1-4`；README 自述 `README.md:360`）。第三方声明见 `THIRD_PARTY_NOTICES.md:3-21`。 |

### 1.2 推理入口与包内实现（已发布、真实代码）

| 入口/能力 | 证据 | 边界 |
| --- | --- | --- |
| 标准 CLI / 模块 | `inference.py:4-7` 只是 `from driverender.cli import main`；`driverender/__main__.py:1-2` 同样转 `main`；`driverender/cli.py:206-242` 解析 `--cases` 或 `--shift-m`；`:245-350` 验证/加载/推理/写 `generated.mp4` 与 Waymo 的 `run.json`。 | 主要面向预渲染输入；`--cases` 可含 legacy RealityView 输入（`:211-214`），但 README 推荐 RV 专用入口。 |
| 共享生成管线与 DiT | `driverender/loading.py:64-165` 从 checkpoint state dict 推断 student 尺寸（`:48-61`）并 `strict=True` 加载；`driverender/models/wan_video_dit.py:264-459` 定义 `WanModel`（融合自 Wan 2.1 / DiffSynth）；`driverender/pipelines/wan_video_driverender.py:20-131` 实现单窗去噪；`driverender/models/wan_video_vae.py:271-409` 因果 VAE；`driverender/models/wan_video_text_encoder.py:124-164` UMT5 encoder/tokenizer。 | 模型代码实际存在；但只能按 checkpoint 的 student 状态加载；没有训练器/teacher/aux 模型类。 |
| 调度器 | `driverender/diffusion/flow_match.py:5-26`：只接受 `euler` 与 `dmd`；`sigmas=5*linspace(1,0,steps+1)/(1+4*...)`；`euler` 是欧拉一步；`dmd` 是“clean estimate + re-noise”推理调度。 | 是 inference sampler；**不是** Eq.10 训练 DMD。 |
| RealityView 已准备输入 | `realityview/inference.py:10-46`；`realityview/config.py:150-163`（`--example` 指向 `examples/argoverse2/161_preview`，17帧）；`README.md:195-204`：`--scene 161/353/000/001` 或省略运行四例；`realityview/config/examples.yaml:1-6` 映射到四个 `prepared_inputs` 目录。 | 官方 repo 自带四场景预处理输入与 17 帧 preview，不需要原始数据；仍需外部权重/Wan 文件及（首次运行的）依赖。challenge 数组实测见 §1.5。 |
| RealityView streaming | `README.md:206-284` 给出单/双 GPU 命令和选项；`realityview/streaming/__main__.py:13-96` CLI；`plan.py:18-57` 窗口计划/输出/cache；`cache.py:23-95` 版本化 cache 读写；`pipeline.py:41-154` CUDA/BF16/权重校验、worker、临时目录输出；`reconstruction.py:25-121` Pi3X 逐时间戳 worker、投影任务池、writer；`graph.py:33-100` CUDA Graph Pi3X；`rope.py:33-84` Triton RoPE 缓存。 | 只有真实 GPU 与外部 Pi3X/GMOS-S/sedan/Wan/DriveRender 权重齐备时才能运行；README 的 path 依赖用户先按 `preprocess` 准备数据和按 §Setup 下载第三方权重。dry-run 可 CPU 预览（见 §9）。 |
| 离线 RealityView prepare | `realityview/prepare.py:196-217` `main()`；`:160-193` `prepare_scene`；`:25-117` `projection_stream`；`realityview/render.py:117-151` Eq.2 coverage-warping；`realityview/preprocessing/` 下 Pi3X depth、LiDAR alignment、GMOS-S、曝光、过滤、相机与轨迹适配。 | `README.md` 本身没有直接给 `python -m realityview.prepare` 的命令，但 `realityview/config.py:262` 的缺目录报错提示要求先运行它；数据/模型下载在 `README.md:74-80,112-130,187-193` 与 `preprocess/preprocessing.md`。 |
| Raw dataset converters | `preprocess/cli.py:8-32,81-87` 调四套 processor；`preprocess/preprocessing.md:5-14` 列出 Waymo/nuScenes/AV2/PandaSet 下载与转换；输出格式/路径 `:124-135`；四个 requirement 文件见 `preprocess/requirements/`。 | 原始数据转换（传感器、标定、pose、LiDAR、动态标注等）；**不是**训练样本构建器。各数据集 SDK/许可外部提供。 |
| `preprocess/prepare_cases.py` | 顶部 docstring：`Copy prepared DriveRender cases into a portable inference-only data bundle`（`:1-3`）；把已 prepared 的 cases 复制/哈希/写 `meta.json`/打包（`:58-180`）。 | 是“推理输入打包”，不是生成 Waymo shifts 的几何数据。 |
| 配置 | `driverender/configs/models.json:1-20`、`driverender.yaml:1-7`、`model_configs.py:1-13`；`realityview/config/*.yaml`。 | `driverender.yaml` 只有 `latent_encoder.use_source_masks=false`, `use_point_cloud_masks=true`, `use_motion_mask=true`, `inference.null_history=false`；其余选项取代码默认。`models.json` 是 checkpoint/步数/sampler 的唯一映射表。 |
| 测试 | 7 个文件，35 个 `def test_*`：`test_acceleration.py`, `test_inference_cache.py`, `test_lane_change.py`, `test_realityview_inference.py`, `test_realityview_streaming.py`, `test_rollout.py`, `test_vae_options.py`。 | 见 §1.4 / §9：覆盖 CLI、cache、调度、小模型/加速、streaming schedule、VAE 基础；无训练、无质量/指标评测、无真实官方 checkpoint 的端到端评测。 |
| 资产 | `assets/teaser.png` 等 7 个图/webp；`examples/shift_3m.json`（6 cases）、`shift_4m.json`（5 cases）；`realityview/examples/` 四个 prepared 场景 + 161_preview + 若干相机 pose/masks/帧。 | README 引用的 HF 数据集 `jxugl777/DriveRender-Waymo-Shifts` 不随 repo 附带（`README.md:149-154`）。 |

### 1.3 发布中“能运行”与“仅代码/外部依赖”的界线

- **可核对且不依赖网络/权重的部分：** CLI 解析、manifest/scene 选择、数据校验路径（`driverender/dataset.py:45-136`）、dry-run、cache 校验、`realityview/evaluate.py` 的 depth 对齐诊断（需要已有 Pi3X depth 缓存和 LiDAR）、单元测试中 mock/CPU 部分。
- **代码已发布但需要外部权重/依赖：** DriveRender 推理（本 repo 无权重）；RealityView 预处理需要 Pi3X、GMOS-S/SAM2.1/Pi3 encoder 权重与 sedan mesh、以及 raw/processed 数据；streaming 需要上述全部和 CUDA GPU、Triton/FlashAttention（可选）。
- **未发布/不能“运行出来”的：** 论文训练（监督、guidance distillation、PSR、rollout DMD）、训练数据集构建、Qwen 描述生成/随机 prompt 采样、论文完整生成质量评测/计时结果。详见 §4–§6。

### 1.4 测试清单的覆盖事实

- `tests/test_lane_change.py:9-33`：只 mock `run_cases`，验证 signed shifts → case 数量/方向/场景过滤。
- `tests/test_realityview_inference.py:11-45`：临时 YAML/目录 + mock `run_cases`；真正执行 `--example ... --dry-run` 的仅含 17 帧 preview 的 CLI 校验（`:26-29`）。
- `tests/test_rollout.py:13-107`：`window_plan`、尾部 padding、因果卷积、mock Pipe 的 stream encode/decode 帧数；没有真实 DiT/VAE 权重或质量。
- `tests/test_inference_cache.py:17-78`：prompt/point cache 的 hash、损坏、部分命中失效、只读 cache。
- `tests/test_acceleration.py:59-203`：小 DiT CPU 数值一致性、RoPE cache、最后层 query slice、text/condition cache；5 个 GPU 条件测试（`skipUnless(torch.cuda.is_available())`）覆盖 fused RoPE/compile/CUDA Graph。
- `tests/test_vae_options.py:15-161`：Wan/LightVAE options 解析、默认参数、attention priority、VAE 历史缓存、CUDA Graph（1 个需本地 Wan+LightVAE 权重的 split/stream/hybrid 测试，1 个 CUDA 测试）。
- `tests/test_realityview_streaming.py:19-181`：streaming parser/dry-run/cache 读写/worker 缺失窗口等待/vehicle 可见 alpha 保留/尾部补帧；没有真实 Pi3X 或 GPU 推理。
- **没有**测试目录中的 `realityview/preprocess` 全流程、`realityview/evaluate.py`、Waymo shifts 的 GPU 生成、Qwen/prompt 训练、任何论文指标、训练循环。

### 1.5 随 repo 附带的真实示例资产（实测只读）

- `realityview/config/examples.yaml:2-6` 指向四个 prepared 场景：AV2 161、AV2 353、nuScenes 000、PandaSet 001；另 `--example` 指向 `argoverse2/161_preview`（`realityview/config.py:150-157`）。
- 用 `numpy` 只读读取各 `masks.npz` 的 `shape`: `argoverse2/161` = `[159,480,832]`，`argoverse2/353` = `[156,480,832]`，`nuscenes/000` = `[196,480,832]`，`pandaset/001` = `[80,480,832]`，`argoverse2/161_preview` = `[17,480,832]`。这些是二进制数组，无行号；配套说明见 `README.md:195-204`、`realityview/streaming/__main__.py:1`（独立时间戳）与 `driverender/dataset.py:45-68`（≥17帧、480x832校验）。
- `examples/shift_3m.json:1-47` 含 6 个 case（负/正偏移混合），`examples/shift_4m.json:1-40` 含 5 个；README 的“±3m 五个左一个右、±4m 两个左三个右”与 manifest 一致（`README.md:140-147`）。

---

## 2. 权重、配置与参数

### 2.1 官方 repo 实际有哪些权重/配置证据

| 来源 | 模型/步数 | 证据 |
| --- | --- | --- |
| README 下载表 | 14B：1-step、2-step、4-step；1.3B：2-step | `README.md:84-98`；下载命令 `:93-98`；HF repo 链接 `:23`。README 明确说 lane change 示例用 14B/1 step，RealityView 示例用 1.3B/2 steps（`:91`）；14B 支持 1/2/4（`:156`）；RV streaming 说明 1.3B 用 steps=2、14B 可选 1/2/4（`:275`）。 |
| `driverender/configs/models.json` | 14b：sampler `dmd`，steps 1/2/4；1.3b：sampler `euler`，steps 2/4 | `models.json:4-18`（14b `dmd` + `14b_1step.safetensors`/`_2step`/`_4step`；1.3b `euler` + `1.3b_2step`/`_4step`）。`cli.py:15-20` 直接加载它生成 CHECKPOINTS；`:162-185` 据它解析 checkpoint，`--sampler` 未给时使用模型默认。 |
| 测试 | 断言存在 `1.3b_2step.safetensors` 与 `1.3b_4step.safetensors` | `tests/test_realityview_streaming.py:63-76` 逐个检查 1.3b 2/4 和 14b 1/2/4 的默认 checkpoint 名。 |
| README 视觉对比图 | 提到 1.3B 的 2/4 步 | `README.md:330` 的 alt：top row point cloud + 1.3B results at 2 and 4 steps；bottom 14B 1/2/4。 |
| 论文 Table 2 | Ours-1.3B 与 Ours-14B 均报告 1/2/4 步的 NFE/时间/FID/FVD | `paper.txt:560-576`（1.3B 行 `1/2/4`；14B 行 `1/2/4`）。 |
| 本地自研工程（非官方 repo） | `1.3b_2step.safetensors`、`1.3b_4step.safetensors`，各 `2,987,079,232` bytes | 只读文件属性；以及 safetensors 头部解析：每个 951 个 tensor、全部 BF16、总元素数 `1,493,491,264`（约 1.493B），无 `__metadata__`。**这不是官方 repo 的发布资产证据**；官方 checkout 的 `git ls-files` 无任何权重文件，磁盘也无。 |

### 2.2 结论与需确认项

- **README 明确列出的可下载 checkpoint 是 4 个**：`14b_1step`, `14b_2step`, `14b_4step`, `1.3b_2step`（`README.md:86-98`）。`models.json`/tests 多出的 `1.3b_4step` 是否是 HF 上实际公开权重，离线无法确认；README 未给下载命令，但图注/测试把它当作存在。 
- **`1.3b_1step` 不在 `models.json`，也不在 README 下载表，但论文 Table 2 报告了 1.3B 1-step 结果的数值**（`paper.txt:571-576`）。因此若要复现论文 1.3B 全 1/2/4 步表，release 的公开配置不支持 1-step；论文数值对应的 checkpoint 未在 repo 配置中命名。 
- 如果只看 README 的 RealityView 命令，`--model 1.3b --steps 2` 是唯一有文档且明确下载的 1.3B 组合（`README.md:200-201,223-224,249-250,275`）；`--model 1.3b --steps 4` 在 CLI 层面会通过（`cli.py:162-185` + `models.json:16`），但 README 未告诉用户下载哪个文件（除非 HF 可直接访问）。 
- 参数标签：README/论文称 14B、1.3B；论文 Table 2 的 `Params. (B)` 也是 1.3/14（`paper.txt:560-576`）；代码没有参数计数函数，只以 `DIT_CONFIGS` 指定 DiT 结构（`model_configs.py:10-13`：1.3b dim 1536/ffn 8960/heads 12/layers 30；14b dim 5120/ffn 13824/heads 40/layers 40）。**我们对本地 1.3B 权重的实测计数是 1,493,491,264 个 BF16 参数**（仅本工程权重），所以“1.3B”是名称/量级，不等于精确 1.30B；官方 14B 本地无权重，无法实测确认。 
- `--sampler` 的 README 未说明；`--model` 的 help 仍写 “Student size”（`cli.py:24-31`），`loading.py:48-61` 的 `student_config` 也只从 checkpoint 推断 student 尺寸。**这些命名支持“发布的是已蒸馏 student 推理”的判断，但不构成训练代码存在的证据。**

### 2.3 Model card / 权重许可

- 本地官方 checkout 无 `MODEL_CARD`、无权重文件、无权重卡片；唯一“model card 类”文本是 README 的 checkpoint 表、early preview 注、下载链接（`README.md:82-110`）。未能（且按任务不）访问 HF 页面，无法核实 HF model card 是否另有条款/限制。 
- README：原始源码 Apache-2.0；**模型权重和数据集遵循各自条款**（`README.md:360`）。第三方 notices 说明 Wan 权重保留自身条款（`THIRD_PARTY_NOTICES.md:6-7`），数据集 SDK/源数据有单独许可（`:21`）。不能把 Apache-2.0 源码许可直接套用到权重/数据再分发。 
- sedan mesh：README 下载链接（`README.md:187-193`）；notices 说明 Executive Sedan 为 vinish.dev，CC BY 4.0，且做了涂黑/简化着色/深度合成修改（`THIRD_PARTY_NOTICES.md:16-19`）。再分发渲染结果/模型时需保留归属与修改说明。

---

## 3. 论文 ↔ 代码差异矩阵（核心）

> 说明：`paper.txt` 是本地 `paper.txt`（v3）；“判定”区分 **缺失**（无实现）、**部分实现**（有代码但范围不同）、**仅推理**（训练缺失、推理有）、**名称不同义**、**不可本地复现**。

| # | 主题 | 论文/README 的说法（证据） | 发布的代码/配置事实（证据） | 判定 |
| --- | --- | --- | --- | --- |
| D1 | Eq.3 joint text + geometry guidance distillation | 在 frozen teacher 上做 3 种条件（full / text removed / geometry-related removed）预测，按 `v = v_base + w_text(v_full - v_text) + w_g(v_full - v_g)` 蒸馏进单步 student；`w_text=2.0, w_g=1.5`（`paper.txt:407-422`、`:1208-1222`、`:1350-1353`）。 | tracked `.py` 中 `guidance` 0 命中；`driverender/pipelines/wan_video_driverender.py:121-130` 每步只调用一次 `self.dit.denoise`/`dit_graph`；`driverender/loading.py:115-126` 只加载一个 `WanModel`；CLI `--sampler` 只有 euler/dmd（`cli.py:39-43`），无 `w_text`/`w_g`/CFG flags。 | **缺失（训练；推理也无 guidance 分支）** |
| D2 | Eq.9 progressive step reduction (PSR) | 从 32→16→8→4→2→1 逐步减半，stage 用 frozen teacher，student 初始化自前模型；给定区间 `[τ_j, τ_{j+1}]`，teacher 两步更新，student 一步匹配 `v*=(zτ−z^T_2)/(στ−στ+1)`（`paper.txt:423-433`、`:1223-1248`）。 | 无 `PSR` 关键词；无 teacher/optimizer/loss；`FlowMatchScheduler` 仅是推理 sigma/step（`flow_match.py:5-26`）；`--steps` 只允许 `{1,2,4}`（`cli.py:32-37`）。 | **缺失** |
| D3 | Eq.10 geometry-anchored rollout DMD | student 生成 extended rollout→取 S=3 连续窗口/15 latents→frozen bidirectional teacher + auxiliary denoiser；归一化 `g_DMD=(e_phi - e_psi)/mean(|bz - e_psi|)`；对 detached target 用 MSE surrogate；aux 单独用 flow matching；teacher frozen；只对 exit-step 保留梯度（`paper.txt:434-468`、`:1249-1285`、`:1362-1369,1384-1385`）。 | `teacher`/`auxiliary`/`optimizer`/`loss` 等训练词均无（仅 `student_config` 名字，`loading.py:48-61`）；`models.json` 只有 student checkpoint；`wan_video_vae.py`/`rollout.py` 没有 teacher/aux 模块或梯度步骤。`flow_match.py:5-26` 的 `dmd` 只是 inference 采样 re-noising 公式；`tests` 只调用 sampler 名字（`test_realityview_streaming.py:101`）。 | **缺失；`dmd` 名称不同义** |
| D4 | 采样步数/checkpoint 名称 | README 下载表：14B 1/2/4、1.3B 2（`README.md:84-98`）；论文 Ours-1.3B/14B 均 1/2/4（`paper.txt:571-576`）；正文说 1–4 步（`paper.txt:8-14,63-65`）。 | `models.json:4-18`：14b steps 1/2/4 sampler dmd；1.3b steps 2/4 sampler euler。README 表缺 1.3b 4-step 下载行，但图注/测试有 4-step；config 无 1.3b 1-step。 | **文档/配置/论文不一致；需要实测确认 HF 资产** |
| D5 | NFE / guidance branches | Table 2 注：NFE 按每个 classifier-free guidance 分支计数（`paper.txt:560-565`）；Table S2 对比 undistilled 150 NFE vs distilled 4/2/1 NFE（`paper.txt:1420-1438`）；正文 Table 1 的对比也依赖这些预算。 | 代码没有 CFG/guidance 分支；`rollout.py:221-226` 只返回 `denoiser_calls=len(windows)*steps`，每步一次 student pass；`--sampler` 只改 sigma/step 公式。 | **训练/评测 NFE 口径不可由 release 重算；推理只有单 pass** |
| D6 | Eq.2 coverage-aware geometric warping | 最近源帧先投影，然后按 `G←M⊙G+(1−M)⊙W` 逐源帧填补，更新 validity mask；动态点只取当前时间对应帧（`paper.txt:273-371`）；训练数据静态点窗口 “current + up to five preceding frames”（`paper.txt:1291-1297`）。 | 离线 `realityview/render.py:117-151`：`splat`/`eligible_holes`/`fill_static`/`owner` mask 更新，`source_indices` 支持 `history_frames` 或全时间排序（`:110-115`）；`realityview/prepare.py:34-75` 将 `hole_filter` 阈值与 `history_limit` 传入；`render.py:127` docstring 明确 “Apply the mask update from Eq. 2”。**但** streaming `realityview/streaming/__main__.py:71` 设 `coverage_warping=False`；streaming 的 `reconstruction.Projector` 只传 `independent=True` 的当前帧（`reconstruction.py:45-76`），不做跨帧填补。RV YAML 默认 `temporal_mode: causal, history_frames: 10`（`realityview/config/argoverse2.yaml:18-20` 等），与论文训练的 5 帧历史并非同一设置。 | **离线预处理有实现；streaming 默认关闭；训练数据的随机位移/双重重投影未实现** |
| D7 | 输入/训练数据管线 | 798 Waymo 训练序列 + 700 nuScenes + 97 PandaSet；每序列所有相机；深度对齐 LiDAR 建稠密点云；训练对：随机相机局部水平位移从 8 个候选 `{±1,±2,±3,±4}` m；重投影回原视角做 target/geometry；跨相机对（3 个前向相机）；480×832；Qwen3-VL-8B-Instruct 为每个源相机生成 short/detailed 两个描述，训练时随机选；78,876 条增强视频（`paper.txt:1287-1321`）。 | 有 raw→processed 的四个数据集 converter：`preprocess/cli.py:8-32`，`preprocess/preprocessing.md:5-14,124-135`；输出图像/内参/外参/LiDAR/pose/dynamic masks/instances。无随机横向位移生成器、无 training pair 双重重投影代码、无跨相机训练对、无 Qwen 调用/描述文件、无 78,876 数据清单；`preprocess/prepare_cases.py:1-3` 明确只打包已 prepared 的 inference cases。`README.md:34` 说 dataset-building tools future；现有 `preprocess` 不能当作完整训练数据集构建器。 | **仅原始数据转换工具；训练数据构建缺失** |
| D8 | Prompt 生成/随机性 | Qwen3-VL-8B 对每个 source camera sequence 生成 short + detailed，训练随机选择（`paper.txt:1317-1320`）；训练独立以 0.2 丢弃 text prompt（`paper.txt:1335-1340`）。 | `realityview/__init__.py:36-39` 的固定字符串（“A photorealistic shot of a black sedan driving along a road. ...”），`driverender/dataset.py:122-124` 对 RV 强制覆盖为它；`dataset.py:125-129` 对非 RV 取 meta `prompts`/`prompt` 的第一个；`prepare_cases.py:126` 写 `[info["prompt"]]`；全 repo 无 Qwen 命中。 | **训练生成/随机选择缺失；推理为固定/单 prompt** |
| D9 | 历史 conditioning | 训练：3 个连续 AR windows，每窗 5 个 latent frames、condition 3 个 history latent frames、2 参考图；teacher forcing 用 ground-truth history；第一窗按 0.8 用高斯噪声替换复制初始帧（`paper.txt:1324-1348`）。推理/rollout：generated windows 作为 history；只回传生成 latent 不 decode/reencode（`paper.txt:448-467,1144-1157`）。 | `driverender/rollout.py:192` 保存 `history=output[:,:,-3:]`（3 个 latent）；`:189-191` 调 pipeline；`wan_video_driverender.py:77-106` 第一窗 `history` 为 `noise[1:2,:,:3]`（`null_history=false` 默认）或 zeros（`null_history=true`）；`driverender.yaml:6-7` 默认 `null_history:false`；没有 GT history teacher-forcing 训练。 | **推理实现；训练缺失** |
| D10 | 参考帧 / reference conditioning | 2 张参考帧，单独 VAE encode 成 1 latent frame，带 Plücker rays；训练以 0.15 联合丢弃（`paper.txt:372-397,1324-1327,1342-1343`）。 | `driverender/rollout.py:32-34` `reference_indices(count=2)`；`:91-104` 仅当 `history_video is not None` 选随机 source 帧并 `encode_references`；`:178-186` 传 `references/reference_camera`；`wan_video_dit.py:231-261,373-386` 给参考 token 独立 RoPE 位置 `end+8+4*i`（Eq.8）。**但 `dataset.py:185-194` 对 RealityView 设 `history_video=None` → RV examples/streaming 无 references**；Waymo 用 `frames_src` 作 history（`:186-188`）。 | **Waymo 路径有实现；RealityView 路径为 reference-free；训练 dropout 缺失** |
| D11 | Camera / Plücker、dropout | Plücker ray 与 camera embed 加入各 block；训练独立 drop camera 0.2（`paper.txt:387-397,1335-1341`）。 | `driverender/utils/geometry/camera.py:6-22` 实现世界系 Plücker；`rollout.py:54-62` target/reference camera tokens；`wan_video_dit.py:344-388,418-459` `cam_encoder`/camera 拼接；`driverender/pipelines/...` 每步计算条件；未见推理 drop/cfg；训练 dropout 仅论文。 | **推理实现；训练 dropout 缺失** |
| D12 | 因果 VAE / streaming execution | Appendix B.1：geometry encoding 与 generated-video decoding 各自因果 VAE cache；首个 latent→1 帧，之后每 4 帧→1 latent；第一条 chunk 解 4Lz−3 帧、后续 4Lz 帧（`paper.txt:1158-1169`）。streaming 是论文所述系统特征，不是另一套训练。 | `wan_video_vae.py:292-345,405-409`：`_cached_conv` 保留 2 帧 cache、`encode_streaming`/`decode_streaming`、独立 `_enc_feat_map`/`_dec_feat_map`、`clear_cache`；`driverender/rollout.py:162-220`：`streaming_encode`/`streaming_decode`、`valid/head/groups` 只解有效输出组、`PointCache`；`driverender/streaming.py:1-17` 仅像素<->tensor 转换；`realityview/streaming/` 是真正多进程流式推理。 | **已实现（推理 streaming）；注意 `driverender/streaming.py` 本身只是 conversion；与训练 DMD 无关** |
| D13 | `--sampler dmd` vs 训练 DMD | 论文 DMD 是 Eq.10 的训练更新方向（`paper.txt:1266-1285`）。 | `models.json:5` 14b sampler dmd；`flow_match.py:7-8,20-25` 的 dmd 是单步 clean estimate + Gaussian re-noise；没有 `teacher`/`aux`/loss/optimizer；`tests/test_realityview_streaming.py:101` 只验证切换 sampler 的 plan。 | **同名不同义；不可当作训练 DMD 已发布** |
| D14 | 评估指标 | 主实验 WOD 20 scenes test split（`paper.txt:495-499`）；FID/FVD/IQ（`:536-539`）、NTA-IoU/NTL-IoU/CLIP-V（`:540-544`）、PSNR/LPIPS（`:1415-1417`）；RErr/TErr 用 MegaSaM（`:1392-1402`）；效率 Table 2 的 NFE/时间（`:560-576`）；另有长时 nuScenes/XLD 等表（`:1444-1501`）。 | 仅有 `realityview/evaluate.py:17-76,79-101`：单场景 held-out LiDAR anchors 上 raw vs KNN depth 的 `mean(abs(d/z-1))`；`AbsRel` 只在其输出 JSON；没有 FID/FVD/LPIPS/PSNR/CLIP/NTA/NTL/RErr/TErr/计时脚本；对 tracked `.py/.md` grep 仅命中 `evaluate.py`/`alignment.py` 的 `absrel` 字段。 | **指标不可由 release 直接复现；evaluate.py 属于深度对齐诊断** |
| D15 | 权重与 early preview | README 权重表/HF 下载链接（`README.md:84-110`）；“has not yet been trained on RealityView data at scale. Both released model weights and RealityView results ... early preview”（`:89`）。 | repo 无权重、无 model card；本地 `F:\AgenticRobot\DriveRender` 才有两个 1.3B 权重（仅我们）；repo 只提供模型代码/配置/sampler 映射。 | **权重仅外部（README 声明）；本地权重非官方 repo 资产；RV 结果 early preview** |

---

## 4. 缺失的训练核心（按论文训练流程拆解）

> 这一节只列“要实现论文/复现训练必须自建”的部件；所有缺失判断都基于 tracked `.py` 检索、模块导入与配置文件，不是看到 TODO 才判断——实际上 tracked `.py` 中 `TODO/FIXME/NotImplemented` 0 命中；缺失是直接没有实现。

1. **监督训练主循环与 flow-matching loss。** 论文：以 3 个连续 AR windows 为样本，每窗 5 video latents，condition 3 history latents + 2 reference images；teacher forcing 用 clean GT history；对 3 窗平均 flow-matching loss；Wan2.1-T2V-1.3B/14B 初始化；AdamW lr 1e-5, wd 0.01；分 384×672 20k steps→480×832 +10k steps（`paper.txt:1322-1349`）。Release：`driverender/loading.py:146` 只 `eval().requires_grad_(False)`；无 optimizer/AdamW/loss/DataLoader/训练模块；`driverender/configs/driverender.yaml` 只有推理配置。
2. **Eq.3 的 frozen teacher 三条件前向 + joint guidance 蒸馏器。** 教师需对同一 noisy target/timestep 分别走 full / no-text / no-geometry（geometry-related 包含 projected geometry, camera info, reference images）；再以 guided teacher 的 velocity 为 MSE target、训练单 pass student；论文 weights 2.0/1.5，800 steps（`paper.txt:407-422,1208-1222,1350-1353`）。Release 无 guidance 分支/权重/教师加载，也没有相应 checkpoint（`loading.py:48-61` 只接受 student state）。
3. **Eq.9 PSR 训练器。** 32→16→8→4→2→1 每阶段 teacher/student 初始化、采样区间与两次 teacher 更新、`v*` 公式（`paper.txt:1223-1248`）；每阶段 1000 steps、lr 5e-6（`:1354-1359`）。Release 无（`cli.py:32-37` 的 steps 只是 checkpoint 选择）。
4. **Eq.10 Geometry-anchored rollout DMD 训练器。** 需生成 student 自回归 rollout、随机取 3 连续窗拼接为 15 latent、frozen bidirectional teacher 联合处理、auxiliary denoiser 对 detached student 输出做 flow-matching、normalized DMD direction `g_DMD`、detached target `bz−g_DMD` 的 MSE surrogate、aux 先 200 warmup 后每 generator step 5 次更新、400 steps、generator+aux lr 2e-6、generated histories 在窗间 detach、只保留 exit-step 梯度（`paper.txt:434-468,1249-1285,1362-1369,1384-1385`）。Release 完全没有 teacher/aux 模块或训练循环（DMD 只在 inference `flow_match.py:20-25`）。
5. **Teacher / auxiliary denoiser checkpoint 与模型加载路径。** 论文称初始模型来自 Wan2.1-T2V-1.3B/14B（`paper.txt:1322-1327`）；release `models.json` 只有 student checkpoint 名；`loading.py:115-126` 只建立一个 `WanModel` 并 strict load；没有 teacher/aux 权重命名、初始化或加载函数。 
6. **训练数据构建器（最关键的 released gap）。** 缺：随机 8 候选横向位移（±1..±4 m）生成 target trajectory；从 shifted viewpoint 渲染重建几何→把 valid rendered pixels back-project 到 3D→reproject 到 original camera 的双重重投影（论文 `paper.txt:1297-1308`）；三前向相机跨相机训练 pair（`:1308-1312`）；对齐的 validity/dynamic masks 与 camera poses；Qwen3-VL-8B short/detailed 描述生成及随机选择（`:1317-1320`）；78,876 条增强序列清单（`:1320-1321`）。`preprocess` 只做 raw→processed（`preprocessing.md:5-14,124-135`），`realityview.prepare` 只做 RealityView 的 orbit/follow 推理投影，不产生训练 target pairs。 
7. **训练数据加载与增广/dropout 调度。** text prompt drop 0.2、point-cloud drop 0.2（用 Gaussian noise + cleared masks）、camera drop 0.2（zero embeddings）、reference joint drop 0.15、第一窗以 0.8 用 Gaussian noise 替换初始 frame history、point-cloud latents 以 0.5 概率用 0.1 interpolation 系数扰动（`paper.txt:1335-1349`）。这些在 release 的推理 `dataset.py`/`rollout.py` 中都不存在（推理只有确定性预处理与 `null_history` 配置）。
8. **训练优化/检查点/日志/评测回归。** 没有 optimizer state/learning-rate schedule/分布式/恢复/种子/验证流程；也没有论文指标评测脚本。`realityview/evaluate.py` 仅 depth 对齐诊断（§5）。 
9. **论文所用的数据 split/统计产物。** 论文训练使用 798 Waymo、700 nuScenes、97 PandaSet 序列（`paper.txt:1287-1290`）；repo 的列表文件是 raw 候选：AV2 700/150/150、nuScenes train 700/val 150、PandaSet 103、Waymo 798/202（`preprocess/preprocessing.md:44,76,93,118`；`preprocess/.../data_list/`）；没有映射到论文 97 PandaSet 训练子集或 78,876 训练对的 manifest。 
10. **可选但重要的 inference baseline 复现件。** 论文指标比较使用了 baselines（EmerNeRF/Street Gaussians/FreeVS/StreetCrafter/Difix3D+/GEN3C/ReCamDriving/Epona/HorizonDrive 等）及 WOD/nuScenes/XLD/internal data（`paper.txt:480-544,606-618,1463-1501`）；repo 无这些 baseline 权重、数据或评测代码。这不是“训练代码缺失”，但意味着论文 Table 1–5 不能仅靠 release 复现。 

---

## 5. `realityview/evaluate.py` 实际度量 vs 论文表

### 5.1 它实际做什么

`realityview/evaluate.py` 的 docstring 就是 “Compare raw depth and KNN on one-fifth of the static anchors, held out before fitting.”（`:1`）。流程：

1. 命令行 `--config`（默认 `pandaset.yaml`）、`--scene`（必填，解析为 canonical scene id）、`--seed`（默认 772）（`:79-89`）。
2. `compare(cfg, scene_id, seed)`：  
   - `scene, _, poses, scans, maps = scene_inputs(cfg, scene_id, cache, True)`（`:17-20`）——要求已有的 **uncorrected** Pi3X depth cache（`complete.json` 中的 `lidar_alignment:false`, `depth_model:pi3x`, `pose_scale_aligned:true`；`realityview/preprocessing/cloud.py:49-65`）。  
   - 逐帧读 `read_frame(..., align=False, ...)`（`:23-24`）——读取 raw Pi3X depth、validity、intrinsics、poses、LiDAR；`align=False` 表示不做 KNN correction。  
   - `alignment.anchor_sets(...)` 从 raw depth 的 static 区域（valid & not inverse-depth edge & LiDAR 投影有效的静态 anchor，深度范围 2–75m）生成每个相机的 LiDAR anchor 像素与对应实测深度（`alignment.py:122-133,34-44`）。  
   - `test, train = np.split(rng.permutation(len(x)), [len(x)//5])`（`:39`）→ 1/5 held-out test，4/5 用于 fit；`fit=(x[train],y[train],z[train])`，`query=y[test],x[test]`（`:40-41`）。  
   - `alignment.knn_fit(depth, *fit, valid[c], edge, queries=query)`（`:42-44`）在 train anchors 上拟合局部 disparity linear model/中位 scale，再在 held-out query 上预测。  
   - 误差：`error(d) = mean(abs(d[query]/z[test] - 1))`（`:46-47`），对 raw 与 knn 各算一次；按相机帧的 `held_out` 数加权平均得到 `absrel.raw` / `absrel.knn`（`:61-65`）；同时算 `local_fraction`（`:74`）和 `per_camera_frame` 明细（`:75`）。 
3. 仅在 `main()` 把结果写到 `cfg["output_root"]/held_out_<scene>_<DEPTH_MODEL>_conf<min_confidence>.json`（`:90-97`）。输出 JSON 字段包括 `dataset,scene,seed,depth_model,min_depth_confidence,n,absrel{raw,knn},local_fraction,per_camera_frame`（`:66-76`）。 
4. 它需要 Pi3X depth cache 和 LiDAR 原始数据存在；不加载 DriveRender DiT、不生成/读取生成视频、不需要 CUDA（模块 import cv2/numpy/yaml；`depth_root` 路径按 cfg 的 `output_root` 和 `num_frames`，`realityview/config.py:83-86`）。

### 5.2 与论文指标/表格的关系

- 论文的 “Visual Quality” 用 FID、FVD、IQ；“Consistency” 用 NTA-IoU、NTL-IoU、CLIP-V（`paper.txt:536-544`）；XLD 用 PSNR/LPIPS（`:1415-1417`）；camera accuracy 用 RErr/TErr（MegaSaM，`:1392-1402`）；效率用 NFE/时间（Table 2，`:560-576`）。**这些指标在官方 repo 中没有实现/评测入口/数据表**：对全部 tracked `.py/.md` 搜索 `FID|FVD|LPIPS|PSNR|CLIP-V|NTA|NTL|RErr|TErr|MegaSaM` 只有 `evaluate.py`/`alignment.py` 的 `absrel`/evaluation 字符串（`realityview/evaluate.py:60,73,97`；`alignment.py:123,164-165,179-180`）。 
- `realityview/evaluate.py` 不是“在 WOD test 20 scenes 上评生成质量”，也不计算与生成视频相对目标视角的 PSNR/LPIPS。它是**在单场景的预处理内部**检查“KNN LiDAR 深度校正是否比 raw Pi3X depth 更贴近 LiDAR anchors”的诊断；不能拿来声称复现了论文 Table 1–5、S1–S5、Fig. 3/4 的数值。 
- 论文的评测数据规模（WOD 20 scenes；短 50 帧/长 152 帧；±1m/±3m；121 帧 timing；nuScenes 20 held-out×46 trajectories；XLD；内部 15 段/55s 等，见 `paper.txt:495-499,502-531,560-576,606-644,1463-1501`）均不在 repo 带来；repo 只有 4 个 RV 示例、11 个 Waymo shift manifest 和 raw converter 列表。因此“本地直接复现论文表”缺少：权重（repo 无）、原始/预处理评测数据、baseline 实现/权重、评测脚本。 

---

## 6. README 自述限制、许可、第三方与数据注意

### 6.1 README 自述限制 / 取舍

- **训练与数据集工具尚未发布**：`README.md:34`（2026-12-19 news）明确“We plan to release the training code and tools for building datasets in a future update.”。现有 `preprocess/` 是 raw converter；现有 RV `prepare` 是推理投影；这与“训练代码/Dataset builder 不存在”互证（§3 D7、§4）。 
- **RealityView 结果和权重是 early preview**：`README.md:89` “DriveRender has not yet been trained on RealityView data at scale. Both the released model weights and the RealityView results generated with them should be considered an early preview.” 这是官方对 RV 质量/泛化最直接的自述限制。 
- **LightVAE 精度取舍**：`README.md:307` “LightVAE can soften fine details.”（`--vae light-decoder/light`）；默认仍是 Wan VAE（`cli.py:107-117`，默认 `wan`）。 
- **硬件/启动取舍**：需 BF16 NVIDIA，测试 PyTorch2.10/CUDA12.8（`README.md:58`）；短 clip 可用 `--no-compile-dit --no-dit-cuda-graph` 降低 startup，或 `--attention-backend sdpa --no-fused-rope` 关闭加速（`:301`）。 
- 论文正文没有单独的 “Limitations” 小节（`paper.txt` 搜索 `Limitation|limitation` 只在引言的一般性句子，无自述限制段）；README 的 `:89` 是对发布模型适用范围的关键限制披露。 

### 6.2 License / 第三方 / 数据

| 项 | 事实与证据 | 注意 |
| --- | --- | --- |
| 原始源码许可 | Apache License 2.0，`LICENSE:1-4`；README `:360` 明确“original source code is licensed under Apache 2.0”。 | 只覆盖 original source code，不等于权重/数据。 |
| DiffSynth-Studio | `THIRD_PARTY_NOTICES.md:3-5`：model loading、Wan networks、diffusion scheduling、media/camera helpers adapted from DiffSynth-Studio (Apache 2.0)；多个 `driverender/*.py` 文件头保留 “Adapted ... from DiffSynth-Studio (Apache-2.0)”（如 `loading.py:1`, `models/wan_video_dit.py:1`, `flow_match.py:1`）。 | 需保留归属/LICENSE；不再分发时混淆为纯原创。 |
| Wan 2.1 权重/VAE/text encoder/tokenizer | `THIRD_PARTY_NOTICES.md:6-7`：Wan backbone/VAE/text encoder/tokenizer 来自 Wan2.1；下载权重保留各自条款。README `:100-110` 要 `Wan2.1_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, tokenizer files from `Wan-AI/Wan2.1-T2V-1.3B`。 | 不能假设 Apache-2.0 自动覆盖 Wan 权重；离线未验证具体条款文本。 |
| 原始数据 converter 来源 | `THIRD_PARTY_NOTICES.md:9-13`：drivestudio 的 raw converter/scene list/box helpers，MIT，全文 `preprocess/LICENSE.drivestudio:1-21`；Waymo 文件保留 upstream acknowledgements（`preprocess/waymo/waymo_preprocess.py:1-3`）。 | 分发修改版 converter 时保留 MIT notice/版权；Waymo 文件另有 acknowledgements。 |
| Pi3X/Pi3/GMOS-S/SAM2.1 | README 要求 clone `yyfz/Pi3`、`Jyxarthur/gmos`，下载 Pi3X/GMOS-S/Pi3 encoder/SAM2.1（`README.md:74-80,112-130`）；代码 `realityview/preprocessing/pi3x.py:16-19`, `gmos.py:41-52`。 | 这些不是 repo 内代码/权重；各自许可/条款需单独核对；`gmos.py:51` 还错误指向不存在的 `3rdparty/README.md`（repo 无 tracked `3rdparty/`；README 仅给 clone 命令）。 |
| 算法归属 | `THIRD_PARTY_NOTICES.md:14-15`：RealityView 的 KNN alignment 改编自 Prior Depth Anything 的 local disparity fitting（含边界过滤/global scale fallback）；occlusion filter 遵循 MoGe 的 inverse-depth test（`realityview/preprocessing/alignment.py:9-27,47-119` 文件注释/逻辑）。 | 保留算法归属与相应许可声明。 |
| 车辆资产 | `THIRD_PARTY_NOTICES.md:16-19`：Executive Sedan by vinish.dev，CC BY 4.0；已涂黑、简化着色、按 ego pose depth-tested composite；README `:187-193` 下载 `executive-sedan.glb`。 | CC BY 4.0 需署名/说明修改；`vehicle.py:104-154` 只读取传入 mesh，未内置资产。 |
| 数据集 | `THIRD_PARTY_NOTICES.md:21`：Dataset SDKs and source datasets have separate licenses and access terms；README `:360` 同样把 datasets 排除在 Apache 外。 | 离线未核对每个数据集具体条款；引用/再分发数据前必须查各自 license；本次未通过任何外部 URL 下载。 |
| FlashAttention/CUTLASS 动态获取 | `scripts/install.py:17-29,32-50` 从 GitHub 获取 FlashAttention v2.8.3/CUTLASS 源码并校验 SHA；`THIRD_PARTY_NOTICES.md` 未列出这两个项目/许可。 | 可选项，安装时会下载/编译；若打包分发或审计合规，需要在 notices 中补充并查其 license；不影响基础 SDPA 路径。 |

---

## 7. 代码一致性 / 潜在问题（只列有证据者；区分“本地环境问题”）

### 7.1 已确认的文档/配置/行为差异

1. **checkpoint 列表不一致（已确认）**：`README.md:84-98` vs `models.json:12-17`、`tests/test_realityview_streaming.py:63-76`、`README.md:330`、`paper.txt:571-576`。见 §2.1/§2.2、D4。 
2. **README 没有记录 `--sampler` / `models.json` 的 dmd/euler 映射**：README 全文没有 “sampler/dmd/euler/evaluate” 字样（有 training/streaming/LightVAE 等其它词）；`cli.py:39-43,162-185` 与 `models.json` 才决定默认。若用户按 README 运行 14B，将静默使用 `sampler=dmd` 推理公式；这与训练 DMD 同名但不同义，易误读（`flow_match.py:5-26`）。 
3. **`--sampler` 的 help 与自定义 checkpoint 的限制**：`--sampler` 来源 `choices=("dmd","euler")`（`cli.py:39-43`）；`resolve_model` 即使给了自定义 `--checkpoint`，仍从 `models.json` 找 `args.model`/`args.steps` 的条目并强制 `args.model` 对应配置（`cli.py:162-185`）。因此自定义 checkpoint 仍只能用 1.3b/14b 目录已知步数之一（1/2/4），不能用其他 steps 值；README 未说明。 
4. **`realityview.streaming` 的隐藏旧参数**：`streaming/__main__.py:52-60` 接受 `--single-frame`, `--cache-rope`, `--cuda-graph`, `--depth-width`, `--history-frames` 但帮助被 `argparse.SUPPRESS`，实际仅作向后兼容不生效（`main` 不读这些属性）；用户若想用旧参数控制行为会误以为生效。 
5. **文档指向缺失文件**：`realityview/preprocessing/gmos.py:51` 错误信息让看 `3rdparty/README.md`，但 repo tracked files 无 `3rdparty/`（`README.md:74-80` 仅给 clone / install 命令）。这是报错提示的 doc bug，不是核心运行 bug。 
6. **1.3B 4-step 的 README 缺下载指引** 与 **1.3B 1-step 无 config** 已如上。 
7. **`realityview.prepare` 未在 README 主命令中列出**：README `:187` 提到“For streaming or offline preparation, download sedan mesh”，但只给 streaming/example 命令；`realityview/config.py:262` 的缺目录提示才直接说 “Run python -m realityview.prepare first”。用户按 README 做离线 prepare 需要从代码/错误提示发现入口（`prepare.py:196-217`）。 

### 7.2 本地 checkout/平台问题（非上游代码缺陷）

1. **当前 Windows checkout 的导入布局问题（已实测）**：由于 outer tracked `driverender/` 与 nested clone 根目录 `DriveRender/` 大小写合并，在外层根目录执行 `python -m realityview.streaming ... --dry-run` 或 `python -m realityview.inference --example ... --dry-run` 均报 `ModuleNotFoundError: No module named 'driverender'`；进入**内层 canonical clone 根目录**（`...\DriveRender-official\DriveRender`，其下存在真实 `driverender/` 目录）同样命令 dry-run 成功（exit 0；见 §9）。因此不要再把“nested 出现重复文件/outer status untracked”报为上游问题；它来自本地检查方式，upstream 在干净 clone/Linux 有 canonical `driverender/` 目录。需要运行前把外层 canonical package 目录恢复/在 canonical 内层 clone 根运行（或等价的非碰撞布局）。 
2. **Triton/Linux 依赖声明带来的 Windows 风险（代码证据；本机未触发）**：`requirements.txt:3` `triton==3.6.0` 只对 `linux && x86_64` 安装；但 `driverender/cli.py:67-71` 默认 `--fused-rope=True`，`driverender/models/fused_rope.py:4` 顶层 `import triton`，`realityview/streaming/rope.py:4` 也无条件 `import triton`；`scripts/install.py:104` 使用 `CUDA_HOME/targets/x86_64-linux`。在原生 Windows 按 `requirements.txt` 安装（不额外装 Triton）时，默认 fused RoPE / streaming 的 RoPE 缓存很可能在 import 阶段失败。本审计主机有本地环境但仅做 dry-run 未触发这些 import 路径；标记为“需目标平台实测确认”的可移植性风险，不是已证实上游 bug。 
3. **Windows 单元测试路径分隔符失败（已实测）**：`tests/test_realityview_streaming.py:95-103` 的断言 `assertIn("argoverse2/161/", str(plan.output))` 在 Windows 因 `str(Path)` 是 `argoverse2\\161\\` 而失败；`plan.output` 语义正常。其余 CPU 测试在非官方 pin 环境 27 pass/7 skip（总 35）；这是测试平台适配问题，不是 streaming 逻辑本身失败。 
4. **非官方 pin 环境警告**：本机 Python 3.13.14 / torch 2.8.0 与 README/pyproject 的 Python 3.12 / torch 2.10.0 不一致；因此本报告的 CPU 测试通过不构成官方环境兼容性声明，GPU 优化路径（torch.compile/CUDA Graph/FA）未覆盖。 

### 7.3 不应误报为问题的点

- **`is_training=True` 不是训练循环**：`realityview/streaming/graph.py:48` 的 `model.encoder(images.flatten(0,1), is_training=True)` 是调用 Pi3X encoder 获取 token 的内部 API；整个调用在 `GraphPi3X` 推理/捕获里，且 `graph.py:33-100` 无优化器/梯度更新。关键词 `train` 多数命中 dataset split/filename/training indexes（如 `preprocess/argoverse/__init__.py:20-32`、`realityview/config.py:167,276`），不表示训练代码。 
- **`driverender/streaming.py` 名字易误解**：它仅 `video_tensor`/`video_frames` 像素转换（`:1-17`）；真正的 streaming 推理在 `realityview/streaming/` + `driverender/rollout.py` + VAE caches（见 D12）。不能因该文件很小就断言“官方没有 streaming”。 
- **`rollout.py` 不是训练 DMD**：文件名/注释 “Autoregressive rollout...” 和 `generate_windows` 只在 `@torch.inference_mode()` 下推理（`rollout.py:81-82,124-140`）；无 grad/训练步骤。 
- **`dmd` 注释不是训练证据**：`flow_match.py:22` 的 “DMD re-noises...” 是推理采样器注释；不是 Eq.10 或 teacher/aux 实现。 
- **缺少训练代码不是“TODO 没填”**：tracked `.py` 的 TODO/FIXME/NotImplemented 0 命中；推理模块完整而非 stubs，但训练相关根本没有入口。 

---

## 8. 本地复核范围与“目前可用/已验证”清单（`replicated_available` 摘要）

> 说明：此处只列本次审计中**真正执行/只读确认**的事项与 release 自带的可用资产；没有执行完整官方推理，也没有重做/评价我们自研的 V1–V22。

### 8.1 本地只读/执行验证结果

| 验证 | 命令/设置（从略，工作目录为 canonical 内层 clone 根） | 结果 |
| --- | --- | --- |
| Canonical 内层 clone 的 RealityView 预览 dry-run | `python -m realityview.inference --example --model 1.3b --steps 2 --dry-run` | 输出 `DriveRender 1.3B / 2 step(s) / euler`、`Validated argoverse2_161_preview: 17 frames at 480x832`、`DriveRender dry-run passed: 1 case(s). Weights and CUDA were not loaded.`；exit 0。证据代码：`realityview/inference.py:10-46`、`realityview/config.py:150-157`、`driverender/dataset.py:45-136`。 |
| Canonical 内层 clone 的 streaming dry-run | `python -m realityview.streaming --config <official>/realityview/config/argoverse2.yaml --scene 161 --trajectory follow --align-lidar --num-frames 17 --model 1.3b --steps 2 --cache-dir <temp> --output <temp> --dry-run` | 输出 `Streaming 1.3b, 2 step(s), euler, 17 frames -> ...follow_f17_single_rope_graph/generated.mp4`、`Projection cache 0/1 windows ... single_v2_follow_...`、`Generate [0,17) pad=0 (reconstruct)`、`Pi3X on cuda:0: independent timestamps, 504 x 294, RoPE2D, CUDA Graph, visible ego vehicle motion mask`、`DriveRender on cuda:0`；exit 0；不创建输出/cache 文件（`realityview/streaming/__main__.py:73-86`、`plan.py:18-57`）。 |
| 外层根目录直接 import | 外层根 `python -m realityview.streaming ... --dry-run` / `python -m realityview.inference --example ... --dry-run` | 因本机大小写合并，`ModuleNotFoundError: No module named 'driverender'`；见 §7.2 第 1 条。不是官方 canonical 布局代码问题。 |
| CPU 单元测试（禁 CUDA，非官方 pin 环境） | `CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests -p 'test_*.py' -v`（canonical 内层 clone 根） | 35 tests：27 pass、7 skip（CUDA/需本地 Wan+LightVAE 权重）、1 fail；唯一 fail = `test_cache_ranges_exclude_padding_and_share_av2_aliases` 的 Windows 路径分隔符断言（`tests/test_realityview_streaming.py:97`）；其余 streaming schedule/cache/rollout 帧数/ROI 等通过。 |
| 文件/权重只读核对 | `git ls-files`、文件大小、safetensors 头部解析（仅我们 `F:\AgenticRobot\DriveRender\1.3b_2step.safetensors`/`1.3b_4step.safetensors`） | 官方 repo 无权重；本地两个文件均 `2,987,079,232` bytes、951 tensors、全 BF16、`1,493,491,264` 参数、无 metadata；仅本工程所有。 |

### 8.2 release 自带、无需训练即可用（有外部权重/数据条件时）

- **四个 RealityView 预处理示例 + 17 帧 preview**：`realityview/config/examples.yaml:1-6`、`realityview/examples/...`（数组 shape 实测见 §1.5）；可先用 `python -m realityview.inference --example --model 1.3b --steps 2 --dry-run` 校验。真实生成需外部权重/Wan 文件。 
- **Waymo shift 推理 manifests**：`examples/shift_3m.json:1-47`、`examples/shift_4m.json:1-40`；数据本体从 HF `jxugl777/DriveRender-Waymo-Shifts` 下载（`README.md:149-154`），repo 只有 manifest；不是完整 20 场景评测集。 
- **RealityView 几何/投影代码**：`realityview/prepare.py`、`realityview/render.py`、`realityview/preprocessing/`；需要 Pi3X/GMOS-S/模型权重/原始数据/ sedan mesh。可用作我们自研数据的几何处理参考/独立复核，不等同于训练数据构建器。 
- **推理核心与 streaming 结构**：`driverender/models/*`、`rollout.py`、`pipelines/*`、`realityview/streaming/*`；可作为自研工程的推理 baseline 架构参考（单 student、history tail3、window_plan、causal VAE cache、projection cache）。 
- **诊断脚本**：`realityview/evaluate.py` 可对单场景 depth cache 做 raw vs KNN AbsRel 诊断；不是生成指标。 

### 8.3 本次**未**复现/未验证

- 未下载官方 14B/1.3B 权重（repo 无）、未运行真实 Pi3X/GMOS-S/DriveRender GPU 推理、未运行 `realityview.streaming` 的非 dry-run、未运行 `realityview.prepare` 的真实预处理。
- 未复现论文任何一张质量/效率表；未训练任何模型；未访问 HF model card 或数据/权重许可全文。
- CPU 测试是在非官方 pin 环境、禁 CUDA 下运行；GPU 条件测试（7 个 skip 中大部分）与官方完整环境结果未知。 

---

## 9. 对自研工程的启示（按优先级排序；仅基于官方源码事实）

> 以下“官方事实”均指外层 commit `1179cbd` 的 release 与本地 paper.txt；不评价、不重做我们自己的 V1–V22 版本。

1. **P0｜把“训练核心”当作自建工作，不要把官方发布当可训练 baseline。** 官方 repo 只有推理；Eq.3 联合 guidance distillation、Eq.9 PSR、Eq.10 rollout DMD（含 frozen bidirectional teacher、auxiliary denoiser、generated-history rollout、DMD 方向与 MSE surrogate）均无实现（`README.md:34`；D1–D3）。如果自研目标涉及蒸馏/少步/rollout 训练，必须自己实现 teacher/aux 模型、损失、优化器、训练数据加载与调度；引用官方时只能称“官方发布了已蒸馏 student 的推理权重/代码”。 
2. **P0｜在对外比较/命名中严格区分 `--sampler dmd` 与论文 DMD 训练，以及官方 student 与官方未发布的 teacher。** `models.json:4-18` 的 dmd/euler 是采样器默认值；`flow_match.py:5-26` 只是推理步进公式；不包含反向传播/teacher。自研报告若写“复现官方 DMD/PSR/guidance 训练”会与 release 事实冲突；应改为“使用官方已发布的 student checkpoint 做推理，训练部分为自建/待验证”。 
3. **P0｜评测要自建独立全套；`realityview/evaluate.py` 只能当 geometry/depth 对齐诊断。** 官方无 FID/FVD/IQ/NTA/NTL/CLIP-V/PSNR/LPIPS/RErr/TErr/NFE/time 的生成评测代码（D14）；`evaluate.py:17-76` 的 AbsRel 是 held-out LiDAR anchors 的 raw vs KNN depth relative error。自研工程若要和论文数字比，必须自行实现/固化指标、数据 split、baseline 和计时口径，并明确不能“本地复现官方 Table 1–5”。 
4. **P1｜官方最可复用的强项是几何/数据预处理；优先复用并验证其 Eq.2、Pi3X+LiDAR KNN、GMOS-S mask、曝光/车辆合成。** 离线 `realityview.prepare` + `render.py:117-151` 是已实现代码；但注意 streaming 默认关闭 coverage warping（`streaming/__main__.py:71`），RV 推理路径 reference-free（D6/D10），所以“官方 streaming 结果”不是“Eq.2 + reference 全开的官方完整方法”。如果自研做数据构造，照其离线 `project()` 的 mask/owner 更新语义比照 streaming 更接近论文 Eq.2。 
5. **P1｜真正已发布的 streaming 推理应作为架构参考，而不是当作“只有论文”。** `realityview.streaming`、`rollout.generate_windows`、因果 VAE caches 是真实代码；可参考其 window plan（`rollout.py:16-29`）、tail3 history（`:192`）、缓存失效（`inference_cache.py:60-88`、`streaming/cache.py`）以及只解码有效输出组的做法。但应明确它是**inference streaming**，不包含训练时 generated-history rollout 的 DMD 监督（D3/D12）。 
6. **P1｜自建数据管线，但可从官方 raw converters 起步。** 官方 `preprocess/` 能产出 images/intrinsics/extrinsics/lidar/pose/dynamic_masks/instances（`preprocessing.md:124-135`），节省原始格式适配成本；但训练所需随机横向位移 8 候选、双重重投影、跨相机 pair、Qwen 描述、78,876 训练序列、GT history/teacher-forcing 数据完全没发布（D7/D8；`paper.txt:1287-1321`），需自建；不要直接拿 `realityview.prepare` 的 orbit/follow 推理投影当训练样本。 
7. **P2｜配置/权重基线要按“发布实际情况”管理：** README 列 14B 1/2/4 + 1.3B 2；config 另列 1.3B 4，但 README 缺下载指引；论文 Table 2 有 1.3B 1-step 而 config 无。自研做对照表时应先固定可用权重集合，记录 sampler（14b dmd / 1.3b euler）、输入来源和我们本地权重仅我们的这一事实。不要假设 1.3B 4-step/1-step 一定可从官方 HF 获得；需联网/核对 HF 资产后确认。 
8. **P2｜环境与 checkout 先 canonicalize，不要被本地大小写碰撞误导；平台按 Linux/Triton 目标评估。** 本机合并 checkout 导致外层根 import 失败，内层 canonical clone dry-run 正常（§7.2、§8）；官方 requirements/install 明确 Linux x86_64 Triton/CUDA 构建假设（`requirements.txt:3`、`install.py:104`），而默认 `--fused-rope` 会 import triton。自研若在 Windows 跑官方代码/复现，需准备 canonical 目录 + 兼容 Triton 路径或显式 `--no-fused-rope`/SDPA 等（后者仍要注意 streaming/rope 无条件 import）。 
9. **P2｜不要把官方单元测试/CLI dry-run 当作质量或训练已复现的证据。** 35 个测试中多为 CLI/mock/CPU 微测试，7 个条件 skip，唯一本地 fail 是 Windows 路径断言；无真实权重推理/论文指标/训练测试（§1.4、§9）。自研的质量/效率对照必须另跑真实 GPU、真实权重、固定随机种子与统一分辨率/帧数口径；报告可引用官方代码行做“机制存在性”证据，但不能把测试通过外推为生成质量。 
10. **P2｜许可/合规前置：** 官方源码 Apache-2.0 与权重/数据/第三方资产分开（README `:360`；THIRD_PARTY_NOTICES）；sedan CC BY 4.0 需署名/修改声明；drivestudio MIT 仍需保留 notice；Wan/Pi3/GMOS-S/SAM2.1 及数据集各有条款；自研引用官方权重、视频结果、derived dataset 前需核对。模型卡在官方 repo 缺失，HF 页面未访问，不要杜撰官方权重术语。 

---

## 10. 引用与可复核性小结

- 本报告的全部机制结论引用官方外层 tracked 路径与行号；`paper.txt` 行号来自 `F:\AgenticRobot\DriveRender\paper.txt`（v3）。同一信息的 JSON 版本见同目录 `release-and-gaps.json`（包含 `release_inventory`、`claims_evidence`、`discrepancy_matrix`、`missing_training_components`、`risks_and_caveats`、`replicated_available`、`implications_for_our_project`）。
- 关键词检索记录（对外层 tracked `.py`）：`optimizer` 0；`guidance` 0；`PSR` 0；`distill` 0；`teacher` 0；`backward` 仅 `scripts/install.py:65` 的 FlashAttention 编译 flag `BACKWARD`；`DMD` 仅 `driverender/cli.py:41`（sampler 选项）、`driverender/diffusion/flow_match.py:7,22`（采样器/注释）、`tests/test_realityview_streaming.py:101`（dry-run 选项）。`adamw|Adam|optim\.` 0；`.train(` 0；`loss_fn|criterion|flow_matching` 0；`DataLoader|Dataset\b` 仅 Waymo TFRecord/SDK 数据加载（`preprocess/waymo/waymo_preprocess.py:102` 等）。 
- 官方参考 checkout 未被本次审计修改：外层/内层 `git diff --stat` 均为空；未向其中写入文件。本报告只写 `docs/official/release-and-gaps.md` 与 `docs/official/release-and-gaps.json`。
