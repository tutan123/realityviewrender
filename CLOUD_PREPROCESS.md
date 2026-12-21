# Vnew 云端 Agent 交接 · 从 nuScenes 原始六路到 RealityView

[总计划](NEW_V2-V6.md) · [教师实验](TEACHER_V35.md) · [作者数据说明](preprocess/preprocessing.md) · [作者版本 1179cbd](https://github.com/XUjiayi777/DriveRender/tree/1179cbdd0229e3dc89946d66f1fa25508086a627)

> **交给云端 Agent 的任务**　先用 nuScenes test 场景索引 0、前 37 帧、跟车机位、LiDAR 对齐和官方 1.3B 两步，复现 A 离线画质基线及 B 冷启动流式基线。再测 C 投影缓存回放。交回输入来源、日志、同帧视频和分阶段计时。缺原始数据或依赖时，写明停在哪一步。样例验证单独记录。首轮不训练，14B 另按 V3.5 计划验证。

这是执行说明。以下命令供云服务器上的 Agent 使用，尚未在该服务器执行。代码基线为 `Vnew@4e01044`，此提交的 `preprocess/` 和 `realityview/` 与作者 `1179cbd` 一致。后续若版本有变，先检查 `git diff 1179cbd HEAD -- preprocess realityview` 和生成端差异。

## 1. 已经验证到了哪里

| 已有工作 | 实际输入与操作 | 可以得出的结论 |
| --- | --- | --- |
| [New V1](NEW_V1.md) | 官方 `realityview/examples/pandaset/001` 的前 37 帧。`prepare_v1.py` 缓存 UMT5 提示，`new_v1.py` 读取投影并生成 | 比较了相同输入下的生成和帧交付。未测原始传感器到投影 |
| [New V2](NEW_V2.md) | PandaSet 001、Argoverse 2 161 / 353、nuScenes 000 四个已投影样例，各 37 帧。见[计时记录](measurements/v2/summary.json) | 覆盖输入读取、编码、去噪、解码与交付。未计 SDK 转换、Pi3X、GMOS-S、LiDAR 校正和 GLB 合成 |
| [V3.5 入口](teacher_v35.py) | 用现成投影对教师参数做 CPU 预检 | 未在本轮完成 14B 推理、教师选型或训练 |

这些运行从 `frames_pc/`、`masks.npz`、`camera_pose.npz` 开始。图中有自车、文件中有动态掩码，都不足以证明本次执行过上游模型。旧线日本六路实验用过部分几何组件，不能替代本分支的 nuScenes 原始数据复现。

## 2. 两个官方入口共用传感器转换，之后分开运行

`nuScenes 原始数据 → python -m preprocess → processed_10Hz/test/000 + 原始标定 JSON`

- **A 离线**　`python -m realityview.prepare` → 投影目录 → `python -m realityview.inference`。用它验证 GMOS-S 和多帧补洞，产物可直接交给 New V2 / V3.5。
- **B 流式**　`python -m realityview.streaming` 自行重建缺失的窗口，同时调用生成器。它不读取 A 的投影目录。**C 回放**在 B 的完整缓存上加 `--cache-only`。
- 当前代码没有 `realityview.prepare-streaming` 入口。A 和 B 可以分别运行，B 不需要先跑 A。

| 环节 | A 离线画质基线 | B 首次流式重建 |
| --- | --- | --- |
| 相机与几何 | 六路 RGB、内外参、LiDAR 和位姿，配合原始标定恢复前摄安装位姿 | 共用相机适配器和标定 |
| Pi3X | 六路联合，默认窗口 24 个时刻、重叠 12，融合深度与置信度 | 每个时刻独立处理六路，重建端使用 CUDA Graph |
| 运动区域 | GMOS-S 逐相机生成动态掩码，参与深度校正和投影。合成时加入可见自车 | 源相机运动掩码全为假，合成后只标记可见自车。旁车仍可能出现在 RGB 中 |
| LiDAR 与颜色 | 相机尺度校准后做 KNN 深度校正，启用飞点过滤、曝光匹配、路面偏色处理 | 同样开启 LiDAR 和过滤，曝光按单个时刻估计，缺少 GMOS-S 的动态排除 |
| 投影历史 | 当前帧加最多 10 个过去时刻的静态点补洞，`large` 阈值为 1024 像素、核直径 9 | 禁用跨帧补洞，投影历史为 0。生成器仍有自己的视频窗口 |
| 自车 | `sedan.glb` 渲染、深度遮挡和合成 | 同一 GLB，跟车机位可复用车辆图层，遮挡逐帧计算 |
| 产物 | PNG、两份 NPZ，生成另起进程 | 分窗 NPZ 和生成视频。缓存全命中时跳过整个重建端 |

**判断旁车问题时先看投影。** B 同时改变深度上下文、动态掩码、历史补洞等，A/B 差异不能单独归因于 GMOS-S。YAML 虽写了 `motion_source: gmos_s`，B 的 `Projector` 显式构造了全假掩码。A 的 `temporal_mode: causal` 仅约束投影补洞，Pi3X 多帧窗口仍可能看到未来。两条路径都不能据此宣称逐帧零等待。

源码定位：[配置与输入约束](realityview/config.py) · [nuScenes 默认参数](realityview/config/nuscenes.yaml) · [深度](realityview/preprocessing/depth.py) · [运动分割](realityview/preprocessing/gmos.py) · [点云](realityview/preprocessing/cloud.py) · [离线投影](realityview/prepare.py) · [自车合成](realityview/render.py) · [流式入口](realityview/streaming/__main__.py) · [流式重建](realityview/streaming/reconstruction.py) · [缓存](realityview/streaming/cache.py)

## 3. 准备数据和独立环境

以下示例使用 Linux Bash，在同一个 shell、仓库根目录执行。已有 Vnew 工作区先确认分支和本地修改。新工作区可按[教师交接第 1 节](TEACHER_V35.md)克隆。使用具备访问权限的数据和权重，记录实际版本、来源、授权范围。输出、原始数据和模型留在云端工作盘。

**数据转换环境**使用 nuScenes 官方 SDK。`python -m preprocess` 是 DriveRender 提供的转换器，调用 [nuscenes-devkit 1.2.0](preprocess/requirements/nuscenes.txt)。只跑本仓库已投影样例时无需这一步。

1. 按[数据说明](preprocess/preprocessing.md#nuscenes)准备 `v1.0-test_meta.tgz` 和含 sweeps 的 `v1.0-test_blobs.tgz`。解压后 `data/nuscenes/raw/` 下应直接有 `v1.0-test/`、`samples/`、`sweeps/`、`maps/`。已有数据盘可按相同结构挂载。
2. `--scene_ids 0` 取 SDK 的 `nusc.scene[0]`，转换后目录是 `000`。记录原始 scene name、token 和时间范围。`--interpolate_N 4` 在 2 Hz 关键帧间取四个额外时刻，形成 10 Hz 时间轴。转换器处理整场，下面的 37 帧限制用于重建和推理。
3. test 没有目标标注，不传 `objects` 或 `dynamic_masks`。离线动态掩码由后面的 GMOS-S 推断。保留 `raw/v1.0-test/calibrated_sensor.json`，[相机适配器](realityview/preprocessing/datasets/nuscenes.py)还要读取它。

```bash
set -eo pipefail
RUN=$(mktemp -d "$PWD/rv-cloud-XXXXXX")
echo "Run directory $RUN"
git rev-parse HEAD > "$RUN/revision.txt"
conda create -n nuscenes-preprocess python=3.12 pip -y
conda activate nuscenes-preprocess
python -m pip install -r preprocess/requirements/nuscenes.txt
test -s data/nuscenes/raw/v1.0-test/calibrated_sensor.json
test ! -e data/nuscenes/processed_10Hz/test/000
python -m preprocess --dataset nuscenes --split v1.0-test --interpolate_N 4 \
  --data_root data/nuscenes/raw --target_dir data/nuscenes/processed \
  --scene_ids 0 --workers 1 --process_keys images lidar calib pose \
  2>&1 | tee "$RUN/convert.log"
```

已有 `000` 时，先核验数据来源、转换配置、文件完整性。复用要明确标记，重做则用独立目录并同步修改 YAML 的 `processed_root`。不要将 `_10Hz` 手动加到 `--target_dir`，转换器会自动加。按[相机顺序](preprocess/nuscenes/__init__.py)检查前、左前、右前、左后、右后、后。以下检查文件存在和非空，另需抽查六路同步、标定与点云投影。

```bash
python - <<'PY'
from pathlib import Path
s = Path("data/nuscenes/processed_10Hz/test/000")
files = [s / f"intrinsics/{c}.txt" for c in range(6)]
for t in range(37):
    files.extend([s / f"lidar/{t:03}.bin", s / f"lidar_pose/{t:03}.txt"])
    for c in range(6):
        files.extend([s / f"images/{t:03}_{c}.jpg", s / f"extrinsics/{t:03}_{c}.txt"])
missing = [str(f) for f in files if not f.is_file() or not f.stat().st_size]
if missing:
    raise SystemExit(f"{len(missing)} missing or empty, first five {missing[:5]}")
print("37 timestamps, 6 cameras, calibration and LiDAR files present")
PY
```

**重建和生成环境**切回 `driverender`。已有环境和资源可跳过相应安装，核对版本与摘要。[作者 README](README.md) 给出第三方工具、权重和车辆资产来源。新建环境时执行下列命令。

```bash
conda env create -f environment.yml
conda activate driverender
git clone https://github.com/yyfz/Pi3.git 3rdparty/Pi3
python -m pip install --no-deps -e 3rdparty/Pi3
git clone https://github.com/Jyxarthur/gmos.git 3rdparty/gmos
git -C 3rdparty/Pi3 rev-parse HEAD >> "$RUN/revision.txt"
git -C 3rdparty/gmos rev-parse HEAD >> "$RUN/revision.txt"
hf download yyfz233/Pi3X config.json model.safetensors --local-dir checkpoints/Pi3X
mkdir -p checkpoints/gmos checkpoints/realityview
python -m pip install gdown
gdown 1SAyc4maUcpZNgpHjkKN9jxyrHkVp2JBq -O checkpoints/gmos/gmos-s.pth
hf download yyfz233/Pi3 model.safetensors --local-dir checkpoints/gmos
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o checkpoints/gmos/sam2.1_hiera_large.pt
curl -fL https://models.vinish.dev/realistic-cars/executive-sedan.glb \
  -o checkpoints/realityview/sedan.glb
hf download jxugl777/DriveRender 1.3b_2step.safetensors \
  --revision 2bf753832547b2f66eebcdae7bf3099f6dc4fbe8 --local-dir checkpoints
hf download Wan-AI/Wan2.1-T2V-1.3B Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth \
  google/umt5-xxl/spiece.model google/umt5-xxl/tokenizer.json \
  google/umt5-xxl/tokenizer_config.json google/umt5-xxl/special_tokens_map.json \
  --local-dir checkpoints/Wan2.1
```

Pi3X 深度模型和 GMOS-S 的 Pi3 编码器是不同文件，不能互换。检查 `3rdparty/gmos/inference_gmos_s.py`、GMOS-S 三份权重和符号链接权限。当前官方流式实现要求支持 BF16 的 CUDA 设备。不能满足时记录阻塞，不要把 CPU 预检记为 GPU 成功。

## 4. A · 离线全链路，先做画质对照

保持同一 shell 的 `RUN`。只在本次工作目录写配置副本，隔离投影与中间缓存。作者 YAML 默认 `orbit`，本任务显式选择 `follow`，对比时两边保持一致。若需复现环绕视角，单独开一轮。

```bash
CFG="$RUN/nuscenes.yaml"
python - "$CFG" "$RUN" <<'PY'
from pathlib import Path
import sys, yaml
cfg = yaml.safe_load(Path("realityview/config/nuscenes.yaml").read_text())
cfg["output_root"] = str(Path(sys.argv[2]) / "geometry")
Path(sys.argv[1]).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
SCENE=(--config "$CFG" --scene 000 --trajectory follow --num-frames 37 --align-lidar)
GEN=(--model 1.3b --steps 2 --seed 0 --vae wan)
python -m realityview.prepare "${SCENE[@]}" 2>&1 | tee "$RUN/prepare.log"
PROJ=$(python - "$RUN/geometry/follow" <<'PY'
from pathlib import Path
import sys
[masks] = Path(sys.argv[1]).glob("*/000/masks.npz")
print(masks.parent)
PY
)
echo "$PROJ" > "$RUN/projection-path.txt"
python - "$PROJ" <<'PY'
from pathlib import Path
import sys, numpy as np
from PIL import Image
p = Path(sys.argv[1])
for t in range(37):
    with Image.open(p / "frames_pc" / f"{t:04}.png") as im:
        assert im.size == (832, 480)
        im.verify()
with np.load(p / "camera_pose.npz", allow_pickle=False) as f:
    for key, shape in [("cam_c2w_world", (37, 4, 4)), ("intrinsics", (37, 4))]:
        assert f[key].shape == shape and np.isfinite(f[key]).all()
with np.load(p / "masks.npz", allow_pickle=False) as f:
    shape = tuple(f["shape"])
    assert shape == (37, 480, 832)
    a, d = [np.unpackbits(f[k]).reshape(shape).astype(bool) for k in ("alpha", "dynamic")]
    assert not (d & ~a).any() and a.any(axis=(1, 2)).all()
    print("coverage and motion per frame", np.c_[a.mean((1, 2)), d.mean((1, 2))])
PY
python -m realityview.inference --input-dir "$PROJ" "${GEN[@]}" \
  --inference-cache-dir "$RUN/a-model-cache" --output "$RUN/A" \
  2>&1 | tee "$RUN/infer.log"
```

验收时检查 `prepare.log` 中的 `Pi3X frames`、`GMOS-S 000: 6 cameras, 37 frames each`、投影进度和最终 `Saved`。核对配置、GLB 文件摘要与合成后车身遮挡。新建输出根时，`prepare` 默认将深度和 GMOS-S 中间结果保存在临时目录，结束后清理。若需单独保留深度，可在全新一轮先执行同参数的 `prepare --depth-only`，再正常执行 `prepare`，并注明第二次复用了深度。深度缓存尚未做 LiDAR 校正。若需要逐路 GMOS-S 原始掩码作诊断，需要另行留存，最终 `dynamic` 已融合自车。

`--input-dir` 固定了投影几何，不再传 `--trajectory`、`--align-lidar`、`--num-frames`。确认 `$RUN/A` 下 `generated.mp4` 和 `run.json` 存在，解码核对真实帧数。A 仅生成阶段的耗时需与 `prepare` 耗时分列。

## 5. B · 冷启动流式重建，C · 仅回放投影缓存

沿用 A 的 `CFG`、`SCENE`、`GEN`。B 只依赖第 3 节的数据、相应资源和第 4 节的配置定义。若独立执行 B，先执行第 4 节到 `GEN=(...)` 为止。单卡示例如下，双卡可把生成设备改为 `cuda:1` 并单独记录。

```bash
STREAM=("${SCENE[@]}" "${GEN[@]}" --cache-dir "$RUN/windows" \
        --reconstruction-device cuda:0 --generation-device cuda:0)
python -m realityview.streaming "${STREAM[@]}" --output "$RUN/B" --dry-run \
  2>&1 | tee "$RUN/plan.log"
python -m realityview.streaming "${STREAM[@]}" --output "$RUN/B" \
  --inference-cache-dir "$RUN/b-model-cache" 2>&1 | tee "$RUN/stream.log"
python -m realityview.streaming "${STREAM[@]}" --output "$RUN/C" --cache-only \
  --inference-cache-dir "$RUN/c-model-cache" 2>&1 | tee "$RUN/replay.log"
```

- B 预检只列窗口计划。首次必须为 0 个投影命中，正式运行应看到 Pi3X 和 `Cached [start,stop)`。若首次已命中，换新缓存根再测。路径签名不能验证权重和原始数据内容。
- C 必须全命中并跳过 Pi3X。`--cache-only` 要求已有完整投影，仍会运行生成。`--cache-dir` 是投影缓存，`--inference-cache-dir` 是生成端缓存，此处各组隔离生成缓存。C 不包含实时重建成本。
- 视频分别位于 `$RUN/B/streaming/nuscenes/000/follow_f37_single_rope_graph/generated.mp4` 和对应的 `C/` 目录。比较 B 与 C 的帧数、像素差及异常帧，记录窗口末尾补齐，勿把补帧计入吞吐。

## 6. 交付与下一阶段

| 要交的证据 | 最低要求 |
| --- | --- |
| 来源 | 分支和提交号、第三方提交、环境、GPU、权重与 GLB 摘要、原始 scene token、时间轴、配置、完整命令、缓存命中数 |
| 画质 | A/B 同帧六路源图、投影、覆盖与动态掩码、生成视频。抽查第 1、20、37 帧及跨窗处，分别记录旁车消失、虚假车形、四角拉伸、路沿跳动和车身遮挡。B 的窗口 NPZ 用[读取逻辑](realityview/streaming/cache.py)解包 |
| 性能 | 单列 SDK 转换、A 重建和生成、B 重建与生成重叠的墙钟耗时、C 回放耗时。分冷启动和预热，标注设备数。另测从接收输入到第一帧可见的延迟、稳态有效 FPS、帧间隔 P50/P95 和峰值显存 |
| 证据不足 | 官方命令未直接输出的指标标为未测，另加计时点再报。10 FPS 是数据时间轴或播放速率。预处理后的磁盘回放未覆盖传感器采集与在线同步。37 帧只能冒烟验证，60 秒漂移另找一段真正连续的行程 |

**进入 V3 / V3.5**　先在 A 上定位问题，再做单变量消融。A 已有 LiDAR 校正和历史补洞。比较 `--no-align-lidar`、`--history-frames 0` 等需分别重新投影，保持其他条件不变。禁用 GMOS-S 需要额外实验代码，不能直接用 B 代替该消融。

通过验收后，`$PROJ` 可用于下列命令。第一条测已投影输入上的 1.3B 诊断，第二条仅预检。按[教师交接](TEACHER_V35.md)准备 14B 资源后再加 `--execute`。不要将原始数据目录或 B 的窗口缓存传给 `teacher_v35.py`。

```bash
python new_v2.py --input "$PROJ" --max-frames 37 --seed 0 --panels --output "$RUN/v2"
python teacher_v35.py --inputs "$PROJ" --models small large --seeds 0 1000 \
  --frames 37 --output "$RUN/v35"
```

**数据边界**　[转换器](preprocess/cli.py)支持 mini、trainval 和 test，但此版本 [RealityView 校验](realityview/config.py)只允许 nuScenes `test`、原始目录末级 `v1.0-test` 和处理目录末级 `test`。本例只作复现和评估，不进训练集，也不用于反复调参选教师。训练和选型需另备获准使用的非测试行程，先验证 split、相机标定、车体遮罩、LiDAR 与时间戳适配，再按行程隔离训练、验证和测试。日本六路视频、TeslaCam 或只有 RGB 的子集不能靠改目录名直接套用。
