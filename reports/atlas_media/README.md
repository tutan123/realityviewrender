# DriveRender V1–V21 视频 / 截图证据库

本目录是 DriveRender 全脉络档案的逐版影像索引：每一版都有真实、可追溯的已有素材，
提供适合网页播放的 H.264 成片和从成片本身截取的封面图。**没有重新生成、补画或改造任何模型结果**；
唯一的“新编码”是把没有既有 MP4 的 V11 历史增强帧阵列如实压成网页视频（见下）。

## 一眼结论

| 项目 | 结果 |
| --- | --- |
| 版本覆盖 | **V1–V21，21 / 21 available** |
| Missing | **0 个**（`summary.missing_versions = []`） |
| 真实历史源 | 20 个 `historic_existing`；1 个 `derived_web_copy`（V11，由历史 V11 增强帧阵列编码） |
| 并排 / 多版对照片 | 19 个 `is_comparison: true`（仅 V11、V14 为单版画面） |
| 成品 | 21 条 `clips/v01.mp4 … v21.mp4` + 21 张 `shots/v01.jpg … v21.jpg` |
| 体积 | clips **48.69 MB** + shots **1.79 MB** = **50.48 MB**（十进制；manifest ≈ 73 KB） |
| 质检 | 21 / 21 通过；每个成品 `ffprobe` 可读、H.264 yuv420p、faststart，解码帧数与源一致，截图非黑、有亮度方差 |

> **路径约定**：`manifest.json` 中所有路径都相对仓库根目录 `F:\AgenticRobot\DriveRender`。
> 例如 `reports/atlas_media/clips/v01.mp4`、`output/yaw2.mp4`。

## 目录与重建

```
reports/atlas_media/
  README.md                    本说明
  manifest.json                结构化清单（顶层 {schema, summary, versions:[...]}）
  clips/v01.mp4 … v21.mp4      21 条网页交付成片（H.264 / yuv420p / faststart / 无音轨）
  shots/v01.jpg … v21.jpg      21 张封面，均从对应交付成片在 poster_time_s 处提取
  audit/embedded_scan.json     reports/*.html 内嵌媒体扫描明细（内容、体积、SHA-256、字幕）
  audit/verification.json      逐项校验结果（字段、ffprobe、帧数、亮度、运动抽样）
  audit/build_state.json       重跑缓存（源文件哈希 + 编码参数；删除不会影响交付）
reports/src/collect_atlas_media.py   唯一生成器（只写 reports/atlas_media/**）
```

**重跑**（任意工作目录均可；不需要网络、不需要任何云端 / 外部模型 API）：

```powershell
python -X utf8 reports/src/collect_atlas_media.py
python -X utf8 reports/src/collect_atlas_media.py --force   # 忽略缓存，全部重新转码
python -X utf8 reports/src/collect_atlas_media.py --verify-only
```

依赖：Python 3.11+、`numpy`、`Pillow`（V11 `.npy` 编码与截帧统计），以及 PATH 上的 `ffmpeg` / `ffprobe`。
脚本只读取 `examples/`、`output/`、`reports/`、`docs/`、`rvr/` 等原始材料，**只写 `reports/atlas_media/**`**，
不修改 `output/`、`examples/` 或任何原始报告。缓存命中时复用成片/截图，但仍重新执行全部校验并重写 manifest。

### 转码与截帧规则

- 视频：FFmpeg `libx264`，`-profile:v high -pix_fmt yuv420p -preset slow -crf 24 -movflags +faststart`，
  `-an`，去掉元数据。**最长边 ≤ 960 px，小图不放大**（V11/V14 保留 320×192，V12/V16/V17/V18 保留 640×486/384）。
  分辨率按原比例取偶数。所有源均完整保留时长与帧数，没有剪成单帧或抽帧丢帧。
- 帧率与时间戳：源是 CFR 就保持原 CFR（5 / 10 / 30 / 2.5 fps 均原样）；V14 的源是 VFR，
  用 `-fps_mode passthrough` 保留 151 帧和原始 62.19 秒时间轴（成品平均 2.4282 fps）。**没有任何视频被强制成 10 fps。**
- 截图：从**交付成片** `clips/vNN.mp4` 用 `-ss <poster_time_s>`、`-frames:v 1 -q:v 2` 提取（不是取源片或另找图）。
  各 `poster_time_s` 见下表与 manifest；`shot_check` 记录尺寸、均值、标准差、暗像素占比。
- 质检（全部写入 `audit/verification.json`）：源/成品元数据；H.264 + yuv420p；偶数且非空分辨率；
  最长边 ≤ 960；时长非空且与源相差 ≤ 0.15 s；**完整解码帧数 = 源帧数**；`moov` 在 `mdat` 前（faststart）；
  全解码无错误；截图分辨率等于成片、亮度和方差非黑；三个抽样帧间存在变化（附 `motion_check`）；
  `poster_time_s` 落在片长内。另外逐项检查所有必需字段、文件存在、`id`/`version` 一一对应。

## manifest.json 字段

顶层：`schema`、`generated_by`、`generated_at`、`project_root`、`format`、`encoding`、
`provenance_status_values`、`summary`、`versions`（按 V1→V21 顺序的 21 项数组）。
`summary` 含 `counts`、`missing_versions`、`comparison_clips`、`fps_note_clips`、`bytes`、
`qa_all_passed`、`embedded_audit`、`caveats`。网站可直接用 `summary.missing_versions.length === 0` 判断完整性。

每个 `versions[i]` 都含下列必需字段（全部为实际校验后的值）：

| 字段 | 含义 |
| --- | --- |
| `version` | `"V1"` … `"V21"`（另给 `id: "v01"…"v21"`，与文件名一致） |
| `title` | 中文短主题 |
| `source_video` | **仓库相对源路径**；V11 为 `output/v11/local-v11.npy`（`source_video_kind: "npy_frame_stack"`，见下） |
| `delivered_video` / `delivered_shot` | 交付成片 / 封面路径（仓库相对） |
| `poster_time_s` | 封面取帧时刻（秒，在成片时间轴内） |
| `duration_s` | 交付成片时长（秒） |
| `resolution` | 交付成片分辨率，`"960x660"` 形式；另给 `original` / `delivered` 数值 |
| `fps_orig_or_delivered` | 交付成片平均 fps 数值（与源一致；V14 为 2.4282 的 VFR 平均） |
| `has_fps_notes` | 是否有帧率提示（布尔；与 `fps_note` 非空一致） |
| `fps_note` | 非 10 fps / 插帧 / VFR / 采样帧率等说明（无提示时为空串） |
| `is_comparison` | 是否多版并排 / 同版多配置 / 多栏对照 |
| `description` | 画面里该看什么、各格位置、以及局限 |
| `provenance_status` | `historic_existing` / `embedded_extracted` / `derived_web_copy` / `missing` 之一 |
| `attribution` | 数据与生成来源、署名 / 许可提示 |
| `why_selected` | 为什么选它（含证据链；为何不是别的候选） |
| `status` | `"available"`（缺失时为 `"missing"` 并附 `available_closest_evidence`） |
| `original` / `delivered` | 源（或 V11 帧阵列）与成片的宽高、帧数、时长、字节数、fps 等；`delivered.faststart` |
| `shot_check` / `motion_check` | 截图亮度/方差/暗像素统计；三个抽样帧的平均绝对差 |
| `secondary_sources` | 同版候选 / 对照 / 证据文件清单（便于继续追溯） |
| `evidence_refs` | 文档、JSON、代码里能证明归属的参考点 |
| `qa_passed` | 该版所有校验是否通过（全为 `true`） |

`provenance_status` 口径（也写在 manifest 的 `provenance_status_values`）：

- `historic_existing`：选中的是仓库内 **当时就存在的历史产物**（`examples/` 公开样片或 `output/` 本地结果）；
  交付的 `clips/vNN.mp4` 是对它的网页转码。
- `embedded_extracted`：从报告 HTML 的 data URI 解码得到源（**本次没有使用**：所有选中的源都有独立历史文件，
  且 `examples/` 原片质量高于内嵌重编码副本；内嵌副本仅用于交叉核对，见 `audit/embedded_scan.json`）。
- `derived_web_copy`：交付片由**保存下来的历史帧阵列**编码而来，而非已有 MP4（**仅 V11**，见下）。
- `missing`：没有可归属的历史视频（**本次没有**；生成器如遇源缺失会写 `missing`、`status: "missing"` 和
  `available_closest_evidence`，不会用别版冒充）。

## 逐版一览

时间均为交付成片时间；`›` 表示 `is_comparison: true`（19 条），`—` 为单版画面（V11、V14）。
`src` 均在仓库根下；成片路径为 `reports/atlas_media/clips/{id}.mp4`，封面为 `reports/atlas_media/shots/{id}.jpg`。

| 版本 | 中文短主题 | 选中源（仓库相对） | 交付分辨率 / 时长 / fps | 时刻 | 对照 | 来源状态 |
| --- | --- | --- | --- | ---: | :---: | --- |
| V1 | 单图原地右转 5°：几何输入、两步与四步 | `output/compare.mp4` | 960×216 / 3.4 s / 5 | 1.8 s | › | historic_existing |
| V2 | 四路与六路同屏：增加左右 B 柱相机 | `output/TeslaCam/V2/Four-vs-Six.mp4` | 960×540 / 5.7 s / 30 | 2.6 s | › | historic_existing |
| V3 | 路面尺度 vs 车速校正历史帧尺度 | `examples/v3-scale.mp4` | 960×356 / 5.7 s / 10 | 2.8 s | › | historic_existing |
| V4 | 31.7 秒长片：固定尺度与滚动尺度 | `examples/v4-rolling.mp4` | 960×356 / 31.7 s / 10 | 12.0 s | › | historic_existing |
| V5 | 上角修复：旧镜像补图 vs 可见性检查 | `examples/v5-corners.mp4` | 960×486 / 5.7 s / 10 | 2.8 s | › | historic_existing |
| V6 | 640×368 四格提速与失败对照 | `examples/v6-speed.mp4` | 960×664 / 5.7 s / 10 | 4.8 s | › | historic_existing |
| V7 | 旁车进入右侧 B 柱：生成与投影对照 | `examples/v7-handoff.mp4` | 960×558 / 5.7 s / 10 | 4.2 s | › | historic_existing |
| V8 | 几何改进与一步输出层拟合对照 | `examples/v8-compare.mp4` | 960×512 / 11.4 s / 10 | 7.4 s | › | historic_existing |
| V9 | 留出 0103：教师、V8、V9、V10 同屏 | `output/v10/0103.mp4` | 960×642 / 11.7 s / 10 | 4.0 s | › | historic_existing |
| V10 | 公开路线 640 对照：教师、V8、V9、V10 | `output/v10/public-640.mp4` | 960×620 / 5.7 s / 10 | 2.8 s | › | historic_existing |
| V11 | 本车四路输出端保真增强（local） | `output/v11/local-v11.npy` | 320×192 / 5.7 s / 10（编码） | 2.8 s | — | derived_web_copy |
| V12 | 留出机位：实拍、旧教师、V12 无/加参考 | `output/v12/next/tokyo.mp4` | 640×384 / 7.4 s / 10 | 4.2 s | › | historic_existing |
| V13 | DMD 小规模后训练：V10、仅终点、+DMD | `output/v13/heldout/v13-cars.mp4` | 960×192 / 11.4 s / 10 | 2.8 s | › | historic_existing |
| V14 | 浏览器逐帧回执节奏的四路跟车 | `output/v14/chase.mp4` | 320×192 / 62.19 s / VFR≈2.43 | 31.0 s | — | historic_existing |
| V15 | 两步基线：原权重、解码器、黑车提示、参考 | `output/v15/quality.mp4` | 960×486 / 11.1 s / 10 | 5.5 s | › | historic_existing |
| V16 | 日本留出前摄：V14、仅终点、+DMD | `output/v16/japan.mp4` | 640×486 / 8.0 s / 2.5 | 1.2 s | › | historic_existing |
| V17 | 调度与预览：最新输入、几何预览（与 V18 同片） | `output/v18/replay.mp4` | 640×486 / 64.0 s / 10（回执采样） | 32.0 s | › | historic_existing |
| V18 | 双解码与投影融合：nuScenes 两段 | `output/v18/mini.mp4` | 640×486 / 24.0 s / 2.5 | 2.8 s | › | historic_existing |
| V19 | PSR 一步与按可见度调节细节（合辑） | `output/v19/compare.mp4` | 960×660 / 30.0 s / 5 | 3.6 s | › | historic_existing |
| V20 | 两窗连续生成：PSR 一步与两步+源参考 | `output/v20/closed.mp4` | 960×660 / 22.2 s / 5 | 4.0 s | › | historic_existing |
| V21 | 分窗输出头：V15、V20、V21 一步/两步续窗 | `output/v21/quality.mp4` | 960×660 / 22.2 s / 5 | 4.0 s | › | historic_existing |

各版更细的观察点与局限见 `manifest.json` 的 `description`、`why_selected`、`secondary_sources`、`evidence_refs`。

### 非 10 fps 的 9 条（`has_fps_notes: true`）

- **V1** 原片/成品 5 fps，17 帧 / 3.4 s（三栏静止旋转对照；源输出是 10 fps）。
- **V2** 原片/成品 30 fps，171 帧 / 5.7 s；模型原始输出是 640×368@10 fps、57 帧，展示版做了光流插帧和三维车身合成（非 10 fps）。
- **V14** 原片/成品 **VFR**，151 帧 / 约 62.19 s，平均 2.43 fps；按浏览器逐帧回执时间戳重建，含源录像间断，成品保留时间戳（非 10 fps）。
- **V16** 2.5 fps（5/2），20 帧 / 8.0 s 慢放（非 10 fps）。
- **V17** 10 fps 是**浏览器回执 10 Hz 采样帧率**，不是扩散生成速度（实际约每秒 2 张多）；本条按约定加 `fps_note` 提示。
- **V18** 2.5 fps，60 帧 / 24.0 s 慢放（非 10 fps）。
- **V19 / V20 / V21** 各 5 fps 慢放（150 帧/30.0 s、111 帧/22.2 s、111 帧/22.2 s；非 10 fps）。
- 其余 V3–V10、V12、V13、V15 为 10 fps；V11 由 10 fps 帧阵列编码（与原评估一致）。

## 关键归属证据（特别是 V1、V2、V11、V17）

### V1：不是 V9，也不是新拍样例

- `output/yaw2.json` / `yaw4.json`：`steps` 2 / 4，`832×480`，17 帧，`yaw: 5.0`，`fps: 10`，`image: sample.jpg`，`seed: 42`；
  `denoise_0.seconds` = **21.574 / 42.41**，`decode.peak_allocated_mib: 4632`。
  这些数值与 `docs/legacy.md`“RTX 3060 12 GB 实测”和首个提交 `b0cec28` README 的 V1 表（21.57 s / 42.41 s / 4,632 MiB）逐项一致。
- `output/compare.mp4` 画面顶部标签：“几何输入 | 原地右转 5°”、“DriveRender 1.3B / 2 步”、“DriveRender 1.3B / 4 步”；
  1920×434、5 fps、17 帧、3.4 s，文件时间 2026-12-17 21:34:57（yaw4 之后 10 秒，远早于 V2/V3 输出）。
- 逐帧核对：`compare.mp4` 中间/右栏与 `yaw2.mp4` / `yaw4.mp4` 同帧的缩放后 RGB 平均绝对差约 **5 / 255**；
  所以这条 V1 总结片确实由那两次 V1 初版验证拼成，不是别的版本。`yaw2_warp.mp4` 是几何输入（左栏）的旁证。
- **局限**：单张论文示例图、纯 5° 原地旋转；不是行车、不是平移视差，不能证明遮挡或几何正确。`output/two_windows.mp4` 是 336×192、37 帧的双窗 V1 补充，不选它作为主片。

### V2：真实早期多路试验，不是 V1 旋转

- `output/TeslaCam/V2/说明.md`（与片同目录）写明：四路（前、后、左右后侧摄）vs 六路（增加左右 B 柱），公开行程第 139.0–144.7 秒，
  同前视参考、同运镜、模型、种子 42；57 帧均值投影覆盖率 **82.3% / 98.5%**，黄线偏差 **1.69 / 1.68 px**——
  与当前 `reports/src/history.md` 的 V2 节完全一致。文件时间 2026-12-17 23:25，早于 V3 提交 `cd51d4e`（12-18 00:27）。
- 该片顶部自带“DriveRender 四路与六路对照 / 同一时刻 / 相同运镜 / 1.3B · 4 STEP”，下方六格同步输入可逐路核对；
  局限：相机、深度、轨迹为估计，三维自车是示意模型；30 fps 是插帧展示版；无真实目标视角真值。
- 也检查了更早的 `output/TeslaCam/RealityView.mp4`（21:34，四路试渲染）和 `output/TeslaCam/V2/RealityView-3.mp4` 等；
  选 `Four-vs-Six.mp4` 因为它是 V2 独有主题（四→六）的最直接同屏对照。`output/TeslaCam/V2/six.mp4`、`four.mp4` 是单版备选。
- **报告内嵌**：`reports/02-progress.html` 的 12 条视频仅覆盖 V3–V8；V1/V2 没有内嵌副本，证据在 `output/` 历史文件。

### V11：真实增强帧，但没有既有 MP4

- `rvr/evaluation/eval_v11.py` 把每个案例的 V11 Refiner 输出保存为 `output/v11/<key>-v11.npy`（没有写视频）；
  `output/v11/raw/<key>.mp4` 是 **V10 原始生成**，不是 V11 结果。
- `output/v11/local-v11.npy` 形状 `(57, 192, 320, 3)`、`uint8`，与 `output/v11/raw/local.npy` 逐像素平均绝对差约 **4.07 / 255**（真实发生了增强）；
  `output/v11/metrics.json` 记录 `local` / `passing` 等案例的 v10 与 v11 分组指标；代码说明动态/无效区域逐像素不变。
- 交付 `clips/v11.mp4` 是直接按 RGB24、320×192、10 fps 把 57 张增强帧 H.264 编码；**没有和 raw 做拼接，也没有改帧**。
  故 `provenance_status: "derived_web_copy"`，`source_video_kind: "npy_frame_stack"`，`derivation_note` 明示。
  若网站需要未增强的 V10 对照，可单独引用 `output/v11/raw/local.mp4`，不要当作 V11。

### V17：无单独成片，使用与 V18 同片的原始回放

- `output/v17/` 只有 `latest/preview/hybrid/filled` 的 `stats.json`、`trace.json`、`model.json`，没有任何 mp4；没有把 trace 重绘当历史影片。
- `reports/src/update18.py` 的 `media()` 读取 `output/v18/replay.mp4` 作为“四路回放 · 真实停顿”，
  HTML 下拉默认片序为 `['japan','mini','replay']`；说明文字明确：“上排为 V17 最新输入与 V18 双解码融合，下排为几何预览与补洞预览。
  四次回放按各自浏览器回执取最近一张，10 Hz 采样”。
- `output/v18/replay.mp4` 画面顶部四格标签实测为 `V17 / latest`、`V18 / hybrid`、`V17 / projection`、`V18 / fill preview`。
  所以 `clips/v17.mp4` 用这条 640×486、10 fps、64 s、640 帧的原始成片，**原样保留四格**；
  `is_comparison: true`，`shared_source_with: ["V18"]`，描述中明确声明与 V18 共用、不是 V17 单独成片。
- **注意**：10 fps 为回执采样率，V17 真实交付约每秒 2 张多；不要把此数字当作实时生成吞吐。V18 单独条目使用 `output/v18/mini.mp4`（report 的默认片，60 时刻、含 0916 失败段；`japan.mp4` 20 时刻为备选）。

### 其他易混淆处的处理

- **V9 / V10** 都在 `output/v10/` 下命名，容易把目录当版本：V9 取四格对照 `0103.mp4` 的 **左下格 "V9 / ONE STEP"**，不是整片叫 V9；
  V10 取 `public-640.mp4` 的 **右下格 "V10 / COMPACT"**。两片四格均为 `2 STEP / REFERENCE`（两步教师）、`V8 / OUTPUT HEAD`、`V9 / ONE STEP`、`V10 / COMPACT`。
  V9 的独立单版文件 `output/v10/heldout/0103-v9.mp4`、V10 的 `heldout/...-v10.mp4` 也真实存在，保留为 `secondary_sources`。
- **V12** 选 `next/tokyo.mp4`（先夜后昼两段 × 四格：留出实拍 / 旧教师 / V12 无参考 / V12 加参考），来自 `rvr/media/review_v12.py`；
  `comparison.mp4`（车尾代理）、`white-car.mp4`、`depth.mp4`、`regions.mp4`、`long.mp4` 作为备选。tokyo 不是东京 3 个常规站名，而是 `jp4651 / jp1987` 两段留出前摄，已按 review 的 JAPAN 槽核对。
- **V13** 选 `v13-cars.mp4`（左 V10、中仅终点、右 +DMD；先四路 local-full 5.7 s 后六路 passing-full 5.7 s），
  不选 `v13-front.mp4`（四格含实拍，夜/昼各一段）是因其三列对照更直接对应 DMD 主表；两者均可追溯。
- **V14** 选浏览器回执重建的 `chase.mp4`（不是等间隔的 `current.mp4`、不是 guard/students 子实验），并保留其 VFR 时间戳。
- **V15** 选 6 格 `quality.mp4`；`aligned/steps/geometry/follow/additional/front` 为备选。上排左上为上游组件 + 空提示两步（本机适配，非独立官方样片）。
- **V16** 选 `japan.mp4` 四格配对（实拍 / V14 / endpoint / endpoint+DMD）；`mini.mp4`（nuScenes 两段）、`decoder.mp4`（解码器）、`road.mp4`（端到端回放）为备选。
- **V19** 唯一成片 `compare.mp4` 是两段合辑：前 8 s 为 PSR 留出前摄（3525 白天 / 18277 夜间，真实前 17 帧历史，20 帧续窗），后 22 s 为可见度加权四格；
  `output/v19/preview.jpg` 是脚本保存的第 21 帧附近静帧（仅参考）。没有改切掉第二段。
- **V20** 选 `closed.mp4`（三站点 × 四臂、从噪声连续两窗），而不是 `compare.mp4`（四种消融 29.6 s）或 `psr.mp4`（仅实拍历史后 20 帧）；
  三者分别对应“两窗连续生成 / 旁车与编解码 / 单独检验 PSR”。`closed.mp4` 第 21 帧（4.0 s）是 film20.py 自动保存的静帧时刻，封面取在 4.0 s。
- **V21** 选 `quality.mp4`（V15 两步+两步 / V20 / V21 一步+一步 / V21 两步+一步），
  而 `official.mp4`（官方 / V15 / V20 / V21）、`history.mp4`（源图与历史干预）、`mixed.mp4`（四种步数分配）作为备选；
  4.0 s 对应品川第 21 帧、白车轮廓最明显的区间（3.4–4.6 s），也是 film21.py 保存静帧的时刻。
- **未单列独立官方基线片**（可选项）：V15 `quality.mp4` 的左上格是上游组件/空提示两步，V21 `official.mp4` 的左上格是官方两步 320×192 适配版，
  `output/compare18/official-v18.mp4` 也含官方原生对照。按任务“不属于 V1–V21 强制计数”，没有额外塞进 21 条。

## 内嵌媒体审计（reports/*.html）

`audit/embedded_scan.json` 是逐条明细；摘要：

| 报告 | 内嵌视频数 | 内嵌图片载荷 | 视频载荷字节 | 说明 |
| --- | ---: | ---: | ---: | --- |
| `reports/02-progress.html` | 12 | 13 | 33,547,100 | 捕获字幕标为 V3(1)、V4(1)、V5(6，含 V5.1→归 V5)、V6(2)、V7(1)、V8(1)；与 `examples/` 的 12 条公开样片一一对应 |
| `reports/archive/01-realtime.html` | 2 | 3 | 5,114,739 | 都是 V6 两条（与 02 中同一载荷 SHA-256 相同） |
| 其余 11 份 HTML（09-base、11-official、archive/03–08、10、12、13 等） | 0 | 0 | 0 | 没有 data-video data URI（`output/` 下的私有 review.html/study.html 不在 reports 审计范围，未当公开源） |
| **合计** | **14** | **16** | **38,661,839** | 全部为 V3–V8 公开样片及其重复副本；**无 V1 / V2 / V9–V21 内嵌视频** |

补充：`archive/08-japan.html` 的 `films` 来自 JSON 占位、`v.src='data:video/mp4;base64,'+films[...]`，公开版实际没有嵌入载荷；
脚本只统计真实 data URI 载荷，不会把它误算成内嵌视频。`output/v18/index.html` 等私有 review 页面另有 data URI，但刻意不作为公开仓库源。
交付选的是 `examples/` 中的原始独立 MP4（而非 02 里重编码过的内嵌副本），并在 `secondary_sources` 里给每个 V3–V8 项保留了 `reports/02-progress.html（内嵌副本）` 线索。

## 归属、许可与使用边界

- **cfahlgren1 / Tesla FSD Drive 5 min**（CC BY 4.0）：V2（公开 clip_02）、V3–V8、V10、V13（公开六路 passing-full）。各片内已带 “cfahlgren1 / CC BY 4.0” 署名；本项目做裁切、重投影、生成、合成、排版与转码。样片仅展示研究效果，可能有漏车、变形、重影。
- **nuScenes mini**（非商业研究使用）：V9（0103 留出场景）、V18（mini 0103 / 0916）。原始 nuScenes 图像、教师缓存与权重不随 Git 发布；使用者需自行遵守 nuScenes 条款。
- **Turing Motors / Japan-Open-Driving-Dataset-Sample**：V12（jp4651 / jp1987 留出前摄）、V15（三组日本站点）、V16（3525 / 18277）、V19（3525 / 18277 + 本地站点）、V20、V21（品川 / 3525 / 18277）。仅作本地研究回放；具体数据许可以其数据集页面为准，原始录像未由本目录发布。
- **本机私有录像**：V11（四路 local）、V14（四路回放）、V17（四路回放）仅在本地供研究；本目录只包含模型生成 / 处理后的画面，不含原始录像文件、遥测或权重，不应上传或外传原始素材。
- **合成自车**：V2、V3–V8、V13、V14 等片中的车身是程序化示意模型，不代表真实车辆尺寸、号牌或位置真值。所有内容仅用于离线研究与可视化，**不能用于驾驶决策、事故判断或距离测量**。

## 质检摘要与已知局限

- 21/21 项 `qa_passed: true`：`ffprobe` 全部读到 `h264 / yuv420p`、有效分辨率/时长，`faststart` 均为 true；
  所有成片 `-xerror -f null -` 全解码无错误，解码帧数与源一致（例如 V1 17→17、V4 317→317、V17 640→640、V14 VFR 151→151）。
- 截图统计（`shot_check`）：最低平均亮度 85.53（V2，0–255）、最低亮度标准差 30.68（V11）、最高暗像素占比 0.0675（V17 的黑色投影区，属画面内容）；
  全部远高于非黑阈值（mean ≥ 12、std ≥ 6、dark ≤ 0.9）。`motion_check` 三帧采样相邻平均绝对差 11.1（V1，单图旋转本身近乎静止）～59.2（V12），
  没有“截图全黑”或“整条只截成一帧”的问题。
- 体积：clips 48,689,401 B、shots 1,791,806 B；最大单条 `v17.mp4`（64 s、640 帧）、`v04.mp4`（31.7 s）等仍保持很短加载时间；
  平均约 2.3 MB/条（仅片段，封面每张几十 KB）。
- **V11** 是唯一 `derived_web_copy`：历史 V11 没有 MP4，只有 numpy 帧；重新编码没有改画质以外的内容（H.264 本身有损）。**V17** 是与 V18 共用的四格片，不能当 V17 单独成片引用；
  **V1** 是纯旋转功能检查，**V2** 的相机/轨迹为估计且 30 fps 为插帧，均不能证明真实车外位置精度；其余版本的质量结论都限于各自文档的样本/训练条件。
- V9、V15、V17、V18、V19、V20、V21 的若干片段含模型教师、官方组件或失败案例（如 V18 的 0916 碎块、V20/V21 的白车缩短/拖影），**同屏不等于同源实测真值**；描述中已逐条注明。
- V14、V16、V18、V19–V21 是慢放/降频回放，V1、V2、V19–V21 也不是 10 fps；详情以 `fps_note` 为准。
- 所有选择均止于 2026-12-20 的仓库状态；`output/v22/`（未在 V1–V21 范围）未纳入。本目录不修改原项目 `output/`、`examples/`。
