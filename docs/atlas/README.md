# DriveRender 全脉络档案 · 源文件索引

主阅读入口：[reports/12-atlas.html](../../reports/12-atlas.html)。它是一张可从磁盘直接打开的静态网页：官方实现与 V1–V21 每版都有动态 SVG 架构图、顺序技术链路、关键指标与边界，以及对应的视频和截图。相对路径指向同仓库的 `reports/svg/`、`reports/atlas_media/`、`output/` 与 `benchmarks/`，不需要服务器或外部资源。

| 文件 | 内容 | 使用方式 |
| --- | --- | --- |
| [timeline.json](timeline.json) / [timeline.md](timeline.md) | 官方 + V1–V21 共 22 条技术档案：理念、继承、真实改动、6–10 步技术链路、209 项带口径指标、限制与证据 | 主报告的源数据；查证具体版本时读 MD |
| [benchmark-synthesis.json](benchmark-synthesis.json) / [benchmark-synthesis.md](benchmark-synthesis.md) | 官方与自研的独立定量核算：V21 五路公平表、8 组相邻对照、29 条跨期里程碑、15 条可比性规则 | `json` 供程序复核，`md` 解释为什么不能拼速度榜 |
| [V22-experiment.md](V22-experiment.md) | 本机新增的 V22 阴性实验：假设、四次评估的残差位置、三条跟车与两条真实前摄结果、计时、失败机理、复现 | 与 V21 基线并读；结论不替换默认 |
| [v22-section.html](v22-section.html) | 主报告 V22 章节的源片段（由构建器内联） | 修改该实验展示时编辑此文件并重建报告 |
| [../../reports/svg/README.md](../../reports/svg/README.md) | 22 张动态 SVG 的生成与校验说明 | `python reports/src/atlas_diagrams.py` 重建；单张也可直接打开 |
| [../../reports/atlas_media/README.md](../../reports/atlas_media/README.md) | 逐版视频/截图的来源、选择理由、转码与缺失标记 | 先读 manifest，再播放本地副本 |
| [../../reports/src/atlas_build.py](../../reports/src/atlas_build.py) | 全套报告构建器（样式与交互分别在 `atlas.css`、`atlas.js`） | 无网络、无模型调用，纯 HTML 生成 |

## 证据分级

1. **直接实测 / 原始文件**：`benchmarks/*.json`、逐帧 `.npy`、视频帧、源码与配置。本机私有录像和模型权重不入公开 Git。
2. **历史版本当时的研究记录**：`docs/versions/*.md`、旧报告与归档；能说明当时做了什么、观察到什么，但原始产物可能已精简。
3. **教师或官方一致性**：MAE、边缘 F1、LPIPS 对模型输出评分。只说明相似度，不等于真实世界保真度；跟车新机位没有同步高位实拍真值。
4. **真实前摄留出**：jp3525 / jp18277 上对实拍的指标，用于检验能否迁移到真实相机；它们也不是预测未来或长时漂移的证明。
5. **本档案的二次归纳**：由上述材料汇总，不新增隐藏实验结论。对未保存、未测量的量明确留空。

## 重建

从仓库根目录运行。报告构建只读取本目录的 JSON、`benchmarks/` 与媒体 manifest，不需要 GPU 或网络。

```powershell
python -X utf8 reports/src/atlas_diagrams.py
# 如需重新从历史产物收集 V1–V21 媒体（需要本机 ffmpeg/ffprobe）：
# python -X utf8 reports/src/collect_atlas_media.py
python -X utf8 reports/src/atlas_build.py
$py = (Get-Content python.local.txt).Trim()
& $py -m unittest tests.test_atlas tests.test_v22 tests.test_reports -v
```

## 本轮未做的事

- 没有调用 GPT、OpenAI API、Codex CLI 或其他云端生成模型；新增的 V22 只在本机用已发布权重、已有 V21 残差与本地缓存运行。
- 没有把 V22 写成已发布的 V22 正式版本：它没有通过真实前摄留出与同算力质量门槛，因此保留为 `docs/atlas/` 下的实验记录，不改 `docs/versions/` 的 V1–V21 版本清单或旧三份报告。
- 没有重训 1.3B 主干、没有新采真实跟车真值、没有把离线吞吐改写成端到端实时 FPS。这些属于 V23/V24/V25+ 的验收范围，见 [TODO.md](../../TODO.md) 与主报告路线图。

## 交付时实际做过的校验（2026-12-20）

- 全仓单元测试（配置的 `echoavatar` 环境）：交付 Atlas 时为 `Ran 164 tests ... OK (skipped=5)`；新增论文×代码报告后全仓为 `Ran 167 tests ... OK (skipped=5)`（新增 V22 调度/结果 3 项、Atlas 数据/链接/媒体 4 项、论文×代码报告 3 项；既有报告发布测试兼容新增 HTML）。
- Chromium/Playwright 打开本地 `reports/12-atlas.html`（不经服务器）：22/22 对象图加载为 SVG，22/22 有运行中的 CSS/SMIL 动画；22 个页面视频全部读出有效宽高和时长；390 px 视口无页面级横向溢出，无脚本错误。桌面截图存于本机 `output/atlas_qa/`。
- 媒体 QA：21/21 成品 `ffprobe`/解码通过、关键帧亮度/方差非黑，manifest 来源状态为 20 个历史现成 + 1 个由真实 V11 增强帧编码的网页副本，0 missing。
- V22 单机本地推理两阶段均退出 0：三条跟车 + 两条真实前摄留出，所有对照臂 `.npy`/评分/视频已落盘，未出现像素核对失败；测试和复核均未调用外部模型 API。
