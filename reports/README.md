# 离线报告

[项目首页](../README.md) · [复现和版本索引](../docs/README.md) · [报告生成代码](src/)

## 13 · 官方对照与 V20

先读 [13-chain.html](13-chain.html)，包含 V20 五项对照、59 项流程和 951 个张量的索引。想了解历次试验时打开 [09-base.html](09-base.html)。两页由同一份源文件生成，命令见下方第 09 节。V20 的视频、缓存与运行顺序见 [复现说明](../docs/versions/V20.md)。本机两份影像版分别在 `output/audit/index.html` 和 `output/base15/study.html`。

| 早期专题 | 内容 |
| --- | --- |
| [03](03-students.html) · [04](04-official.html) | 早期学生与作者仓库接入 |
| [05](05-v12.html) · [06](06-dmd.html) | V12 评测和 DMD |
| [07](07-causal.html) · [08](08-japan.html) | 因果实验和日本六路数据 |

## 12 · 刷新率与车辆交接

[12-v18.html](12-v18.html) 单独列出 V17 与 V18，完整对照页首也有同一组数据。用 `python reports/src/update18.py` 根据已提交的汇总重建。带三段视频的本机版见 [复现说明](../docs/versions/V17-V18.md)。

## 11 · 作者技术链路

[11-official.html](11-official.html) 按论文 v3、作者仓库 `1179cbd` 和权重文件快照核对几何、网络、采样、蒸馏和评测。运行 `python reports/src/official_atlas.py --official $official` 重建，需要作者 Git 仓库中包含该提交。源码索引读取 Git 对象，排除本机未跟踪文件。

## 10 · V16 因果短窗与 DMD

[10-v16.html](10-v16.html) 对照 V14 的两种噪声设置、V16 仅终点组与 DMD 组，分开列出日本实拍、nuScenes 跟车和四路浏览器回放。已提交的 [数值](../benchmarks/v16.json) 支持离线阅读。安装 NumPy、SciPy、OpenCV 后从仓库根目录执行 `python run.py v16_report` 可更新公开页。按 [V16 复现记录](../docs/versions/V16.md) 准备好各组原始输出后再加 `--collect --private`，把对照视频嵌入本机版。

## 09 · 作者 Base 和本地各版本

双击 [09-base.html](09-base.html) 可以离线阅读对齐表、切换指标、查看 37 帧窗口和计算不同尺寸的 token 数。公开版本仅包含文字、代码链接、图解与数字。第 10 节列出了完整的实验顺序和环境前提。数据文件在 [benchmarks](../benchmarks)。

新版包含 V16 配对数据、8 组差异与盲看模式。用 Python 和 NumPy 在项目根目录运行以下命令即可根据已提交的结果更新公开版。作者仓库用于核对源码位置，`1179cbd` 与 `5606c4d` 的推理代码一致。用本机 V16 评估输出重算配对数据可执行 `python run.py paired_v16`，完整影像版还需 OpenCV 与当地实验输出。

```powershell
$official = 'F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender'
python reports/src/base_study.py --official $official
```

加上 `--private` 才会另存本机多媒体版 `output/base15/study.html`。本机版需要 OpenCV、NumPy 和本地的 V15、六路、多组步数对照结果，其中四段视频由 `media_v15.py` 和 `six_media.py` 生成。项目不提交含日本样本帧、录像和个人模型的文件。请保持 `output` 与 `tmp` 受 Git 忽略。

## 01 和 02

在浏览器中打开 [01-realtime.html](01-realtime.html) 或 [02-progress.html](02-progress.html)。每个文件都内嵌其所需的样片、封面、样式与脚本。两份文件放在同一目录时可以互相切换。只有查看外部论文和仓库链接需要联网。

## 更新报告

阅读成品不需要安装依赖。维护者可从仓库根目录重新生成。需要 Python 3.11 或更高版本、带 libx264 的 FFmpeg，以及下面两个 Python 包。

```powershell
python -m pip install Markdown beautifulsoup4
python -X utf8 reports/src/build.py
```

- 技术方案取自`docs/one_step.md`，数据图和延迟模拟读取 `benchmarks/rtx3060.json` 的指定测量组。章节拆分、标题与导读在 `src/build.py` 中定义。
- 项目进展正文在 `src/history.md` 中。17 项开发记录取自 `docs/architecture.html` 的待办区域。
- `src/media.py` 只读取 `examples` 中列出的公开样片，内嵌版经 H.264 压缩并保留片长。构建缓存写入已忽略的 `tmp/report-clips`，原始样片不变。
- `src/style.css` 和 `src/reader.js` 在构建时嵌入。修改源文件后再运行构建命令，避免手工编辑含视频数据的成品。
