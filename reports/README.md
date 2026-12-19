# 离线报告

## 09 · 作者 Base 和本地各版本

双击 [09-base.html](09-base.html) 可以离线阅读对齐表、切换指标、查看 37 帧窗口和计算不同尺寸的 token 数。公开版本仅包含文字、代码链接、图解与数字。第 10 节列出了完整的实验顺序和环境前提。数据文件在 [benchmarks](../benchmarks)。

用 Python 3.11 在项目根目录运行以下命令即可根据已提交的结果更新公开版。作者仓库用于核对源码位置，版本为 `5606c4dc33fd4ea7671cb765049fb8624f28efdc`。

```powershell
$official = 'F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender'
python reports/base_study.py --official $official
```

加上 `--private` 才会另存本机多媒体版 `output/base15/study.html`。本机版需要 OpenCV、NumPy 和本地的 V15、六路、多组步数对照结果，其中四段视频由 `media_v15.py` 和 `six_media.py` 生成。项目不提交含日本样本帧、录像和个人模型的文件。请保持 `output` 与 `tmp` 受 Git 忽略。

## 01 和 02

在浏览器中打开 [01-realtime.html](01-realtime.html) 或 [02-progress.html](02-progress.html)。每个文件都内嵌其所需的样片、封面、样式与脚本。两份文件放在同一目录时可以互相切换。只有查看外部论文和仓库链接需要联网。

## 更新报告

阅读成品不需要安装依赖。维护者可从仓库根目录重新生成。需要 Python 3.11 或更高版本、带 libx264 的 FFmpeg，以及下面两个 Python 包。

```powershell
python -m pip install Markdown beautifulsoup4
python -X utf8 reports/build.py
```

- 技术方案取自根目录的 `one_step.md`，数据图和延迟模拟读取 `benchmarks/rtx3060.json` 的指定测量组。章节拆分、标题与导读在 `build.py` 中定义。
- 项目进展正文在 `history.md` 中。17 项开发记录取自 `architecture.html` 的待办区域。
- `media.py` 只读取 `examples` 中列出的公开样片，内嵌版经 H.264 压缩并保留片长。构建缓存写入已忽略的 `tmp/report-clips`，原始样片不变。
- `style.css` 和 `reader.js` 在构建时嵌入。修改源文件后再运行构建命令，避免手工编辑含视频数据的成品。
