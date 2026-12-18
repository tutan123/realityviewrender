# 离线报告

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
