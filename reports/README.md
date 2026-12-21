# 离线报告

[项目首页与 V1–V21](../README.md) · [复现实验](../docs/README.md) · [后续任务](../TODO.md)

克隆后直接用浏览器打开。日常阅读只需要这三份。

| 想看什么 | 从这里开始 |
| --- | --- |
| 一次看完整条脉络、逐版动态 SVG 与视频截图 | [12 · 全脉络档案](12-atlas.html)：官方 + V1–V21，另含 V22 本地阴性实验 |
| 论文 v3 与官方代码逐章精读、15 张动态 SVG、对自研工程的改进计划 | [13 · 论文 × 官方代码精读](13-paper-code.html) |
| 训练特辑：一步流/蒸馏、Waypoint-2/GenOne/Tesla Reality View、Pixel-space diffusion 专题、DLSS、可执行训练与架构路线 | [15 · DriveRender 训练特辑](15-training-special.html) |
| 训练实跑读本：A1/A2、Q1–Q5、S1/S2 成片与失败；MeanFlow 族、FlashRender、Waypoint-2、GenOne、像素扩散与 DLSS 的深读与架构假说 | [14 · 从两步教师到实时神经渲染](14-training-special.html) |
| 版本变化和视频 | [02 · 项目进展](02-progress.html#v21) · [V6 测速](02-progress.html#v6) · [V20 回放](11-official.html#watch-v20-closed) |
| 同一输入下，官方、上一版和本版有什么不同 | [09 · V21 对照](09-base.html#v21) · [59 项流程与权重索引](09-base.html#flowaudit)。原 13 的对照内容已合并到这里。 |
| 学习官方方法 | [11 · 作者的技术链路](11-official.html) 按论文、作者源码和权重解释几何、网络、采样、蒸馏和评测。 |

02 内嵌早期公开样片。V21 章节的四个播放选项读取本机 `output/v21/`，首次观看先选“官方”并观察 3.4–4.6 秒的右侧白车。其他机器只有仓库时仍能看对照表，复现视频需要[本地数据与模型](../docs/versions/V21.md)。本机完整影像版在 `output/base15/study.html`。

## 新版本对照与发布约定

每个新版本从[版本记录模板](../docs/versions/TEMPLATE.md)开始。在 02 追加进展，在 09 **同时**更新官方、上一版、本版三方对照，并在根 README 追加一行。官方链路有变化时再同步 11。保持旧章节锚点，沿用三份主报告。

1. **固定条件。** 记录作者提交、权重、输入行程、标定、分辨率、随机种子、硬件和预热次数。官方原生与同输入适配版分列，V15 加参考单列。作者更新时说明对推理的实际影响。
2. **原理与架构。** 逐项对照几何、掩码、相机射线、源图、历史帧、噪声、采样时间表、步数、主干、编解码器及训练。说明继承了什么、改了什么、代价是什么。
3. **画质。** 对齐同帧视频、失败时间点和统计区域。分开报告实拍真值和教师一致性，检查旁车、路沿、四角、跨窗跳变与漂移。注明训练和测试重叠情况。
4. **速度与时延。** 同机轮换多次，报告总耗时、生成帧率、首帧等待、峰值显存及计时边界。在线实验另报每秒新图数、采集到显示的 P50/P95、丢帧和长停顿。没有测量的数据写明原因。
5. **复现与取舍。** 关联原始统计、脚本和视频，给出保留或回退建议。检查离线链接、视频切换和窄屏排版。私有录像、数据集画面、模型与训练缓存保留在本机。

## 重建主报告

在仓库根目录运行，先按 [V15 说明](../docs/versions/V15.md) 配置 `DR_OFFICIAL`。作者仓库需包含 `1179cbd`。进展页使用 FFmpeg 的 libx264、公开样片和 [构建源文件](src/)，统计来自 [benchmarks](../benchmarks/)。

```powershell
python -m pip install Markdown beautifulsoup4 numpy
python -X utf8 reports/src/build.py --progress-only
python -X utf8 reports/src/base_study.py --official $env:DR_OFFICIAL
python -X utf8 reports/src/official_atlas.py --official $env:DR_OFFICIAL
python -m unittest discover -v
```

省略 `--progress-only` 会一并生成归档中的 01。追加 `--private` 到 `base_study.py` 才会嵌入本机影像，需要 OpenCV 和各次实验的本地输出。改动样式或播放器后重新生成 HTML。

## 历史专题

以下保留各阶段当时的判断与数据。跨版本结论以 [09 最新对照](09-base.html#v21) 为准。

| 主题 | 存档 |
| --- | --- |
| 速度与训练 | [01 实时方案](archive/01-realtime.html) · [03 学生模型](archive/03-students.html) · [06 DMD](archive/06-dmd.html) · [07 因果试验](archive/07-causal.html) |
| 官方与六路 | [04 初次接入](archive/04-official.html) · [05 V12](archive/05-v12.html) · [08 日本六路](archive/08-japan.html) |
| 历次对照 | [10 V16](archive/10-v16.html) · [12 V18](archive/12-v18.html) · [13 V20 流程快照](archive/13-chain.html) |
