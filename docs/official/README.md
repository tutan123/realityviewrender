# 官方论文 v3 × 官方参考代码 `1179cbd`：精读笔记索引

主阅读入口：[论文 × 官方代码精读报告](../../reports/13-paper-code.html)。它把官方论文、官方参考工程与我们自己的 `F:\AgenticRobot\DriveRender` 分成三类证据，并给出 15 张细致动态 SVG 架构/训练/推理/实验图。

**对象固定**：论文为 arXiv:2611.40556v3（`F:\AgenticRobot\driverender_github\DriveRender.pdf`，与自研根 `paper.pdf` 同 SHA-256）；官方参考代码为 `F:\AgenticRobot\driverender_github\DriveRender-official`，commit `1179cbdd0229e3dc89946d66f1fa25508086a627`。我们自己的工程是 `F:\AgenticRobot\DriveRender`，它的 V1–V22 记录另行存放，二者不混。

| 文件 | 回答的问题 | 主要来源 |
| --- | --- | --- |
| [paper-reading.md](paper-reading.md) · [paper-facts.json](paper-facts.json) | 论文逐章说了什么？Eq.1–10 的精确定义、训练配方、全部实验表、附录与未报告项 | `paper.txt` 1642 行全文、表 1–5/S1–S5、Appendix B–C |
| [code-geometry.md](code-geometry.md) · [code-geometry.json](code-geometry.json) | 几何/观测怎么构建？Pi3X/GMOS/LiDAR、Eq.2、车辆栅格化、离线 prepare 与 streaming 的区别 | 官方 `realityview/{prepare,render,trajectory,vehicle,config}.py`、`streaming/*`、`preprocessing/*` |
| [code-generator.md](code-generator.md) · [code-generator.json](code-generator.json) | 生成器/推理逐行做什么？四流张量、RoPE、Plücker、窗口、VAE、采样器、权重加载、运行时优化、训练缺席 | 官方 `driverender/{rollout,dataset,loading,cli,acceleration,inference_cache}.py`、`models/*`、`pipelines/*`、`diffusion/flow_match.py` |
| [release-and-gaps.md](release-and-gaps.md) · [release-and-gaps.json](release-and-gaps.json) | 哪些可运行、哪些仅论文、哪些是第一方声明？发布完整性、差异矩阵、evaluation 的真实含义、风险和本地副本说明 | 官方 README、tests、configs、scripts、LICENSE、`realityview/evaluate.py` |
| [our-improvement-plan.md](our-improvement-plan.md) | 我们自己的工程现在应该先做什么？A1–A6 的优先级、动作、依赖、门槛和本轮不做项 | 上述笔记 + 自研 `rvr/`、`docs/atlas/`、`benchmarks/` |
| [v15-route-analysis.md](v15-route-analysis.md) | 当前自研画质/速度/折中最佳分别是谁？后几版为什么偏离 V15？若沿 V15 做该训练什么、pipeline 怎么改？ | 实际审片 V15–V22 成片/关键帧、`benchmarks/v21.json`、`timeline.json`、官方训练/推理笔记 |

## 精读时最重要的边界

1. **论文训练 ≠ 已发布训练代码**：Stage 1 joint guidance (Eq.3)、Stage 2 PSR (Eq.9)、Stage 3 geometry-anchored rollout DMD (Eq.10) 是论文方法与结果；官方 `1179cbd` 的 README 明确训练代码/数据构建器后续发布；全包没有 optimizer/backward/teacher/auxiliary denoiser。
2. **推理里的 `dmd` ≠ 训练 DMD**：`flow_match.py` 的 `dmd` 只是一种推理采样公式（clean 估计 + 重加噪声）；14B 用 dmd、1.3B 用 euler 是推理配置，不表示训练代码存在。
3. **官方 RealityView 预览 ≠ 完整论文条件**：`driverender/dataset.py` 对 RealityView 类型把 `history_video=None`，所以 `rollout.generate` 没有参考图 R 流；README 自述其权重/结果为 early preview、未在 RealityView 上大规模训练。
4. **官方 Eq.2 实现存在，但 streaming 预览默认关闭**：离线 `realityview.prepare/render` 有 coverage-aware 跨帧补洞与 GMOS-S/LiDAR/exposure/车模型；`streaming/__main__.py:L71` 强制 `coverage_warping=False`，流式 worker 只做逐时间戳独立投影，且不执行 GMOS 动态掩码（仅可见车体为运动）。两条官方路径不是同一条件。
5. **本地路径大小写合并不是上游 bug**：Windows 把外层 tracked `driverender/` 与嵌套 clone `DriveRender/` 合并落盘；已做 SHA-256 逐文件确认副本一致。引用以 `driverender/<mod>:line` 的 canonical 包路径与 `realityview/<file>:line` 为准。
6. **数字口径**：论文 Table 2 是 H20/121 帧/排除 VAE；我们 RTX 3060 的 320×192 37 帧三轮中位数是另一个口径。我们过去的“官方适配”还是自研 SDPA 手动加载路径，未必等价官方默认运行时优化。

## 配套入口

- [改进计划](our-improvement-plan.md) · [自研版本通史](../../reports/12-atlas.html) · [V22 阴性实验](../atlas/V22-experiment.md) · [当前 TODO](../../TODO.md)
- [动态 SVG 说明](../../reports/paper_code/svg/README.md) · [报告生成器](../../reports/src/paper_code_build.py) · [浏览器 QA](../../reports/src/paper_code_qa.py)

## 交付校验（2026-12-20）

- 论文与官方源码阅读笔记：`paper-facts.json` 含 10 个公式、10 个论文表对象、19 个 ambiguity；几何笔记 47 模块/167 关键函数；生成器笔记 18 项 discrepancy；发布审计 18 项 inventory/21 条 claims/16 条 discrepancy matrix。全部 JSON 由 `json.load` 验证，关键行号由研究员程序核对/人工读行。
- 报告：`reports/13-paper-code.html` 本地 `file://` 直接可开；Playwright + Chrome QA：15/15 动态图成功加载，15/15 有运行中的 CSS/SMIL 动画；390px 页面无横向溢出、无 console/page error；桌面/移动截图在 `output/paper_code_qa/`。
- 图形：`python reports/src/paper_code_diagrams.py --check` → `files=15 total_bytes=452,463 problems=0`，共 1,521 个 `<text>` 文本节点、40 个 SMIL 动画元素；全部自包含、无外链、支持 reduced-motion。
- 回归：`python -m unittest discover -v`（echoavatar 环境）→ `Ran 167 tests ... OK (skipped=5)`；包含本次新增的 `tests/test_paper_code.py`。
- 全程没有调用 GPT、OpenAI API 或 Codex CLI；官方参考源码未修改，`git diff --stat` 空；未执行 GPU 权重下载或重训。
