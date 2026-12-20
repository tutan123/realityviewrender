# 源码地图

从根目录用 `python run.py --list` 查看模块名。`python run.py v15 --help` 与 `python -m rvr.official.v15 --help` 使用同一份实现。工具模块只提供可导入的函数。没有修改 PYTHONPATH，也不需要复制脚本到根目录。

| 目录 | 负责内容 | 推荐先看 |
| --- | --- | --- |
| [data](data/) | 读取行程、标定、深度、雷达和分割缓存 | [六路投影](data/six_project.py) |
| [geometry](geometry/) | 相机轨迹、空间重建与可见性 | [旁车补点](geometry/v20_projection.py) |
| [official](official/) | 作者代码接入与固定提示 | [两步推理](official/v15.py) · [分窗推理](official/v21.py) |
| [core](core/) | 本地 DiT、VAE、窗口和学生加载 | [模型](core/model.py) · [短窗](core/short_window.py) |
| [live](live/) | 实时回放、融合、预览和排队策略 | [最新观测](live/v17_live.py) |
| [training](training/) | 教师采样、学生、DMD 与 PSR | [教师条件](training/psr19.py) · [跟车输出层拟合](training/psr21.py) |
| [experiments](experiments/) | 条件控制、计时、消融和连续回放 | [V18 对照](experiments/v20_ablate.py) · [两窗生成](experiments/rollout21.py) · [三轮计时](experiments/compare21.py) |
| [evaluation](evaluation/) | 前摄评测、目标和跨行程汇总 | [V21 打分](evaluation/v21_score.py) |
| [media](media/) | 从保存的结果制作离线对照视频 | [V21 四格对比](media/film21.py) |

网页生成器和样式在 [reports/src](../reports/src/)。[三份主报告与旧专题](../reports/README.md)集中索引。目录名 `official` 表示接入代码，作者仓库仍由 `DR_OFFICIAL` 单独指向。

旧的 Python 导入路径已变化。例如 `from model import Renderer` 改为 `from rvr.core.model import Renderer`。若需定位旧文件，用 `git ls-files "*文件名.py"`，测试文件统一在 [tests](../tests/)。
