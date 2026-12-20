# 官方、V15 和 V18 的全链路复核

[59 项逐站对照与权重表](../reports/09-base.html#flowaudit) · [V21 三方对照](../reports/09-base.html#v21) · [官方 86 个 Python 文件索引](../reports/11-official.html)

本机影像版分别在 `output/audit/index.html` 和 `output/base15/study.html`。第一份带三列对照、早期 V15 六格视频、原相机与掩码、五片噪声轮换试验。所有新录制内容均为离线回放。公开版只包含技术说明、源码链接和汇总数据。

## 版本与判断

- 官方 main 快进到 [1179cbd](https://github.com/XUjiayi777/DriveRender/commit/1179cbdd0229e3dc89946d66f1fa25508086a627)，相对 5606c4d 仅 README 删除四行。引用指向版本内的 driverender 和 realityview。项目推理路径固定在 [fd0d4a2](https://github.com/tutan123/realityviewrender/tree/fd0d4a2)。
- 跟车画质基准用两步官方组件与 V15 加参考。三条已见路线中，V18 的画面边缘更破碎，品川的旁车出现明显缺失。前摄有实拍，第三人称跟车没有实拍真值。能核对车辆是否存在，不能还原所有被遮挡的细节。
- 首先对照投影前的侧面相机与投影后可见性。其次拆开历史槽、相机射线、噪声轮换、VAE 与去噪步数。保持当前默认模型和用户文件不变，未重训、未替换生产推理路径。
- 本次三列中的左列与中列分别复用 V15 的 stream 和 stream_refs 数组。均为 320×192，两步、固定提示、完整 Wan、作者组件和小尺寸入口。中列额外编码首尾源图。它们不是两种独立训练的模型，也不是原生 832×480 的实时重建速度对比。
- 右列 V18 使用 V16 的 endpoint 读出适配器，加双解码和投影融合。新跑 3×37 个时刻，按直播的当前帧对齐方式取 13 个观测，逐帧请求，不丢帧。只输入当前和历史。每个时刻推进一次噪声切片和解码器状态，与旧片每四次观测生成一张、真实直播覆盖等待请求的节奏都有差异。

## 两个可复核的现象

1. [品川固定观察区](../benchmarks/audit-projection.json)覆盖小图的 x ∈ [210,320)、y ∈ [120,192)，即原投影的 [546,832) × [300,480)。同一位置不跟随车辆移动。第 21 帧右前和右后均能看到车辆，投到框内且通过深度有效检查的点中心只有 70 个，过滤后 51 个。缩图后有效像素为 10/7920。点中心计数不等于遮挡后可见像素数，也不能当作独立车辆分割真值。
2. [时序和参数清单](../benchmarks/audit.json)比较官方、V15、V18、噪声起点提前两片、固定第一片。比较未压缩 RGB 的二阶差分，以及台场两下角色差像素占比。阈值与位置是看到异常后选的。提前噪声起点时，彩块峰值也提前。固定噪声降低波动却可能留下静止的彩斑。保留诊断脚本，未将其作为修复合入默认配置。

## 复现

沿用 [V19 环境](versions/V19.md)、V15 六路场景、原始 Japan 样本与 Pi3X 缓存。设置 DR_OFFICIAL 指向官方 checkout，使用与报告相同的 1.3b_2step 和 V16 endpoint。命令覆盖同名诊断产物，视频和原始相机图像仅写入 output。三轮单卡串行。

```powershell
python run.py audit_replay
python run.py audit_replay --noise shift
python run.py audit_replay --noise fixed
python run.py audit_stats
python run.py audit_projection
python run.py film_audit
python reports/src/base_study.py --official $env:DR_OFFICIAL --private
python -m unittest tests.test_chain_audit -v
```

只生成公开数据版时，复用仓库里的 benchmarks，省略前六步与 --private。需要完整的官方源码以解析源文件行号。由 reports/src/audit_flow.txt 维护参数矩阵，改动模型或数据后需要一并复核解释和来源。
