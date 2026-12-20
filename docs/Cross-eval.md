# V9 和 V10 的跨数据集回放

[逐段结果](../benchmarks/cross-v9-v10.json) · [训练和打包](versions/V9-V10.md) · [下一轮](../TODO.md)

冻结 V9 适配器和 V10 独立模型，使用同一两步底模做参照。八段跟车测试，每段 37 帧。日本的同三段再做一次普通前摄留出测试。所有表格单独按数据源统计。

## 生成速度和跟车画质

RTX 3060 12 GB，320 × 192，每个片段按各自的场景号设置随机种子。速度按总帧数除以渲染秒数，包含编解码、DiT 和写入，不含加载、六路预处理、激光雷达、叠车及显示。每个数据集各版本使用单独的常驻会话，包含第一段的预热，短片速度有波动。

| 数据 | V9 FPS | V10 FPS | V9 / V10 像素差 ↓ | V9 / V10 LPIPS ↓ | V9 / V10 跨窗差 ↓ |
|---|---:|---:|---|---|---|
| 东京 3 段 | 8.05 | 22.47 | 15.19 / 17.16 | 0.1496 / 0.1990 | 17.38 / 19.82 |
| nuScenes mini 追加 4 段 | 8.32 | 21.87 | 13.41 / 15.19 | 0.1484 / 0.1883 | 15.88 / 17.95 |
| 51WORLD 仿真 1 段 | 8.08 | 19.94 | 12.74 / 14.40 | 0.1145 / 0.1481 | 16.66 / 19.01 |

跟车测试参照两步模型，反映蒸馏保真度。使用 MP4 编码前的 RGB 计算像素绝对差（0–255）、LPIPS-Squeeze 和相邻帧变化误差。跨窗只统计每段第 17 帧到第 18 帧的一次过渡。旧报告对解码后的视频评分，数值不要混合。没有真实车外机位，无法据此测绝对漂移。

东京的 V9 更能保留车道线、树木边界和路面标记。右侧车辆和遮挡处的形状仍可能出错。V10 速度约为 V9 的 2.79 倍，转弯斑马线与夜间树木细节更容易模糊。东京跟车首批生成分别约 2.22 和 0.88 秒，还得先等 17 帧输入。10 Hz 输入首帧需要等 1.6 秒才能集齐首窗。

## 独立相机能检验什么

从 [Turing Motors 日本样本](https://huggingface.co/datasets/turing-motors/Japan-Open-Driving-Dataset-Sample) 的七个摄像头中选择六个做输入。跟车任务不用前广角。留出实验用广角替换普通前摄，把目标设为普通前摄的位姿与内参，普通前摄 RGB 只供评分。三段共 111 帧，两台前摄相距约 7–16 厘米，实际投影主要由前向三路贡献。

| 相对普通前摄实拍 | 像素差 ↓ | LPIPS ↓ | 帧差误差 ↓ |
|---|---:|---:|---:|
| 广角按内参、相对旋转直接对齐 | 14.26 | 0.2129 | 11.31 |
| 两步模型 | 22.29 | 0.2351 | 18.45 |
| V9 | 22.03 | 0.2263 | 18.27 |
| V10 | 23.81 | 0.2546 | 18.21 |
| 75% 对齐广角与 25% V9 | 14.61 | 0.2098 | 11.48 |
| 75% 对齐广角与 25% V10 | 15.16 | 0.2170 | 11.51 |

简单对齐能保留实拍细节，但忽略平移和遮挡。固定比例混合在部分指标上反而不及直接对齐。小基线的优势不能外推到车后 10 米。下一步用深度一致性、遮挡和跨帧重投影误差识别可信区域，优先保护车道线、车灯及车身边缘。独立验证再调整融合权重。

实时延迟方面，优先训练仅依赖过去帧的 1 或 3 个潜帧窗口，去掉末帧参考。东京 V10 的 DiT 占渲染时间约 81%，再验证历史特征复用和局部计算。遮挡区必须允许刷新。需要测采集到显示的 p50、p95 以及连续变道、夜间和急弯回放。

## 输入和复现

- 日本样本版本 `2c08f9d7592458d59502ef314fcf6fd986466631`。场景 1341、15367、2144 按时间从下标 84、127、163 各取 37 组。每组 7 张图和 1 个压缩 PCD，最大时差 37.573 ms。选择依据是移动距离和朝向变化。仅用 `v2.X-train` 的 JSON 标注及 `samples` 下对应文件，无需额外的 pickle、地图或整库。按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 处理。
- [nuScenes mini](https://huggingface.co/datasets/Kevinwjw/Uniscene_mini_dataset/tree/main) 的验证场景 0103、0916。按各传感器时间，在原 117 帧的前后分别再取 37 组。没有重复传感器帧，仍来自原来的两段日志。遵守 [nuScenes 使用条件](https://www.nuscenes.org/data-format)。
- [51WORLD DataOne](https://huggingface.co/datasets/51WORLD/DataOne-synthetic-nuscenes-v1.1-sample) 的 `synthetic-driving-nuscenes-sample01.zip`，仅使用 018 场景的 37 组和元数据。CC BY 4.0。为合成样本，不代表新的 nuScenes 实车路线。
- 在 Windows 上使用原训练环境，另需 torchvision 和 lpips。各数据集分开运行以包含各自的首次预热。输出目录包含未经压缩的逐帧数组，建议置于 Git 忽略目录。本次训练权重、媒体和个人数据未放进仓库。

```powershell
$dir = "tmp/cross/scenes"
python run.py cross_scenes --japan tmp/cross/japan --mini tmp/v9/mini --synthetic tmp/cross/synthetic --out $dir
$opts = @("--data",$dir,"--v9","output/v10/v9.safetensors","--compact","output/v10/DriveRender-v10.safetensors","--tiny-root","output/v10/runtime/taehv","--lpips")
python run.py cross_eval @opts --scenes jp15367 jp2144 jp1341 jp15367-front jp2144-front jp1341-front --out output/cross/japan
python run.py cross_eval @opts --scenes nu0103-start nu0103-end nu0916-start nu0916-end --out output/cross/mini
python run.py cross_eval @opts --scenes sim018 --out output/cross/sim
```
