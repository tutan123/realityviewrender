# 六路公开道路样片

本目录含 12 段 H.264 无声 MP4 和 6 张预览图，可逐个下载视频。V3 至 V6 也可在 [architecture.html](../docs/architecture.html#corners) 观看。所有样片按 10 帧/秒播放，模型实际生成速度见[V6 测试记录](../docs/one_step.md)。

| 版本 | 视频 | 时长 | 建议观察 |
| --- | --- | ---: | --- |
| V8 | [几何与一步对比](v8-compare.mp4) | 11.4 秒 | 前半段看路边和近车，后半段比较两步、直接跳步和拟合输出层。见 [实测说明](../docs/versions/V8.md) |
| V7 | [旁车交接](v7-handoff.mp4) | 5.7 秒 | 3.7 秒起比较同段四路、六路、六路加运动补偿。上排为生成结果，下排为投影，见 [V7 说明](../TODO.md) |
| V6 | [640×368 提速对照](v6-speed.mp4) | 5.7 秒 | 右上保留几何，左下减少几何，右下强制一步。4.8 秒看右侧车道 |
| V6 | [320×192 与短窗](v6-window.mp4) | 5.7 秒 | 左上两步，右上直接跳步，左下减少几何，右下缩窗后画面崩坏 |
| V5 | [DA3 跟车视角](v5-da3.mp4) | 5.7 秒 | 前车、车道线和两侧树木 |
| V5 | [上角修复](v5-corners.mp4) | 5.7 秒 | 2.8 秒时上角的树梢和路牌，下排为局部放大 |
| V5 | [深度图](v5-depth.mp4) | 5.7 秒 | 前摄、MoGe 覆盖区和两种投影深度，橙色区由 VDA 补充 |
| V5 | [DA3 与 MoGe-3](v5-models.mp4) | 5.7 秒 | 相同轨迹和随机种子的两种成片 |
| V5 | [MoGe-3 跟车视角](v5-moge.mp4) | 5.7 秒 | 与 DA3 单画面对比 |
| V5.1 | [混合深度对照](v5-hybrid-compare.mp4) | 5.7 秒 | 静态物体边界的局部变化 |
| V4 | [连续尺度对照](v4-rolling.mp4) | 31.7 秒 | 15 个窗口边界和滚动尺度的影响 |
| V3 | [初次尺度校正](v3-scale.mp4) | 5.7 秒 | 路面尺度和车速校正历史的差别 |

## 来源与处理

全部视频和预览图均取材自 cfahlgren1 的 [Tesla FSD Drive 5 min](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min)，数据集标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用 clip_02 的同步时间段。处理包括抽帧、裁切、深度估计、三维投影、模型生成、合成程序化车身、并排标注及 H.264 重新编码。深度对照含裁切后的公开前摄画面。未发布私人车辆录像、原始数据集、车辆遥测或模型权重。

V6 直接展示生成画面，没有叠加程序化自车。轻量编解码使用 [TAEW2.1](https://github.com/madebyollin/taehv)。直接跳步和短窗为负面对照，未训练新权重。

使用的项目包括 [DriveRender](https://huggingface.co/jxugl777/DriveRender)、[Depth Anything 3](https://huggingface.co/depth-anything/DA3-LARGE)、[Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) 和 [Microsoft MoGe-3](https://huggingface.co/microsoft/moge-3-vitl)。各模型和权重有各自的许可条件。样片仅用于展示研究效果，画面会出现漏车、变形和重影。
