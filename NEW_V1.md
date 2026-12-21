# DriveRender · New V1

从 [作者代码 1179cbd](https://github.com/XUjiayi777/DriveRender/commit/1179cbdd0229e3dc89946d66f1fa25508086a627) 创建独立分支。运行只需要官方仓库、原版模型与依赖。保留作者的 [README](README.md) 和许可证，不加载旧项目的推理模块、适配器或训练权重。

## 先看结果

RTX 3060 12 GB，官方 PandaSet 001 前 37 帧，832 × 480，Windows，BF16 和 SDPA。两组交替测两轮。

| 方案 | 首帧交付 | 总耗时 | 吞吐 FPS | PyTorch 显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| 官方同配置 | 25.83 秒 | 52.83 秒 | 0.700 | 7495 MiB |
| New V1 | 21.66 秒 | 52.66 秒 | 0.703 | 7465 MiB |

首帧提前 4.16 秒，降幅 16.1%。原始 RGB 逐帧相同。总耗时的差距只有约 0.17 秒，尚不能说明有稳定的吞吐提升。第 21 帧左上建筑、横向车辆和远处车辆仍有拉伸与重影。

[配对计时与每帧交付时间](measurements/pandaset001.json) · [官方原始源码重放](measurements/pristine.json)

迁移到已有官方仓库可在 1179cbd 上新建分支，用 `git am 路径/New-V1.patch` 应用补丁，或用 `git fetch 路径/New-V1.bundle new-v1:new-v1` 导入后切换分支。只选一种。

时间范围从调用生成到 CPU 写入接口收齐原始帧，包含投影图读取、点云 VAE 编码、去噪和 VAE 解码。单独排除了输入的几何重建、模型加载、写文件及浏览器显示。每组只跑两次，帧率取 37 除以总耗时中位数。预热不计入。MP4 按 10 FPS 播放。

首帧交付意味着上层应用此时可以访问第一张 RGB。每个窗口依然先完成去噪，首窗需要 17 帧输入。在 10 Hz 采集下，第一张到第十七张之间还要 1.6 秒。这个版本没有提供逐帧实时扩散。

## 原理与取舍

| 环节 | 作者实现 | New V1 |
| --- | --- | --- |
| 几何与机位 | 官方准备好的 PandaSet 001 投影、深度可见性掩码、运动掩码与相机 | 完全复用，无额外修补 |
| 生成 | 1.3B 两步检查点，Euler，初始噪声与历史噪声同一次抽样 | 一致。seed 0，首窗 17 帧、续窗 20 帧，继承末三格潜变量 |
| 参考条件 | RealityView 固定黑车提示，不另加前摄源图 | 一致，不增加源图，也不插入旧学生输出层 |
| 冷启动 | 官方固定提示缓存未命中时，T5 与视频网络同时加载到 GPU | 先单独逐层执行官方 T5，再用官方缓存与加载器，复用同一条提示 |
| Wan 解码 | 完整处理一窗，拼接输出再写入 | 保持整窗的后量化卷积。首帧一出就交付，后续每组最多 4 帧。末尾按有效长度裁剪 |
| 代价 | 一窗一次回传，第一张随整窗输出 | 分次回传更频繁，可能增加同步开销。适用于关心第一张画面到达时间的应用 |

本机首次生成固定提示缓存耗时 233.56 秒，PyTorch 峰值已分配显存 620.2 MiB，仅测文本阶段。缓存命中时跳过 T5。使用同一缓存比较两种交付方式，此实验没有单独测量全量 T5 和视频模型同时驻留的速度。小型官方 T5 的直接与分层前向有单独的一致性测试。

## 复现

用官方环境安装依赖，并确保 FFmpeg、Git 可用。Windows 实测使用 torch 2.8.0+cu128。官方 `1.3b_2step.safetensors` 放到 `checkpoints/`，原版 `Wan2.1_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth`、`google/umt5-xxl/` 放在 `checkpoints/Wan2.1/`。也可以设置 `DR_CKPT` 与 `WAN_DIR` 指向已下载的官方文件。

```powershell
python prepare_v1.py
python new_v1.py --max-frames 37 --output output/demo
python new_v1.py --pairs 2 --max-frames 37 --output output/new-v1
python tests/verify_official.py
python report_v1.py
```

- 普通模式会在首张可用时写 `first.png`。`--official` 切回整窗交付，`--max-frames 0` 读取完整场景。`--input` 接收官方准备的 RealityView 场景目录。普通模式将帧暂存到内存后压片，长片用原 CLI 的流式 writer。
- 配对模式不写预览图。预热一轮，之后顺序为 New V1、官方、官方、New V1。比较每个原始 RGB 值，任何一处差异都会中止。默认关闭点云潜变量缓存，避免同一场景重跑跳过编码。
- `tests/verify_official.py` 从 Git 单独导出未修改的官方源码，用同一个提示缓存独立重放并核对 RGB 摘要。需要本地 Git 历史包含 1179cbd。换场景时传入同一 `--input`。
- `output/new-v1/index.html` 内嵌两段视频、交付时间曲线和逐轮结果。原始计时存在 `results.json`。用 `python -m unittest discover -s tests -v` 运行测试。

### 开发机上保留作者加速选项

```powershell
python -m realityview.inference --input-dir realityview/examples/pandaset/001 --model 1.3b --steps 2 --max-frames 37 --early-frames
```

作者的标准入口多了一个可选的 `--early-frames`。去掉该参数就是原来的写入行为。开发机若已装匹配的 Triton，直接保留作者的默认加速设置。Windows 便携入口 `new_v1.py` 采用 PyTorch SDPA 和 BF16，启用 VAE channels-last，关闭 Triton 融合旋转、torch.compile、DiT 和 VAE 的 CUDA Graph。两组计时设置相同，不能代表开发机默认加速配置的性能。

## 旧版经验怎么用

旧 V15 包含原生对齐、缩小尺寸、额外源图和更换几何等多种配置。它的原生路径曾在官方 PandaSet 001 的 29 帧样例通过一致性检查。V21 常用 320 × 192 一步输出层拟合，像素数仅为 832 × 480 的 15.4%。细节差异不能一概归因于旧代码累积。

后续每项改动单独开关。先锁定同一场景、相机矩阵、掩码、seed、权重和分辨率，再对比与官方、上一版的画质和速度。优先复查右侧车辆、树木与地面在原始投影中的覆盖。源图、动态分割、一步训练分别试验，避免一次改变多个因素。
