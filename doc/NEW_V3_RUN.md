# New V3 · Japan 六路复现

[按时间查看实测与失败记录](NEW_V3_LOG.md) · [版本规划](../NEW_V2-V6.md) · [官方环境](../CLOUD_PREPROCESS.md)

本页所有命令在 `Vnew` 工作树根目录运行。新入口 [japan_v3](../japan_v3/) 调用作者的 nuScenes 导出方法、RealityView 几何链路和 DriveRender 1.3B 两步生成。Japan 使用独立元数据适配器及压缩 PCD 读取器，保留原始约 10 Hz 时间轴。PCD 解码沿用旧工程的 `rvr/data/pcd_xyz.py`，运行无需导入旧工程。未改作者模型或训练权重。

## V3.0 · 输入和运行

需要本地 Japan `v2.X-train/*.json`、`samples/`，六路相机与 `LIDAR_TOP`，留出实验还要前广角。需要 FFmpeg、PyTorch、nuScenes 导出依赖、Pi3、GMOS-S 及其依赖、Pi3X、Wan VAE、UMT5 或有效的固定提示缓存和 sedan GLB。以下是这台机器的路径，其他机器替换路径及 Python 环境。分割和深度仅在各自进程导入外部模型。

```powershell
$py = 'F:/anaconda/envs/echoavatar/python.exe'
$l = '../DriveRender-NewV1/.local'
$d = '../DriveRender/tmp/cross/japan'
$env:PYTHONPATH = "$PWD;$PWD/$l;$PWD/$l/Pi3_compat;$PWD/$l/gmos_missing;$PWD/$l/nusc_deps"
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '4'
$common = @('--data',$d,'--gmos-repo',"$l/gmos",'--gmos-weights',"$l/gmos_weights",
  '--pi3x',"$l/Pi3X",'--vehicle',"$l/vehicle/sedan.glb",
  '--checkpoint','../DriveRender/1.3b_2step.safetensors',
  '--wan-dir','../DriveRender/tmp/wan15_official','--cache','../DriveRender-NewV1/.cache/driverender')
& $py -s -m japan_v3 --data $d --inventory
& $py -s -m unittest discover -s tests -p test_japan_v3.py
```

按 `convert → motion → depth → project → generate → score` 执行。`--start` 从 0 起算，`--frames` 至少 17，视频和诊断帧号从 1 开始。每个阶段单独启动进程，成功后写入同名 JSON。首次可加 `--through convert` 核对相机顺序与时间戳，移除该选项重复命令即可接着跑。参数变化需换新的 `--out`。同路径覆盖原始数据、权重或更换代码后也请换目录，当前续跑按参数和完成标记判断，不能检测原地替换。`experiment.json` 记录首次调用时的 Git HEAD，未提交的文件需要另存。

## V3.1 · 动态分割与旁车

```powershell
$taxi = @('--scene','3525','--start','80','--frames','17')
& $py -s -m japan_v3 @common @taxi --context clip --out output/repeat/taxi_clip
& $py -s -m japan_v3 @common @taxi --context extend --out output/repeat/taxi
& $py -s -m japan_v3.compare --runs output/repeat/taxi_clip output/repeat/taxi --labels 'A / clip' 'B / extend' --out output/repeat/edge
& $py -s -m japan_v3.context_probe --run output/repeat/taxi --frames 9 16 17 --out output/repeat/probe
& $py -s -m japan_v3.inspect_frame --run output/repeat/taxi --frame 9 --roi 548 258 665 414 --out output/repeat/diag
```

如需排除 Pi3X 重算时的浮点差异，可把 `extend` 的 GMOS-S 与 `clip` 的原始深度组合。下面的目录必须是同一场景、帧段、目标机位和导出文件。先确认所有前置命令已成功。

```powershell
& $py -s -m japan_v3 @common @taxi --out output/repeat/matched --through convert
& $py -s -m japan_v3.reuse --from-run output/repeat/taxi --depth-from output/repeat/taxi_clip --to-run output/repeat/matched
& $py -s -m japan_v3 @common @taxi --out output/repeat/matched
```

- `clip` 在片段边缘重复首尾图像。默认 `extend` 最多往片外各多读两个连续时刻，仅分割使用，导出长度不变。`past` 在窗口内重复当前帧代替未来两帧。后者仅约束 GMOS-S，Pi3X 多帧窗口和生成窗口仍有未来观测。
- `motion-windows.json` 是相对于 `processed/<scene>/source.json` 内 `sources` 的索引。`fractions.json` 是逐相机前景占比，不能当作车辆召回率。
- 诊断图逐路显示橙色分割、深度及单路投影。下方比较当前时刻六路合成、实际投影和生成。单路诊断未做曝光与路面颜色修正。矩形按 832 × 480 左闭右开坐标统计，单路覆盖可重叠，不能相加。新增覆盖包括历史和可见自车。

## V3.2 · 分离历史与雷达的作用

```powershell
$odaiba = @('--scene','15367','--start','127','--frames','37','--context','clip')
& $py -s -m japan_v3 @common @odaiba --out output/repeat/base
foreach ($case in 'h0','no_lidar') {
    $extra = @('--history','0')
    if ($case -eq 'no_lidar') { $extra = @('--no-lidar') }
    $dir = "output/repeat/$case"
    & $py -s -m japan_v3 @common @odaiba @extra --out $dir --through convert
    if ($LASTEXITCODE -ne 0) { throw 'Conversion failed' }
    & $py -s -m japan_v3.reuse --from-run output/repeat/base --to-run $dir
    if ($LASTEXITCODE -ne 0) { throw 'Input mismatch' }
    & $py -s -m japan_v3 @common @odaiba @extra --out $dir
    if ($LASTEXITCODE -ne 0) { throw 'Ablation failed' }
}
& $py -s -m japan_v3.compare --runs output/repeat/base output/repeat/h0 output/repeat/no_lidar --labels 'A / base' 'B / no history' 'C / no LiDAR' --out output/repeat/ab
```

`reuse` 针对同一输入冻结 GMOS-S 与未做 LiDAR 校正的深度。它检查源标识、时间、上下文和导出文件 SHA-256，复制中间结果并标记来源。仅对刚完成转换的新目录执行。`--no-lidar` 关闭几何校正，仍检查原始数据中有同步雷达。`--history 0` 保持当前帧，只关历史补洞。默认深度 `--window 4 --overlap 2 --head-batch 4`，输出头分批不缩短注意力上下文。官方 nuScenes 24/12 单独在大显存机器复测。

### 局部补洞保护实验

本轮在旧的 `clip` 分割和深度上单独打开 `--guard-px 24`。每帧先找出当前可见动态像素，仅撤回与这些像素距离不超过 24 个输出像素的历史填充。当前投影点不受影响，自车随后正常合成。默认值 0 沿用作者逻辑。固定像素半径并未随距离、物体大小变化，只用来排查遮挡。

```powershell
$guard = @('--context','clip','--guard-px','24','--out','output/repeat/guard')
& $py -s -m japan_v3 @common @taxi @guard --through convert
& $py -s -m japan_v3.reuse --from-run output/repeat/taxi_clip --to-run output/repeat/guard
& $py -s -m japan_v3 @common @taxi @guard
& $py -s -m japan_v3.compare --runs output/repeat/taxi_clip output/repeat/guard --labels 'A / clip' 'C / guard 24' --out output/repeat/occlusion
```

比较输出头每批 4 和 12 张时使用同一个窗口。每次先预热再计时，顺序为 4、12、12、4。只测 Pi3X 前向和结果转换，图像与模型已加载。执行完上面的固定深度与保护实验后可生成三栏视频。

```powershell
& $py -s -m japan_v3.head_probe --run output/repeat/taxi --larger 12 --out output/repeat/heads.json
& $py -s -m japan_v3.compare --runs output/repeat/taxi_clip output/repeat/matched output/repeat/guard --labels 'A / clip' 'B / extend' 'C / guard 24' --out output/repeat/controlled
```

## V3.3 · 留出相机和串行流式测试

```powershell
& $py -s -m japan_v3 @common --scene 18277 --start 82 --frames 17 --view front --out output/repeat/night
& $py -s -m japan_v3.stream --run output/repeat/taxi --out output/repeat/stream
& $py -s -m japan_v3.timings output/repeat/taxi output/repeat/night output/repeat/stream
```

留出实验用 `CAM_FRONT_WIDE` 替换六路中的 `CAM_FRONT`，只以被留出相机的标定与位姿指定目标，关闭虚拟车身。真值 RGB 单独保存到 `reference/`，评分读取无损帧。`metrics.json` 中的 MAE 为逐帧 RGB 绝对误差均值再按帧等权平均，范围 0–1。`seen_mae` 和 `holes_mae` 按有效投影及空洞分开算。前摄重建与俯后跟车的视角、可见范围相差很大，不可互相代替。保留官方黑车提示以固定生成配置，也需注意与前摄真实画面可能冲突。

流式测试在新目录先按官方独立六路单时刻路径计算投影，禁用图捕获，不跑 GMOS-S 和历史补洞，再释放 Pi3X，启动另一个进程从窗口缓存生成。`timings.json` 记录两个进程的墙钟及合计，`run.json` 从生成器开始计时，记录首帧、每帧交付和吞吐。该配置用于在 12 GB 上分离耗时，没有测双模型并发。17 帧只覆盖单个生成窗口，帧可能成批交付。MP4 编码播放速率固定 10 FPS。

## 排错

Windows 上出现 `0xc0000005` 且调用栈指向 `safetensors.torch.load_file` 时，当前 Pi3X 入口通过 safetensors 的 NumPy 接口逐张量读取，并检查键、形状和类型。GMOS-S 用单进程加载、batch 1、特征移至 CPU；Windows 缺少 FlashAttention 时优先检查高效 SDPA，可对无掩码非因果注意力仅分块 query。不要同时启动多个 GPU 实验。阶段失败先看 `<阶段>.log`，重试前保留需要的日志。
