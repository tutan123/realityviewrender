# Reality View · V8 交接

**[先看 V8 结果与运行命令](V8.md)** · [对比视频](examples/v8-compare.mp4)。旁车实验与侧摄修正已拆分，第一轮一步输出层训练已完成。下一轮优先验证独立路线、减小两侧闪动，再比较末几层 LoRA 与当前输出层方案。下方保留 V7 复现步骤。

V7 专门试验旁车从前摄进入 B 柱视野时的连续性。默认仍走原有两步推理，`--handoff` 只用于公开六路离线实验。

[看 5.7 秒同帧对比](examples/v7-handoff.mp4) · [打开评测表](benchmarks/v7.html) · [原始指标](benchmarks/v7.json) · [标定报告](benchmarks/v7-calibration.json) · [训练与加速详解](one_step.md)

## V7 做了什么

- [x] 锁定前摄、内参、轨迹、目标运镜和随机种子。四路对照由同一公开片段关闭两路 B 柱得到，便于单独评估这两路的作用。
- [x] 沿用前摄和 B 柱的跨镜头 ID。根据完整车尾估计宽度、深度和相对速度，用近似车身平面约束侧摄，重投影历史车尾，保护其他车辆和近处遮挡。只处理有当前观测、接近平行的超车。离线关联会用到后续帧。
- [x] 统一评测静态区域光流补偿误差、相邻帧 LPIPS、窗口边界、黄线和检测框。按需传入独立位姿和采集、显示时间戳。这次缺少这两类真值，未测绝对位姿误差或端到端延迟。
- [x] 固定安装位置和主点，利用路面静态特征与车速约束轨迹，分别拟合前摄和两路 B 柱的焦距、偏航、有效俯仰。335 帧中前 222 帧拟合，其余验证。前摄重投影中位误差从 15.99 降到 2.61 px，三路都碰到参数边界，全部拒绝，未写回。

### 结果和限制

公开 [Tesla FSD Drive](https://huggingface.co/datasets/cfahlgren1/tesla-fsd-drive-5min) 的 clip_02，640×368，57 帧，Wan VAE，两步，种子 42。未检出和多检出只统计 3.7–5.6 秒内右侧单车区域。视频经裁切、投影和生成，[来源与许可](examples/README.md#来源与处理)。

| 输入 | 投影覆盖率 | 未检出 / 20 | 多检出 / 20 | 静态误差 ↓ | 相邻 LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四路对照 | 73.31% | 17 | 0 | 4.839 | 0.09485 |
| 六路基线 | 83.97% | 8 | 1 | 4.738 | 0.08381 |
| 六路 V7 | 84.00% | 0 | 6 | 4.709 | 0.08442 |

看 **4.3 秒** 的车尾和 **5.4 秒后** 的车侧。V7 的车尾更连续，接近并排时仍有拉伸和重影。6 帧多检出中有 3 帧的框高度重叠。检测数不能直接当作真实车辆数。静态误差取三组共同区域的帧间绝对差中位数，范围 0–255。相邻 LPIPS 含真实运动。单段结果无法证明整体漂移改善。

RTX 3060 上 V7 生成 57 帧用时 45.02 秒，**1.27 FPS**，首批 17 帧等待 14.76 秒，峰值 6354 MiB。计时从场景准备和模型加载完成后开始。10 FPS 是回放速度。V6 加速实验在 640×368、448×256、320×192 分别达到 2.43、6.35、12.37 FPS，须同时复核画质。

## 后续 TODO，按建议顺序

- [ ] **P0 · 验证泛化。** 另选 30–60 秒直行、转弯、并线、夜雨片段，人工标注交接和遮挡。分开统计真实消失、重复、ID 切换、车道漂移和左右上角闪烁。多检出和重影改善后再考虑默认启用。
- [ ] **P0 · 几何。** 做多片段、多相机联合束调整，加入畸变、时间偏移、坡度和真实安装约束。对比棋盘格或独立里程计。扩展到侧后摄及多目标三维框，按可见面更新纹理，检查刹车灯等动态细节。四路缺视角时单独评估。
- [ ] **P1 · 实时基线。** 回放模拟在线输入，去掉未来帧依赖。限长队列，优先最新帧，异步解码、几何和生成。记录各阶段耗时、首帧、采集到显示 P50/P95、丢帧和显存。目标为持续生成 24 FPS、P95 低于 100 ms，插帧单独计数。
- [ ] **后续 · 推理成本。** 测 30 层逐层跳过和特征冗余，分区域压缩历史与静态 token，保留车道、动态边缘和新增视野。拆出独立条件编码器后再缓存 K/V，跨噪声步直接复用有风险。验证轻量 VAE 和量化，CUDA 内核优化后置。
- [ ] **后续 · 扩大一步后训练。** 冻结两步教师，以现有权重初始化学生，用相同噪声、相机、历史、投影和掩码回归两步终点。先过拟合几十窗，再按路线隔离 1,000–5,000 个授权窗口。不要直接跳过第二步。对比渐进蒸馏、MeanFlow/iMF、AnyFlow2。具备连续噪声教师和配对真值后再评估 DMD2。用 Self Forcing 或 Causal-rCM 训练短窗和自生成历史。
- [ ] **V10 · 小型因果模型。** 当前标称 1.3B 的生成权重实数约 1.49B。试验历史编码 0.65B、去噪 0.40B、相机条件 0.10B、视频 VAE 0.05B，合计约 1.20B。深度和分割另计。以同画质下的实测延迟决定取舍。

## 在新机器复现

按 [快速开始](README.md#快速开始) 准备推理环境和权重，再按 [V4 长片复测](README.md#v4-长片复测) 做到 `da3_features.py`。保留起点 139 秒、317 帧输出、18 帧预热。仓库不含原片、权重和中间缓存。以下为 PowerShell，按需替换路径。

```powershell
python -m pip install torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install scipy numba lpips==0.1.4
python -m unittest test_v7 -v
$base = "tmp/tesla/long"
$models = "tmp/tesla/v3"
$work = "$base/v3/public"
$opts = @("public","--root","$base/v3","--depth","da3","--align","--v4","--rolling","--complementary")
$ref = "da3_aligned_v4_rolling_both"
python road_view.py @opts
python motion_calibration.py "$work/$ref"
$opts += @("--edge-history","--lock-to",$ref,"--frames","57")
python road_view.py @opts
python road_view.py @opts --no-pillars
python road_view.py @opts --handoff
$a = "$work/${ref}_v5_locked_57"
$b = "${a}_four"
$c = "${a}_handoff"
python stream_render.py "$a/scene.npz" "$b/scene.npz" "$c/scene.npz" --steps 2 --seed 42 --profile
python eval_drive.py $a $b $c --lpips --yellow --models $models --roi 37 57 357 135 525 278 --out tmp/v7/compare
```

首次 LPIPS 会下载 SqueezeNet。打开 `tmp/v7/compare.html`，同名 JSON 保留样本数和逐帧检测数。换片时重新选单车区域，`--roi` 依次为起止帧、左上和右下坐标，帧号从 0 开始且不含结束帧。无对应黄线时去掉 `--yellow`。标定结果在参考目录的 `calibration.json`。训练对导出见 [一步实验](one_step.md#导出一期训练样本)。
