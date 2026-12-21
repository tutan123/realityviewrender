# A2 · 统一几何与参考条件：冻结 Q/S 的输入契约

日期：2026-12-20 · 审计脚本：[a2_contract_audit.py](../../rvr/experiments/a2_contract_audit.py) · 结果：[benchmarks/a2_contract.json](../../benchmarks/a2_contract.json)

## 决定（进入训练前）

1. **训练与评估的唯一主几何：V15 完整离线几何口径，320×192 紧凑回放。** 37 帧、Euler 两步、1.3B 2-step、Wan 完整 VAE、黑车固定 prompt、两窗（5 latent/窗）、每窗源前摄首尾参考。它是目前画质锚点，也是已有一致性验证的路线；官方 `streaming` 的单帧简化/无 GMOS 不作为质量教师。官方 `noaccel` 路径在紧凑 V15 上与旧 wrapper **逐字节输出相同**（A1），因此其算子语义就是当前 V15 的控制基线；不把 fused RoPE 输出混入 V15 身份。
2. **Q/S 仍使用同一套预处理数据，不重新写几何。** 首次 Q 微调只在 V15 权重上学习 flow-matching；首次 S 只改变一步蒸馏目标。任何几何变更另开消融，不能同时改训练目标和输入。
3. **来源边界：** V15 `refs` 使用窗首尾，属于离线教师条件（尾帧在窗口未来）；训练的 Q 也是离线画质研究，不叫在线结果。在线/实时分支另做因果参考（源帧 ≤ 当前时刻）。

## 冻结检查（jp1341 follow，37 帧，320×192）

用 V15 原始权重和 `conditions(source('jp1341'))` → `prepared` → `rollout.prepared_window`，对两窗：

| 检查 | 窗口0 (0..17) | 窗口1 (17..37) | 判定 |
| --- | ---: | ---: | --- |
| alpha/motion 打包后的 latent mask 与官方 `pack_masks` | True | True | 完全一致 |
| 独立 `rvr.core.geometry.rays` vs 官方 `get_plucker_embedding`（原始像素全窗） | max abs **0.03125** | max abs **0.06245** | 数值运算顺序小差，实际 adapted/训练使用官方 `camera_tokens` 结果 |
| 独立 RoPE 索引/表 vs 官方 `get_freqs`（3历史+5target+5geom+0/2ref，位置16/20） | max abs **4.96e-7**（对两种 refs） | 同 | 一致至FP32舍入 |

结论：送给 Q/S 的 mask、frames、Plücker 编码、RoPE 排列已按同一官方定义。真实模型的实际目标 camera 路径用的是官方 `camera_tokens`（见 `rvr/official/japan_official.adapted`）；上表独立实现差只在检验用的旧实现，不在训练输入中。

## 参考条件专项：V15 `front_refs` 是否与官方 `encode_references` 同义？

**是，在有同一相机扩展时完全同义；但有两个重要区别。**

1. **锚点约定（最终正确，曾重点排查）**：`from_scene` 先把目标轨迹除以原始目标首帧 `raw_target_c2w[0]`，所以 `d['pose'][0]` 是单位矩阵。`src['target_c2w'][0]` 保留原始目标首帧（对 follow 是追车虚拟机位中心 [-7.6,0,6.1]，不是反射参考自己的位姿）。V15 `front_refs` 用 `inv(src['target_c2w'][0]) @ src['c2w'][idx]`，与官方 `load_sample` 的 `inv(raw_target[0]) @ raw_source` 同一个锚。审计：`raw_target_c2w[0] == src['target_c2w'][0]`为 True；anchored target pose0 与单位矩阵误差1.78e-15。**不要用已经归一化的 `d['pose'][0]=I` 再乘原始 `src.c2w`**，那会混两个坐标系（差最大约40个平移单位）。
2. **内参必须用源的，不是 target 的**：审计两窗源前摄内参 `(fx,fy,cx,cy)=(283.17,263.07,160,96)`，target 追车虚拟相机 `(187.69,195.20,160,96)` 明显不同。官方 `encode_references` 的快捷实现固定取 `sample['target_intrinsics'][indices] + source_cam_c2w`，因它服务的 Waymo 移位源是**同相机**；把 B 柱/其他前摄接进来必须把该源相机自己的 K 送进 `camera_tokens`，不能照抄 target_intrinsics。V15 `front_refs` 已经用了源 K，这是正确的跨相机扩展。
3. **等价验证**：把源 K 和锚定后的源 pose 按官方样本字段喂给官方 `encode_references`，比较 V15 `front_refs`：

| 窗口 | 参考帧索引 | 参考 latent 形状 | latent max abs | rays max abs |
| --- | --- | --- | ---: | ---: |
| 0 | [0,16] | (1,16,2,24,40) | **0.0** | **0.0** |
| 1 | [17,36] | (1,16,2,24,40) | **0.0** | **0.0** |

## 未改什么 / 为什么

- 没改 V15 默认路径的参考、种子、mask、RoPE、VAE 或权重。不存在“A2 已修复参考 bug”这种话；排查后确认旧锚点是对的。
- 没有把官方 `streaming` 的简化几何换进来，也没有把 native 832×480 数值与 compact 320×192 混成同一基线。
- 没有重新运行官方离线 `prepare`（当前训练数据是已冻结的 V15 紧凑投影产物）；完整离线官方 prepare 的原始数据/模型链仍未在本机全跑，保留为未来数据工程。这里验证的是落到模型输入的契约，不是声称数据预处理每步同源。
- 官方无参考 RealityView 预览没有 R 流；V15+refs 是我们自研离线条件下的强画质锚点，两者必须分别命名。

## 下一训练入口（Q）

- 权重：官方 `1.3b_2step.safetensors`（V15 no-fuse 权重），VAE/text 冻结。
- 数据：真实前摄留出对 `tmp/cross/scenes/jp*-front/reference.npy` 作为真值目标；训练只用已选训练路线，验证/盲测路线不进优化。训练中使用的条件来自 V15 两窗离线缓存（含窗尾参考），所有 target latent 由同一 Wan VAE 编码。
- 目标：监督 flow matching（不是输出头、不是自回归DMD）：训练多层 LoRA，把可训练参数从 V21 的29万提高到百万量级；先小步数 smoke 验证当前环境/内存/损失下降，再决定是否放大步数。

