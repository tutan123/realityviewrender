# Q/S 第三轮：Q6 LoRA 强度扫描与 S4/Q6 混合窗口调度（2026-12-21）

> **默认未切换。** 本轮只做推理端、无需训练的消融；所有结果均是 320×192、37帧、同一 V15 no-fuse 输入/种子/参考条件（seed=57000+site）。汇总原始数字见 [benchmarks/q_s_round3.json](../../benchmarks/q_s_round3.json)。前两轮见 [Q-S 第一轮](Q-S-training-log.md) · [第二轮](Q-S-round2.md)。

## 1. 问题

Q6-80 的真实前摄质量最好，但跟车相对 V15 教师的偏离约10 MAE；低强度是否有 Pareto 甜点？另一个问题：V21 mixed 用“首窗一步+续窗两步”3次DiT，能否用现有 **S4（Q6教师一步学生）** 和 **Q6（两步）** 组合出更好的3-NFE调度？

## 2. Q6 LoRA inference scale 扫描（不重训）

`rvr.experiments.q_eval --adapter-scale` 缩放所有 LoRA delta 的乘数；scale1.0=原Q6-80（最后4块rank8，80步）。三列前摄真实；跟车无真值，只报与V15教师的差异。

| scale | 前摄平均 MAE ↓ | 前摄平均 LPIPS ↓ | 跟车对V15 MAE ↓ | 跟车 edge F1 ↑ | 读法 |
| ---: | ---: | ---: | ---: | ---: | --- |
| V15 基线 | 21.742 | .210123 | 0 | 1 | 画质锚点 |
| 0.25 | 20.930 | .199447 | **3.079** | **.9599** | 接近第一轮 Q3（40步）效果，漂移更小；偏保守 |
| **0.50** | **20.079** | **.189124** | **5.487** | **.9391** | **当前甜点：前摄 MAE−7.6%、LPIPS−10.0%；漂移远小于满强度** |
| 0.75 | 19.398 | .182186 | 7.785 | .9190 | 前摄再升；漂移明显增大 |
| 1.00（Q6-80原） | 18.887* | .178431* | 9.951* | .8962* | 最强前摄；跟车漂移最大（*同一union harness的q6_all） |

**结论**：这是单调 Pareto，无免费午餐，但 **scale≈0.5 是很有价值的中间点**。相比第一轮 Q3：Q3 前摄约20.56/.19764、跟车4.09/.9527；scale0.5 前摄约20.08/.18912（更好），跟车5.49/.9391（略多漂移）。如果上线需要“真实前摄改善且不要像满强度那样远离V15”，先选 scale0.5；它仍只是两步骤两窗4次DiT，不是实时加速。下一步需在第二推理seed上复测scale0.5，并在新盲测路线验证。

产物：`output/q/eval_scales/q6-scale{025,05,075}/metrics.json` 及对应 `.npy`；命令 `rvr.experiments.q_eval --name ... --adapter <Q6> --adapter-scale <s>`。

## 3. S4/Q6 每窗调度混合：同 3 NFE，`Q6两步首窗 → S4一步续窗` 最好

新增 `rvr/experiments/mix_eval.py`：把 S4（blocks20:30 rank16）与Q6（blocks26:30 rank8）都装进同一个 rank16 union LoRA wrapper；Q6权重零填充到rank16并保持其 alpha/rank=4 的scale，S4用原scale2。每窗调用前切换adapter参数与scale；VAE cache/历史/输出不变。**不是把两个完整模型同时放显存**；一次只保留一份1.3B主干。

首窗17帧、续窗20帧（history来自首窗最后3个latent），共37帧：

| 调度（两窗） | 评估次数 | 前摄平均 MAE ↓ | 前摄平均 LPIPS ↓ | 跟车对V15 MAE ↓ | 跟车 edge F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| S4 all（step1+step1） | 2 | **18.735** | **.175196** | 14.287 | .8327 |
| Q6 all（step2+step2） | 4 | 18.887 | .178431 | **9.951** | **.8962** |
| S4首窗 → Q6续窗 | 3 | 18.768 | .175280 | 13.064 | .8515 |
| **Q6首窗 → S4续窗** | **3** | **18.839** | **.177350** | **11.481** | **.8719** |

**读法：**

1. **顺序很重要：Q6首窗两步→S4续窗一步（q6_then_s4）明显好于反向。** 跟车对V15 MAE 11.48 vs 13.06；edge F1 .872 vs .852。首窗决定后窗历史，第一步花2次建立更强历史，再用1次的学生续窗，比反过来更合理。
2. `q6_then_s4` 前摄质量接近S4 all（18.84 vs18.73，LPIPS .1774 vs.1752），远好于raw/V21线性头；跟车教师 agreement 比S4 all明显改善（14.29→11.48，edge .833→.872），但不及Q6 all（9.95）——符合“首窗Q6、续窗S4”的中间状态。
3. **它总NFE=3，与V21 mixed相同；此前同协议文档记录V21 mixed平均12.37/.8496**，数值上q6_then_s4为11.48/.872更好。但V21 mixed未在本union harness同进程重跑，不能当严格同场对照；晋升前必须做同进程对比。
4. S4 all 与既有S4评估完全逐像素一致；union Q6 all因rank零填充的BF16累加路径与原生rank8 Q6有轻微数值差（像素平均绝对差约1.45/255，最大79；S4一致）。所以**混合表内的Q6基线是同一union harness的q6_all**，不与原生Q6的个别小数混用。
5. 该混合仍是离线两窗（窗尾源参考）、无长窗/盲测/原生832×480；**不改默认**。但它是一个具体、同成本、值得下一步验证的新折中候选。

产物：`output/s/eval_mix/{s4_all,q6_all,s4_then_q6,q6_then_s4}/metrics.json`、每站37帧`.npy`；日志 `output/s/mix_eval.log`；汇总 [q_s_round3.json](../../benchmarks/q_s_round3.json)。代码：`rvr/experiments/mix_eval.py`；`rvr/official/japan_official.adapted` 新增向后兼容 `window_steps`/`window_hook`；`q_eval` 新增 `--adapter-scale`。

## 4. 下一步

- 在相同进程/同seed重跑 V21 mixed 作为严格3-NFE基线；同场加入尺度0.5的Q两步骤和q6_then_s4。
- 对 scale0.5 与 q6_then_s4 做多推理seed、新盲测路线、原生832×480和三窗以上验证；跟车仍需人工/真值门。
- 如果这两条通过：先作为“研究候选”记录，才讨论新默认。继续不训练14B、不做更多head/同数据堆步。

