# Reality View Render

用多路行车影像、相机位姿与深度重建车外跟拍视角，研究如何在消费级 GPU 上加速 [DriveRender](https://github.com/XUjiayi777/DriveRender)。这是独立实验仓库。画面可能出现车辆缺失、重影和虚假结构，仅供研究与回放。

**[最新对比报告](reports/13-chain.html) · [作者技术链路](reports/11-official.html) · [实验记录](docs/README.md) · [下一步](TODO.md)**

| 你要做什么 | 从哪里开始 |
| --- | --- |
| 看官方与本地实现的差异 | [59 项流程对照](reports/13-chain.html) 或 [完整研究笔记](reports/09-base.html) |
| 跑质量基线 | [V15 官方两步](docs/versions/V15.md)，支持作者样例与本地投影 |
| 试多摄像头或浏览器预览 | [多相机准备](docs/legacy.md) 与 [V17–V18 回放](docs/versions/V17-V18.md) |
| 复现实验和后训练 | [V20 历史、VAE、条件采样与 PSR](docs/versions/V20.md) · [汇总数字](benchmarks/v20.json) |
| 找原来的文件 | [源码目录](rvr/README.md) · [版本记录](docs/README.md) · [报告目录](reports/README.md) |

## V20 的结论

跟车画质继续以 **V15 两步** 为基线。V20 保留完整模型窗口，给一步采样训练了一个输出层增量。两条前摄留出行程的感知误差下降，但品川旁车仍会缩短和变色。默认推理不变。

RTX 3060 12 GB、320 × 192，每段 37 帧。下表平均三段已完成几何投影的回放，均使用源图参考。单次测试不含加载与视频写盘。

| 完整窗口 | 生成 37 帧 | 首帧等待 | 离线吞吐 |
| --- | ---: | ---: | ---: |
| 官方组件两步 | 5.83 秒 | 2.98 秒 | 6.35 帧/秒 |
| V20 PSR 一步 | 4.10 秒 | 2.06 秒 | 9.02 帧/秒 |

完整窗口要等后续输入。实时目标看独立的[四路刷新测试](reports/12-v18.html)，V18 双解码每秒交付约 2.61 张新图。合成帧数、网页刷新率和最新观测的响应速度分别计量。

## 先跑一个小例子

下面用 Windows PowerShell 和支持 BF16 的 NVIDIA 显卡验证基础推理。需要 Python 3.11+、curl.exe 和约 10 GB 可用磁盘。`fetch.py` 会下载并校验两份 1.3B 权重。

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python fetch.py
curl.exe -fL -C - -o vae/diffusion_pytorch_model.safetensors https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/resolve/main/vae/diffusion_pytorch_model.safetensors
.\run.cmd --image examples/chase.jpg --steps 2 --height 192 --width 320 --yaw 4 --out output/demo.mp4
```

这个例子只验证单图旋转和模型读取。复现跟拍效果还需标定、投影和作者固定提示。按 [V15 准备说明](docs/versions/V15.md) 配好官方源码、环境和提示缓存后，从仓库根目录运行以下命令。

```powershell
python run.py v15 --official $env:DR_OFFICIAL --case "$env:DR_OFFICIAL/realityview/examples/pandaset/001" --out output/v15/panda
```

## 项目入口

```powershell
python run.py --list
python run.py v15 --help
python run.py geometry --help
python -m unittest discover -v
```

- 保留 `infer.py`、`fetch.py`、`live_view.py`、`run.cmd` 和 `start_live.cmd`。原来单独执行的实验脚本改用 `python run.py 脚本名 参数`，也接受带 `.py` 的名称。比如 `python run.py six_eval.py --help`。
- [rvr/](rvr/) 按用途组织代码，[tests/](tests/) 放回归测试，[assets/](assets/) 放下载清单、文本缓存和实时页。基础依赖只覆盖单图入口，多相机、评测和训练另需各版本文档列出的环境。
- [reports/](reports/) 中的 HTML 请克隆后直接用浏览器打开。[examples/](examples/) 只含早期公开样片。V20 影像版在本机 `output/audit/index.html`，其余本地输出在 `output/`，中间缓存放在 `tmp/`。私人录像、模型权重和训练产物不入库。
