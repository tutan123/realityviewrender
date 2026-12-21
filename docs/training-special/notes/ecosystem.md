# 生态与外部解读：DriveRender 发布状态、Tesla Reality View 的公开说法、开源复现与 DLSS 5 舆论

**截至：2026-12-20（Asia/Shanghai，检索时间约 23:19–23:50）。** 本檔只做三件事：把“谁在什么身份下、哪一天、说了什么”核准；把可核事实与推断分开；把可下载的代码、权重、数据和许可证列清楚。技术推导与论文数值见同日 [flow-family.md](flow-family.md)、[pixelwise.md](pixelwise.md)、[render-world.md](render-world.md)，本文不重复。**本档没有运行任何模型、没有做独立测速或画质评测；所有速度、参数量、帧率，除特别说明外都是作者/公司的自报值。**

---

## 0. 先给六条结论

1. **DriveRender 上游在 2026-12-18～19 发生了实质变化：代码和权重已发，不再只是论文或“只有权重”。** [官方 README](https://github.com/XUjiayi777/DriveRender) 的 News 明确写 “19-12-2026 … We’ve released the first version of the code and model weights”，同时写明 **训练代码和建数据集工具仍计划以后发布**；[Issue #1](https://github.com/XUjiayi777/DriveRender/issues/1) 里作者本人 12 月 19 日回复“第一版代码已发布”。但 README 同时写明：**“DriveRender has not yet been trained on RealityView data at scale”，已发权重及其 RealityView 结果只是 early preview。** 代码 Apache-2.0；权重在 Hugging Face 上没有单独声明许可证；随附的 11 个 Waymo 验证集案例数据是非商用 Waymo 许可。
2. **Tesla “UVE / 条件 mean-flow / ~1B 扩散 / 上一帧加噪再去噪” 这些说法不是自媒体凭空编的。** 它们逐字出现在 [@elonmusk 2026-11-22 的 X 帖](https://x.com/elonmusk/status/2124458557525397780) 中；Tesla 官方 v15.0.1 发布说明还单独写了 “Upgraded vision encoder shared between FSD, Robotaxi, and Optimus, which is trained on millions of internet videos”。**但这些都是公司/CEO 自述或发布说明，不是论文或第三方复现**：没有公开步数、训练配方、模型权重、独立延迟/画质测量；“conditional mean-flow”也不能直接改写成“用了 Geng 等 2025 的 MeanFlow 论文方法、1-NFE”。
3. **DriveRender 论文与 Tesla FSD V15 Reality View 没有机构、代码、数据或背书关系。** 论文作者来自香港科技大学和 DeepRoute（元戎启行）；仓库里的 `RealityView` 是学术 demo 的跟车/环绕视角模式，官方 README 自己说它尚未在 RealityView 数据上大规模训练。不能拿论文/仓库给 Tesla 产品做技术证明，也不能拿 Tesla 的说法给论文抬等级。二者只是“驾驶场景新视角生成/渲染”这一大主题相邻。
4. **“开源复现 Tesla Reality View”确有独立社区项目，但目前没有一个复现的是 Tesla 所说的方法。** 最受关注的是 [niconielsen32/open-reality-view](https://github.com/niconielsen32/open-reality-view)（访问时 242★/35 fork）：它自己声明 “This is not Tesla’s method”，走的是显式流式 3D 高斯地图 + 图像修复，而不是“UVE 特征 → 条件 mean-flow → 像素直接生成”；README 自报约 **0.2 fps**（目标 18 Hz），依赖 LiDAR 与数据集 3D 框，自己的 RV-Fix 权重尚未发布，代码为非商用许可。另有 mini-reality-view（23★）和 open-revisualizer（14★），均是研究/演示项目。**不要称它们为 Tesla 官方，也不要用它们反推 Tesla 内部实现或性能。**
5. **DLSS 5 官方定位是“神经渲染”，不是帧生成。** 3 月 16 日首发文档列的输入是每帧 **color + motion vectors**，并称结果 “anchored to source 3D content”、逐帧时序稳定；9 月 1 日“DLSS 5 3D-Guided Neural Rendering”上线文档进一步说以引擎渲染帧连同 geometry/textures/lighting buffers 为基础，模型训练时能识别 color、surface albedo、lighting、surface normals，且是严格的 one-frame-in, one-frame-out。3 月舆论两极：BBC 采集了美术/评论者的 “uncanny”“AI slop” 批评，Digital Foundry 的 Alex Battaglia 说它 “trample on artistic vision”；黄仁勋回应批评者 “completely wrong”，强调是 geometry-level 的生成控制而非滤镜。**把 DLSS 5 与 DLSS Frame Generation 混为一谈是技术错误；但“是否伤害美术意图/是否会脑补”是真实争议，官方“保留艺术家控制”的说法也不能替代独立检验。**
6. **邻近的一步/像素扩散官方代码生态“能下载的多，能在小卡上复现的少”。** AnyFlow 2.0 已发代码、LoRA 权重（Apache-2.0）和数据集，但官方训练表用 16×GB200、3.4–53.6 小时/配置；FlashRender 发了完整三阶段训练代码与三份权重（Apache-2.0），训练用 8 GPU；PixelDiT 代码/权重已发但源码许可证是 **NVIDIA NSCLv1，仅非商业研究/评估**；PixelFlow、MeanFlow、iMF 是 MIT，但都是图像生成/TPU 级研究代码；**GenOne 目前只有 README，代码与权重均 “coming soon”**。本次检索没有找到 AnyFlow 2.0 或 FlashRender 的可信独立复现/独立评测；这只说明“没检到”，不等于不存在。

---

## 1. 证据分级、访问方法与边界

| 等级 | 定义 | 本档例子 |
| --- | --- | --- |
| **A（primary）** | 当事方官方账号/官方仓库/官方发布说明/官方会议录像 | @Tesla、@elonmusk、@aelluswamy 帖；Tesla v15.0.1 发布说明（经镜像）；DriveRender README、Issue、arXiv；NVIDIA 官方博客/新闻稿；GitHub/HF 官方仓库与 API |
| **B（credible secondary）** | 具名记者的技术报道、具名技术人员的独立分析、经核实的会议录像与逐字转写 | Electrek（Fred Lambert）、BBC（Daniel Thomas）、KOCPC、Ran Cheng 博客、Bilawal Sidhu、Notebookcheck、TechPowerUp、YouTube 上 WAD at CVPR 的 Ashok 演讲 |
| **C（unverified/推断）** | 无一手出处的增补、把 “可能是” 写成 “就是”、无法定位原文的说法 | “1B 是云端世界模型蒸馏版”；“UVE 与车队路采数据联合训练”；“发布时先叫 Augmented Reality，25 分钟后删帖改名”；把 mean-flow 直接等同于 MeanFlow 论文方法 |

访问方法（可复现性）：

- **X 帖**：直接打开 `x.com` 只得到空壳；本档用公开的 fxtwitter API 镜像取得全文、作者、UTC 时间戳（原始 JSON 存在 `sources/ecosystem/x_post_*.json`）。全套文字又与 [KOCPC 英文稿](https://en.kocpc.com.tw/archives/28114) 内嵌的完整 tweet blockquote 和 [Ran Cheng](https://rancheng.github.io/no-game-engine/) 的全文引用交叉核对，三者一致。**引用时仍标注是镜像核对，不是自己登录 X 的截图。**
- **Tesla 发布说明**：`tesla.com/fsd` 在访问时对本机返回 HTTP 403；发布说明全文经第三方镜像 [fsddb.com](https://www.fsddb.com/release-notes/2026.38.6.11) 读取。镜像的版本号（build 2026.38.6.11，FSD (Supervised) v15.0.1）与 @Tesla 11 月 21 日公告互相印证。关键段已摘到 `tesla_release_notes_v15_0_1_excerpt.txt`。
- **GitHub 元数据**：未认证 GitHub REST API 在访问时已限流（60/h），因此 star/fork/watch、分支、README、提交与 release feed 取自 GitHub 网页内嵌 JSON、raw README、`commits/*.atom`、`releases.atom`、`tags.atom`。**数字是 2026-12-20 约 23:20（Asia/Shanghai）的一次快照**，会变；star 不是质量证明。
- **没有做**：没有 clone/执行 AnyFlow、FlashRender、DriveRender、三个 RealityView 社区项目或 DLSS；没有独立测速、画质、延迟、参数量；没有联系作者；没有全文通读所有论文——论文细读以同日其他 notes 为准。
- 本文所有 `sources/ecosystem/…` 相对路径指 `docs/training-special/sources/ecosystem/…`。原始 HTML、README、API JSON、清洁摘录都在该目录。

---

## 2. DriveRender 上游：代码、权重、论文与“它不是 Tesla”

### 2.1 发布状态时间线（A）

| 时间（UTC / 文件内标注） | 证据 | 事实 |
| --- | --- | --- |
| 2026-11-25 | Hugging Face API | `jxugl777/DriveRender` 模型仓库创建 |
| 2026-11-30 / 12-01 / 12-02 | [arXiv abs](https://arxiv.org/abs/2611.40556) | v1 / v2 / v3；v3 为访问时最新版本 |
| 2026-12-07 | `commits/main.atom` | `beefaa8` “init”；README 当时写代码在内部 review，预计 12 月下旬 |
| 2026-12-14 | Issue #1 | 用户 `coding-and-coding` 问 “When do you plan to open source the full set of code？”；`makerstorage` 回 “me too” |
| 2026-12-18 03:42 / 13:23 | `commits/main.atom` | `6815ec7` “streaming init”；`5606c4d` “Release DriveRender and accelerate RealityView inference” |
| 2026-12-19 08:51 | Issue #1 嵌入 JSON | 作者 `XUjiayi777`（Xu Jiayi，OWNER）回：“Hi! The first version of our code has been released. Feel free to try it out!”；issue 标记 completed 并关闭 |
| 2026-12-19 11:58 | `commits/main.atom` | `1179cbd` “Simplify README”，为 `main` 最新提交（访问时） |
| README News 标为 “19-12-2026” | 官方 README | “We’ve released the first version of the code and model weights! … We plan to release the training code and tools for building datasets in a future update.” |
| 访问时 | GitHub 页面内嵌 JSON / git ls-remote | `main` + `page` 两个分支；**没有 tag、没有 GitHub Release 条目**；58★、3 fork、10 watch |

时间线说明：README 的日期与 commit 的 UTC 日期差一天属于日期标注口径差异，不是矛盾。Issue 的提问是“完整代码何时开”，作者答案只确认“第一版代码”已发；**不能据此说训练代码已发**。README 自己的 “future update” 才是当前承诺口径。

### 2.2 实际发了什么（A）

- **模型权重**（Hugging Face `jxugl777/DriveRender`，访问时 API 的 `license` 为 null、仓库无 README/模型卡）：

  | 文件 | 大小（bytes） | README 指定用途 |
  | --- | ---: | --- |
  | `1.3b_2step.safetensors` | 2,987,079,232 | RealityView 示例（1.3B、2-step） |
  | `14b_1step.safetensors` | 30,699,855,856 | 变道示例（14B、1-step） |
  | `14b_2step.safetensors` | 30,699,855,856 | 14B、2-step |
  | `14b_4step.safetensors` | 30,699,855,856 | 14B、4-step |

  注意：本地旧文档中提到过的 `1.3b_4step.safetensors` **不在访问时 HF 的 main 文件清单**，README 也只列 1.3B 的 2-step。查复现实验时应以 README/HF 为准。
- **代码**：公开 `inference.py`、`driverender/`、`realityview/`、`realityview.inference` / `realityview.streaming`、配置与示例；README 的 RealityView 示例给 4 个场景（161、353、000、001），流式单卡/双卡命令用 Argoverse 2 场景 161、1.3B 2-step；还说明可选 LightVAE、torch.compile、CUDA Graph、FA3/FA2/SDPA 等工程优化。**训练代码、3-stage 蒸馏实现与完整数据构建工具没有随此版本发布。**
- **数据**：`jxugl777/DriveRender-Waymo-Shifts` 只放 Waymo Open Dataset 验证集 11 个案例的固定偏移输入（`driverender_shift_3m.tar` 约 249.5 MB：001/074/087/123/178/183；`driverender_shift_4m.tar` 约 207.2 MB：025/093/139/152/155），含前摄帧、投影、mask、位姿、元数据。HF YAML 写 `license: other`，`license_name: waymo-dataset-license-agreement-for-non-commercial-use`；README 明确“Keep these files private”，再分发要满足 Waymo 条款且接收者需已注册接受。**这不是通用训练集。**
- **许可证**：仓库原代码 [Apache-2.0](https://github.com/XUjiayi777/DriveRender/blob/main/LICENSE)；README 原文：“Model weights and datasets are subject to their respective terms.” HF 权重仓库没有可读的模型卡/许可证字段。**因此代码是 Apache-2.0，但权重商用条件目前并未被明确授权，应按“未声明、需问作者”处理，不能写“权重也是 Apache-2.0”。**

README 原文（务必原样引用，不能省）：

> **Note:** DriveRender has not yet been trained on RealityView data at scale. Both the released model weights and the RealityView results generated with them should be considered an **early preview**.

这句话有两层：① 权重不是“Tesla FSD RealityView 复现权重”；② 官方主动提醒效果是 preview。仓库里的 “RealityView”（跟车/绕车轨道）是学术 demo 的任务名；README 没有说与 Tesla 有任何关系、提供 Tesla 数据或得到 Tesla 授权。

### 2.3 论文元数据与标题的小差异

- arXiv: **2611.40556**；v3 时间 **2026-12-02 16:47:03 UTC**；v1 2026-11-30。arXiv 当前标题 **“DriveRender: Geometry-Grounded Autoregressive Generative Rendering for Driving Scenes”**；官方 README 的 H1 改成 **“DriveRender: Geometry-Grounded Few-Step Generative Rendering for Driving Scenes”**，但引用 BibTeX 仍用 Autoregressive。写报告时最稳妥：标题以 arXiv 登记为准，括号注明仓库 README 用 Few-Step 版本。
- 作者（arXiv）：**Jiayi Xu, Zekai Gu, Yingshuang Zou, Jiahao Lu, Ziang Li, Tianyu Liu, Haiping Wang, Wei Wu, Sai-Kit Yeung, Maosheng Ye, Tongyi Cao, Yuan Liu**。README 标 Jiayi Xu、Zekai Gu 为 equal contribution，Yuan Liu 为 corresponding author；单位只有 **The Hong Kong University of Science and Technology（香港科技大学，1）** 与 **DeepRoute（元戎启行，2）**。**没有 Tesla 作者或 Tesla 单位。**
- 截至访问时，论文 v3 与仓库中**没有** Tesla Reality View 的定量对比、Tesla 数据或工程师署名；本次检索也未发现任何 Tesla 官方账号引用 DriveRender。把两者放在同一段解释时，只能写“主题相邻的学术工作”，不能写“Tesla 的 DriveRender”或“DriveRender 就是 FSD V15 的渲染实现”。

### 2.4 第三方“复现”现状（与 2.1–2.3 对照）

到 2026-12-20，DriveRender 官方代码只发布了约两天，**本次未检索到可信的独立第三方复现/独立复测**。GitHub 上同名 fork 与“alternative”聚合站的星数快照不是复现证据。`realityview` 示例能跑出跟车/环绕视频，也不等于复现了 Tesla 的 online streaming UVE→mean-flow 管线；官方 README 明说尚未在 RealityView 数据上规模训练。后续若出现独立复现，最低应核对：commit、权重哈希、是否用作者 `realityview.streaming` 同一几何条件、随机种子、分辨率、是否用未来帧参考，以及是否报告真实相机而非仅对教师/自监督的误差。关于 DriveRender 的测试和训练现状，参见本目录 [Q-S 训练记录](../Q-S-training-log.md)。

---

## 3. Tesla Reality View：谁说、说了什么、哪些只是推断

### 3.1 官方账号与发布说明（A，但属于公司自述）

**@Tesla（官方，2026-11-21 19:24:32 UTC）**：

> “FSD v15 now starting to roll out – upgrading every part of the end-to-end driving network … Safety 25x better handling of safety critical cases … Tesla Reality View Adds a live visualization of the drive that lets you see & control what FSD is planning to do …”

这是营销线程，没有实现细节；“25x” 是公司说法，本档未独立核验其统计口径。

**FSD (Supervised) v15.0.1，build 2026.38.6.11 发布说明**（经 fsddb 镜像，原文见 `tesla_release_notes_v15_0_1_excerpt.txt`）：

> “Upgraded vision encoder shared between FSD, Robotaxi, and Optimus, which is trained on millions of internet videos for improved generalization and data efficiency, improving the critical intervention rate by 25x. — Introduced Tesla Reality View, replacing all of the explicit model signals into a single end-to-end visualization using less total compute.”

> “Tesla Reality View — New real-time generative driving visualization that continuously streams a view from an arbitrary virtual camera situated above your vehicle, enabling you to see and control what FSD is planning to do. …”

这两句提供了几个重要官方锚点：升级的视觉编码器由 FSD/Robotaxi/Optimus **共享**，并在**数百万条互联网视频**上训练；Tesla Reality View 是生成式驾驶可视化，从车上方任意虚拟相机持续流式输出；它替代此前所有显式模型信号，公司声称总计算量更少。发布说明没有写 UVE 这个缩写、没有给参数量、没有写模型结构、没有写 mean-flow。注意两条发布说明的措辞差异：@Tesla 说 “25x better handling of safety critical cases”，发布说明写的是 “critical intervention rate by 25x”；不要混为同一统计。

### 3.2 真正来自 Tesla 技术人的公开解读

1. **Ashok Elluswamy（@aelluswamy，X 简介 “Leading AI @Tesla”，Tesla AI 负责人）**，2026-11-22 01:35:48 UTC，引用车主/博主 @BLKMDL3 的 “Rodeo Drive as seen by Tesla Reality View on FSD v15!” 视频帖写道：

   > **“Produced end-to-end, pixels-in-pixels-out”**

   这是最有价值的一句“Tesla 技术人员自己的概括”：他强调可视化是端到端产出、像素进像素出。但它只有一句话，没有说架构、步数、参数量或训练数据；不能从中推出“没有几何条件”“一定是纯扩散”或“就是 DriveRender”。他 2025 年 ICCV 期间关于端到端与世界模拟器的长文、2026 年 CVPR 演讲见 3.4，不能与这句混成同一场发布。

2. **Elon Musk（@elonmusk，CEO，不是工程师署名）**，2026-11-22 11:02:45 UTC，是截至访问日**最详细的技术说明**。全文（用 fxtwitter 取回，KOCPC 与 Ran Cheng 逐字引用一致）：

   > “In case anyone is curious: We’ve had a ~pixel-perfect world model since last year, which is critical for synthetic data generation. The (much) smaller version of that in the car is a conditional mean-flow model, based on the recent sequence of Tesla Universal Vision Encoder features, which are the same ones that are plugged into the 3B encoder model that produces the driving actions. We fork off from these UVE features, then run a separate ~1B diffusion model. This takes in the previous reality-view generation with added noise and then denoises it to the current visualization. It then produces a small video chunk (8 images at 36 fps, at the resolution of the UI screen). This work is done by 1/2 of a TRIP engine every UVE frame at 18 hz and is spread over 4 cycles. Currently, the latency is a bit high due to compute constraints, but we have ways to interleave newer UVE features along the diffusion transformer layers to cut roughly 35% of the latency.”

   按句子拆：① 公司自去年有一个“近乎像素级完美”的世界模型，用于合成数据；② 车内是它的“小得多”版本，**条件 mean-flow 模型**，以最近的 **Tesla Universal Vision Encoder（UVE）**特征序列为条件；③ 这些特征与送入“产生驾驶动作的 3B encoder model”的特征相同；④ 从 UVE 特征分叉，另跑一个 **约 1B 的扩散模型**；⑤ 该模型接收**上一次 reality-view 生成结果加噪**，再去噪成当前可视化；⑥ 每次产出一小段视频：**8 张图、36 fps、UI 屏幕分辨率**；⑦ 这份工作由**半个 TRIP 引擎**承担，**每个 UVE 帧（18 Hz）**触发、分摊在 **4 个 cycle**；⑧ 当前延迟因算力受限“有点高”；⑨ 有办法把更新的 UVE 特征**沿扩散 Transformer 各层穿插**，粗略降低 **35% 延迟**——这是未来可做的方法，不是已上线、已验证的结果。

3. **Dilreet Raju（Electrek 称 “who works on Tesla’s AI silicon”，中文媒体称 Tesla AI 芯片工程师）**，据 Electrek 转引，他写道：设计 v15 视觉编码器、从 AI4 里挤出最后几个百分点 MFU 是“一生中最难的工作”；Musk 回了一个靶心 emoji。**这是具名 Tesla 技术人员的公开表态，但它谈的是视觉编码器的芯片效率，不是 mean-flow/扩散结构；不要把它引成“工程师确认了 1B 架构”。**

Musk 的**第二条回复**（本档没有保存原始镜像，仅由 Electrek 与 Ran Cheng 两处独立引用）：大意是“把很小的 decoder 挪进 SRAM 后，SoC B 上三个 TRIP 只剩半个给 reality visualizer；TRIP 基本只支持 8-bit int，softmax 要模拟 28 步；AI5 大约 12 倍算力”。因果链能对上“半个 TRIP + 延迟高”。这条适合用来解释算力约束；引用时注明“转引”，不要假装拿到原帖链接。**截至访问时我们没有定位到 Tesla 关于 Reality View 的论文、技术博客、模型卡、benchmark 或可运行复现。**

### 3.3 事实—声称—未知矩阵（Tesla）

| 问题 | 公开证据 | 等级 | 严谨结论 |
| --- | --- | --- | --- |
| v15 中控屏换了新的生成式可视化？ | @Tesla、v15.0.1 发布说明、Musk、Ashok | A | **官方明确声明**；我们未实车验证 |
| 是神经网络逐像素生成、非游戏引擎拼 3D 模型？ | 发布说明 “generative visualization”；Ashok “pixels-in-pixels-out”；Musk “diffusion model” | A（官方表态） | 官方口径一致；没有独立逐像素取证 |
| 用扩散模型？ | Musk 称 “separate ~1B diffusion model” | A-（CEO 原话） | 作为 Musk 的说法成立；“扩散”的具体形式/目标函数未公开 |
| “conditional mean-flow”= MeanFlow 论文方法？ | 只有 Musk 的形容词；无引用、无公式、无步数 | C（推断） | **不能这样写**。可写 “Musk calls it a conditional mean-flow model”；不等于 Geng et al. 2025，不等于 1-NFE |
| 约 1B 参数？ | Musk “~1B”；无第三方计数/权重 | A- | 约数，自报；需保留 “~” |
| 3B “encoder model” 产生驾驶动作？ | Musk 原句同上 | A- | 是 Musk 的措辞，**encoder 与 action model 的角色有歧义**；中文常写“30 亿参数驾驶模型”，属于再表述 |
| UVE 特征与驾驶模型共享？ | Musk + 发布说明 “Upgraded vision encoder shared between FSD, Robotaxi, and Optimus” | A- | 分叉共享 encoder 特征成立（自述）；是否“同一套 UVE 特征同时接两个 head”还应保留原句 |
| 把上一帧生成结果加噪再去噪？ | Musk 原句 | A- | 可写成“自条件/递归去噪式流式生成”；**不能仅凭此推出 causal AR transformer、next-token 或已公开具体网络** |
| 8 帧 @36fps、UI 分辨率？ | Musk 原句 | A- | chunk 时长 8/36≈0.222 s；是播放/输出规格，不是独立测量的持续吞吐 |
| 18 Hz UVE 帧、4 cycles、半个 TRIP？ | Musk 原句 + Electrek 转引 | A-/B+ | 原文与算力解释自洽（4/18≈0.222 s）；无独立 profiler |
| “延迟有点高”、~35% 降延迟？ | Musk 原句 | A- | 当前延迟高是自认；35% 是**可做方案**，不是已交付结果 |
| “since last year” 有 ~pixel-perfect 世界模型？ | Musk 原句 | A- | 自报；没有 paper/model card/评测。OC 模型的 “pixel-perfect” 是宣传语，不应照抄成事实 |
| 视觉编码器在数百万互联网视频上训练？ | v15.0.1 发布说明（镜像） | A- | 官方发布说明写着，但无训练细节/数据清单/可核实验；“数百万” 无法独立计数 |
| UVE 还用了 Tesla 车队数据“联合训练”？ | 钛媒体/HiEV 等中文文章 | C | 发布说明没有这句；可能是合理猜测，不能当官方确认 |
| 1B 是云端世界模型的“蒸馏版”？ | 钛媒体等；Musk 只说 “(much) smaller version of that” | C | “smaller version of that” 可引；**“蒸馏”不是 Musk 原话**，训练方法未公开 |
| Ashok 的 CVPR/ICCV 世界模拟器=车端 Reality View？ | Ashok 演讲谈 FSD 基础模型、生成式高斯、Neural World Simulator；时间早于 v15 | B（不能等同） | 可用作“Tesla 有世界模型/仿真研究”的背景，**不能证明车端 1B 实现** |
| 有 Tesla 专利/论文证明上述结构？ | 见 3.4；没有专门论文/专利 | — | **未检得**；专利只覆盖更早、更一般的“仿真视点捕获” |
| DriveRender 是 Tesla 的技术来源/复现？ | DriveRender 作者单位、README、发布说明 | A（否定） | 没有关系；不要混写 |

### 3.4 官方演讲与专利：有用的背景，但不是 Reality View 的技术说明书

- **ICCV 2025（2025 年 10 月）**：Ashok Elluswamy 参会并在 X 发长文谈 Tesla 端到端自动驾驶；多家报道（如 [Teslarati](https://www.teslarati.com/tesla-vp-explains-why-end-to-end-ai-future-self-driving/)、36Kr/中文转述）提到 **Generative Gaussian Splatting**（从车队视频快速重建 3D 场景）与 **Neural World Simulator**（以当前状态+动作预测下一时刻状态，用于闭环评估/合成数据）。这是 **2025 年的可解释性/评估工具**，不是 2026 年 v15 的 in-car renderer 说明。
- **CVPR 2026 WAD workshop（2026-06-03，丹佛）**：Ashok Elluswamy 题为 “Building Foundational Models for Robotics at Tesla”。WAD at CVPR 官方 YouTube 有完整录像，标题核实为 **“[CVPR'26] Keynote - Ashok Elluswamy, Tesla”**（[youtube.com/watch?v=2V0ddkF1Svo](https://www.youtube.com/watch?v=2V0ddkF1Svo)，由 oEmbed 核对标题/频道）。本档没有逐字看完全片；[OFweek 转载的微信公众号逐字整理](https://www.ofweek.com/auto/2026-06/ART-70109-8110-30689565.html)（2026-06-05，保存文本见 `ofweek_tesla_cvpr2026_talk.txt`）转述：World Sim NN 以当前状态+动作预测下一时刻的摄像头画面/导航/运动学/音频等，并接 Policy NN 形成闭环，用于评估、回归测试与对抗场景；同一基础模型思路延伸到 Optimus。这些是可进一步核的视频材料，但属于 **B 级转述**，且主题是 foundation models / world simulator，不是 “1B mean-flow RealityView”。
- **专利**：Google Patents 的 [WO2024073741A1](https://patents.google.com/patent/WO2024073741A1/en) “Simulation of viewpoint capture from environment rendered with ground truth heuristics”，**assignee: Tesla Inc**；优先权日 **2022-09-30**，申请日 2023-09-29，公开日 **2024-04-04**；发明人 Charles Henden、Matthew Wilson、Uday Chadha、Artem Brizitskiy、Michael Eizenberg、Prateek Vishal、David Abfall、Michael Hosticka（同族含 CN120167069A）。它讲的是从渲染的虚拟环境/真值启发式生成模拟传感器视角，用于训练。**比 v15 早两年，且不是 1B 生成器，不能用来“证实” RealityView 架构**；只能作为 Tesla 很早就研究合成视点数据的旁证。
- **没有找到**：Tesla AI Day 2026 上关于 RealityView 的专题、ICCV 2026/NeurIPS 2026 的 Tesla RealityView 论文、任何官方 benchmark 或模型卡（截至 2026-12-20）。若有，应回头更新这一档。

### 3.5 中文媒体哪些能引、哪些只能当 C 级材料

- **36Kr/汽车之心**（英文版 11-25）与 **KOCPC**（英文版 11-24）全文复述 Musk 帖，核心数字（18Hz/4 cycles、8 帧 36fps、1B、conditional mean-flow、prev frame+noise）都是真的来自 Musk，**不是它们自己推的**。但 36Kr 说 Tesla 官方 AI 账号先发 “Tesla Augmented Reality”、25 分钟后删帖改名，本档没有找到该原帖的存档，**列为 C 级待核**；KOCPC 文中 “UVE training data consisting of millions of internet videos” 部分有发布说明支持，但 “Tesla originally planned to share … Robotaxi and Optimus … with training data consisting of millions of internet videos” 的叙事属于它的整理，**引用时回到发布说明原文**。
- **钛媒体/HiEV** 11 月 26 日长文《四大工程秘密…》（作者肖恩，编辑德新）细节丰富，准确写了 18Hz 输入、~1B、8 帧、pixels-in/out 等；但同时把“UVE 基于数百万互联网视频 + 特斯拉车队真实路采数据联合训练”“1B 就是云端世界模型的蒸馏版”等**没有一手出处的推断**写成事实，并把 “pixel-perfect” 直接当实测。**评级：可借它找线索，不能把这两句升格为官方口径。**
- OFweek、EET-China、钛媒体、车家号等 11–12 月大量文章互相转引同一批素材，出现 “条件均值流/平均流”“UVE 通用视觉编码器”“1B 蒸馏版”“云端世界模型” 等词。**判断标准很简单：能在 Musk 帖或 v15.0.1 发布说明里逐字找到的，可引 A-；找不到的，统一降为 C 并注明“媒体解读”。** 不能把“传播次数多”当证据。
- **真正好的独立解读**：[Ran Cheng, “No Game Engine: Taking Apart Tesla’s Reality View”](https://rancheng.github.io/no-game-engine/)（2026-11-22）把“Tesla 说了什么”与“我猜什么”在文中显式分开，是本次找到的最扎实外部技术拆解。但它也有自己的越界：把 “mean-flow” 直接接到 Geng et al. 2025 并写 “名称说明步数很少”，而 Musk 没有披露步数；说“驾驶网络从来看不到这幅画面、画面也不反馈回驾驶，只共享 encoder”是从 “fork off” 推出的架构判断，不是官方确认；“8 帧 36fps = 0.22 s ≈ 4×18 Hz” 的算术则与原文自洽。**引 Ran 时尤其是 “MeanFlow/one-call” 那几句，必须写成“Ran Cheng 的解读”。**
- **Bilawal Sidhu（Spatial Intelligence，2026-11-24）**： “What’s actually running in the car? I don’t know.” 对公众演示的观感描述有价值，也诚实承认对实现的未知；适合作为“外部观感/科普”来源，不是架构证据。

**给写作者的统一口径（Tesla）**：写 “Tesla（CEO Musk 在 X 上）声称/披露 ……” 而不是 “Tesla 的论文证明 ……”；写 “据 Tesla，该视觉编码器在数百万互联网视频上训练、由 FSD/Robotaxi/Optimus 共享” 并加“公司自述”；写 “Musk 称之为 conditional mean-flow model、约 1B 扩散模型、由 UVE 特征条件化、以上一次生成加噪作为输入，8 帧 36fps，18Hz UVE 帧、4 cycles、占用半个 TRIP” 全部忠实于原文；写 “并未公开步数/目标函数/权重/训练数据成分，未独立测过延迟与画质”。

---

## 4. “开源复现”拆解：社区 RealityView 项目 ≠ Tesla 方法

### 4.1 三个受 Tesla 启发的独立社区项目（访问时快照）

| 项目 | ★ / fork | 实际做法（读 README） | 自报结果/硬件 | 许可与权重 | 主要 caveat |
| --- | ---: | --- | --- | --- | --- |
| [niconielsen32/open-reality-view](https://github.com/niconielsen32/open-reality-view) | **242 / 35** | **显式几何路线**：车周相机流 → 流式 3D 高斯地图（Depth Anything V2 Large 深度 + NVIDIA Difix 修复；LiDAR 有反射时用 LiDAR 深度，运动物体用数据集 3D 框）→ 可跟车/环绕/俯视的第三人称视角；不是 UVE→像素生成 | 全流程约 **0.2 fps**；DGX Spark 上 16 s 片段 30–50 min，峰值约 55–60 GB 共享内存；CPU light 约 4 s/tick；目标 18 Hz | 代码 **PolyForm Noncommercial 1.0.0**；依赖模型各自研究/非商用；**自有 RV-Fix 权重尚未发布**；“license-clean” PandaSet 管线有训练说明 | README 首段自己写 **“This is not Tesla’s method”**、未获 Tesla 等背书；LiDAR/3D 框是相机-only 的替身；相机-only 路径更粗糙；最新 commit 2026-12-11；无 GitHub Release |
| [TarunTomar122/mini-reality-view](https://github.com/TarunTomar122/mini-reality-view) | **23 / 7** | 6 路 nuScenes 相机 → DrivingForward 生成 3D 高斯 splat → 加自车 sprite → **CausVid（3-step Wan 2.1）+ 自训 VACE LoRA** 去洞/变真实 → 跟车视角；**不是** UVE 特征或 Tesla 闭环 | 离线成片；live 端到端 **10 新帧/s、相机到屏幕 3.4 s、6 张 A6000 GPU**（1 路 3D、1 读入、3 生成、1 成像素）；单 GPU 无延迟版 paused（2026-12-06） | **仓库无 LICENSE 文件**；README 说 nuScenes 与 CausVid 非商用；LoRA checkpoint 写在 `runs/…/checkpoint-03000.pt` 本地路径，**未见独立权重下载/发布页** | README 自述训练仅 951 clip×3000 step LoRA；已知瑕疵：路面标线每 0.8 s 闪、停车车辆偶有粘连、文字涂鸦；是研究集群实验，不是产品复现 |
| [waleedsworld/open-revisualizer](https://github.com/waleedsworld/open-revisualizer) | **14 / 2** | Argoverse 2 七环视 → 每场景离线 3DGS（1.5M 背景高斯+45 动态车）→ WebGL/three.js+Spark 实时浏览器回放 → 追车帧再过 **Difix3D+ one-step I2I** 填洞；蓝路径/箭头/游戏式 HUD 为合成层；**不是 feed-forward 车端模型** | 4090 上 splat 22 ms/帧；splat+I2I 在 512×288 约 +61 ms、960×544 约 +193 ms（作者自测）；离线每场景需训练；Argoverse 10.5 s、105 帧 | **代码 MIT**；Argoverse 演示数据 CC BY-NC-SA 4.0；Difix3D+ 生成层非商用；`gen/` 帧因此非商用 | README 自己写不是 Tesla 关联/认可、无 Tesla 软件/数据/画面；需要每场景优化，不是实时任意场景；最新 commit 2026-12-05 |

补充判断：

- open-reality-view 是本次检索中**热度最高、文档最完整**的独立“复刻”，但它明确走“显式 3D 世界重建 + 修复”的路线，与 Tesla 所描述的 “pixels-in-pixels-out、1B 扩散直接画” 在方法上相反。它的价值是**证明仅凭公开数据可做出“看似 Tesla Reality View”的可交互驾驶回放**，而不是证明 Tesla 怎么实现。
- mini-reality-view 用“3DGS + 视频扩散补全”，性能数字依赖 6 GPU 集群；其单卡实时版未完成。open-revisualizer 用“离线 3DGS + 浏览器 + 一步图像扩散”复现视觉与交互。二者都说明：**视觉上像不等于车端实时闭环可行**；pipeline 仍分别受 3DGS 每场景成本、扩散时延、内存与非商用许可限制。
- 三个项目都**不能运行在量产车 SoC 上、没有 UVE/驾驶特征输入、没有与 FSD 闭环**；不能把这几个当作 “Tesla 用/不用某技术” 的证据，也不能把 0.2 fps、10 fps 或某显卡毫秒数外推为 Tesla 车端性能。

### 4.2 官方论文代码与相邻一步/像素扩散仓库清单

| 仓库（角色） | ★ / fork | 实际发布 | 许可证 | 硬件/数据门槛 | 最新活动（访问时） | 关键提醒 |
| --- | ---: | --- | --- | --- | --- | --- |
| [XUjiayi777/DriveRender](https://github.com/XUjiayi777/DriveRender)（**论文官方**） | 58 / 3 | 代码+权重 12/18–19；4 个权重；RealityView 推理/streaming；11 例 Waymo 固定偏移数据；**无训练代码/完整数据** | 代码 Apache-2.0；权重未声明；数据 Waymo 非商用 | BF16 NVIDIA GPU；README 测过 PyTorch 2.10+CUDA 12.8；streaming 单/双卡示例 | 2026-12-19 | 未在 RealityView 数据规模训练，early preview；不是 Tesla |
| [NVlabs/AnyFlow](https://github.com/NVlabs/AnyFlow)（**论文官方**，1.0 与 [2.0](https://github.com/NVlabs/AnyFlow/tree/main/AnyFlow2.0)） | 639 / 32 | 1.0 于 2026-05-13；2.0 于 2026-12-03。2.0：代码、`dc-ai/AnyFlow2-LoRA-Collections`（Apache-2.0，HF）、AnyFlow2-Dataset（HF，Apache-2.0）、Gradio、ComfyUI、C++ 第三方 Tela | 仓库/官方 LoRA/数据集 Apache-2.0；各 base 模型另有条款 | 2.0 训练表 **16×GB200**：FLUX.1 约 3.4h、Wan2.1-14B 约 8h、H3 Ref2VA 约 53.6h（各配置迭代数不同，见 README）；需下载 FLUX/Wan/H3 等 base | 2026-12-08 | 覆盖 T2I/T2V/T2AV/Ref2VA、video world modeling、streaming generative rendering；**未检得独立第三方复现/独立测速**；Tela 是第三方推理引擎 |
| [byeongjun-park/FlashRender](https://github.com/byeongjun-park/FlashRender)（**论文官方**） | 19 / 1 | 三阶段训练代码（train.py / train_meanflow.py / train_onpolicy.py）+ 推理/评测；HF 3 份 `.safetensors`：Stage1 1.54 GB、Stage2 1.58 GB、Stage3 1.66 GB；`epoch_20`/`meanflow_epoch_20`/`onpolicy_epoch_5` | 代码 Apache-2.0；**HF 模型卡 Apache-2.0** | README 明写训练 **8 GPU**；数据需自行下 MultiCamVideo、SyncCamVideo 并抽特征；依赖 flash-attn、VGGT/ReDirector 等 | 2026-09-08 | 相机控制视频 retake，非驾驶；发布的是可训练参数子集（见 [render-world.md](render-world.md) 2.7）；低 star/下载量；未检得独立复现 |
| [lty2226262/GenOne](https://github.com/lty2226262/GenOne)（**论文官方**，原 GenOneView） | 18 / 0 | **只有 README**；徽章 “Checkpoints Coming Soon”；“Code and checkpoints are coming soon!”；计划 v2 用直接预测像素的 decoder 取代 Wan VAE latent | **未找到 LICENSE** | 无代码/权重可训练或推理；论文的 GPU 时数不能直接照搬 | 2026-12-08 | 旧链接 `lty2226262/GenOneView` 访问时 404；官方项目页 Code 现在指向 `GenOne`；不能把 “开源” 当既成事实 |
| [NVlabs/PixelDiT](https://github.com/NVlabs/PixelDiT)（**论文官方**，含 PixelDiT2） | 1036 / 80 | 2026-04 发训练/推理代码与预训练模型；HF `nvidia/PixelDiT-ImageNet`、`PixelDiT-1300M-1024px`、`PixelDiT2-ImageNet`、Comfy-Org 重打包；PixelDiT2 录 NeurIPS 2026 | **NVIDIA License (NSCLv1)**：仅非商业研究/评估；HF 权重 `license: other`（部分无声明） | 图像生成（ImageNet / 1.3B T2I 1024px），非视频/驾驶；训练与推理依赖按 README | 2026-10-16 | 商用需另授权；不能把 “CVPR Oral/NeurIPS” 当许可证；像素空间而非 latent |
| [ShoufaChen/PixelFlow](https://github.com/ShoufaChen/PixelFlow)（**论文官方**） | 324 / 20 | 代码、训练/采样；HF 权重 677M class-to-image、882M text-to-image | **MIT**（代码与 HF 权重均 MIT） | 图像生成；训练示例 8 GPU，依赖 flash-attn v2.7.4.post1 可选 | 2025-05-11 | 2025 年工作，更新停在 2025；没有视频/驾驶版本 |
| [Gsunshine/meanflow](https://github.com/Gsunshine/meanflow)（**论文官方**，MeanFlow） | 633 / 26 | 官方 **JAX** 代码；MF-B/4 checkpoint（Google Drive，README 报 FID 11.4）；另有 `Gsunshine/py-meanflow`（PyTorch CIFAR-10） | **MIT** | 代码在 **TPU** 上编写/测试；JAX；ImageNet latent 预处理 | 2026-03-13 | 不是视频/驾驶实现；“MeanFlow” 与 Tesla 的 “conditional mean-flow” 是否同一方法无证据 |
| [Lyy-iiis/imeanflow](https://github.com/Lyy-iiis/imeanflow)（**论文官方**，iMF） | 374 / 21 | 官方 JAX 代码 + PyTorch branch；HF `Lyy0725/iMF` 的 B/M/L/XL 的 inference/full checkpoints | **MIT**（代码；HF 未填 license） | JAX+TPU 编写/测试；ImageNet 256；PyTorch 需走 torch branch | 2026-02-19 | 仍是图像生成；Pixel MeanFlow (pMF) 在 `Lyy-iiis/pMF`，为 2026-02 后续 |
| [Enderfga/SolarRenderer](https://github.com/Enderfga/SolarRenderer)（相邻：流式少步参考渲染） | 460 / 19 | 代码、权重（HF）、可分享训练数据、208 例 benchmark；4-step LoRA + block-causal 流式版；AnyFlow 2.0 四步 LoRA 与训练代码 README 称 coming soon | 代码 Apache-2.0；**权重 MiniMax H3 Community License**（含 EU/UK/大韩民国/美国排除的区域限制）与 Acceptable Use；four-step LoRA 受同许可 | 从结构视频（greybox/semantic/skeleton/depth 等）到成片视频，MiniMax-H3 + 两个 LoRA；训练 8 GPU 节点；低显存 ComfyUI 可 16GB | 2026-12-04 | 不是驾驶世界模型或 Tesla 复现；权重区域限制与商用须注意；AnyFlow2 版本尚未发 |
| [Junchao-cs/SolarWM](https://github.com/Junchao-cs/SolarWM)（相邻：交互式世界模型） | 920 / 58 | 代码、权重集合、数据（1.43M clips）、训练与实时部署文档；9 月 3 日开源 SolarWM，9 月 13 日 SolarWM-H3 streaming/few-step，11 月 5 日 Memory | 代码 Apache-2.0；权重/骨干模型各有条款 | 视频世界模型；模型权重与数据另需按其许可 | 2026-12-07 | 可作实时世界模型参考，不是 Reality View；许可证要逐权重核对 |

（All star/fork counts read from GitHub page embedded JSON on 2026-12-20 around 23:20–23:35 CST. “最新活动” 是 `commits/<branch>.atom` 的最新 `<updated>`。GFM 表格中 `★` 用文本表示。）

**没有检得独立复现/独立评测，不等于不存在**；同时，官方 repo 的 star、demo、论文被会议接收都不能替代独立复现。本档只给出“截至访问日可下载状态”。AnyFlow 2.0 与 FlashRender 的新论文技术细节、自报表格和训练配方，以 [flow-family.md](flow-family.md) 与 [render-world.md](render-world.md) 为准。

### 4.3 AnyFlow 2.0 / Waypoint-2 / FlashRender 的独立评论现状

- **AnyFlow 2.0**：本次没有找到可信独立第三方复现或独立基准；能查到的第三方内容主要是 Hugging Face 官方 Space（Enderfga 维护）、官方 ComfyUI、第三方 `sfumato-ai/tela` 的 C++/CUDA 推理与权重重打包（README 自己列为 third-party）、以及中文聚合/区块链新闻的摘要。后者是转述，不是复测。**结论：只有官方宣称，独立验证缺位。**
- **Waypoint-2（Overworld）**：论文提出可分离因果扩散（SCD）做实时流式世界模型；同目录 [render-world.md](render-world.md) 已核查其官方项目页与 HF/Overworld 发布线，未看到可下载的 Waypoint-2 实现/权重；本档未再另找独立复现。不要用 “开源” 描述它，直到官方给出代码/权重。
- **FlashRender、GenOne**：同样没有检得独立复现；FlashRender 有完整代码/权重但门槛 8 GPU、声量小；GenOne 没有可跑的代码/权重。SolarRenderer 有 demo/benchmark 与数据，但仍属作者自报 benchmark，不是独立第三方复测。

---

## 5. NVIDIA DLSS 5：官方确认了什么，公共舆论争什么

### 5.1 官方时间线与可引事实（A，除注明外）

| 日期（2026） | 来源 | 可引事实 |
| --- | --- | --- |
| **03-16** | [NVIDIA GeForce News](https://www.nvidia.com/en-us/geforce/news/dlss5-breakthrough-in-visual-fidelity-for-games/)；[NVIDIA Newsroom 新闻稿](https://nvidianews.nvidia.com/news/nvidia-dlss-5-delivers-ai-powered-breakthrough-in-visual-fidelity-for-games) | 发布 DLSS 5： “real-time neural rendering model that infuses pixels with photoreal lighting and materials”；称是自 2018 实时光线追踪以来最重大图形突破；**输入是每帧的 color and motion vectors**；结果 “anchored to source 3D content”、deterministic、temporally stable；实时最高 4K；当年秋季推出；伙伴含 Bethesda、CAPCOM、Warner Bros. Games 等 |
| **03-17** | [BBC](https://www.bbc.com/news/articles/cdxg15eyv5ko)（Daniel Thomas） | 玩家/从业者反弹；评论者 Alex Donaldson 称环境 “massive glow-up” 但人物 “uncanny & weird”、担心艺术表达被挤压；Gunfire Games 概念美术 Jeff Talbot 称每张 DLSS 5 图都比原版更差、更没性格；也引了支持方（如 Vantage Studios 联合 CEO Charlie Guillemot 称更沉浸） |
| **03-17** | [TechPowerUp](https://www.techpowerup.com/347474/nvidia-ceo-claims-gamers-are-completely-wrong-about-dlss-5) | 黄仁勋回应批评者 “completely wrong”；报道称他强调这不是单纯后处理滤镜，而是 geometry-level 的生成控制 |
| **03-19** | [Notebookcheck](https://www.notebookcheck.net/Digital-Foundry-s-Alex-Battaglia-calls-DLSS-5-out-for-messing-with-artistic-vision-and-serious-ethical-concerns.1253527.0.html)（Fawad Murtaza） | 报道 Digital Foundry 的 Alex Battaglia 批评：DLSS 5 “trample on artistic vision in a very hardcore way”；称它似乎只拿到 motion vectors 等 2D 数据而非 3D 人脸扫描，因而有 “AI slop” 观感；并提出伦理担忧。**这是二手转述，且 “只拿 2D 数据” 与 NVIDIA 9 月说法有张力，应标争议而非定论** |
| **09-01（09-03 更新）** | [NVIDIA “DLSS 5 3D-Guided Neural Rendering Debuts in NBA 2K27”](https://www.nvidia.com/en-us/geforce/news/dlss-5-3d-guided-neural-rendering/) | **DLSS 5 正式可用**：NBA 2K27 先发，所有 GeForce RTX 50 系列 GPU 与 GeForce NOW；引入 **3D-Guided Neural Rendering**；用引擎渲染帧连同 “artist-designed geometry, textures, and lighting buffers” 做 “unyielding foundation”，DLSS 5 成为 “final rendering stage”；称模型训练时识别 “color, surface albedo, detailed lighting, and surface normals”； “strict one-frame-in, one-frame-out model”，逐帧确定、无时序漂移；称从 3 月双 RTX 5090 到单卡，6 个月 **5× 性能提升** |
| **09-03** | [TechSpot / Yahoo](https://tech.yahoo.com/gaming/articles/rpcs3-emulator-devs-slam-nvidia-121038370.html) | RPCS3 开发者在 DLSS 5 上线当天称其为 “AI-slop generator”，引语 “A few people are testing a leaked DLSS 5 DLL on our renderer. We have seen the slop it generates.” 并批评行业用超分/帧生成掩盖优化不足。属具名技术社区的尖锐批评，不是对照实验 |
| **10-13** | [NVIDIA “DLSS 5 Comes To Hogwarts Legacy & RTX Spark, Powered By 2X Faster Model”](https://www.nvidia.com/en-sg/geforce/news/dlss-5-faster-ai-model-hogwarts-legacy-rtx-spark-laptops/) | 3D-Guided 模型本周再快 **2×**；官方称整体较 3 月发布时 **10×**；NBA 2K27 10-16 获新模型；RTX Remix 10-23；Hogwarts Legacy 11-05（RTX 50、GeForce NOW、RTX Spark）；Where Winds Meet 之后；DLSS 5 与 DLSS Multi Frame Generation、Super Resolution 可同包使用 |
| **11-05** | 同上（计划日期） | Hogwarts Legacy 按计划支持 DLSS 5（以 NVIDIA 页面计划为准；本档未另查到延期公告） |

这些是“官方说了什么”的锚点：到 9 月已不是纸面发布而是可用的功能；但 **“5×/10× 性能提升”“保留艺术意图”“无闪烁/漂移” 都是 NVIDIA 自述**，本次没有独立实测。3 月官方只列 color+motion vectors；9 月文字把引擎几何/材质/光照缓冲说成基础，并说模型训练时识别 albedo/normals。**公开页面没有给出推理时每个 buffer 的完整绑定清单/精度/显存/延迟**，写技术细节时不要把 9 月的市场文字升级成“已完全公开的 API 规范”。

### 5.2 “神经渲染 vs 帧生成”：先把概念摆正

- **DLSS 5 是每帧内的 neural rendering（学习式最终渲染阶段）**：官方 9 月文说 strict one-frame-in, one-frame-out，不生成中间帧、不改变帧率；它做的是给已渲染帧补/重生 lighting、materials（发丝、皮肤 sub-surface scattering、布料、接触阴影等）。**它不是 DLSS Frame Generation / Multi Frame Generation**；后者是另一个 AI 模型，在两帧之间插帧。把“假帧”骂到 DLSS 5 头上，所指对象错了。
- **也不是传统后处理滤镜**：官方称它会用到引擎渲染帧里的几何/材质/光照缓冲、并在训练时识别 albedo/normals 等；3 月 CEO 也说 geometry-level generative control。不过，初始发布对外只列 color+motion vectors，给了评论者“只是 2D 后处理/美颜”的观感与论据；官方口径从 3 月到 9 月明显更“3D guided”。**是否真用了 artist 指定的逐资产控制、究竟哪些 buffer 参与，公开材料不足以让外部完全验证**；因此既不接受“只是 sharpen 滤镜”，也不把“geometry-level”当已独立审计。
- **和扩散/一步生成的关系**：我们读取的 NVIDIA 3 月首发、9 月 3D-guided 与 10 月性能文都**没有**把 DLSS 5 叫 diffusion，也没有披露 NFE/去噪步数；它确实属于“学习式神经渲染替代/增强手工渲染”，与“从噪声一步生成图像”的 pixel diffusion 是**思想相邻、技术不同**的路线。不能拿 DLSS 5 给 MeanFlow/pMF/DriveRender 作“一步扩散已商用”的证明，也不能反过来说“DLSS 5 就是扩散所以 Tesla mean-flow 一定是真的”。
- **公共舆论的合理部分**：BBC 的具名评论者、Notebookcheck 转述的 Battaglia、RPCS3 的开发者都指出同一类风险：模型会把人物/材质推向训练分布里“更主流/更光滑”的样子，从而改变艺术家设计的角色/氛围；即使分辨率更高也未必“更好”。这些是审美/创作控制/责任归属的合理担忧。NVIDIA 的“开发者可调、保留控制”是产品承诺；需要独立长期体验/对照来验证。**把批评者一概说成“不懂技术”或把支持者一概说成“被营销”都不成立。**
- **不宜引用的说法**：把 “AI-slop generator” 当定量结论；把 “NVIDIA 只输入一张截图 + motion vectors，完全没 3D 数据” 当已被官方确认（与 9 月材料矛盾，且 Battaglia 的转述说的是“似乎”）；把 5×/10× 当独立 benchmark；把 “Lumen/Unreal 等被替代” 当已发生事实（本次未核实）。

---

## 6. 直接回答用户那句“比如 Tesla 的技术人员自己的解读还有一些开源复现”

**“Tesla 技术人员自己的解读”**：

- **Ashok Elluswamy**（Tesla AI 负责人）对 RealityView 的公开原话只有 **“Produced end-to-end, pixels-in-pixels-out”**（[X, 2026-11-22 01:35 UTC](https://x.com/aelluswamy/status/2124315882021433716)），并转发 Rodeo Drive 实拍演示。这是最直接的“技术人员本人”解读，但非常短，不含架构细节。
- **Dilreet Raju**（Electrek 称在 Tesla AI silicon 团队）公开讲的是 v15 视觉编码器与 AI4 的 MFU 共同设计“一生中最难”；**不是**在解释 mean-flow/扩散渲染。中文媒体常把他写成“详解架构”的工程师，属于误引用。
- **Musk** 的 11 月 22 日长帖是实际技术信息量最大的来源，但他是 CEO、发在 X 上；应写成“Musk 称/披露”，不是“Tesla 工程师论文”。
- **官方口头/录像**：CVPR 2026 WAD keynote（Ashok，[YouTube 录像](https://www.youtube.com/watch?v=2V0ddkF1Svo)）谈 foundation models/world simulator，是 6 月的学术/会议材料，**不是 v15 RealityView 的架构发布**。截至 12 月 20 日，**没有 Tesla 官方 paper、技术 blog 或 benchmark 专门讲 RealityView**。

**“开源复现”**：

- **想跑“DriveRender 本身”**：官方 `XUjiayi777/DriveRender` 12 月 18–19 日已发代码、4 个权重与 `realityview` 的跟车/环绕/流式推理；但**没有训练代码/完整数据/许可明确的权重**，README 自认 RealityView 数据上未规模训练、early preview；不是 Tesla。参见 2.1–2.2。
- **想看“长得像 Tesla Reality View 的开源项目”**：`niconielsen32/open-reality-view`（242★，显式流式 3DGS、0.2 fps、非商用、自有修复权重未发，README 明说不是 Tesla 方法）是本次最完整的独立研究；`TarunTomar122/mini-reality-view`（23★，3DGS+CausVid+LoRA，6 GPU 10 fps，已暂停）和 `waleedsworld/open-revisualizer`（14★，离线 3DGS+Difix3D+ 浏览器；代码 MIT，Argoverse 数据 CC BY-NC-SA、生成层 Difix3D+ 非商用）是补充。三者均**非官方、非车端、非 Tesla 管线**。
- **想找一步/像素扩散的论文官方代码**：AnyFlow 2.0（代码+LoRA 权重/数据 Apache-2.0，16×GB200 训练）、FlashRender（三阶段训练+权重 Apache-2.0，8 GPU）、PixelDiT（代码/权重 NSCLv1 非商用）、PixelFlow/MeanFlow/iMF（MIT，偏图像/TPU）、GenOne（只有 README，代码/权重 “coming soon”）。具体链接与许可见 4.2。
- **DLSS 5**：闭源商业功能，没有可复现的开源模型；官方页面与舆论链接见 5.1；与 DriveRender/Tesla 不是同一技术对象。

---

## 7. 最值得保留的链接（按证明力）

| 目的 | 链接 | 等级/备注 |
| --- | --- | --- |
| DriveRender 官方仓库（当前发布状态） | https://github.com/XUjiayi777/DriveRender | A；代码+权重 12/18–19；训练代码 future |
| DriveRender 论文/版本/作者 | https://arxiv.org/abs/2611.40556 | A；v3 2026-12-02；HKUST + DeepRoute |
| DriveRender 权重 | https://huggingface.co/jxugl777/DriveRender | A；4 个 safetensors；license 未声明 |
| RealityView 社区复现（方法明确相反） | https://github.com/niconielsen32/open-reality-view | 独立社区，非 Tesla；242★ |
| Tesla 官方 v15 公告 | https://x.com/Tesla/status/2124222447855743019 | A；2026-11-21 19:24 UTC |
| Musk 技术长帖（条件 mean-flow/UVE/1B） | https://x.com/elonmusk/status/2124458557525397780 | A；2026-11-22 11:02 UTC；非同行评审 |
| Ashok “pixels-in-pixels-out” | https://x.com/aelluswamy/status/2124315882021433716 | A；Tesla AI 负责人；一句技术概括 |
| Tesla v15.0.1 发布说明（镜像） | https://www.fsddb.com/release-notes/2026.38.6.11 | 官方文字经镜像；含共享视觉编码器/互联网视频/Reality View |
| Tesla 世界模型背景（CVPR 2026 WAD 录像） | https://www.youtube.com/watch?v=2V0ddkF1Svo | 官方会议录像；非 RealityView 专题 |
| 最好的独立拆解（区分事实/猜测） | https://rancheng.github.io/no-game-engine/ | B；但 “MeanFlow one-call” 是其推断 |
| 已核实专利（背景） | https://patents.google.com/patent/WO2024073741A1/en | A；Tesla Inc，优先权 2022-09-30；非产品架构证据 |
| AnyFlow 官方（1.0+2.0） | https://github.com/NVlabs/AnyFlow | A；Apache-2.0；AnyFlow 2.0 2026-12-03 |
| FlashRender 官方 | https://github.com/byeongjun-park/FlashRender | A；Apache-2.0 代码+权重；8 GPU |
| GenOne 官方（旧名 GenOneView 404） | https://github.com/lty2226262/GenOne | A（仅 README）；无代码/权重 |
| PixelDiT 官方 | https://github.com/NVlabs/PixelDiT | A；NSCLv1 非商用 |
| PixelFlow 官方 | https://github.com/ShoufaChen/PixelFlow | A；MIT |
| MeanFlow 官方 | https://github.com/Gsunshine/meanflow | A；MIT，JAX/TPU |
| iMF 官方 | https://github.com/Lyy-iiis/imeanflow | A；MIT，JAX/PyTorch，TPU |
| DLSS 5 首发（3 月） | https://www.nvidia.com/en-us/geforce/news/dlss5-breakthrough-in-visual-fidelity-for-games/ | A；color+motion vectors 等 |
| DLSS 5 3D-Guided 上线（9 月） | https://www.nvidia.com/en-us/geforce/news/dlss-5-3d-guided-neural-rendering/ | A；NBA 2K27，缓冲区/one-frame 说明 |
| DLSS 5 2×/10×（10 月） | https://www.nvidia.com/en-sg/geforce/news/dlss-5-faster-ai-model-hogwarts-legacy-rtx-spark-laptops/ | A；官方自报性能 |
| DLSS 5 反弹（3 月） | https://www.bbc.com/news/articles/cdxg15eyv5ko | B；具名评论者/美术 |
| DLSS 5 争议（9 月上线日） | https://tech.yahoo.com/gaming/articles/rpcs3-emulator-devs-slam-nvidia-121038370.html | B；RPCS3 开发者，非对照实验 |

---

## 8. 未决清单（复访时优先核这些）

1. **DriveRender 训练代码/数据构建工具** 是否如 README 承诺发布；若发布，核对 3-stage 蒸馏是否齐全、权重许可证有没有补模型卡、`1.3b_4step` 是否回归、`RealityView` 是否从 demo 名变成有真实数据训练。持续看 Issue/commits；本档快照基于 12 月 20 日。
2. **Tesla 是否发表专门技术说明/论文/benchmark**；Musk 所述 step 数/目标函数/参数计数是否有第三方测量。核实 “上一代世界模型 → 车内版本” 是否官称蒸馏、UVE 是否与车队数据联合训练、计划中的 feature-interleaving 35% 降延迟是否真的部署。
3. **三个社区复现的后续**：open-reality-view 的 RV-Fix 权重/速度许可是否发布、是否能 18 Hz；mini-reality-view 单卡实时是否完成；open-revisualizer 的 feed-forward decoder 是否落地。“视觉像”与“车端可运行”之间差多少，需要统一口径实测。
4. **AnyFlow 2.0 / FlashRender / GenOne / SolarRenderer**：独立第三方复现/复测何时出现；GenOne 代码/权重与许可证；SolarRenderer 权重的地域限制与 AnyFlow2 LoRA 发布；Waypoint-2 是否开源。
5. **DLSS 5**：独立画质/延迟/美术控制对照；3D-guided 模型推理时究竟用了哪些 buffer；不同游戏里的实际效果是否一致；NVIDIA 10× 说法的基准口径。
6. **X 原文的可归档性**：当前依赖 fxtwitter 镜像与多个独立全文引用；若需要正式出版，建议补 x.com 原帖链接、UTC 时间戳与网页存档。Tesla 发布说明最好补官方 tesla.com 页面存档（本机 403）。

---

### 本地证据（均在 `docs/training-special/sources/ecosystem/`）

- `x_post_tesla_official.json`、`x_post_musk_realityview_explainer.json`、`x_post_ashok_elluswamy.json`；全文另见 `x_posts_extracted_verbatim.txt`
- `tesla_release_notes_v15_0_1_excerpt.txt`（fsddb 镜像的 v15.0.1 原文摘录）；`independent_commentary_extracts.txt`（Electrek、KOCPC、Ran Cheng、Bilawal Sidhu、钛媒体、36Kr、BBC、TechPowerUp、Notebookcheck、RPCS3 的具名短引）
- `dlss_official_extracts.txt`（四篇 NVIDIA 官方 DLSS 文章的相关段落），原始 HTML 亦在同目录
- `github_driverender_readme.md`、`github_driverender_commits.atom`、`github_driverender_issue1.html`、`arxiv_2611.40556_abs.html`、`hf_driverender_*`（模型/数据集 API/tree/README）
- 各仓库 raw `README.md` 快照：`github_*_readme.md`；提交流：`commits_*.atom`、`releases_*.atom`
- 专利：`patent_WO2024073741A1_excerpt.txt`（原始 HTML 亦保留）
