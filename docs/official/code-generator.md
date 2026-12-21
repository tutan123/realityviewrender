# DriveRender 官方生成器 / 推理源码逐行审计（task-7）

> 审计对象：`F:\AgenticRobot\driverender_github\DriveRender-official`（outer HEAD `1179cbd`，父提交 `5606c4d`）。
> 方法：只做静态源码精读 + 本地数组/哈希检查；未联网、未调用模型 API、未运行模型权重。
> 规范引用根：`driverender/<mod>:<lines>` 相对包根 `P = F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender`。
> `README.md:<lines>`、`realityview/...:<lines>`、`preprocess/...:<lines>`、`tests/...:<lines>` 也相对 `P`。
> `paper.txt:<lines>` 是 `F:\AgenticRobot\DriveRender\paper.txt`（本地 `paper.pdf` 的文本提取，**不是**官方 repo 文件，只用于“论文 vs 代码”对照）；`assets/tree.json`、`assets/repo.json` 是本地 HF 元数据快照，也**不是**官方源码。

---

## 0. 先定口径：哪一份才是“实际被 import 的代码”

### 0.1 副本实况（已用 SHA-256 逐文件比对）

- 入口 `inference.py:4` 明确 `from driverender.cli import main`；`pyproject.toml:30-32` 注册 `driverender = "driverender.cli:main"`，`pyproject.toml:37-39` 打包 `driverender* / preprocess* / realityview*`。
- 本机 Windows 大小写不敏感，outer tracked 的 `driverender/...` 与嵌套 clone 目录 `DriveRender/` 合并落盘：所以会同时看到
  - `DriveRender-official/DriveRender/<mod>.py`（outer tracked 包文件的落点；同一路径也可写作 `DriveRender-official/driverender/<mod>.py`），以及
  - `DriveRender-official/DriveRender/driverender/<mod>.py`（嵌套 clone 的 tracked 包）。
- 已比对（full SHA-256，前 16 hex 展示）：
  | 文件 | SHA-256 前缀 | 根层副本 vs `driverender/` 副本 |
  | --- | --- | --- |
  | `rollout.py` | `9926EB7D1DCB4483` | 相同 |
  | `cli.py` | `63A75E7D8E59CD71` | 相同 |
  | `loading.py` | `33440FCB507A2A9C` | 相同 |
  | `dataset.py` | `584654F39A0F3F74` | 相同 |
  | `streaming.py` | `234ECF857F5D7979` | 相同 |
  | `inference_cache.py` | `D4F6AFD0626FBE7D` | 相同 |
  | `acceleration.py` | `C518D3DF8925BE42` | 相同 |
  | `assets.py` | `E0711445EF3C3886` | 相同 |
  | `attention.py` | `20107F24399995F0` | 相同 |
  | `diffusion/flow_match.py` | `F6DC07AE26C339CA` | 相同 |
  | `pipelines/wan_video_driverender.py` | `C84C8AE3DE110A9B` | 相同 |
  | `models/wan_video_dit.py` | `99ED3A3C51407F64` | 相同 |
  | `models/fused_rope.py` | `F48F1543D1B3E7D6` | 相同 |
  | `models/latent_encoder.py` | `9644A2AD97D21A7E` | 相同 |
  | `models/wan_video_vae.py` | `53D22354EB43610E` | 相同 |
  | `models/wan_video_text_encoder.py` | `19AC4409ACD063F0` | 相同 |
  | `configs/model_configs.py` | `EE53E46378CED733` | 相同 |
  | `configs/driverender.yaml` | `AF35BADC6C50DA10` | 相同 |
  | `configs/models.json` | `B24A7620A679A6F0` | 相同 |
  | `inference.py` / `README.md` / `pyproject.toml` | — | 相同 |
- 另外把 `DriveRender` 根下 28 个与包内同名的文件逐字节比对：**0 个差异**。因此**重复不是语义差异**。
- 结论：`driverender/<mod>:line` 可直接对照 `DriveRender-official/DriveRender/driverender/<mod>`（内层 clone）和 `DriveRender-official/DriveRender/<mod>`（outer 落点）阅读，三者文本/行号相同。`inference.py` 在两处都存在且字节相同，从任一仓库根运行都会导入同名 `driverender` 包；因内容同 SHA，本档所有判断与实际选中哪份副本无关。根目录里直接放着的 `cli.py` 等若被当顶层模块 import 会因相对导入失败，不是独立入口，不应另算一种行为。

### 0.2 本任务里几个“名字”与真实符号的对应

| 任务用语 | 官方代码实际符号 / 位置 | 说明 |
| --- | --- | --- |
| `VideoDataset` | 无此类；`dataset.py:16-31` `FrameSequence`，`dataset.py:45-136` `inspect_input`，`dataset.py:161-195` `load_sample` | 数据是“已投影/已打包的目录 + 懒加载帧序列”，不是 torch Dataset |
| `generate_stream` | 无此函数；`rollout.py:82-121` `generate` + `rollout.py:125-227` `generate_windows` 流式逐窗写入 | 生成器主体 |
| `rollout generate` | `generate()` 内部只准备 refs/context，然后调 `generate_windows()` | 真正按窗口循环在 `generate_windows` |
| RealityView 流式入口 | `realityview/streaming/__main__.py:64-93` → `pipeline.py:142-155` `run()` → `pipeline.py:112-139` `generate()` → 直接调 `generate_windows`（不经 `rollout.generate`） | 现场重建投影 + 生成 |

---

## 1. 结论速览（可先读）

1. **发布的是纯推理/加速版学生模型**。全 repo 无优化器、无 loss、无 backward、无 teacher/auxiliary denoiser、无训练/蒸馏脚本；`README.md:34` 明说“training code … future update”。论文 Eq.3（联合文本-几何 guidance 蒸馏）、Eq.9（PSR 速度目标）、Eq.10（几何锚定 rollout DMD）在代码中**均无实现**；代码里的 `--sampler dmd` 只是**推理采样器**（`diffusion/flow_match.py:19-26` 的 `clean = x-σv` + 重新加噪），不是 Eq.10 的分布匹配训练（详见 §11）。
2. 两条推理主链：
   - **Waymo lane-change（有参考帧/有源视频）**：`inference.py` → `driverender.cli:main` → `inspect_input/validate_case` → `load_sample` → `rollout.generate` → `generate_windows` → `DriveRenderPipeline.forward` → `WanModel.denoise` × steps → `FlowMatchScheduler.step` → `WanVideoVAE.streaming_decode` → `imageio` writer。此分支有 `history_video=frames_src`，每窗随机选 **2 张源帧**作为 reference，并用 `source_cam_c2w` 的 Plücker rays；有 `run.json`。
   - **RealityView（无源视频/无 reference）**：`python -m realityview.inference`（已准备好的目录）或 `python -m realityview.streaming`（现算投影缓存）。`history_video=None`、`source_cam_c2w=None`，**references 数为 0**；固定 prompt；可开 prompt/point 推理缓存与 VAE CUDA Graph。`generate_windows` 的窗口、VAE 流式缓存、writer 与 lane-change 共用。
3. **窗口**：`window_plan(num_frames, window_latents=5)`。输入 N 帧 → 潜帧数 `ceil((N+3)/4)`；首窗 5 个潜帧且 `include_head=True` → **1+4×4=17 帧**；续窗 5 个潜帧（无 head）→ **5×4=20 帧**；尾窗可只有 r 个潜帧（4r 帧）。首窗 5 个潜帧的像素范围 `p=[0,17)`；续窗 `[17,37)`、`[37,57)`…。`sampler=="euler" 且 history_video is None` 时把**最后一个窗口补满**到 5 个潜帧（20 帧输入，丢多余输出），其它情况尾窗按实数截断（只多读 ≤3 个 padding 帧）。默认 1.3B=euler、14B=dmd。
4. **DiT 四流 token 顺序**（默认 `use_history_stream=True`）：`[history(3 latents) | noisy target(f) | point-cloud geometry(f) | references(n_ref)]`；每流先 patchify 成 5×30×52=7800 tokens（f=5 时每流），总长 `(3+2f+n_ref)×1560`。目标/几何共享时间位置 `H..H+f-1`；history 为 `0..H-1`；references 为 `H+f+8+4i`（8、4 与论文 Eq.8 一致）。相机 Plücker 6 维/ token 在**每个 block 的 self-attention 之前**经 `cam_encoder(Linear 6→dim)` 加到归一化 token 上；history 槽位用全零相机。文本 512 tokens 做 cross-attention（K/V 预先算一次全 clip 复用）。默认配置 `use_source_masks=false`，只有 point-cloud 流加 `alpha`+`motion` mask token。
5. **速度只对目标 token 输出**：最后一层 block 在 self-attn 里算完整 K/V 但只对 target 段取 Q（`output_slice`），随后残差/文本/FFN/head 都只作用 target；head 输出 `16×64` 后 unpatchify 回 `(1,16,f,60,104)`。采样器只更新 `x`，条件窗口在所有 step 固定。
6. **流式 VAE**：3D 因果卷积缓存每层最近 2 个时间帧；首窗 `include_head=True` 把第 0 帧单独编码为 1 个潜帧、之后每 4 帧 1 个潜帧；解码器缓存态下第 1 个潜帧→1 帧，之后每个潜帧→4 帧（合计 `4L-3`；续窗每次 `4L`）。空间 8×（480×832→60×104），时间 4×（1+4k），潜通道 16；Wan VAE `dim=96`，LightVAE `dim=24`（latent scale 常量与 layout 不变）。VAE encoder/decoder 特征缓存分开；`generate_windows` 开始/结束 `pipe.vae.clear_cache()`，窗口之间保留同一个 VAE 对象里的缓存。
7. **权重/配置**：`configs/models.json` 给出 14B 1/2/4-step（默认 dmd）与 1.3B 2/4-step（默认 euler）；`DIT_CONFIGS` 给出 1.3B dim1536/ffn8960/heads12/layers30 与 14B dim5120/ffn13824/heads40/layers40。`loading.student_config` 从 `patch_embedding.weight.shape[0]` 推 dim 再选配置，strict load。默认 dtype BF16、必须 NVIDIA CUDA+BF16。

---

## 2. 推理调用链：入口 → 输入输出 → 前提

### 2.1 lane-change（Waymo shifts，`python inference.py ...`）

| 步 | 代码 | 输入 → 输出 / 行为 | 前提 / 失败条件 |
| --- | --- | --- | --- |
| 0 | `inference.py:1-7` | CLI 薄包装 `from driverender.cli import main` → `main()` | 可 import `driverender`（安装 `pip install -e .` 或 cwd 在 repo root） |
| 1 | `driverender/cli.py:206-242` `main` | `--cases PATH` 或 `--shift-m {-4,-3,3,4}` 二选一（required）；`--scene` 过滤；读 manifest `["cases"]`；`--shift-m` 再过滤 `c["shift_m"]` | 默认 manifest `EXAMPLES_DIR/shift_{abs(shift_m)}m.json`（`cli.py:12-13`，`cli.py:226`）；manifest 文件必须存在（229-230）；`--shift-m` 只接受 ±3/±4（217-219） |
| 2 | `cli.py:151-186` `parse_generation_args/resolve_model` | `--model/--model-size` 可选，`--steps` **required** choices `{1,2,4}`；`--checkpoint` 若文件名命中 `CHECKPOINTS`（basename 小写）则核对 model/steps 冲突；自定义文件名必须显式 `--model`；缺省 sampler 取 models.json，缺省 output=`outputs/driverender/{model}_{steps}step`，缺省 checkpoint=`checkpoints/<filename>`，缺省 `wan_dir=default_wan_dir(model,args.vae)` | seed ∈ [0,2^32)（157-158）；`CHECKPOINTS` 由 `models.json` 构造（`cli.py:15-20`） |
| 3 | `cli.py:23-120` `add_generation_options` | 参数：`--sampler {dmd,euler}`（覆盖默认）、`--wan-dir`、`--output`、`--seed`(0)、`--attention-backend auto`、`--fused-rope/--no-fused-rope`(True)、`--compile-dit`(True)、`--dit-cuda-graph`(True)、`--vae-cuda-graph`(None)、`--vae-channels-last`(None)、`--inference-cache`(True)、`--inference-cache-dir .cache/driverender`、`--vae {wan,light-decoder,light}`(wan)、`--light-vae-path checkpoints/lightvaew2_1.safetensors`、`--overwrite` | data 参数 `--data-root data/waymo_shifts`、`--device cuda:0`、`--max-frames 0`、`--dry-run` 在 `cli.py:188-203` |
| 4 | `cli.py:245-275` `run_cases` 校验段 | 每个 case：`id` 非空且 basename==id 且非 `.`/`..`（256-258）；`folder=data_root/input_dir` 必须存在（259-266）；`info=inspect_input(folder,max_frames)` → `validate_case(case,info["meta"])`；打印 frames；`--dry-run` 在此 return（271-275） | `--max-frames` 必须为 0 或 ≥17（248-249）；cases 非空、id 唯一（250-253）；不加载 torch/CUDA/权重（271-275） |
| 5 | `cli.py:276-309` | import imageio/torch；要求 CUDA 可用、device 以 `cuda` 开头、`torch.cuda.is_bf16_supported()` 且 torch 版本不含 `ppu`（281-291）；checkpoint 存在（292-293）；读 `--config` YAML（294）；检查输出已存在且无 `--overwrite`（295-302）；`realityview=all(case.type in REALITYVIEW_TYPES)` → 对 shifts 为 False → `fixed_prompt=None`；`pipe=load_generation_pipeline(args,config,device,fixed_prompt=...)`（131-148, 304-309） | `torch.cuda.set_device`（287）；`args.checkpoint` 必须为文件（292） |
| 6 | `cli.py:310-328` | 对每个 case：`torch.manual_seed(args.seed)`；建输出目录；`generated.partial.mp4` 用 `imageio.get_writer(str, fps=10, quality=9, macro_block_size=1)`；`info=inspect_input`，`sample=load_sample(info)`；`result=generate(pipe, sample, info["prompt"], steps, sampler, seed, writer)`；完成后 `replace(dest/"generated.mp4")` | writer 在 `with` 内关闭后才 rename；异常时 partial 文件保留、正式文件不出现 |
| 7 | `cli.py:329-350` | 非 RealityView case 写 `run.json`：`result.update(project="DriveRender", model="DriveRender-{MODEL}-{steps}step", case, prompt, steps, sampler, seed, fps=10, height=480, width=832, checkpoint=abs, wan_dir=abs, config, attention_backend, vae, light_vae_path, fused_rope, compile_dit, dit_cuda_graph)` | RealityView case 直接 `continue`，**不写 run.json**（329-330） |

**`rollout.generate` 的输入与内部顺序**（`driverender/rollout.py:82-121`）：

- 输入：`pipe`、`sample`（`load_sample` 的 dict）、`prompt: str`、`steps:int`、`sampler:str`、`seed:int`、`writer`（只需要 `.append_data`）。
- 固定 `height,width=480,832`（84）；`frame_count=len(sample["point_cloud_video"])`（85）。
- `windows=window_plan(frame_count, pad_last_window = sampler=="euler" and sample["history_video"] is None)`（87-90）。
- `rng=random.Random(seed)`（91）；逐窗抽 reference 帧号（93-98；仅 `history_video is not None`），见 §4.3。
- `context=pipe.encode_prompt(prompt)`（99）→ `(1,512,4096)` bf16（CPU 缓存/或设备 tensor）。
- 在开 PC 流式 VAE cache **之前**逐窗 `encode_references(...)`（100-104）：每窗返回 `(ref_latents (1,16,2,60,104), ref_rays (1,3120,6))` 或 `(None,None)`。
- 调 `generate_windows(..., prefetch=True, point_paths=getattr(sample["point_cloud_video"],"paths",None))`（106-119）并附 `result["reference_indices"]=indices`（120）。

**`generate_windows` 的输入/输出**（`rollout.py:125-227`）：

- 输入：`pipe, frame_count, windows, get_window(p0,p1)->(rgb,alpha,motion,intrinsics,targets), context, steps, sampler, seed, writer, *, references=None, prefetch=False, point_paths=None`。
- 初始化 `history=None, written=0`（142）；`text_kv=pipe.dit.prepare_text(context) if context is not None else None`（143，全 clip 一次）；`cache=PointCache(pipe.point_cache,point_paths,windows) if point_paths and pipe.point_cache else None`（144-148）；`pipe.vae.clear_cache()`（149）；`reader=ThreadPoolExecutor(max_workers=1)` 仅当 `prefetch and len(windows)>1`（150-152）。
- 循环每个 `(z0,z1,p0,p1)`（155-212）：
  1. `first=index==0`；取本窗 `(rgb,alpha,motion,intrinsics,targets)`，若后台已 submit 下一窗则用 `pending.result()`；若还有下一窗则 `reader.submit(get_window,*windows[index+1][2:])`（156-161）。预取只提前计算**下一窗的 prepared_window**（读图/切片），不碰模型。
  2. point latents：若 `cache.latents is not None` 切片 `cache.latents[:,:,z0:z1]` 到 device；否则 `points=pipe.vae.streaming_encode(video_tensor(rgb,pipe), include_head=first)`（162-167）。`video_tensor`（`streaming.py:7-12`）把 uint8 RGB `(F,480,832,3)` 转 `(1,3,F,480,832)`、BF16、`pixels*(2/255)-1`。
  3. camera：`poses=slice(0 if first else 3, None, 4)`；`camera=camera_tokens(pipe,intrinsics[poses],targets[poses],480,832,pipe.device)`（168-177）→ `(1,F_lat*1560,6)` bf16。见 §4.4。
  4. `ref_latents,ref_rays = references[index] if references else (None,None)`（178）。
  5. `output=pipe(points=points,alpha=alpha,motion=motion,history=history,camera=camera,references=ref_latents,reference_camera=ref_rays,text_kv=text_kv,seed=seed,steps=steps,sampler=sampler)`（179-191）→ `(1,16,z1-z0,60,104)` bf16。
  6. `history=output[:,:,-3:]`（192）→ 下一窗的 history（3 个潜帧、全部 16 通道）。
  7. decode：`valid=min(p1,frame_count)-p0`；`head=3 if first else 0`；`groups=(valid+head+3)//4`；`decoded=pipe.vae.streaming_decode(output[:,:,:groups])`；`expected=groups*4-head`；校验 `decoded.shape[2]==expected`；只把 `decoded[:,:,:valid]` 经 `video_frames`（`streaming.py:15-17`：`(decoded[0].clamp(-1,1)+1)*255/2` → permute→ CPU uint8 numpy `(F,480,832,3)`）逐帧 `writer.append_data`，`written+=1`（193-206）。**丢弃** `output` 里只对应 padding 的潜帧组/帧，不写 padding 输出。
  8. 若 cache 是 miss（`cache.latents is None`）则 `cache.chunks.append(points.cpu())`（207-208）；打印进度（209-212）。
- `finally`：关闭 reader（`cancel_futures=True`）、`pipe.vae.clear_cache()`（213-216）。
- 断言 `written==frame_count`（217-218）；cache 重建完整后 `cache.finish()`（219-220）。
- 返回 `dict(frames=written, padded_input_frames=windows[-1][3]-frame_count, windows=len(windows), denoiser_calls=len(windows)*steps, scheduler_timesteps=pipe.scheduler.timesteps.tolist())`（221-227）。

### 2.2 RealityView 已准备目录（`python -m realityview.inference`）

- 入口 `realityview/inference.py:10-46`：`add_options(parser, allow_input_dir=True)` + `add_prepared_options` → `parse_generation_args` → `configuration`。
- 两种 case 来源：
  - `--example` / `--input-dir` / YAML `prepared_inputs`：`cfg["prepared_inputs"]` 为目录列表 → case `dict(id=f"{folder.parent.name}_{folder.name}", input_dir=folder.resolve(), scene=folder.name, type="realityview")`（17-27）。`--example` 是 `realityview/examples/argoverse2/161_preview`（`realityview/config.py:151-157`），17 帧（`tests/test_realityview_inference.py:26-29`）。
  - 否则按源数据配置：scene 解析后 case `id=f"{path}_{prefix}{scene}_{root.name}"`, `input_dir=input_root(cfg)/scene`, `type=CASE_TYPES[path]` (`orbit→orbit360`, `follow→follow`，`realityview/config.py:15`)，`num_frames=frame_count(cfg)`（`realityview/inference.py:28-45`）。这种“准备后目录”也由 `realityview.prepare` 生成，内容格式见 §3.2。
- 都进入 `run_cases(parser,args,cases)`（`cli.py:245-350`）。`realityview=all(...)` 为 True → `fixed_prompt=infos[0]["prompt"]`（`cli.py:303-309`），即固定 `PROMPT`（`dataset.py:122-124`）→ `load_pipeline` 中 `cache_enabled=True`（若 `--inference-cache` 开且 cache_dir 非 None）、VAE flags 默认开（§9）。
- 输出：`<output>/<case_id>/generated.mp4`（partial 后 rename），无 `run.json`。

### 2.3 RealityView 在线流式（`python -m realityview.streaming`）

- 入口 `realityview/streaming/__main__.py:64-93`：`build_parser`（13-61）用 `add_options(parser,single_frame=True)`（隐含 `temporal_mode="causal", history_frames=0, hole_mode=None`，`realityview/config.py:176-178`）+ `add_generation_options`；`parse_generation_args`；`configuration`；`cfg["coverage_warping"]=False`（71）。
- `StreamPlan(args,cfg,scene_label)`（`realityview/streaming/plan.py:18-41`）：`count=frame_count(cfg)`（YAML `num_frames` 或缺省 80，≥17，`realityview/config.py:69-73`）；`windows=window_plan(self.count, pad_last_window=args.sampler=="euler")`（23）；输出路径 `args.output/"streaming"/dataset/scene_label/f"{trajectory}_f{count}_single_rope_graph"/"generated.mp4"`（26-29）；每个窗口的真实投影区间 `Projection(start, stop=min(end,count), path=<cache>/<start:06d>-<stop:06d>.npz)`（32-36）；缺哪个窗口的 npz 就列入 `missing`（37-41）。
- `--cache-only` 缺窗报错（75-77）；`--dry-run` 打印（78-86）不写文件、不加载权重；已存在输出且无 `--overwrite` 报错（87-88）。
- `pipeline.run`（`realityview/streaming/pipeline.py:142-155`）：`validate_runtime` → `torch.manual_seed(seed)` → 在 `dest.parent` 的 `TemporaryDirectory` 里写 `movie` → `with window_source(args,cfg,plan) as source: generate(args,cfg,plan,source,movie)` → 全部成功才 `movie.replace(dest)`。
- `validate_runtime`（`pipeline.py:41-73`）：CUDA required；检查 generation/reconstruction 设备 BF16；读默认模型 yaml；`model_assets` 校验（`use_text=not disable_text_cross_attn`）；checkpoint 必须存在；若需现算再加 vehicle GLB 与 `pi3x_model/model.safetensors` 存在检查（65-72）。
- `window_source`（`pipeline.py:76-109`）：若 `plan.missing` 为空 → `ProjectedWindows(plan)` 直接读 npz（79-81）；否则 `mp.get_context("spawn").Process(target=reconstruct,args=(cfg,scene,tuple(missing.values()),reconstruction_device,projection_workers,queue))` 启动 Pi3X 重建工作进程（83-101）。`ProjectedWindows.__call__(start,stop)` 等待正在重建的窗口通知后 `read_window(path,start,stop,plan.count)`（`pipeline.py:16-38`；`cache.py:40-79`：校验形状/dtype/有限性/`dynamic⊆alpha`，尾部 stop>count 时用 `idx=min(arange,length-1)` 补最后一帧）。窗口按计划区间 `[start,min(end,count))` 做实数据，padding 只在读取时补。
- `pipeline.generate`（`pipeline.py:112-139`）：`pipe=load_generation_pipeline(args,config,generation_device,fixed_prompt=PROMPT)`；`context=pipe.encode_prompt(PROMPT)`；`imageio.get_writer(fps=10,quality=9,macro_block_size=1)`；`generate_windows(pipe,plan.count,plan.windows,source,context,steps,sampler,seed,writer,prefetch=not plan.missing, point_paths=[window.path for window in plan.projections.values()])`。这份 `point_paths` 是**投影窗口 npz** 的路径列表，PointCache 键由这些文件指纹与 windows 决定。
- 重建（`realityview/streaming/reconstruction.py`）：`GraphPi3X` 包住 Pi3X；每时间戳独立 `predict_frames(..., independent=True)`（25-42，逐 t 单独窗口）；`Projector` 用 `projection_stream(...,independent=True)`（45-76）：`targets=(inv(targets[0])@targets).astype(float32)`、`intrinsics=float32`（61-62）；`render.composite` 把 sedan 车模型 layer 与投影结果合成，得到 `rgb, alpha=ok|visible, motion=(dynamic&ok)|visible`（`render.py:154-163`），因此 RealityView 的 `motion/dynamic` 掩码主要就是**可见的自车（ego vehicle）像素**（测试 `tests/test_realityview_streaming.py:121-141`；`reconstruction.py:46` 注释 "mark only the visible ego vehicle as moving"）。`write_window` 把 `(rgb uint8 (L,480,832,3), alpha/dynamic packbits, intrinsics float (L,4), poses float (L,4,4))` 一次原子写入（`cache.py:82-95`）。流式模式 `coverage_warping=False`、`history_frames=0`（`realityview/streaming/__main__.py:70-71`，`config.py:176-178`）→ `prepare.projection_stream` 只投当前帧（`prepare.py:25-64`），`render.project` 不做跨帧补洞（`render.py:137-149`）。

### 2.4 README 的推理命令 / 权重入口

- README `156-173`：lane-change 示例 `python inference.py --shift-m -3 --scene 001 --model 14b --steps 1`、`... --shift-m 4 --scene 139 --model 14b --steps 1`；批量 `--cases examples/shift_3m.json --model 14b --steps 1 --output outputs/driverender/14b_1step_3m`；输出 `<output>/<case_id>/generated.mp4`+`run.json`，默认 `outputs/driverender/14b_<steps>step/`。README `156` 说 14B 支持 1/2/4 steps。
- README `199-204`：RealityView 例子 `python -m realityview.inference --config realityview/config/examples.yaml --scene 161 --model 1.3b --steps 2`；四个例子 161/353/000/001。
- README `216-262`：streaming 两例 `--scene 161 --trajectory follow --align-lidar --num-frames 159 --model 1.3b --steps 2 --reconstruction-device cuda:0 --generation-device cuda:0/1 --cache-dir ... --output ... --overwrite`；输出 `.../streaming/argoverse2/161/follow_f159_single_rope_graph/generated.mp4`；快速测试 `--num-frames 17` 或 `--dry-run`。
- 权重下载/共享文件见 §8；RealityView 车模型见 §3.2。

### 2.5 每个入口的前提 / 缓存一览

| 入口 | 数据前提 | 权重/模型前提 | 文本 embedding | 车辆/缓存 |
| --- | --- | --- | --- | --- |
| `inference.py` shifts | `--data-root` 下 `case["input_dir"]`：`meta.json`、`frames_src/`、`frames_pc/`、`masks.npz`、`camera_pose.npz`；≥17 帧、480×832；`shift_x≈shift_m`、scene/camera 匹配（`dataset.py:45-158`） | `--checkpoint`（默认 `checkpoints/{models.json文件名}`）；`--wan-dir` 下 `Wan2.1_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth`、`google/umt5-xxl/{tokenizer_config.json,spiece.model}`（`assets.py:12-18,33-45`）；可选 LightVAE 文件 | 每次 run 即时 UMT5 编码 case prompt；`fixed_prompt=None` → **不启用** prompt/point 推理缓存、VAE graph/channels_last 默认关 | 无车模型；`references` 2 张/窗从 `frames_src` VAE encode；`.cache` 不启用 |
| `realityview.inference` prepared | 目录：`frames_pc/*.png`（0..count-1 连续）、`masks.npz`、`camera_pose.npz`；无 meta.json 也可（用 masks["shape"] 合成）；`prompt` 被强制为固定 `PROMPT` | 同上 + `--vae light*` 时 LightVAE 文件 | 固定 prompt；`fixed_prompt` 非 None → prompt cache/point cache 可用（如果 `--inference-cache-dir`） | 不加载车模型；references=0；默认开 VAE CUDA Graph + channels-last（fixed_prompt 非 None，`loading.py:95-99`） |
| `realityview.streaming` | 由 YAML raw/processed 数据重建；每窗投影 npz 缓存（可 `--cache-only`）；`count≥17`、默认 80 | + Pi3X 权重、sedan.glb（只重建/离线准备需要）；`validate_runtime` 检查 | 固定 prompt | 投影缓存 + prompt/point 推理缓存（fixed_prompt）；PointCache 键含投影 npz 文件指纹；默认 VAE graph/channels_last 开 |
| `preprocess/cli` / `preprocess/*` / `realityview.prepare` | 原始 Waymo/nuScenes/PandaSet/AV2 数据；`prepare_cases.py` 只复制已准备 bundle | 准备期用 Pi3X、GMOS、SAM2、GLB 等；**不是**生成器推理必需 | — | 训练用数据生成脚本不在此 repo（README:34） |

---

## 3. 数据约定、目录、元数据、张量与 prompt

### 3.1 lane-change 已准备输入（Waymo shifts bundle）

由 `preprocess/prepare_cases.py` 生成/校验（只复制 prepared bundle，不做重投影）：

- 目录（每个 case）：`<data-root>/<case.input_dir>/`
  - `meta.json`
  - `frames_src/<ts>.png|jpg`：源相机 RGB（用于 reference/history_video；`load_sample` 中 `history_video=FrameSequence(frames_src[:count])`，`dataset.py:186-188`）
  - `frames_pc/<ts>.png|jpg`：点云投影渲染的 target-view 几何条件（`point_cloud_video`，`dataset.py:189`）
  - `masks.npz`：只允许 `{"shape","alpha","dynamic"}`（`prepare_cases.py:98-109`）
  - `camera_pose.npz`：只允许 `{"cam_c2w_world","cam_c2w_src_world","intrinsics"}`（`prepare_cases.py:100-109`）
- `meta.json` 的干净字段（`prepare_cases.py:112-127`）：`project="DriveRender"`, `scene`(str), `camera`(int), `type="lanechange"`, `num_frames`, `height`, `width`, `shift_x`(float), `trajectory_frame`(meta.get(...,"rig")), `frames_src="frames_src"`, `frames_pc="frames_pc"`, `masks="masks.npz"`, `cameras="camera_pose.npz"`, `prompts=[info["prompt"]]`。示例 manifest 字段：`id, scene, camera, shift_m, input_dir`（`examples/shift_3m.json:1-45`）。
- `masks.npz`：
  - `shape`：int64 `(count,480,832)`（本地实测示例 17/159/196/80 等；`dataset.inspect_input` 取 `masks["shape"]`，`dataset.py:51-55`）。
  - `alpha`、`dynamic`：`np.packbits(bool(H,W))` 后一维 uint8，长度 `(count*480*832+7)//8`（`prepare_cases` 校验；`dataset.py:71-75`；`dataset.py:178-184` 用 `np.unpackbits(...,count=pixels).reshape(shape).view(bool)` 还原）。
  - 语义：`alpha` = 投影渲染有效/覆盖 mask（点云投影有像素），`dynamic` = 运动/动态区域 mask（Waymo 为 2D 动态物体 mask；由上游准备数据集给出；`preprocess/waymo/waymo_preprocess.py:249-330` 生成原始动态 mask PNG）；RealityView 的 `dynamic` 是可见自车像素（§2.3）。校验只要求 packed dtype/size；`prepare_cases` 额外要求 npz 仅含这三个键。
- `camera_pose.npz`：
  - `cam_c2w_world`：`(count,4,4)` float，camera-to-world（c2w）齐次矩阵；`inspect_input` 校验 shape、有限、末行 `[0,0,0,1]`（atol 1e-5）并 `inv(poses[0])` 防奇异（`dataset.py:98-114`）。
  - `cam_c2w_src_world`：`(count,4,4)` float，源相机到世界（仅非 RealityView 需要；`dataset.py:104-105`）。
  - `intrinsics`：`(count,4)` float `[fx, fy, cx, cy]`，有限且 fx/fy>0（`dataset.py:115-121`）。
  - `load_sample`（`dataset.py:161-195`）取前 `count=info["num_frames"]` 个：
    - `anchor_inverse = inv(target[0])`；`target = anchor_inverse @ cam_c2w_world` → float32 `(N,4,4)`（首帧 target 归一为 I）；
    - `source = anchor_inverse @ cam_c2w_src_world` → float32 `(N,4,4)`（仅非 RV）；
    - `intrinsics = target_intrinsics.astype(float32)`；
    - `alpha,dynamic` → bool `(N,480,832)`；
    - 返回 dict：`history_video`（`FrameSequence(frames_src[:N])` 或 None）、`point_cloud_video`（`FrameSequence(frames_pc[:N])`）、`point_cloud_alpha_mask`、`point_cloud_motion_mask`、`target_cam_c2w`、`source_cam_c2w`、`target_intrinsics`。
- `FrameSequence`（`dataset.py:16-31`）：懒加载 PIL→RGB；slice 返回 list；`frame_paths`（34-42）按纯数字 stem 数字序排序否则字典序。

`inspect_input` 的额外硬约束（`dataset.py:45-136`）：

- `folder=Path(folder).resolve()`；`meta.json` 可缺省（RealityView 靠 masks shape）；缺省时 `meta=dict(type="realityview", scene=folder.name, num_frames=count, height=height, width=width)`（53-62）。
- `count≥17` 且 `(height,width)==(480,832)`，`masks["shape"]==(count,height,width)`（67-70）。
- packed_size=`ceil(prod(shape)/8)`；`alpha`,`dynamic` 必须 uint8 且长等于 packed_size（71-75）。
- 图像键：RealityView 只要求 `frames_pc`；非 RV 要求 `frames_src` 与 `frames_pc`；键可被 meta 同名键覆盖（`meta.get(key,key)`），默认 `frames_pc`/`frames_src`；文件按 `.jpg/.jpeg/.png` 收集；数量必须等于 count（76-84）；RealityView 要求数字 stem 恰为 `0..count-1`（86-89）；两序列 ids 无重复/时间戳匹配（90-92）；每张 PIL size==(width,height)（93-96）。
- 相机文件默认 `camera_pose.npz`（可 meta `cameras` 覆盖）；RealityView 只查 `cam_c2w_world`，非 RV 还查 `cam_c2w_src_world`；intrinsics 同（98-121）。
- prompt：RealityView **强制** `REALITYVIEW_PROMPT`（122-124，注释：缓存输入可能还带 trajectory-specific prompt）；否则 `meta.get("prompts") or [meta.get("prompt","")]`，若 list 取第一个（126-129）。
- 返回 `dict(folder,meta,paths,num_frames=min(count,max_frames) if max_frames else count,prompt)`（130-136）。
- `validate_case`（139-158）：RealityView 与 lanechange 类型不得混用；RealityView 校验 input type/scene（有限制）与可选 `num_frames`；lane-change 校验 `meta["shift_x"]≈case["shift_m"]`，若两边都有 `scene`/`camera` 还要字符串相等。

### 3.2 RealityView 已准备输入（`realityview.prepare.render_scene` 产出）

- 输出目录（`realityview/prepare.py:120-157`）：
  - `frames_pc/{t:04d}.png`（用 cv2 存，rgb[:,:,::-1] 转 BGR；480×832 RGB；`prepare.py:144-149`）
  - `camera_pose.npz`：`cam_c2w_world=target` `(N,4,4)`、`intrinsics=intr` `(N,4)`（浮点；shipped example 实测为 float64；`load_sample` 再转 float32）；**没有** `cam_c2w_src_world`（`prepare.py:133-137`）。流式重建路径的 `Projector` 另行 anchor-normalize 并显式 `.astype(np.float32)`（`reconstruction.py:58-62`）
  - `masks.npz`：`alpha=np.packbits(masks)`, `dynamic=np.packbits(motions)`, `shape=np.shape(masks)`（`prepare.py:152-157`）
  - **无 meta.json、无 frames_src**；`inspect_input` 走缺省 meta → `type="realityview"`、`num_frames=shape[0]`；`load_sample` 里 `realityview=True` → `history_video=None`、`source_cam_c2w=None`、`target=inv(target0)@target`、intrinsics float32、alpha/dynamic unpackbits（`dataset.py:161-195`）。
- 本地实测（`realityview/examples`，非源码行，仅佐证 shapes）：
  - `argoverse2/161_preview`：masks keys `shape,alpha,dynamic`，shape `(17,480,832)`，alpha/dynamic 长 848640 uint8；cameras keys `cam_c2w_world` `(17,4,4)` float64、`intrinsics` `(17,4)` float64；intr[0] `[953.472,953.472,415.769,239.462]`；target[0] 平移 `[1.5404,-0.0018,1.3703]`。
  - `argoverse2/161`：159 帧；nuscenes/000：196 帧；pandaset/001：80 帧；均无 `cam_c2w_src_world`。这些示例来自 `realityview/examples/*`，`pyproject.toml:42-46` 只把预览打包。
- 投影/合成语义（只影响数据，不改变 DiT）：`render.py:117-151` 先 splat 当前帧带颜色点云得 `(rgb,z,seen,motion)`；`dynamic=motion > weight*0.5`（以权重判断动态覆盖过半）；可选 `coverage_warping`（与论文 Eq.2 对应）会先把当前帧孔洞 `eligible_holes` 标为可填，再逐帧 `fill_static` 只填静态点且先前来源拥有其像素（`render.py:97-151`）；`composite` 把车模型 mesh 深度测试后叠上并更新 `alpha=ok|visible`、`motion=(dynamic&ok)|visible`（`render.py:154-163`）。
- 流式投影缓存单独格式（非 prepared 目录）：每窗 npz `rgb (L,480,832,3) uint8`、`alpha,dynamic` packbits uint8 长 `L*480*832//8`、`intrinsics (L,4)` float、`poses (L,4,4)` float；`dynamic&~alpha` 报错（`realityview/streaming/cache.py:40-79`）。缓存目录签名 `cache_folder(root,cfg,scene)` = `root/dataset/scene/single_v2_{trajectory}_{sha256(yaml_safe_dump(cfg去gmos_*、去output_root/depth_window/depth_overlap/motion_source/projection_workers),sort_keys)[:16]}`（`cache.py:12-38`）。

### 3.3 prompt：固定文本、来源、文本编码、512 零填

- **RealityView 固定 prompt 原文**（`realityview/__init__.py:36-39`）：
  > `"A photorealistic shot of a black sedan driving along a road. The camera moves smoothly while the car and surroundings remain visually consistent."`
  - 来源：源码常量 `realityview.PROMPT`；`driverender/dataset.py:10-11` 别名 `REALITYVIEW_PROMPT`；`dataset.py:122-124` 对所有 RealityView-type 输入强制使用；`realityview/streaming/pipeline.py:12,119-122` 也直接传它。
- **lane-change prompt**：不是硬编码在 repo；来自准备好的 `meta.json` 的 `prompts[0]`（或 `prompt` 字符串），`dataset.py:126-129`；`prepare_cases.py:126` 写成 `prompts=[info["prompt"]]`。repo 里没有这些字符串的生成器，也没有实际字符串清单（论文附录说训练时每个源相机序列用 Qwen3-VL-8B-Instruct 生成 short/detailed 两种描述并随机选一，`paper.txt:1317-1320`——论文性质，不是 repo 代码）。因此**不能从官方 repo 推断每个 shift case 的具体 prompt 文本**。
- **Tokenizer**（`wan_video_text_encoder.py:150-164`）：`AutoTokenizer.from_pretrained(str(path))`；`__call__(prompt)`：`html.unescape(html.unescape(ftfy.fix_text(prompt)))` → `re.sub(r"\s+"," ",text).strip()` → tokenizer(`padding="max_length", truncation=True, max_length=512, add_special_tokens=True`) → `input_ids, attention_mask`（`(1,512)`）。初始化时 `AutoTokenizer.from_pretrained`（152）；模型文件路径 `.../google/umt5-xxl`（`assets.py:9`）。
- **Text encoder**（`wan_video_text_encoder.py:124-147`）：UMT5-XXL encoder 重实现（T5 类）：`vocab=256384,dim=4096,dim_attn=4096,dim_ffn=10240,num_heads=64,num_layers=24,num_buckets=32`；`token_embedding` + 24×`T5SelfAttention` + 末 `T5LayerNorm`。T5Attention 用**未缩放点积**（59 注释）、相对位置桶（90-121）、mask 的 pad keys 加 `finfo(x.dtype).min`（55-57）、softmax 在 float32（60）、gated GELU FFN（64-72）。
- **编码函数**（`pipelines/wan_video_driverender.py:42-59`）：`encode_prompt(prompt)`：
  - 命中 `self._prompts`（OrderedDict，LRU）→ `move_to_end` + 返回 `.to(self.device)`；
  - 若 `text_encoder is None`（即加载时只走缓存/禁用文本）且 `_prompts` 非空而 prompt 不匹配 → ValueError "different fixed prompt"；若都空 → return None（46-51）。
  - `ids,mask=tokenizer(prompt)`；`mask=mask.to(device)`；`context=text_encoder(ids.to(device),mask)` → `(1,512,4096)` bf16；`context.masked_fill_(mask[:,:,None]==0, 0)` → **padding 位置的 4096 维输出全填 0**（53-55）；`self._prompts[prompt]=context.cpu()`（56）；超过 32 条淘汰最旧（57-58）；返回 device context（59）。
  - 注意：掩码只发生在 T5 输出之后；cross-attention 的 512 个 key 没有 key-padding mask（`Attention`/`DiTBlock` 不传 attention mask），pad 位置是“全零特征”仍参与 softmax；这是代码事实，不是论文描述。
- **每 clip 一次的 text K/V**（`wan_video_dit.py:332-342` `prepare_text`）：`context` → `text_embedding`（`Linear(4096,dim)-GELU(tanh)-Linear(dim,dim)`，289-291）→ `(1,512,dim)`；分配 `kv=(num_layers,2,1,512,dim)`；逐层 `key,value = block.cross_attn.project_kv(context)`，其中 `project_kv(context) = (norm_k(k(context)), v(context))`（`wan_video_dit.py:152-153`）；写入后返回。`generate_windows:143` 每 clip 只调一次，所有窗口/所有 denoising step 复用（`test_acceleration.py:86-117` 断言 text_embedding 与 cross_attn.k 各只调用一次 / 2 个窗口）。
- **prompt 推理缓存**（见 §9.3）：缓存的是 UMT5 输出 `(1,512,4096)` bf16，而非 K/V；形状校验写死在 `loading.py:109`。

### 3.4 核心张量/形状总表（符号：N=实际生成帧数；f=窗口潜帧数；hw=30×52=1560；C_lat=16；latent spatial H_l=60,W_l=104；T_pix=F 像素帧数）

| 对象 | 形状 | dtype / 值域 | 产生/消费位置 |
| --- | --- | --- | --- |
| 输入 RGB 帧（`frames_pc`,`frames_src`） | `(F,480,832,3)` | uint8；`FrameSequence` 懒加载 | `dataset.py:27-31,185-195` |
| `masks.alpha/dynamic` 原始 packed | `(ceil(N*480*832/8),)` uint8；unpack 后 `(N,480,832)` bool | bool 0/1 | `dataset.py:71-75,178-184` |
| `target_cam_c2w` / `source_cam_c2w` | `(N,4,4)` | float32（anchor 于 target[0]^{-1}）；source RV 为 None | `dataset.py:163-177` |
| `target_intrinsics` | `(N,4)` | float32 `[fx,fy,cx,cy]` | `dataset.py:177` |
| prepared_window `rgb` | `(L,480,832,3)` uint8（L=p1-p0，可能 >N 用末帧复制） | uint8 | `rollout.py:37-51` |
| prepared_window `alpha/motion` | `(L,480,832)` bool | 索引 clip 到 N-1 | 同上 |
| prepared_window `intrinsics/targets` | `(L,4)` / `(L,4,4)` float32 | 同上 clip | 同上 |
| `video_tensor(rgb,pipe)` | `(1,3,L,480,832)` | bf16，`[-1,1]` | `streaming.py:7-12` |
| window `points`（VAE latent） | `(1,16,f,60,104)` | bf16，标准化后 | `rollout.py:162-167`；VAE `encode_streaming` 最终 `(mu-mean)*inv_std` |
| reference latents | `(1,16,2,60,104)`（2 张各 1 潜帧 cat 在 dim=2） | bf16 | `rollout.py:65-78` |
| window `camera`（Plücker） | `(1, f*1560, 6)` | bf16；moments(3)+directions(3) | `rollout.py:168-177`；`camera.py:6-22` |
| reference rays | `(1, 2*1560, 6)` | bf16（CPU 上算再转；与 target 同 anchor 坐标） | `rollout.py:70-77` |
| `point_mask`（`pack_masks` 输出） | `(1,512,f,60,104)` 默认（alpha+motion，`use_motion_mask=True`）；无 motion→256 | bf16 0/1 | `wan_video_driverender.py:11-17`；`pack_masks` 的通道=2×4×8×8=512 |
| `history`（pipeline 传入 VAE/DiT 的初始） | 首窗 `(1,16,3,60,104)`（noise 或 zeros）；后续 `(1,16,3,60,104)`（前窗输出末 3 潜帧） | bf16 | `wan_video_driverender.py:85-106`; `rollout.py:192` |
| `history_mask`（仅 source masks 开时） | `(1,512,3,60,104)` 或 256；首个全 0，非首个前 256 通道=1、后 256=0 | bf16 | `wan_video_driverender.py:102-106` |
| DiT history tokens（进序列时） | `(1,3*1560,dim)` | bf16 | `latent_encoder.py:73-84`；`prepare_window` |
| DiT target tokens（patchify 后） | `(1,f*1560,dim)` | bf16 | `wan_video_dit.py:423` `patchify`；`latent_encoder.py:6-9` |
| DiT point-geometry tokens | `(1,f*1560,dim)` | bf16（RGB patch token + mask patch token） | `latent_encoder.py:42-54,75-84` |
| DiT reference tokens | `(1,n_ref*1560,dim)`（默认 n_ref=2） | bf16（仅 latent，无 mask） | `wan_video_dit.py:373-386` |
| 拼合序列 `x` | `(1, (H+f+f+n_ref)*1560, dim)` 默认 H=3 | bf16 | `wan_video_dit.py:430-435` |
| `freqs` RoPE 表 | `(seq,1,64)` complex128（非 fused）或 `(seq,128)` float32（fused） | 按 grid 形状缓存 | `wan_video_dit.py:231-261,436-445` |
| velocity 输出 | `(1,16,f,60,104)` | bf16 | `wan_video_dit.py:320-330,458-459` |
| `x` 更新后 | 同 `points` `(1,16,f,60,104)` | bf16 | `flow_match.py:15-26` |
| `history` 下窗 | `(1,16,3,60,104)` | bf16 | `rollout.py:192` |
| decoded frames | `(1,3,G,480,832)`，G 由 `groups` 决定 | bf16 → `video_frames` → uint8 | `wan_video_vae.py:302-310`；`streaming.py:15-17` |
| 最终视频 | `.mp4`，10 fps，480×832，H.264/ffmpeg（imageio-ffmpeg） | uint8 | `cli.py:314-327`；`pipeline.py:123-139` |

补充：`camera_tokens` 先 `torch.as_tensor(intrinsics[None],dtype=float32,device=device)` / `poses[None]` → `get_plucker_embedding(...,height=480,width=832,height_dit=30,width_dit=52)` → `.to(device=pipe.device,dtype=pipe.torch_dtype)`（`rollout.py:54-62`）。

---

## 4. rollout.py 逐函数精读

### 4.1 `window_plan` 实际公式（`rollout.py:16-29`）

```python
latent_count = math.ceil((num_frames + 3) / 4)
for start in range(0, latent_count, window_latents):        # 默认 window_latents=5
    end = start + window_latents
    if not pad_last_window: end = min(end, latent_count)
    windows.append((start, end, max(0, 4*start - 3), 4*end - 3))
```
- 每个 tuple `(z0,z1,p0,p1)`：潜帧索引 `[z0,z1)`；请求的**像素帧索引** `[p0,p1)`（送入 `prepared_window` 与 camera）。
- 潜帧↔像素：latent 0 由像素帧 0 编成；latent t≥1 由像素帧 `4t-3 … 4t` 编成。所以 `z0=0 → p0=max(0,-3)=0`；`z0=5 → p0=17`；`z1=5 → p1=17`；`z1=10 → p1=37`。
- **首窗 17**：latent_count≥5（N≥17 保证），首窗 `end=5` 且 `first=True` → `streaming_encode(include_head=True)` 给 chunk `[x[:,:,:1], x[:,:,1:5],5:9,9:13,13:17]` = 1 + 4×4 = **17 帧** → 5 个潜帧；p1=4×5−3=17。
- **续窗 20**：`include_head=False`，5 个潜帧每帧吃 4 个像素帧 → **5×4=20 帧**；p0=4×5−3=17、p1=4×10−3=37，之后 37→57、57→77…。
- **尾窗**：`end=latent_count`（未 pad）→ 潜帧数 r=`latent_count-start`（1..5），像素帧数 `p1-p0=4r`（无 head）；r=1→4 帧、r=2→8 帧等。若 pad → `end=start+5`（不 clamp），像素帧数恒为 20，`p1` 可超过 N 很多，由 `prepared_window` 用最后一帧复制填满。
- 条件 `pad_last_window`：`generate()` 中 `sampler=="euler" and sample["history_video"] is None`（`rollout.py:87-90`，注释：短尾窗在 reference-free Euler 下会有 color artifacts）；`StreamPlan` 中 `args.sampler=="euler"`（`realityview/streaming/plan.py:23`；RealityView 恒无 history_video）。**有 refs 的 lane-change 即使 euler 也不 pad**。

验证脚本（按源码公式重算，未改 repo）：

| N | 模式 | latent_count | windows `(z0,z1,p0,p1)` | 最后一窗实帧/请求 | `padded_input_frames` |
| --- | --- | --- | --- | --- | --- |
| 17 | cut/pad 同 | 5 | `(0,5,0,17)` | 17/17 | 0 |
| 18 | cut | 6 | `(0,5,0,17),(5,6,17,21)` | 1/4 | 3 |
| 18 | pad | 6 | `(0,5,0,17),(5,10,17,37)` | 1/20 | 19 |
| 21 | cut | 6 | `(0,5,0,17),(5,6,17,21)` | 4/4 | 0 |
| 22 | cut | 7 | `(0,5,0,17),(5,7,17,25)` | 5/8 | 3 |
| 22 | pad | 7 | `(0,5,0,17),(5,10,17,37)` | 5/20 | 15 |
| 37 | cut/pad 同 | 10 | `(0,5,0,17),(5,10,17,37)` | 20/20 | 0 |
| 38 | cut | 11 | `(0,5,0,17),(5,10,17,37),(10,11,37,41)` | 1/4 | 3 |
| 38 | pad | 11 | `(0,5,0,17),(5,10,17,37),(10,15,37,57)` | 1/20 | 19（与 `tests/test_realityview_streaming.py:85-93` 的 `pad=19` 一致） |
| 80 | cut（DMD 或 lane-change） | 21 | `(0,5,0,17),(5,10,17,37),(10,15,37,57),(15,20,57,77),(20,21,77,81)` | 3/4 | 1 |
| 80 | pad（RV/euler） | 21 | 前四窗同上，末窗 `(20,25,77,97)` | 3/20 | 17 |
| 159 | cut | 41 | 9 窗 0→40 步长 5，末 `(40,41,157,161)` | 2/4 | 2 |
| 159 | pad | 41 | 前 8 窗，末 `(40,45,157,177)` | 2/20 | 18 |

### 4.2 `prepared_window`：只 pad 尾部，不复制整段

`rollout.py:37-51`：`frames=[np.asarray(frame) for frame in video[start:end]]`；若 `end>len(video)`，`frames.extend([frames[-1]]*(end-len(video)))`，并把 `index=np.minimum(np.arange(start,end),len(video)-1)` 用于 alpha/motion/intrinsics/targets。返回 `(stack(frames), alpha[index], motion[index], intrinsics[index], targets[index])`。所以所有被 pad 的帧位置都引用最后一帧的真实 mask/camera；不修改 sample；`tests/test_rollout.py:14-29` 验证原数组不被改写且 tail 是 `[17,18,18,18]`。

### 4.3 no-refs vs refs 分支（按 `sample["history_video"] is None`）

| | **lane-change（有 refs）** | **RealityView（无 refs）** |
| --- | --- | --- |
| 触发 | `load_sample` 给 `history_video=FrameSequence(frames_src[:N])`（`dataset.py:186-188`） | `history_video=None`、`source_cam_c2w=None`（`dataset.py:167-172,186-188`） |
| `rng` | `random.Random(seed)`，同一生成器跨窗消耗 | 同样创建但 `indices` 全 `[]` |
| `indices`（每窗） | `reference_indices(p0,p1,rng,count=2)`：`span=list(range(p0,p1))`；`len(span)<=2` → 返回整个 span；否则 `sorted(rng.sample(span,2))`（`rollout.py:32-34,93-98`）。窗口 p 范围是**像素帧范围**（首窗 0..16；续窗 17..36 等）；由于采样在 p1 上，最后尾窗若 p1>N（cut 模式最多超 3，如 N=80 时 p1=81）可能抽到 80 → `min(i,N-1)` clip 到最后一真实帧（93-94 注释）。采样是**无放回、排序后**；排序后帧号列表不保留抽样顺序。 | `[]`；`references=[(None,None),...]`（101-104） |
| `encode_references` | 每窗对每个索引 i：`pipe.vae.encode(video_tensor([sample["history_video"][i]],pipe))` → 单帧视频 → `VAE.encode` 重设 encode cache、截到 1 帧、`encode_streaming(...,include_head=True)` → `(1,16,1,60,104)`；列表 `torch.cat(latents,dim=2)` → `(1,16,2,60,104)`。同时 `rays=camera_tokens(pipe, target_intrinsics[indices], source_cam_c2w[indices], 480,832,"cpu")` → `(1,2*1560,6)`，用**源相机位姿**（已 anchor 到 target[0] 坐标）+ **target 内参** + 16px patch 中心 ray（`rollout.py:65-78`）。 | 若 picks 空 → `(None,None)` |
| VAE cache 顺序 | refs 编码必须发生在 `pipe.vae.clear_cache()` 与 PC 流式编码开始**之前**（`rollout.py:100-104` 注释）。原因：`WanVideoVAE.encode()` 内部 `self.clear_encode_cache()`（`wan_video_vae.py:292-296`），每个 reference 单帧调用会清 encoder cache；若在流式逐窗中途做会破坏 point-cloud encoder 的时序 cache。 | 无 refs，不存在此重置；`generate_windows` 仍 `clear_cache()` 于首尾（149,216） |
| 进入 pipeline | `ref_latents,ref_rays` 非 None → `prepare_window` 把 ref VAE latent 用 `latent_encoder.source_patch_embedding(self.patch_embedding, references)` patchify（与 history 共用 source embedding），追加 `reference_camera`，tokens 末尾追加 ref；`cameras` 列表末尾加 `reference_camera`（或 zeros if None） | `references=None,reference_camera=None` → `prepare_window` 不建 ref tokens/cameras（`wan_video_dit.py:373-386`） |
| RoPE references | 每窗 `references` 参数=`n_ref=2` 潜帧（`n_ref=ref.shape[1]//hw`）；时间位置 `end+8+4i`（i=0,1）=H+f+8, H+f+12 | `n_ref=0`，无参考位置 |
| 窗口 padding | `history_video is not None` → `pad_last_window=False`（即使 sampler=euler）：短尾窗保留 r 个潜帧 | `history_video is None` 且 sampler=euler → `pad_last_window=True`；dmd → 不 pad |
| 固定 prompt | 由 meta `prompts[0]` 决定；每个 case 都可能不同；`fixed_prompt=None` → 无推理缓存/无 VAE graph 默认 | 固定 `PROMPT`；`fixed_prompt` 非 None → prompt/point cache 和 VAE graph/channels_last 默认开 |
| run.json | 写（`cli.py:329-350`） | 不写（`cli.py:329-330`） |

补充：`reference_indices` 的 `rng` 与 `torch.Generator` 完全独立。`torch.manual_seed(args.seed)` 在 `cli.py:311` 每 case 重设；`rollout.generate_windows` 里每窗 `torch.Generator().manual_seed(seed)`（pipeline 86）以及每窗 `FlowMatchScheduler(...seed)`（pipeline 121）都**用同一个 `seed` 每窗重新初始化**；因此同一 case 内每个窗口的初始 noise 与 DMD 再噪序列都相同（但窗内 `history`、条件不同）。`random.Random(seed)` 则跨窗连续消费决定 refs 索引。

### 4.4 camera tokens（Plücker）与每潜帧取帧规则

- `get_plucker_embedding(intrinsics,cam_c2w,height,width,height_dit,width_dit)`（`driverender/utils/geometry/camera.py:6-22`）：
  - 调用时 `height_dit=480//16=30`、`width_dit=832//16=52`（`rollout.py:54-62`）。为什么是 30×52：DiT latent 60×104，patch (1,2,2) → 30×52 tokens；每个 token 覆盖原图 16×16 像素。
  - `rows,cols=meshgrid(arange(30),arange(52),indexing="ij")`；`u=(cols.flatten()+0.5)*(832/52)`；`v=(rows.flatten()+0.5)*(480/30)` → 每个 DiT patch 的**中心像素**（u: 8,24,…,824；v: 8,24,…,472）。
  - `fx,fy,cx,cy=intrinsics.chunk(4,dim=-1)`；`x=(u-cx)/fx, y=(v-cy)/fy`；`dir=[x,y,1]` 归一化。
  - 世界方向 `directions = dir @ cam_c2w[...,:3,:3].transpose(-1,-2)`（用 camera-to-world 旋转）；原点 `origins=cam_c2w[...,:3,3]` 广播到每个像素。
  - `moments = cross(origins,directions)`；返回 `cat((moments,directions),dim=-1).flatten(1,2)` → `(1,T*1560,6)`。即每个 token 6 维 `[m,d]` 世界坐标 Plücker。
  - 该函数假设相机位姿已经 anchor 到 target[0]（`load_sample` / streaming `Projector.targets`）——所以 target/geometry 的 rays 与 reference rays 在同坐标系。
- **窗口内相机取哪些帧**（`rollout.py:168-177`）：`poses=slice(0 if first else 3,None,4)` 对 `intrinsics/targets`（长度 L=p1-p0）做切片：
  - 首窗 L=17：索引 `0,4,8,12,16`（5 个 latent 的**每个因果组最后一帧**；latent 0 对应的第 0 帧）。
  - 续窗 L=20：索引 `3,7,11,15,19`（局部窗口内每组 4 帧的最后一帧，对应全局像素 20,24,28,32,36 等）。
  - 尾窗 L=4r：`r` 个索引；首窗不可能 <5。
  - 结果每个潜帧一组 camera（`(1, f*1560,6)`）；在 `prepare_window` 中复制两次（target 与 geometry 用同一 `camera` tensor），history 槽位用 zeros_like，refs 用 reference_camera；拼接顺序与 token 顺序一一对应（`wan_video_dit.py:362-388`）。
- reference rays 的取帧是原始帧索引（非最后帧规则）：用 `target_intrinsics[indices]` + `source_cam_c2w[indices]`（同一 indices 已被 clip）；见 4.3。

### 4.5 history 更新、VAE streaming cache、decode/padding 跳过

- `history=output[:,:,-3:]`（`rollout.py:192`）：每个窗口 denoise 完的 `(1,16,f,60,104)` 取**最后 3 个潜帧**（全 16 通道）作为下一窗 history；首窗输出 5 个潜帧 → 保留 latent 2,3,4（对应已生成像素帧 5-16 的潜表示；latent 0=帧0，latent1=帧1-4，latent2=帧5-8，latent3=帧9-12，latent4=帧13-16）。直接传 latent，不 decode 再 encode；与论文 Eq.5 `Tail_{Lh}([h_k, zhat_k])`、Lh=3 一致。
- **VAE 内的流式状态**（`wan_video_vae.py`）：
  - `CACHE_T=2`（7）。`CausalConv3d`（10-26）：构造时 `self.past=2*padding[0]`，把 temporal padding 去掉只保留空间 padding，`forward(x,cache_x)` 把 cache 前接在时间维当左侧 padding。`padding=(1,0,0)` 时 past=2。
  - `_cached_conv(layer,x,feat_cache,feat_idx)`（29-49）：`layer(x,previous)`；卷积消费旧 cache 后再更新：`tail=x[:,:,-2:]`；previous None → clone tail；previous 时间长度<2 → cat（tail 长 1 时）或 clone；stable storage 情形 `previous[:,:,:1].copy_(previous[:,:,-1:]); previous[:,:,-1:].copy_(tail)`（为 CUDA graph 原地推进）；否则 `previous.copy_(tail)`；`feat_idx[0]+=1`。每个 Conv3d 一层一个 cache 槽；`index` 在每次 `_run_layers` 开头重置为 `[0]`，按层顺序消费 `feat_cache`。
  - `Resample`（62-118）：`downsample3d` 用 `time_conv=CausalConv3d(dim,dim,(3,1,1),stride=(2,1,1))`，在 `x` 上按 cache 拼接（先缓第一帧 tail）；`upsample3d` 用 `time_conv=CausalConv3d(dim,dim*2,(3,1,1),padding=(1,0,0))` + rearrange `b (r c) t h w -> b c (t r) h w` (r=2)；第一次遇到 cache 槽为 None 时置字符串 `"Rep"` 并跳过 time_conv（第一块无前序时间特征）；下一次 `_cached_conv`。`downsample3d` 若 cache None 则写 `x[:,:,-1:]` 并跳过 time_conv 只留路径？代码 108-117：None → cache=x[:,-1:] 不再调用 time_conv，然后 `return x`（此块时间不降采样？）；非 None → cat(cache,x) 过 time_conv 并用 `cache.copy_(x[:,-1:])` 更新。这些均逐行在 84-118。
  - Encoder3d（195-228）：`conv1 CausalConv3d(3,dim,3,padding=1)` → `downsamples`（`ResidualBlock` 串联，`dim_mult=(1,2,4,4)`、`num_res_blocks=2`；阶段间 `Resample(downsample3d if temporal_downsample[i] else downsample2d)`，`temporal_downsample=(False,True,True)`）→ `middle`（Residual, AttentionBlock, Residual）→ `head`（RMS_norm, SiLU, CausalConv3d(out_dim→z_dim*2=32,3)）。`AttentionBlock` 是每帧 2D 空间 self-attn（156-178）。
  - Decoder3d（231-264）：`conv1 CausalConv3d(z_dim→dims[0],3)` → `middle` → `upsamples`（`upsample3d if temporal_upsample[i] else upsample2d`，`temporal_upsample=temporal_downsample[::-1]=(True,True,False)`）→ `head`（RMS_norm,SiLU,CausalConv3d→3）。空间 3 级×2=8×；时间 2 级×2=4×。
  - `VideoVAE_`（271-345）：
    - `encode(x,scale)`（292-296）：先 `clear_encode_cache()`；`end=1+(x.shape[2]-1)//4*4`（整 clip 丢弃尾部不完整 4 帧组，但保留 head 帧），然后 `encode_streaming(x[:,:,:end],scale,include_head=True)`。**注意它清 encoder cache**，故 reference 用 encode（每帧独立）必须在流式 point cache 之前（§4.3）。
    - `decode(z,scale)`（298-300）：先 `clear_decode_cache()`；`decode_streaming(z,scale)`。
    - `decode_streaming(z,scale)`（302-310）：`mean,inv_std=(s.to(z).view(1,-1,1,1,1) for s in scale)`；`z=z/inv_std+mean`；`frames=[self._decode(self.decoder,frame,self._feat_map) for frame in self.conv2(z).split(1,dim=2)]`；`cat`。所以每个潜帧（时间维单帧）顺序送 decoder；cache 建好后每个潜帧贡献 4 帧输出；空 cache 首个潜帧只出 1 帧。
    - `encode_streaming(x,scale,include_head=False)`（312-328）：`start=1 if include_head else 0`；强制 `(x.shape[2]-start)%4==0` 否则 ValueError；`chunks = x[:,:,start:].split(4,dim=2)`，若 include_head 在头部插 `x[:,:,:1]`；`outputs=[self._encode(self.encoder,chunk,self._enc_feat_map) for chunk in chunks]`；`mu,_=self.conv1(torch.cat(outputs,dim=2)).chunk(2,dim=1)`；`(mu-mean)*inv_std`。
    - `_eager(module,x,cache)` 直接调用；`clear_decode_cache`/`clear_encode_cache` 按 `count_conv3d(decoder/encoder)` 建 `[None]*num_conv`，若有 `graph_factory` 则 `_decode`/`_encode=graph_factory()`；`clear_cache` 两个都清（334-345）。
  - `WanVideoVAE`（348-409）：不参与 checkpoint state_dict 的 constants `mean`/`inv_std`（persistent=False，352-392）：`mean=[-0.7571,-0.7089,-0.9113,0.1075,-0.1745,0.9653,-0.1517,1.5508,0.4134,-0.0715,0.5517,-0.3632,-0.1922,-0.9497,0.2503,-0.2921]`；`std=[2.8184,1.4541,2.3275,2.6558,1.2196,1.7708,2.6052,2.0743,3.2687,2.1526,2.8652,1.5579,1.6382,1.1253,2.8251,1.9160]`；`inv_std=1/std`。encode 后标准化 `(mu-mean)*inv_std`；decode 前反标准化 `z*std+mean`（`z/inv_std+mean`）。接口：`encode`, `clear_cache`, `streaming_encode(video,include_head)`, `streaming_decode(latents)`（399-409）。
  - `graph_factory` 类属性默认 None（272）；`configure_vae` 决定是否换 VAEGraph（§9.1）。注意 `clear_encode_cache` 会把 `_encode` 重新实例化（VAEGraph calls 从 0 开始）；`encode_streaming` 内一层调用 `self._encode(self.encoder,chunk,self._enc_feat_map)`，VAEGraph 计数 per chunk。
- **decode 分组跳过 padding**（`rollout.py:193-205`）：`valid=min(p1,frame_count)-p0`；`head=3 if first else 0`；`groups=(valid+head+3)//4`。第一窗空 decoder cache 输出帧数 `4*groups - 3`（head=3）; 后续已建 cache 输出 `4*groups`（head=0）。所以 `expected=groups*4-head`。只把 `output[:,:,:groups]` 送 decoder；返回 decode 结果前 `valid` 帧写 writer。例：N=17 首窗 valid=17,head=3,groups=(17+6)//4=5→expected17；N=80 pad 末窗 valid=3,head=0,groups=(3+3)//4=1→expected4→写前 3 帧，丢掉第 4 帧（padding）；`tests/test_rollout.py:40-107` 对 N=1,17,18,21,22,37,80（pad 模式）给出解码输入 `groups`: `[1],[5],[5,1],[5,1],[5,2],[5,5],[5,5,5,5,1]`，与公式一致。

### 4.6 采样器：DMD vs Euler（`diffusion/flow_match.py` 全部 26 行）

```python
class FlowMatchScheduler:
    def __init__(self, steps, sampler, seed):
        if sampler not in ("euler","dmd"): raise ValueError(...)
        self.sampler = sampler
        self.generator = torch.Generator().manual_seed(seed)
        sigmas = torch.linspace(1.0, 0.0, steps + 1)
        self.sigmas = 5 * sigmas / (1 + 4 * sigmas)              # line 12
        self.timesteps = self.sigmas[:-1] * 1000                 # line 13
    def step(self, velocity, index, sample):
        sigma,next_sigma=self.sigmas[index],self.sigmas[index+1]
        if self.sampler=="euler":
            return sample + velocity * (next_sigma - sigma)      # line 18
        clean = sample - sigma * velocity                        # line 19
        if index + 1 == len(self.timesteps): return clean        # lines 20-21
        noise = torch.randn(sample.shape,generator=self.generator,dtype=torch.float32).to(sample)  # 23-25
        return (1-next_sigma)*clean + next_sigma*noise           # line 26
```
- sigma 调度：设 `u_i=linspace(1,0,steps+1)`（float32），`σ_i=5u_i/(1+4u_i)`，`timesteps_i=1000σ_i` 仅前 steps 个（最后一个 σ=0 不送 DiT）。这是把线性噪声表经 `5s/(1+4s)` 拉伸（Wan shift=5 形式）。实测数值：
  - steps=1：σ=`[1.0, 0.0]`，timesteps=`[1000.0]`
  - steps=2：σ=`[1.0, 0.833333, 0.0]`，timesteps=`[1000.0, 833.3333]`
  - steps=4：σ=`[1.0, 0.9375, 0.833333, 0.625, 0.0]`，timesteps=`[1000.0, 937.5, 833.3333, 625.0]`
- **Euler**：`x_{i+1}=x_i+v_i(σ_{i+1}-σ_i)`（σ 递减，所以等价于沿速度反向积分）。steps=1 时 `x_1=x_0+v(0-1)=x_0-v`。
- **`dmd` 推理分支**：每一步先 `clean=x_i-σ_i v_i`（flow-matching 的 x0 预测）；若不是最后一步，用 seeded `torch.randn`（float32，后转 bf16）重新加噪：`x_{i+1}=(1-σ_{i+1}) clean + σ_{i+1} noise`；最后一步直接返回 `clean`。本分支无 teacher、无梯度、无额外网络，是**带随机重噪的少步采样器**，与论文 Eq.10 的 DMD（分布匹配蒸馏更新）不同名同词不同物。steps=1 时 dmd 也直接 `clean=x-v`（`index+1==len(timesteps)`），所以**任何单步都是 x−v**。
- 调用处 `pipeline.forward:121-130`：**每个窗口**新建 `FlowMatchScheduler(steps,sampler,seed)`，`timesteps=self.scheduler.timesteps.to(points)`（bf16/device），循环 `enumerate(timesteps)` 调用 DiT（第一个 step 的 index=0），再 `self.scheduler.step(velocity,index,x)`。调度器 generator 在每窗都是从同一 `seed` 开始，且同一个窗口内每个中间步连续抽随机噪声。`pipe.scheduler` 是最后一次 forward 的调度器（`rollout.py:226` 读取 timesteps 写入报告）。
- steps 必须在 `--steps` choices 内且对应 checkpoint（`cli.py:32-38,162-186`）；sampler 默认由 model 定（`models.json:5,13`）；`--sampler euler` 可用于 14b、`--sampler dmd` 可用于 1.3b（choices 无限制）。

### 4.7 writer / 输出

- lane-change：`imageio.get_writer(generated.partial.mp4,fps=10,quality=9,macro_block_size=1)`（`cli.py:314-317`）；`generate_windows` 每帧 `writer.append_data(frame)`（`rollout.py:204-206`）；正常结束后 `video.replace(dest/"generated.mp4")`（`cli.py:327`）。`video_frames` 返回 `uint8` 数组 `(F,480,832,3)`；`imageio` 按 `fps=10` 编码。报告写 `run.json`（lanechange）。实际编码 codec/像素格式由 imageio-ffmpeg 默认（源码未显式指定 `codec`/`ffmpeg_params`）；不要从 README 的 webp 预览宣传图推断输出容器之外的参数。
- RealityView streaming：同名 writer 在临时目录写完整影片，成功后 `movie.replace(dest)`、`print("Saved ...")`（`pipeline.py:149-155`）；无 report 文件。
- 失败时 partial/temp 处理：lane-change `with` 退出仍留 `.partial.mp4`（不会 rename）；streaming `TemporaryDirectory` 自动删临时影片，正式 dest 不被替换。

---

## 5. Pipeline：`pack_masks`、四流 token、RoPE、文本 cross-attn、target-only velocity、history 变体

### 5.1 `pack_masks(alpha,motion,first,points)` 逐行（`pipelines/wan_video_driverender.py:11-17`）

1. `masks=[alpha] if motion is None else [alpha,motion]`：调用点 `pipeline.forward:80-83` 仅在 `encoder.point_cloud_patch_embedding.mask_patchify is not None` 时调，且若 `encoder.use_motion_mask` 为 False 则传 `motion=None`（只 alpha）。
2. `torch.from_numpy(np.stack(masks,axis=0)).to(points,non_blocking=True)`：stack 后 `(c,F,480,832)`（bool→bf16 0./1.；c=1 或 2）。
3. `if first: masks=torch.cat((masks[:,:1].expand(-1,3,-1,-1),masks),dim=1)`：在**帧维**前面加 3 份第 0 帧 mask → 长度 F+3。首窗 F=17→20；非首窗 F=20→20；尾窗 F=4r→4r（无前置）。
4. `rearrange(masks, "c (f t) (h y) (w x) -> 1 (c t y x) f h w", t=4,y=8,x=8)`：
   - 帧维拆成 `(f,t=4)`，高 `h=60,y=8`，宽 `w=104,x=8`。
   - 输出 `(1, c*4*8*8=512或256, f, 60, 104)`。默认 c=2 → 512 通道，通道展开顺序为 `(c,t,y,x)`：前 256 通道 = alpha 的 4 帧×8×8 像素块，后 256 = motion 的 4×8×8。
   - **`f` 是潜帧数**：首窗 20/4=5，非首窗 20/4=5，尾窗 4r/4=r。第一潜帧的 4×8×8 全来自复制后的第 0 帧 mask（原始帧0出现 4 次）；之后每个潜帧 slot 对应 4 个连续像素帧的下采样块，与 latent 的 4×/8× 对齐一致。
5. 该 5D mask 输入 `latent_encoder.PointCloudPatchEmbedding.mask_patchify = PatchEmbedding(base, mask_channels=512)`：`Conv3d(512→dim, kernel_size=(1,2,2), stride=(1,2,2))`（`latent_encoder.py:12-26,67-71,38-40`），在 latent 的 60×104 网格上再 2×2 汇聚成 30×52 tokens，与点云 RGB latent patchify 的网格对齐；输出 `mask_tokens (1,f*1560,dim)` 直接**相加**到点云 tokens（`latent_encoder.py:42-54`）。所以 mask 是 point-cloud geometry 流的一部分，不是独立第五流。
6. 相关通道数：`LatentEncoder.__init__`：`channels=(2 if use_motion_mask else 1)*4*8*8`；`source_patch_embedding` 的 `mask_channels=channels if config["use_source_masks"] else 0`，`point_cloud_patch_embedding` 的 `mask_channels=channels if config["use_point_cloud_masks"] else 0`（`latent_encoder.py:57-71`）。默认 config：source masks **false**（source mask_patchify=None，history 不加 mask）、point masks **true**、motion **true**（`configs/driverender.yaml:1-5`）→ 默认只 point mask 512 通道。

**各模式 mask 展开/是否生效**：

| 配置开关 | 点云 mask | history mask | 通道 |
| --- | --- | --- | --- |
| 默认 `use_source_masks=false,use_point_cloud_masks=true,use_motion_mask=true` | `[alpha,motion]` → `(1,512,f,60,104)`；首窗 prepend 3×首帧 | 不构建（`history_mask=None`；`LatentEncoder` 传 None，mask_patchify None 忽略） | 512 |
| `use_motion_mask=false` | 只 `[alpha]` → `(1,256,f,60,104)` | 若适用：256 通道；非首窗 `history_mask[:,:256]=1` | 256 |
| `use_point_cloud_masks=false` | `point_cloud_patch_embedding.mask_patchify=None` → `pipeline` 不调用 `pack_masks`（`if ... is not None`），point_mask=None | 见 source 开关 | — |
| `use_source_masks=true` | 同上由 use_point_cloud_masks 决定 | `pipeline.forward:102-106`：`history_mask=history.new_zeros((1,channels,*history.shape[2:]))`；首窗全 0；非首窗 `history_mask[:,:256]=1`（alpha 通道全 1，motion 0）→ 送入 `source_patch_embedding` 的 mask_patchify 相加 | 512/256 |

### 5.2 初始噪声、history 注入、null_history、history_cross_attn（`wan_video_driverender.py:77-120`）

- `first = history is None`（77）：这里的 `history` 是 rollout 传入的上窗输出；首窗为 None。
- `noise = randn((count,16,f,60,104), generator=torch.Generator().manual_seed(seed), dtype=float32).to(points)`；`x=noise[:1]`；`count=2 if first and not self.null_history and self.dit.use_history_stream else 1`（85-93）。
- 若 `not self.dit.use_history_stream` → `history=None`（95-96；显式丢弃 rollout 传入的历史）。
- 否则：首窗若 count==2 → `history=noise[1:2,:,:3]`（第二个噪声样本的**前 3 个时间帧**、全 16 通道）；若 count==1 → `history=zeros_like(x[:,:,:3])`（1,16,3,60,104 全零）。`null_history=True` 正是让首窗走 zeros（且不抽第二个噪声）。非首窗 `history` 原样使用（rollout 已给上窗末 3 潜帧）。**`null_history` 只影响首窗**；后续窗口仍用生成 history。
- `history_mask`：只在 `encoder.source_patch_embedding.mask_patchify is not None` 时构建（102-106）；`channels=512 if encoder.use_motion_mask else 256`；首窗全 0；非首窗前 256 通道置 1（alpha 1、motion 0）。
- `context`：`if context is not None: text_kv=self.dit.prepare_text(context)`（108-110）——独立调用者传原始 T5 features 时在此准备；rollout 传的是已经 prepare 好的 `text_kv`（pipeline 的 `context` 默认 None）。
- `window=self.dit.prepare_window(x,history,history_mask,points,point_mask,camera,references,reference_camera)`（111-120）→ `(history_tokens, points_tokens, camera_cat, ref_tokens)`。注意 `prepare_window` 收到的 `x` 只是用于推断输出 grid（`n//p` 检查）；`history` 等都在这里编码一次，**所有 denoising step 复用**。
- `self.scheduler=FlowMatchScheduler(steps,sampler,seed)`（121）；`cache={} if self.dit.history_cross_attn else None`（122）；`timesteps=scheduler.timesteps.to(points)`（123）；循环 124-130。

### 5.3 `WanModel.prepare_window` / `denoise` 的 token 顺序、相机顺序、RoPE

`prepare_window`（`wan_video_dit.py:344-388`）：

1. `history, points, grid = self.latent_encoder(self.patch_embedding, history, history_mask, points, point_mask)`（355-357）——history（若存在）与 points 都用相应 `RGBMaskPatchEmbedding`：内部 `rgb_patchify = PatchEmbedding(base, base.in_channels)`（`wan_patch_embed` 模式）→ `Conv3d(16,dim,kernel=[1,2,2],stride=[1,2,2])`，`patchify` → `(1, F_lat*30*52, dim)`；mask 分支（若有）相加；grid=`(F_lat,30,52)`。
2. grid 必须等于 `tuple(n//p for x.shape[2:],patch_size)`，即 `(f,30,52)`（358-361）。
3. `cameras=[camera,camera]`（target 与 geometry 共用）362。
4. 默认 `use_history_stream=True and not history_cross_attn` → `cameras.insert(0, zeros_like(history[...,:6]))`；此时 `history` 已是 token 张量 `(1,H*1560,dim)`，`[...,:6]` 取最后维前 6 → `(1,H*1560,6)` 全零相机（363-364）。
5. `elif self.history_cross_attn and history is not None:`（365-371）：对 history token 加时间位置（`sinusoidal_embedding_1d(freq_dim=256,pos=arange(history.shape[1]//hw))` → `history_pos_proj` Linear(256→dim)）→ 每个 token 加；history 不插入序列，只作 cross-attn memory（见下）。
6. references 若非 None（373-386）：`ref,ref_grid=self.latent_encoder.source_patch_embedding(self.patch_embedding,references)`（**只用 RGB patchify，无 mask**）；要求 `ref_grid[1:]==grid[1:]`（空间 30×52）；`cameras.append(reference_camera if not None else zeros_like(ref[...,:6]))`；ref tokens 形如 `(1,n_ref*1560,dim)`。
7. 返回 `history,points,torch.cat(cameras,dim=1),ref`（388）。相机顺序：默认 `[H_cam(zeros), target_cam, geometry_cam, ref_cam?]`，与 token 顺序一致。

`denoise`（`wan_video_dit.py:418-459`）逐步：

- `t = time_embedding(sinusoidal_embedding_1d(freq_dim,timestep))`；`t_mod=time_projection(t).unflatten(1,(6,dim))`（421-422）。`sinusoidal_embedding_1d`（88-99）用 float64 计算 cos/sin 再转回 timestep dtype（bf16）；`time_embedding=Linear(256,dim)-SiLU-Linear(dim,dim)`；`time_projection=SiLU-Linear(dim,6*dim)`（292-295）。
- `x,grid=patchify(self.patch_embedding,x)`（423）→ `(1,f*1560,dim)`；`f,h,w=grid`；`hw=h*w=1560`（424-425）。
- `f_src = f if history is None else history.shape[1]//hw`（426）；`n_ref=0 if ref is None else ref.shape[1]//hw`（427）；`history_in_sequence = self.use_history_stream and not self.history_cross_attn`（428）；`memory=history if self.history_cross_attn else None`（429）。
- `tokens=[x,points]`；`if history_in_sequence: tokens.insert(0,history)`；`if ref is not None: tokens.append(ref)`；`x=torch.cat(tokens,dim=1)`（430-435）。**默认顺序 `[H,Z,G,R]`**（当 history 在序列时）；文本不占序列（cross-attn）；`history_cross_attn` 时 `[Z,G,R]` 序列 + history memory；`use_history_stream=False` 时 `[Z,G,（R）]`。
- `key=(grid,f_src,history_in_sequence,n_ref,x.device,self.fused_rope)`；缓存表 `_rotary_tables`（437-445）。若没有：`get_freqs(self.freqs,grid,f_src,history_in_sequence,n_ref,"cpu")` 得到 complex 表；若 `self.fused_rope`：`view_as_real(table).flatten(1).float().contiguous()` → float32 `(seq,128)`；`self._rotary_tables[key]=table.to(x.device)`。这说明 RoPE 表按 (输出 grid, history 帧数, 是否 history 入序列, ref 数, device, 是否 fused) 缓存；`tests/test_acceleration.py:63-70` 验证同参数二次调用表数量不增、输出 bitwise 同。
- `start = f_src*hw if history_in_sequence else 0`；`output_slice=slice(start,start+f*hw)`（448-449）。默认 f_src=3 → target 段从第 3×1560 个 token 开始，恰好跳过 history tokens；若 history_cross_attn（history 不在序列）→ start=0；`use_history_stream=False`→history None→start0（`output_slice=[0:f*hw]`）。
- 逐 block：`index=i if history_cache is not None else 0`（仅 history_cross_attn 有 cache）；`context = None if text_kv is None else text_kv[i].unbind(0)` → `(k,v)` tuple（每层）；`keep=output_slice if i==len(blocks)-1 else None`；`x=block(x,context,t_mod,freqs,camera,memory,history_cache,index,keep)`（450-457）。
- 最后 `x=head(x,t[:,None])`；`return unpatchify(x,grid)`（458-459）。

`get_freqs`（231-261）精确展开：

```python
f,h,w = grid; time,height,width = freqs
end = history_length + f
positions = [end + 8 + 4*i for i in range(references)]           # 237
required = positions[-1] + 1 if positions else end               # 238
if required > len(time): raise ...
current = time[history_length:end]                              # 243
blocks = [time[:history_length]] if history_in_sequence else [] # 244
blocks.extend((current, current))                               # 245 target & geometry 共用
if positions: blocks.append(time[positions])                    # 246-247
temporal = torch.cat(blocks); n=len(temporal)                   # 248-249
# 每个 temporal × h × w：拼 (temporal,height[0:h],width[0:w]) → (n*h*w,1,-1)
```
- 默认：`history_length=f_src=3`；`f=5` 时 `current=time[3:8]`，blocks=`[time[0:3], time[3:8], time[3:8], time[[16,20]]]` → 总 `3+5+5+2=15` 个时间坐标（×1560 tokens）。前 3 history → 0,1,2；target/geometry → 3..7；refs → 16,20（=H+f+8=3+5+8=16，第二个 +4）。和论文 Eq.6-8（H=3,Lz=5,Δb=8,Δr=4）一致。
- 尾窗 f=1（默认 H=3,n_ref=2）：`end=4`；`current=time[3:4]`；positions `[12,16]` → temporal `[0,1,2,3,3,12,16]`，tokens `[3 history +1 target+1 geometry+2 refs]×1560=7×1560`。尾窗 n_ref=0 时 temporal `[0,1,2,3,3]`（5×1560 tokens）。
- `use_history_stream=False`（history=None）：`f_src=f`；`history_in_sequence=False` → `current=time[f:2f]`，blocks=`[current,current,+refs]`，即 target/geometry 的时间坐标是 **f..2f−1**（不是 0..f−1）；refs 位置 `2f+8+4i`。这是一个容易忽略的代码细节。
- `history_cross_attn=True`：`history` 存在时 `f_src=3`，`history_in_sequence=False` → `current=time[3:3+f]`，blocks=`[current,current,+refs]` → target/geometry 仍 H..H+f-1；history 不在序列所以没有 history time 坐标。若同时 history=None（比如不可达的 pipeline 分支）→ f_src=f，同 `use_history_stream=False` 的偏移。
- 频率表：`self.freqs=precompute_freqs_cis_3d(dim//num_heads)`（311）。两个模型 head_dim=128（1536/12=128，5120/40=128）。`precompute_freqs_cis_3d`（102-106）：`f=dim−2*(dim//3)`、`h=w=dim//3`；对128 → f=44,h=42,w=42；每轴 `precompute_freqs_cis(axis_dim,end=1024,theta=10000)`（109-113）：`freqs=1/theta**(arange(0,dim,2)[:dim//2]/dim)`，outer(arange(1024),freqs)，polar(ones,freqs) → 复指数。`rope_apply`（116-122）：q/k `(b,s,(n d))`→`(b,s,n,d)`→转 complex128→乘 freqs（广播到 heads）→view_as_real→flatten→转回 x.dtype。`fused_rope`（`models/fused_rope.py:8-40`）等价 FP32 Triton 旋转（见 §9.2）。

### 5.4 `DiTBlock` 数据流与 camera / text cross-attn 细节（`wan_video_dit.py:177-214`）

```python
shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = (self.modulation + t_mod).chunk(6, dim=1)
tokens = modulate(self.norm1(x), shift, scale) + self.cam_encoder(camera)      # 203
attended = self.self_attn(tokens, tokens, freqs, output_slice=output_slice)    # 204
if output_slice is not None: x = x[:, output_slice]                            # 205-206
x = x + gate * self.projector(attended)                                        # 207
if context is not None:
    x = x + self.cross_attn(self.norm3(x), context)                            # 208-209
if memory is not None:
    x = x + self.history_attn(self.norm_history(x), memory, cache=cache, cache_key=index)  # 210-213
return x + gate_ffn * self.ffn(modulate(self.norm2(x), shift_ffn, scale_ffn))  # 214
```
- `modulation` 是 `(1,6,dim)` 可学参数（190）；`t_mod` 来自 timestep；`modulate(x,shift,scale)=x*(1+scale)+shift`（84-85）。
- **Camera Plücker 注入：不是额外 cross-attn，也不走独立 token**。每个 DiTBlock 入口：`norm1(x)`（LayerNorm eps，无 affine）→ AdaLN `(1+scale) + shift` → 加上 `self.cam_encoder(camera)`（`nn.Linear(6,dim)`，191）→ 再过 self-attention。即每个 token 每层都在 self-attn 前被加上该 token 对应相机射线（target/geometry 两流重复同一 target camera；history 为零；refs 为 reference camera）；camera 不参与文本 K/V。
- **文本 cross-attention**：`self.cross_attn(self.norm3(x), context)`；`context` 是该层 `(k,v)`（`project_kv(text_embedding(context))` 预先算好）；`Attention.forward`（155-174）：q=norm_q(q(x))；若 context 是 tuple → k,v=context；否则若无 cache → project_kv(context) 且 cache；不传 freqs（文本无 RoPE）；输出 `o(flash_attention(q,k,v,heads,backend))`。`norm3` 是带 affine 的 LayerNorm；cross-attn 的 q 只来自当前 x（最后 block 时仅 target tokens）。
- **self-attn**：`Attention.forward(tokens,tokens,freqs,...)` 时 context 不是 tuple；若 cache 为 None 且不是 tuple → `project_kv(context)` → k=norm_k(k(tokens)), v=v(tokens)；q=norm_q(q(tokens))；若 `rotate_qk`（fused）→ q,k=fused(q,k,freqs)；否则 `rope_apply(q/k,freqs,num_heads)`；若 `output_slice` → **只切 q 的序列维**，k/v 保留全序列；`o(flash_attention(...))`。`Attention` 有 `norm_q,norm_k` RMSNorm（eps=1e-6，149-150）；`project_kv` 正是被 compile 的函数（`wan_video_dit.py:152-153`；`acceleration.py:68-77`）。
- **history_cross_attn 变体**（非默认）：`history_attn`（一个独立 `Attention(dim,heads,eps,backend)`）在 `memory` 上做 cross-attn，`cache_key=index`（层号）；K/V 只在第一个 denoising step 计算并缓存进 `cache`，后续 step 复用（`Attention.forward:159-166`）；`memory` 未被 RoPE 旋转，只在 `prepare_window` 加了 `history_pos_proj` 时间位置（`wan_video_dit.py:365-371`）。`configure_dit` 禁止与 dit CUDA graph 同用（`acceleration.py:78-81`）。
- **Q 截断**只在最后 block：前 `num_layers-1` 个 block 输出所有 tokens 的 `dim` 特征（供下一层作为 keys/values 给 target queries 注意）；最后 block 的 self-attn 只对 `output_slice`（target 段）取 q，残差后 x 只保留 target 段，后续 cross-attn/FFN/head 都只算 target。`tests/test_acceleration.py:72-83` 验证 last block 对任意 slice 的 q 输出与全量计算后切片一致。这就是“only target tokens velocity / 最后层只算视频 query”的实现。
- `Head`（217-228）：`norm LayerNorm(dim,eps,no affine)`；`shift,scale=(head.modulation + t_mod).chunk(2,dim=1)`（t_mod 是 `t[:,None]` shape (1,1,dim)）；`head=Linear(dim,out_dim*prod(patch_size)=16*1*2*2=64)`；`x` target tokens `(1,f*1560,dim)` → `(1,f*1560,64)`；`unpatchify`（320-330）：`rearrange("b (f h w) (x y z c) -> b c (f x) (h y) (w z)", f=grid[0],h=30,w=52,x=1,y=2,z=2)` → `(1,16,f,60,104)`。

### 5.5 文本/条件在 denoising 中如何保持固定

- `pipeline.forward` 在 step 循环**之前**只调用一次 `prepare_window`（111-120）得到 `window=(history,points,camera,ref)`；这个 tuple 在所有 steps 原样传给 `denoise`。因此 geometry tokens、mask、camera、references、history tokens 的嵌入都**只算一次/窗**；`test_acceleration.py:86-117` 断言 `latent_encoder` 每窗只调用一次（两次 pipeline 调用 → 2 次），text_embedding/cross_attn.k 只一次。
- `text_kv` 也是整 clip 预先准备（`generate_windows:143`）；每层 `context=text_kv[i].unbind(0)` 是 view，不重算。
- 只有 `x`（noisy latent）与 `timestep` 改变（CFG/guidance 不存在，单次前向预测 velocity；`flow_match.step` 更新 x）。这与 README 的“Only the latent and timestep need updating between denoising steps”（`README.md:291`）及 `DiTGraph` 的 `reuse_conditions` 一致。

---

## 6. DiT 结构、RoPE 轴、patchify、dtype、注意力后端

### 6.1 两个模型配置（`configs/model_configs.py:1-13`）

| 项 | 1.3b | 14b |
| --- | --- | --- |
| `dim` | 1536 | 5120 |
| `ffn_dim` | 8960 | 13824 |
| `num_heads` | 12 | 40 |
| `num_layers` | 30 | 40 |
| head_dim=`dim/heads` | 128 | 128 |
| 共享 | `patch_size=[1,2,2]`, `in_dim=16`, `freq_dim=256`, `text_dim=4096`, `out_dim=16`, `eps=1e-6` | 同 |
| 默认 sampler | euler（`models.json:13`） | dmd（`models.json:5`） |
| 发布 steps | 2,4 | 1,2,4 |

### 6.2 WanModel 组成（`wan_video_dit.py:264-318`）

- `self.use_history_stream=config.get("use_history_stream",True)`；`self.history_cross_attn=config.get("history_cross_attn",False)`（284-285）。
- `patch_embedding=nn.Conv3d(in_dim=16,dim,kernel_size=[1,2,2],stride=[1,2,2])`（286-288）→ 潜帧时间不切（f 保持），空间 60×104 各切半到 30×52。
- `text_embedding=Linear(4096,dim)-GELU(tanh)-Linear(dim,dim)`（289-291）。
- `time_embedding=Linear(256,dim)-SiLU-Linear(dim,dim)`；`time_projection=SiLU-Linear(dim,6*dim)`（292-295）。
- `blocks=num_layers × DiTBlock(dim,num_heads,ffn_dim,eps,history_cross_attn,backend)`（296-308）。
- `head=Head(dim,out_dim=16,patch_size,eps)`（309）。
- `self.freqs=precompute_freqs_cis_3d(dim//num_heads)` on CPU（310-311）；`_rotary_tables={}`、`fused_rope=False`（312-313）。
- `latent_encoder=LatentEncoder(patch_embedding, config["latent_encoder"])`（314-316）：其 `point_cloud_patch_embedding`、`source_patch_embedding` 持有各自的 `rgb_patchify.patch_embedding.weight` 等参数（加载权重的一部分）；`base` 仅用于取配置/初始化的 `nn.Conv3d`。
- 若 history_cross_attn：`history_pos_proj=Linear(freq_dim=256,dim)`（317-318）。
- 无 biases 的 Linear 细节：`T5Attention` 无 bias；DiT 的 q/k/v/o 等默认有 bias（`nn.Linear` 默认）；`nn.LayerNorm(dim,eps,elementwise_affine=False)` for norm1/norm2/head.norm，norm3 与 history norm 带 affine（`DiTBlock:182-195`）。这些影响 strict state_dict 的 key 集。
- `unpatchify`（320-330）见 §5.4。

### 6.3 DiTBlock 参数与 FLOPs 相关

- `self_attn`, `cross_attn`（均 Attention q/k/v/o Linear + norm_q/norm_k RMSNorm）；`norm1/2` no-affine LayerNorm；`norm3` affine LayerNorm；`ffn=Linear(dim→ffn_dim)-GELU(tanh)-Linear(ffn_dim→dim)`；`modulation=(1,6,dim)`；`cam_encoder=Linear(6,dim)`；`projector=Linear(dim,dim)`（190-192）。可选 `history_attn`+`norm_history`（193-195）。
- 没有 qk norm 之外的 attention scale 学习参数；attention logits 缩放由 flash-attn/SDPA 默认 `1/sqrt(head_dim)` 处理。

### 6.4 attention 后端（`models/wan_video_dit.py:18-81`；`attention.py`）

- 可用性：`attention.py:37-40` 尝试 optional import：FA3：`flash_attn_3.flash_attn_interface` 或 `flash_attn_interface`；FA2：`flash_attn`；要求模块有 callable `flash_attn_func`；先尝试系统安装，再临时把 `extension_dir(backend)` 加入 `sys.path`（`attention.py:16-34`）。`extension_dir` = `Path(attention.py).parents[1]/.envs/attention/<cache_tag>-torch<ver>-cuda<ver>/<backend>`（10-13），即 repo 根下按环境隔离的本机构建目录（与 `scripts/install.py` 对应）。
- `_attention_candidates(device)`（18-27）：CUDA 不可用或 device 非 cuda → 无候选；major==9 且 FA3 可用 → yield "fa3"；major≥8 且 FA2 可用 → yield "fa2"。
- `_probe_attention(backend,device)`（30-37）：BF16 `q=ones(1,32,2,128)`，分别以 `kv=q`（自注意）与 `kv=q[:,:16]`（cross-attn 长度不同）跑 `_flash_kernel`，`torch.allclose(output,q,atol=0.02,rtol=0)` 不通过就报错。
- `preferred_attention_backend(device=None)`（40-50）：按候选顺序 probe，失败捕获 `(RuntimeError,TypeError,ValueError,OSError,AssertionError)` 并 warning "Skipping {backend}..."；全失败 → `"sdpa"`。`resolve_attention_backend(backend="auto",device)`（53-67）：校验名字；显式 fa2/fa3 未安装报 RuntimeError；显式后端必须在候选且 probe 通过；auto→preferred；否则返回指定字符串。CLI 默认 `auto`（`cli.py:60-65`）。`tests/test_vae_options.py:73-91` 覆盖 fa3→fa2→sdpa 优先级与 probe 失败跳过。
- `flash_attention(q,k,v,num_heads,backend)`（76-81）：q,k,v 是 `(B,S,num_heads*head_dim=dim)` flatten 表示；FA 分支 `unflatten(-1,(num_heads,-1))` → `(B,S,H,D)` 直接给 `flash_attn_func`（不 transpose）；返回 `(B,S,H*D)`；SDPA 分支 `unflatten(...).transpose(1,2)` → `(B,H,S,D)` → `F.scaled_dot_product_attention`（无 attn_mask/dropout）→ transpose 回 → flatten。`_flash_kernel`（70-73）对返回 tuple 取 `[0]`（FA3 返回 `(out,lse)` 的兼容）。
- 所以默认选 FA3（Hopper）/FA2（Ampere+）如可用，否则 SDPA；全部 `q,k,v` 都是 BF16，head_dim 128（FA3 安装脚本注释 `scripts/install.py:53-54`：DriveRender DiT Q/K/V BF16 head dim128）。

### 6.5 dtype 与数值

- `load_pipeline` 最后 `.to(device=device,dtype=torch.bfloat16)`（`loading.py:146`）；全部模型权重/参数/缓存 buffer 为 bf16（mean/inv_std 随之移动并 cast 到 bf16？`bn` 参数被 `.to(dtype=bf16)` 转成 bf16，`scale` 内 `s.to(z)` 再 view）。rollout `video_tensor`、`camera_tokens` 显式转 `pipe.torch_dtype`；`pack_masks` `.to(points)` → bf16；`noise` 先生成 float32 再 `.to(points)` → bf16；`vel`/`x` bf16；`timesteps` `.to(points)` → bf16（因此 sin/cos embedding 的 position 是 bf16 转 float64 再算）。
- RMSNorm：`x * rsqrt(mean(x^2)+eps)` 用 float32 算再回 dtype，乘 weight（125-136）；`norm` 后转回 bf16。`time_embedding` linear 等在 bf16 modules 内。
- `fused_rope`（`fused_rope.py:8-40`）：Triton kernel 读取 Q/K 的相邻 `(re,im)` pair，转 float32 做 `(qr*cos-qi*sin, qr*sin+qi*cos)`，写回 BF16；factors 是 float32 `(seq,128)`（`cos,sin` 交错对），通过 `factor=(row % S)*HEAD + (pair*2)%HEAD` 索引（HEAD=head_dim=128，S=seq）。`fused_rope(q,k,factors)` 断言 q/k 同形、`width%head==0`、`head%2==0`；grid `(batch*seq,)`。`configure_dit` 把 `dit.fused_rope=True` 且每个 `block.self_attn.rotate_qk=fused_rope`（`acceleration.py:60-67`），只在 self_attn 有 freqs；cross-attn 无旋转。`tests/test_acceleration.py:119-133` 对 heads=12/40 验证 fused 与 `rope_apply` 一致（GPU 才跑）。`README.md:290` 说“Replaced FP64 RoPE with fused FP32 RoPE”；**非 fused 回退仍用 float64 复数**（`wan_video_dit.py:118-121`），fused 默认开（`cli.py:66-71`）。

---

## 7. VAE / 文本编码器补充（与 §4.5 呼应）

### 7.1 VAE 参数与压缩

- `VideoVAE_(dim=96,z_dim=16,dim_mult=(1,2,4,4),num_res_blocks=2,temporal_downsample=(False,True,True))`（`wan_video_vae.py:274-290`）。
- 编码：`conv1 3→dim`；`dims=[dim,2dim,4dim,4dim]`；每个阶段 2 个 ResidualBlock（第一个 stage 还有…顺序：`dims[:-1]→dims[1:]`？代码 `dims=[dim*u for u in (1,*dim_mult)]` = [1,2,4,4]*dim；`zip(dims[:-1],dims[1:])` 是 3 个 stage（1→2,2→4,4→4），每 stage `num_res_blocks=2` 个 ResidualBlock；stage 末（除最后）加 Resample：`temporal_downsample=(False,True,True)` → stage0 `downsample2d`（只空间 /2），stage1/2 `downsample3d`（空间/2，时间/2）；总空间 2×2×2=8×、时间 2×2=4×。`middle` 为 Res-Attn-Res；`head` z_dim*2=32。
- `conv1` 32→32 1×1；`conv2` 16→16 1×1（`VideoVAE_:286-287`）；解码 z_dim→3，`dim_mult` 反向，`temporal_upsample=temporal_downsample[::-1]=(True,True,False)`；`dims=[dim*dim_mult[-1], ...]`（234）。空间 8×/时间 4×反变换。
- **latent**：`(1,16,T_lat,60,104)`；对 N 帧视频，`T_lat=ceil((N+3)/4)=1+floor((N-1)/4)`（与 window_plan 的 latent_count 一致）。潜通道 16；位置 grid 60×104=6240 潜站点；DiT patch 后 30×52=1560 tokens/潜帧。
- `WanVideoVAE(dim=96)`（默认）；`load_vae(wan_path,"wan")` `VideoVAE_(dim=96)`；`light` `dim=24`；`light-decoder`：保留 Wan encoder（dim96），替换 `model.conv2` 与 `model.decoder` 为 light(dim24) 的（`loading.py:25-45`）。测试 `tests/test_vae_options.py:98-115` 验证 light/hybrid：encoder conv1 输出 96 vs 24；latent shape `(1,16,3,4,4)`（9帧，32×32 输入）；streaming decode `(2 latent→5 frames, next 2→4)` 与 full decode 一致。注释称 LightVAE 2.1 “retains Wan's latent scale and temporal layout at 1/4 width”（`loading.py:26`）。
- 仅 `--vae wan`（默认）用 Wan VAE 编解码；`--vae light-decoder` 用 Wan encode + Light decode；`--vae light` 都替换。`light_vae_path` 默认 `checkpoints/lightvaew2_1.safetensors`（`assets.py:6`）。
- constant scale 见 §4.5（mean/std16 数值）；latent 的标准化/反标准化在编码/解码中均执行（`wan_video_vae.py:326-328,302-305`）。
- `streaming_encode` 强制 `(T-start)%4==0`，故 rollout 传给它的 `rgb` 必须长度 17 首窗或 20 窗口或 4r 尾窗——由 `window_plan`+`prepared_window` 保证。`VAE.encode` 则自行截断尾部不完整组（ref 单帧时 T=1：`end=1` → head only）。

### 7.2 文本编码/缓存要点（已在 §3.3 详述，这里列出与推理缓存相关的接口）

- `HuggingfaceTokenizer.__call__` 返回 `(input_ids, attention_mask)`；`WanTextEncoder.forward(ids,mask)` 输出最后一层 `T5LayerNorm` → `(1,512,4096)`。
- `encode_prompt` 的输出缓存 `_prompts`（CPU bf16）上限 32；命中时 move_to_end（LRU）；每次返回时 `.to(self.device)`。
- `load_pipeline` 在 `cache_enabled and use_text` 时从磁盘读 prompt cache；命中则不加载 text encoder/tokenizer（`load_text=False`）；若未命中且需要文本才实例化 `WanTextEncoder()`、载入权重、建 tokenizer（`loading.py:100-131`）。当 `cache_enabled` 且 `use_text`：若盘 cache miss，则 `with torch.inference_mode(): context=pipe.encode_prompt(fixed_prompt).cpu()` 写盘，然后 `pipe._prompts[fixed_prompt]=context`，并把 `pipe.text_encoder=pipe.tokenizer=None; del text_encoder,tokenizer`（147-155）。此后若再传不同 prompt，`encode_prompt` 因 `text_encoder is None` 且 `_prompts` 非空会报 “different fixed prompt”。
- 若 `--no-inference-cache` 或 non-RealityView：`cache_enabled=False`，`fixed_prompt` 在 lane-change 为 None，因此会加载 text encoder；每个 case `pipe.encode_prompt(info["prompt"])` 命中/新增 `_prompts` LRU。对于 RealityView 即使 cache 关闭，`fixed_prompt` 仍非 None → `vae_cuda_graph/channels_last` 仍默认开，但 `cache_enabled=False` → 不读写盘 prompt/point cache、不卸载 text encoder。
- `prepare_text(context)` 把 `context` 从 4096→dim，并逐层线性投影成 K/V；返回的 `kv` 是 GPU bf16 tensor，大小 `num_layers×2×1×512×dim`（1.3b: 30×2×512×1536 ≈ 47M 元素 ≈94MB bf16；14b:40×2×512×5120≈210M≈420MB bf16，估算仅帮助理解显存）。

---

## 8. 加载、权重、配置、输出

### 8.1 `_weights` / `load_vae` / `student_config` / `load_pipeline`（`loading.py`）

- `_weights(path)`（14-22）：`.safetensors` → `safetensors.torch.load_file(str(path),device="cpu")`；其余 → `torch.load(path,map_location="cpu",weights_only=True)`；若 state 只有 1 个 key 且为 `state_dict`/`module`/`model_state` → 返回其中一层；否则原样。**不支持 optimizer/EMA/teacher 等封装**；README/CLI 默认直接给 safetensors。
- `load_vae(wan_path,backend="wan",light_path=DEFAULT_LIGHT_VAE)`（25-45）：内部 `load(path,dim)` 在 `torch.device("meta")` 上构造 `WanVideoVAE(dim)` 后 `vae.model.load_state_dict(_weights(path),strict=True,assign=True)`。`wan`→`load(wan_path,96)`；`light`→`load(light_path,24)`；`light-decoder`→`vae=load(wan_path,96); light=load(light_path,24); vae.model.conv2=light.model.conv2; vae.model.decoder=light.model.decoder; return vae`。其他 backend 报 ValueError。注意 strict=True 覆盖 `encoder.conv1` 等全部参数；Wan checkpoints 的 state dict 直接被当作 `WanVideoVAE.model` state（`mean/inv_std` non-persistent 不要求载入）。
- `student_config(state,model_size=None)`（48-61）：`patch=state.get("patch_embedding.weight")`；必须存在且 `ndim==5`（报 “Expected a complete DriveRender student with patch_embedding.weight”）；遍历 `DIT_CONFIGS.items()`，`config["dim"]==patch.shape[0]`（Conv3d weight 形状 `[dim,in_dim,k0,k1,k2]` → shape[0]=dim）→ 若指定 model_size 且不等于 size.lower() 报错；返回 config；否则 “Unsupported denoiser width”。所以不能从 14B 权重跑 `--model 1.3b`；配置大小由权重宽度决定而非 flag 猜测。
- `load_pipeline(checkpoint,wan_dir,config,device="cuda:0",attention_backend="auto",model_size=None,*,fused_rope=True,compile_dit=True,dit_cuda_graph=True,vae_backend=None,light_vae_path=DEFAULT_LIGHT_VAE,vae_cuda_graph=None,vae_channels_last=None,fixed_prompt=None,cache_dir=None)`（64-165）逐步：
  1. `from .acceleration import configure_dit,configure_vae`；`from .inference_cache import entry,fingerprint,read_tensor,write_tensor`（82-83）。
  2. `vae_backend = vae_backend or config.get("vae",{}).get("backend","wan")`；`dit_config=config["dit"]`（85-86）。
  3. `use_text = not dit_config.get("disable_text_cross_attn",False)`（87）。
  4. `vae_path,text_path,tokenizer_path=model_assets(wan_dir,use_text=use_text,vae_backend=...,light_vae_path=...)`（88-93）。
  5. `if vae_cuda_graph is None: vae_cuda_graph = fixed_prompt is not None`；`if vae_channels_last is None: vae_channels_last = fixed_prompt is not None`（94-98）→ RealityView 默认开、lane-change 默认关。
  6. `cache_enabled = cache_dir is not None and fixed_prompt is not None`（99）；`context=None`；若启用且有文本：`prompt_path=entry(cache_dir,"prompt",fixed_prompt,fingerprint(text_path),[fingerprint(p) for p in sorted(tokenizer_path.iterdir()) if p.is_file()])`；`context=read_tensor(prompt_path,(1,512,4096))`（101-109）。
  7. `load_text = use_text and context is None`（110）；若是才 import `HuggingfaceTokenizer,WanTextEncoder`（111-112）。
  8. `backend=resolve_attention_backend(attention_backend,device)`；`state=_weights(checkpoint)`（114-115）。
  9. `with torch.device("meta"): dit=WanModel(**student_config(state,model_size),config=dit_config,attention_backend=backend); text_encoder=WanTextEncoder() if load_text else None`（117-123）。
  10. `dit.load_state_dict(state,strict=True,assign=True); del state`（125-126）；`vae=load_vae(vae_path,vae_backend,light_vae_path)`（127）；若 load_text：`text_encoder.load_state_dict(_weights(text_path),strict=True,assign=True); tokenizer=HuggingfaceTokenizer(tokenizer_path)`（128-131）。
  11. `pipe=DriveRenderPipeline(dit,vae,text_encoder,tokenizer,null_history=config.get("inference",{}).get("null_history",False))`；`pipe.attention_backend=backend`；print options（133-145）。
  12. `pipe.eval().requires_grad_(False).to(device=device,dtype=torch.bfloat16)`（146）。
  13. 若 `cache_enabled`：`if use_text:` 若 `context is None` 则 `with torch.inference_mode(): context=pipe.encode_prompt(fixed_prompt).cpu(); write_tensor(prompt_path,context)`；`pipe._prompts[fixed_prompt]=context`；`pipe.text_encoder=pipe.tokenizer=None; del text_encoder,tokenizer`（147-155）。然后 `encoder = light_vae_path if vae_backend=="light" else vae_path`；`pipe.point_cache=(cache_dir,(fingerprint(encoder),vae_channels_last))`（156-157）。
  14. `configure_vae(vae,cuda_graph=vae_cuda_graph,channels_last=vae_channels_last)`（158）；`configure_dit(pipe,fused_rope=...,compile_dit=...,dit_cuda_graph=...)`（159-164）；返回 pipe（165）。
- 这意味着 `load_pipeline` 依赖 `config` 必须有 `dit.latent_encoder.use_point_cloud_masks/use_source_masks`；模型权重与 `student_config` 必须匹配；VAE/text 文件必须存在（`model_assets` 抛 FileNotFoundError）。`state` 键与模型构建必须严格一致（任何自定义 `history_cross_attn`/`use_history_stream` 等若与 checkpoint 的 state 键/形状不符会在 strict load 报错——因为 `history_pos_proj`/`history_attn` 的存在会变 key 集）。

### 8.2 权重清单/下载与可选 SHA

官方 repo 的权重声明（**源码行**）：

- `configs/models.json:1-20`：`repo_id="jxugl777/DriveRender"`；`models.14b.sampler="dmd"`；`checkpoints: "1"→"14b_1step.safetensors","2"→"14b_2step.safetensors","4"→"14b_4step.safetensors"`；`models.1.3b.sampler="euler"`；`"2"→"1.3b_2step.safetensors","4"→"1.3b_4step.safetensors"`。`cli.py:15-20` 把 `checkpoints` 的 key 转成 int steps，构建 basename(lower)→(model,steps)。默认 checkpoint 路径 `Path("checkpoints")/filename`（`cli.py:184`）。
- README `84-88` 表：14B 三档 1/2/4-step；1.3B 仅列 2-step。README `93-98` 下载命令列出 `14b_1step,14b_2step,14b_4step,1.3b_2step`（**未列 1.3b_4step**）。README `156` 明说 14B 支持 1/2/4 steps；README `330`、`336` 的对比图说明提到 1.3B 在 2 和 4 steps 的结果（与 models.json 的 1.3b_4step 一致，但表/下载命令漏列）。→ 记录为文档不一致（§12）。
- 共享 Wan 文件（README `100-110`）：`Wan2.1_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth`、`google/umt5-xxl/spiece.model`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json` 放 `checkpoints/Wan2.1`；`assets.py:5-9` 默认 `checkpoints/Wan2.1`、`Wan2.1_VAE.pth`、`models_t5_umt5-xxl-enc-bf16.pth`、`google/umt5-xxl`。`_required_wan_files`（`assets.py:12-18`）检查的条件：`vae_backend != "light"` → WAN_VAE；`use_text` → TEXT_ENCODER、TOKENIZER/tokenizer_config.json、TOKENIZER/spiece.model；`model_assets` 对非 wan 再要求 light_vae_path（`assets.py:33-45`）。README 下载的 tokenizer.json/special_tokens_map.json 不在 `_required_wan_files` 检查清单（仅是下载完整性；`AutoTokenizer` 可能用 tokenizer.json）——见 §12。
- LightVAE（README `298-309`）：`hf download lightx2v/Autoencoders lightvaew2_1.safetensors --local-dir checkpoints`；`--vae light-decoder|light|wan`；默认路径见 `assets.py:6`。
- 第三方（仅 RealityView 准备/重建用，不是 DriveRender 生成权重）：Pi3X `checkpoints/Pi3X`（`config.py`/YAML `pi3x_model`；README `116,120-121`）；GMOS-S `checkpoints/gmos`（README `117,123-129`）；SAM2.1 Hiera-L；`sedan.glb` 放 `checkpoints/realityview`（README `186-193`；YAML `vehicle: checkpoints/realityview/sedan.glb`，如 `realityview/config/argoverse2.yaml:10`）。`realityview/streaming/pipeline.py:65-72` 的运行时检查里只有需要重建时才要求 vehicle/Pi3X 文件存在；prepared 推理不需。
- 本地 HF 元数据快照（**非官方 repo 行，仅校验参考**）：`F:\AgenticRobot\DriveRender\assets\tree.json`，仓库 revision `855676dfc9df14343b7d2b7de4f4a2a01607b078`（`assets/repo.json`）；LFS SHA-256/字节数：
  | 文件 | 字节数 | SHA-256 |
  | --- | ---: | --- |
  | `1.3b_2step.safetensors` | 2,987,079,232 | `7fdeb3f7041f98e84a84e15bbe27d1f6c5b0028d2ad2ee5a85b2497c708fad24` |
  | `1.3b_4step.safetensors` | 2,987,079,232 | `e833cfc0b85ef351b0970d326d18c805659108fddc296309b0f02add3765845d` |
  | `14b_1step.safetensors` | 30,699,855,856 | `baf39d770ab9612cec79c381539ca831fabd2792a9c910762ab4856a5c65e4dc` |
  | `14b_2step.safetensors` | 30,699,855,856 | `28f1ec61941d81785f89f1859c52f22c93f20043c92ce1359eeafc9ebc905801` |
  | `14b_4step.safetensors` | 30,699,855,856 | `56a18d98caf8ac12038aa44825202320ab92b4aef6deda4bf5e63d631b1ce67c` |
  这些 SHA 未出现在官方源码/README 文本里；官方 repo 只提供文件名与 HF 链接（`README.md:84-110`，`models.json:1-20`）。

### 8.3 `configs/*.yaml|json|py` 与隐式 key

`configs/driverender.yaml`（全部 6 行）：

```yaml
dit:
  latent_encoder:
    use_source_masks: false
    use_point_cloud_masks: true
    use_motion_mask: true
inference:
  null_history: false
```

- 该默认配置的生效值：`source_patch_embedding.mask_patchify=None`；`point_cloud_patch_embedding.mask_patchify=Conv3d(512→dim,k=(1,2,2))`；`LatentEncoder.use_motion_mask=True`；`DriveRenderPipeline.null_history=False`。
- 代码还读取但默认 yaml **未写**的 key（全部 `.get` 默认）：
  - `dit.use_history_stream` 默认 **True**（`wan_video_dit.py:284`）
  - `dit.history_cross_attn` 默认 **False**（285）
  - `dit.disable_text_cross_attn` 默认 **False**（`loading.py:87`）→ 默认用文本
  - `dit.latent_encoder.source_init_mode` 默认 `"wan_patch_embed"`；`point_cloud_init_mode` 默认 `"wan_patch_embed"`（`latent_encoder.py:62-70`）。可选 `wan_patch_embed`（独立 `PatchEmbedding` Conv3d，加载 `rgb_patchify.patch_embedding.weight`）、`wan_patch_embed_frozen`（`rgb_patchify=None`，直接用 DiT 的 base `patch_embedding`）、`zero_init`（仍创建独立 Conv3d，权重可为 0）。
  - `dit.latent_encoder.use_source_masks` / `use_point_cloud_masks` 用直接下标 `config["use_source_masks"]`、`config["use_point_cloud_masks"]`（`latent_encoder.py:65,70`）——**必须存在**。
  - `vae.backend` 默认可选（`loading.py:85`），但 CLI 始终传 `args.vae` 默认 `"wan"`；仅直接调用 `load_pipeline(vae_backend=None)` 时读 yaml。
  - `inference.null_history` 也可缺省为 False。
- 其它配置/权重相关：`configs/model_configs.py` 的 `_SHARED_DIT`（1-8）与 `DIT_CONFIGS`（10-13）；`configs/models.json` 的 repo_id/models（1-20）；`--config` 可换 YAML（`cli.py:222` 默认 `configs/driverender.yaml`；`run_cases` 294 读）。`--config` 若含额外 key 会按上述 `.get` 读取/或让 config["dit"] 需满足结构。
- 由于 `WanModel` 构造时 `**student_config(state)` 提供 dim/ffn/num_heads/num_layers/patch_size 等，yaml **不能**改模型大小/结构；yaml 只给 `config=dit_config` 控制行为开关；`model_size` 与 patch width 只用于校验。

### 8.4 pipe/output 元数据

- `DriveRenderPipeline.__init__`（`wan_video_driverender.py:23-32`）：`dit, vae, text_encoder, tokenizer, null_history`；`_prompts=OrderedDict()`；`point_cache=None`；`dit_graph=None`；`device` 属性取 `dit.patch_embedding.weight.device`（34-36）；`torch_dtype` 取该 weight dtype（38-40）。
- `run.json`（lane-change）完整字段见 §2.1 第 7 步；`result` 字段名见 §2.1 `generate_windows` 返回：`frames,padded_input_frames,windows,denoiser_calls,scheduler_timesteps,reference_indices`（`rollout.py:120,221-227`）。`scheduler_timesteps` 是最后一次 `pipe.scheduler.timesteps.tolist()`（每窗相同，长度 steps）。
- 默认输出根 `outputs/driverender/{model}_{steps}step`（`cli.py:182-183`）；每 case 子目录 `<case["id"]>`。streaming 输出如前。

---

## 9. 加速、推理缓存（逐行语义）

### 9.1 `acceleration.py`

- `DiTGraph`（6-57）：
  - `__init__`：`model`、`signature=None`、`graph=None`、`warmup_left=3`。
  - `__call__(*args,reuse_conditions=False)`：`signature=tuple(None if x is None else (x.shape,x.dtype,x.device) for x in args)`；若首次（signature None）：强制 `reuse_conditions=False`、保存 signature、建 `torch.cuda.Stream(device=args[0].device)`、为每个非 None 参数分配 `torch.empty_like(x,memory_format=contiguous_format)` → 固定地址缓冲；若 signature 不等于已存（比如短尾窗）→ **直接 eager `self.model(*args)`，不替换已有 graph**（29-31）。`count = 2 if reuse_conditions else len(args)`：仅拷贝前 count 个参数（x 与 timestep）；`reuse_conditions=True` 时其余条件 buffer 保持上一步；否则全部 copy（34-37）。若 graph 尚未捕获：在 `torch.cuda.device(args[0].device)` 下：`warmup_left>0` → 在 side stream 跑 `self.model(*self.inputs)`，与 current stream 同步、`result.record_stream(current)`、`warmup_left-=1`、返回 result（真实输出，3 次）；`warmup_left==0` → `torch.cuda.CUDAGraph()`，`with torch.cuda.graph(graph,stream=self.stream): self.output=self.model(*self.inputs)`；保存 graph（51-54）。之后每调用 `self.graph.replay()`；返回 `self.output.clone()`（因为下一次 replay 会覆盖 output storage）（55-57）。warmup 用真实 denoising step（结果照常返回，不会白算浪费），`tests/test_acceleration.py:187-203` 验证 3 次真实调用+第 4 次 capture。
  - `configure_dit(pipe,*,fused_rope=False,compile_dit=False,dit_cuda_graph=False)`（60-81）：`fused_rope` → `dit.fused_rope=True`、每个 `block.self_attn.rotate_qk=fused_rope` 函数；`compile_dit` → `options={"triton.cudagraphs":False}`；每个 block：`attn=block.cross_attn; attn.project_kv=torch.compile(attn.project_kv,dynamic=False,options=options); block.compile(dynamic=False,options=options)`（注释：编译 K/V projection 与 normalization 一起以保持原编译 block 的 BF16 舍入）；`dit_cuda_graph` → 若 `dit.history_cross_attn` 抛 ValueError "DiT graph capture requires in-sequence history"；否则 `pipe.dit_graph=DiTGraph(dit.denoise)`。默认 CLI 三个都 True（`cli.py:66-83,123-128`）。
- `VAEGraph`（84-120）：
  - 每个 encoder/decoder 的 `graph_factory()` 新建实例（各自 `calls=0,graph=None`），所以编码器与解码器的计数分开。
  - `__call__(module,x,cache)`：`calls+=1`；`calls<=2 or not x.is_cuda` → eager `module(x,cache)`（head 与第一块常规 chunk 初始化 cache）；`calls==3` → 建 stream，`self.input=empty_like(x,contiguous)` copy(x)，在 side stream `result=module(self.input,cache)`，同步、record_stream，返回 result（warmup）；`calls==4+`：若 `x.shape != self.input.shape` → eager（短尾不捕获/不破坏）；否则 `self.input.copy_(x)`；`graph is None` 时 `with torch.cuda.device(x.device), torch.cuda.graph(graph,stream=self.stream): self.output=module(self.input,cache)` → 保存 graph；之后 `graph.replay(); return self.output.clone()`（每次 replay 同地址 input 与稳定 storage 的 feat cache 继续推进）。
  - `configure_vae(vae,*,cuda_graph=True,channels_last=False)`（123-127）：若 channels_last：`convert_conv3d_weight_memory_format(vae, torch.channels_last_3d)`、`convert_conv2d_weight_memory_format(vae, torch.channels_last)`；`vae.model.graph_factory = VAEGraph if cuda_graph else None`。注意 `vae.model` 是 `VideoVAE_`，其 `graph_factory` 类属性被实例属性覆盖；之后每次 `clear_encode_cache/clear_decode_cache` 会新造 VAEGraph，因此 rollout 每 clip 开头 `clear_cache()` 重置计数；`tests/test_vae_options.py:136-161` 验证跨窗与 reset 后输出与 eager 一致（GPU 才跑）。
- 加速/省算的其它处：RoPE 表缓存 `_rotary_tables`（`wan_video_dit.py:437-445`）；text K/V 缓存（§3.3）；`prepare_window` 每窗一次（§5.5）；last-block q slice（§5.4）；`points` 每窗 VAE encode 只在 point cache miss 时（§9.2）；prefetch 下一窗 `get_window`（§2.1）；decode 跳过 padding groups（§4.5）；VAE cache 跨窗（§4.5）。README `286-296` 的工程优化清单逐条对应这些代码（“Batched camera views …”在 streaming `ProjectedWindows`/`reconstruct` 的线程池与 Pi3X 多视角，不在 DiT；README:288-292）。

### 9.2 `inference_cache.py` 精确语义

- `fingerprint(path)`（14-17）：`path=Path(path).resolve()`；返回 `(str(path), st_size, st_mtime_ns, st_ctime_ns)`（stat 时文件必须存在，否则抛异常）。
- `entry(root,kind,*inputs)`（20-22）：`key=json.dumps(["v1-bf16", torch.__version__, *inputs]).encode()`；`Path(root)/kind/<sha256(key).hexdigest()>.safetensors`。`inputs` 中可含 tuple/list/str/int；JSON 把 tuple 序列化为 list，内部 fingerprint 为 list of 4；键 schema 版本 `"v1-bf16"` + torch 版本，所以升级 torch/缓存格式自动换 key（旧文件保留）。
- `_checksum(tensor)`（25-26）：`sha256(tensor.view(torch.uint8).numpy()).hexdigest()`（对 CPU tensor；tensor 必须 contiguous? read 时 load_file 给 contiguous；write 时 `tensor.detach().cpu().contiguous()`）。
- `read_tensor(path,shape)`（29-45）：`fields=load_file(path)`；取第一个 tensor；仅当 `tensor.shape==shape` 且 `dtype==torch.bfloat16` 且 `_checksum(tensor) in fields` 才返回；FileNotFoundError→None；`(OSError,SafetensorError,StopIteration,ValueError)` → warning "Ignoring invalid inference cache ..." 并 return None。所以盘上缓存**内嵌校验和键**，任何字节损坏/截断/被改 shape/dtype → 自动 miss 重算（`tests/test_inference_cache.py:23-44`）。
- `write_tensor(path,tensor)`（48-57）：`path.parent.mkdir(parents=True,exist_ok=True)`；在 `TemporaryDirectory(dir=path.parent)` 中写 `{checksum: tensor.detach().cpu().contiguous()}` 到 `dest`；`save_file(...)`；`dest.replace(path)` 原子替换；捕获 `(OSError,SafetensorError)` 只 warning，不阻塞生成（测试 73-78：只读缓存不阻塞）。
- **PointCache**（60-88）：
  - `__init__(settings,paths,windows)`：`settings=(root,encoder)`；`self.paths=paths`、`self.windows=windows`；`self.path=self._path()`；`latents = read_tensor(self.path,(1,16,windows[-1][1],60,104)) if self.path else None`；`chunks=[]`（63-73）。读取 shape 第三维是 `windows[-1][1]`（最后一窗的 end 潜索引 = 缓存总潜帧数；pad 模式下 = 潜帧总数向上取到 5 的倍数）。
  - `_path()`（75-81）：`inputs=[fingerprint(path) for path in self.paths]`；若任一 OSError（流式 live 投影 npz 尚未发布）→ return None（不缓存/不读盘）；否则 `entry(self.root,"points",self.encoder,self.windows,inputs)`。`self.encoder` 来自 `loading.py:156-157`：`light_vae_path` if vae_backend=="light" else `vae_path`（Wan VAE 路径；light-decoder 也用 Wan encoder）——即 **point cache 只与负责 encoding 的 VAE 文件指纹+channels_last+投影帧文件指纹+window 列表相关**；不含 DiT checkpoint/prompt/steps/sampler。`channels_last` 是 bool（可能影响数值布局但不影响数学；仍作为 key 一部分）。
  - `finish()`（83-88）：若 `latents is not None`（本来就命中）→ return；否则重新 `_path()`；若 path 非 None 且（`self.path is None or self.path == path`）→ `write_tensor(path, torch.cat(self.chunks,dim=2))`。所以只有**完整无缺的整 clip 缓存**才写盘；部分命中不会用（“A partial hit would lose causal encoder state.”）；`generate_windows` 中每次 cache miss 都跑 VAE encode 并把 `points.cpu()` 追加到 chunks（207-208）；最后一个窗口后 `finish()` 写出。
  - 读中切片：命中时 `points=cache.latents[:,:,z0:z1].to(pipe.device).contiguous()`（`rollout.py:162-164`）；跳过该窗 VAE encode，但 decoder 仍照常 decode 输出（decoder cache 不受 point cache 影响）。若只命中部分窗口的盘文件？PointCache 只有整 clip 一个文件，read_tensor 要么整 clip 命中要么 None，所以不存在部分窗命中。
  - 测试 `tests/test_inference_cache.py:46-71`：先 miss 累积 chunks→finish 写盘→再次 open 命中；encoder="light" 换 key miss；windows 变化 miss；路径顺序反转 miss；文件内容变 miss（fingerprint mtime/ctime/size；写完 bytes 必变）。
- **prompt cache 键**（`loading.py:101-109`）：`("prompt", fixed_prompt, fingerprint(text_path), [fingerprints of all files directly under tokenizer dir sorted])`；不包含 checkpoint。`read_tensor(prompt_path,(1,512,4096))`。仅 `cache_enabled= cache_dir is not None and fixed_prompt is not None`（99）时启用。
- **cache_dir 来源**：`--inference-cache/--no-inference-cache` 默认 True；`--inference-cache-dir` 默认 `.cache/driverender`（`cli.py:94-105`）；`load_generation_pipeline` 传 `cache_dir=args.inference_cache_dir if args.inference_cache else None`（`cli.py:146`）。`fixed_prompt` 只有 `realityview=all(...)` 时是 `infos[0]["prompt"]`（`cli.py:303-309`）；streaming `pipeline.generate` 永远传 `PROMPT`（`pipeline.py:119`）。故 lane-change 不使用这两类缓存。
- 推理缓存与 RealityView 投影窗口缓存（`realityview/streaming/cache.py`）是两套：前者 `.cache/driverender/{prompt,points}/...safetensors`（tensor 级、可丢弃、有校验和），后者 `outputs/realityview/streaming_cache/.../<start>-<stop>.npz`（每窗原始投影/位姿，签名由 dataset YAML 配置决定）；`README.md:266-284` 的 `--cache-dir` 指后者，`--inference-cache-dir` 指前者（`cli.py:100-105`）。

---

## 10. 测试 / 脚本（仓库内自证）

### 10.1 Tests（`tests/`）

| 文件 | 覆盖点（行号） |
| --- | --- |
| `tests/test_rollout.py`（107 行） | `prepared_window` 只 pad 尾/共享内存（14-29）；`CausalConv3d` 与显式 past pad 等价（31-38）；stub Pipe 下逐窗 decode groups：N=1,17,18,21,22,37,80（pad）→ `[1],[5],[5,1],[5,1],[5,2],[5,5],[5,5,5,5,1]`，请求区间=`windows[2:]`，并检查 writer 帧数/padded报告（40-107） |
| `tests/test_acceleration.py`（203 行） | small DiT（dim256, 2 blocks, 2 heads）配置；RoPE 表缓存两次形状调用输出 bitwise 同（63-70）；last block `output_slice` 与全量切片一致（72-83）；text_embedding/cross_attn.k 一次、latent_encoder 两窗各一次（86-117）；fused RoPE 对 12/40 heads 与 `rope_apply` 一致（GPU 119-133）；compile+graph 与 eager（135-147）；单 flag 与 references（149-169）；auto attention graph（171-185）；DiTGraph 三次真实 warmup+第4次 capture（187-203） |
| `tests/test_inference_cache.py`（78 行） | prompt key 对 text/文件改动敏感；tamper/truncate→warning+None（23-44）；PointCache live publication、encoder/window/路径顺序/内容改变→miss（46-71）；只读缓存不阻塞（73-78） |
| `tests/test_vae_options.py`（161 行） | wan_dir 搜索优先级/light 不需要 WAN_VAE/override（21-54）；默认 flags（56-71）；attention 优先级与 probe 跳过（73-91）；LightVAE/hybrid encoder dim、latent shape、streaming decode 5/4 与 full decode 一致（93-115）；`_cached_conv` 重用 storage 等价 full conv（120-134）；VAE CUDA graph 跨窗/reset 与 eager 一致（136-161，GPU） |
| `tests/test_lane_change.py`（33 行） | 按 signed shift 计数（-3:5,+3:1,-4:2,+4:3）、scene/manifest 过滤、错误方向报错列出可选 scene（9-33）；不加载模型（mock run_cases） |
| `tests/test_realityview_inference.py`（45 行） | `--example` 17 帧输出（26-29）；YAML prepared 与 `--input-dir` 等价（31-35）；非法 scene/fixed camera 被拒（37-45） |
| `tests/test_realityview_streaming.py`（181 行） | `--steps` 必填/checkpoint 名映射（49-76）；follow/orbit 输出目录不同但 windows 同（78-83）；dry-run 0/3 缺失、`[37,38) pad=19`、不改文件、cache-only 报错（85-93）；cache 键排除 padding、AV2 别名/UUID 共享、euler vs dmd 最后窗口 `(57,41)`（95-103）；只缺窗等 worker（105-119）；projector 仅可见车像素变 motion（121-141）；cache 拒绝缺 motion/越界（143-156）；replay 补最后一帧形状（158-181） |

- 测试为 `unittest`；CPU 部分可跑，带 CUDA 的用例 `@unittest.skipUnless(torch.cuda.is_available(),...)` 或需要本地权重（`test_vae_options.py:93-96`）。没有训练/蒸馏测试。

### 10.2 Scripts（`scripts/`）

- `scripts/check_environment.py:10-44`：打印 Python/PyTorch/CUDA；拒绝 `torch.version.cuda is None` 或 `"ppu" in version("torch")`；CUDA 不可用/`is_bf16_supported()` False 退出；GPU 名；BF16 matmul 32×32 校验结果 32；import `load_pipeline`、`preferred_attention_backend`、`fused_rope`、`imageio_ffmpeg`；打印 selected backend；BF16 `fused_rope` identity with zero-angle factors（q=q，(32,1536) 与 zeros(32,128) 且每对首元素=1）校验无误差；打印 ffmpeg 路径。
- `scripts/install.py:1-179`：`--attention-only` 可跳过 `pip install -r requirements.txt`；`--attention {auto,fa3,fa2,sdpa}`；`auto`：major==9 → fa3 否则 major≥8 → fa2；已有可 import 则跳过；无 nvcc 报错；`build_fa3` 下载固定 `Dao-AILab/flash-attention refs/tags/v2.8.3`（sha256 `61cd5e...`）与 `NVIDIA/cutlass dc481792...`（sha256 `f2a3a9...`），复制 cutlass include，改 setup 去掉 submodule，HOPPER build flags 只开必要项、`TORCH_CUDA_ARCH_LIST=9.0`，`build_ext --build-lib` 到 `.envs/attention/<abi>/fa3`，复制 `flash_attn_interface.py`；fa2 用 `pip --target build "flash-attn==2.8.3"`（113-141）；最后 import 自检；auto 失败只 warning（159-175）。与 `attention.extension_dir` 路径一致。
- README `58-70` 说明 BF16 GPU、PyTorch 2.10/CUDA 12.8、可选 `python scripts/install.py --attention-only`、Hopper FA3/其它 FA2、FA3 针对 BF16 head_dim128；`requirements.txt:1-3` 钉 `torch==2.10.0`、`torchvision==0.25.0`、Linux x86_64 `triton==3.6.0`。`pyproject.toml:11-28` 是 pip 依赖列表（transformers==4.57.6 等）。

---

## 11. 论文 Eq.3 / Eq.9 / Eq.10 与训练：代码有/无对照

> 论文文本来自 `paper.txt`（提取自 `paper.pdf`，有乱码但公式/编号可辨）。以下“论文”行号是本地 paper.txt 行号，不是官方 repo。

### 11.1 逐式对照

| 论文内容 | 论文位置 | 官方 repo 状态 | 证据 |
| --- | --- | --- | --- |
| 任务 `V=R_θ(I,P_tar,c_text)`（Eq.1） | `paper.txt:238-252` | 概念/入口形式；推理实现为几何投影 + prompt 条件 | `cli.py:206-242`；`rollout.py:82-121`；`prompt` 见 §3.3 |
| 覆盖感知 warp Eq.2 `G←M⊙G+(1−M)⊙W_i→t`，动态点只用对应帧、静态点跨帧 | `paper.txt:356-371` | **RealityView 离线准备实现了代码版**（`render.project` 可选 coverage_warping；`fill_static` 只填静态点、`motion` 过滤；`prepare.py:25-117`）；**streaming 推理显式关闭**（`streaming/__main__.py:71`，`config.py:50-66`）；**lane-change 训练数据生成/重投影脚本不在 repo**（`prepare_cases.py` 只是复制已准备 bundle） | `realityview/render.py:97-151`；`realityview/prepare.py:65-75`；`realityview/streaming/__main__.py:70-71`；`preprocess/prepare_cases.py:1-184` |
| **Eq.3 联合文本+几何 guidance 蒸馏**：`v̂_ψ=v_base+w_text[v_ψ(c_text,c_g)−v_ψ(∅,c_g)]+w_g[v_ψ(c_text,c_g)−v_ψ(c_text,∅)]`，`v_base=α v_ψ(∅,c_g)+(1−α)v_ψ(c_text,∅)`，`α=w_text/(w_text+w_g)`；把三个预测蒸进单学生 | `paper.txt:407-422`；附录 `paper.txt:1208-1222`（teacher 评估 full/text removed/geometry removed 三种；history 保留；geometry 包括 projected geometry+camera+reference；student 完全条件、MSE 对 guided velocity；scales w_text=2.0,w_g=1.5，`paper.txt:1351-1354`） | **缺失（paper-only / 训练期）**。推理代码没有 CFG/guidance 组合、没有 teacher、没有 condition dropout、没有 guidance scale 参数；`DriveRenderPipeline.forward` 每个 step 只调用一次 `dit.denoise`，全条件输入；CLI 无 `--cfg/--guidance` 选项。代码中的 `dmd` 不是 Eq.3 | `pipelines/wan_video_driverender.py:121-130`（唯一 velocity 调用）；`wan_video_dit.py:208-209`（仅 context 非 None 的普通 cross-attn）；`cli.py:23-120`（无 guidance 参数）；repo 搜索见 §11.2 |
| **PSR Eq.9**：每阶段冻结 2M-step teacher→M-step student；sample interval `[τ_j,τ_{j+1}]`，对 GT target 加噪得 `z_{τ_j}`，teacher 做两次 denoise 得 `z^T_{j,2}`；`v*_j=(z_{τ_j}−z^T_{j,2})/(σ_{τ_j}−σ_{τ_{j+1}})`；student MSE 拟合并初始化下一阶段；32→16→8→4→2→1 | `paper.txt:423-433`；附录 `paper.txt:1223-1248`；配置 `paper.txt:1354-1361` | **缺失（paper-only / 训练期）**。repo 无 teacher/student 两模型、无 velocity target、无 progressive 训练脚本。推理端只支持加载已蒸好的 1/2/4-step 权重并用对应步数 `FlowMatchScheduler` 采样；`--steps` choices/checkpoint 配对是刚性约束 | `cli.py:32-38,162-186`；`configs/models.json:4-18`；`diffusion/flow_match.py:5-26`；repo 无 `teacher`/`PSR`/`optimizer` 搜索命中 |
| **Eq.10 几何锚定 rollout DMD**：已 rollout 的 3 个连续窗拼接 15 latent segment `z`；冻结**双向 teacher** 与辅助 denoiser 同条件预测 clean latent `x̂_ψ,x̂_φ`；`g_DMD=(x̂_φ−x̂_ψ)/mean(|z−x̂_ψ|)`（按 sample latent 元素均值归一）；student 向 detached target `z−g_DMD` 做 MSE；辅助 denoiser 对 detached student 输出单独做 flow-matching 训练 | `paper.txt:434-468`；`paper.txt:1249-1285`；训练 `paper.txt:1362-1366`（400 steps、lr 2e-?、5 aux updates per generator，前 200 warmup） | **缺失（paper-only / 训练期）**。repo 无双向 teacher、无 auxiliary denoiser、无 `g_DMD`、无梯度/反传（rollout 全是 `@torch.inference_mode()`）；推理是因果单步/少步自回归，history 来自自身输出 | `rollout.py:81,124`（inference_mode）；`wan_video_driverender.py:121-131`（只有采样，不反传）；`diffusion/flow_match.py:19-26` 是采样的 clean+renoise，不是 Eq.10；repo 无 `teacher`/`aux`/`DMD update` |
| Eq.4 四流 `X^τ_k=[H_k;Z^τ_k;G_k;R_k]`，history/target/geometry 各自 patch embedding，references 共用 history embedding；各 ref 独立 VAE 成 1 latent；rendering validity & motion mask 嵌入加到 geometry tokens；self-attn 跨四流，cross-attn 文本；DiT 预测 velocity 只更新 target | `paper.txt:1122-1143` | **推理实现**。token 顺序 `[history(可选)|x|points|refs]`；`patch_embedding`=x；`latent_encoder.source_patch_embedding` 同用于 history 与 references；`point_cloud_patch_embedding` 独立；mask 只加 point 流；文本 cross-attn；只更新 x | `wan_video_dit.py:286-288,355-388,423-435,450-458`；`latent_encoder.py:57-84`；`rollout.py:65-78` |
| Eq.5 history 更新 `h_{k+1}=Tail_{Lh}([h_k,ẑ_k])`，生成 latent 直接用不解码重编码；L_z=5, L_h=3（`paper.txt:473-476` 训练；附录 `paper.txt:1324-1327`） | `paper.txt:1144-1157` | **推理实现**：`history=output[:,:,-3:]`；下窗直接传 `history=history`；没有 decode→encode；每个默认窗口 `Lz=5`（尾窗例外） | `rollout.py:183,192`；`wan_video_driverender.py:77-120` |
| Eq.6-8 RoPE 坐标：history `(i,u,v)`，target/geometry 同 `(H_k+j,u,v)`，reference m `(H_k+Lz+Δb+mΔr,u,v)`，Δb=8, Δr=4 | `paper.txt:1170-1201` | **推理实现**：`get_freqs` 默认 H=3,f=5,n_ref=2 → history 0..2、target/geometry 3..7、refs 16,20；fused/非 fused RoPE 见 §6.5 | `wan_video_dit.py:231-261,437-451`；`models/fused_rope.py:8-40` |
| 冻结 causal VAE + 文本编码器 + 预训练 DiT；VACE因果 VAE 首帧→1 latent、之后每 4 帧→1 latent；head chunk 输出 `4Lz−3`、后续 `4Lz` | `paper.txt:1122-1123,1158-1169` | **推理实现**：`WanVideoVAE`/`WanTextEncoder`/`WanModel`都 `.eval().requires_grad_(False)`；encode_streaming include_head；decode 4L-3 等 | `loading.py:146`；`wan_video_vae.py:292-328`；`rollout.py:193-204` |
| 参考帧相机条件：每个 ref token 关联 Plücker ray（由该 ref 相机内参与 pose 计算）；投影到 hidden 后加到 token 上，在每 block self-attn 前 | `paper.txt:387-397` | **推理实现**：`source_cam_c2w[indices]`+`target_intrinsics[indices]` 算 Plücker → `reference_camera` → `cam_encoder` 加到每个 block 的 token | `rollout.py:65-78`；`camera.py:6-22`；`wan_video_dit.py:191,203,362-388` |
| 监督训练：3 连续 AR 窗（各 5 视频 latent，3 history latent，2 ref images），GT history teacher forcing，平均 flow-matching loss over 3 windows；text encoder/VAE frozen，AdamW lr `10^-?`、wd 0.01，384×672 20k→480×832 10k；条件 dropout（text/geometry/camera 各0.2，refs 联合0.15，首窗 history 0.8 替换高斯噪声，point latent p0.5 噪声插值系数0.1） | `paper.txt:1322-1349`；主文 `paper.txt:471-479` | **全部缺失（训练期 paper-only）**。推理复用的是同一结构/数据约定（四流、H=3/refs=2 对 lane-change、mask），但没有 loss/优化器/teacher forcing；首窗 history 在代码是 seeded noise 或 zeros（不是“复制首帧”再随机 0.8 替换）；无 dropout；无 point latent 噪声插值 | `README.md:34`；repo 搜索见 §11.2；代码首窗 history `wan_video_driverender.py:85-101`（zeros/noise，无复制首帧）；无 `random`/dropout 在训练意义上 |
| 数据 curation（Pi3X 点云、静态过去5帧、动态当前帧、±1/2/3/4m 相机平移 double-reprojection、cross-camera pairs、Qwen3-VL 描述、78,876 序列） | `paper.txt:1287-1321` | **缺失（训练期 paper-only）**：repo 有原始数据集预处理（PandaSet/nuScenes/Waymo/AV2 的 images/lidar/pose/dynamic_masks 等）和 RealityView 推理投影，但没有论文所述的 drive NVS 训练对生成/重投影/Qwen 描述脚本；`README.md:34` 说要未来发布“tools for building datasets” | 目录列表 `preprocess/*`（原始数据转换）；`preprocess/prepare_cases.py:1-184` 只搬运；README:34 |
| 蒸馏训练细节（joint guidance 800 steps w_text=2.0,w_g=1.5；PSR 32,16,8,4 各1000 steps；rollout DMD 400 steps 5 aux updates per gen after 200 warmup；lr 等） | `paper.txt:1204-1285,1350-1385` | **缺失（训练期 paper-only）** | 同上；repo 无 `optimizer`, `AdamW`, `backward(`, `teacher`, `PSR`, `loss`（`gloss` 子串除外） |

### 11.2 “整个 repo”搜索证据（已实际执行）

在 `DriveRender-official` 整个 checkout（含 outer + 嵌套 `DriveRender/` 重复副本；排除 `.git`）的所有 `*.py, *.md, *.yaml, *.json, *.txt` 里：

- `AdamW`：0 命中；`optimizer`：0；`backward(`：0；`teacher`：0；`PSR`：0；独立 `loss`：0（只有 `vehicle.py:54,69` 的变量 `gloss` 与 README:39 词内子串命中，非损失函数）。
- `distill`：仅 README:34（“We plan to release the training code and tools for building datasets in a future update.” 附近）与 README 摘要/正文叙述，**无实现代码**。
- `dmd`：仅 `configs/models.json:5`（14b 默认 sampler）、`diffusion/flow_match.py:7,22`（sampler 名字/注释）、`cli.py:41`（`choices`）以及测试的 CLI 参数；**没有任何 DMD 训练/分布匹配更新实现**。
- `training`：只出现在数据 split 名（preprocess、data_list、config 帮助文字）、Pi3X wrapper `is_training=True`（`realityview/streaming/graph.py:48`，这是 Pi3X 模型内部开关，不是 DriveRender 训练）、以及 README:34 的“未来发布训练代码”。
- `requires_grad`：仅 `loading.py:146`（`.requires_grad_(False)` 推理冻结）；`inference_mode`：`rollout.py:81,124`、`loading.py:150`、`wan_video_dit.py:32`（probe）。
- 因此：**论文 Eq.3/9/10 与整套训练（含蒸馏）为 paper-only；官方 repo 只发布推理/采样 + 工程加速 + 数据前处理/推理准备工具**。README:34 是官方自述（未来更新训练代码和建数据工具）；不是从 README 推断，search 结果与目录结构独立支持。

### 11.3 推理代码里“看起来像训练 DMD 但实际不是”的点（避免误读）

- `--sampler dmd` / `FlowMatchScheduler`（`diffusion/flow_match.py:5-26`）：推理采样；clean estimate + re-noise；无参数更新，无 teacher/aux。
- `"student"` 字样（`cli.py:30` help、`loading.py:52` error message、`latent_encoder.py:13` docstring）只指已发布的学生 checkpoint；repo 没有其 teacher 权重/配对。
- `dmd` 采样器的随机性：`torch.Generator().manual_seed(seed)` 每窗重新初始化（`pipeline.py:121`），因此不是训练中跨 step/跨 batch 的固定 generator；若想复现输出，相同 seed/输入/环境预期一致（DMD 中间步随机但 seed 固定）。
- 文本/几何/相机 dropout 是训练时为了 CFG 鲁棒性（paper.txt:1336-1348）；推理代码的 cross-attn 总是 full context（或 text_encoder None 时直接跳过整个 cross-attn），没有 null-condition 分支（`wan_video_dit.py:208-209`）。

---

## 12. 不一致 / 细微处 / 易错点清单

1. **README 1.3B 权重条目不全**：README:87 表只列 `1.3b_2step.safetensors`，README:93-98 下载命令只列 `1.3b_2step`，但 `models.json:12-18` 有 `1.3b_4step.safetensors`，`cli.py:15-20,32-38` 接受 `--model 1.3b --steps 4`，README:330/336 还展示 “1.3B results at 2 and 4 steps”。按代码 `models.json` 为准；README 漏列 1.3B 4-step 下载。`README:156` 只介绍 14B 的 1/2/4 步，未提 1.3B 也可 4 步。
2. **论文训练组件缺失**：见 §11。README:34 明说 training code/tools future；不能把论文 Eq.3/9/10 当作 repo 已实现。DMD 名称冲突见 §11.3。
3. **论文首窗 history 训练策略 vs 推理代码**：论文附录 `paper.txt:1344-1346`：首窗用初始帧复制构造 history，并以 0.8 概率替换为高斯噪声；代码 `wan_video_driverender.py:85-101` 首窗 history = 第二份 seeded noise 的前 3 潜帧（默认，count=2）或全零（`null_history=True`/`use_history_stream=False`），**不复制初始帧**、无随机 0.8。两者不是同一算法阶段（训练 vs 推理），但比较实现时不能混写。
4. **论文训练固定 2 refs/3 history/3 windows vs 推理 RealityView**：论文训练配置（`paper.txt:1324-1327`）每窗 2 refs、3 history latents；推理 RealityView `history_video=None` → **0 refs**，`source_cam_c2w=None`，且 README:89 自述 “DriveRender has not yet been trained on RealityView data at scale … early preview”。lane-change 推理才是 2 refs + 3 history。不要据论文说所有推理都有 2 refs。
5. **`dmd` 采样器与论文 DMD 是不同对象**（§11.3）。`--sampler dmd` 的 re-noise 不是 Eq.10 的 normalized DMD update。
6. **RoPE “替换 FP64”并不彻底**：`README:290` 说 replaced FP64 RoPE with fused FP32；但默认未启用 `--fused-rope` 时 `rope_apply` 仍 `x.to(torch.float64)`/complex128（`wan_video_dit.py:116-122`），复指数表本身是 double（`precompute_freqs_cis`，110-112）。CLI 默认 `fused_rope=True`，所以常规运行走 fused FP32；回退/`--no-fused-rope` 仍是 FP64 精度路径（输出转回 bf16）。说法是性能描述，不是两条路径都 FP32。
7. **默认配置只暴露 6 行，很多开关隐式**：`configs/driverender.yaml` 没有 `use_history_stream/history_cross_attn/disable_text_cross_attn/source_init_mode/point_cloud_init_mode/vae.backend` 等；其默认值散落在 `.get`（`wan_video_dit.py:284-285`、`loading.py:85-87`、`latent_encoder.py:60-70`）。`use_source_masks`/`use_point_cloud_masks` 无默认（直接下标）必须提供。若要复现“默认官方配置”，需同时知道这些代码默认。
8. **`assets.py` 的 tokenizer 必需文件清单 < README 下载清单**：`_required_wan_files` 仅检查 `tokenizer_config.json`、`spiece.model`（`assets.py:17-18`）；README:107-108 还下载 `tokenizer.json`、`special_tokens_map.json`。`default_wan_dir` 的“完整”判定只看 `_required_wan_files`，可能把缺 `tokenizer.json` 的目录判为可用；实际 `AutoTokenizer.from_pretrained` 是否成功取决于 transformers/文件。另 README 下载命令选 Wan-AI/Wan2.1-T2V-1.3B 却放共享 `checkpoints/Wan2.1`（README:104-110），`default_wan_dir` 也支持 legacy `Wan2.1-T2V-1.3B/14B` 目录（`assets.py:21-30`），两处目录名不同但可工作。
9. **`window_plan` 的 padded 与 `padded_input_frames` 含义**：它是 `windows[-1][3]-frame_count`（最后一个 p1 减真实帧数），不是实际复制到输入 tensor 的总 padding（后者包含此前所有尾窗的 clip？实际上中间窗口不超 N，只有最后窗口超；对 pad 模式可能达 17–19 帧，对 cut 模式 0–3 帧）。对 N=18 pad 仅最后窗超标 19；`docs`/报告名容易误解为“额外生成帧”，实际这些是**输入端**重复末帧给 VAE/camera 的长度。输出 writer 永远严格 N 帧（`written==frame_count`）。
10. **N=18 的 pad 末窗模型前向输入 20 帧但只输出 1 帧**：`valid=min(p1,N)-p0=1`，`groups=1`，但 point cloud 流 latent 是 5 个（20 帧编码）→ DiT 处理 5 个 latent target 但只有一个真实潜帧对应真实输出；decoder 只 decode 1 个 latent（因为 groups=1）后写 1 帧。即 padded 窗口消耗完整 20 帧 encode+5 latent DiT，但 decode 只对前 groups 个 latent（对应真实+补帧最少的第一个 4 帧组）。`padded_input_frames` 报 19 与 `groups` 机制齐读才完整；不要误认为所有 padded latent 都 decode。
11. **`null_history` 只影响首窗**（§5.2）；且 `count=2` 时第二个噪声样本仅用于首窗 history，不用于任何后续窗。`seed` 每窗重置（初始噪声/DMD），与 `random.Random` 跨窗推进不同（§4.3）。
12. **`use_history_stream=False` 的时间坐标偏移**：并非从 0 开始，而是 `f_src=f` → target/geometry 用 `time[f:2f]`（§5.3）。`history_cross_attn=True` 时 `configure_dit` 的 `dit_cuda_graph=True` 默认会报错，必须显式 `--no-dit-cuda-graph`（`acceleration.py:78-81`）。这些是自定义 config checkpoint 才走的分支，默认配置不会触发。
13. **`reference_indices` 的“首尾”**：代码不是固定选首尾，而是 `random.Random(seed).sample(pixel_frame_span,2)` 后 `sorted`；span 是窗口的 `[p0,p1)`（首窗 0..16，续窗 17..36 等），所以首窗不可能选到 17 之后，续窗不会重选已生成范围外的帧；采样可能落在 padded 索引，最后由 `min(i,N-1)` 夹回最后一真实帧。若要“首尾帧”行为是误解（例如 seed=0 下具体是哪两帧需实跑 Python 的 `random.Random(0).sample(list(range(17)),2)`；本档不运行模型，也不应以示例猜测所有 seed）。
14. **`encode_references` 的 VAE.encode 会清 encoder cache**：它在生成开始前把所有窗 refs 都算完再进 `generate_windows`；若试图把 refs encode 懒加载到窗循环中，会与 point-cloud streaming encoder 缓存冲突（代码特意注释 `rollout.py:100`）。复现/改写实现时必须保留“refs 全部预先 encode”的顺序。`VAE.encode()` 对完整 clip 会截掉非 4 帧尾组（`wan_video_vae.py:295`），但 references 都是单帧所以只产 1 latent。
15. **`rollout.generate` 输出不像“generate_stream API”**：它是同步 generator loop、需要 caller 提供带 `.append_data` 的 writer；没有返回视频张量或 async generator。`generate_windows` 返回统计 dict；`generate` 在此 dict 上增加 `reference_indices`。外层 `cli` 才写 mp4/run.json。
16. **`--steps` 必须是 checkpoint 对应值**：CLI choices 只允许 1/2/4；`resolve_model` 对已知文件名冲突报错；但若给自定义 checkpoint 文件名不在 CHECKPOINTS 且显式 `--model`，仍必须 `--steps` 是该 model `models.json` 的某个 key（1.3b 不能选 1）。`--sampler` 可自由覆盖；测试 `tests/test_realityview_streaming.py:63-76` 验证 5 个 model/steps 映射。`model_size` 只是校验，权重宽度决定实际模型配置（`student_config`）。
17. **固定 prompt 缓存/文本编码**：仅有盘 prompt cache 命中时 `text_encoder` 不加载；此时 `pipe.encode_prompt(other_prompt)` 会抛 “different fixed prompt”（`pipeline.py:46-50`），不是回退到重新编码。对 lane-change 无盘 cache，`_prompts` LRU 可容纳多 case prompt（最多 32），跨 case 复用；但 `pipe` 只创建一次（`cli.py:304-309`），所以 batch 中不同 prompt 会依次编码缓存，不代表有 guidance。
18. **文本 pad 位置只是在 T5 输出后置零**：cross-attn 没传 padding mask（§3.3），所以 512 keys 全部参与 softmax；不要把“zero-fill 512”理解为 “只在 512 中有效 token 上做 attention”。缓存 tensor 固定 `(1,512,4096)`；`masked_fill_` 仅对 T5 输出做 0；`text_embedding` 的 bias 会把 0 变成非零后再作为 K/V（代码无额外 mask）。
19. **`mask_patchify` 的 512 通道语义**：不是 512 个独立 mask；是 `(alpha,motion)` × 4 个时间子帧 × 8×8 空间块 = 512。`history_mask` 前 256=1 也是按 alpha 的 4×8×8 flatten 通道；不是前 256 个 token。`pack_masks` 首窗 prepend 3 份首帧 mask 是代码技巧，使 17 像素帧映射到 5 个 latent 的 20 帧 slot；若新增/修改首窗长度需同步改 `t=4,y=8,x=8` 假设。
20. **默认配置里 `use_source_masks:false` 使 `history_mask` 代码分支不可达**：pipeline 的 `history_mask` 只有 source `mask_patchify` 非 None 才创建（`wan_video_driverender.py:102`）；默认 yaml 下 history tokens 只用 RGB VAE latent（`source_init_mode` 默认 wan_patch_embed 的独立 patchify），不加 alpha/motion。论文说 mask 加到 geometry tokens，代码默认确实只加 point geometry（history 不加）。
21. **`--vae light-decoder` 的 point cache encoder key**：`loading.py:156-157` 在 `vae_backend=="light"` 时用 `light_vae_path`，否则用 `vae_path`（Wan VAE）——因为 light-decoder 只替换 decoder，point encoding 仍 Wan，所以 key 用 Wan 正确；`light` 全换时 encoder 输入权重是 light 文件，key 用 light。`pipe.point_cache` 只在 `cache_enabled`（fixed_prompt 非 None）时设置。若在 streaming/prepared RV 切 `--vae` 而未清 `.cache/driverender`，cache key 里 encoder 指纹会变（light vs wan），不会误用旧点云 latent；但 prompt cache 不含 VAE，共用 prompt 是安全的（prompt 只依赖文本编码器/权重，不依赖 VAE）。
22. **图像/相机 float 精度**：`load_sample` 把 c2w 与 intrinsics 转 float32；`inspect_input` 对 world 首帧做 float64 求逆只用于奇异检查；`get_plucker_embedding` 以 cam_c2w dtype 运算（float32）再 cast bf16；`camera_tokens` 用 `torch.as_tensor(...,dtype=torch.float32)`。`pose` 的旋转/平移必须有限、末行 `[0,0,0,1]`；`intrinsics[0:2]>0`（`dataset.py:108-121`）。streaming `Projector.targets` 也转 float32（`reconstruction.py:61-62`），与 prepared `load_sample` 的 float32 一致。
23. **代码里没有真正的 `VideoDataset`/`inspect_input` 训练对加载**：`FrameSequence` 只读 RGB；alpha/motion 来自 npz；history 的 `frames_src` 与 points 的 `frames_pc` 共享同一时间戳校验（`dataset.py:76-97`）。`frames_src` 图像本身只在 lane-change 的 reference/history 输入用；`frames_pc` 是几何条件，**不是**用于 VAE history 的源视频。不要把 `history_video` 误当预投影的 `point_cloud_video`。
24. **README 的 “frame 17 smoke run” 与 `--max-frames`**：`dataset.inspect_input` 先对全量目录做严格校验（count 仍是 meta 的完整计数），再返回 `num_frames=min(count,max_frames)`；`load_sample` 只取前 `num_frames`，所以 `--max-frames 17` 只跑首窗；`--max-frames` 不能取 18..（0 或 ≥17，`cli.py:248-249`）。RealityView `realityview.inference` 的 `--max-frames` 同样可用，但 `check_fixed_projection` 禁止在 prepared inputs 上改 trajectory/num_frames 等（`config.py:233-246`）。`num_frames` 在 `realityview/config.frame_count` 里必须 int ≥17，非 bool（`type(count) is not int` 检查，69-73）——YAML 中写成字符串不行。
25. **Wan dir 默认选择细节**（`assets.py:21-30`）：按 model 决定 legacy 目录优先顺序（1.3b: `Wan2.1-T2V-1.3B` 先于 `14B`；14b: `14B` 先于 `1.3B`），但 `checkpoints/Wan2.1` 永远最先；只检查 `_required_wan_files(vae_backend)`（不含 light 文件——`default_wan_dir` 里 `_required_wan_files(vae_backend)` 未传 `use_text` 默认 True；`light` backend 时不要求 WAN_VAE，所以可能选中共享目录；`model_assets` 才检查 light_vae_path）。返回第一个所有 required 都是文件的目录；否则返回第一个存在的目录；否则 DEFAULT。`test_vae_options.py:21-54` 有验证。
26. **`driverender/dataset.py` 对 `masks["shape"]` 转换**：`tuple(int(v) for v in masks["shape"])`（52）；`unpackbits(...,count=pixels)` 若 packed 多出尾比特会被截到 pixels；`reshape(shape).view(bool)` 要求每帧像素数整除 8（480×832 满足）。`packed_size=(prod+7)//8`；如果 packed 长度偏大但不等于 packed_size 会拒绝（74）；`np.unpackbits(masks[k],count=pixels)` 对稍长也会截断。小端/大端：`np.packbits` 默认 big-endian；`np.unpackbits` 默认同，所以自洽；外部准备工具需用同默认（`prepare.py:154-155` 用默认）。
27. **`run_cases` 的 `--overwrite` 检查只看 `generated.mp4` 或 `run.json` 存在**（`cli.py:295-302`）；partial 文件不算（可能残留）；streaming 只看 `plan.output.exists()`（`__main__.py:87-88`）且输出是一个 `generated.mp4` 路径。`--overwrite` 不清理 projection cache（README:282 “Keeps cached projections”）。`--dry-run` 仍做 inspect_input/validate_case 的磁盘校验但不写。
28. **`assets/tree.json` SHA 非官方源码行**：仅作为本地 HF 下载快照；官方 repo 没有 SHA256 清单。若需真实验证，应 `sha256sum` 本地权重比对快照；本档未对 3GB/30GB 权重大文件重算哈希（只读元数据快照）。

---

## 13. 维护者快速核对表（在哪里看什么）

| 想确认的事 | 直接看 |
| --- | --- |
| CLI 参数/默认值/默认 checkpoint 与 output | `driverender/cli.py:23-120,162-186,188-203,245-350` |
| 目录/meta/掩码/相机校验与归一化 | `driverender/dataset.py:45-195` |
| 窗口公式与首窗/续窗 17/20 | `driverender/rollout.py:16-29`；tables §4.1 |
| 窗口循环/refs/VAE cache/writer | `driverender/rollout.py:32-121,125-227` |
| pixel→tensor / tensor→frames | `driverender/streaming.py:7-17` |
| mask 展开、初始 noise/history、步进循环 | `driverender/pipelines/wan_video_driverender.py:11-17,42-131` |
| token 顺序、RoPE、block、head、文本 KV | `driverender/models/wan_video_dit.py:139-261,264-459` |
| mask/RGB patch embedding | `driverender/models/latent_encoder.py:6-84` |
| VAE causal cache / 压缩 / encode/decode API | `driverender/models/wan_video_vae.py:7-49,195-345,348-409` |
| UMT5 词表/层/掩码 | `driverender/models/wan_video_text_encoder.py:40-61,124-164` |
| Plücker rays | `driverender/utils/geometry/camera.py:6-22` |
| sigma 曲线/step（euler/dmd） | `driverender/diffusion/flow_match.py:5-26` |
| 权重加载/LightVAE/accel/cache 开关 | `driverender/loading.py:14-165`；`driverender/assets.py:1-45` |
| 模型结构常量 | `driverender/configs/model_configs.py:1-13` |
| 权重文件名/默认 sampler | `driverender/configs/models.json:1-20`；`driverender/configs/driverender.yaml:1-7` |
| CUDA graph/编译/fused RoPE/VAE graph | `driverender/acceleration.py:6-127`；`driverender/models/fused_rope.py:1-40`；`driverender/models/wan_video_dit.py:18-81` |
| prompt/point cache / 指纹与校验 | `driverender/inference_cache.py:1-88`；`driverender/loading.py:94-159` |
| RV 推理入口/流式/投影缓存/车模型 mask | `realityview/inference.py:10-46`；`realityview/streaming/{__main__,plan,pipeline,cache,reconstruction}.py`；`realityview/render.py:117-163`；`realityview/prepare.py:25-157` |
| 论文 Eq./训练对照 | `paper.txt:407-468,1122-1285,1322-1385`；本档 §11 |
| 测试/脚本 | `tests/test_*.py`；`scripts/check_environment.py`；`scripts/install.py` |

---

## 14. 审计边界声明

- 本档所有“代码行为”均有上列 `file:lines`；本档未运行 `inference.py` 或加载 `.safetensors`（无 GPU / 未调用模型）。
- 关于权重 SHA 的数值来自本地 HF 元数据快照（`assets/tree.json`），不是官方 repo 的行；官方源码只声明文件名/仓库（`models.json:1-20`, `README.md:84-110`）。
- 关于论文的内容来自 `paper.txt`（本地提取的 `paper.pdf`），其行号不是官方 repo 行号；代码缺失训练的结论由 repo 全量搜索 + 目录结构 + README:34 三方面支持，不单凭 README。
- 未审计 `preprocess/*` 的每个数据转换分支、Pi3X/GMOS/SAM2 的第三方代码、以及 `realityview/vehicle.py` 的渲染细节（这些不属于 DriveRender 生成器推理核心）；涉及它们的地方只写了与生成器输入/前提相关的接口事实。
