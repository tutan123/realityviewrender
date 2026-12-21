# Open-source reproducibility audit — one-step / pixel-space generative rendering & driving world models

Audit of 16 GitHub repositories associated with AnyFlow, FlashRender, MeanFlow/iMF, PixelFlow, JiT, PixelDiT, DiP, Pixel Mean Flows, PiD, GenOne, Waypoint-2, mini-reality-view and open-revisualizer.

**Checked:** 2026-12-20T15:16:33Z (23:16:33 Asia/Shanghai). **Metadata/trees:** GitHub REST API, unauthenticated, fetched 2026-12-20 15:09:24Z–15:10:11Z UTC. **Text evidence:** raw.githubusercontent.com README/LICENSE/training docs at the recorded default-branch tree.

**Scope and method.** This is a metadata/document/code-tree audit, not a training run. No repository was cloned, built, trained or benchmarked. *Training code present* means README-based training instructions plus matching code files in the recursive git tree at `tree_sha`; it does not mean the code was executed. Stars/forks are point-in-time GitHub API counts and are not evidence of quality. `pushed_at` is code push; `updated_at` can change for metadata/stars. Full machine-readable evidence, tree SHAs and per-repo timestamps are in [`repos.json`](repos.json).

**Rate limiting.** GitHub's unauthenticated core API limit was 60 requests/hour (checked at audit time); calls were cached and no authentication or external model API was used. Raw GitHub content is outside the REST core quota.

## Summary table

| Repository (officiality) | License | Stars | pushed / updated (UTC) | Default branch | Train / Infer code | Pretrained weights |
|---|---|---:|---|---|---|---|
| [AnyFlow (1.0 and 2.0)](https://github.com/NVlabs/AnyFlow) (official) | Apache-2.0 | 639 | 2026-12-10 / 2026-12-20 | `main` | yes / yes | released (HF collections) |
| [FlashRender](https://github.com/byeongjun-park/FlashRender) (official) | Apache-2.0 | 19 | 2026-12-18 / 2026-12-18 | `main` | yes / yes | released |
| [MeanFlow — official JAX](https://github.com/Gsunshine/meanflow) (official) | MIT | 633 | 2026-03-13 / 2026-12-16 | `main` | yes / yes | MF-B/4 (Google Drive) |
| [MeanFlow/iMF — unofficial PyTorch (haidog-yaqub)](https://github.com/haidog-yaqub/MeanFlow) (unofficial) | MIT | 1232 | 2026-12-15 / 2026-12-14 | `main` | yes / yes | none advertised |
| [MeanFlow — unofficial PyTorch (HaoyiZhu)](https://github.com/HaoyiZhu/MeanFlow-PyTorch) (unofficial) | MIT | 128 | 2025-07-17 / 2026-09-04 | `main` | yes / yes | converted SiT-B/4 (Google Drive) |
| [Improved Mean Flows (iMF) — official](https://github.com/Lyy-iiis/imeanflow) (official) | MIT | 374 | 2026-02-27 / 2026-12-14 | `main` | yes / yes | released |
| [PixelFlow](https://github.com/ShoufaChen/PixelFlow) (official) | MIT | 324 | 2025-05-11 / 2026-11-27 | `main` | yes / yes | released |
| [JiT (Just Image Transformer)](https://github.com/LTH14/JiT) (official) | MIT | 2592 | 2025-12-08 / 2026-12-17 | `main` | yes / yes | released (Dropbox folder) |
| [PixelDiT / PixelDiT2](https://github.com/NVlabs/PixelDiT) (official) | NVIDIA NSCLv1 (non-commercial) | 1036 | 2026-10-16 / 2026-12-18 | `master` | yes / yes | released (HF: C2I, T2I) |
| [DiP — Taming Diffusion Models in Pixel Space](https://github.com/NJU-PCALab/DiP) (official) | No license found | 84 | 2026-06-15 / 2026-12-20 | `main` | yes / yes | released |
| [Pixel Mean Flows (pMF) — official](https://github.com/Lyy-iiis/pMF) (official) | MIT | 307 | 2026-02-19 / 2026-12-03 | `main` | yes / yes | released |
| [PiD — Pixel Diffusion Decoder](https://github.com/nv-tlabs/PiD) (official) | Apache-2.0 | 1098 | 2026-07-22 / 2026-12-10 | `main` | yes / yes | released |
| [GenOne](https://github.com/lty2226262/GenOne) (official placeholder) | No license found | 18 | 2026-12-08 / 2026-12-16 | `main` | no / no | coming soon |
| [Waypoint-2 — linked official repo is Overworldai/world_engine](https://github.com/Overworldai/world_engine) (official-associated inference repo) | GPL-3.0 | 199 | 2026-09-30 / 2026-12-13 | `main` | no / yes | Waypoint-1.5 on HF; no Waypoint-2 |
| [mini-reality-view](https://github.com/TarunTomar122/mini-reality-view) (unofficial) | No repository-level license found; third-party components non-commercial | 23 | 2026-12-06 / 2026-12-18 | `main` | yes / yes | local paths only |
| [open-revisualizer](https://github.com/waleedsworld/open-revisualizer) (unofficial) | MIT code; data/Difix non-commercial | 14 | 2026-12-05 / 2026-12-15 | `main` | yes / yes | per-scene; demo assets in repo |

Rows marked unofficial are included because the task explicitly asks for exact unofficial PyTorch MeanFlow URLs. `Waypoint-2 — linked official repo` is not a Waypoint-2 implementation at the audited commit (details below).

## Detailed records

### AnyFlow (1.0 and 2.0) — official

- **URL:** [NVlabs/AnyFlow](https://github.com/NVlabs/AnyFlow) · **Official/unofficial basis:** NVlabs repository; root README hosts the official AnyFlow 1.0 and AnyFlow 2.0 projects.
- **License:** Apache-2.0 (SPDX: `Apache-2.0`). Root LICENSE and AnyFlow2.0/LICENSE are Apache-2.0; README says each checkpoint has its own license.
- **Stars:** 639 · **Forks:** 32 · **Default branch:** `main` · **Created:** 2026-03-24T14:57:50Z · **Pushed:** 2026-12-10T23:38:47Z · **Updated:** 2026-12-20T13:08:18Z · **Metadata checked:** 2026-12-20T15:09:24Z
- **Tree:** `4574824f514fbd34db6e67e4e80ba52dd31e254c` (not truncated; 403 entries). **README:** [README](https://github.com/NVlabs/AnyFlow/blob/main/README.md).
- **Key README claims:**
  - AnyFlow 1.0: any-step video diffusion using on-policy flow-map distillation; supports causal and bidirectional video models and 1.3B-14B scales.
  - AnyFlow 2.0: unified diffusion-distillation framework for T2I, T2V, T2AV, Ref2VA, video world modeling and streaming generative rendering; data-free bidirectional distillation and autoregressive post-training.
- **Code present:** training **yes**, inference **yes**. Evidence: `AnyFlow1.0/anyflow/trainers/trainer_wan_anyflow_onpolicy.py`; `AnyFlow1.0/anyflow/trainers/trainer_far_wan_anyflow_pretrain.py`; `AnyFlow1.0/options/train/`; `AnyFlow1.0/demo.py`; `AnyFlow2.0/anyflow/trainers/trainer_flux1_anyflow2.py`; `AnyFlow2.0/anyflow/trainers/trainer_wan_anyflow2.py`; `AnyFlow2.0/options/train/`; `AnyFlow2.0/demo.py`; `AnyFlow2.0/main.sh`.
- **Pretrained weights:**
  - [AnyFlow 1.0: FAR-Wan2.1 1.3B/14B and Wan2.1-T2V 1.3B/14B Diffusers checkpoints](https://huggingface.co/collections/nvidia/anyflow) — Released on Hugging Face; four named links in AnyFlow1.0/README.md.
  - [AnyFlow 2.0 LoRA collection (FLUX.1-Dev, FLUX.3-Base, Wan2.1-T2V-14B, H3 T2VA-33B, H3 Ref2VA-33B)](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) — Released on Hugging Face; base models must be downloaded separately, several with their own licenses/access conditions.
- **Dataset requirements:** AnyFlow 1.0: prompt/video dataset in its WebDataset/tar layout; docs/DATA.md and a small dc-ai/vidprom_dummy example are supplied. Base Wan2.1 models required. AnyFlow 2.0: dc-ai/AnyFlow2-Dataset includes ~250K T2I prompts, ~248K T2V prompts, Ref2VA-20K reference media (two zip volumes) and 813 OmniVBench cases. FLUX.1-Dev, FLUX.3-Base, Wan2.1-T2V-14B and MiniMax-H3 bases downloaded separately. License/access of prompts, Omni-R2V-derived references and base models must be checked individually.
- **Reported hardware:**
  - AnyFlow 1.0 README commands: one node x 8 GPUs (no GPU model stated); models span 1.3B-14B.
  - AnyFlow 2.0 README training table: 16 x GB200 per flagship config; ~3.4 h (FLUX.1, 3,000 iters), ~4.3 h (FLUX.3, 3,000 iters), ~8.0 h (Wan2.1-14B, 1,000 iters), ~14.0 h (H3 T2VA, 1,000 iters), ~53.6 h (H3 Ref2VA, 1,000 iters). Single-machine examples use 4 GPUs; Slurm examples use 4 nodes.
- **Reported VRAM:** Not reported in READMEs or checked configs.
- **Reproducibility caveats:**
  - Two self-contained subprojects share one repository; use the documented sparse checkout to avoid pulling the other project.
  - Flagship AnyFlow 2.0 training is 16-GB200 scale; no 12GB configuration, peak-memory figure or measured runtime is provided.
  - Base models, LoRA checkpoints and datasets have separate licenses/access; large dataset archives and multi-volume Ref2VA extraction add setup steps.
  - README resource/time numbers are author reports, not independently reproduced in this audit.
- **Additional links:** [AnyFlow1.0 README](https://github.com/NVlabs/AnyFlow/blob/main/AnyFlow1.0/README.md) · [AnyFlow2.0 README](https://github.com/NVlabs/AnyFlow/blob/main/AnyFlow2.0/README.md) · [Paper 1.0](https://arxiv.org/abs/2605.13724) · [Paper 2.0](https://arxiv.org/abs/2612.05524).

### FlashRender — official

- **URL:** [byeongjun-park/FlashRender](https://github.com/byeongjun-park/FlashRender) · **Official/unofficial basis:** Author-owned repository; README explicitly says official PyTorch implementation of the paper.
- **License:** Apache-2.0 (SPDX: `Apache-2.0`). LICENSE and README agree.
- **Stars:** 19 · **Forks:** 1 · **Default branch:** `main` · **Created:** 2026-08-07T05:01:00Z · **Pushed:** 2026-12-18T03:40:48Z · **Updated:** 2026-12-18T03:38:29Z · **Metadata checked:** 2026-12-20T15:09:25Z
- **Tree:** `fb8ac6b21a80e3d3befc9a0b664648b791e6ee75` (not truncated; 530 entries). **README:** [README](https://github.com/byeongjun-park/FlashRender/blob/main/README.md).
- **Key README claims:**
  - Camera-controlled video-to-video retake with video MeanFlow; 4-NFE sampling.
  - Three-stage recipe: multi-step flow matching, MeanFlow few-step training, then on-policy flow-map distillation.
- **Code present:** training **yes**, inference **yes**. Evidence: `train.py`; `train_meanflow.py`; `train_onpolicy.py`; `extract_features.py`; `inference.py`; `evaluate.py`; `download_model.py`; `configs/`.
- **Pretrained weights:**
  - [Stage 1 epoch_20.safetensors; Stage 2 meanflow_epoch_20.safetensors; Stage 3 onpolicy_epoch_5.safetensors](https://huggingface.co/byeongjun-park/FlashRender) — Released on Hugging Face; individual file links and download_model.py are in README.
- **Dataset requirements:** MultiCamVideo and SyncCamVideo training sets, arranged in the exact folder hierarchy shown in README (four MultiCamVideo configurations; SyncCamVideo/train/f24_aperture5). Captioning is optional per README because dataset/metadata.csv is supplied; feature extraction uses extract_features.py and the bundled VIPE/VGGT geometry stack.
- **Reported hardware:**
  - README: training is run on 8 GPUs; all three stage commands use torchrun --nproc-per-node=8. GPU model not stated.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Requires a long dependency chain (flash_attn, met3r, editable VIPE, VGGT, base checkpoints); feature extraction and captioning are extra stages.
  - Three-stage training needs stage-to-stage checkpoint paths; failing to carry those forward breaks the recipe.
  - 8-GPU recipe with no VRAM estimate or 12GB guidance; paper/demo speed is not a local RTX3060 benchmark.
- **Additional links:** [Paper](https://arxiv.org/abs/2609.03563) · [Project](https://byeongjun-park.github.io/FlashRender/).

### MeanFlow — official JAX — official

- **URL:** [Gsunshine/meanflow](https://github.com/Gsunshine/meanflow) · **Official/unofficial basis:** README explicitly says 'This is the official JAX implementation' of Mean Flows for One-step Generative Modeling.
- **License:** MIT (SPDX: `MIT`). LICENSE present; README agrees.
- **Stars:** 633 · **Forks:** 26 · **Default branch:** `main` · **Created:** 2025-06-23T22:06:37Z · **Pushed:** 2026-03-13T05:29:12Z · **Updated:** 2026-12-16T07:15:47Z · **Metadata checked:** 2026-12-20T15:09:26Z
- **Tree:** `d70cb55d298ee03c53bf6da67bec281082e4e2d9` (not truncated; 39 entries). **README:** [README](https://github.com/Gsunshine/meanflow/blob/main/README.md).
- **Key README claims:**
  - Official JAX implementation of MeanFlow for one-step generative modeling, tested on TPUs.
  - Provides MF-B/4 one-NFE sanity-check checkpoint; README reports expected FID 11.4 for that checkpoint.
- **Code present:** training **yes**, inference **yes**. Evidence: `train.py`; `meanflow.py`; `configs/run_b4.yml`; `scripts/launch.sh`; `scripts/prepare_data.sh`; `utils/sample_util.py`.
- **Pretrained weights:**
  - [MF-B/4 sanity-check checkpoint (Google Drive)](https://drive.google.com/file/d/19MR1WLycyqc627gsOJF4yzR4ZkU8fvOu/view?usp=sharing) — Released via Google Drive; manual download and unzip. FID stats are a separate Google Drive file linked in README.
- **Dataset requirements:** ImageNet train/val (256/512/1024 latent preparation supported); scripts/prepare_data.sh computes VAE latents and FID statistics. configs/run_b4.yml is the recommended MF-B/4 setup.
- **Reported hardware:**
  - README: written and tested on TPUs, with JAX+TPU install script; later update mentions a JAX+GPU sanity check PR. No GPU count or VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Official code is JAX/TPU; a PyTorch/GPU port is a separate implementation with different maturity/parity. README links the authors' Gsunshine/py-meanflow (CIFAR-10) and several third-party ports.
  - Checkpoint and FID statistics live on Google Drive, not a versioned model registry; access and link stability are out of band.
  - No VRAM or 12GB recipe is reported.
- **Additional links:** [Paper](https://arxiv.org/abs/2505.13447) · [Official companion PyTorch (CIFAR-10) named in README](https://github.com/Gsunshine/py-meanflow).

### MeanFlow/iMF — unofficial PyTorch (haidog-yaqub) — unofficial

- **URL:** [haidog-yaqub/MeanFlow](https://github.com/haidog-yaqub/MeanFlow) · **Official/unofficial basis:** README explicitly labels itself 'Unofficial implementation'; based on the papers and official imeanflow JAX repo.
- **License:** MIT (SPDX: `MIT`). LICENSE present.
- **Stars:** 1232 · **Forks:** 68 · **Default branch:** `main` · **Created:** 2025-05-20T19:56:10Z · **Pushed:** 2026-12-15T22:27:23Z · **Updated:** 2026-12-14T05:27:37Z · **Metadata checked:** 2026-12-20T15:09:27Z
- **Tree:** `5593307a2d159455281d6dbae3c89bc1c3381591` (not truncated; 20 entries). **README:** [README](https://github.com/haidog-yaqub/MeanFlow/blob/main/README.md).
- **Key README claims:**
  - Unofficial PyTorch implementation of MeanFlow and Improved Mean Flows (iMF), with MNIST, CIFAR-10 and ImageNet-latent configs.
  - Dual-head DiT: u for MeanFlow and v for flow matching; CFG as model input; optional finite-difference JVP using two forward passes to enable Flash Attention/FSDP without custom Triton kernels.
  - 2026-12-15 update: example configs default to 2,500 flow-matching warmup steps; i-meanflow mode is described as more stable and recommended.
- **Code present:** training **yes**, inference **yes**. Evidence: `train.py`; `meanflow.py`; `data.py`; `configs/mnist.py`; `configs/cifar10.py`; `configs/imagenet_latent.py`; `configs/mnist_fd.py`.
- **Pretrained weights:**
  - No pretrained weights — No checkpoint download is advertised in README or present in the git tree; README shows sample images from training.
- **Dataset requirements:** MNIST, CIFAR-10, or ImageNet latent representation (VAE); dataset selection is via configs/mnist.py, configs/cifar10.py and configs/imagenet_latent.py. Install torch, accelerate, torchvision, einops, tqdm, diffusers, timm.
- **Reported hardware:**
  - README shows single-GPU python train.py and multi-GPU accelerate launch; finite_difference mode enables Flash Attention on supported GPUs in BF16/FP16. No GPU model, count or VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Community implementation, not an official release; README's images are not an independent full-paper reproduction.
  - Default autograd JVP path disables Flash Attention; the finite_difference alternative is an approximation (jvp_dt) and changes the training graph.
  - No released checkpoints; recent config default change (2,500 FM warmup steps) alters behavior. No VRAM data.
- **Additional links:** [MeanFlow paper](https://arxiv.org/abs/2505.13447) · [iMF paper](https://arxiv.org/abs/2512.02012).

### MeanFlow — unofficial PyTorch (HaoyiZhu) — unofficial

- **URL:** [HaoyiZhu/MeanFlow-PyTorch](https://github.com/HaoyiZhu/MeanFlow-PyTorch) · **Official/unofficial basis:** README describes a PyTorch re-implementation based on the official JAX implementation and REPA; not author-official.
- **License:** MIT (SPDX: `MIT`). LICENSE present.
- **Stars:** 128 · **Forks:** 3 · **Default branch:** `main` · **Created:** 2025-06-24T04:03:42Z · **Pushed:** 2025-07-17T16:01:08Z · **Updated:** 2026-09-04T18:15:23Z · **Metadata checked:** 2026-12-20T15:09:28Z
- **Tree:** `cf7cd11aa46bcee571aba6d6dc9e868a90325edd` (not truncated; 35 entries). **README:** [README](https://github.com/HaoyiZhu/MeanFlow-PyTorch/blob/main/README.md).
- **Key README claims:**
  - PyTorch re-implementation of MeanFlow based on official JAX MeanFlow and REPA.
  - Provides ImageNet training and generation entry points for SiT-B/4, SiT-B/2, SiT-L/2 and SiT-XL/2; converted official SiT-B/4 PyTorch checkpoint offered.
- **Code present:** training **yes**, inference **yes**. Evidence: `train_meanflow.py`; `generate_meanflow.py`; `meanflow.py`; `dataset.py`; `evaluator.py`; `preprocessing/README.md`.
- **Pretrained weights:**
  - [Converted official SiT-B/4 PyTorch checkpoint (meanflow-B4.pth)](https://drive.google.com/file/d/1jcsM02gvPWe0IkXkZhDmLk6bIucsJG-b/view?usp=sharing) — Google Drive conversion of the official checkpoint; no separate trained weights advertised.
- **Dataset requirements:** ImageNet with the preprocessing guide in preprocessing/; training uses ImageNet latents and an ADM-compatible evaluation NPZ reference (VIRTUAL_imagenet256_labeled.npz).
- **Reported hardware:**
  - README example: torchrun 8 GPUs for generation and accelerate training; global batch 256 with gradient accumulation 2, 240 epochs. No GPU model or VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Author explicitly says it has not been trained/evaluated under the exact paper settings, so parity is unverified.
  - JVP is incompatible with FlashAttention: fused_attn must stay disabled for training; training was last pushed July 2025.
  - Some inherited REPA options (proj-coeff, encoder-depth) are retained but not implemented; must stay disabled. No VRAM data.
- **Additional links:** [MeanFlow paper](https://arxiv.org/abs/2505.13447).

### Improved Mean Flows (iMF) — official — official

- **URL:** [Lyy-iiis/imeanflow](https://github.com/Lyy-iiis/imeanflow) · **Official/unofficial basis:** README explicitly says 'official JAX implementation' of Improved Mean Flows.
- **License:** MIT (SPDX: `MIT`). LICENSE present; README agrees.
- **Stars:** 374 · **Forks:** 21 · **Default branch:** `main` · **Created:** 2025-12-18T04:12:21Z · **Pushed:** 2026-02-27T06:15:54Z · **Updated:** 2026-12-14T11:30:01Z · **Metadata checked:** 2026-12-20T15:09:29Z
- **Tree:** `bf60cd7cb653f6628e59d48034b333c5eba445e2` (not truncated; 40 entries). **README:** [README](https://github.com/Lyy-iiis/imeanflow/blob/main/README.md).
- **Key README claims:**
  - Official JAX implementation of Improved Mean Flows: On the Challenges of Fastforward Generative Models, written/tested on TPUs.
  - iMF-B/2, M/2, L/2 and XL/2 checkpoints at 1-2 NFE; README reports iMF-B/2 FID 3.37 and IS 256.0 on 50k samples.
- **Code present:** training **yes**, inference **yes**. Evidence: `train.py`; `imf.py`; `configs/train_config.yml`; `configs/eval_config.yml`; `scripts/train.sh`; `scripts/eval.sh`; `utils/sample_util.py`.
- **Pretrained weights:**
  - [iMF-B/2, iMF-M/2, iMF-L/2, iMF-XL/2 inference and full checkpoint zips](https://huggingface.co/Lyy0725/iMF) — Released on Hugging Face; individual zip links plus JAX/TPU and PyTorch FID-stat files in README.
- **Dataset requirements:** ImageNet train/val directory layout; prepare_data.sh encodes VAE latents and computes FID stats. configs/train_config.yml targets iMF-B/2; separate FID cache reference required.
- **Reported hardware:**
  - README: JAX code written and tested on TPUs. Results are computed/reported in JAX; no GPU count/VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Default branch is JAX/TPU; README points to a separate 'torch' branch for PyTorch, which is not covered by the default-branch tree audited here.
  - README notes small FID/IS differences from computation setup; JAX/TPU and PyTorch reference statistics are separate files.
  - Checkpoint archives and stats require manual unzip; no VRAM guidance.
- **Additional links:** [Paper](https://arxiv.org/abs/2512.02012) · [Linked PyTorch branch](https://github.com/Lyy-iiis/imeanflow/tree/torch).

### PixelFlow — official

- **URL:** [ShoufaChen/PixelFlow](https://github.com/ShoufaChen/PixelFlow) · **Official/unofficial basis:** Author-owned repository for the PixelFlow paper; university/Adobe-affiliated project.
- **License:** MIT (SPDX: `MIT`). GitHub API and LICENSE file agree; README itself has no license section.
- **Stars:** 324 · **Forks:** 20 · **Default branch:** `main` · **Created:** 2025-04-11T01:26:59Z · **Pushed:** 2025-05-11T23:44:26Z · **Updated:** 2026-11-27T18:59:47Z · **Metadata checked:** 2026-12-20T15:09:30Z
- **Tree:** `8805204d1be8df22382280959b3063974ff3d77d` (not truncated; 20 entries). **README:** [README](https://github.com/ShoufaChen/PixelFlow/blob/main/README.md).
- **Key README claims:**
  - Pixel-space flow-matching generative models that remove the need for a pretrained VAE and allow end-to-end training.
  - Cascade flow modeling for affordable pixel-space compute; class-to-image model is 677M parameters, reported FID 1.98 on ImageNet 256; text-to-image model is 882M.
- **Code present:** training **yes**, inference **yes**. Evidence: `train.py`; `sample_ddp.py`; `app.py`; `configs/`; `pixelflow/`.
- **Pretrained weights:**
  - [PixelFlow-Class2Image (677M)](https://huggingface.co/ShoufaChen/PixelFlow-Class2Image) — Released on Hugging Face.
  - [PixelFlow-Text2Image (882M)](https://huggingface.co/ShoufaChen/PixelFlow-Text2Image) — Released on Hugging Face; no FID stated (N/A in README).
- **Dataset requirements:** ImageNet for class-to-image training, organized in labeled class folders as prepared by the linked ImageNet extraction script. README does not document a text-to-image training corpus; app.py supports demo inference.
- **Reported hardware:**
  - README training command: torchrun --nproc_per_node=8 train.py (PyTorch 2.6; flash-attention v2.7.4.post1 optional/required for training). No GPU model, count beyond the command, or VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Last pushed May 2025; pinned-era PyTorch 2.6/flash-attention environment.
  - README gives a text-to-image checkpoint but not its training dataset/FID; class-to-image is the fully documented training path.
  - No VRAM/throughput numbers; 12GB feasibility is untested here.
- **Additional links:** [Paper](https://arxiv.org/abs/2504.07963) · [Demo](https://huggingface.co/spaces/ShoufaChen/PixelFlow).

### JiT (Just Image Transformer) — official (author-maintained PyTorch/GPU reimplementation)

- **URL:** [LTH14/JiT](https://github.com/LTH14/JiT) · **Official/unofficial basis:** First-author-owned repository; README calls it a PyTorch/GPU re-implementation of the paper and says the original implementation was JAX+TPU; it does not explicitly use the word official.
- **License:** MIT (SPDX: `MIT`). LICENSE present.
- **Stars:** 2592 · **Forks:** 174 · **Default branch:** `main` · **Created:** 2025-11-10T22:37:40Z · **Pushed:** 2025-12-08T07:11:31Z · **Updated:** 2026-12-17T08:00:25Z · **Metadata checked:** 2026-12-20T15:09:31Z
- **Tree:** `cbc743a2ada5e9762697da2c83f8c4f8379e8c17` (not truncated; 19 entries). **README:** [README](https://github.com/LTH14/JiT/blob/main/README.md).
- **Key README claims:**
  - Minimalist, self-contained pixel-level high-resolution image diffusion transformer (Just Image Transformer).
  - PyTorch/GPU re-implementation of 'Back to Basics: Let Denoising Generative Models Denoise'; includes training, generation evaluation and reference FID stats.
- **Code present:** training **yes**, inference **yes**. Evidence: `main_jit.py`; `engine_jit.py`; `model_jit.py`; `denoiser.py`; `prepare_ref.py`; `fid_stats/`.
- **Pretrained weights:**
  - [Pre-trained PyTorch JiT models (B/16, B/32, L/16, L/32, H/16, H/32) in a Dropbox folder](https://www.dropbox.com/scl/fo/3ken1avtsd81ip67b9qpi/AK218ZNvXKSv74igVvht4PQ?rlkey=14gjrblmljewpl6ygxzlr3njm&st=ffkl77al&dl=0) — Released via Dropbox folder; no separate per-file links.
- **Dataset requirements:** ImageNet at IMAGENET_PATH; 256x256 uses JiT-B/16, 512x512 uses JiT-B/32 and noise_scale 2.0. Precomputed FID reference stats for 256 and 512 are checked into fid_stats/.
- **Reported hardware:**
  - README: training scripts tested on 8 H200 GPUs; examples use torchrun --nproc_per_node=8 and 600 epochs. Evaluation examples also use 8 processes. No VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Author-maintained PyTorch/GPU port, but README does not explicitly call it official and does not link the original JAX/TPU implementation.
  - Training examples are 600-epoch, 8xH200-tested ImageNet runs; no small-GPU recipe or memory measurements.
  - Weights are on Dropbox; environment.yaml is old enough that README has an undefined-symbol torch workaround. No VRAM data.
- **Additional links:** [Paper](https://arxiv.org/abs/2511.13720).

### PixelDiT / PixelDiT2 — official

- **URL:** [NVlabs/PixelDiT](https://github.com/NVlabs/PixelDiT) · **Official/unofficial basis:** NVlabs repository for the PixelDiT and PixelDiT2 papers (NVIDIA + University of Rochester).
- **License:** NVIDIA License (NSCLv1), non-commercial research/evaluation only (SPDX: `NOASSERTION`). GitHub API reports 'Other/NOASSERTION'; LICENSE text is the NVIDIA NSCLv1 source license, section 3.3 limits use to non-commercial research/evaluation. NOTICE says SANA-derived t2i files are Apache-2.0 and frozen encoders have separate terms.
- **Stars:** 1036 · **Forks:** 80 · **Default branch:** `master` · **Created:** 2026-03-30T19:08:32Z · **Pushed:** 2026-10-16T04:33:41Z · **Updated:** 2026-12-18T04:38:06Z · **Metadata checked:** 2026-12-20T15:09:33Z
- **Tree:** `f7d7c35f71893d81c6e71d2576ea80601a1e8529` (not truncated; 92 entries). **README:** [README](https://github.com/NVlabs/PixelDiT/blob/master/README.md).
- **Key README claims:**
  - Pixel-space diffusion transformers removing the VAE: PixelDiT (two-level patch DiT + pixel PiT) and PixelDiT2 (single-path patch DiT with representation grounding).
  - Reported ImageNet 256/512 FID 1.46/1.48 for PixelDiT2-H/16 and 1.61/1.81 for PixelDiT-XL; also releases a 1.3B 1024px T2I model (GenEval 0.74 at 1024, DPG-Bench 83.5).
  - README notes models are resumed every 4 hours using timestamps as seeds, so final results may differ slightly from uninterrupted runs.
- **Code present:** training **yes**, inference **yes**. Evidence: `c2i/main.py`; `c2i/train_c2i.sh`; `c2i/src/`; `t2i/train.py`; `t2i/train.sh`; `t2i/inference.py`; `pixdit_core/`.
- **Pretrained weights:**
  - [PixelDiT-ImageNet (XL 256/512 checkpoints)](https://huggingface.co/nvidia/PixelDiT-ImageNet) — Released on Hugging Face; auto-download via --ckpt_path.
  - [PixelDiT2-ImageNet (H/16 256/512 checkpoints)](https://huggingface.co/nvidia/PixelDiT2-ImageNet) — Released on Hugging Face.
  - [PixelDiT-T2I 1.3B 1024px model](https://huggingface.co/nvidia/PixelDiT-1300M-1024px) — Released on Hugging Face; auto-download by inference config.
- **Dataset requirements:** C2I ImageNet-256: preprocessing workflow from REPA-E. C2I 512: PixelDiT2 uses raw ImageNet JPEGs in train/ class folders; PixelDiT uses EDM2's dataset_tool. T2I: staged 512 fixed -> 512 multi-aspect -> 1024 multi-aspect training via data_dir lists; t2i/README.md does not give a specific dataset composition or cleaning recipe. PixelDiT2 also loads frozen DINOv3 encoder through timm; evaluation uses separate FID environments (ADM for PixelDiT, LTH14 torch-fidelity/JiT stats for PixelDiT2).
- **Reported hardware:**
  - C2I PixelDiT2: 4 nodes x 8 GPUs x batch 32 = global 1024 for 256px; 8 nodes x 8 GPUs x batch 16 = global 1024 for 512px. Evaluation examples use 8 GPUs, per-process batch 64 (256px) or 16 (512px).
  - T2I staged configs list per-GPU batch 8 (512px stages 1-2) and 3 (1024px stage 3); no node count. No GPU model or VRAM is reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Source license is NSCLv1 non-commercial (research/evaluation only), despite GitHub API showing only NOASSERTION. Commercial DriveRender use requires a separate license.
  - Mixed licensing: t2i subtree derives from SANA (Apache-2.0 per NOTICE); DINOv3/DINOv2 encoders and other third-party components have their own terms.
  - 4-hour timestamp-seeded resumes mean the reported final outcome may differ from a single uninterrupted run. Separate environments and two different FID protocols add reproduction friction.
  - No VRAM figures; documented C2I training is multi-node 8-GPU-per-node scale, not a 12GB fine-tuning recipe.
- **Additional links:** [PixelDiT2 paper](https://arxiv.org/abs/2609.24919) · [PixelDiT paper](https://arxiv.org/abs/2511.20645) · [C2I guide](https://github.com/NVlabs/PixelDiT/blob/master/c2i/README.md) · [T2I guide](https://github.com/NVlabs/PixelDiT/blob/master/t2i/README.md).

### DiP — Taming Diffusion Models in Pixel Space — official (lab repository; README does not explicitly say official)

- **URL:** [NJU-PCALab/DiP](https://github.com/NJU-PCALab/DiP) · **Official/unofficial basis:** NJU-PCALab organization repository matching the paper title/citation; README itself has no explicit official-code statement.
- **License:** No license found. GitHub API license is null and no LICENSE file exists in the audited tree; no reuse rights are granted by default.
- **Stars:** 84 · **Forks:** 1 · **Default branch:** `main` · **Created:** 2025-11-27T07:41:23Z · **Pushed:** 2026-06-15T06:40:41Z · **Updated:** 2026-12-20T07:43:27Z · **Metadata checked:** 2026-12-20T15:09:34Z
- **Tree:** `949294f290f2380a7767649f343679e24dab4410` (not truncated; 84 entries). **README:** [README](https://github.com/NJU-PCALab/DiP/blob/main/README.md).
- **Key README claims:**
  - Efficient pixel-space diffusion with a global DiT on large patches plus a co-trained lightweight Patch Detailer Head for local detail; no VAE.
  - Claims up to 10x faster inference than the previous method with only +0.3% parameters; DiP-XL/16 (631M) reaches FID 1.79 on ImageNet 256 (ADM suite).
- **Code present:** training **yes**, inference **yes**. Evidence: `main.py`; `config.yaml`; `configs_c2i/dip_xl.yaml`; `src/diffusion/flow_matching/`; `src/diffusion/base/training.py`.
- **Pretrained weights:**
  - [DiP-XL/16 ImageNet256 (631M)](https://huggingface.co/zhen-nan/DiP) — Released on Hugging Face (one checkpoint listed).
- **Dataset requirements:** ImageNet256; ADM evaluation suite for FID. Training via python main.py fit -c configs_c2i/dip_xl.yaml; preprocessing/dataset details are not given in README and must be read from code/config.
- **Reported hardware:**
  - README commands: training via fit; inference via predict with either 8 visible GPUs or 1 GPU. No GPU model, training time or VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - No LICENSE file and no API license; redistribution or commercial use is not licensed. Treat as research reading only until clarified with authors.
  - Only an ImageNet256 class-conditional checkpoint is listed; README points to a separate L2P repository for higher-resolution T2I.
  - No hardware/VRAM/training-budget details; config/code inspection is needed before attempting training.
- **Additional links:** [Paper](https://arxiv.org/abs/2511.18822).

### Pixel Mean Flows (pMF) — official — official

- **URL:** [Lyy-iiis/pMF](https://github.com/Lyy-iiis/pMF) · **Official/unofficial basis:** README explicitly says 'official JAX implementation' of One-step Latent-free Image Generation with Pixel Mean Flows.
- **License:** MIT (SPDX: `MIT`). LICENSE present; README agrees.
- **Stars:** 307 · **Forks:** 16 · **Default branch:** `main` · **Created:** 2026-02-04T14:11:44Z · **Pushed:** 2026-02-19T15:45:25Z · **Updated:** 2026-12-03T09:13:56Z · **Metadata checked:** 2026-12-20T15:09:36Z
- **Tree:** `75f6073042c21f7104686261a0c4784db4ede9d1` (not truncated; 43 entries). **README:** [README](https://github.com/Lyy-iiis/pMF/blob/main/README.md).
- **Key README claims:**
  - Official JAX implementation of Pixel Mean Flows: one-step latent-free image generation directly in pixel space.
  - Releases pMF-B/L/H at /16 for ImageNet 256 and /32 for ImageNet 512; README-reported FID 3.11/2.50/2.11 at 256 (B/L/H) and 3.64/2.73/2.37 at 512; results computed on TPU v5p-64.
  - Default branch is JAX/TPU; PyTorch code is on the 'torch' branch and HSDP training/inference code on the 'hsdp' branch.
- **Code present:** training **yes**, inference **yes**. Evidence: `train.py`; `pmf.py`; `configs/pMF_B_16_config.yml`; `configs/eval_config.yml`; `scripts/train.sh`; `scripts/eval.sh`; `prepare_ref.py`.
- **Pretrained weights:**
  - [pMF-B/L/H /16 and /32 inference and full checkpoint zips; FID stats for 256 and 512](https://huggingface.co/Lyy0725/pMF) — Released on Hugging Face; manual unzip and per-model config required.
- **Dataset requirements:** ImageNet at 256x256 and/or 512x512 in train/val class-folder layout; configure dataset.root and FID cache; per-model config files supplied. Default eval generates 50,000 samples.
- **Reported hardware:**
  - README: JAX+TPU implementation; reported results computed on TPU v5p-64. PyTorch/HSDP on separate branches. No GPU count or VRAM reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Default branch is JAX/TPU; PyTorch is on a non-default branch and HSDP on another branch, so default-tree reproduction does not cover the PyTorch path.
  - FID stats computed on TPU/JAX can differ from GPU/PyTorch; use its provided GPU stats or prepare_ref.py to recompute.
  - Checkpoint/config mismatch is easy (model_str and sampling fields must be set); no VRAM guidance.
- **Additional links:** [Paper](https://arxiv.org/abs/2601.22158) · [PyTorch branch](https://github.com/Lyy-iiis/pMF/tree/torch) · [HSDP branch](https://github.com/Lyy-iiis/pMF/tree/hsdp).

### PiD — Pixel Diffusion Decoder — official

- **URL:** [nv-tlabs/PiD](https://github.com/nv-tlabs/PiD) · **Official/unofficial basis:** nv-tlabs repository for the PiD paper; README links the official paper/project/model weights.
- **License:** Apache-2.0 (SPDX: `Apache-2.0`). README and LICENSE both say Apache-2.0. GitHub API reports 'Other/NOASSERTION' because LICENSE is the short Apache notice. Backbone/VAE weights have separate terms.
- **Stars:** 1098 · **Forks:** 64 · **Default branch:** `main` · **Created:** 2026-05-21T00:22:20Z · **Pushed:** 2026-07-22T02:08:59Z · **Updated:** 2026-12-10T08:42:46Z · **Metadata checked:** 2026-12-20T15:09:38Z
- **Tree:** `2c8814c2b91cc41a2be7809962c891e0d0ccff5f` (not truncated; 409 entries). **README:** [README](https://github.com/nv-tlabs/PiD/blob/main/README.md).
- **Key README claims:**
  - Plug-and-play pixel diffusion decoder replacing VAE/RAE decoders: maps latent representations to super-resolved pixels in one pass, unifying decoding and upsampling.
  - Training code for PixelDiT fine-tuning, PiD teacher training and PiD student distillation; released 4-step distilled checkpoints for FLUX, FLUX.2, SD3, SDXL, Qwen-Image, Z-Image, DINOv2 and SigLIP backbones at 2K or 2K-to-4K.
- **Code present:** training **yes**, inference **yes**. Evidence: `scripts/train.py`; `pid/_src/trainer/trainer_distillation.py`; `pid/_src/models/pid_distill_model.py`; `pid/_src/inference/from_ldm.py`; `pid/_src/inference/from_clean.py`; `docs/training.md`; `docs/inference.md`.
- **Pretrained weights:**
  - [PiD checkpoints for FLUX/FLUX.2/SD3/SDXL/Qwen-Image/Z-Image/DINOv2/SigLIP, plus PixelDiT 2kto4k fine-tune](https://huggingface.co/nvidia/PiD) — Released on Hugging Face; download checkpoints/*. All released PiD checkpoints are 4-step distilled; three undistilled v1.5 2kto4k checkpoints also listed.
- **Dataset requirements:** Example training data: MultiAspect-4K-1M (UltraFlux) metadata downloaded from Owen777/UltraFlux-v1; images are fetched and converted to WebDataset shards. Custom data: same directory layout as raw_data/MultiAspect-4K-1M-download, shard with scripts/sharding_wds.py, register source in data_source_local.py and dataset_definition.py. Multi-resolution 2K-4K. Separate frozen VAE/RAE encoder weights are read locally from checkpoints/; base diffusion backbones and evaluation assets are additional downloads.
- **Reported hardware:**
  - Training guide commands use torchrun --nproc_per_node=4 for PixelDiT finetuning / teacher / distillation; some commands use 1 GPU.
  - Guide explicitly says 2kto4k and distillation experiments are 'memory intensive'; advises reducing batch size or increasing context_parallel_size. No GPU model, VRAM or runtime numbers are reported.
  - Inference examples range from single GPU to 4 GPUs at 2K/4K; no peak-memory numbers.
- **Reported VRAM:** Not reported; training guide warns 2kto4k and distillation are memory intensive.
- **Reproducibility caveats:**
  - 2K-to-4K pixel decoding/training is explicitly memory intensive; no 12GB-tested recipe or VRAM number is published. Likely needs major batch/context-parallel changes before attempting on a 12GB GPU (unverified here).
  - Training pipeline needs many optional backbones/VAEs and a separate environment; `--pid_ckpt_type`/backbone compatibility must be matched or outputs differ.
  - GitHub API license is NOASSERTION, but README + LICENSE text are Apache-2.0; backbone/VAE and evaluation data keep their own licenses.
  - Released PiD checkpoints are 4-step distilled; undistilled checkpoints exist only for three v1.5 2kto4k backbones. No VRAM figures.
- **Additional links:** [Paper](https://arxiv.org/abs/2605.23902) · [Project](https://research.nvidia.com/labs/sil/projects/pid/) · [Training guide](https://github.com/nv-tlabs/PiD/blob/main/docs/training.md).

### GenOne — official placeholder

- **URL:** [lty2226262/GenOne](https://github.com/lty2226262/GenOne) · **Official/unofficial basis:** README is the official GenOne code repository placeholder and the GitHub description says 'official code'; it currently contains only README.md.
- **License:** No license found. GitHub API license is null, no LICENSE file, and tree contains only README.md.
- **Stars:** 18 · **Forks:** 0 · **Default branch:** `main` · **Created:** 2026-12-08T12:19:19Z · **Pushed:** 2026-12-08T12:32:17Z · **Updated:** 2026-12-16T02:05:10Z · **Metadata checked:** 2026-12-20T15:09:39Z
- **Tree:** `576cb1089e771e664d1c728a2c2fa499ace36ab9` (not truncated; 1 entries). **README:** [README](https://github.com/lty2226262/GenOne/blob/main/README.md).
- **Key README claims:**
  - Generate once, render multiple views: multi-camera driving video generation/reconstruction using a compact global scene-token representation (Q-Former) and an SRT-style decoder conditioned on camera rays and timestamps.
  - Claims 10.4x faster sampling than the per-view variant; supports image-to-video, video super-resolution and additional camera views in the same scene-token space.
  - README says code and checkpoints are coming soon while GenOne v2 (pixel-space decoder) is developed.
- **Code present:** training **no**, inference **no**. Evidence: README.md only — recursive tree has 1 blob and no code directories.
- **Pretrained weights:**
  - Checkpoints 'Coming Soon' — Not released; README badge and text say coming soon, with no link.
- **Dataset requirements:** Not stated in README; paper link is the only source of method details.
- **Reported hardware:**
  - Not reported in README.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - README-only placeholder: code and checkpoints are explicitly unavailable, so nothing can be trained or inferred from this repo as of the snapshot.
  - No LICENSE file or API license: no reuse rights are granted. README plans a future GenOne v2 release with a pixel-space decoder, so the repository may change substantially.
  - No hardware/VRAM, dataset or implementation details are given; the paper's 10.4x sampling claim cannot be reproduced from this repo.
- **Additional links:** [Paper](https://arxiv.org/abs/2611.41524) · [Project](https://lty2226262.github.io/genone/).

### Waypoint-2 — linked official repo is Overworldai/world_engine — official associated inference repo (not a Waypoint-2 implementation)

- **URL:** [Overworldai/world_engine](https://github.com/Overworldai/world_engine) · **Official/unofficial basis:** The official Waypoint-2 project page (https://over.world/waypoint-2) links its GitHub button to Overworldai/world_engine. At the audited SHA this repo documents the Overworld inference engine for Waypoint-1/1.5, not Waypoint-2.
- **License:** GPL-3.0 (SPDX: `GPL-3.0`). LICENSE is GNU GPL v3; GitHub API agrees.
- **Stars:** 199 · **Forks:** 31 · **Default branch:** `main` · **Created:** 2025-11-20T22:03:18Z · **Pushed:** 2026-09-30T09:18:30Z · **Updated:** 2026-12-13T06:59:17Z · **Metadata checked:** 2026-12-20T15:09:39Z
- **Tree:** `68b316390d576dd9f671f552803526bbf8eb2ed5` (not truncated; 41 entries). **README:** [README](https://github.com/Overworldai/world_engine/blob/main/README.md).
- **Key README claims:**
  - Core inference library for Overworld world models: loads models/LoRAs and generates frames from text, controls and prior frames (DiT, autoencoder, text encoder, KV cache); optimized NVIDIA/AMD/Apple backends.
  - README quickstart uses Overworld/Waypoint-1.5-1B; Waypoint-1.5 returns 4x720x1280 frames per control input and exposes intw8a8 (NVIDIA 30xx+), fp8 (40xx/H100+) and nvfp4 (Blackwell) quantization.
  - Waypoint-2 paper: 1.49B-parameter separable causal video world model producing 720p at 75 FPS on RTX 5090; Table 5 reports 11.72 FPS on RTX 3060 (including decoding, full context) — paper claims, not tested by this repo.
- **Code present:** training **no**, inference **yes**. Evidence: `examples/gen_sample.py`; `examples/benchmark.py`; `src/`; `pyproject.toml`.
- **Pretrained weights:**
  - [Overworld/Waypoint-1.5-1B (README quickstart model)](https://huggingface.co/Overworld/Waypoint-1.5-1B) — Hosted on Hugging Face; README instructs setting HF_TOKEN. No Waypoint-2 checkpoint is referenced in the repo README or present in the tree.
- **Dataset requirements:** Linked repo is inference only: no training dataset or training pipeline is provided; prompts and control inputs are supplied at runtime. Waypoint-2 paper describes training on gameplay and egocentric real-world video, but no dataset release or link is provided in the linked repo.
- **Reported hardware:**
  - README: inference on NVIDIA/AMD/Apple consumer and datacenter GPUs; intw8a8 quantization supported on NVIDIA RTX 30xx/40xx/Ampere+, fp8 on 40xx/H100+, nvfp4 on Blackwell. No README VRAM or measured FPS figure.
  - Waypoint-2 paper (arXiv:2612.08135, Table 5): 1.49B model, 720p, 74.62 FPS including decoding on RTX 5090 and 11.72 FPS on RTX 3060; BF16, empty cache, full context window. No VRAM figure.
- **Reported VRAM:** Not reported in repo README or paper's throughput table.
- **Reproducibility caveats:**
  - Gap between paper and repo: at the audited SHA, no Waypoint-2 code, training code, weights or benchmark is present here. The public repo is an inference engine documented for Waypoint-1/1.5; the official project page links it as the GitHub destination.
  - The repo is inference-only; training a Waypoint-2-like model from this repository is not possible. GPL-3.0 applies to the engine.
  - No VRAM figures. The RTX 3060 11.72 FPS number comes from the paper's Table 5, not from a runnable release; cannot be reproduced until Waypoint-2 weights/code are published.
- **Additional links:** [Waypoint-2 project page](https://over.world/waypoint-2) · [Waypoint-2 paper](https://arxiv.org/abs/2612.08135).

### mini-reality-view — unofficial

- **URL:** [TarunTomar122/mini-reality-view](https://github.com/TarunTomar122/mini-reality-view) · **Official/unofficial basis:** Independent personal project by TarunTomar122; not a paper-official repo.
- **License:** No repository-level license found; third-party components non-commercial. GitHub API license null; no LICENSE file at tree root. README explicitly says nuScenes and CausVid are non-commercial (research only).
- **Stars:** 23 · **Forks:** 7 · **Default branch:** `main` · **Created:** 2026-11-25T06:22:20Z · **Pushed:** 2026-12-06T06:45:33Z · **Updated:** 2026-12-18T04:49:55Z · **Metadata checked:** 2026-12-20T15:09:40Z
- **Tree:** `6d3ce60d324d0e6b4b4768d06349abf297b30cc7` (not truncated; 1210 entries). **README:** [README](https://github.com/TarunTomar122/mini-reality-view/blob/main/README.md).
- **Key README claims:**
  - Home-made Tesla-style chase-view Reality View from six nuScenes car cameras: DrivingForward makes 3D Gaussian splats, a splat chase render (832x480, virtual camera 7.5 m behind/2.4 m up) is composited with a car sprite, then CausVid (3-step Wan 2.1) + trained VACE branch fills holes and adds realism.
  - Trains only a small LoRA add-on on the VACE branch (951 clips, 3,000 steps) using splats rendered from the front-camera location; reuses the cleanup skill from an unseen chase camera at inference.
  - Reports a live end-to-end run at 10 fps with 3.4 s camera-to-screen on 6 A6000 GPUs; one-GPU zero-delay version is paused with fine grain/drift defects.
- **Code present:** training **yes**, inference **yes**. Evidence: `scripts/train.py`; `scripts/train_video.py`; `scripts/train_wan_teacher.py`; `scripts/live_stream.py`; `scripts/ffgs_fast.py`; `scripts/live_egoctl.py`; `slurm/`; `mrv/`.
- **Pretrained weights:**
  - No hosted fine-tuned checkpoint URL — README points only to local run paths (e.g. runs/realook/fit-warm3e5/checkpoint-03000.pt) and local hf/ weights (Wan2.1-VACE-1.3B + CausVid); those weights/runs are not in the git tree or linked as downloads.
- **Dataset requirements:** nuScenes recordings with six surround cameras (research/non-commercial license); front-camera temporal pairs generated into splat controls; README cites 951 clips. Some pipeline scripts reference local cluster paths, Slurm, and separately downloaded Wan/CausVid weights.
- **Reported hardware:**
  - Live result: 6 A6000 GPUs (1 for 3D splat step at 0.09 s, 1 reads, 3 draw, 1 generates pixels), 10 Hz, 3.4 s camera-to-screen.
  - Splat/sprite example uses a 2080 Ti; Slurm launchers are cluster-oriented. One-GPU zero-delay version is paused. No VRAM number reported.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - No root LICENSE/API license; README states nuScenes and CausVid are non-commercial research only. Reuse rights for this repo's own code are unclear.
  - Not a packaged single-GPU release: README relies on local runs/hf paths and Slurm; fine-tuned LoRA and base weights are not hosted in the repo README. Git tree is ~671 MB with many demo videos.
  - Latency and quality claims come from the author's 6-GPU live setup; one-GPU real-time is paused and has visible grain/drift. Training teaches front-camera restoration then applies it to an unseen chase view without ground-truth validation there.
- **Additional links:** [Project page](https://taruntomar122.github.io/mini-reality-view/).

### open-revisualizer — unofficial

- **URL:** [waleedsworld/open-revisualizer](https://github.com/waleedsworld/open-revisualizer) · **Official/unofficial basis:** Independent open-source project; README explicitly says it is not affiliated with, sponsored or endorsed by Tesla or any car maker.
- **License:** MIT for code; demo scene CC BY-NC-SA 4.0; Difix3D+ layer non-commercial (SPDX: `MIT`). LICENSE is MIT. README credits: Argoverse 2 demo scene/derived scene is CC BY-NC-SA 4.0; Difix3D+ generative layer is NVIDIA non-commercial; some assets CC BY 4.0.
- **Stars:** 14 · **Forks:** 2 · **Default branch:** `main` · **Created:** 2026-11-22T02:19:21Z · **Pushed:** 2026-12-05T10:07:14Z · **Updated:** 2026-12-15T09:16:55Z · **Metadata checked:** 2026-12-20T15:09:42Z
- **Tree:** `f0354b808a359ac8789734f422e27648a9a56e12` (not truncated; 2363 entries). **README:** [README](https://github.com/waleedsworld/open-revisualizer/blob/main/README.md).
- **Key README claims:**
  - Argoverse 2 surround-camera drive -> dynamic 3D Gaussian splat scene (1.5M background Gaussians + 45 moving vehicles) -> real-time WebGL2 chase-camera viewer with game HUD, path ribbon, tap-to-go, dashcam strip and night mode.
  - Optional one-step image-to-image refinement of splat frames with Difix3D+ (nearest real camera as reference); reported +61 ms at 512x288 and +193 ms at 960x544 on RTX 4090, 22 ms/frame raw splat.
  - Per-scene offline reconstruction, not feed-forward: 30,000 iterations in 55 min on one RTX 4090 (~$0.70 on Vast.ai); held-out PSNR 23.0/SSIM 0.66/LPIPS 0.36. A feed-forward pixels-in/out model is roadmap work.
- **Code present:** training **yes**, inference **yes**. Evidence: `train/README.md`; `train/run_train.sh`; `train/preprocess_av2.py`; `train/export_scene.py`; `gen/README.md`; `web/`; `tools/make_synthetic_scene.py`.
- **Pretrained weights:**
  - No hosted model checkpoint; demo scene assets bundled — Not a trained checkpoint release. Repo includes exported demo scene Web payload (~84 MB background + 45 actor files); training is per-scene from Argoverse 2.
- **Dataset requirements:** Argoverse 2 Sensor dataset log (7 ring cameras, lidar, ego poses, 3D boxes/tracks); example val log 3de5b5d6-68c4-3c95-84ed-be7c83d829f8, 10.5 s/105 frames, raw download ~945 MB. CC BY-NC-SA 4.0. Training uses external drivestudio/gsplat fork, SegFormer sky masks and patches.
- **Reported hardware:**
  - Scene reconstruction: 1x RTX 4090, 30,000 iterations in 55 min on Vast.ai (~$0.70), 80 GB disk setup.
  - AI layer on RTX 4090: +61 ms/frame at 512x288 or +193 ms at 960x544; raw splat 22 ms/frame. Web viewer needs no GPU/build step and is claimed 60 fps on a laptop browser.
- **Reported VRAM:** Not reported.
- **Reproducibility caveats:**
  - Independent project, not a peer-reviewed official artifact; reconstruction is per-scene/test-time optimization, not a feed-forward generative model.
  - Code is MIT, but Argoverse 2 data/demo scene is CC BY-NC-SA 4.0 and the Difix3D+ layer is non-commercial; AI outputs inherit non-commercial constraints. Check licenses for any product use.
  - Training requires external drivestudio/gsplat fork/patches and dataset tooling; no VRAM reported. The generative path does not hit 60 fps (README says a smaller distilled model/TensorRT would be needed).
- **Additional links:** [Demo](https://waleedsworld.github.io/open-revisualizer/) · [Training guide](https://github.com/waleedsworld/open-revisualizer/blob/main/train/README.md) · [Gen/I2I guide](https://github.com/waleedsworld/open-revisualizer/blob/main/gen/README.md).

## Top 5 practical lessons for DriveRender training on an RTX 3060 12GB

1. **Do not start by reproducing flagship pretraining; start from released few-step weights and adapt.** The documented recipes are multi-GPU/cluster scale: FlashRender runs 8-GPU stages, JiT was tested on 8×H200, PixelDiT C2I uses 4–8 nodes × 8 GPUs, AnyFlow 2.0 uses 16×GB200, and official MeanFlow/iMF/pMF are JAX+TPU (pMF results on TPU v5p-64). None of the checked READMEs states a VRAM requirement. A 12GB card should be treated as a fine-tuning/adaptation target (LoRA, frozen backbone, small resolution/crops, gradient checkpointing, bf16/fp16, gradient accumulation), with peak memory measured — not as a drop-in pretraining machine.
2. **Start with PyTorch-native, checkpoint-backed code and licensed weights.** FlashRender (Apache-2.0, PyTorch, three released safetensors checkpoints, 4 NFE) and PiD (Apache-2.0 code, PyTorch, released 4-step decoders) are the most direct training references with permissive code. PixelFlow/JiT are MIT and PyTorch, but JiT's 600-epoch/8×H200 protocol is heavy; pMF/iMF/MeanFlow official repos are JAX+TPU-first. For MeanFlow, `haidog-yaqub/MeanFlow` is the most starred unofficial PyTorch port and now offers finite-difference JVP for Flash Attention, single-GPU training and a recent config; `HaoyiZhu/MeanFlow-PyTorch` is a smaller unofficial ImageNet port whose author explicitly reports unverified parity. Budget for porting/validation, not just clone-and-run.
3. **Respect the license boundary before any commercial DriveRender work.** PixelDiT's LICENSE is NVIDIA NSCLv1 (research/evaluation only despite GitHub API NOASSERTION); PiD is Apache-2.0 despite API NOASSERTION; DiP and GenOne have no license at all; mini-reality-view has no repo license and states nuScenes/CausVid are non-commercial; open-revisualizer's code is MIT but its Argoverse 2 scene data is CC BY-NC-SA 4.0 and its Difix3D+ layer is non-commercial. AnyFlow/FlashRender/PiD code are Apache-2.0 and MeanFlow/iMF/pMF/PixelFlow/JiT are MIT, but base checkpoints, datasets and third-party encoders carry separate terms.
4. **For 12GB feasibility, exploit latent-free/small models and precomputation rather than biggest checkpoints.** pMF/JiT/PixelFlow/PixelDiT show the pixel-space few-step direction, but their published protocols do not demonstrate 12GB training. Cheap levers visible in repos: precompute VAE latents/FID stats (MeanFlow/iMF), precompute geometry/caption features (FlashRender), use mean-flow/few-step distillation (4-NFE FlashRender; 4-step PiD checkpoints) and stage smaller models before scaling. For memory, PiD's training guide explicitly advises lowering batch or increasing context parallelism for its memory-intensive 2K–4K runs; 12GB will require much more aggressive setting reduction (unverified here).
5. **Treat Waypoint-2's RTX 3060 throughput as a design target, not a runnable asset, and build an explicit driving-data evaluation.** The Waypoint-2 paper reports 11.72 FPS at 720p on an RTX 3060 including decoding (74.62 FPS on RTX 5090, 1.49B model), which shows a separable causal encoder + lightweight per-step decoder can make consumer-GPU streaming plausible. However the official project page's GitHub link resolves to `Overworldai/world_engine`, whose audited README is an inference-only engine for Waypoint-1/1.5 and contains no Waypoint-2 code/weights/training. Its intw8a8 path targets RTX 30xx, but no VRAM number exists. For DriveRender, use the architecture idea (cache context once, keep per-step compute small) as motivation, then build a small camera/action-conditioned pilot on your own driving clips and report actual 3060 VRAM/FPS — do not cite the paper FPS as a local result.

## Timestamp, evidence and reproducibility notes

- Repository metadata (stars, forks, created/updated/pushed, branch, license API field) came from `GET https://api.github.com/repos/{owner}/{repo}` and was fetched at the per-repo `checked_at_utc` values in `repos.json` (2026-12-20 15:09:24Z–15:09:42Z UTC). Recursive trees came from `GET /repos/{owner}/{repo}/git/trees/{branch}?recursive=1` at 15:09:49Z–15:10:11Z UTC; all reported trees were untruncated. READMEs, selected docs and LICENSE files were fetched from `raw.githubusercontent.com` shortly after.
- Evidence snapshots were kept in process scratch only; no weights, datasets or third-party code were downloaded into DriveRender. This audit wrote only this note and `repos.json`.
- `stars` is not a reproducibility score. No local GPU/VRAM/FPS benchmark was performed; all hardware figures and FID/IS values are report/paper claims.
- For Waypoint-2, hardware/FPS figures are from the supplied paper PDF (`docs/training/papers/waypoint2_2612.08135.pdf`, arXiv:2612.08135 Table 5), because the linked repo README is for the inference engine and Waypoint-1/1.5; the distinction is recorded in the record.
- **License nuance:** where GitHub API `license.spdx_id` disagreed with the actual LICENSE/README, the actual license text wins and both are recorded in `repos.json`.
