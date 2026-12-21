<div align="center">

<h2>⚡ GenOne: Generate Once, Render Multiple Views<br>
for Multi-Camera Driving Video Generation</h2>

[Tianyu Liu](https://scholar.google.com/citations?user=NAt3vgcAAAAJ&hl=en)<sup>1,2</sup>,
[Kunming Luo](https://scholar.google.com/citations?user=liaSLT8AAAAJ&hl=en)<sup>1</sup>,
[Weitao Xiong](https://scholar.google.com/citations?user=pgOy3m4AAAAJ&hl=en)<sup>3</sup>,
[Yingshuang Zou](https://scholar.google.com/citations?user=3SIkncUAAAAJ&hl=en)<sup>1</sup>,
[Jiahao Lu](https://scholar.google.com/citations?user=cRpteW4AAAAJ&hl=en)<sup>1</sup>,
[Jiayi Xu](https://scholar.google.com/citations?user=yFe0g2wAAAAJ&hl=zh-CN)<sup>1,2</sup>,
[Zekai Gu](https://scholar.google.com/citations?user=Y8AU3RkAAAAJ&hl=en)<sup>1</sup>,
[Haiping Wang](https://scholar.google.com/citations?user=YAdDCr0AAAAJ&hl=en)<sup>1</sup>,
Wei Wu<sup>2</sup>,
[Maosheng Ye](https://scholar.google.com/citations?user=gg51qZYAAAAJ&hl=zh-CN)<sup>2</sup>,
[Tongyi Cao](https://scholar.google.com/citations?user=eLh6WMAAAAAJ&hl=en)<sup>2</sup>,
[Yuan Liu](https://scholar.google.com/citations?user=yRAHVcgAAAAJ&hl=en)<sup>1,*</sup>,
[Ping Tan](https://scholar.google.com/citations?user=XhyKVFMAAAAJ&hl=en)<sup>1,*</sup>

<sup>1</sup> HKUST &nbsp; <sup>2</sup> DeepRoute.AI &nbsp; <sup>3</sup> Tsinghua University  
<sup>*</sup> Corresponding authors: Yuan Liu ([yuanly@ust.hk](mailto:yuanly@ust.hk)), Ping Tan ([pingtan@ust.hk](mailto:pingtan@ust.hk))

[![Project Page](https://img.shields.io/badge/Project-Page-4285F4)](https://lty2226262.github.io/genone/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.41524-b31b1b)](https://arxiv.org/abs/2611.41524)
![Checkpoints](https://img.shields.io/badge/Checkpoints-Coming%20Soon-orange)

</div>

## 🚧 Coming Soon

**Code and checkpoints are coming soon!**

We're developing **GenOne v2** with a faster **pixel-space decoder** that predicts pixels directly, replacing the current decoder that predicts Wan VAE latents. We plan to open-source the project in a future release. **Stay tuned!**

## ✨ Highlights

- **Generate once, render multiple views.** Represent shared scene content with a compact set of global scene tokens.
- **Efficient generation.** Achieve **10.4× faster sampling** than the per-view variant.
- **A diffusable latent space.** Support multiple tasks within the same scene-token space, demostrating image-to-video generation, video super-resolution, and generation of additional camera views.

## 📄 Overview

**GenOne** is a framework for multi-camera driving video reconstruction and generation. GenOne uses a Q-Former to aggregate synchronized observations into a shared sequence of scene tokens. An SRT-style decoder, conditioned on camera rays and timestamps, reconstructs multi-camera videos from this representation. Conditional flow matching generates new scenes directly in the same token space.

Visit our [project page](https://lty2226262.github.io/genone/) for video demos, comparisons, and runtime details, or read the [paper](https://arxiv.org/abs/2611.41524) for the full method and results.

## 📝 Citation

If you find our work useful, please consider citing:

```bibtex
@article{liu2026genone,
  title={GenOne: Generate Once, Render Multiple Views for Multi-Camera Driving Video Generation},
  author={Liu, Tianyu and Luo, Kunming and Xiong, Weitao and Zou, Yingshuang and Lu, Jiahao and Xu, Jiayi and Gu, Zekai and Wang, Haiping and Wu, Wei and Ye, Maosheng and Cao, Tongyi and Liu, Yuan and Tan, Ping},
  journal={arXiv preprint arXiv:2611.41524},
  year={2026}
}
```
