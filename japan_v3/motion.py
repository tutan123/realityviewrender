"""Use upstream GMOS-S inference with explicit temporal groups and no loader subprocesses."""

import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .data import read, windows, write


class Images:
    def __init__(self, paths):
        self.paths = paths
        with Image.open(paths[0]) as im:
            self.size = im.size
        self.shape = (len(paths), self.size[1], self.size[0], 3)

    def __getitem__(self, indices):
        frames = []
        for i in indices:
            with Image.open(self.paths[i]) as im:
                if im.size != self.size:
                    raise ValueError("Camera resolution changed")
                frames.append(np.asarray(im.convert("RGB")))
        return np.stack(frames)


def models(mod, w):
    import torch
    from safetensors.torch import load_file

    pi = mod.Pi3Encoder()
    missing = pi.load_state_dict(
        load_file(str(w / "model.safetensors")), strict=False
    ).missing_keys
    if missing:
        raise ValueError(f"Missing Pi3 parameters {missing[:5]}")
    sam = mod.SAM2Encoder()
    ckpt = torch.load(
        w / "sam2.1_hiera_large.pt", map_location="cpu", weights_only=True
    )
    state = ckpt.get("model", ckpt)
    keep = (
        "image_encoder",
        "sam_mask_decoder.conv_s0",
        "sam_mask_decoder.conv_s1",
        "no_mem_embed",
    )
    missing = sam.load_state_dict(
        {k: v for k, v in state.items() if any(x in k for x in keep)}, strict=False
    ).missing_keys
    if missing:
        raise ValueError(f"Missing SAM2 parameters {missing[:5]}")
    del state, ckpt
    net = mod.GMOS_S()
    state = torch.load(w / "gmos-s.pth", map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    params = {k.removeprefix("module."): v for k, v in state.items()}
    # The released proposer also stores a training-only positional encoding buffer.
    extra = "pe_layer.positional_encoding_gaussian_matrix"
    if extra not in net.state_dict():
        params.pop(extra, None)
    net.load_state_dict(params, strict=True)
    return [model.eval().requires_grad_(False).cuda() for model in (pi, sam, net)]


def segment(a):
    from .device import configure

    configure()
    import torch

    sys.path.insert(0, str(a.gmos_repo))
    import inference_gmos_s as mod

    from realityview.preprocessing.gmos import binary_mask

    scene = a.out / "processed" / a.scene
    info = read(scene / "source.json")
    groups = windows(a.frames, *info["context"], a.context)
    dest = a.out / "geometry" / "gmos_s" / str(a.frames) / a.scene
    dest.mkdir(exist_ok=True, parents=True)
    work = a.out / "motion_raw"
    settings = SimpleNamespace(save_base_dir=str(work))
    encoders = models(mod, a.gmos_weights)
    fractions = []
    for c, ch in enumerate(info["cameras"]):
        files = [(a.data / frame[c]).resolve() for frame in info["sources"]]
        if not all(f.is_relative_to(a.data) for f in files):
            raise ValueError("Invalid camera path")
        video = Images(files)
        ds = mod.video_dataset(
            video_path=None,
            video=video,
            seq_name=ch,
            strides=[1],
            num_objs=20,
            sam_version="v2",
        )
        ds.samples = groups
        loader = torch.utils.data.DataLoader(
            ds, num_workers=0, batch_size=1, pin_memory=False, shuffle=False
        )
        mod.inference(
            settings,
            *encoders,
            loader,
            torch.device("cuda"),
            save_mode="mask",
            stride=1,
            offload_cpu=True,
            use_dino_cache=True,
        )
        ratios = []
        for t in range(a.frames):
            mask = binary_mask(work / "frame" / ch / f"{t:05}.png", video.size)
            mask.save(dest / f"{t:03}_{c}.png")
            ratios.append(float(np.mean(np.asarray(mask) > 0)))
        fractions.append(ratios)
        print(ch, "mean coverage", np.mean(ratios), flush=True)
    write(a.out / "motion-windows.json", groups)
    write(a.out / "fractions.json", fractions)
    write(
        dest / "complete.json",
        {
            "dataset": "japan",
            "split": "v2.X-train",
            "scene": a.scene,
            "frames": a.frames,
            "cameras": 6,
            "source": "gmos_s",
            "stride": 1,
            "images": str((scene / "images").resolve()),
        },
    )
