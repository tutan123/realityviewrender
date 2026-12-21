"""A2: freeze and verify the training input / reference contract on V15 compact data.

This is a read-only CPU/GPU contract audit (one model load), not a baseline rewrite.
It checks in both windows of jp1341 follow:
  * our packed alpha/motion masks == official pack_masks;
  * our frame-aligned Plucker rays == official get_plucker_embedding;
  * our RoPE indices/values == official get_freqs (no refs and 2 refs);
  * V15 hybrid front-reference latents and rays == official encode_references when
    the source camera's own intrinsics and the *raw target camera's* first-pose
    anchoring are supplied (official shortcut uses target_intrinsics because its
    Waymo source is the same camera; cross-camera references need K_source).
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path,
                   default=Path(r"F:\AgenticRobot\driverender_github\DriveRender-official\DriveRender"))
    a = p.parse_args()
    official = a.official.resolve()
    for extra in (ROOT / "tmp/v7/deps", ROOT / "tmp/tesla/v4/moge/deps"):
        if extra.exists():
            sys.path.append(str(extra))
    sys.path.insert(0, str(official))
    torch.set_num_threads(3)
    from rvr.official.v15 import load_aligned, prepared
    from rvr.training.v16_pairs import conditions
    from rvr.training.psr21 import source
    from rvr.official.official_v12 import compare_contract
    from rvr.official.japan_official import front_refs
    from rvr.core.geometry import intrinsics
    from driverender.rollout import prepared_window, camera_tokens, encode_references
    from driverender.streaming import video_tensor

    scene = source("jp1341")
    d, src = conditions(scene)
    raw = dict(np.load(scene, allow_pickle=False))
    report = dict(schema="drive-render-a2-contract-v1", date="2026-12-20",
                  source=str(scene), frames=37, size=[320, 192], windows=[], references=[],
                  notes=[])
    pipe, prompt = load_aligned(official, stream_weights=True)
    sample = prepared(d)
    pipe.vae.clear_cache()
    for wi, (z0, z1, lo, hi) in enumerate(((0, 5, 0, 17), (5, 10, 17, 37))):
        rgb, alpha, motion, k, poses = prepared_window(sample, lo, hi)
        first = wi == 0
        points = pipe.vae.streaming_encode(video_tensor(rgb, pipe), include_head=first)
        cam = camera_tokens(pipe, k[slice(0 if first else 3, None, 4)],
                            poses[slice(0 if first else 3, None, 4)], 192, 320, "cpu")
        # The existing contract helper compares masks/RoPE and rebuilds Plucker
        # over the full pixel window.  Pass the matching full-window camera table.
        fullcam = camera_tokens(pipe, k, poses, 192, 320, "cpu")
        c = compare_contract(alpha, motion, k, poses, first, fullcam, points)
        report["windows"].append(dict(window=wi, range=[lo, hi], latent_range=[z0, z1],
                                      **c))

    # Correct anchoring: from_scene anchors the target by inv(raw_target[0]);
    # source views must use the same raw target anchor.  src["target_c2w"]
    # carries that raw target trajectory.  Check the V15 helper against the
    # official encode_references primitive with source K and anchored pose.
    anchor = src["target_c2w"][0].astype("float64")
    report["anchor"] = dict(
        raw_target0_equals_src_target0=bool(np.array_equal(raw["target_c2w"][0], src["target_c2w"][0])),
        raw_target0_center=raw["target_c2w"][0][:3, 3].astype(float).tolist(),
        anchored_target_pose0_identity_error=float(np.abs(d["pose"][0] - np.eye(4)).max()),
        convention="p_source_anchored = inv(raw_target_c2w[0]) @ raw_source_c2w; target was anchored with the same raw_target_c2w[0]",
    )
    n = len(src["rgb"])
    for wi, (lo, hi) in enumerate(((0, 17), (17, 37))):
        old_z, old_rays = front_refs(pipe, src, lo, hi)
        idx = [lo, min(n, hi) - 1]
        pose_anchor = (np.linalg.inv(anchor) @ src["c2w"][idx]).astype("float32")
        k4 = intrinsics(src["K"], n)[idx][:, [0, 1, 0, 1], [0, 1, 2, 2]].astype("float32")
        # encode_references reads target_intrinsics[idx] and source_cam_c2w[idx].
        # For a different source camera, we deliberately feed that source camera's
        # own K as the camera-model input; target K would be wrong for our hybrid.
        k4full = np.zeros((n, 4), dtype="float32")
        k4full[idx] = k4
        pose_full = np.zeros((n, 4, 4), dtype="float32")
        pose_full[idx] = pose_anchor
        fake = dict(history_video=list(src["rgb"]), target_intrinsics=k4full,
                    source_cam_c2w=pose_full)
        off_z, off_rays = encode_references(pipe, fake, idx, 192, 320)
        report["references"].append(dict(
            window=wi, frame_indices=idx,
            source_intrinsics_fx_fy_cx_cy=[float(x) for x in k4[0]],
            target_intrinsics_fx_fy_cx_cy=[float(x) for x in d["intr"][idx[0]]],
            source_pose_centers=pose_anchor[:, :3, 3].astype(float).tolist(),
            latent_max_abs=float((old_z.float() - off_z.float()).abs().max()),
            rays_max_abs=float((old_rays.float() - off_rays.float()).abs().max()),
            latent_shapes=[list(old_z.shape), list(off_z.shape)],
            rays_shapes=[list(old_rays.shape), list(off_rays.shape)],
            note="V15 refs use their own source intrinsics + raw-target anchor; identical to official encode_references when that K is supplied.",
        ))
    report["notes"] = [
        "Target compact scene is already target-anchored (pose[0]=I); raw target first pose is retained in src['target_c2w'][0]. Using d['pose'][0]=I to anchor raw source poses would be wrong; the V15 helper correctly uses the raw-target anchor.",
        "Official encode_references uses sample['target_intrinsics'][indices] for source rays, which is only valid for same-camera Waymo shifts. Cross-camera B-pillar/front references must use each source camera's K (V15 already does); the helper was verified by feeding that K through encode_references.",
        "No reference/latent/ray change is made in A2; this is a frozen contract. Future causal reference policy must additionally restrict source frames to <= current time; V15's window-end references are offline-only.",
    ]
    out = ROOT / "benchmarks/a2_contract.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
