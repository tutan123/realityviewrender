---
viewer: false
license: other
license_name: waymo-dataset-license-agreement-for-non-commercial-use
license_link: https://waymo.com/open/terms/
---

# DriveRender fixed-offset inputs

These archives contain front-camera frames from the Waymo Open Dataset validation split, projected frames, masks, poses and metadata for 11 DriveRender cases. Access and reuse are subject to the [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/). Keep these files private. Distribution requires compliance with Section 2, including verification that each recipient has registered with Waymo and accepted its terms.

| Archive | Scenes |
| --- | --- |
| `driverender_shift_3m.tar` | 001, 074, 087, 123, 178, 183 |
| `driverender_shift_4m.tar` | 025, 093, 139, 152, 155 |

From the [DriveRender repository](https://github.com/XUjiayi777/DriveRender/tree/streaming#fixed-offset-examples), sign in with an authorized Hugging Face account and run the following commands. The manifest lists the SHA-256 digest of each archive.

```bash
hf download jxugl777/DriveRender-Waymo-Shifts --repo-type dataset \
  --include '*.tar' --local-dir data
tar -xf data/driverender_shift_3m.tar -C data
tar -xf data/driverender_shift_4m.tar -C data
python inference.py --shift-m -3 --scene 001 --model 14b --steps 1
```

## Attribution

```bibtex
@misc{waymo_open_dataset,
  title = {Waymo Open Dataset: An autonomous driving dataset},
  website = {\url{https://www.waymo.com/open}},
  year = {2019-2025}
}
```
