# RoboCalib

[中文指南](README.zh-CN.md) · [Vision example](examples/vision.py) · [Tests](tests)

Estimate a camera transform from paired robot and target poses, then check
whether it generalizes to poses held out of the fit. The same package includes
a patch-based image shift check and projection of raw depth into a color grid.

All examples run offline on synthetic inputs. The tool reads poses you supply.
It does not connect to a robot, detect a board or change camera settings.

## Reproduce a calibration

Use Python 3.10+ in a fresh environment. The package installs headless OpenCV.

```bash
git clone https://github.com/itao031016/RoboCalib.git
cd RoboCalib
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
robocalib demo --mode eye_in_hand --save sample.json
robocalib solve sample.json --method kron
python examples/vision.py
```

The demo generates 12 training poses and 6 held-out poses. It prints the
known transform under `synthetic_truth` along with the fit. The default
`park` solver uses rotation vectors. The second command repeats the fit using
the `kron` solver and its Kronecker product rotation system. Both solve
translation by least squares. On these noiseless inputs, both methods should
produce residuals close to zero. Use a new filename for each demo.

## Prepare your data

Use the generated JSON as a template. Each matrix is a 4×4 rigid transform
acting on column vectors. **A_from_B maps coordinates from B to A.**
Translations are in **metres**. Each of the `train` and `holdout` objects has
two arrays, paired by index at the same acquisition time.

| Input | Direction |
| --- | --- |
| `base_from_gripper` | gripper → robot base |
| `camera_from_target` | calibration target → camera optical frame |

Choose the top-level `mode` according to which parts are rigidly attached.

| Mode | Setup | Estimated X | Fixed anchor Y |
| --- | --- | --- | --- |
| `eye_in_hand` | Camera on gripper, target fixed in workspace | gripper_from_camera | base_from_target |
| `eye_to_hand` | Fixed camera, target on gripper | base_from_camera | gripper_from_target |

With the two input transforms named G and C respectively, the fixed pose
is `G X C` for eye in hand and `inverse(G) X C` for eye to hand.
Use at least three distinct training pairs, with rotations about two or more
independent axes. Prefer a diverse set covering the working volume.
Pairwise motion construction takes quadratic space and time in the pose count.
Use representative poses rather than every frame of a long video.

## Read the report

`robocalib solve sample.json` returns JSON. The held-out check uses the
**training** anchor Y without re-estimating it. For instance, a uniform
10 mm offset in the held-out target positions can remain visible even if
the held-out poses agree perfectly with one another.

- `translation_mm` and `rotation_deg` contain per-pose, RMS and maximum
  consistency errors. Look at the worst poses as well as the mean trend.
- `translation_system_condition` measures sensitivity of the translation
  least-squares system. Large values warrant closer inspection of pose diversity.
- The CLI rejects training poses repeated in the holdout. Choose genuinely
  independent views yourself. Low consistency errors cannot establish absolute
  accuracy or rule out shared systematic errors. Compare against independent
  measurements before relying on a result.

### Python API

```python
import json
from pathlib import Path
from robocalib import calibrate

data = json.loads(Path("sample.json").read_text())
fit = calibrate(**data["train"], mode=data["mode"], method="park")
print(fit.x)
print(fit.evaluate(**data["holdout"])["translation_mm"]["rms"])
```

## Image checks

Run [examples/vision.py](examples/vision.py) for both operations.

| Function | Inputs and interpretation |
| --- | --- |
| `check_drift` | Two equally sized uint8 grayscale or BGR images. Select a textured, rigid feature with an exclusive-end ROI `(x0, y0, x1, y1)` and a full search margin. Positive dx points right, positive dy down. |
| `align_native_depth` | uint16 optical-axis depth in mm, pinhole intrinsics, 4/5/8 OpenCV distortion coefficients, depth-to-color `T_C_D` in metres and `color_shape=(height, width)`. |

Drift status is `stable`, `shifted` or `uncertain`. Weak, ambiguous or
boundary matches are uncertain. A patch can move because of occlusion or
scene changes. A stable patch cannot certify a 3D extrinsic transform.

Depth projection skips 0 and 65535. Collisions keep the nearest color-frame
Z. Missing pixels remain zero. The default footprint is one pixel. Use
`footprint=2` for a 2×2 neighborhood. The supplied linear block is applied
as given. Use zero color distortion for a rectified target image.

## Checks and contributions

```bash
python -m pip install '.[test]'
python -m pytest -q
```

Tests include known transforms, noisy pairs, degenerate motion, shifted
holdouts, repeated textures and depth collisions. When available, OpenCV's
Park implementation provides an additional cross-check. Report issues with
synthetic examples and your Python, NumPy and OpenCV versions. Keep private
images, calibration files and robot logs out of issues and commits.

[Apache-2.0](LICENSE)
