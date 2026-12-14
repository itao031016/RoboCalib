"""Fit paired poses from a JSON file or try a synthetic example."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .handeye import calibrate


def _pose(rvec, xyz):
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(np.array(rvec, dtype=float))[0]
    t[:3, 3] = xyz
    return t


def synthetic(mode, seed=17):
    """Generate a known transform, a training set and an independent test set."""
    rng = np.random.default_rng(seed)
    x = _pose([0.12, -0.17, 0.2], [0.05, 0.02, -0.04])
    y = _pose([-0.14, 0.23, 0.09], [0.12, 0.07, 0.8])
    g = np.stack(
        [_pose(rng.uniform(-0.4, 0.4, 3), rng.uniform(-0.1, 0.1, 3)) for _ in range(18)]
    )
    c = np.linalg.inv(x) @ (np.linalg.inv(g) if mode == "eye_in_hand" else g) @ y

    def rows(s):
        return {"base_from_gripper": g[s].tolist(), "camera_from_target": c[s].tolist()}

    return x, {"mode": mode, "train": rows(slice(12)), "holdout": rows(slice(12, None))}


def report(data, method):
    train = data["train"]
    holdout = data["holdout"]
    fit = calibrate(**train, mode=data["mode"], method=method)
    validation = fit.evaluate(**holdout)
    for key in ("base_from_gripper", "camera_from_target"):
        for sample in holdout[key]:
            if np.any(
                np.all(np.isclose(train[key], sample, rtol=0, atol=1e-9), axis=(1, 2))
            ):
                raise ValueError(f"holdout reuses a training pose in {key}")
    return {
        **fit.to_dict(),
        "train": fit.evaluate(**train),
        "holdout": validation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo", help="generate paired synthetic poses")
    demo.add_argument(
        "--mode", choices=("eye_in_hand", "eye_to_hand"), default="eye_in_hand"
    )
    demo.add_argument("--save", type=Path, help="create a new input JSON file")
    solve = commands.add_parser(
        "solve", help="fit poses and report held-out consistency"
    )
    solve.add_argument("file", type=Path)
    for p in (demo, solve):
        p.add_argument("--method", choices=("park", "kron"), default="park")
    args = parser.parse_args()
    try:
        if args.action == "demo":
            truth, data = synthetic(args.mode)
            if args.save:
                with args.save.open("x", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            result = report(data, args.method)
            result["synthetic_truth"] = truth.tolist()
        else:
            result = report(
                json.loads(args.file.read_text(encoding="utf-8")), args.method
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
