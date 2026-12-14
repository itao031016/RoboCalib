"""Solve G_i X C_i = Y using relative motions. All translations are in metres."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


def _rigid(batch):
    t = np.asarray(batch, dtype=float)
    if t.ndim != 3 or t.shape[1:] != (4, 4) or not len(t) or not np.isfinite(t).all():
        raise ValueError("expected a nonempty batch of finite 4x4 poses")
    r = t[:, :3, :3]
    if (
        not np.allclose(t[:, 3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6, rtol=0)
        or np.any(np.linalg.det(r) <= 0)
    ):
        raise ValueError("expected rigid poses with proper rotations")
    return t


def _pairs(base_from_gripper, camera_from_target, mode):
    g, c = _rigid(base_from_gripper), _rigid(camera_from_target)
    if len(g) != len(c):
        raise ValueError("robot and camera pose counts must match")
    if mode == "eye_to_hand":
        return np.linalg.inv(g), c
    if mode != "eye_in_hand":
        raise ValueError("mode must be eye_in_hand or eye_to_hand")
    return g, c


def _rotation(m):
    u, _, vt = np.linalg.svd(m)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def _logs(rotations):
    return np.array([cv2.Rodrigues(r)[0].ravel() for r in rotations])


def _solve_rotation(a, b, method):
    # The Park log relation becomes ambiguous at half turns.
    keep = (np.trace(a, axis1=1, axis2=2) > -1 + 1e-7) & (
        np.trace(b, axis1=1, axis2=2) > -1 + 1e-7
    )
    if keep.sum() < 2:
        raise ValueError("too few usable relative rotations")
    la, lb = _logs(a[keep]), _logs(b[keep])
    for logs in (la, lb):
        s = np.linalg.svd(logs, compute_uv=False)
        if s[1] < max(1e-6, s[0] * 1e-5):
            raise ValueError("need rotations about at least two independent axes")
    if method == "park":
        return _rotation(la.T @ lb)
    if method != "kron":
        raise ValueError("method must be park or kron")
    # Column-major vectorization of A R - R B = 0.
    eye = np.eye(3)
    system = np.vstack([np.kron(eye, x) - np.kron(y.T, eye) for x, y in zip(a, b)])
    _, s, vt = np.linalg.svd(system, full_matrices=False)
    if s[-2] < 1e-8:
        raise ValueError("ambiguous rotation system")
    raw = vt[-1].reshape(3, 3, order="F")
    return _rotation(raw if np.linalg.det(raw) >= 0 else -raw)


@dataclass(frozen=True)
class Calibration:
    """X maps camera to gripper (eye in hand) or camera to base (eye to hand)."""

    mode: str
    method: str
    x: np.ndarray
    anchor: np.ndarray
    condition: float

    def evaluate(self, base_from_gripper, camera_from_target):
        """Measure fixed-target consistency against the original training anchor."""
        g, c = _pairs(base_from_gripper, camera_from_target, self.mode)
        error = np.linalg.inv(self.anchor) @ (g @ self.x @ c)
        mm = 1000 * np.linalg.norm(error[:, :3, 3], axis=1)
        rot = error[:, :3, :3]
        sin = np.linalg.norm(rot - rot.transpose(0, 2, 1), axis=(1, 2)) / np.sqrt(8)
        cos = (np.trace(rot, axis1=1, axis2=2) - 1) / 2
        deg = np.degrees(np.arctan2(sin, cos))

        def stats(values):
            return {
                "rms": float(np.sqrt(np.mean(values**2))),
                "max": float(values.max()),
                "per_pose": values.tolist(),
            }

        return {
            "samples": len(g),
            "translation_mm": stats(mm),
            "rotation_deg": stats(deg),
        }

    def to_dict(self):
        wrist = self.mode == "eye_in_hand"
        return {
            "mode": self.mode,
            "method": self.method,
            "gripper_from_camera" if wrist else "base_from_camera": self.x.tolist(),
            "base_from_target"
            if wrist
            else "gripper_from_target": self.anchor.tolist(),
            "translation_system_condition": self.condition,
        }


def calibrate(base_from_gripper, camera_from_target, *, mode, method="park"):
    """Fit extrinsics from matched 4x4 transforms. Use separate poses for evaluation."""
    g, c = _pairs(base_from_gripper, camera_from_target, mode)
    if len(g) < 3:
        raise ValueError("need at least three paired poses")
    i, j = np.array(list(combinations(range(len(g)), 2))).T
    a = np.linalg.inv(g)[j] @ g[i]
    b = c[j] @ np.linalg.inv(c)[i]
    x = np.eye(4)
    r = _solve_rotation(a[:, :3, :3], b[:, :3, :3], method)
    x[:3, :3] = r
    lhs = (a[:, :3, :3] - np.eye(3)).reshape(-1, 3)
    rhs = (b[:, :3, 3] @ r.T - a[:, :3, 3]).reshape(-1)
    t, _, rank, sv = np.linalg.lstsq(lhs, rhs, rcond=None)
    if rank != 3:
        raise ValueError("translation is underconstrained")
    x[:3, 3] = t
    targets = g @ x @ c
    anchor = np.eye(4)
    anchor[:3, :3] = _rotation(targets[:, :3, :3].mean(axis=0))
    anchor[:3, 3] = targets[:, :3, 3].mean(axis=0)
    return Calibration(mode, method, x, anchor, float(sv[0] / sv[-1]))
