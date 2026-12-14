"""Offline depth projection. Adapted for RoboCalib with strict inversion checks."""

from __future__ import annotations

import cv2
import numpy as np


def _camera(K, D):
    K = np.asarray(K, dtype=float).reshape(3, 3)
    D = np.asarray(D, dtype=float).ravel()
    if (
        not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or K[0, 1]
        or K[1, 0]
    ):
        raise ValueError("expected a finite pinhole matrix without skew")
    if D.size not in (4, 5, 8) or not np.isfinite(D).all():
        raise ValueError("expected 4, 5 or 8 finite OpenCV distortion coefficients")
    return K, D


def _depth_rays(u, v, K, D):
    """Invert radial and tangential distortion with an explicit iteration budget."""
    k1, k2, p1, p2, k3, k4, k5, k6 = np.pad(D, (0, 8 - len(D)))
    fx, fy = K[0, 0], K[1, 1]
    xd, yd = (u - K[0, 2]) / fx, (v - K[1, 2]) / fy
    x, y = xd, yd
    for _ in range(30):
        xx, yy, xy = x * x, y * y, x * y
        r2 = xx + yy
        num = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        den = 1 + r2 * (k4 + r2 * (k5 + r2 * k6))
        if (num <= 0).any() or (den <= 0).any():
            raise ValueError("invalid radial distortion within depth image")
        dx = 2 * p1 * xy + p2 * (r2 + 2 * xx)
        dy = 2 * p2 * xy + p1 * (r2 + 2 * yy)
        radial = num / den
        if np.all(
            np.hypot((x * radial + dx - xd) * fx, (y * radial + dy - yd) * fy) < 1e-9
        ):
            break
        x, y = (xd - dx) / radial, (yd - dy) / radial
    else:
        raise ValueError("depth undistortion did not converge")
    return np.column_stack((x, y))


def align_native_depth(
    depth_mm, *, K_depth, D_depth, K_color, D_color, T_C_D, color_shape, footprint=1
):
    """Project uint16 depth in mm into a (height, width) color grid.

    T_C_D maps depth to color with translation in metres. Preserve the supplied
    positive-determinant linear block. Return the nearest color-axis Z in mm.
    A footprint of 1 rounds to the nearest pixel, 2 covers a 2x2 neighborhood.
    """
    depth = np.asarray(depth_mm)
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError("expected a uint16 depth image in mm")
    if not isinstance(footprint, (int, np.integer)) or footprint not in (1, 2):
        raise ValueError("footprint must be 1 or 2")
    h, w = color_shape
    if not all(isinstance(i, (int, np.integer)) and i > 0 for i in (h, w)):
        raise ValueError("expected positive color height and width")
    Kd, Dd = _camera(K_depth, D_depth)
    Kc, Dc = _camera(K_color, D_color)
    T = np.asarray(T_C_D, dtype=float)
    if (
        T.shape != (4, 4)
        or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1])
        or np.linalg.det(T[:3, :3]) <= 0
    ):
        raise ValueError("expected a finite depth-to-color transform")

    invalid = np.iinfo(np.uint16).max
    out = np.full((h, w), invalid, dtype=np.uint16)
    v, u = np.nonzero((depth > 0) & (depth < invalid))
    if not len(u):
        return np.zeros_like(out)
    rays = _depth_rays(u, v, Kd, Dd)
    xyz = np.column_stack((rays, np.ones(len(u)))) * depth[v, u, None]
    xyz = xyz @ T[:3, :3].T + 1000.0 * T[:3, 3]
    z = np.rint(xyz[:, 2])
    keep = (z > 0) & (z < invalid)
    if not keep.any():
        return np.zeros_like(out)
    uv = cv2.projectPoints(xyz[keep], np.zeros(3), np.zeros(3), Kc, Dc)[0][:, 0]
    z = z[keep].astype(np.uint16)
    start = np.floor(uv + (0.5 if footprint == 1 else 0.0))
    for dy in range(footprint):
        for dx in range(footprint):
            x, y = start[:, 0] + dx, start[:, 1] + dy
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            np.minimum.at(
                out, (y[inside].astype(int), x[inside].astype(int)), z[inside]
            )
    out[out == invalid] = 0
    return out
