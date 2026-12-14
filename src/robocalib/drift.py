"""Image displacement screening with an explicit, user-selected reference patch."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Drift:
    dx_px: float
    dy_px: float
    correlation: float
    status: str

    @property
    def shift_px(self):
        return math.hypot(self.dx_px, self.dy_px)


def _gray(image):
    a = np.asarray(image)
    if a.dtype == np.uint8:
        if a.ndim == 2:
            return a
        if a.ndim == 3 and a.shape[-1] == 3:
            return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    raise ValueError("expected uint8 grayscale or BGR images")


def _offset(left, middle, right):
    d = float(left) - 2 * float(middle) + float(right)
    if d >= -1e-12:
        return 0.0
    return float(np.clip((float(left) - float(right)) / (2 * d), -0.5, 0.5))


def check_drift(
    reference, current, *, roi, search_px=20, max_shift_px=2.0, min_corr=0.8
):
    """Measure apparent patch displacement. ROI is (x0, y0, x1, y1), end exclusive."""
    a, b = _gray(reference), _gray(current)
    if a.shape != b.shape:
        raise ValueError("image dimensions differ")
    if not (
        isinstance(search_px, int)
        and 0 < max_shift_px < search_px
        and 0 < min_corr <= 1
    ):
        raise ValueError("require 0 < max_shift_px < search_px and 0 < min_corr <= 1")
    h, w = a.shape
    x, y, u, v = roi
    p = search_px
    if not all(isinstance(i, (int, np.integer)) for i in roi) or not (
        p <= x < u <= w - p and p <= y < v <= h - p
    ):
        raise ValueError("ROI needs a full search margin on every side")
    patch = a[y:v, x:u]
    if patch.std() < 1 or min(patch.shape) < 3:
        raise ValueError("choose a larger, textured patch")
    scores = cv2.matchTemplate(
        b[y - p : v + p, x - p : u + p], patch, cv2.TM_CCOEFF_NORMED
    )
    _, peak, _, (i, j) = cv2.minMaxLoc(scores)
    dx, dy = float(i - p), float(j - p)
    edge = i in (0, 2 * p) or j in (0, 2 * p)
    if not edge:
        dx += _offset(*scores[j, i - 1 : i + 2])
        dy += _offset(*scores[j - 1 : j + 2, i])
    scores[max(0, j - 1) : j + 2, max(0, i - 1) : i + 2] = -np.inf
    if not math.isfinite(peak) or peak < min_corr or edge or scores.max() > peak - 0.02:
        status = "uncertain"
    elif math.hypot(dx, dy) > max_shift_px:
        status = "shifted"
    else:
        status = "stable"
    return Drift(dx, dy, peak, status)
