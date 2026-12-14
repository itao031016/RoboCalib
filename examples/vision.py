"""A shifted texture and a single depth pixel. No camera access."""

import numpy as np

from robocalib import align_native_depth, check_drift

reference = np.random.default_rng(9).integers(0, 256, (100, 120), dtype=np.uint8)
current = np.roll(reference, shift=(3, -4), axis=(0, 1))
drift = check_drift(reference, current, roi=(30, 30, 75, 70))
print(f"{drift.status}: dx={drift.dx_px:.2f}, dy={drift.dy_px:.2f} px")
assert drift.status == "shifted" and abs(drift.shift_px - 5) < 0.05

K = np.array([[100.0, 0, 3], [0, 100.0, 2], [0, 0, 1]])
depth = np.zeros((5, 7), dtype=np.uint16)
depth[2, 3] = 1000
T = np.eye(4)
T[0, 3] = 0.01
aligned = align_native_depth(
    depth,
    K_depth=K,
    K_color=K,
    D_depth=np.zeros(5),
    D_color=np.zeros(5),
    T_C_D=T,
    color_shape=(5, 7),
)
assert aligned[2, 4] == 1000
print(f"Depth at (u=4, v=2): {aligned[2, 4]} mm")
