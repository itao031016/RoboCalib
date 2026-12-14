import cv2
import numpy as np
import pytest

from robocalib import calibrate
from robocalib.cli import _pose, report, synthetic


@pytest.mark.parametrize("mode", ["eye_in_hand", "eye_to_hand"])
@pytest.mark.parametrize("method", ["park", "kron"])
def test_ground_truth(mode, method):
    truth, data = synthetic(mode)
    fit = calibrate(**data["train"], mode=mode, method=method)
    np.testing.assert_allclose(fit.x, truth, atol=1e-10)
    validation = fit.evaluate(**data["holdout"])
    assert validation["samples"] == 6
    assert validation["translation_mm"]["max"] < 1e-8
    assert validation["rotation_deg"]["max"] < 1e-8


@pytest.mark.parametrize("mode", ["eye_in_hand", "eye_to_hand"])
@pytest.mark.parametrize("method", ["park", "kron"])
def test_noisy_against_opencv(mode, method):
    truth, data = synthetic(mode, seed=42)
    g, c = (
        np.asarray(data["train"][k])
        for k in ("base_from_gripper", "camera_from_target")
    )
    rng = np.random.default_rng(4)
    for pose in c:
        pose[:] = pose @ _pose(rng.normal(0, 0.0004, 3), rng.normal(0, 0.0002, 3))
    fit = calibrate(g, c, mode=mode, method=method)
    np.testing.assert_allclose(fit.x, truth, atol=0.002)
    if hasattr(cv2, "calibrateHandEye"):
        robot = g if mode == "eye_in_hand" else np.linalg.inv(g)
        r, t = cv2.calibrateHandEye(
            list(robot[:, :3, :3]),
            list(robot[:, :3, 3]),
            list(c[:, :3, :3]),
            list(c[:, :3, 3]),
            method=cv2.CALIB_HAND_EYE_PARK,
        )
        np.testing.assert_allclose(fit.x[:3, :3], r, atol=1e-5)
        np.testing.assert_allclose(fit.x[:3, 3], t.ravel(), atol=1e-5)


def test_holdout_bias_not_recentered():
    _, data = synthetic("eye_in_hand")
    g = np.array(data["holdout"]["base_from_gripper"])
    g[:, 0, 3] += 0.01
    data["holdout"]["base_from_gripper"] = g.tolist()
    stats = report(data, "park")
    assert stats["train"]["translation_mm"]["max"] < 1e-8
    np.testing.assert_allclose(stats["holdout"]["translation_mm"]["per_pose"], 10.0)


def test_reject_overlapping_holdout():
    _, data = synthetic("eye_to_hand")
    data["holdout"] = data["train"]
    with pytest.raises(ValueError, match="reuses"):
        report(data, "park")


def test_reject_single_axis():
    g = np.stack([_pose([0, 0, theta], [theta, 0, 0]) for theta in [0, 0.3, 0.6, 0.9]])
    with pytest.raises(ValueError, match="axes"):
        calibrate(g, np.linalg.inv(g), mode="eye_in_hand")


@pytest.mark.parametrize("failure", ["reflection", "bad_row", "nan", "count", "few"])
def test_invalid_inputs(failure):
    _, data = synthetic("eye_in_hand")
    g = np.array(data["train"]["base_from_gripper"])
    c = np.array(data["train"]["camera_from_target"])
    if failure == "reflection":
        g[0, :3, 0] *= -1
    if failure == "bad_row":
        c[0, 3, 0] = 1
    if failure == "nan":
        g[0, 1, 3] = np.nan
    if failure == "count":
        c = c[:-1]
    if failure == "few":
        g, c = g[:2], c[:2]
    with pytest.raises(ValueError):
        calibrate(g, c, mode="eye_in_hand")
