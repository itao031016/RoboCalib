import numpy as np
import pytest

from robocalib.depth import align_native_depth


def project(depth, **overrides):
    args = {
        "K_depth": np.eye(3),
        "D_depth": np.zeros(8),
        "K_color": np.eye(3),
        "D_color": np.zeros(8),
        "T_C_D": np.eye(4),
        "color_shape": (3, 5),
        "footprint": 1,
    }
    args.update(overrides)
    return align_native_depth(np.array(depth, np.uint16), **args)


def test_identity_missing_and_no_wraparound():
    out = project([[700, 0, 65535, 1000]])
    assert out.dtype == np.uint16
    assert out.tolist() == [[700, 0, 0, 1000, 0], [0] * 5, [0] * 5]
    assert not project([[0]]).any()


def test_transform_direction_metric_units_and_color_z():
    T = np.eye(4)
    T[:3, 3] = [0.01, 0.005, 0.2]
    out = project([[300]], K_color=np.diag([100.0, 100.0, 1.0]), T_C_D=T)
    assert out[1, 2] == 500
    assert np.count_nonzero(out) == 1
    T[2, 3] = -0.4
    assert not project([[300]], T_C_D=T).any()


def test_rational_undistortion_and_raw_color_distortion():
    out = project(
        [[0, 0, 700]],
        K_depth=np.diag([5.0, 5.0, 1.0]),
        D_depth=[0, 0, 0, 0, 0, 1, 0, 0],
        D_color=[1, 0, 0, 0, 0],
        K_color=np.diag([16.0, 16.0, 1.0]),
        color_shape=(1, 13),
    )
    assert out[0, 10] == 700
    assert np.count_nonzero(out) == 1


def test_near_sample_wins_and_support_is_clipped_at_border():
    T = np.eye(4)
    T[0, 3] = -0.125
    out = project([[500, 900]], footprint=2, T_C_D=T)
    assert out.tolist() == [[500, 900, 0, 0, 0]] * 2 + [[0] * 5]


def test_non_orthogonal_factory_coefficients_are_preserved():
    T = np.eye(4)
    T[0, 0] = 0.995
    out = project(
        [[0, 700]], T_C_D=T, K_color=np.diag([200.0, 200.0, 1.0]), color_shape=(1, 202)
    )
    assert out[0, 199] == 700


@pytest.mark.parametrize(
    "bad",
    [
        {"D_depth": [0, 1]},
        {"K_color": np.zeros((3, 3))},
        {"T_C_D": np.ones((4, 4))},
        {"footprint": 3},
        {"color_shape": (0, 10)},
    ],
)
def test_reject_invalid_parameters(bad):
    with pytest.raises(ValueError):
        project([[700]], **bad)


def test_no_implicit_conversion_from_meters():
    with pytest.raises(ValueError, match="uint16"):
        align_native_depth(
            np.array([[0.7]]),
            K_depth=np.eye(3),
            D_depth=np.zeros(8),
            K_color=np.eye(3),
            D_color=np.zeros(8),
            T_C_D=np.eye(4),
            color_shape=(1, 1),
        )


@pytest.mark.parametrize(
    "coefficients", [[0.08, -0.1, 0.01, -0.02], [0.08, -0.1, 0.01, -0.02, 0.04]]
)
def test_distorted_round_trip(coefficients):
    K = np.array([[18, 0, 6], [0, 16, 6], [0, 0, 1]])
    depth = np.arange(1, 170, dtype=np.uint16).reshape(13, 13)
    actual = project(
        depth,
        K_depth=K,
        D_depth=coefficients,
        K_color=K,
        D_color=coefficients,
        color_shape=depth.shape,
    )
    np.testing.assert_array_equal(actual, depth)
