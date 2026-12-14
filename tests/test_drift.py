import numpy as np
import pytest

from robocalib import check_drift

ROI = (30, 30, 70, 70)


@pytest.fixture
def image():
    return np.random.default_rng(34).integers(0, 256, (100, 100), dtype=np.uint8)


@pytest.mark.parametrize(
    ("dx", "dy", "status"), [(0, 0, "stable"), (-4, 3, "shifted"), (20, 0, "uncertain")]
)
def test_shift(image, dx, dy, status):
    shifted = np.roll(image, (dy, dx), axis=(0, 1))
    result = check_drift(image, shifted, roi=ROI)
    assert result.status == status
    assert result.dx_px == pytest.approx(dx, abs=0.03)
    assert result.dy_px == pytest.approx(dy, abs=0.03)


def test_occluded(image):
    assert check_drift(image, np.zeros_like(image), roi=ROI).status == "uncertain"


def test_repeated_texture(image):
    tiled = np.tile(image[:5, :5], (20, 20))
    assert check_drift(tiled, tiled, roi=ROI).status == "uncertain"


def test_invalid_patch(image):
    with pytest.raises(ValueError, match="textured"):
        check_drift(np.zeros_like(image), image, roi=ROI)
    with pytest.raises(ValueError, match="margin"):
        check_drift(image, image, roi=(0, 0, 40, 40))
