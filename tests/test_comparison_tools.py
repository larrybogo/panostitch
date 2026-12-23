"""Check the reference comparison against images of known geometry."""
import cv2
import numpy as np
import pytest

from tools.compare_reference import crop_offsets, equirect_crop_to_equirect, masked_ssim
from tools.geometric_agreement import shifts


@pytest.mark.parametrize("width", [640, 641])
def test_identical_panorama_has_no_reference_grid_shift(width):
    img = np.random.default_rng(8).integers(12, 240, (width // 2, width, 3), dtype=np.uint8)
    assert list(crop_offsets(img)) == [(0, 0)]
    for w in (width, 320):
        expected = cv2.resize(img, (w, w // 2), interpolation=cv2.INTER_AREA)
        actual = equirect_crop_to_equirect(img, 0, w, w // 2)
        assert np.array_equal(expected, actual)
        assert masked_ssim(expected[:, :, 0], actual[:, :, 0]) == pytest.approx(1)


def test_crop_preserves_both_edges_and_labels_only_populated_tiles():
    img = np.random.default_rng(8).integers(12, 240, (40, 160), dtype=np.uint8)
    full = equirect_crop_to_equirect(img, 40, 160, 80)
    assert not full[:40].any() and np.array_equal(full[40:], img)
    positions = []
    offsets = shifts(full, full, tiles=(4, 2), positions=positions)
    assert positions == [(x, 1) for x in range(4)]
    assert np.allclose(offsets[:, :2], 0, atol=0.001)
