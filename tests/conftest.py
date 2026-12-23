"""Small local captures shared by browser and HTTP integration checks."""
from __future__ import annotations

import cv2
import numpy as np
import pytest


@pytest.fixture
def capture(tmp_path):
    from panostitch.synthetic import _R, render_view

    folder = tmp_path / "frames"
    folder.mkdir()
    rng = np.random.default_rng(40)
    texture = rng.integers(0, 255, (640, 1280, 3), np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0.6)
    for i, yaw in enumerate((-12, 0, 12)):
        img = render_view(texture, _R(yaw, 0, 0), 365, (400, 300))
        assert cv2.imwrite(str(folder / f"frame{i}.png"), img)
    return str(folder)
