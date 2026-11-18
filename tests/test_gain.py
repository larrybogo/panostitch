"""The exposure solve must recover known brightness differences.

Seams show a step when two frames disagree in exposure and the solve does not
fix it.  These tests build overlaps with a known gain, so the answer is not a
matter of opinion: the solver must return multipliers that undo it.
"""
from __future__ import annotations

import numpy as np

from panostitch.config import StitchConfig
from panostitch.gain_compensate import compute_gains
from panostitch.project import WarpedImage


def _scene(size=220, seed=5):
    rng = np.random.default_rng(seed)
    # Textured but mid-toned, so no channel is clipped or pure noise.
    base = rng.integers(60, 200, size=(size, size, 3)).astype(np.float32)
    return base


def _warp(index, image, x, y):
    height, width = image.shape[:2]
    mask = np.full((height, width), 255, np.uint8)
    return WarpedImage(index=index, corner=(x, y),
                       image=image.astype(np.uint8), mask=mask)


def _solve(images, gains):
    warped = [_warp(i, images[i], x=0, y=0) for i in range(len(images))]
    cfg = StitchConfig(exposure_compensation=True, white_balance=True)
    return compute_gains(warped, cfg)


def test_known_gains_are_recovered():
    scene = _scene()
    truth = np.array([1.0, 1.5, 0.7, 1.2])
    images = [np.clip(scene * g, 0, 255) for g in truth]
    solved = _solve(images, truth)
    # The solve is defined up to a common factor, so compare ratios.
    got = np.array([solved[i][1] for i in range(len(images))])
    ratios_got = got / got[0]
    ratios_true = (1.0 / truth) / (1.0 / truth[0])
    assert np.allclose(ratios_got, ratios_true, rtol=0.05), (
        f"recovered {ratios_got}, expected {ratios_true}")


def test_a_single_dark_frame_is_brightened():
    """Image 1 was darker than its neighbours and the old solve darkened it."""
    scene = _scene()
    truth = np.array([0.62, 1.0, 1.0])
    images = [np.clip(scene * g, 0, 255) for g in truth]
    solved = _solve(images, truth)
    got = np.array([solved[i][1] for i in range(3)])
    assert got[0] > got[1] * 1.3, (
        f"the dark frame should be raised, got {got}")


def test_disabled_compensation_changes_nothing():
    scene = _scene()
    warped = [_warp(i, scene, 0, 0) for i in range(2)]
    cfg = StitchConfig(exposure_compensation=False)
    gains = compute_gains(warped, cfg)
    assert np.allclose(gains[0], 1.0) and np.allclose(gains[1], 1.0)
