"""Patches must survive the trip out of the sphere and back.

A patch is only useful if the picture you edit is the picture that goes back.
These tests check the projection in both directions: a marker placed east of
the centre must appear on the right of the patch, an unedited patch must
reproduce the panorama it came from, and an edit must change nothing outside
the patch.
"""
from __future__ import annotations

import numpy as np
import cv2

from panostitch.patches import apply, extract, footprint

HEIGHT, WIDTH = 360, 720


def _pano() -> np.ndarray:
    lat = (0.5 - (np.arange(HEIGHT) + 0.5) / HEIGHT) * np.pi
    lon = ((np.arange(WIDTH) + 0.5) / WIDTH - 0.5) * 2 * np.pi
    r = (np.sin(lon)[None, :] + 1) * 60 + 60
    g = (np.cos(lat)[:, None] + 1) * 60 + 40
    b = np.full((HEIGHT, WIDTH), 90, np.float32)
    pano = np.stack(np.broadcast_arrays(r, g, b), axis=-1)
    return pano.clip(0, 255).astype(np.uint8)


def test_patch_has_the_requested_size():
    patch = extract(_pano(), lat=0.0, lon=0.0, half_angle=np.pi / 4, size=256)
    assert patch.shape == (256, 256, 3)
    assert patch.dtype == np.uint8


def test_a_marker_east_of_centre_lands_on_the_right():
    pano = _pano()
    # A bright dot 12 degrees east of the patch centre.
    lon0 = 0.0
    lat0 = -0.6
    dot_lon = lon0 + np.radians(12)
    u = int((dot_lon / (2 * np.pi) + 0.5) * WIDTH)
    v = int((0.5 - lat0 / np.pi) * HEIGHT)
    pano[v - 2:v + 3, u - 2:u + 3] = 255

    patch = extract(pano, lat=lat0, lon=lon0, half_angle=np.radians(30), size=201)
    grey = patch.mean(axis=2)
    row, col = np.unravel_index(int(np.argmax(grey)), grey.shape)
    assert col > 100, f"marker should be on the right, found column {col}"
    assert 80 <= row <= 120, f"marker should be near the middle row, found {row}"


def test_an_untouched_patch_reproduces_the_panorama():
    pano = _pano()
    patch = extract(pano, lat=-1.1, lon=0.4, half_angle=np.radians(45), size=320)
    restored = apply(pano.copy(), patch, lat=-1.1, lon=0.4,
                     half_angle=np.radians(45), feather=0.12)
    v0, v1 = footprint(pano, -1.1, 0.4, np.radians(45))
    centre = restored[v0 + (v1 - v0) // 3: v1 - (v1 - v0) // 3]
    reference = pano[v0 + (v1 - v0) // 3: v1 - (v1 - v0) // 3]
    difference = np.abs(centre.astype(int) - reference.astype(int))
    assert difference.mean() < 2.0, f"round trip drifted by {difference.mean():.2f}"
    assert difference.max() <= 12, f"round trip produced a {difference.max()} step"


def test_an_edit_changes_only_inside_the_patch():
    pano = _pano()
    patch = extract(pano, lat=-1.0, lon=0.0, half_angle=np.radians(40), size=256)
    patch[:] = (0, 0, 255)  # paint the whole patch red
    edited = apply(pano, patch, lat=-1.0, lon=0.0, half_angle=np.radians(40))
    changed = np.any(edited != pano, axis=2)
    v0, v1 = footprint(pano, -1.0, 0.0, np.radians(40))
    assert changed[:v0].sum() == 0, "rows above the patch changed"
    assert changed[v1:].sum() == 0, "rows below the patch changed"
    assert changed.sum() > 0, "the patch did not reach the panorama"


def test_a_nadir_patch_covers_the_whole_bottom_band():
    pano = _pano()
    v0, v1 = footprint(pano, -np.pi / 2, 0.0, np.radians(60))
    assert v1 == HEIGHT
    patch = extract(pano, lat=-np.pi / 2, lon=0.0, half_angle=np.radians(60), size=128)
    assert patch.shape == (128, 128, 3)
    # Every column of the bottom band must be touched: the nadir is a pole, so
    # the patch wraps the full longitude range.
    patch[:] = (0, 255, 0)
    edited = apply(pano, patch, lat=-np.pi / 2, lon=0.0, half_angle=np.radians(60))
    last_row = edited[HEIGHT - 1]
    assert np.all(last_row[:, 1] > 200), "the nadir row was not covered"


def test_a_projects_patches_are_put_back_after_stitching(tmp_path):
    """Reopening a project must not lose the nadir work it carries."""
    import base64
    import threading
    from panostitch import gui

    pano = _pano()
    cv2.imwrite(str(tmp_path / "panorama.jpg"), pano)
    green = np.zeros((128, 128, 3), np.uint8)
    green[:] = (0, 255, 0)
    ok, buffer = cv2.imencode(".png", green)
    assert ok
    state = {
        "pending_patches": [{
            "lat": -np.pi / 2, "lon": 0.0, "half": np.radians(55),
            "png": base64.b64encode(buffer.tobytes()).decode(),
        }]
    }
    assert gui._apply_pending_patches(tmp_path, "panorama.jpg", state,
                                      threading.Lock()) == 1
    after = cv2.imread(str(tmp_path / "panorama.jpg"))
    assert after[HEIGHT - 2, WIDTH // 2, 1] > 150, "the patch did not reach the nadir"
    assert state["pending_patches"] == [], "pending patches must be consumed"
    assert len(state["patch_list"]) == 1
    assert (tmp_path / "panorama_base.jpg").exists()
