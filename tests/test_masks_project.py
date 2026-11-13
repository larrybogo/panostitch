"""Masks belong to the project, not to the folder holding the images."""
from __future__ import annotations

import cv2
import numpy as np

from panostitch2 import gui


def _write(path, values):
    image = np.zeros((8, 8), np.uint8)
    image[2:6, 2:6] = values
    cv2.imwrite(str(path), image)


def test_masks_round_trip_through_a_project(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "_mask_dir", lambda: tmp_path)
    _write(tmp_path / "mask_0.png", 255)
    _write(tmp_path / "mask_3.png", 255)

    payload = gui._project_masks_payload()
    assert set(payload) == {"0", "3"}, "every painted mask is captured"

    for stale in tmp_path.glob("mask_*.png"):
        stale.unlink()
    gui._restore_project_masks(payload)

    restored = sorted(p.name for p in tmp_path.glob("mask_*.png"))
    assert restored == ["mask_0.png", "mask_3.png"]
    expected = np.zeros((8, 8), np.uint8)
    expected[2:6, 2:6] = 255
    after = cv2.imread(str(tmp_path / "mask_0.png"), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(after, expected)


def test_restoring_replaces_previous_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "_mask_dir", lambda: tmp_path)
    _write(tmp_path / "mask_0.png", 255)
    _write(tmp_path / "mask_9.png", 255)

    _write(tmp_path / "mask_0.png", 255)  # a leftover from another project
    gui._restore_project_masks({"1": gui._project_masks_payload()["0"]})

    assert sorted(p.name for p in tmp_path.glob("mask_*.png")) == ["mask_1.png"]
