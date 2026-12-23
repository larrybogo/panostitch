"""Downscaling an inspection image must keep the original point geometry."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from panostitch.services import reports


def test_scaled_pair_previews_apply_scale_once_on_each_side(tmp_path, monkeypatch):
    frames = [np.zeros((2400, 600, 3), np.uint8)] * 2
    marked = []
    monkeypatch.setattr(cv2, "drawMarker", lambda image, xy, *args: marked.append(xy))
    reports._save_control_point_views(frames, {"i": 0, "j": 1},
                                      [((200, 1000), (500, 900), True)], tmp_path)
    assert marked == [(100, 500), (250, 450)]


def test_warp_preview_rescales_image_and_translation(tmp_path):
    frames = [np.zeros((1600, 2400, 3), np.uint8) for _ in range(2)]
    # The same marker appears 400 px to the right in the left source.
    frames[0][1000:1100, 1000:1100] = 255
    frames[1][1000:1100, 600:700] = 255
    transform = np.array([[1., 0., 400.], [0., 1., 0.], [0., 0., 1.]])
    reports._save_warp_preview(frames, {"i": 0, "j": 1, "status": "verified"},
                               transform, tmp_path / "warp.png")
    preview = cv2.imread(str(tmp_path / "warp.png"))
    assert preview.shape == (800, 1200, 3)
    assert np.all(preview[525, 525] == 255)
    assert np.all(preview[525, 725] == 0)
    assert transform[0, 2] == 400.


def test_unwritable_overlay_reports_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    with pytest.raises((OSError, ValueError), match="matches.jpg"):
        reports._save_overlay([np.zeros((100, 100, 3), np.uint8)] * 2,
                              {"i": 0, "j": 1}, [], tmp_path / "matches.jpg")


def test_decluttered_labels_keep_numbers_and_both_original_point_sets(tmp_path):
    points = [((10, 80), (20, 80), True), ((11, 81), (160, 90), True),
              ((150, 90), (21, 82), True), ((222, 130), (155, 65), True)]
    payload = reports._editor_control_payload(points)
    report = {"i": 0, "j": 1, "control_points": payload}
    frames = [np.zeros((180, 230, 3), np.uint8) for _ in range(2)]
    reports._save_control_points(frames, report, points, tmp_path / "controls.jpg")
    assert report["visible_labels"] == 2
    assert [n for n, _ in reports._spaced_labels(report, points, 1)] == [1, 4]
    assert report["control_points"] == reports._editor_control_payload(points)
    assert not any(image.any() for image in frames)


def test_many_manual_points_take_precedence_in_the_editor():
    points = [((i, i), (i + 1, i), True) for i in range(103)]
    payload = reports._editor_control_payload(points, manual_count=90)
    assert len(payload) == 90
    assert [p["left"][0] for p in payload] == list(range(13, 103))


def test_labels_facing_each_other_at_the_right_edge_are_kept_apart():
    points = [((416, 80), (48, 120), True), ((480, 82), (350, 150), True),
              ((480, 135), (325, 150), True)]
    assert [n for n, _ in reports._spaced_labels({}, points, 1)] == [1, 3]
