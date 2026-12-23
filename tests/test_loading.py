"""One unreadable file must not condemn the whole folder.

A zero-byte JPEG left behind by an interrupted save made Upload look broken:
the loader raised on the first file it could not read and the user had no way
to know which file, or to proceed.  These tests lock both halves of the
behaviour — skip and report when loading a folder, refuse when a stitch would
silently lose a frame the layout expects.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from panostitch.gui import _load_images_with_progress


def _write_frame(path, value=0):
    cv2.imwrite(str(path), np.full((40, 60, 3), value, np.uint8))


def test_unreadable_file_is_skipped_and_reported(tmp_path):
    _write_frame(tmp_path / "pano_bracket_01.jpg")
    _write_frame(tmp_path / "pano_bracket_02.jpg", 120)
    (tmp_path / "pano_bracket_03.jpg").write_bytes(b"")  # the leftover

    skipped: list[str] = []
    state: dict = {}
    files, images = _load_images_with_progress(
        str(tmp_path), state, threading.Lock(), skipped=skipped)

    assert len(images) == 2
    assert [path.name for path in files] == [
        "pano_bracket_01.jpg", "pano_bracket_02.jpg"]
    assert skipped == ["pano_bracket_03.jpg"], "the user must be told which file"


def test_stitching_paths_still_refuse_a_missing_frame(tmp_path):
    _write_frame(tmp_path / "pano_bracket_01.jpg")
    (tmp_path / "pano_bracket_02.jpg").write_bytes(b"")

    with pytest.raises(ValueError, match="pano_bracket_02"):
        _load_images_with_progress(str(tmp_path), {}, threading.Lock())


def test_a_folder_with_nothing_readable_says_so(tmp_path):
    (tmp_path / "pano_bracket_01.jpg").write_bytes(b"")
    (tmp_path / "pano_bracket_02.jpg").write_bytes(b"")

    with pytest.raises(ValueError, match="could be read"):
        _load_images_with_progress(
            str(tmp_path), {}, threading.Lock(), skipped=[])


def test_confirmed_frame_list_excludes_new_exports_and_catches_missing_sources(tmp_path):
    for name in ("first.jpg", "second.jpg", "exported panorama.png"):
        _write_frame(tmp_path / name)
    order = ["second.jpg", "first.jpg"]
    files, _ = _load_images_with_progress(str(tmp_path), {}, threading.Lock(), image_order=order)
    assert [file.name for file in files] == order
    (tmp_path / "first.jpg").unlink()
    with pytest.raises(ValueError, match="first.jpg"):
        _load_images_with_progress(str(tmp_path), {}, threading.Lock(), image_order=order)
