"""Real codecs and filesystem paths, including Windows' Unicode fallback."""
from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from panostitch import cli
from panostitch.image_io import imread, imwrite
from panostitch.services.exports import _save_job
from panostitch.services.frames import _load_images_with_progress
from panostitch.services.storage import write_image


@pytest.mark.parametrize("suffix", [".JPG", ".png", ".tif", ".webp"])
def test_codec_parameters_and_pixels_match(tmp_path, suffix):
    folder = tmp_path / "Café [庭]"
    folder.mkdir()
    photo = np.random.default_rng(19).integers(0, 256, (51, 87, 3), np.uint8)
    params = [cv2.IMWRITE_JPEG_QUALITY, 91] if suffix == ".JPG" else []
    reference = cv2.imencode(suffix, photo, params)[1]
    target = folder / ("東京" + suffix)
    write_image(target, photo, params)
    assert target.read_bytes() == reference.tobytes()
    for mode in (cv2.IMREAD_COLOR, cv2.IMREAD_GRAYSCALE):
        assert np.array_equal(imread(target, mode), cv2.imdecode(reference, mode))
    actual = cli.load_images(str(folder))
    assert len(actual) == 1
    assert np.array_equal(actual[0], imread(target))
    _, loaded = _load_images_with_progress(str(folder), {}, threading.Lock())
    assert np.array_equal(actual[0], loaded[0])
    target.write_bytes(b"")
    assert imread(target) is None
    target.unlink()
    assert imread(target) is None


def test_export_from_unicode_home_and_cancellation(tmp_path):
    folder = tmp_path / "Tromsø"
    folder.mkdir()
    source = folder / "清晨.jpg"
    assert imwrite(source, np.full((40, 80, 3), 132, np.uint8))
    target = tmp_path / "终稿.png"
    state, lock, cancel = {}, threading.Lock(), threading.Event()
    target.write_bytes(b"previous export")
    cancel.set()
    _save_job(target, source, state, lock, cancel, 3)
    assert state["status"] == "cancelled"
    assert target.read_bytes() == b"previous export"
    cancel.clear()
    _save_job(target, source, state, lock, cancel, 3)
    assert state["saved_generation"] == 3
    assert np.array_equal(imread(target), imread(source))
    assert not list(tmp_path.glob(".*panostitch-*"))


def test_unsupported_extension_leaves_existing_file_intact(tmp_path):
    path = tmp_path / "original.panostitch"
    path.write_bytes(b"original")
    with pytest.raises(OSError, match="original.panostitch"):
        write_image(path, np.zeros((5, 5, 3), np.uint8))
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_cli_refuses_to_replace_a_source_frame(tmp_path):
    target = tmp_path / "frame.png"
    target.write_bytes(b"original")
    with pytest.raises(SystemExit) as error:
        cli.main(["stitch", str(tmp_path), "--out", str(target)])
    assert error.value.code == 2
    assert target.read_bytes() == b"original"
