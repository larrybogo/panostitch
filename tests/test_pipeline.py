import json
import os

import cv2
import numpy as np
import pytest

from panostitch.benchmark import score_against_gt
from panostitch.config import StitchConfig
from panostitch.gain_compensate import apply_gain, compute_gains
from panostitch.metrics import ssim
from panostitch.project import warp_image
from panostitch.stitcher import PanoStitcher
from panostitch.synthetic import generate


@pytest.fixture(scope="module")
def horizontal_scene(tmp_path_factory):
    out = tmp_path_factory.mktemp("horizontal5")
    generate("horizontal5", str(out), seed=11)
    files = sorted(f for f in os.listdir(out) if f.endswith(".png"))
    images = [cv2.imread(os.path.join(out, f), cv2.IMREAD_COLOR) for f in files]
    return str(out), images


@pytest.fixture(scope="module")
def horizontal_result(horizontal_scene):
    _, images = horizontal_scene
    cfg = StitchConfig(save_diagnostics=False, seam_megapix=0.05)
    return PanoStitcher(cfg).stitch(images)


def test_all_views_are_kept(horizontal_result):
    assert horizontal_result.topology.rejected == []
    assert len(horizontal_result.topology.kept) == 5


def test_bundle_adjustment_reaches_subpixel_error(horizontal_result):
    assert horizontal_result.ba_report.rms_after < 1.0
    assert (horizontal_result.ba_report.rms_after
            < horizontal_result.ba_report.rms_before)


def test_cameras_agree_with_ground_truth(horizontal_scene, horizontal_result):
    scene_dir, _ = horizontal_scene
    scores = score_against_gt(horizontal_result,
                              os.path.join(scene_dir, "ground_truth.json"))
    assert scores["mean_rot_err_deg"] < 0.2
    assert scores["mean_focal_err_pct"] < 1.0


def test_panorama_is_a_full_two_to_one_equirect(horizontal_result):
    """The canvas is the whole sphere; uncovered polar caps stay black.

    A five-frame ring cannot fill a sphere, so asserting a fill fraction made
    the test fail for the correct behaviour.  What must hold is the output
    geometry (exactly 2:1) and that the captured band is wider than one frame.
    """
    pano = horizontal_result.panorama
    assert pano.ndim == 3 and pano.shape[2] == 3
    assert abs(pano.shape[1] / pano.shape[0] - 2.0) < 0.01
    covered = pano.any(axis=2)
    columns = np.flatnonzero(covered.any(axis=0))
    assert columns.size > 1600
    assert covered.any()


def test_every_covered_pixel_has_exactly_one_owner(horizontal_result):
    covered = horizontal_result.panorama.any(axis=2)
    labelled = horizontal_result.label_map >= 0
    assert (covered & ~labelled).sum() == 0


def test_unrelated_image_lands_in_rejected(tmp_path):
    scene = tmp_path / "outlier"
    generate("outlier", str(scene), seed=3)
    with open(scene / "ground_truth.json") as f:
        gt = json.load(f)
    alien = {k for k, im in enumerate(gt["images"]) if im["alien"]}
    files = sorted(f for f in os.listdir(scene) if f.endswith(".png"))
    images = [cv2.imread(str(scene / f), cv2.IMREAD_COLOR) for f in files]

    result = PanoStitcher(
        StitchConfig(save_diagnostics=False, seam_megapix=0.05)).stitch(images)

    assert alien.issubset(set(result.topology.rejected))


def test_seventh_rectilinear_frame_is_not_a_fisheye_pole(tmp_path):
    """The pole correction needs a calibrated fisheye centre; pinholes have none."""
    paths = generate("handheld", str(tmp_path), seed=11)
    images = [cv2.imread(path) for path in paths]
    cfg = StitchConfig(save_diagnostics=False, seam_megapix=0.05, compose_megapix=0.1)
    result = PanoStitcher(cfg).stitch(images)
    assert sorted(result.topology.kept) == list(range(8))
    assert result.ba_report.rms_after < 1
    assert result.panorama.any()
    assert abs(result.panorama.shape[1] - 2 * result.panorama.shape[0]) <= 1


def _overlap_mismatch(warps):
    steps = []
    x0 = min(w.corner[0] for w in warps)
    y0 = min(w.corner[1] for w in warps)
    x1 = max(w.corner[0] + w.image.shape[1] for w in warps)
    y1 = max(w.corner[1] + w.image.shape[0] for w in warps)
    canvas = [np.zeros((y1 - y0, x1 - x0, 3), np.float32) for _ in warps]
    cover = [np.zeros((y1 - y0, x1 - x0), bool) for _ in warps]
    for k, w in enumerate(warps):
        cx, cy = w.corner[0] - x0, w.corner[1] - y0
        h, wd = w.image.shape[:2]
        canvas[k][cy:cy + h, cx:cx + wd] = w.image
        cover[k][cy:cy + h, cx:cx + wd] = w.mask > 0
    for a in range(len(warps)):
        for b in range(a + 1, len(warps)):
            both = cover[a] & cover[b]
            if both.sum() > 500:
                steps.append(abs(canvas[a][both].mean()
                                 - canvas[b][both].mean()))
    return float(np.mean(steps))


def test_gain_compensation_pulls_mismatched_exposures_together(
        horizontal_result, horizontal_scene):
    _, images = horizontal_scene
    cfg = StitchConfig(save_diagnostics=False)
    scale = horizontal_result.surface_scale
    warps = []
    for idx, cam in sorted(horizontal_result.cameras.items()):
        w = warp_image(images[idx], cam, scale, cfg.surface)
        if idx % 2 == 0:
            w.image = np.clip(w.image.astype(np.float32) * 0.5,
                              0, 255).astype(np.uint8)
        warps.append(w)

    gains = compute_gains(warps, cfg)
    for k, w in enumerate(warps):
        if k % 2 == 0:
            assert gains[w.index][0] > 1.0
        else:
            assert gains[w.index][0] < 1.0

    before = _overlap_mismatch(warps)
    for w in warps:
        w.image = apply_gain(w.image, gains[w.index])
    assert _overlap_mismatch(warps) < 0.5 * before


def test_ssim_is_one_for_identical_images():
    rng = np.random.default_rng(8)
    img = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    assert ssim(img, img) == pytest.approx(1.0, abs=1e-6)


def test_ssim_drops_on_uncorrelated_noise():
    rng = np.random.default_rng(9)
    a = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    b = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    assert ssim(a, b) < 0.2
