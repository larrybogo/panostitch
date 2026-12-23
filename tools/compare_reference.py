"""Compare a Panostitch equirectangular output against a reference panorama.

The reference is a *cylindrical* crop (width = 2*pi*f, height = f * vertical_fov),
while Panostitch writes a full 2:1 equirectangular image.  A pixel diff is
therefore meaningless until the reference is resampled onto the same grid.
This tool reprojects the reference to equirectangular, searches over the
cylindrical focal length, vertical centre and yaw offset, and reports SSIM
plus a displacement heat map.

    python tools/compare_reference.py ours.jpg reference.jpg --out .cache/compare
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panostitch.image_io import imread  # noqa: E402
from panostitch.services.storage import write_image  # noqa: E402


def cylindrical_to_equirect(ref: np.ndarray, f_c: float, cy: float,
                            out_w: int, out_h: int) -> np.ndarray:
    """Sample a cylindrical panorama into an equirectangular grid."""
    lon = (np.arange(out_w, dtype=np.float32) / out_w) * (2 * np.pi) - np.pi
    lat = (0.5 - np.arange(out_h, dtype=np.float32) / out_h) * np.pi
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    x = f_c * lon_grid + ref.shape[1] * 0.5
    y = f_c * np.tan(lat_grid) + cy
    inside = ((x >= 0) & (x < ref.shape[1] - 1)
              & (y >= 0) & (y < ref.shape[0] - 1))
    x = np.clip(x, 0, ref.shape[1] - 1).astype(np.float32)
    y = np.clip(y, 0, ref.shape[0] - 1).astype(np.float32)
    out = cv2.remap(ref, x, y, cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    out[~inside] = 0
    return out


def equirect_crop_to_equirect(ref: np.ndarray, y0: float,
                              out_w: int, out_h: int) -> np.ndarray:
    """Sample a vertically cropped equirectangular panorama onto a full grid."""
    # Full panoramas must use the same pixel centres and area filter as
    # the comparison image. The old grid shrank both axes by one pixel.
    full_h = ref.shape[1] // 2
    if ref.shape[0] >= full_h and not y0:
        return cv2.resize(ref, (out_w, out_h), interpolation=cv2.INTER_AREA)
    x = (np.arange(out_w, dtype=np.float32) + 0.5) * (ref.shape[1] / out_w) - 0.5
    y = (np.arange(out_h, dtype=np.float32) + 0.5) * (full_h / out_h) - 0.5 - y0
    grid_x, grid_y = np.meshgrid(x, y)
    out = cv2.remap(ref, grid_x, grid_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[(y < -0.5) | (y >= ref.shape[0] - 0.5)] = 0
    return out


def crop_offsets(ref: np.ndarray):
    """Search only real vertical crop positions, including both poles."""
    missing = max(0, ref.shape[1] // 2 - ref.shape[0])
    for fraction in np.linspace(0, 1, 21) if missing else (0.0,):
        yield fraction, fraction * missing


def masked_ssim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mask = (a > 4) & (b > 4)
    if mask.sum() < 100:
        return float("nan")
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / (
        (mu_a ** 2 + mu_b ** 2 + C1) * (var_a + var_b + C2))
    return float(s[mask].mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("reference")
    ap.add_argument("--out", default=".cache/compare")
    ap.add_argument("--width", type=int, default=1600,
                    help="working width for the search")
    args = ap.parse_args(argv)

    ours_full = imread(args.ours)
    ref = imread(args.reference)
    if ours_full is None or ref is None:
        raise SystemExit("could not read one of the panoramas")
    print(f"ours      {ours_full.shape}  {args.ours}")
    print(f"reference {ref.shape}  {args.reference}")

    out_w = args.width
    out_h = out_w // 2
    ours = cv2.resize(ours_full, (out_w, out_h), interpolation=cv2.INTER_AREA)

    ref_w = ref.shape[1]
    base_f = ref_w / (2 * np.pi)
    gray_ours = cv2.cvtColor(ours, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask_ours = gray_ours > 4

    def score_of(candidate, mask_ours=mask_ours, gray_ours=gray_ours):
        gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float32)
        both = mask_ours & (gray > 4)
        if both.sum() < 0.2 * out_w * out_h:
            return -1.0
        a = gray_ours[both] - gray_ours[both].mean()
        b = gray[both] - gray[both].mean()
        return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def candidates():
        for frac, y0 in crop_offsets(ref):
            yield f"equirect crop y0={frac:.2f}", equirect_crop_to_equirect(ref, y0, out_w, out_h)
        for f_scale in (0.95, 0.975, 1.0, 1.025, 1.05):
            for dy in (-0.15, -0.05, 0.0, 0.05, 0.15):
                cy = ref.shape[0] * (0.5 + dy)
                yield (f"cylindrical f_scale={f_scale:.3f} dy={dy:+.2f}",
                       cylindrical_to_equirect(ref, base_f * f_scale, cy, out_w, out_h))

    best = max(((score_of(c), name, c) for name, c in candidates()), key=lambda item: item[0])
    score, name, candidate = best
    print(f"\nbest fit  : {name}  corr={score:.3f}")

    gray_a = cv2.cvtColor(ours, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # yaw alignment by circular cross correlation of column means
    col_a = gray_a.mean(axis=0) - gray_a.mean()
    col_b = gray_b.mean(axis=0) - gray_b.mean()
    shift = int(np.argmax(np.fft.ifft(np.fft.fft(col_a) * np.conj(np.fft.fft(col_b))).real))
    if shift > out_w // 2:
        shift -= out_w
    print(f"yaw offset : {shift} px at {out_w}px width "
          f"({360.0 * shift / out_w:.1f} deg)")
    candidate_shift = np.roll(candidate, shift, axis=1)

    score = masked_ssim(cv2.cvtColor(ours, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(candidate_shift, cv2.COLOR_BGR2GRAY))
    print(f"SSIM       : {score:.4f} (masked, {out_w}x{out_h})")

    diff = cv2.absdiff(ours, candidate_shift).max(axis=2)
    both = (cv2.cvtColor(ours, cv2.COLOR_BGR2GRAY) > 4) & \
           (cv2.cvtColor(candidate_shift, cv2.COLOR_BGR2GRAY) > 4)
    if both.any():
        print(f"|diff|     : median={np.median(diff[both]):5.1f} "
              f"p90={np.percentile(diff[both], 90):5.1f} "
              f"(of 255)")

    os.makedirs(args.out, exist_ok=True)
    write_image(Path(args.out) / "reference_equirect.jpg", candidate_shift)
    stack = np.vstack([ours, candidate_shift])
    write_image(Path(args.out) / "stacked.jpg", stack,
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    heat = cv2.applyColorMap(cv2.convertScaleAbs(diff, alpha=3),
                             cv2.COLORMAP_INFERNO)
    heat[~both] = 0
    write_image(Path(args.out) / "diff_heatmap.jpg", heat,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote      : {args.out}/stacked.jpg, diff_heatmap.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
