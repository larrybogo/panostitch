"""Measure geometric agreement between two panoramas, ignoring tone.

Photometric metrics are useless against a watermarked reference render, so this
compares *structure*: the reference is resampled onto our equirectangular
grid, a global yaw offset is removed, then each tile is phase-correlated to
recover its local shift.  A correct stitch agrees everywhere; a misplaced
image shows up as an outlying tile.

    python tools/geometric_agreement.py ours.jpg reference.jpg
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.compare_reference import crop_offsets, equirect_crop_to_equirect
from panostitch.image_io import imread


def shifts(a: np.ndarray, b: np.ndarray, tiles=(8, 4), *, positions=None) -> np.ndarray:
    """Phase-correlate matching tiles and return (dx, dy, weight) rows."""
    h, w = a.shape
    tw, th = w // tiles[0], h // tiles[1]
    rows = []
    window = cv2.createHanningWindow((tw, th), cv2.CV_32F)
    for ty in range(tiles[1]):
        for tx in range(tiles[0]):
            pa = a[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw]
            pb = b[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw]
            if pa.std() < 8 or pb.std() < 8:
                continue
            (dx, dy), response = cv2.phaseCorrelate(
                pa.astype(np.float32), pb.astype(np.float32), window)
            rows.append((dx, dy, response))
            if positions is not None:
                positions.append((tx, ty))
    return np.asarray(rows) if rows else np.zeros((0, 3))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("reference")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--native-width", type=float, default=0.0,
                    help="width the residuals should be scaled to")
    args = ap.parse_args(argv)

    ours = imread(args.ours)
    ref = imread(args.reference)
    if ours is None or ref is None:
        raise SystemExit("could not read an image")

    w = args.width
    h = w // 2
    ours_small = cv2.resize(ours, (w, h), interpolation=cv2.INTER_AREA)
    gray_ours = cv2.cvtColor(ours_small, cv2.COLOR_BGR2GRAY)

    best = None
    for frac, y0 in crop_offsets(ref):
        candidate = equirect_crop_to_equirect(ref, y0, w, h)
        gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mask = (gray_ours > 4) & (gray > 4)
        if mask.sum() < 0.2 * w * h:
            continue
        a = (gray_ours - gray_ours.mean())[mask]
        b = (gray - gray.mean())[mask]
        score = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if best is None or score > best[0]:
            best = (score, frac, candidate, gray)
    if best is None:
        raise SystemExit("no usable overlap")
    score, frac, candidate, gray_ref = best
    print(f"reference crop: y0={frac:.2f} of the free vertical range, corr={score:.3f}")

    # global yaw: circular correlation of the vertical structure
    col_a = gray_ours.mean(axis=0) - gray_ours.mean()
    col_b = gray_ref.mean(axis=0) - gray_ref.mean()
    shift = int(np.argmax(np.fft.ifft(np.fft.fft(col_a) * np.conj(np.fft.fft(col_b))).real))
    if shift > w // 2:
        shift -= w
    rolled = np.roll(candidate, shift, axis=1)
    print(f"global yaw offset: {shift} px at {w}px "
          f"({360.0 * shift / w:.2f} deg)")

    positions = []
    rows = shifts(cv2.cvtColor(rolled, cv2.COLOR_BGR2GRAY),
                  gray_ours, tiles=(8, 4), positions=positions)
    if not len(rows):
        raise SystemExit("no correlatable tiles")
    dx, dy = rows[:, 0], rows[:, 1]
    weight = rows[:, 2]
    good = weight >= np.percentile(weight, 40)
    residual = np.hypot(dx - np.median(dx[good]), dy - np.median(dy[good]))
    scale = (args.native_width / w) if args.native_width else 1.0
    print(f"tiles: {len(rows)} ({good.sum()} strong)")
    print(f"local disagreement: median {np.median(residual):.2f} px, "
          f"p90 {np.percentile(residual, 90):.2f} px at {w}px width")
    if scale != 1.0:
        print(f"                    {np.median(residual) * scale:.1f} px, "
              f"{np.percentile(residual, 90) * scale:.1f} px at "
              f"{int(args.native_width)}px width")
    for i, (tx, ty) in enumerate(positions):
        print(f"  tile {tx},{ty}: dx={dx[i]:+6.2f} dy={dy[i]:+6.2f} "
              f"resp={weight[i]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
