"""Radial vignetting estimation and correction.

A circular fisheye loses brightness toward the edge of the lens circle.  A
single gain per image cannot repair that: two overlapping frames sample the
same scene at *different* radii, so the brightness mismatch varies across the
overlap and leaves a gradient no global multiplier can remove.

The model fits a radial curve plus one exposure per image from the overlaps.  This
module does the same.  For a correspondence seen at normalised radii r_i and
r_j in images i and j,

    log I_i - log I_j = (log g_i - log g_j)
                        + log V(r_i) - log V(r_j)

with  log V(r) = -(a2 r^2 + a4 r^4 + a6 r^6)  and V(0) = 1.  The unknowns (one
log gain per image plus three curve coefficients) are linear, so a single
least-squares fit over the dense overlaps recovers both.  The curve is applied
to each source image before warping, so seams, exposure solve and blending all
see corrected pixels.
"""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

from .config import StitchConfig
from .project import WarpedImage

# Guard rails: a real lens falls off by at most a couple of stops, and a bad
# fit must never be able to brighten a corner by an arbitrary factor.
_MAX_CORRECTION = 2.0
_MIN_CORRECTION = 0.5


def _overlap_slices(a: WarpedImage, b: WarpedImage):
    ax, ay = a.corner
    bx, by = b.corner
    ah, aw = a.mask.shape
    bh, bw = b.mask.shape
    x0, x1 = max(ax, bx), min(ax + aw, bx + bw)
    y0, y1 = max(ay, by), min(ay + ah, by + bh)
    if x0 >= x1 or y0 >= y1:
        return None
    return ((slice(y0 - ay, y1 - ay), slice(x0 - ax, x1 - ax)),
            (slice(y0 - by, y1 - by), slice(x0 - bx, x1 - bx)))


def estimate_vignetting(warps: List[WarpedImage],
                        radii: Dict[int, np.ndarray],
                        cfg: StitchConfig,
                        max_samples_per_pair: int = 24000) -> np.ndarray:
    """Return (a2, a4, a6) with V(r) = exp(-(a2 r^2 + a4 r^4 + a6 r^6))."""
    identities = np.zeros(3)
    if not cfg.vignetting_correction:
        return identities
    order = sorted(w.index for w in warps)
    slot = {index: position for position, index in enumerate(order)}
    n = len(order)
    if n < 2:
        return identities
    by_index = {w.index: w for w in warps}

    rows: List[np.ndarray] = []
    rhs: List[np.ndarray] = []
    for i_index in range(n):
        for j_index in range(i_index + 1, n):
            wi, wj = by_index[order[i_index]], by_index[order[j_index]]
            sl = _overlap_slices(wi, wj)
            if sl is None:
                continue
            sa, sb = sl
            both = (wi.mask[sa] > 0) & (wj.mask[sb] > 0)
            count = int(both.sum())
            if count < 200:
                continue
            step = max(1, count // max_samples_per_pair)
            ii = wi.image[sa][both].reshape(-1, 3)[::step].mean(axis=1)
            jj = wj.image[sb][both].reshape(-1, 3)[::step].mean(axis=1)
            ri = radii[wi.index][sa][both][::step]
            rj = radii[wj.index][sb][both][::step]
            keep = (ii > 8) & (jj > 8) & np.isfinite(ri) & np.isfinite(rj)
            if keep.sum() < 200:
                continue
            ii, jj, ri, rj = ii[keep], jj[keep], ri[keep], rj[keep]
            delta = np.log(ii) - np.log(jj)
            # Discard moving objects, specular hits and water/foliage flicker.
            keep = np.abs(delta) < np.log(2.0)
            if keep.sum() < 200:
                continue
            ii, jj, ri, rj, delta = ii[keep], jj[keep], ri[keep], rj[keep], delta[keep]

            block = np.zeros((len(delta), n + 2))
            block[:, slot[wi.index]] += 1.0
            block[:, slot[wj.index]] -= 1.0
            block[:, n - 1] = -(ri ** 2) + (rj ** 2)
            block[:, n] = -(ri ** 4) + (rj ** 4)
            block[:, n + 1] = -(ri ** 6) + (rj ** 6)
            rows.append(block)
            rhs.append(delta)

    if not rows:
        return identities
    A = np.vstack(rows)
    b = np.concatenate(rhs)
    solution, *_ = np.linalg.lstsq(A, b, rcond=None)
    coefficients = solution[n - 1:]
    if not np.all(np.isfinite(coefficients)):
        return identities
    # A fit that predicts more than the guard rail at the rim is not a lens
    # profile, it is a degeneracy; refuse it rather than bake it in.
    at_rim = float(np.exp(-(coefficients[0] + coefficients[1] + coefficients[2])))
    if not (_MIN_CORRECTION <= at_rim <= _MAX_CORRECTION):
        return identities
    return coefficients


def vignetting_gain(coefficients: np.ndarray, size, center,
                    radius_px: float) -> np.ndarray:
    """Return the multiplicative correction 1/V(r) for one image."""
    if not np.any(coefficients):
        return np.ones((1, 1), dtype=np.float32)
    height, width = size[1], size[0]
    xs = (np.arange(width, dtype=np.float32) - center[0]) / radius_px
    ys = (np.arange(height, dtype=np.float32) - center[1]) / radius_px
    r2 = xs[None, :] ** 2 + ys[:, None] ** 2
    # A 65k-entry table over r^2 keeps this a gather instead of 20 million
    # exp() calls per image; the correction is smooth so 1/65536 of the
    # radius range is far below 8-bit quantisation.
    samples = np.linspace(0.0, 1.0, 65536, dtype=np.float32)
    exponent = (coefficients[0] * samples + coefficients[1] * samples ** 2
                + coefficients[2] * samples ** 3)
    table = np.clip(np.exp(exponent), _MIN_CORRECTION, _MAX_CORRECTION)
    quantised = np.clip(r2 * 65535.0, 0, 65535).astype(np.uint16)
    return table[quantised]


def apply_vignetting(image: np.ndarray, coefficients: np.ndarray, size,
                     center, radius_px: float) -> np.ndarray:
    """Correct one source image and return it.

    The correction is a smooth polynomial of the radius, so it is evaluated on
    a quarter-resolution grid and upsampled, and applied with OpenCV's
    saturating multiply.  Done naively this cost 25-38 s per ten-frame
    alignment -- as much as feature matching, for a gain map that varies
    slowly across the frame.
    """
    height, width = image.shape[:2]
    stride = 4
    coarse_w = max(2, width // stride)
    coarse_h = max(2, height // stride)
    gain_small = vignetting_gain(coefficients, (coarse_w, coarse_h),
                                 (center[0] / stride, center[1] / stride),
                                 radius_px / stride)
    if gain_small.size == 1:
        return image
    gain = cv2.resize(gain_small, (width, height), interpolation=cv2.INTER_LINEAR)
    # The gain varies slowly, so 7-bit fixed point is far finer than the
    # correction needs, and an 8-bit map is a quarter of the memory of a
    # three-channel float one -- which was 240 MB per frame at 20 MP.
    quantised = np.clip(gain * 128.0 + 0.5, 0, 255).astype(np.uint8)
    merged = cv2.merge([quantised, quantised, quantised])
    del gain
    return cv2.multiply(image, merged, scale=1.0 / 128.0, dtype=cv2.CV_8U)


def estimate_vignetting_from_pairs(pairs, images, cameras, masks, cfg: StitchConfig,
                                   max_samples_per_pair: int = 24000) -> np.ndarray:
    """Fit the radial falloff from matched control points instead of overlaps.

    The overlap version has the same weakness as the overlap exposure solve:
    the two frames see different mixtures of the scene, so a radial fit can
    absorb the content.  Each matched point is the same surface at known
    radii in both frames, which is exactly the observation the model wants
    (log I_i - log I_j = gain_i - gain_j + log V(r_i) - log V(r_j)).
    """
    identities = np.zeros(3)
    if not cfg.vignetting_correction:
        return identities
    n = len(images)
    if n < 2:
        return identities

    rows = []
    rhs = []
    for pair in pairs:
        ai = np.asarray(pair.pts_i, dtype=np.float64)
        aj = np.asarray(pair.pts_j, dtype=np.float64)
        if ai.ndim != 2 or aj.ndim != 2 or len(ai) < 2 or len(aj) < 2:
            continue
        count = min(len(ai), len(aj))
        if count > max_samples_per_pair:
            step = max(1, count // max_samples_per_pair)
            ai, aj = ai[::step], aj[::step]
            count = len(ai)
        xi = np.rint(ai[:count, 0]).astype(np.int64)
        yi = np.rint(ai[:count, 1]).astype(np.int64)
        xj = np.rint(aj[:count, 0]).astype(np.int64)
        yj = np.rint(aj[:count, 1]).astype(np.int64)
        hi, wi = images[pair.i].shape[:2]
        hj, wj = images[pair.j].shape[:2]
        ok = ((xi >= 0) & (xi < wi) & (yi >= 0) & (yi < hi)
              & (xj >= 0) & (xj < wj) & (yj >= 0) & (yj < hj))
        mi = (masks or {}).get(pair.i)
        mj = (masks or {}).get(pair.j)
        if mi is not None:
            ok &= ~np.asarray(mi, dtype=bool)[yi, xi]
        if mj is not None:
            ok &= ~np.asarray(mj, dtype=bool)[yj, xj]
        if int(ok.sum()) < 20:
            continue
        xi, yi, xj, yj = xi[ok], yi[ok], xj[ok], yj[ok]
        ci = cameras[pair.i]
        cj = cameras[pair.j]
        ri = np.hypot(xi - ci.center[0], yi - ci.center[1]) / ci.fisheye_crop_radius
        rj = np.hypot(xj - cj.center[0], yj - cj.center[1]) / cj.fisheye_crop_radius
        ii = images[pair.i][yi, xi].reshape(-1, 3).astype(np.float32).mean(axis=1)
        jj = images[pair.j][yj, xj].reshape(-1, 3).astype(np.float32).mean(axis=1)
        keep = (ii > 8) & (jj > 8) & np.isfinite(ri) & np.isfinite(rj)
        if int(keep.sum()) < 20:
            continue
        ii, jj, ri, rj = ii[keep], jj[keep], ri[keep], rj[keep]
        delta = np.log(ii) - np.log(jj)
        keep = np.abs(delta) < np.log(2.0)
        if int(keep.sum()) < 20:
            continue
        ii, jj, ri, rj, delta = ii[keep], jj[keep], ri[keep], rj[keep], delta[keep]
        block = np.zeros((len(delta), n + 2))
        block[:, int(pair.i)] += 1.0
        block[:, int(pair.j)] -= 1.0
        block[:, n - 1] = -(ri ** 2) + (rj ** 2)
        block[:, n] = -(ri ** 4) + (rj ** 4)
        block[:, n + 1] = -(ri ** 6) + (rj ** 6)
        rows.append(block)
        rhs.append(delta)

    if not rows:
        return identities
    A = np.vstack(rows)
    b = np.concatenate(rhs)
    solution, *_ = np.linalg.lstsq(A, b, rcond=None)
    coefficients = solution[n - 1:]
    if not np.all(np.isfinite(coefficients)):
        return identities
    at_rim = float(np.exp(-(coefficients[0] + coefficients[1] + coefficients[2])))
    if not (_MIN_CORRECTION <= at_rim <= _MAX_CORRECTION):
        return identities
    return coefficients
