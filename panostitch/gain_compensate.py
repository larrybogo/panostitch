from __future__ import annotations

from typing import Dict, List

import numpy as np

from .config import StitchConfig
from .project import WarpedImage


def _overlap_slices(wa: WarpedImage, wb: WarpedImage):
    ax, ay = wa.corner
    bx, by = wb.corner
    ah, aw = wa.mask.shape
    bh, bw = wb.mask.shape
    x0, x1 = max(ax, bx), min(ax + aw, bx + bw)
    y0, y1 = max(ay, by), min(ay + ah, by + bh)
    if x0 >= x1 or y0 >= y1:
        return None
    sa = (slice(y0 - ay, y1 - ay), slice(x0 - ax, x1 - ax))
    sb = (slice(y0 - by, y1 - by), slice(x0 - bx, x1 - bx))
    return sa, sb


def _pair_log_ratios(wa, wb, sa, sb, limit: int = 40000):
    """Median log-brightness ratio of one overlapping pair, per channel.

    A median over pixels is used rather than a mean of each overlap: a mean is
    dragged around by whatever happens to dominate the shared area -- a bright
    sky, a shadow, a moving leaf -- and that bias ends up in the gain.  The
    median of per-pixel ratios is what "how much brighter is this image" means.
    """
    both = (wa.mask[sa] > 0) & (wb.mask[sb] > 0)
    count = int(both.sum())
    if count < 50:
        return None
    a = wa.image[sa][both].reshape(-1, 3).astype(np.float32)
    b = wb.image[sb][both].reshape(-1, 3).astype(np.float32)
    if len(a) > limit:
        pick = np.linspace(0, len(a) - 1, limit).astype(np.int64)
        a, b = a[pick], b[pick]
    # Very dark pixels are noise and very bright ones are clipped; neither
    # carries a reliable exposure ratio.
    usable = (a > 8) & (b > 8) & (a < 250) & (b < 250)
    ratios = []
    for channel in range(3):
        mask = usable[:, channel]
        if int(mask.sum()) < 40:
            ratios.append(None)
            continue
        difference = np.log(a[mask, channel]) - np.log(b[mask, channel])
        ratios.append((float(np.median(difference)), int(mask.sum())))
    return ratios


def compute_gains(warped: List[WarpedImage],
                  cfg: StitchConfig) -> Dict[int, np.ndarray]:
    """Per-image, per-channel exposure gains fitted in the log domain.

    Each overlapping pair contributes one observation per channel: the median
    log ratio of the shared pixels.  The gains solve a small least-squares
    problem over those observations, which is the same estimate a photographer
    makes by eye -- how much brighter must this frame be to match its
    neighbours -- but taken across every overlap at once.
    """
    n = len(warped)

    def manual_ev(index: int) -> float:
        values = getattr(cfg, "image_exposure_ev", None) or {}
        return float(values.get(index, values.get(str(index), 0.0)) or 0.0)

    manual = {w.index: 2.0 ** manual_ev(w.index) for w in warped}
    gains = {w.index: np.ones(3) * manual[w.index] for w in warped}
    if not cfg.exposure_compensation:
        return gains

    inv_sg2 = 1.0 / (cfg.gain_sigma_g ** 2)
    A = np.zeros((3, n, n))
    b = np.zeros((3, n))
    found_overlap = False

    for i in range(n):
        for j in range(i + 1, n):
            slices = _overlap_slices(warped[i], warped[j])
            if slices is None:
                continue
            ratios = _pair_log_ratios(warped[i], warped[j], slices[0], slices[1])
            if ratios is None:
                continue
            for channel in range(3):
                observation = ratios[channel]
                if observation is None:
                    continue
                found_overlap = True
                difference, count = observation
                weight = float(count)
                A[channel, i, i] += weight
                A[channel, j, j] += weight
                A[channel, i, j] -= weight
                A[channel, j, i] -= weight
                # If image i is brighter than j, its gain must come down by
                # the same factor: the equation is g_i - g_j = -log ratio.
                b[channel, i] -= weight * difference
                b[channel, j] += weight * difference

    if not found_overlap:
        return gains

    # A weak prior keeps an image with little overlap from running away; it is
    # deliberately tiny next to a real overlap so it cannot flatten the result.
    for i in range(n):
        for channel in range(3):
            A[channel, i, i] += inv_sg2

    channels = range(3) if cfg.white_balance else (None,)
    for channel in channels:
        if channel is None:
            matrix = A.sum(axis=0)
            vector = b.sum(axis=0)
        else:
            matrix = A[channel]
            vector = b[channel]
        for i in range(n):
            if matrix[i, i] == 0.0:
                matrix[i, i], vector[i] = 1.0, 0.0
        log_gains = np.linalg.solve(matrix, vector)
        # Only ratios are constrained, so pin the overall exposure: the mean
        # log gain is zero, which leaves the panorama's brightness untouched.
        log_gains -= float(np.mean(log_gains))
        g = np.exp(np.clip(log_gains, np.log(0.2), np.log(5.0)))
        for i, w in enumerate(warped):
            value = float(g[i]) * manual[w.index]
            if channel is None:
                gains[w.index][:] = value
            else:
                gains[w.index][channel] = value
    return gains


def apply_gain(img: np.ndarray, gain: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32) * gain.reshape(1, 1, 3).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _pair_point_ratios(pair, images, masks, limit: int = 40000):
    """Median log-brightness ratio at the matched points of one pair.

    The overlap-pixel version above has to guess which parts of two frames
    show the same scene.  On a wall/floor/ceiling panorama the two frames in
    an overlap can be dominated by different objects, so the median ratio is
    the ratio of "whatever is most common in each frame" rather than of the
    same surface.  A matched pair of control points is the same surface by
    construction, so the exposure/colour solve uses those instead.  This is
    the control-point system a reference optimizer uses, applied to the
    automatic inliers we already have.
    """
    ai = np.asarray(pair.pts_i, dtype=np.float64)
    aj = np.asarray(pair.pts_j, dtype=np.float64)
    if ai.ndim != 2 or aj.ndim != 2 or len(ai) < 2 or len(aj) < 2:
        return None
    n = min(len(ai), len(aj))
    if n > limit:
        pick = np.linspace(0, n - 1, limit).astype(np.int64)
        ai, aj = ai[pick], aj[pick]
        n = limit
    xi = np.rint(ai[:n, 0]).astype(np.int64)
    yi = np.rint(ai[:n, 1]).astype(np.int64)
    xj = np.rint(aj[:n, 0]).astype(np.int64)
    yj = np.rint(aj[:n, 1]).astype(np.int64)
    hi, wi = images[pair.i].shape[:2]
    hj, wj = images[pair.j].shape[:2]
    ok = ((xi >= 0) & (xi < wi) & (yi >= 0) & (yi < hi)
          & (xj >= 0) & (xj < wj) & (yj >= 0) & (yj < hj))
    mi = (masks or {}).get(pair.i)
    mj = (masks or {}).get(pair.j)
    if mi is not None:
        mi = np.asarray(mi, dtype=bool)
        ok &= ~mi[yi, xi]
    if mj is not None:
        mj = np.asarray(mj, dtype=bool)
        ok &= ~mj[yj, xj]
    if int(ok.sum()) < 8:
        return None
    xi, yi, xj, yj = xi[ok], yi[ok], xj[ok], yj[ok]
    a = images[pair.i][yi, xi].reshape(-1, 3).astype(np.float32)
    b = images[pair.j][yj, xj].reshape(-1, 3).astype(np.float32)
    usable = (a > 8) & (b > 8) & (a < 250) & (b < 250)
    ratios = []
    for channel in range(3):
        mask = usable[:, channel]
        if int(mask.sum()) < 8:
            ratios.append(None)
            continue
        difference = np.log(a[mask, channel]) - np.log(b[mask, channel])
        ratios.append((float(np.median(difference)), int(mask.sum())))
    return ratios


def compute_gains_from_pairs(pairs, images, masks, cfg: StitchConfig) -> Dict[int, np.ndarray]:
    """Per-image, per-channel gains fitted on the matched control points.

    Same least-squares exposure solve as compute_gains, but every observation
    is a corresponding point (automatic inliers plus the user's manual
    points), so the content of each overlap cannot bias it.  The masks are
    respected: points inside a painted tripod/furniture area are skipped.
    """
    n = len(images)

    def manual_ev(index: int) -> float:
        values = getattr(cfg, "image_exposure_ev", None) or {}
        return float(values.get(index, values.get(str(index), 0.0)) or 0.0)

    manual = {index: 2.0 ** manual_ev(index) for index in range(n)}
    gains = {index: np.ones(3) * manual[index] for index in range(n)}
    if not cfg.exposure_compensation:
        return gains

    # The overlap solve has tens of thousands of pixels behind each equation;
    # the pair solve has tens of control points.  Keep the prior but make it
    # one tenth of its overlap weight, so it regularises rather than pins the
    # gains at 1 (image 1 was being held back at 1.1x when its own matches
    # said ~1.4x).
    inv_sg2 = 1.0 / (cfg.gain_sigma_g ** 2) / 10.0
    A = np.zeros((3, n, n))
    b = np.zeros((3, n))
    found_overlap = False
    for pair in pairs:
        ratios = _pair_point_ratios(pair, images, masks)
        if ratios is None:
            continue
        i, j = int(pair.i), int(pair.j)
        for channel in range(3):
            observation = ratios[channel]
            if observation is None:
                continue
            difference, count = observation
            if count < 8:
                continue
            found_overlap = True
            weight = float(count)
            A[channel, i, i] += weight
            A[channel, j, j] += weight
            A[channel, i, j] -= weight
            A[channel, j, i] -= weight
            b[channel, i] -= weight * difference
            b[channel, j] += weight * difference

    if not found_overlap:
        return gains

    for i in range(n):
        for channel in range(3):
            A[channel, i, i] += inv_sg2

    channels = range(3) if cfg.white_balance else (None,)
    for channel in channels:
        if channel is None:
            matrix = A.sum(axis=0)
            vector = b.sum(axis=0)
        else:
            matrix = A[channel]
            vector = b[channel]
        for i in range(n):
            if matrix[i, i] == 0.0:
                matrix[i, i], vector[i] = 1.0, 0.0
        log_gains = np.linalg.solve(matrix, vector)
        log_gains -= float(np.mean(log_gains))
        g = np.exp(np.clip(log_gains, np.log(0.2), np.log(5.0)))
        for i in range(n):
            value = float(g[i]) * manual[i]
            if channel is None:
                gains[i][:] = value
            else:
                gains[i][channel] = value
    return gains
