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


def compute_gains(warped: List[WarpedImage],
                  cfg: StitchConfig) -> Dict[int, np.ndarray]:
    n = len(warped)
    gains = {w.index: np.ones(3) for w in warped}
    if not cfg.exposure_compensation:
        return gains
    inv_sn2 = 1.0 / (cfg.gain_sigma_n ** 2)
    inv_sg2 = 1.0 / (cfg.gain_sigma_g ** 2)

    A = np.zeros((3, n, n))
    b = np.zeros((3, n))
    found_overlap = False

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sl = _overlap_slices(warped[i], warped[j])
            if sl is None:
                continue
            sa, sb = sl
            both = (warped[i].mask[sa] > 0) & (warped[j].mask[sb] > 0)
            N = int(both.sum())
            if N < 50:
                continue
            found_overlap = True
            mi = warped[i].image[sa][both].reshape(-1, 3).mean(axis=0)
            mj = warped[j].image[sb][both].reshape(-1, 3).mean(axis=0)
            for c in range(3):
                A[c, i, i] += N * (mi[c] * mi[c] * inv_sn2 + inv_sg2)
                A[c, i, j] -= N * mi[c] * mj[c] * inv_sn2
                b[c, i] += N * inv_sg2

    if not found_overlap:
        return gains
    channels = range(3) if cfg.white_balance else (None,)
    for c in channels:
        if c is None:
            # Exposure compensation remains enabled, but the same scalar is
            # applied to all channels so source colour balance is preserved.
            channel_matrix = A.sum(axis=0)
            channel_vector = b.sum(axis=0)
        else:
            channel_matrix = A[c]
            channel_vector = b[c]
        for i in range(n):
            if channel_matrix[i, i] == 0.0:
                channel_matrix[i, i], channel_vector[i] = 1.0, 1.0
        g = np.linalg.solve(channel_matrix, channel_vector)
        for i, w in enumerate(warped):
            value = float(np.clip(g[i], 0.2, 5.0))
            if c is None:
                gains[w.index][:] = value
            else:
                gains[w.index][c] = value
    return gains


def apply_gain(img: np.ndarray, gain: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32) * gain.reshape(1, 1, 3).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
