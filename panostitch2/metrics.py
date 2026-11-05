from __future__ import annotations

from typing import List

import cv2
import numpy as np


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / (
        (mu_a ** 2 + mu_b ** 2 + C1) * (var_a + var_b + C2)
    )
    if mask is not None:
        m = mask > 0
        return float(s[m].mean()) if m.any() else float("nan")
    return float(s.mean())


def seam_visibility(pano: np.ndarray, label: np.ndarray) -> float:
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float64)
    diffs: List[np.ndarray] = []
    for (pa, qa) in (
        ((slice(None), slice(0, -1)), (slice(None), slice(1, None))),
        ((slice(0, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        lp, lq = label[pa], label[qa]
        cross = (lp >= 0) & (lq >= 0) & (lp != lq)
        if cross.any():
            diffs.append(np.abs(gray[pa][cross] - gray[qa][cross]))
    if not diffs:
        return float("nan")
    return float(np.concatenate(diffs).mean())


def image_gradient_level(pano: np.ndarray, label: np.ndarray) -> float:
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float64)
    diffs: List[np.ndarray] = []
    for (pa, qa) in (
        ((slice(None), slice(0, -1)), (slice(None), slice(1, None))),
        ((slice(0, -1), slice(None)), (slice(1, None), slice(None))),
    ):
        lp, lq = label[pa], label[qa]
        same = (lp >= 0) & (lp == lq)
        if same.any():
            diffs.append(np.abs(gray[pa][same] - gray[qa][same]))
    if not diffs:
        return float("nan")
    return float(np.concatenate(diffs).mean())
