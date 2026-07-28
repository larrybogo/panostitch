from __future__ import annotations

import dataclasses
import itertools
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import StitchConfig
from .detector import ImageFeatures, descriptor_norm


@dataclasses.dataclass
class PairMatch:
    i: int
    j: int
    H: np.ndarray
    pts_i: np.ndarray
    pts_j: np.ndarray
    num_raw: int
    confidence: float


def _filtered_matches(fi: ImageFeatures, fj: ImageFeatures,
                      cfg: StitchConfig) -> Tuple[np.ndarray, np.ndarray]:
    if len(fi.keypoints) < 4 or len(fj.keypoints) < 4:
        return np.zeros(0, int), np.zeros(0, int)
    bf = cv2.BFMatcher(descriptor_norm(cfg))

    fwd = {}
    for m, n in bf.knnMatch(fi.descriptors, fj.descriptors, k=2):
        if m.distance < cfg.ratio * n.distance:
            fwd[m.queryIdx] = m.trainIdx

    if not cfg.mutual_check:
        idx = np.array(list(fwd.items()), int)
        if not len(idx):
            return np.zeros(0, int), np.zeros(0, int)
        return idx[:, 0], idx[:, 1]

    bwd = {}
    for m, n in bf.knnMatch(fj.descriptors, fi.descriptors, k=2):
        if m.distance < cfg.ratio * n.distance:
            bwd[m.queryIdx] = m.trainIdx
    pairs = [(qi, ti) for qi, ti in fwd.items() if bwd.get(ti) == qi]
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int)
    idx = np.array(pairs, int)
    return idx[:, 0], idx[:, 1]


def match_pair(fi: ImageFeatures, fj: ImageFeatures,
               cfg: StitchConfig) -> Optional[PairMatch]:
    ii, jj = _filtered_matches(fi, fj, cfg)
    num_raw = len(ii)
    if num_raw < max(cfg.min_inliers, 4):
        return None

    src = fj.keypoints[jj].astype(np.float64)
    dst = fi.keypoints[ii].astype(np.float64)

    H, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, cfg.ransac_thresh_px,
        maxIters=2000, confidence=0.999,
    )
    if H is None or mask is None:
        return None
    inl = mask.ravel().astype(bool)
    n_in = int(inl.sum())
    conf = n_in / (8.0 + 0.3 * num_raw)
    if n_in < cfg.min_inliers or conf < cfg.min_confidence:
        return None

    if abs(np.linalg.det(H)) < 1e-8:
        return None

    return PairMatch(
        i=fi.index, j=fj.index, H=H,
        pts_i=dst[inl].astype(np.float32),
        pts_j=src[inl].astype(np.float32),
        num_raw=num_raw, confidence=conf,
    )


def match_all_pairs(features: List[ImageFeatures],
                    cfg: StitchConfig) -> List[PairMatch]:
    out: List[PairMatch] = []
    for a, b in itertools.combinations(range(len(features)), 2):
        pm = match_pair(features[a], features[b], cfg)
        if pm is not None:
            out.append(pm)
    return out
