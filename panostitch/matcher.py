from __future__ import annotations

import dataclasses
import itertools
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import StitchConfig
from .detector import ImageFeatures, descriptor_norm
from .fisheye import (focal_pixels, lens_center, pixels_to_rays,
                      ransac_rotation)


@dataclasses.dataclass
class PairMatch:
    i: int
    j: int
    H: np.ndarray
    pts_i: np.ndarray
    pts_j: np.ndarray
    num_raw: int
    confidence: float
    # For a fisheye lens this maps rays in image j to rays in image i.  H is
    # retained for the pinhole path and for diagnostic overlays.
    R: Optional[np.ndarray] = None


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
               cfg: StitchConfig,
               manual_points: Optional[List[Tuple[float, float, float, float]]] = None
               ) -> Optional[PairMatch]:
    ii, jj = _filtered_matches(fi, fj, cfg)
    manual = manual_points or []
    num_raw = len(ii) + len(manual)
    required = (max(4, min(max(cfg.min_inliers, 4), len(manual)))
                if manual else max(cfg.min_inliers, 4))
    if num_raw < required:
        return None

    src = fj.keypoints[jj].astype(np.float64)
    dst = fi.keypoints[ii].astype(np.float64)
    if manual:
        manual_arr = np.asarray(manual, dtype=np.float64).reshape(-1, 4)
        dst = np.vstack([dst, manual_arr[:, 0:2]])
        src = np.vstack([src, manual_arr[:, 2:4]])

    if cfg.lens_model == "circular_fisheye":
        focal_i = focal_pixels(fi.size, cfg.fisheye_horizontal_fov_deg)
        focal_j = focal_pixels(fj.size, cfg.fisheye_horizontal_fov_deg)
        center_i = lens_center(fi.size, cfg.lens_shift_long_pct,
                                cfg.lens_shift_short_pct)
        center_j = lens_center(fj.size, cfg.lens_shift_long_pct,
                                cfg.lens_shift_short_pct)
        dst_rays, dst_valid = pixels_to_rays(
            dst, fi.size, focal_i, center_i, cfg.fisheye_factor)
        src_rays, src_valid = pixels_to_rays(
            src, fj.size, focal_j, center_j, cfg.fisheye_factor)
        valid = dst_valid & src_valid
        if int(valid.sum()) < 4:
            return None
        R, rotation_mask = ransac_rotation(
            src_rays[valid], dst_rays[valid],
            threshold_deg=cfg.fisheye_ransac_threshold_deg,
            seed=cfg.seed + fi.index * 1009 + fj.index,
        )
        if R is None:
            return None
        mask = np.zeros(len(src), dtype=bool)
        mask[np.flatnonzero(valid)] = rotation_mask
        # Keep a homography only as a visualization aid.  It is not used to
        # initialize or warp circular-fisheye cameras.
        if int(mask.sum()) >= 4:
            H, _ = cv2.findHomography(
                src[mask], dst[mask], cv2.RANSAC, cfg.ransac_thresh_px,
                maxIters=2000, confidence=0.999,
            )
        else:
            H = None
    else:
        R = None
        H, mask = cv2.findHomography(
            src, dst, cv2.RANSAC, cfg.ransac_thresh_px,
            maxIters=2000, confidence=0.999,
        )
    if H is None or mask is None:
        if cfg.lens_model != "circular_fisheye":
            return None
        # A fisheye rotation can be valid even when a single planar
        # homography cannot describe the whole wide-angle overlap.
        if R is None:
            return None
        inl = rotation_mask
    else:
        inl = mask.ravel().astype(bool)
    n_in = int(inl.sum())
    conf = n_in / (8.0 + 0.3 * num_raw)
    manual_override = bool(manual) and n_in >= cfg.manual_min_inliers
    if (n_in < cfg.min_inliers or conf < cfg.min_confidence) and not manual_override:
        return None

    if H is not None and abs(np.linalg.det(H)) < 1e-8:
        return None

    return PairMatch(
        i=fi.index, j=fj.index, H=H,
        pts_i=dst[inl].astype(np.float32),
        pts_j=src[inl].astype(np.float32),
        num_raw=num_raw, confidence=conf, R=R,
    )


def match_all_pairs(
        features: List[ImageFeatures], cfg: StitchConfig,
        manual_points: Optional[Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]] = None,
        progress: Callable[[int, int], None] | None = None,
        ) -> List[PairMatch]:
    out: List[PairMatch] = []
    combinations = list(itertools.combinations(range(len(features)), 2))
    for pair_number, (a, b) in enumerate(combinations, 1):
        points = (manual_points or {}).get((a, b), [])
        pm = match_pair(features[a], features[b], cfg, points)
        if (pm is None and cfg.lens_model == "circular_fisheye"
                and a == 0 and b == len(features) - 1):
            # The first/last views overlap across the equirectangular seam.
            # Give that one ring-closing edge a wider descriptor gate and a
            # lower floor; the ray RANSAC still rejects geometrically false
            # matches before the edge can enter the graph.
            relaxed = dataclasses.replace(
                cfg, ratio=max(cfg.ratio, 0.85), mutual_check=False,
                min_inliers=min(cfg.min_inliers, 8),
                fisheye_ransac_threshold_deg=max(
                    cfg.fisheye_ransac_threshold_deg, 8.0),
            )
            pm = match_pair(features[a], features[b], relaxed, points)
        if pm is not None:
            out.append(pm)
        if progress:
            progress(pair_number, len(combinations))
    return out
