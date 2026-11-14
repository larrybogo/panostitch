from __future__ import annotations

import dataclasses
import math
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

from .config import StitchConfig


@dataclasses.dataclass
class ImageFeatures:
    index: int
    size: tuple
    keypoints: np.ndarray
    descriptors: np.ndarray
    responses: np.ndarray
    reliability: np.ndarray | None = None


def _build_detector(cfg: StitchConfig):
    if cfg.detector == "sift":
        # Keep a larger candidate pool so the final selection can prefer
        # stable corners instead of accepting only the strongest leaf or
        # texture responses returned by SIFT.
        return cv2.SIFT_create(nfeatures=max(cfg.max_features * 2,
                                            cfg.max_features + 400))
    if cfg.detector == "orb":
        return cv2.ORB_create(nfeatures=cfg.max_features, fastThreshold=10)
    if cfg.detector == "akaze":
        return cv2.AKAZE_create()
    raise ValueError(f"unknown detector {cfg.detector!r}")


def descriptor_norm(cfg: StitchConfig) -> int:
    return cv2.NORM_L2 if cfg.detector == "sift" else cv2.NORM_HAMMING


def detect_features(
        images: List[np.ndarray], cfg: StitchConfig,
        progress: Callable[[int, int], None] | None = None,
        manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] | None = None,
        masks: Dict[int, "np.ndarray"] | None = None,
        ) -> List[ImageFeatures]:
    det = _build_detector(cfg)
    out: List[ImageFeatures] = []
    for idx, img in enumerate(images):
        h, w = img.shape[:2]

        scale = min(1.0, math.sqrt(cfg.work_megapix * 1e6 / (w * h)))
        work = img if scale >= 0.999 else cv2.resize(
            img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        kps, desc = det.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            kps, desc = [], None

        # SIFT/ORB keypoints are excellent for texture, but they can miss the
        # exact intersections the user naturally chooses: tile joins, window
        # corners, chair slats, and pot rims.  Add a compact second candidate
        # pool from a Harris-backed Shi--Tomasi detector, then let the same
        # descriptor and geometric-quality filters decide which candidates
        # survive.  This keeps the UI simple while making the automatic points
        # behave more like deliberate manual geometric points.
        corner_limit = max(400, min(cfg.max_features, 1200))
        corner_distance = max(5, int(round(min(gray.shape) * 0.012)))
        corner_points = cv2.goodFeaturesToTrack(
            gray, maxCorners=corner_limit, qualityLevel=0.01,
            minDistance=corner_distance, blockSize=7,
            useHarrisDetector=True, k=0.04)
        if corner_points is not None and len(corner_points):
            corner_kps = [cv2.KeyPoint(float(point[0, 0]),
                                       float(point[0, 1]), 9.0)
                          for point in corner_points]
            corner_kps, corner_desc = det.compute(gray, corner_kps)
            if corner_desc is not None and len(corner_kps):
                if desc is None:
                    kps, desc = corner_kps, corner_desc
                else:
                    kps = list(kps) + list(corner_kps)
                    desc = np.vstack([desc, corner_desc])

        if desc is None or len(kps) == 0:
            out.append(
                ImageFeatures(idx, (w, h), np.zeros((0, 2), np.float32),
                              np.zeros((0, 1), np.float32),
                              np.zeros(0, np.float32),
                              np.zeros(0, np.float32))
            )
            if progress:
                progress(idx + 1, len(images))
            continue
        work_pts = np.array([kp.pt for kp in kps], dtype=np.float32)
        pts = work_pts / scale
        sift_resp = np.array([kp.response for kp in kps], dtype=np.float32)

        # SIFT response alone tends to reward foliage and fine texture.  A
        # corner score gives repeatable geometric features—tile intersections,
        # frame corners, pot edges, and pillar details—a stronger voice in the
        # control-point pool while retaining SIFT's descriptor matching.
        corner = cv2.cornerMinEigenVal(gray, blockSize=3, ksize=3)
        # Harris-style structure scoring separates true corners (two strong
        # directions) from long edges.  This is a better fit for tile joins,
        # window corners, furniture edges, and pillar intersections than a
        # raw SIFT response alone.
        gray_float = gray.astype(np.float32) / 255.0
        gx = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), 1.2)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), 1.2)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), 1.2)
        trace = jxx + jyy
        harris = (jxx * jyy - jxy * jxy) / np.maximum(trace * trace, 1e-8)
        ys = np.clip(np.rint(work_pts[:, 1]).astype(int), 0, gray.shape[0] - 1)
        xs = np.clip(np.rint(work_pts[:, 0]).astype(int), 0, gray.shape[1] - 1)
        corner_resp = corner[ys, xs].astype(np.float32)
        harris_resp = harris[ys, xs].astype(np.float32)

        def robust_normalize(values: np.ndarray) -> np.ndarray:
            low, high = np.percentile(values, [10, 98])
            if high <= low + 1e-12:
                return np.ones_like(values, dtype=np.float32)
            return np.clip((values - low) / (high - low), 0.0, 1.0)

        geometry = (0.62 * robust_normalize(corner_resp)
                    + 0.38 * robust_normalize(harris_resp))

        # Strong green foliage and bright blue sky often produce attractive
        # descriptors but unstable control points.  This is intentionally a
        # soft penalty, not a hard mask: a useful branch or sky/roof boundary
        # can still survive when it is also a strong geometric corner.
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        vegetation = ((hue >= 25) & (hue <= 100) & (saturation >= 45)
                      & (value >= 35))
        sky = ((hue >= 85) & (hue <= 135) & (saturation >= 35)
               & (value >= 120))
        reliability = np.ones(gray.shape, dtype=np.float32)
        reliability[vegetation] *= 0.25
        reliability[sky] *= 0.45
        # Score the neighbourhood around a keypoint.  A descriptor centred on
        # a branch edge can have a non-green centre pixel, so a single-pixel
        # colour test is not enough to suppress unstable foliage texture.
        reliability = cv2.GaussianBlur(reliability, (0, 0), 3.0)

        quality = ((0.25 * robust_normalize(sift_resp)
                    + 0.75 * geometry) * reliability[ys, xs])
        point_reliability = reliability[ys, xs].astype(np.float32)

        # Manual points are useful examples of the kind of local structure the
        # user trusts.  Reward nearby candidates on subsequent align/merge
        # passes without replacing the explicit manual correspondence itself.
        anchors: List[Tuple[float, float]] = []
        for key, values in (manual_points or {}).items():
            try:
                a, b = int(key[0]), int(key[1])
            except (TypeError, ValueError, IndexError):
                continue
            if idx not in (a, b):
                continue
            for value_pair in values:
                try:
                    values_array = np.asarray(value_pair, dtype=np.float32).reshape(4)
                except (TypeError, ValueError):
                    continue
                anchors.append(tuple(values_array[:2] if idx == a else values_array[2:4]))
        if anchors:
            anchor_points = np.asarray(anchors, dtype=np.float32) * float(scale)
            distances = np.min(
                np.sqrt(((work_pts[:, None, :] - anchor_points[None, :, :]) ** 2).sum(axis=2)),
                axis=1,
            )
            quality += 0.22 * np.exp(-0.5 * (distances / 28.0) ** 2)

        if len(kps) > cfg.max_features:
            order = np.argsort(-quality)
            # Reserve space across the whole frame so one busy plant or
            # doorway cannot consume the control-point budget.
            grid_cols, grid_rows = 8, 8
            quota = max(1, int(np.ceil(cfg.max_features /
                                      (grid_cols * grid_rows))))
            counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)
            selected: list[int] = []
            for candidate in order:
                x, y = work_pts[candidate]
                col = min(grid_cols - 1,
                          max(0, int(x / max(gray.shape[1], 1) * grid_cols)))
                row = min(grid_rows - 1,
                          max(0, int(y / max(gray.shape[0], 1) * grid_rows)))
                if counts[row, col] >= quota:
                    continue
                counts[row, col] += 1
                selected.append(int(candidate))
                if len(selected) >= cfg.max_features:
                    break
            if len(selected) < cfg.max_features:
                selected_set = set(selected)
                selected.extend(int(candidate) for candidate in order
                                if int(candidate) not in selected_set)
                selected = selected[: cfg.max_features]
            keep = np.asarray(selected, dtype=int)
            pts, desc, quality = pts[keep], desc[keep], quality[keep]
            point_reliability = point_reliability[keep]
        else:
            quality = quality.astype(np.float32)
        features = ImageFeatures(idx, (w, h), pts, desc, quality,
                                 point_reliability)
        if masks and idx in masks:
            from .masks import drop_masked_keypoints
            features = drop_masked_keypoints(features, masks[idx])
        out.append(features)
        if progress:
            progress(idx + 1, len(images))
    return out
