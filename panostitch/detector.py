from __future__ import annotations

import dataclasses
import math
from typing import Callable, List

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


def _build_detector(cfg: StitchConfig):
    if cfg.detector == "sift":
        return cv2.SIFT_create(nfeatures=cfg.max_features)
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
            out.append(
                ImageFeatures(idx, (w, h), np.zeros((0, 2), np.float32),
                              np.zeros((0, 1), np.float32), np.zeros(0, np.float32))
            )
            if progress:
                progress(idx + 1, len(images))
            continue
        pts = np.array([kp.pt for kp in kps], dtype=np.float32) / scale
        resp = np.array([kp.response for kp in kps], dtype=np.float32)

        if len(kps) > cfg.max_features:
            keep = np.argsort(-resp)[: cfg.max_features]
            pts, desc, resp = pts[keep], desc[keep], resp[keep]
        out.append(ImageFeatures(idx, (w, h), pts, desc, resp))
        if progress:
            progress(idx + 1, len(images))
    return out
