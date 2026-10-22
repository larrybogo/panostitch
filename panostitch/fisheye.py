from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def focal_pixels(size: Tuple[int, int], horizontal_fov_deg: float) -> float:
    """Return the equisolid focal length in pixels for a known horizontal FOV."""
    width, _ = size
    half_angle = math.radians(horizontal_fov_deg) * 0.5
    return (width * 0.5) / (2.0 * math.sin(half_angle * 0.5))


def lens_center(size: Tuple[int, int], shift_long_pct: float = 0.0,
               shift_short_pct: float = 0.0) -> Tuple[float, float]:
    """Return the principal point, applying PTGui-style long/short shifts."""
    width, height = size
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    if height >= width:
        cy += height * shift_long_pct / 100.0
        cx += width * shift_short_pct / 100.0
    else:
        cx += width * shift_long_pct / 100.0
        cy += height * shift_short_pct / 100.0
    return cx, cy


def _max_angle(fisheye_factor: float) -> float:
    # The PTGui profile uses -0.5, the equisolid-angle projection.  A
    # circular fisheye image reaches 90 degrees at the image-circle edge.
    if abs(fisheye_factor + 0.5) < 1e-6:
        return math.pi * 0.5
    # Keep the unsupported profiles conservative rather than silently treating
    # them as rectilinear cameras.
    return math.pi * 0.5


def pixels_to_rays(points: np.ndarray, size: Tuple[int, int], focal: float,
                   center: Tuple[float, float], fisheye_factor: float = -0.5
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Map source pixels to unit camera rays for an equisolid fisheye."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cx, cy = center
    x = pts[:, 0] - cx
    y = cy - pts[:, 1]
    rho = np.hypot(x, y)
    arg = np.clip(rho / (2.0 * focal), 0.0, 1.0)
    theta = 2.0 * np.arcsin(arg)
    valid = (rho > 1e-9) | np.isfinite(rho)
    valid &= theta <= _max_angle(fisheye_factor) + 1e-6
    sin_theta = np.sin(theta)
    nx = np.divide(x, rho, out=np.zeros_like(x), where=rho > 1e-9)
    ny = np.divide(y, rho, out=np.zeros_like(y), where=rho > 1e-9)
    rays = np.column_stack((nx * sin_theta, ny * sin_theta,
                            np.cos(theta)))
    rays[~valid] = 0.0
    return rays, valid


def rays_to_pixels(rays: np.ndarray, focal: float,
                   center: Tuple[float, float],
                   fisheye_factor: float = -0.5
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Project unit camera rays into an equisolid fisheye image."""
    vec = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    norm = np.linalg.norm(vec, axis=1)
    vec = vec / np.maximum(norm[:, None], 1e-12)
    theta = np.arccos(np.clip(vec[:, 2], -1.0, 1.0))
    valid = theta <= _max_angle(fisheye_factor) + 1e-6
    rho = 2.0 * focal * np.sin(theta * 0.5)
    xy = np.hypot(vec[:, 0], vec[:, 1])
    nx = np.divide(vec[:, 0], xy, out=np.zeros_like(xy), where=xy > 1e-9)
    ny = np.divide(vec[:, 1], xy, out=np.zeros_like(xy), where=xy > 1e-9)
    cx, cy = center
    points = np.column_stack((cx + nx * rho, cy - ny * rho))
    points[~valid] = -1e6
    return points, valid


def kabsch_rotation(source_rays: np.ndarray, target_rays: np.ndarray) -> np.ndarray:
    """Estimate R such that target ~= R @ source."""
    H = np.asarray(source_rays, dtype=np.float64).T @ np.asarray(
        target_rays, dtype=np.float64)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1.0
        R = Vt.T @ U.T
    return R


def angular_errors(rotation: np.ndarray, source_rays: np.ndarray,
                   target_rays: np.ndarray) -> np.ndarray:
    predicted = np.asarray(source_rays) @ np.asarray(rotation).T
    dots = np.sum(predicted * np.asarray(target_rays), axis=1)
    return np.arccos(np.clip(dots, -1.0, 1.0))


def ransac_rotation(source_rays: np.ndarray, target_rays: np.ndarray,
                    threshold_deg: float = 2.5, max_iters: int = 2500,
                    seed: int = 0) -> Tuple[np.ndarray | None, np.ndarray]:
    """Fit a pure-rotation model and return its inlier mask."""
    source = np.asarray(source_rays, dtype=np.float64)
    target = np.asarray(target_rays, dtype=np.float64)
    if len(source) < 3 or len(target) != len(source):
        return None, np.zeros(len(source), dtype=bool)
    rng = np.random.default_rng(seed)
    threshold = math.radians(threshold_deg)
    best_count = 0
    best_error = float("inf")
    best_mask = np.zeros(len(source), dtype=bool)
    for _ in range(max_iters):
        sample = rng.choice(len(source), 3, replace=False)
        rotation = kabsch_rotation(source[sample], target[sample])
        errors = angular_errors(rotation, source, target)
        mask = errors <= threshold
        count = int(mask.sum())
        error = float(errors[mask].sum()) if count else float("inf")
        if count > best_count or (count == best_count and error < best_error):
            best_count, best_error, best_mask = count, error, mask
    if best_count < 3:
        return None, best_mask
    rotation = kabsch_rotation(source[best_mask], target[best_mask])
    errors = angular_errors(rotation, source, target)
    refined = errors <= threshold
    if refined.sum() >= 3:
        rotation = kabsch_rotation(source[refined], target[refined])
    return rotation, refined
