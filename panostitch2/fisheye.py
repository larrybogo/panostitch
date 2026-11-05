from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def crop_radius(size: Tuple[int, int], crop_diameter_px: float | None = None,
                reference_height_px: float | None = None) -> float:
    """Return the normalized circular-fisheye radius in pixels.

    The calibration defines radius 1 as half the shorter source-image side.  Treating
    the whole portrait rectangle as valid was the reason our earlier polar
    holes were too small.
    """
    if crop_diameter_px is None:
        return 0.5 * float(min(size))
    # The calibration states the circle diameter against the long side of the
    # sensor.  Scaling by height alone breaks the moment a frame is shot in
    # the other orientation (the handheld floor patch is landscape while the
    # panohead frames are portrait), which shrinks the assumed circle by 1.8x
    # and throws every ray off.
    scale = 1.0
    if reference_height_px and reference_height_px > 0.0:
        scale = float(max(size)) / float(reference_height_px)
    return 0.5 * float(crop_diameter_px) * scale


def _projection_radius(theta: np.ndarray | float, focal: float,
                       fisheye_factor: float) -> np.ndarray | float:
    """Return the ideal fisheye radius for a ray angle."""
    k = float(fisheye_factor)
    if abs(k) < 1e-9:
        return focal * theta
    if k > 0.0:
        return (focal / k) * np.tan(k * theta)
    return (focal / k) * np.sin(k * theta)


def _projection_angle(radius: np.ndarray, focal: float,
                      fisheye_factor: float) -> np.ndarray:
    """Invert the calibrated fisheye-factor projection."""
    k = float(fisheye_factor)
    if abs(k) < 1e-9:
        return radius / focal
    if k > 0.0:
        return np.arctan(k * radius / focal) / k
    return np.arcsin(np.clip(k * radius / focal, -1.0, 1.0)) / k


def focal_pixels(size: Tuple[int, int], horizontal_fov_deg: float,
                 fisheye_factor: float = -0.5,
                 crop_radius_px: float | None = None) -> float:
    """Return focal length in pixels using the circular crop geometry."""
    edge_angle = math.radians(horizontal_fov_deg) * 0.5
    ideal_edge_radius = float(_projection_radius(
        edge_angle, 1.0, fisheye_factor))
    if not math.isfinite(ideal_edge_radius) or ideal_edge_radius <= 0.0:
        raise ValueError("invalid fisheye field of view")
    radius = crop_radius(size) if crop_radius_px is None else crop_radius_px
    return radius / ideal_edge_radius


def lens_center(size: Tuple[int, int], shift_long_pct: float = 0.0,
               shift_short_pct: float = 0.0) -> Tuple[float, float]:
    """Return the principal point, applying long/short shifts.

    The calibration reports lens shift in its optical-coordinate convention. Image
    pixels use a downward-positive Y axis, so the reported shift is
    subtracted when converted to a pixel principal point.
    """
    width, height = size
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    if height >= width:
        cy -= height * shift_long_pct / 100.0
        cx -= width * shift_short_pct / 100.0
    else:
        cx -= width * shift_long_pct / 100.0
        cy -= height * shift_short_pct / 100.0
    return cx, cy


def _distorted_radius(ideal_radius: np.ndarray, radius: float,
                      distortion: Tuple[float, float, float]) -> np.ndarray:
    """Map ideal radius to source radius with the calibrated a/b/c model."""
    a, b, c = (float(value) for value in distortion)
    normalized = ideal_radius / max(radius, 1e-12)
    # The calibration uses d=1-a-b-c and maps destination (ideal) radius to
    # source (observed) radius: (a*x^3 + b*x^2 + c*x + d) * x.
    d = 1.0 - a - b - c
    factor = d + c * normalized + b * normalized ** 2 + a * normalized ** 3
    return ideal_radius * factor


def _ideal_radius_from_source(source_radius: np.ndarray, radius: float,
                              distortion: Tuple[float, float, float]
                              ) -> np.ndarray:
    """Invert the calibrated a/b/c map for source pixels."""
    observed = np.asarray(source_radius, dtype=np.float64)
    a, b, c = (float(value) for value in distortion)
    d = 1.0 - a - b - c
    ideal = observed.copy()
    # The supplied calibration is a small, monotonic correction.  Newton's
    # method is accurate to much better than a pixel and avoids a per-pixel
    # lookup table at both the matcher and renderer stages.
    normalized = ideal / max(radius, 1e-12)
    for _ in range(8):
        factor = d + c * normalized + b * normalized ** 2 + a * normalized ** 3
        value = ideal * factor - observed
        derivative = d + 2.0 * c * normalized + 3.0 * b * normalized ** 2 + 4.0 * a * normalized ** 3
        ideal -= np.divide(value, derivative, out=np.zeros_like(value),
                           where=np.abs(derivative) > 1e-12)
        ideal = np.clip(ideal, 0.0, radius)
        normalized = ideal / max(radius, 1e-12)
    return ideal


def pixels_to_rays(points: np.ndarray, size: Tuple[int, int], focal: float,
                   center: Tuple[float, float], fisheye_factor: float = -0.5,
                   distortion: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                   crop_radius_px: float | None = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Map valid circular-fisheye source pixels to unit camera rays."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cx, cy = center
    x = pts[:, 0] - cx
    y = cy - pts[:, 1]
    rho = np.hypot(x, y)
    radius = crop_radius(size) if crop_radius_px is None else crop_radius_px
    image_center = ((size[0] - 1) * 0.5, (size[1] - 1) * 0.5)
    crop_rho = np.hypot(pts[:, 0] - image_center[0],
                        pts[:, 1] - image_center[1])
    valid = np.isfinite(rho) & (crop_rho <= radius + 1e-6)
    ideal_radius = _ideal_radius_from_source(
        np.minimum(rho, radius), radius, distortion)
    theta = _projection_angle(ideal_radius, focal, fisheye_factor)
    valid &= np.isfinite(theta) & (theta >= -1e-9)
    sin_theta = np.sin(theta)
    nx = np.divide(x, rho, out=np.zeros_like(x), where=rho > 1e-9)
    ny = np.divide(y, rho, out=np.zeros_like(y), where=rho > 1e-9)
    rays = np.column_stack((nx * sin_theta, ny * sin_theta,
                            np.cos(theta)))
    rays[~valid] = 0.0
    return rays, valid


def rays_to_pixels(rays: np.ndarray, focal: float,
                   center: Tuple[float, float],
                   fisheye_factor: float = -0.5,
                   size: Tuple[int, int] | None = None,
                   distortion: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                   crop_radius_px: float | None = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Project unit camera rays into a circular-fisheye image."""
    vec = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    norm = np.linalg.norm(vec, axis=1)
    vec = vec / np.maximum(norm[:, None], 1e-12)
    theta = np.arccos(np.clip(vec[:, 2], -1.0, 1.0))
    ideal_radius = np.asarray(_projection_radius(
        theta, focal, fisheye_factor), dtype=np.float64)
    if size is None:
        radius = float(np.max(ideal_radius))
    else:
        radius = (crop_radius(size) if crop_radius_px is None
                  else crop_radius_px)
    rho = _distorted_radius(ideal_radius, radius, distortion)
    xy = np.hypot(vec[:, 0], vec[:, 1])
    nx = np.divide(vec[:, 0], xy, out=np.zeros_like(xy), where=xy > 1e-9)
    ny = np.divide(vec[:, 1], xy, out=np.zeros_like(xy), where=xy > 1e-9)
    cx, cy = center
    points = np.column_stack((cx + nx * rho, cy - ny * rho))
    if size is None:
        crop_valid = np.ones(len(points), dtype=bool)
    else:
        image_center = ((size[0] - 1) * 0.5, (size[1] - 1) * 0.5)
        crop_rho = np.hypot(points[:, 0] - image_center[0],
                            points[:, 1] - image_center[1])
        crop_valid = crop_rho <= radius + 1e-6
    valid = np.isfinite(rho) & crop_valid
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
