"""Flat patches cut out of an equirectangular panorama, and put back.

The 360 view shows the sphere through a pinhole projection: a point on the
screen is a ray, the ray gives a longitude and latitude, and that gives a pixel
in the equirectangular image.  A patch is the same idea in reverse — it is a
square photograph of one direction, undistorted because it is looked at
straight on, which is what makes a floor editable as a floor.

Coordinates follow the viewer exactly:

    direction = (cos(lat)·sin(lon), sin(lat), cos(lat)·cos(lon))
    u = (lon / 2π + 0.5) · width
    v = (0.5 - lat / π) · height

and the patch's own axes are a right vector (east at the centre) and an up
vector (north), so a patch taken over the nadir shows the floor the way a
camera pointing down would.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _direction(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    coslat = np.cos(lat)
    return np.stack([coslat * np.sin(lon), np.sin(lat), coslat * np.cos(lon)],
                    axis=-1)


def _basis(lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    centre = _direction(np.array(lat0), np.array(lon0))
    up = np.array([-np.sin(lat0) * np.sin(lon0),
                   np.cos(lat0),
                   -np.sin(lat0) * np.cos(lon0)])
    right = np.cross(up, centre)
    return centre, right / np.linalg.norm(right), up / np.linalg.norm(up)


def _sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear sample, wrapping in x (longitude) and clamping in y."""
    height, width = image.shape[:2]
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)[..., None]
    fy = (y - y0).astype(np.float32)[..., None]
    x0 %= width
    x1 = (x0 + 1) % width
    y0 = np.clip(y0, 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def extract(pano: np.ndarray, lat: float, lon: float, half_angle: float,
            size: int = 1600) -> np.ndarray:
    """Cut a square patch looking at ``(lat, lon)``, half-width ``half_angle``.

    ``half_angle`` is in radians: pi/3 gives a 120-degree view, which covers the
    tripod footprint and enough floor around it to blend against.
    """
    if not 0 < half_angle < np.pi / 2:
        raise ValueError("patch half angle must be between 0 and 90 degrees")
    size = max(64, min(int(size), 8192))
    centre, right, up = _basis(lat, lon)
    grid = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    scale = np.tan(half_angle)
    sx = grid * scale
    sy = -grid * scale
    gx, gy = np.meshgrid(sx, sy)
    rays = (centre[None, None, :]
            + right[None, None, :] * gx[..., None]
            + up[None, None, :] * gy[..., None])
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    lat_p = np.arcsin(np.clip(rays[..., 1], -1.0, 1.0))
    lon_p = np.arctan2(rays[..., 0], rays[..., 2])
    height, width = pano.shape[:2]
    x = ((lon_p / (2 * np.pi)) + 0.5) * width
    y = (0.5 - lat_p / np.pi) * height
    return _sample(pano.astype(np.float32), x, y).clip(0, 255).astype(np.uint8)


def footprint(pano: np.ndarray, lat: float, lon: float, half_angle: float,
              feather: float = 0.10) -> Tuple[int, int]:
    """Row range of the panorama the patch can touch, as ``(v0, v1)``."""
    height = pano.shape[0]
    if not 0 < half_angle < np.pi / 2:
        raise ValueError("patch half angle must be between 0 and 90 degrees")
    top = lat + half_angle
    bottom = lat - half_angle
    v0 = int(np.floor((0.5 - min(np.pi / 2, top) / np.pi) * height)) - 4
    v1 = int(np.ceil((0.5 - max(-np.pi / 2, bottom) / np.pi) * height)) + 4
    return max(0, v0), min(height, v1)


def apply(pano: np.ndarray, patch: np.ndarray, lat: float, lon: float,
          half_angle: float, feather: float = 0.12,
          rows_per_chunk: int = 256) -> np.ndarray:
    """Put ``patch`` back into the sphere, with a soft edge.

    The feather is measured in the patch's own square, so the join fades over
    the same distance everywhere and never shows as a square.
    """
    if not 0 < half_angle < np.pi / 2:
        raise ValueError("patch half angle must be between 0 and 90 degrees")
    pano = pano.copy()
    height, width = pano.shape[:2]
    patch = patch.astype(np.float32)
    centre, right, up = _basis(lat, lon)
    scale = float(np.tan(half_angle))
    soft = float(max(1e-3, min(0.49, feather)))
    v0, v1 = footprint(pano, lat, lon, half_angle)
    lons = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * 2 * np.pi
    sin_lon, cos_lon = np.sin(lons), np.cos(lons)

    for start in range(v0, v1, rows_per_chunk):
        stop = min(v1, start + rows_per_chunk)
        lats = (0.5 - (np.arange(start, stop, dtype=np.float32) + 0.5) / height) * np.pi
        clat = np.cos(lats)[:, None]
        rays = np.stack([
            clat * sin_lon[None, :],
            np.repeat(np.sin(lats)[:, None], width, axis=1),
            clat * cos_lon[None, :],
        ], axis=-1)
        x = rays @ right
        y = rays @ up
        z = rays @ centre
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(z > 1e-6, (x / z) / scale, np.inf)
            t = np.where(z > 1e-6, (y / z) / scale, np.inf)
        inside = (np.abs(s) <= 1.0) & (np.abs(t) <= 1.0)
        if not inside.any():
            continue
        edge = np.maximum(np.abs(s), np.abs(t))
        alpha = np.clip((1.0 - edge) / soft, 0.0, 1.0)
        alpha = (alpha * alpha * (3 - 2 * alpha)) * inside
        if not alpha.any():
            continue
        map_x = ((s + 1.0) * 0.5 * (patch.shape[1] - 1)).astype(np.float32)
        map_y = ((1.0 - t) * 0.5 * (patch.shape[0] - 1)).astype(np.float32)
        map_x[~inside] = 0.0
        map_y[~inside] = 0.0
        warped = cv2.remap(patch, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        a = alpha[..., None]
        pano[start:stop] = (pano[start:stop].astype(np.float32) * (1 - a)
                            + warped * a).clip(0, 255).astype(np.uint8)
    return pano
