from __future__ import annotations

import dataclasses
from typing import Tuple

import cv2
import numpy as np

from .camera import Camera
from .fisheye import pixels_to_rays, rays_to_pixels


@dataclasses.dataclass
class WarpedImage:
    index: int
    corner: Tuple[int, int]
    image: np.ndarray
    mask: np.ndarray


def _rays_from_uv(us: np.ndarray, vs: np.ndarray, scale: float,
                  surface: str) -> np.ndarray:
    t = us / scale
    if surface == "spherical":
        # Image rows increase downward, while the camera/world y axis points
        # upward.  Keep the equirectangular raster convention consistent with
        # the fisheye pixel-to-ray conversion.
        p = -vs / scale
        cp = np.cos(p)
        return np.stack([np.sin(t) * cp, np.sin(p), np.cos(t) * cp], axis=-1)
    if surface == "cylindrical":
        h = vs / scale
        return np.stack([np.sin(t), h, np.cos(t)], axis=-1)
    raise ValueError(surface)


def uv_from_rays(d: np.ndarray, scale: float, surface: str,
                  theta_center: float) -> Tuple[np.ndarray, np.ndarray]:
    theta = np.arctan2(d[:, 0], d[:, 2])

    theta = theta_center + np.arctan2(np.sin(theta - theta_center),
                                      np.cos(theta - theta_center))
    r_xz = np.hypot(d[:, 0], d[:, 2])
    if surface == "spherical":
        v = -np.arctan2(d[:, 1], r_xz) * scale
    else:
        v = -d[:, 1] / np.maximum(r_xz, 1e-12) * scale
    return theta * scale, v


def camera_longitude(cam: Camera) -> float:
    z = cam.R[:, 2]
    return float(np.arctan2(z[0], z[2]))


def unwrap_longitudes(cameras, tree_edges, reference) -> dict:
    theta = {reference: camera_longitude(cameras[reference])}
    for parent, child in tree_edges:
        raw = camera_longitude(cameras[child])
        d = raw - theta[parent]
        theta[child] = theta[parent] + float(np.arctan2(np.sin(d), np.cos(d)))
    return theta


def _roi(cam: Camera, scale: float, surface: str,
         theta_c: float) -> Tuple[int, int, int, int]:
    if cam.projection == "circular_fisheye":
        w, h = cam.size
        count = 256
        edge = np.linspace(0.0, 1.0, count)
        border = np.vstack([
            np.column_stack([edge * (w - 1), np.zeros(count)]),
            np.column_stack([edge * (w - 1), np.full(count, h - 1)]),
            np.column_stack([np.zeros(count), edge * (h - 1)]),
            np.column_stack([np.full(count, w - 1), edge * (h - 1)]),
        ])
        rays, valid = pixels_to_rays(
            border, cam.size, cam.focal, cam.center, cam.fisheye_factor)
        if not valid.any():
            return 0, 0, 1, 1
        world = rays[valid] @ cam.R.T
        u, v = uv_from_rays(world, scale, surface, theta_c)
        return (int(np.floor(u.min())), int(np.floor(v.min())),
                int(np.ceil(u.max())) + 1, int(np.ceil(v.max())) + 1)
    w, h = cam.size
    step = max(1, min(w, h) // 40)
    xs = np.arange(0, w, step, dtype=np.float64)
    ys = np.arange(0, h, step, dtype=np.float64)
    xs = np.append(xs, w - 1.0)
    ys = np.append(ys, h - 1.0)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], axis=1)
    d = (cam.R @ np.linalg.inv(cam.K) @ pts.T).T
    u, v = uv_from_rays(d, scale, surface, theta_c)
    if surface == "cylindrical":
        v = np.clip(v, -3.0 * scale, 3.0 * scale)
    x0, x1 = int(np.floor(u.min())), int(np.ceil(u.max())) + 1
    y0, y1 = int(np.floor(v.min())), int(np.ceil(v.max())) + 1
    return x0, y0, x1, y1


def warp_image(img: np.ndarray, cam: Camera, scale: float,
               surface: str, theta_center: float | None = None) -> WarpedImage:
    if theta_center is None:
        theta_center = camera_longitude(cam)
    x0, y0, x1, y1 = _roi(cam, scale, surface, theta_center)
    us, vs = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64),
        np.arange(y0, y1, dtype=np.float64),
    )
    d = _rays_from_uv(us, vs, scale, surface)

    if cam.projection == "circular_fisheye":
        camera_rays = np.einsum("ab,ijb->ija", cam.R.T, d)
        points, valid_model = rays_to_pixels(
            camera_rays.reshape(-1, 3), cam.focal, cam.center,
            cam.fisheye_factor)
        map_x = points[:, 0].reshape(us.shape).astype(np.float32)
        map_y = points[:, 1].reshape(vs.shape).astype(np.float32)
        valid = valid_model.reshape(us.shape)
    else:
        q = np.einsum("ab,ijb->ija", cam.K @ cam.R.T, d)
        z = q[..., 2]
        valid = z > 1e-9
        zsafe = np.where(valid, z, 1.0)
        map_x = (q[..., 0] / zsafe).astype(np.float32)
        map_y = (q[..., 1] / zsafe).astype(np.float32)
    map_x[~valid] = -1e4
    map_y[~valid] = -1e4

    warped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full(img.shape[:2], 255, np.uint8)
    mask = cv2.remap(ones, map_x, map_y, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask[~valid] = 0
    return WarpedImage(index=cam.index, corner=(x0, y0), image=warped, mask=mask)


def scaled_camera(cam: Camera, factor: float) -> Camera:
    w = max(1, int(round(cam.size[0] * factor)))
    h = max(1, int(round(cam.size[1] * factor)))
    center = None if cam.center is None else (
        cam.center[0] * factor, cam.center[1] * factor)
    return Camera(index=cam.index, size=(w, h), focal=cam.focal * factor,
                  R=cam.R.copy(), projection=cam.projection, center=center,
                  fisheye_factor=cam.fisheye_factor)
