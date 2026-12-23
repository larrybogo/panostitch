from __future__ import annotations

import dataclasses
import math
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


def unwrap_longitudes(cameras, tree_edges, reference,
                      capture_layout: str = "auto") -> dict:
    # For the known level panohead layout the camera poses are already a
    # global solution.  Walking a spanning tree here would reintroduce the
    # very seam-to-seam yaw drift that the constrained optimizer removed.
    if (capture_layout == "ring6_zenith_nadir"
            and (set(cameras) == set(range(6))
                 or set(cameras) == set(range(8)))):
        return {index: camera_longitude(camera)
                for index, camera in cameras.items()}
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
        count = 720
        radius = (cam.fisheye_crop_radius
                  if cam.fisheye_crop_radius is not None
                  else 0.5 * min(w, h))
        angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        image_center = ((w - 1) * 0.5, (h - 1) * 0.5)
        border = np.column_stack([
            image_center[0] + radius * np.cos(angle),
            image_center[1] + radius * np.sin(angle),
        ])
        # For a horizontal camera the extrema are on the circular border, but
        # for a zenith/nadir camera the most extreme latitude is at the lens
        # centre.  Omitting that point collapses a polar warp to a thin strip
        # and prevents the cap image from contributing to the panorama.
        border = np.vstack([border, image_center])
        rays, valid = pixels_to_rays(
            border, cam.size, cam.focal, cam.center, cam.fisheye_factor,
            cam.fisheye_distortion, cam.fisheye_crop_radius)
        if not valid.any():
            return 0, 0, 1, 1
        world = rays[valid] @ cam.R.T
        u, v = uv_from_rays(world, scale, surface, theta_c)
        # A frame looking at a pole sees every longitude at once, so its
        # footprint spans a full revolution.  Sampling the lens border can
        # still return a narrow horizontal range when the azimuth reference
        # is ill-defined at the pole, and the warp is then clipped to that
        # range -- leaving a rectangular block of the cap with no coverage at
        # all.  Force the full period for a near-vertical camera.
        axis = cam.R @ np.array([0.0, 0.0, 1.0])
        if abs(float(axis[1])) > math.cos(math.radians(30.0)) and surface == "spherical":
            half = math.pi * scale
            facing_nadir = abs(float(v.max())) > abs(float(v.min()))
            pole_v = half if facing_nadir else -half
            return (int(np.floor(-half)) - 1,
                    int(np.floor(min(float(v.min()), pole_v))),
                    int(np.ceil(half)) + 2,
                    int(np.ceil(max(float(v.max()), pole_v))))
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


def _finalise_mask(img: np.ndarray, cam: Camera, map_x: np.ndarray,
                   map_y: np.ndarray, valid: np.ndarray,
                   source_mask: np.ndarray | None) -> np.ndarray:
    """Mask for one warp, including the fisheye edge and any painted mask."""
    ones = np.full(img.shape[:2], 255, np.uint8)
    mask = cv2.remap(ones, map_x, map_y, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask[~valid] = 0
    if cam.projection == "circular_fisheye" and cam.fisheye_crop_radius:
        finite = np.isfinite(map_x) & np.isfinite(map_y)
        rho = np.hypot(map_x - cam.center[0], map_y - cam.center[1])
        outer = finite & (rho > 0.92 * float(cam.fisheye_crop_radius))
        if outer.any():
            sx = np.clip(map_x, 0, img.shape[1] - 1).astype(np.int32)
            sy = np.clip(map_y, 0, img.shape[0] - 1).astype(np.int32)
            luminance = img.sum(axis=2)[sy, sx]
            # The outer rim of this fisheye is dark but not always black.
            # A threshold of 6 only caught the last row of the rim at preview
            # scales; at native scale the same rim passed as valid and the
            # orphan fill handed it to a frame as black wedges.  Exclude the
            # unusable rim consistently.
            mask[outer & (luminance < 30)] = 0
    if source_mask is not None:
        excluded = cv2.remap(source_mask.astype(np.uint8), map_x, map_y,
                             cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask[excluded > 0] = 0
    return mask


def warp_image(img: np.ndarray, cam: Camera, scale: float,
               surface: str, theta_center: float | None = None,
               source_mask: np.ndarray | None = None,
               shift: Tuple[float, float] = (0.0, 0.0),
               strip_rows: int = 512,
               correction: np.ndarray | None = None) -> WarpedImage:
    if theta_center is None:
        theta_center = camera_longitude(cam)
    x0, y0, x1, y1 = _roi(cam, scale, surface, theta_center)
    height = y1 - y0
    if strip_rows and height > strip_rows * 2:
        warped = np.zeros((height, x1 - x0, img.shape[2]), np.uint8)
        mask = np.zeros((height, x1 - x0), np.uint8)
        for top in range(y0, y1, strip_rows):
            bottom = min(y1, top + strip_rows)
            corner, map_x, map_y, valid = _warp_maps(
                cam, scale, surface, theta_center, shift, rows=(top, bottom),
                correction=correction)
            row = top - y0
            count = map_x.shape[0]
            warped[row:row + count] = cv2.remap(
                img, map_x, map_y, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask[row:row + count] = _finalise_mask(
                img, cam, map_x, map_y, valid, source_mask)
        return WarpedImage(index=cam.index, corner=(x0, y0),
                           image=warped, mask=mask)
    corner, map_x, map_y, valid = _warp_maps(
        cam, scale, surface, theta_center, shift, correction=correction)
    warped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = _finalise_mask(img, cam, map_x, map_y, valid, source_mask)
    return WarpedImage(index=cam.index, corner=corner, image=warped, mask=mask)


def warp_radius_map(cam: Camera, scale: float, surface: str,
                    theta_center: float | None = None):
    """Return the source lens radius (normalised) at every canvas pixel."""
    corner, map_x, map_y, valid = _warp_maps(cam, scale, surface, theta_center)
    if cam.center is None or not cam.fisheye_crop_radius:
        return corner, np.ones(map_x.shape, dtype=np.float32)
    radius = float(cam.fisheye_crop_radius)
    normalised = np.hypot(map_x - cam.center[0], map_y - cam.center[1]) / radius
    normalised = np.where(valid, normalised, 1.0).astype(np.float32)
    return corner, normalised


def warp_mask(cam: Camera, scale: float, surface: str,
              theta_center: float | None = None) -> Tuple[Tuple[int, int], np.ndarray]:
    """Return only a camera footprint in panorama coordinates.

    The known six-around capture uses this for the polar boundary. It avoids
    rendering a throw-away image when the scene pose has a small correction but
    the photographer still wants the regular, level panohead hole geometry.
    """
    corner, map_x, map_y, valid = _warp_maps(
        cam, scale, surface, theta_center)
    ones = np.full(cam.size[::-1], 255, np.uint8)
    mask = cv2.remap(ones, map_x, map_y, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask[~valid] = 0
    return corner, mask


def _warp_maps(cam: Camera, scale: float, surface: str,
               theta_center: float | None = None,
               shift: Tuple[float, float] = (0.0, 0.0),
               map_step: int | None = None,
               rows: Tuple[int, int] | None = None,
               correction: np.ndarray | None = None):
    if theta_center is None:
        theta_center = camera_longitude(cam)
    x0, y0, x1, y1 = _roi(cam, scale, surface, theta_center)
    if rows is not None:
        # Restrict the map to a horizontal strip.  Warping a strip at a time
        # keeps the coordinate arrays in cache instead of writing tens of
        # megabytes of float map to memory and reading it straight back.
        y0, y1 = max(y0, rows[0]), min(y1, rows[1])
        if y1 <= y0:
            return (x0, y0), np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32), np.zeros((0, 0), bool)
    # A small panorama-space shift absorbs the translation a pole frame gets
    # from being tilted about the panohead arm rather than the nodal point.
    # Rotation alone cannot represent that, and it shows as a step in the
    # floor tiles where two frames meet.
    width, height = x1 - x0, y1 - y0
    # The map is smooth, so computing it on a coarse grid and interpolating is
    # visually indistinguishable and much cheaper: the trigonometric work falls
    # by the square of the step.  The interpolation error is far below a
    # pixel -- the second derivative of a fisheye projection over two pixels is
    # minute -- and the validity mask is taken nearest so it stays exact.
    # Coarse sampling was measured at 1.6 px median error against the exact
    # map -- far too much for a stage whose purpose is sub-pixel alignment --
    # so it is available for experiments but off by default.  The speed has to
    # come from somewhere that does not cost accuracy.
    step = map_step if map_step is not None else 1
    us, vs = np.meshgrid(
        (np.arange(x0, x1, step, dtype=np.float32) - np.float32(shift[0])),
        (np.arange(y0, y1, step, dtype=np.float32) - np.float32(shift[1])),
    )
    d = _rays_from_uv(us, vs, scale, surface)

    if cam.projection == "circular_fisheye":
        camera_rays = np.einsum("ab,ijb->ija", cam.R.T, d)
        if correction is not None:
            # Plane-induced homography in the camera's pinhole.  The patch is
            # carried over a close floor, so its image is not a rotation of
            # the panorama; a homography between pinholes represents that
            # plane exactly, before the fisheye projection.
            z = camera_rays[..., 2]
            z_safe = np.where(np.abs(z) > 1e-9, z, 1.0)
            q = np.stack([camera_rays[..., 0] / z_safe,
                          camera_rays[..., 1] / z_safe], axis=-1)
            q = cv2.perspectiveTransform(
                q.reshape(-1, 1, 2).astype(np.float64), correction).reshape(
                    q.shape)
            camera_rays = np.stack(
                [q[..., 0], q[..., 1], np.ones_like(q[..., 0])], axis=-1)
            camera_rays[..., 2][np.abs(z) <= 1e-9] = 0.0
        points, valid_model = rays_to_pixels(
            camera_rays.reshape(-1, 3), cam.focal, cam.center,
            cam.fisheye_factor, cam.size, cam.fisheye_distortion,
            cam.fisheye_crop_radius)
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
    if step > 1:
        map_x = cv2.resize(map_x, (width, height), interpolation=cv2.INTER_LINEAR)
        map_y = cv2.resize(map_y, (width, height), interpolation=cv2.INTER_LINEAR)
        valid = cv2.resize(valid.astype(np.uint8), (width, height),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
    map_x[~valid] = -1e4
    map_y[~valid] = -1e4

    return (x0, y0), map_x, map_y, valid


def scaled_camera(cam: Camera, factor: float) -> Camera:
    w = max(1, int(round(cam.size[0] * factor)))
    h = max(1, int(round(cam.size[1] * factor)))
    center = None if cam.center is None else (
        cam.center[0] * factor, cam.center[1] * factor)
    return Camera(index=cam.index, size=(w, h), focal=cam.focal * factor,
                  R=cam.R.copy(), projection=cam.projection, center=center,
                  fisheye_factor=cam.fisheye_factor,
                  fisheye_distortion=cam.fisheye_distortion,
                  fisheye_crop_radius=(None if cam.fisheye_crop_radius is None
                                       else cam.fisheye_crop_radius * factor))
