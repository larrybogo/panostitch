"""Correct the panorama-space offset of frames shot off the nodal point.

The ring frames rotate about the nodal point, so a rotation describes them
exactly.  A nadir frame taken with the panohead's lower arm, and a handheld
floor patch in particular, are translated a little as well.  A rotation-only
model cannot represent that: it leaves a residual of roughly a millimetre per
metre of translation, which appears as a step in the floor tiles where two
frames meet.

For a small translation, the error in the panorama is very nearly a constant
offset across the overlap.  This module measures that offset from the
correspondences themselves and hands it to the warp, so the frames line up
where they are joined without disturbing the solved rotations or the ring.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

from .fisheye import pixels_to_rays
from .project import uv_from_rays


def _uv(camera, points: np.ndarray, scale: float, surface: str,
        theta_center: float) -> Tuple[np.ndarray, np.ndarray]:
    rays, valid = pixels_to_rays(
        points, camera.size, camera.focal, camera.center,
        camera.fisheye_factor, camera.fisheye_distortion,
        camera.fisheye_crop_radius)
    world = rays @ camera.R.T
    u, v = uv_from_rays(world, scale, surface, theta_center)
    return np.column_stack([u, v]), valid


def estimate_offsets(cameras: Dict[int, object], topology, scale: float,
                     surface: str, theta_center: float,
                     indices: Iterable[int]) -> Dict[int, Tuple[float, float]]:
    """Return the panorama offset that best aligns each listed frame.

    Each frame is compared against the frames that did *not* need correcting
    (the solved ring and the zenith), using every correspondence they share.
    The median offset over all such pairs is used, which is robust to the few
    mismatched points that survive verification.
    """
    free = set(indices)
    offsets: Dict[int, Tuple[float, float]] = {}
    for index in sorted(free):
        camera = cameras.get(index)
        if camera is None:
            continue
        samples = []
        for (a, b), pair in sorted(topology.edges.items()):
            if index not in (a, b):
                continue
            other = b if a == index else a
            if other in free or other not in cameras:
                continue
            own_points = pair.pts_i if a == index else pair.pts_j
            other_points = pair.pts_j if a == index else pair.pts_i
            own_uv, own_ok = _uv(camera, own_points, scale, surface, theta_center)
            other_uv, other_ok = _uv(cameras[other], other_points, scale,
                                     surface, theta_center)
            keep = own_ok & other_ok
            if int(keep.sum()) < 8:
                continue
            delta = other_uv[keep] - own_uv[keep]
            samples.append(np.median(delta, axis=0))
        if samples:
            offsets[index] = tuple(float(value)
                                   for value in np.median(np.asarray(samples), axis=0))
    return offsets
