from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

from .detector import ImageFeatures
from .config import StitchConfig
from .fisheye import crop_radius, focal_pixels, lens_center
from .geometry import make_K, project_to_so3
from .match_graph import PanoramaTopology, edge_homography, edge_rotation


@dataclasses.dataclass
class Camera:
    index: int
    size: Tuple[int, int]
    focal: float
    R: np.ndarray
    projection: str = "pinhole"
    center: Optional[Tuple[float, float]] = None
    fisheye_factor: float = -0.5
    fisheye_distortion: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    fisheye_crop_radius: Optional[float] = None

    @property
    def K(self) -> np.ndarray:
        if self.center is None:
            return make_K(self.focal, self.size[0], self.size[1])
        return np.array([
            [self.focal, 0.0, self.center[0]],
            [0.0, self.focal, self.center[1]],
            [0.0, 0.0, 1.0],
        ])


def _rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, c, -s],
                     [0.0, s, c]])


def _rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0],
                     [s, c, 0.0],
                     [0.0, 0.0, 1.0]])


def known_ring_layout(indices, cfg: StitchConfig) -> bool:
    """Return whether the explicit six-around layout applies.

    A partially loaded eight-image project must not be silently converted into
    a different geometry.  Six images means exactly the ring; eight means the
    complete ring plus the two labelled polar images.
    """
    ids = set(int(index) for index in indices)
    if cfg.capture_layout == "ring6_zenith_patch":
        # Ring, zenith, handheld patch.  No nadir pair.
        return ids == set(range(8))
    if cfg.capture_layout != "ring6_zenith_nadir":
        return False
    # 6 ring only, 8 with zenith+nadir, 9 with two nadir frames, 10 adding the
    # handheld floor patch.  Anything else keeps the generic solver.
    return ids in (set(range(6)), set(range(8)), set(range(9)),
                   set(range(10)))


def layout_rotation(index: int, yaw: float, cfg: StitchConfig,
                    pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Return the level-ring/zenith/nadir pose for one source index.

    ``R`` maps the camera optical axis into world coordinates through its
    third column.  Thus image 7's optical axis is +Y and image 8's is -Y,
    while images 1--6 stay exactly on the horizontal ring.
    """
    if index < 6:
        return _rot_y(yaw) @ _rot_x(pitch) @ _rot_z(roll)
    if index == 6:
        return _rot_y(yaw) @ _rot_x(-np.pi * 0.5)
    if index == 7:
        return _rot_y(yaw) @ _rot_x(np.pi * 0.5)
    if index == 8:
        # Second nadir frame: the panohead detent puts it exactly half a turn
        # from the first, so its yaw is not an independent unknown.
        return _rot_y(yaw + np.pi) @ _rot_x(np.pi * 0.5)
    raise ValueError(f"unsupported known-layout image index {index}")


def _centred(H: np.ndarray, size_i: Tuple[int, int],
             size_j: Tuple[int, int]) -> np.ndarray:
    wi, hi = size_i
    wj, hj = size_j
    Ci_inv = np.array([[1, 0, -(wi - 1) * 0.5], [0, 1, -(hi - 1) * 0.5], [0, 0, 1.0]])
    Cj = np.array([[1, 0, (wj - 1) * 0.5], [0, 1, (hj - 1) * 0.5], [0, 0, 1.0]])
    return Ci_inv @ H @ Cj


def focals_from_homography(Hc: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    h = Hc.ravel()

    def solve(d1, d2, v1_num, v2_num):
        v1 = v1_num / d1 if abs(d1) > 1e-9 else -1.0
        v2 = v2_num / d2 if abs(d2) > 1e-9 else -1.0
        if v1 > 0 and v2 > 0:
            return float(np.sqrt(v1 if abs(d1) > abs(d2) else v2))
        if v1 > 0:
            return float(np.sqrt(v1))
        if v2 > 0:
            return float(np.sqrt(v2))
        return None

    f_dst = solve(
        h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6]),
        -(h[0] * h[1] + h[3] * h[4]),
        h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2,
    )
    f_src = solve(
        h[0] * h[3] + h[1] * h[4],
        h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2,
        -(h[2] * h[5]),
        h[5] ** 2 - h[2] ** 2,
    )
    return f_dst, f_src


def initialize_cameras(features: List[ImageFeatures],
                       topo: PanoramaTopology,
                       cfg: StitchConfig) -> Dict[int, Camera]:
    if cfg.lens_model == "circular_fisheye":
        cams: Dict[int, Camera] = {}
        for k in topo.kept:
            size = features[k].size
            cams[k] = Camera(
                index=k, size=size,
                focal=focal_pixels(
                    size, cfg.fisheye_horizontal_fov_deg,
                    cfg.fisheye_factor,
                    crop_radius(size, cfg.fisheye_crop_diameter_px,
                                cfg.fisheye_crop_reference_height_px)),
                R=np.eye(3), projection="circular_fisheye",
                center=lens_center(size, cfg.lens_shift_long_pct,
                                   cfg.lens_shift_short_pct),
                fisheye_factor=cfg.fisheye_factor,
                fisheye_distortion=(cfg.fisheye_a, cfg.fisheye_b,
                                    cfg.fisheye_c),
                fisheye_crop_radius=crop_radius(
                    size, cfg.fisheye_crop_diameter_px,
                    cfg.fisheye_crop_reference_height_px),
            )

        if known_ring_layout(topo.kept, cfg):
            # The old initializer propagated rotations along the maximum
            # spanning tree.  That is a useful generic fallback, but for a
            # levelled Nodal Ninja it compounds a small error at every seam.
            # Start from the measured capture geometry instead: 60-degree
            # level steps around the ring and fixed polar axes.  The optimizer
            # is allowed to make small yaw corrections later.
            step = np.radians(cfg.ring_step_deg)
            patch_start = 7 if cfg.capture_layout == "ring6_zenith_patch" else 9
            for index in topo.kept:
                if index >= patch_start:
                    # The handheld floor patch has an arbitrary rotation: it is
                    # not on the panohead, so neither its yaw nor its roll is
                    # known.  Seed it from a verified edge instead of inventing
                    # a pose, which also covers the 90-degree portrait/landscape
                    # difference automatically.
                    continue
                if index < 6:
                    yaw = step * index + np.radians(
                        cfg.ring_yaw_offsets_deg[index])
                elif index == 6:
                    yaw = np.radians(cfg.polar_yaw_deg[0])
                elif index == 7:
                    yaw = np.radians(cfg.polar_yaw_deg[1])
                else:
                    yaw = np.radians(cfg.polar_yaw_deg[1]) + np.pi
                cams[index].R = layout_rotation(index, yaw, cfg)
            for index in [i for i in topo.kept if i >= patch_start]:
                for (a, b), pair in sorted(topo.edges.items()):
                    if index not in (a, b):
                        continue
                    other = b if a == index else a
                    if other >= patch_start:
                        continue
                    try:
                        relative = edge_rotation(topo, other, index)
                    except (KeyError, ValueError):
                        continue
                    cams[index].R = cams[other].R @ relative
                    break
            return cams

        for parent, child in topo.tree_edges:
            cams[child].R = cams[parent].R @ edge_rotation(
                topo, parent, child)
        return cams

    votes: Dict[int, List[float]] = {k: [] for k in topo.kept}
    for (a, b), pm in topo.edges.items():
        Hc = _centred(pm.H, features[a].size, features[b].size)
        f_a, f_b = focals_from_homography(Hc)

        for k, f in ((a, f_a), (b, f_b)):
            diag = float(np.hypot(*features[k].size))
            if f is not None and 0.1 * diag < f < 10.0 * diag:
                votes[k].append(f)

    all_votes = [f for v in votes.values() for f in v]
    global_med = float(np.median(all_votes)) if all_votes else None

    cams: Dict[int, Camera] = {}
    for k in topo.kept:
        w, h = features[k].size
        if cfg.shared_focal and global_med is not None:
            f = global_med
        elif votes[k]:
            f = float(np.median(votes[k]))
        elif global_med is not None:
            f = global_med
        else:
            f = float(np.hypot(w, h))
        cams[k] = Camera(index=k, size=(w, h), focal=f, R=np.eye(3))

    for parent, child in topo.tree_edges:
        H = edge_homography(topo, parent, child)
        Kp_inv = np.linalg.inv(cams[parent].K)
        M = Kp_inv @ H @ cams[child].K
        cams[child].R = cams[parent].R @ project_to_so3(M)

    return cams
