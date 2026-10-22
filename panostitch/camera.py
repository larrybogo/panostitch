from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

from .detector import ImageFeatures
from .config import StitchConfig
from .fisheye import focal_pixels, lens_center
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

    @property
    def K(self) -> np.ndarray:
        if self.center is None:
            return make_K(self.focal, self.size[0], self.size[1])
        return np.array([
            [self.focal, 0.0, self.center[0]],
            [0.0, self.focal, self.center[1]],
            [0.0, 0.0, 1.0],
        ])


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
                focal=focal_pixels(size, cfg.fisheye_horizontal_fov_deg),
                R=np.eye(3), projection="circular_fisheye",
                center=lens_center(size, cfg.lens_shift_long_pct,
                                   cfg.lens_shift_short_pct),
                fisheye_factor=cfg.fisheye_factor,
            )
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
