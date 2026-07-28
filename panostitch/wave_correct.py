from __future__ import annotations

from typing import Dict

import numpy as np

from .camera import Camera


def wave_correct(cameras: Dict[int, Camera]) -> np.ndarray:
    cams = list(cameras.values())
    if len(cams) < 2:
        return np.eye(3)

    X = np.stack([c.R[:, 0] for c in cams])
    A = X.T @ X
    evals, evecs = np.linalg.eigh(A)
    y_g = evecs[:, 0]

    if evals[0] > 0.5 * evals[1]:
        return np.eye(3)

    if y_g @ np.sum([c.R[:, 1] for c in cams], axis=0) < 0:
        y_g = -y_g

    z_g = np.sum([c.R[:, 2] for c in cams], axis=0)
    z_g -= (z_g @ y_g) * y_g
    nz = np.linalg.norm(z_g)
    if nz < 1e-9:
        return np.eye(3)
    z_g /= nz
    x_g = np.cross(y_g, z_g)

    R_g = np.stack([x_g, y_g, z_g], axis=1)
    for c in cams:
        c.R = R_g.T @ c.R
    return R_g
