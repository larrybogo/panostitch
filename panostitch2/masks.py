"""Per-image polygon masks.

A mask marks pixels that must not take part in the panorama: the tripod and
pano head in a nadir shot, a hand in front of the lens, a reflection.  Masked
pixels are dropped from feature detection, so they never become control points
(and the optimiser therefore never sees them), and they are removed from the
warped validity mask, so they cannot be seam-owned or blended in.

Polygons are stored in source pixel coordinates, the same convention as manual
control points, as a list of (x, y) arrays per image index.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def rasterize(polygons: Sequence[np.ndarray],
              size: Tuple[int, int]) -> np.ndarray:
    """Return a boolean mask (True = excluded) at (width, height)."""
    width, height = int(size[0]), int(size[1])
    canvas = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim != 2 or len(points) < 3:
            continue
        scaled = np.rint(points).astype(np.int32)
        cv2.fillPoly(canvas, [scaled], 255)
    return canvas > 0


def build_masks(polygons: Optional[Dict[int, Sequence[np.ndarray]]],
                sizes: Sequence[Tuple[int, int]]) -> Dict[int, np.ndarray]:
    """Rasterise every image's polygons into full-resolution boolean masks."""
    if not polygons:
        return {}
    masks: Dict[int, np.ndarray] = {}
    for index, shapes in polygons.items():
        if index < 0 or index >= len(sizes) or not shapes:
            continue
        masks[int(index)] = rasterize(shapes, sizes[index])
    return masks


def load_mask_files(directory, sizes=None) -> Dict[int, np.ndarray]:
    """Load painted ``mask_<index>.png`` files for one project.

    White marks pixels to exclude.  The files are a convenience for the brush
    editor; the pipeline only ever sees boolean arrays.
    """
    from pathlib import Path

    masks: Dict[int, np.ndarray] = {}
    root = Path(directory)
    if not root.is_dir():
        return masks
    for path in sorted(root.glob("mask_*.png")):
        try:
            index = int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if sizes is not None and (index < 0 or index >= len(sizes)):
            continue
        painted = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if painted is None:
            continue
        array = painted > 127
        if sizes is not None:
            array = resize_mask(array, sizes[index])
        if array.any():
            masks[index] = array
    return masks


def resize_mask(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize so a mask follows its image through scaling."""
    height, width = int(size[1]), int(size[0])
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask
    resized = cv2.resize(mask.astype(np.uint8), (width, height),
                         interpolation=cv2.INTER_NEAREST)
    return resized > 0


def drop_masked_keypoints(features, mask: np.ndarray):
    """Remove keypoints that fall inside a mask.  Returns a new feature set."""
    import dataclasses

    keep = np.ones(len(features.keypoints), dtype=bool)
    points = features.keypoints
    if len(points):
        xs = np.clip(np.rint(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
        ys = np.clip(np.rint(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
        keep = ~mask[ys, xs]
    if keep.all():
        return features
    reliability = (features.reliability[keep]
                   if features.reliability is not None else None)
    return dataclasses.replace(
        features,
        keypoints=features.keypoints[keep],
        descriptors=features.descriptors[keep],
        responses=features.responses[keep],
        reliability=reliability,
    )
