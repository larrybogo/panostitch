"""Persist alignment artifacts and refine cached correspondences."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np

from ..bundle_adjust import bundle_adjust
from ..config import StitchConfig
from ..match_graph import build_topology
from ..matcher import (
    PairMatch,
    match_missing_manual_pairs,
)


def _save_layout_artifact(result: Any, path: Path,
                          image_indices: List[int] | None = None) -> None:
    remap = (lambda index: image_indices[index]) if image_indices else (lambda index: index)
    payload = {
        "reference": remap(result.topology.reference),
        "kept": [remap(index) for index in result.topology.kept],
        "rejected": [remap(index) for index in result.topology.rejected],
        "cameras": {
            str(remap(index)): {
                "focal": float(camera.focal),
                "rotation": np.asarray(camera.R, dtype=float).tolist(),
            }
            for index, camera in result.cameras.items()
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def _save_alignment_cache(result: Any, path: Path) -> None:
    """Persist the expensive feature/match stage for repeatable merge edits."""
    payload = {
        "version": 1,
        "features": result.features,
        "pairs": result.pairs,
        "topology": result.topology,
        "cameras_init": result.cameras_init,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def _load_alignment_cache(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return None
        if not all(key in payload for key in ("features", "pairs", "topology", "cameras_init")):
            return None
        return payload
    except (OSError, EOFError, pickle.PickleError, ValueError, TypeError):
        return None


def _merge_cached_alignment(cache: Dict[str, Any],
                            manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]],
                            cfg: StitchConfig) -> Any:
    """Re-run global bundle adjustment without reading full-resolution pixels."""
    features = cache["features"]
    cached_pairs: List[PairMatch] = cache["pairs"]
    by_key = {(int(pair.i), int(pair.j)): pair for pair in cached_pairs}
    # A manual pair on frames the automatic matcher did not connect is not a
    # reason to abort the merge: rebuild that pair from the cached features and
    # the user's points (a pair missing from the saved alignment is exactly the
    # case manual control points are meant to solve).
    extra = match_missing_manual_pairs(features, cfg, manual_points, cached_pairs)
    if extra:
        cached_pairs = list(cached_pairs) + extra
        by_key = {(int(pair.i), int(pair.j)): pair for pair in cached_pairs}
    missing = [key for key in manual_points if key not in by_key]
    if missing:
        labels = ", ".join(f"{int(a) + 1}–{int(b) + 1}"
                           for a, b in sorted(missing))
        raise ValueError(
            f"manual points on pair {labels} could not be verified; "
            "add at least three accurate points on each pair")

    pairs: List[PairMatch] = []
    for original in cached_pairs:
        key = (int(original.i), int(original.j))
        values = manual_points.get(key, [])
        pts_i = np.asarray(original.pts_i, dtype=np.float32)
        pts_j = np.asarray(original.pts_j, dtype=np.float32)
        additions_i: List[np.ndarray] = []
        additions_j: List[np.ndarray] = []
        for value in values:
            left = np.asarray(value[:2], dtype=np.float32)
            right = np.asarray(value[2:4], dtype=np.float32)
            duplicate = any(
                float(np.linalg.norm(left - point)) < 1.0
                and float(np.linalg.norm(right - other)) < 1.0
                for point, other in zip(pts_i, pts_j)
            )
            if not duplicate:
                additions_i.append(left)
                additions_j.append(right)
        original_manual_count = min(
            int(getattr(original, "manual_count", 0)), len(pts_i))
        existing_manual_i = pts_i[:original_manual_count]
        existing_manual_j = pts_j[:original_manual_count]
        automatic_i = pts_i[original_manual_count:]
        automatic_j = pts_j[original_manual_count:]
        if additions_i:
            added_i = np.asarray(additions_i, dtype=np.float32)
            added_j = np.asarray(additions_j, dtype=np.float32)
            pts_i = np.vstack([existing_manual_i, added_i, automatic_i])
            pts_j = np.vstack([existing_manual_j, added_j, automatic_j])
        else:
            pts_i = np.vstack([existing_manual_i, automatic_i])
            pts_j = np.vstack([existing_manual_j, automatic_j])
        pairs.append(dataclasses.replace(
            original, pts_i=pts_i, pts_j=pts_j,
            manual_count=original_manual_count + len(additions_i)))

    topology = build_topology(len(features), pairs, require_all=True)
    cameras = copy.deepcopy(cache["cameras_init"])
    report = bundle_adjust(cameras, topology, cfg)
    return SimpleNamespace(
        panorama=np.zeros((1, 1, 3), dtype=np.uint8),
        corner=(0, 0), label_map=np.zeros((1, 1), dtype=np.int32),
        cameras=cameras, cameras_init=copy.deepcopy(cache["cameras_init"]),
        features=features, pairs=pairs, topology=topology,
        ba_report=report, surface_scale=float(np.median([c.focal for c in cameras.values()])),
        coverage_warnings=[], coverage_pixels={},
    )
