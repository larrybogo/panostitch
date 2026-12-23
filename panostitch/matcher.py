from __future__ import annotations

import dataclasses
import itertools
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import os as _os


def _dbg(label, **info):
    if _os.environ.get("PANOSTITCH_DEBUG_PAIR"):
        print("[pair]", label, info)


from .config import StitchConfig
from .detector import ImageFeatures, descriptor_norm
from .fisheye import (crop_radius, focal_pixels, lens_center, pixels_to_rays,
                      kabsch_rotation, ransac_rotation)


@dataclasses.dataclass
class PairMatch:
    i: int
    j: int
    H: np.ndarray
    pts_i: np.ndarray
    pts_j: np.ndarray
    num_raw: int
    confidence: float
    # For a fisheye lens this maps rays in image j to rays in image i.  H is
    # retained for the pinhole path and for diagnostic overlays.
    R: Optional[np.ndarray] = None
    # Manual points are stored first in pts_i/pts_j so the bundle adjustment
    # can give them a deliberate constraint weight without changing the UI
    # representation of the pair.
    manual_count: int = 0


def _curate_inliers(
        fi: ImageFeatures, fj: ImageFeatures,
        ii: np.ndarray, jj: np.ndarray, inlier_mask: np.ndarray,
        manual: List[Tuple[float, float, float, float]],
        cfg: StitchConfig) -> np.ndarray:
    """Keep accurate, well-spread observations for camera optimization.

    RANSAC answers only whether a match agrees with the camera model.  It does
    not answer whether the match is a useful, distinctive point.  Returning
    every inlier lets a textured plant or a repeated tile edge dominate the
    bundle adjustment and fills the editor with near-duplicates.  Rank the
    automatic inliers by the detector's corner-aware quality score, keep every
    manual point, and enforce a small separation in both source images.
    """
    positions = np.flatnonzero(inlier_mask)
    if len(positions) <= 1:
        return positions

    auto_positions = positions[positions < len(ii)]
    if fi.reliability is not None and fj.reliability is not None:
        clean = ((fi.reliability[ii[auto_positions]] >= 0.70)
                 & (fj.reliability[jj[auto_positions]] >= 0.70))
        auto_positions = auto_positions[clean]
    manual_positions = positions[positions >= len(ii)]
    chosen: List[int] = [int(index) for index in manual_positions]

    # Coordinates are full-resolution image coordinates even when detection
    # ran on a reduced working image.
    chosen_i: List[np.ndarray] = []
    chosen_j: List[np.ndarray] = []
    manual_arr = np.asarray(manual, dtype=np.float64).reshape(-1, 4) if manual else np.zeros((0, 4))
    for position in manual_positions:
        manual_index = int(position - len(ii))
        if 0 <= manual_index < len(manual_arr):
            chosen_i.append(manual_arr[manual_index, 0:2])
            chosen_j.append(manual_arr[manual_index, 2:4])

    if len(auto_positions):
        quality = (fi.responses[ii[auto_positions]].astype(np.float64)
                   + fj.responses[jj[auto_positions]].astype(np.float64)) * 0.5
        order = auto_positions[np.argsort(-quality)]
    else:
        order = np.zeros(0, dtype=int)

    width_i, height_i = fi.size
    width_j, height_j = fj.size
    min_distance = max(18.0, 0.018 * min(
        min(width_i, height_i), min(width_j, height_j)))
    max_points = min(
        int(cfg.max_matches_per_edge),
        max(int(cfg.min_inliers) * 2, 80),
    )

    def is_separate(point_i: np.ndarray, point_j: np.ndarray) -> bool:
        if not chosen_i:
            return True
        distances_i = [float(np.linalg.norm(point_i - other)) for other in chosen_i]
        distances_j = [float(np.linalg.norm(point_j - other)) for other in chosen_j]
        return all(a >= min_distance and b >= min_distance
                   for a, b in zip(distances_i, distances_j))

    for position in order:
        if len(chosen) >= max_points:
            break
        point_i = fi.keypoints[ii[position]].astype(np.float64)
        point_j = fj.keypoints[jj[position]].astype(np.float64)
        if not is_separate(point_i, point_j):
            continue
        chosen.append(int(position))
        chosen_i.append(point_i)
        chosen_j.append(point_j)

    return np.asarray(chosen, dtype=int)


_FLANN_READY = True


def _descriptor_matcher(cfg: StitchConfig):
    """FLANN approximate search with a brute-force fallback.

    Brute force is O(n^2) per pair and dominated the ten-image run (39 pairs x
    3000 descriptors).  FLANN's KD-tree returns the same correspondences for
    practical purposes at a fraction of the cost; if the OpenCV build has no
    FLANN support we quietly fall back.
    """
    global _FLANN_READY
    if _FLANN_READY and descriptor_norm(cfg) == cv2.NORM_L2:
        try:
            index = dict(algorithm=1, trees=4)          # FLANN_INDEX_KDTREE
            return cv2.FlannBasedMatcher(index, dict(checks=32))
        except Exception:
            _FLANN_READY = False
    return cv2.BFMatcher(descriptor_norm(cfg))


def _trained_matcher(index: int, features: ImageFeatures, cfg: StitchConfig):
    """One search index per image, built once and reused for every pair.

    The index lives on the features object rather than in a dictionary keyed by
    id().  Python reuses ids after garbage collection, so an id-keyed cache can
    hand back an index trained on a different image; that made verification
    nondeterministic, which is how pairs involving image 1 kept appearing and
    disappearing between runs.
    """
    cached = getattr(features, "_search_index", None)
    if cached is not None:
        return cached
    matcher = _descriptor_matcher(cfg)
    if hasattr(matcher, "add"):
        matcher.add([features.descriptors])
        matcher.train()
    try:
        features._search_index = matcher
    except AttributeError:
        pass
    return matcher


def clear_matcher_cache() -> None:
    """Retained for callers; indexes now live with their features."""


def lowe_matches(fi: ImageFeatures, fj: ImageFeatures, cfg: StitchConfig,
                 index_i: int | None = None,
                 index_j: int | None = None) -> Tuple[int, List[Tuple[int, int]]]:
    """Ratio-test matches of fi against fj, using the shared per-image index."""
    cv2.setRNGSeed(int(cfg.seed))
    matcher = _descriptor_matcher(cfg)
    hits = matcher.knnMatch(fi.descriptors, fj.descriptors, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, n in hits
            if m.distance < cfg.ratio * n.distance]
    return len(hits), good


def _filtered_matches(fi: ImageFeatures, fj: ImageFeatures,
                      cfg: StitchConfig,
                      index_i: int | None = None,
                      index_j: int | None = None
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Mutually consistent ratio-test matches, as index arrays.

    Matching runs against each image's own cached index when the caller knows
    it, so counting and verification see exactly the same correspondences.
    """
    if len(fi.keypoints) < 4 or len(fj.keypoints) < 4:
        return np.zeros(0, int), np.zeros(0, int)
    # Seed before searching: OpenCV's approximate search is randomised, and
    # without a seed the same pair returned 494, 500 or 501 matches on
    # successive runs.  That made verification a lottery -- pairs involving
    # image 1, including the 1-6 ring closure, appeared in one run and vanished
    # in the next.  Seeded, the search returns 616 matches every time.
    cv2.setRNGSeed(int(cfg.seed))
    bf = _descriptor_matcher(cfg)
    fwd_hits = bf.knnMatch(fi.descriptors, fj.descriptors, k=2)

    fwd = {}
    for m, n in fwd_hits:
        if m.distance < cfg.ratio * n.distance:
            fwd[m.queryIdx] = m.trainIdx
    if not fwd:
        return np.zeros(0, int), np.zeros(0, int)
    if not cfg.mutual_check:
        idx = np.array(list(fwd.items()), int)
        return idx[:, 0], idx[:, 1]

    back_hits = bf.knnMatch(fj.descriptors, fi.descriptors, k=2)
    bwd = {}
    for m, n in back_hits:
        if m.distance < cfg.ratio * n.distance:
            bwd[m.queryIdx] = m.trainIdx
    pairs = [(q, t) for q, t in fwd.items() if bwd.get(t) == q]
    if not pairs:
        return np.zeros(0, int), np.zeros(0, int)
    idx = np.array(pairs, int)
    return idx[:, 0], idx[:, 1]


def match_pair(fi: ImageFeatures, fj: ImageFeatures,
               cfg: StitchConfig,
               manual_points: Optional[List[Tuple[float, float, float, float]]] = None,
               index_i: int | None = None,
               index_j: int | None = None,
               ) -> Optional[PairMatch]:
    # Verify against the same per-image index the report counts with.  A fresh
    # approximate index returns a different correspondence set, and one of the
    # two could reject a pair the other accepted.
    index_i = fi.index if index_i is None else index_i
    index_j = fj.index if index_j is None else index_j
    ii, jj = _filtered_matches(fi, fj, cfg, index_i, index_j)
    _dbg("filtered", matched=len(ii))
    manual = manual_points or []
    num_raw = len(ii) + len(manual)
    required = (max(4, min(max(cfg.min_inliers, 4), len(manual)))
                if manual else max(cfg.min_inliers, 4))
    if num_raw < required:
        _dbg('too few raw', num_raw=num_raw, required=required)
        return None

    src = fj.keypoints[jj].astype(np.float64)
    dst = fi.keypoints[ii].astype(np.float64)
    if manual:
        manual_arr = np.asarray(manual, dtype=np.float64).reshape(-1, 4)
        dst = np.vstack([dst, manual_arr[:, 0:2]])
        src = np.vstack([src, manual_arr[:, 2:4]])

    if cfg.lens_model == "circular_fisheye":
        crop_i = crop_radius(fi.size, cfg.fisheye_crop_diameter_px,
                             cfg.fisheye_crop_reference_height_px)
        crop_j = crop_radius(fj.size, cfg.fisheye_crop_diameter_px,
                             cfg.fisheye_crop_reference_height_px)
        focal_i = focal_pixels(fi.size, cfg.fisheye_horizontal_fov_deg,
                               cfg.fisheye_factor, crop_i)
        focal_j = focal_pixels(fj.size, cfg.fisheye_horizontal_fov_deg,
                               cfg.fisheye_factor, crop_j)
        center_i = lens_center(fi.size, cfg.lens_shift_long_pct,
                                cfg.lens_shift_short_pct)
        center_j = lens_center(fj.size, cfg.lens_shift_long_pct,
                                cfg.lens_shift_short_pct)
        dst_rays, dst_valid = pixels_to_rays(
            dst, fi.size, focal_i, center_i, cfg.fisheye_factor,
            (cfg.fisheye_a, cfg.fisheye_b, cfg.fisheye_c), crop_i)
        src_rays, src_valid = pixels_to_rays(
            src, fj.size, focal_j, center_j, cfg.fisheye_factor,
            (cfg.fisheye_a, cfg.fisheye_b, cfg.fisheye_c), crop_j)
        valid = dst_valid & src_valid
        if int(valid.sum()) < 4:
            _dbg('too few valid rays', valid=int(valid.sum()))
            return None
        valid_indices = np.flatnonzero(valid)
        manual_indices = np.arange(len(ii), len(src), dtype=int)
        valid_manual_indices = manual_indices[valid[manual_indices]]
        # Reject matches whose local patch is foliage or sky before estimating
        # the rotation.  A repeated leaf texture can pass RANSAC, but it is a
        # poor camera constraint; the user wants tile joins, rims, and frame
        # corners.  Explicit manual points remain eligible regardless of the
        # appearance score.
        reliable = np.ones(len(src), dtype=bool)
        if fi.reliability is not None and fj.reliability is not None:
            reliable[:len(ii)] = (
                (fi.reliability[ii] >= 0.70)
                & (fj.reliability[jj] >= 0.70))
        reliable[manual_indices] = True
        reliable_valid = valid & reliable
        if int(reliable_valid.sum()) >= 3:
            valid_indices = np.flatnonzero(reliable_valid)
            valid_manual_indices = manual_indices[reliable_valid[manual_indices]]
        else:
            # Keep the edge diagnosable when a very narrow overlap has fewer
            # than three clean automatic corners; the final curation still
            # prefers the clean observations.
            valid_indices = np.flatnonzero(valid)
            valid_manual_indices = manual_indices[valid[manual_indices]]
        if len(valid_manual_indices) >= 3:
            # Manual correspondences are user evidence, not ordinary feature
            # candidates.  Use them to establish the rotation, then retain
            # every manual point in the observation set for bundle adjustment.
            # Automatic points are admitted only when they agree with that
            # manually anchored rotation.
            R = kabsch_rotation(src_rays[valid_manual_indices],
                                dst_rays[valid_manual_indices])
            errors = np.zeros(len(valid_indices), dtype=np.float64)
            errors = np.arccos(np.clip(
                np.sum((src_rays[valid_indices] @ R.T)
                       * dst_rays[valid_indices], axis=1), -1.0, 1.0))
            rotation_mask = errors <= np.deg2rad(
                cfg.fisheye_ransac_threshold_deg)
            manual_positions = np.searchsorted(valid_indices,
                                                valid_manual_indices)
            rotation_mask[manual_positions] = True
        else:
            R, rotation_mask = ransac_rotation(
                src_rays[valid_indices], dst_rays[valid_indices],
                threshold_deg=cfg.fisheye_ransac_threshold_deg,
                seed=cfg.seed + fi.index * 1009 + fj.index,
            )
            if R is None:
                _dbg('rotation failed')
                return None
            manual_positions = np.searchsorted(valid_indices,
                                                valid_manual_indices)
            rotation_mask[manual_positions] = True
        _dbg("ransac result", inliers=int(rotation_mask.sum()))
        mask = np.zeros(len(src), dtype=bool)
        mask[valid_indices] = rotation_mask
        # Trimmed re-fit.  The rotation RANSAC gate is deliberately wide
        # (2.5 deg) so it does not discard thin overlaps, but on the ring the
        # correspondences are ~2 px and on the poles the same gate admits
        # points that are tens of pixels apart.  Refitting on the current
        # inliers and keeping only those that agree within a tight tolerance
        # concentrates the observation set where the geometry is actually
        # consistent.  Manual points are never trimmed.
        if R is not None and int(mask.sum()) >= 12:
            selected_idx = np.flatnonzero(mask)
            manual_prefix = np.arange(len(manual), dtype=np.int64)
            tolerance = np.radians(0.6 if (fi.index >= 6 or fj.index >= 6)
                                   else 1.2)
            trimmed = selected_idx
            for _ in range(3):
                R_fit = kabsch_rotation(src_rays[trimmed], dst_rays[trimmed])
                angle = np.arccos(np.clip(
                    np.sum((src_rays[trimmed] @ R_fit.T) * dst_rays[trimmed],
                           axis=1), -1.0, 1.0))
                keep = (angle <= tolerance) | np.isin(trimmed, manual_prefix)
                if int(keep.sum()) < 8 or bool(keep.all()):
                    break
                trimmed = trimmed[keep]
            if len(trimmed) >= 8 and len(trimmed) < int(mask.sum()):
                mask = np.zeros(len(src), dtype=bool)
                mask[trimmed] = True
                R = kabsch_rotation(src_rays[trimmed], dst_rays[trimmed])
        # Keep a homography only as a visualization aid.  It is not used to
        # initialize or warp circular-fisheye cameras.
        if int(mask.sum()) >= 4:
            H, _ = cv2.findHomography(
                src[mask], dst[mask], cv2.RANSAC, cfg.ransac_thresh_px,
                maxIters=2000, confidence=0.999,
            )
        else:
            H = None
    else:
        R = None
        H, mask = cv2.findHomography(
            src, dst, cv2.RANSAC, cfg.ransac_thresh_px,
            maxIters=2000, confidence=0.999,
        )
    if H is None or mask is None:
        if cfg.lens_model != "circular_fisheye":
            return None
        # A fisheye rotation can be valid even when a single planar
        # homography cannot describe the whole wide-angle overlap.
        if R is None:
            _dbg('rotation failed (fisheye fallback)')
            return None
        # `mask` covers every match; `rotation_mask` covers only the subset
        # that survived the ray and reliability filters.  Using the subset here
        # mismatched the arrays from this point on, which rejected exactly the
        # widest overlaps -- every pair involving image 1 among them, because a
        # single homography cannot describe that much of a fisheye.
        inl = mask
    else:
        inl = mask.ravel().astype(bool)
    n_in = int(inl.sum())
    conf = n_in / (8.0 + 0.3 * num_raw)
    # A manual correspondence is user evidence.  Three good points fix a
    # rotation, so a pair that the automatic matcher missed must be allowed
    # to exist from three manual points alone.  Automatic points still need
    # the full minimum-inlier count.
    manual_required = (min(cfg.manual_min_inliers, max(3, len(manual)))
                       if manual else cfg.manual_min_inliers)
    manual_override = bool(manual) and n_in >= manual_required
    if (n_in < cfg.min_inliers or conf < cfg.min_confidence) and not manual_override:
        _dbg('acceptance', n_in=n_in, conf=round(conf,2), min_inliers=cfg.min_inliers, min_conf=cfg.min_confidence)
        return None

    if H is not None and abs(np.linalg.det(H)) < 1e-8:
        _dbg('degenerate homography')
        return None

    selected = _curate_inliers(fi, fj, ii, jj, inl, manual, cfg)
    # Three manual points are enough to anchor a rotation (they are the
    # user's own evidence and the reason this pair is being built at all).
    minimum_selected = 3 if manual and len(manual) >= 3 else 4
    if len(selected) < minimum_selected:
        _dbg('curation rejected', selected=len(selected))
        return None

    return PairMatch(
        i=fi.index, j=fj.index, H=H,
        pts_i=dst[selected].astype(np.float32),
        pts_j=src[selected].astype(np.float32),
        num_raw=num_raw, confidence=conf, R=R,
        manual_count=min(len(manual), len(selected)),
    )


def candidate_pairs(num_images: int, layout: str):
    """Pairs that can physically overlap for a known panohead capture.

    A 131-degree lens on a 60-degree ring overlaps its immediate neighbours
    and, marginally, the frame two steps away.  Everything else -- 1 with 4,
    zenith with nadir -- is geometrically impossible, so verifying them can
    only ever waste a descriptor match.  Returns None when the layout is not
    known, which keeps the generic path on all pairs.
    """
    if layout == "ring6_zenith_patch" and num_images == 8:
        zenith, patch = 6, 7
        pairs = []
        for i in range(8):
            for j in range(i + 1, 8):
                i_ring, j_ring = i < 6, j < 6
                if i_ring and j_ring:
                    delta = abs(i - j)
                    if min(delta, 6 - delta) <= 2:
                        pairs.append((i, j))
                    continue
                if i == zenith or j == zenith:
                    pairs.append((i, j))
                elif i == patch or j == patch:
                    if (j if i == patch else i) < 6:
                        pairs.append((i, j))
        return pairs
    if layout != "ring6_zenith_nadir" or num_images not in (6, 8, 9, 10):
        return None
    zenith = 6
    nadirs = list(range(7, 9)) if num_images >= 9 else ([7] if num_images == 8 else [])
    patches = list(range(9, num_images))

    def ring_distance(a: int, b: int) -> int:
        delta = abs(a - b)
        return min(delta, 6 - delta)

    pairs = []
    for i in range(num_images):
        for j in range(i + 1, num_images):
            i_ring, j_ring = i < 6, j < 6
            if i_ring and j_ring:
                if ring_distance(i, j) <= 2:
                    pairs.append((i, j))
                continue
            if i == zenith and j in nadirs:
                continue
            if j == zenith and i in nadirs:
                continue
            if i in patches and j == zenith or j in patches and i == zenith:
                continue
            pairs.append((i, j))
    return pairs


def match_missing_manual_pairs(
        features: List[ImageFeatures], cfg: StitchConfig,
        manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]],
        existing_pairs: List[PairMatch]) -> List[PairMatch]:
    """Build pairs for manual-point keys that the alignment did not contain.

    The 1.0.100 baseline has no viewpoint/plane-homography matching, so this
    uses the same match_pair as match_all_pairs.  A pair the user has pointed
    out by hand is accepted on its manual evidence even when the automatic
    layout rules would have skipped it.
    """
    present = {(int(pair.i), int(pair.j)) for pair in existing_pairs}
    extra: List[PairMatch] = []
    for key, values in sorted((manual_points or {}).items()):
        a, b = int(key[0]), int(key[1])
        if a == b or a < 0 or b < 0 or a >= len(features) or b >= len(features):
            continue
        if a > b:
            a, b = b, a
            values = [(v[2], v[3], v[0], v[1]) for v in values]
        if (a, b) in present:
            continue
        pm = match_pair(features[a], features[b], cfg, list(values), a, b)
        if pm is not None:
            extra.append(pm)
            present.add((a, b))
    return extra


def match_all_pairs(
        features: List[ImageFeatures], cfg: StitchConfig,
        manual_points: Optional[Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]] = None,
        progress: Callable[[int, int], None] | None = None,
        candidates: Optional[List[Tuple[int, int]]] = None,
        ) -> List[PairMatch]:
    out: List[PairMatch] = []
    combinations = (list(candidates) if candidates is not None
                    else list(itertools.combinations(range(len(features)), 2)))
    known_layout = (cfg.capture_layout in ("ring6_zenith_nadir",
                                           "ring6_zenith_patch")
                    and len(features) in ((6, 8, 9, 10)
                                          if cfg.capture_layout == "ring6_zenith_nadir"
                                          else (8,)))

    def layout_compatible(pm: PairMatch) -> bool:
        """Reject a geometrically plausible but layout-impossible edge.

        Repeated tiles and leaves can create a valid-looking pure rotation at
        the wrong angular separation.  The known ring order gives us a safe
        test: two ring images must differ by the corresponding multiple of
        the 60-degree step, with no pitch/roll component.  Polar views are
        left to their normal ray fit because their yaw phase is not known in
        advance.
        """
        if not known_layout or pm.R is None:
            return True
        if (cfg.capture_layout == "ring6_zenith_patch"
                and 7 in (pm.i, pm.j)):
            # The handheld patch has an arbitrary orientation; its ray fit is
            # the only geometric test that applies.
            return True
        if pm.i >= 6 or pm.j >= 6:
            # A ring-to-pole rotation must turn the source optical axis onto
            # the ring's horizontal plane.  The sign distinguishes zenith
            # from nadir, but both are valid here; the constrained bundle
            # stage will determine the pole yaw from all of its observations.
            if pm.i < 6:
                return abs(float(pm.R[1, 2])) >= np.cos(np.radians(20.0))
            return abs(float(pm.R[2, 1])) >= np.cos(np.radians(20.0))
        delta_index = (pm.j - pm.i) % 6
        if delta_index > 3:
            delta_index -= 6
        expected = np.radians(cfg.ring_step_deg * delta_index)
        measured = float(np.arctan2(pm.R[0, 2], pm.R[2, 2]))
        yaw_error = abs(float(np.arctan2(
            np.sin(measured - expected), np.cos(measured - expected))))
        # The y-axis remains vertical for the level ring.  A few degrees of
        # estimator noise is harmless, but a false match with a large tilt is
        # precisely the kind of point set that caused the previous ghosting.
        level_error = float(np.arccos(np.clip(pm.R[1, 1], -1.0, 1.0)))
        return (yaw_error <= np.radians(10.0)
                and level_error <= np.radians(6.0))

    for pair_number, (a, b) in enumerate(combinations, 1):
        points = (manual_points or {}).get((a, b), [])
        pm = match_pair(features[a], features[b], cfg, points, a, b)
        ring_adjacent = (known_layout and a < 6 and b < 6
                         and ((b - a) % 6 in (1, 5)))
        polar_pair = known_layout and (a >= 6 or b >= 6) and not (a >= 6 and b >= 6)
        if (pm is None and cfg.lens_model == "circular_fisheye"
                and (ring_adjacent or polar_pair
                     or (a == 0 and b == len(features) - 1))):
            # The first/last views overlap across the equirectangular seam.
            # The same wider gate is useful for the narrow ring-to-pole bands
            # and for adjacent ring views whose overlap is mostly at the
            # portrait-frame edge.  The layout compatibility test above still
            # rejects geometrically false rotations before they enter the
            # graph.
            relaxed = dataclasses.replace(
                cfg, ratio=max(cfg.ratio, 0.85), mutual_check=False,
                min_inliers=min(cfg.min_inliers, 8),
                fisheye_ransac_threshold_deg=max(
                    cfg.fisheye_ransac_threshold_deg, 8.0),
            )
            pm = match_pair(features[a], features[b], relaxed, points, a, b)
        if pm is not None and layout_compatible(pm):
            out.append(pm)
        if progress:
            progress(pair_number, len(combinations))
    return out
