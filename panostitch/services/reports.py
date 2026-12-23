"""Pair diagnostics, control-point overlays and the stitch map."""
from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from ..config import StitchConfig
from ..image_io import imwrite
from ..matcher import PairMatch, lowe_matches, match_pair
from .storage import write_image


def _lowe_matches(bf: cv2.BFMatcher, src: np.ndarray, dst: np.ndarray,
                  ratio: float) -> Tuple[int, List[Tuple[int, int]]]:
    matches = bf.knnMatch(src, dst, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, n in matches
            if m.distance < ratio * n.distance]
    return len(matches), good


def _pair_report(fi: Any, fj: Any, cfg: StitchConfig,
                 manual_points: List[Tuple[float, float, float, float]] | None = None
                 ) -> Tuple[Dict[str, Any], List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
                            np.ndarray | None, PairMatch | None]:
    raw_i, fwd = lowe_matches(fi, fj, cfg, fi.index, fj.index)
    raw_j, bwd = lowe_matches(fj, fi, cfg, fj.index, fi.index)
    backward = dict(bwd)
    mutual = [(qi, ti) for qi, ti in fwd if backward.get(ti) == qi]
    manual = manual_points or []
    if cfg.lens_model == "circular_fisheye":
        pair = match_pair(fi, fj, cfg, manual)
        if (pair is None and len(mutual) >= 40
                and fi.index < 6 and fj.index < 6):
            # Thin overlaps between ring frames -- the frame that closes the
            # ring, in particular -- sit just under the ratio gate and then
            # cannot reach the inlier count.  One relaxed retry recovers them.
            # It is limited to ring frames: the same relaxation on the zenith
            # and nadir pairs loosened the polar solution (11.3 px against
            # 8.7 px) because a wide-angle pole pair can satisfy RANSAC
            # loosely while being geometrically poor.
            relaxed = copy.copy(cfg)
            relaxed.ratio = min(0.9, cfg.ratio + 0.12)
            relaxed.min_inliers = max(20, cfg.min_inliers // 2)
            pair = match_pair(fi, fj, relaxed, manual)
        if pair is None:
            points = [((float(fi.keypoints[q][0]), float(fi.keypoints[q][1])),
                       (float(fj.keypoints[t][0]), float(fj.keypoints[t][1])),
                       False) for q, t in mutual]
            points.extend([((p[0], p[1]), (p[2], p[3]), False)
                           for p in manual])
            return ({
                "i": fi.index, "j": fj.index,
                "keypoints_i": len(fi.keypoints),
                "keypoints_j": len(fj.keypoints), "raw_i": raw_i,
                "raw_j": raw_j, "lowe_i": len(fwd), "lowe_j": len(bwd),
                "mutual": len(mutual), "inliers": 0,
                "manual_points": len(manual), "confidence": 0.0,
                "status": "not verified", "verified": False,
            }, points, None, None)
        points = [(tuple(map(float, left)), tuple(map(float, right)), True)
                  for left, right in zip(pair.pts_i, pair.pts_j)]
        return ({
            "i": fi.index, "j": fj.index,
            "keypoints_i": len(fi.keypoints), "keypoints_j": len(fj.keypoints),
            "raw_i": raw_i, "raw_j": raw_j, "lowe_i": len(fwd),
            "lowe_j": len(bwd), "mutual": len(mutual),
            "inliers": len(pair.pts_i), "manual_points": len(manual),
            "confidence": pair.confidence, "status": "verified",
            "verified": True,
        }, points, pair.H, pair)
    required = (max(4, min(max(cfg.min_inliers, 4), len(manual)))
                if manual else max(cfg.min_inliers, 4))
    inlier_mask = np.zeros(len(mutual) + len(manual), dtype=bool)
    homography = None
    status = "too few mutual matches"
    confidence = 0.0
    if len(mutual) + len(manual) >= required:
        src = fj.keypoints[[t for _, t in mutual]].astype(np.float64)
        dst = fi.keypoints[[q for q, _ in mutual]].astype(np.float64)
        if manual:
            manual_arr = np.asarray(manual, dtype=np.float64).reshape(-1, 4)
            dst = np.vstack([dst, manual_arr[:, 0:2]])
            src = np.vstack([src, manual_arr[:, 2:4]])
        homography, mask = cv2.findHomography(
            src, dst, cv2.RANSAC, cfg.ransac_thresh_px,
            maxIters=2000, confidence=0.999)
        if mask is not None:
            inlier_mask = mask.ravel().astype(bool)
            n_in = int(inlier_mask.sum())
            confidence = n_in / (8.0 + 0.3 * (len(mutual) + len(manual)))
            manual_inliers = int(inlier_mask[len(mutual):].sum()) if manual else 0
            manual_override = manual_inliers >= cfg.manual_min_inliers
            if n_in < cfg.min_inliers and not manual_override:
                status = "too few RANSAC inliers"
            elif confidence < cfg.min_confidence and not manual_override:
                status = "confidence below threshold"
            else:
                status = "verified"
        else:
            status = "RANSAC failed"
    points = [((float(fi.keypoints[q][0]), float(fi.keypoints[q][1])),
               (float(fj.keypoints[t][0]), float(fj.keypoints[t][1])),
               bool(inlier_mask[k])) for k, (q, t) in enumerate(mutual)]
    points.extend([((p[0], p[1]), (p[2], p[3]),
                    bool(inlier_mask[len(mutual) + k]))
                   for k, p in enumerate(manual)])
    return ({
        "i": fi.index, "j": fj.index, "keypoints_i": len(fi.keypoints),
        "keypoints_j": len(fj.keypoints), "raw_i": raw_i, "raw_j": raw_j,
        "lowe_i": len(fwd), "lowe_j": len(bwd), "mutual": len(mutual),
        "inliers": int(inlier_mask.sum()), "manual_points": len(manual),
        "confidence": confidence,
        "status": status, "verified": status == "verified",
    }, points, homography, None)


def _save_overlay(images: List[np.ndarray], report: Dict[str, Any],
                  points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
                  path: Path) -> None:
    left, right = images[report["i"]], images[report["j"]]
    max_height, max_width = 900, 1800
    scale = min(1.0, max_height / max(left.shape[0], right.shape[0]),
                max_width / (left.shape[1] + right.shape[1]))
    if scale < 1:
        left = cv2.resize(left, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    canvas = np.zeros((max(left.shape[0], right.shape[0]),
                      left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]:] = right
    report["overlay_scale"] = scale
    report["overlay_left_width"] = left.shape[1]
    cv2.putText(canvas, f"{report['i'] + 1} -> {report['j'] + 1}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    chosen = np.arange(len(points))
    if len(chosen) > 160:
        chosen = np.linspace(0, len(points) - 1, 160).astype(int)
    for idx in chosen:
        (x1, y1), (x2, y2), inlier = points[int(idx)]
        p = (int(round(x1 * scale)), int(round(y1 * scale)))
        q = (int(round(x2 * scale + left.shape[1])), int(round(y2 * scale)))
        color = (50, 220, 80) if inlier else (50, 70, 235)
        cv2.line(canvas, p, q, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, color, -1)
        cv2.circle(canvas, q, 3, color, -1)
    write_image(path, canvas)


def _spaced_labels(report: dict, points: list, scale: float) -> list:
    """Thin only the overview labels, with a stable number on both images."""
    candidates = report.get("control_points") or _editor_control_payload(points)
    visible = []
    for number, point in enumerate(candidates, 1):
        pair = [point["left"], point["right"]]
        # Near the right edge a label flips to the left of its marker. Allow
        # space for two inward-facing tags, including their outlines.
        if any(abs(p[0] - q[0]) * scale < 88 and abs(p[1] - q[1]) * scale < 36
               for _, previous in visible for p, q in zip(pair, previous)):
            continue
        visible.append((number, pair))
    return visible


def _draw_point(view: np.ndarray, x: int, y: int, number: int) -> None:
    """Keep the matching tag inside its own half, away from the target."""
    height, width = view.shape[:2]
    label = str(number)
    color = [(188, 219, 134), (106, 243, 195), (141, 204, 255)][(number - 1) % 3]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.56, 1)
    text_x = x + 11 if x + tw + 16 < width else x - tw - 11
    text_x = min(max(4, text_x), max(4, width - tw - 5))
    text_y = min(max(th + 5, y + th // 2), max(th + 5, height - 6))
    ink = (17, 21, 19)
    cv2.rectangle(view, (text_x - 5, text_y - th - 5), (text_x + tw + 5, text_y + 5), ink, -1)
    cv2.rectangle(view, (text_x - 4, text_y - th - 4), (text_x + tw + 4, text_y + 4), color, -1)
    cv2.putText(view, label, (text_x, text_y), font, 0.56, ink, 1, cv2.LINE_AA)
    cv2.circle(view, (x, y), 7, ink, 2, cv2.LINE_AA)
    cv2.drawMarker(view, (x, y), color, cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)


def _save_control_points(images: List[np.ndarray], report: Dict[str, Any],
                         points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
                         path: Path) -> None:
    left, right = images[report["i"]], images[report["j"]]
    max_height, max_width = 900, 1800
    scale = min(1.0, max_height / max(left.shape[0], right.shape[0]),
                max_width / (left.shape[1] + right.shape[1]))
    if scale < 1:
        left = cv2.resize(left, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    left_width = left.shape[1]
    canvas = np.zeros((max(left.shape[0], right.shape[0]),
                      left_width + right.shape[1], 3), dtype=np.uint8)
    canvas[:left.shape[0], :left_width] = left
    canvas[:right.shape[0], left_width:] = right
    report["control_scale"] = scale
    report["control_left_width"] = left_width
    labels = _spaced_labels(report, points, scale)
    report["visible_labels"] = len(labels)
    sides = (canvas[:left.shape[0], :left_width], canvas[:right.shape[0], left_width:])
    for number, pair in labels:
        for view, (x, y) in zip(sides, pair):
            _draw_point(view, round(x * scale), round(y * scale), number)
    if labels:
        xs = [pair[0][0] * scale for _, pair in labels]
        xs += [left_width + pair[1][0] * scale for _, pair in labels]
        ys = [pair[0][1] * scale for _, pair in labels]
        ys += [pair[1][1] * scale for _, pair in labels]
        pad = max(32, round(0.18 * max(max(xs) - min(xs), max(ys) - min(ys))))
        x0 = max(0, int(min(xs) - pad))
        y0 = max(0, int(min(ys) - pad))
        x1 = min(canvas.shape[1], int(max(xs) + pad) + 1)
        y1 = min(canvas.shape[0], int(max(ys) + pad) + 1)
        canvas = canvas[y0:y1, x0:x1]
    write_image(path, canvas)


def _save_control_point_views(
        images: List[np.ndarray], report: Dict[str, Any],
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
        out_dir: Path) -> None:
    labels = _spaced_labels(report, points, report.get("control_scale", 1.0))
    for side, image_index in (("left", report["i"]), ("right", report["j"])):
        source = images[image_index]
        h0, w0 = source.shape[:2]
        # These views are shown at a few hundred pixels; drawing and encoding
        # them at 20 MP cost about 0.3 s each, four files per pair.
        scale = min(1.0, 1200.0 / max(h0, w0))
        if scale < 1.0:
            source = cv2.resize(source, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_AREA)
        view = source.copy()
        for number, pair in labels:
            x, y = pair[0 if side == "left" else 1]
            _draw_point(view, round(x * scale), round(y * scale), number)
        name = f"control_{side}_{report['i'] + 1}_{report['j'] + 1}.jpg"
        if not imwrite(out_dir / name, view, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise ValueError(
                f"Could not write the {side} control-point view to {out_dir}. "
                "The most common cause is a full disk.")
        report[f"control_{side}"] = name


def _save_warp_preview(images: List[np.ndarray], report: Dict[str, Any],
                       homography: np.ndarray | None, path: Path) -> None:
    left, right = images[report["i"]], images[report["j"]]
    height, width = left.shape[:2]
    factor = min(1.0, 1200.0 / max(*left.shape[:2], *right.shape[:2]))
    if factor < 1.0:
        # The homography maps original right pixels to original left pixels.
        # Undo the right preview scale, transform, then apply the left scale.
        def reduced(image):
            h, w = image.shape[:2]
            size = max(1, round(w * factor)), max(1, round(h * factor))
            scale = np.diag([size[0] / w, size[1] / h, 1.0])
            return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale

        left, left_scale = reduced(left)
        right, right_scale = reduced(right)
        height, width = left.shape[:2]
        if homography is not None:
            homography = left_scale @ homography @ np.linalg.inv(right_scale)
    if homography is None:
        preview = left.copy()
        cv2.putText(preview, "No homography available for this pair",
                    (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (40, 60, 235), 2, cv2.LINE_AA)
    else:
        warped = cv2.warpPerspective(right, homography, (width, height))
        valid = cv2.warpPerspective(
            np.full(right.shape[:2], 255, dtype=np.uint8),
            homography, (width, height)) > 0
        preview = left.copy()
        blended = cv2.addWeighted(left, 0.5, warped, 0.5, 0)
        preview[valid] = blended[valid]
        cv2.putText(preview, "left image + warped right image",
                    (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (50, 220, 80), 2, cv2.LINE_AA)
    cv2.putText(preview, f"{report['i'] + 1} -> {report['j'] + 1} | {report['status']}",
                (24, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    write_image(path, preview)


def _save_panorama_editor_overlay(panorama: np.ndarray,
                                  label_map: np.ndarray,
                                  path: Path) -> None:
    """Save a stitch-map inspection view without changing the pano itself."""
    if panorama.shape[:2] != label_map.shape[:2]:
        raise ValueError("Panorama and stitch-label dimensions do not match")
    # The seam map is diagnostic.  Drawing the labels and red ownership edges
    # at 112 MP made every preview spend tens of seconds at "Writing the preview
    # image…"; a 2400-pixel display map is plenty to read.
    if panorama.shape[1] > 2400:
        _scale = 2400.0 / panorama.shape[1]
        panorama = cv2.resize(
            panorama, (2400, max(1, int(round(panorama.shape[0] * _scale)))),
            interpolation=cv2.INTER_AREA)
        label_map = cv2.resize(
            label_map, (panorama.shape[1], panorama.shape[0]),
            interpolation=cv2.INTER_NEAREST)
    overlay = panorama.copy()
    valid = label_map >= 0
    edge = np.zeros(valid.shape, dtype=np.uint8)
    for shifted_valid, shifted_labels in (
        (np.roll(valid, 1, axis=1), np.roll(label_map, 1, axis=1)),
        (np.roll(valid, -1, axis=1), np.roll(label_map, -1, axis=1)),
        (np.roll(valid, 1, axis=0), np.roll(label_map, 1, axis=0)),
        (np.roll(valid, -1, axis=0), np.roll(label_map, -1, axis=0)),
    ):
        edge |= (valid & ((~shifted_valid) | (label_map != shifted_labels))).astype(np.uint8)
    height, width = label_map.shape
    # Keep the seam lines the same apparent width at every output size.  The
    # map is generated at the panorama's resolution; a fixed 2-pixel line is
    # usable on the 3323-pixel preview but vanishes when the 14958-pixel save
    # is fitted to the window.  Scale both the line and the labels with width.
    line_px = max(2, int(round(width / 900.0)))
    edge = cv2.dilate(edge, np.ones((line_px, line_px), dtype=np.uint8)) > 0
    overlay[edge] = (0, 0, 255)

    # One number per *section*, not per image.  A frame can own several
    # disconnected patches (the poles and the nadir make this common); the
    # old single circular-mean label left most of them unnumbered.
    base_scale = (max(0.55, min(1.25, height / 900.0))
                  * max(1.0, width / 3323.0))
    min_area = max(900, int(round(width * height * 0.00025)))
    for source_index in sorted(int(value) for value in np.unique(label_map)
                               if int(value) >= 0):
        region = (label_map == source_index).astype(np.uint8)
        count, comp, stats, _ = cv2.connectedComponentsWithStats(
            region, connectivity=8)
        for comp_id in range(1, count):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x0 = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y0 = int(stats[comp_id, cv2.CC_STAT_TOP])
            w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            local = (comp[y0:y0 + h, x0:x0 + w] == comp_id).astype(np.uint8)
            dist = cv2.distanceTransform(local, cv2.DIST_L2, 3)
            preferred = dist.copy()
            preferred[:int(h * 0.22)] = 0
            preferred[int(h * 0.78):] = 0
            if preferred.max() > 0:
                dist = preferred
            py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
            radius = float(dist[py, px])
            text = str(source_index + 1)
            # Shrink the label until it fits inside the section; skip a
            # section too thin to hold even a small number.
            scale = base_scale
            while scale >= 0.42:
                thickness = max(1, int(round(scale * 2)))
                (tw, th), baseline = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
                if radius * 2.0 >= max(tw + 16, th + baseline + 12):
                    break
                scale -= 0.12
            if scale < 0.42:
                continue
            x = x0 + int(px)
            y = y0 + int(py)
            x = max(tw + 6, min(width - 6, x))
            y = max(th + baseline + 6, min(height - 6, y))
            cv2.rectangle(overlay, (x - tw - 7, y - th - baseline - 5),
                          (x + 5, y + 4), (235, 235, 235), -1)
            cv2.putText(overlay, text, (x - tw, y - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30),
                        thickness, cv2.LINE_AA)
    if not imwrite(path, overlay, [cv2.IMWRITE_JPEG_QUALITY, 100]):
        raise ValueError(f"Could not write panorama stitch map: {path}")


def _editor_control_payload(
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]],
        manual_count: int = 0) -> List[Dict[str, Any]]:
    """Return the numbered correspondences needed by the browser editor."""
    entries = [(index, point) for index, point in enumerate(points) if point[2]]
    if not entries:
        entries = list(enumerate(points))
    manual_entries = list(enumerate(points))[-manual_count:] if manual_count else []
    chosen_indices = {index for index, _ in entries}
    for index, point in manual_entries:
        if index not in chosen_indices:
            entries.append((index, point))
            chosen_indices.add(index)
    if len(entries) > 80:
        mandatory = manual_entries
        required = {index for index, _ in mandatory}
        optional = [(index, point) for index, point in entries
                    if index not in required]
        slots = max(0, 80 - len(mandatory))
        if not slots:
            optional = []
        elif len(optional) > slots:
            # The old linspace selection followed descriptor order, which can
            # leave most displayed points in one textured area.  Sample the
            # overlap on a grid instead so the editor exposes points across
            # tiles, pillars, pots, and other useful geometry.
            grid_cols, grid_rows = 10, 8
            max_x = max((max(point[0][0], point[1][0])
                         for _, point in optional), default=1.0)
            max_y = max((max(point[0][1], point[1][1])
                         for _, point in optional), default=1.0)
            chosen_cells = set()
            sampled = []
            for index, point in optional:
                left, right, _ = point
                x = (left[0] + right[0]) * 0.5 / max(max_x, 1.0)
                y = (left[1] + right[1]) * 0.5 / max(max_y, 1.0)
                cell = (min(grid_cols - 1, max(0, int(x * grid_cols))),
                        min(grid_rows - 1, max(0, int(y * grid_rows))))
                if cell in chosen_cells:
                    continue
                chosen_cells.add(cell)
                sampled.append((index, point))
                if len(sampled) >= slots:
                    break
            if len(sampled) < slots:
                chosen = {index for index, _ in sampled}
                sampled.extend((index, point) for index, point in optional
                               if index not in chosen)
                sampled = sampled[:slots]
            optional = sampled
        entries = optional + mandatory
    payload: List[Dict[str, Any]] = []
    for _, ((left, right, inlier)) in entries:
        payload.append({
            "left": [float(left[0]), float(left[1])],
            "right": [float(right[0]), float(right[1])],
            "inlier": bool(inlier),
        })
    return payload


def _reports_from_layout(existing: List[Dict[str, Any]], result: Any,
                         manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]
                         ) -> List[Dict[str, Any]]:
    """Refresh editor correspondences from an optimizer-only stitch run.

    This deliberately does not create overlay or panorama images.  Existing
    artifact names are retained so the visual pair browser keeps working,
    while the point coordinates and optimizer statistics reflect the new
    camera layout.
    """
    old_by_pair = {(int(report.get("i", -1)), int(report.get("j", -1))): report
                   for report in existing}
    pair_by_key = {(pair.i, pair.j): pair for pair in result.pairs}
    # Only show pairs the matcher actually attempted.  Pairs with no possible
    # overlap (1 with 4, zenith with nadir) are skipped by the geometry-aware
    # candidate set, and listing them as empty "control point" rows implied
    # the user should act on something that cannot exist.
    attempted = set(getattr(result, "attempted_pairs", None) or [])
    skipped = 0
    reports: List[Dict[str, Any]] = []
    for a, b in itertools.combinations(range(len(result.features)), 2):
        key = (a, b)
        manual_here = manual_points.get(key)
        pair_here = pair_by_key.get(key)
        if pair_here is None and not manual_here:
            # Nothing to inspect and nothing to place: an unmatched pair is
            # either geometrically impossible or failed verification.  Both
            # are noise in a control-point list, so count and drop them.
            skipped += 1
            continue
        old = dict(old_by_pair.get(key) or {})
        manual = manual_here or []
        pair = pair_here
        base = {
            "i": a, "j": b,
            "keypoints_i": len(result.features[a].keypoints),
            "keypoints_j": len(result.features[b].keypoints),
            "raw_i": old.get("raw_i", 0), "raw_j": old.get("raw_j", 0),
            "lowe_i": old.get("lowe_i", 0), "lowe_j": old.get("lowe_j", 0),
            "mutual": old.get("mutual", 0),
            "manual_points": len(manual),
            "inliers": len(pair.pts_i) if pair is not None else 0,
            "confidence": float(pair.confidence) if pair is not None else 0.0,
            "status": "verified" if pair is not None else "not verified",
            "verified": pair is not None,
        }
        base.update({name: old[name] for name in
                     ("overlay", "control", "warp", "control_left", "control_right",
                      "overlay_scale", "overlay_left_width", "control_scale",
                      "control_left_width") if name in old})
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]] = []
        if pair is not None:
            points.extend(
                [((float(left[0]), float(left[1])),
                  (float(right[0]), float(right[1])), True)
                 for left, right in zip(pair.pts_i, pair.pts_j)]
            )
        for value in manual:
            candidate = ((float(value[0]), float(value[1])),
                         (float(value[2]), float(value[3])), True)
            duplicate = any(
                np.hypot(point[0][0] - candidate[0][0],
                         point[0][1] - candidate[0][1]) < 1.0
                and np.hypot(point[1][0] - candidate[1][0],
                            point[1][1] - candidate[1][1]) < 1.0
                for point in points
            )
            if not duplicate:
                points.append(candidate)
        base["control_points"] = _editor_control_payload(points, len(manual))
        reports.append(base)
    return reports


def _reports_from_selected_pair(
        existing: List[Dict[str, Any]], result: Any,
        selected_pair: Tuple[int, int],
        manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]
        ) -> List[Dict[str, Any]]:
    """Replace only one pair report after a pair-only optimizer pass."""
    a, b = sorted(selected_pair)
    old_by_pair = {(int(report.get("i", -1)), int(report.get("j", -1))): report
                   for report in existing}
    old = dict(old_by_pair.get((a, b)) or {})
    pair = next((item for item in result.pairs if item.i == 0 and item.j == 1), None)
    if pair is None:
        raise ValueError("The selected image pair could not be recalibrated.")
    points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]] = [
        ((float(left[0]), float(left[1])),
         (float(right[0]), float(right[1])), True)
        for left, right in zip(pair.pts_i, pair.pts_j)
    ]
    manual = manual_points.get((a, b), [])
    for value in manual:
        candidate = ((float(value[0]), float(value[1])),
                     (float(value[2]), float(value[3])), True)
        duplicate = any(
            np.hypot(point[0][0] - candidate[0][0],
                     point[0][1] - candidate[0][1]) < 1.0
            and np.hypot(point[1][0] - candidate[1][0],
                        point[1][1] - candidate[1][1]) < 1.0
            for point in points
        )
        if not duplicate:
            points.append(candidate)
    updated = dict(old)
    updated["has_overlay"] = old.get("has_overlay", bool(old.get("verified") and old.get("control")))
    updated["refined"] = True
    updated.update({
        "i": a, "j": b,
        "keypoints_i": len(result.features[0].keypoints),
        "keypoints_j": len(result.features[1].keypoints),
        "manual_points": len(manual),
        "inliers": len(pair.pts_i),
        "confidence": float(pair.confidence),
        "status": "verified",
        "verified": True,
        "control_points": _editor_control_payload(points, len(manual)),
    })
    reports = [updated if (int(report.get("i", -1)), int(report.get("j", -1))) == (a, b)
               else report for report in existing]
    if not any((int(report.get("i", -1)), int(report.get("j", -1))) == (a, b)
               for report in existing):
        reports.append(updated)
    return reports


def _reports_from_global_result(
        existing: List[Dict[str, Any]], result: Any,
        manual_points: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]
        ) -> List[Dict[str, Any]]:
    """Refresh the pair reports after a full global realignment."""
    old_by_pair = {(int(report.get("i", -1)), int(report.get("j", -1))): report
                   for report in existing}
    reports = [dict(report) for report in existing]
    updated_by_pair: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for pair in result.pairs:
        a, b = sorted((int(pair.i), int(pair.j)))
        points: List[Tuple[Tuple[float, float], Tuple[float, float], bool]] = [
            ((float(left[0]), float(left[1])),
             (float(right[0]), float(right[1])), True)
            for left, right in zip(pair.pts_i, pair.pts_j)
        ]
        manual = manual_points.get((a, b), [])
        for value in manual:
            candidate = ((float(value[0]), float(value[1])),
                         (float(value[2]), float(value[3])), True)
            duplicate = any(
                np.hypot(point[0][0] - candidate[0][0],
                         point[0][1] - candidate[0][1]) < 1.0
                and np.hypot(point[1][0] - candidate[1][0],
                             point[1][1] - candidate[1][1]) < 1.0
                for point in points
            )
            if not duplicate:
                points.append(candidate)
        old = dict(old_by_pair.get((a, b)) or {})
        old["has_overlay"] = old.get("has_overlay", bool(old.get("verified") and old.get("control")))
        old["refined"] = True
        old.update({
            "i": a, "j": b,
            "keypoints_i": len(result.features[a].keypoints),
            "keypoints_j": len(result.features[b].keypoints),
            "manual_points": len(manual),
            "inliers": len(pair.pts_i),
            "confidence": float(pair.confidence),
            "status": "verified",
            "verified": True,
            "control_points": _editor_control_payload(points, len(manual)),
        })
        updated_by_pair[(a, b)] = old
    for index, report in enumerate(reports):
        key = (int(report.get("i", -1)), int(report.get("j", -1)))
        if key in updated_by_pair:
            reports[index] = updated_by_pair[key]
    return reports
