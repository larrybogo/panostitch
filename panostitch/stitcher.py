from __future__ import annotations

import copy
import dataclasses
import itertools
import multiprocessing
import tempfile
import shutil
import math
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .bundle_adjust import BAReport, bundle_adjust
from .camera import Camera, initialize_cameras
from .config import StitchConfig
from .image_io import imwrite
from .detector import ImageFeatures, detect_features
from .diagnostics import (StageTimer, save_band_images, save_camera_layout,
                          save_error_histogram, save_inlier_matches,
                          save_match_graph, save_mean_overlay,
                          save_seam_labels)
from .gain_compensate import (apply_gain, compute_gains,
                              compute_gains_from_pairs)
from .masks import build_masks, resize_mask
from .match_graph import PanoramaTopology, build_topology
from .offsets import estimate_offsets
from .matcher import PairMatch, candidate_pairs, match_all_pairs
from .multiband_blend import blend
from .fisheye import pixels_to_rays
from .project import (WarpedImage, _rays_from_uv, scaled_camera,
                      unwrap_longitudes, warp_image,
                      warp_radius_map)
from .seam_find import find_seams
from .tone_mapping import apply_tone_mapping
from .vignetting import (apply_vignetting, estimate_vignetting,
                         estimate_vignetting_from_pairs)
from .wave_correct import wave_correct


@dataclasses.dataclass
class StitchResult:
    panorama: np.ndarray
    corner: tuple
    label_map: np.ndarray
    cameras: Dict[int, Camera]
    cameras_init: Dict[int, Camera]
    features: List[ImageFeatures]
    pairs: List[PairMatch]
    topology: PanoramaTopology
    ba_report: BAReport
    surface_scale: float
    timer: StageTimer
    coverage_warnings: List[int] = dataclasses.field(default_factory=list)
    coverage_pixels: Dict[int, int] = dataclasses.field(default_factory=dict)
    # Raw warped inputs used to redraw the panorama when only live rendering
    # settings change.  This intentionally stays in memory; it is not part of
    # the JSON recovery checkpoint.
    render_cache: Dict[str, object] | None = dataclasses.field(
        default=None, repr=False)
    # Pairs the matcher was asked to verify, so the UI can distinguish "no
    # overlap, never attempted" from "attempted and failed".
    attempted_pairs: List[Tuple[int, int]] = dataclasses.field(default_factory=list)


def alignment_quality(report: BAReport, cameras: Dict[int, Camera]) -> tuple[bool, float]:
    """Return whether the global camera fit is good enough to save.

    A preview remains useful when this test fails: it lets the user inspect
    the actual failure and add control points.  The GUI uses this result to
    keep final saving disabled until the alignment is trustworthy.
    """
    focal_scale = float(np.median([camera.focal for camera in cameras.values()]))
    residual_limit = max(18.0, 0.01 * focal_scale)
    return (bool(np.isfinite(report.rms_after)
                 and report.rms_after <= residual_limit), residual_limit)


def _gain_signature(cfg: StitchConfig) -> tuple:
    """Identify the per-image gain settings a cached render was made with."""
    values = getattr(cfg, "image_exposure_ev", None) or {}
    ev = tuple(sorted((str(key), round(float(value), 4))
                      for key, value in values.items()))
    return (ev, bool(cfg.exposure_compensation), bool(cfg.white_balance),
            round(float(cfg.gain_sigma_g), 4))


def _auto_gain_signature(cfg: StitchConfig) -> tuple:
    """The automatic-solve inputs, excluding the manual per-image EV offsets.

    The manual sliders live outside the automatic gain solve: they multiply
    the automatic gain.  Keeping them out of this signature lets a cached
    pair-based solve be reused while a slider moves.
    """
    return (bool(cfg.exposure_compensation), bool(cfg.white_balance),
            round(float(cfg.gain_sigma_g), 4))


def _manual_ev(cfg: StitchConfig, index: int) -> float:
    values = getattr(cfg, "image_exposure_ev", None) or {}
    return float(values.get(index, values.get(str(index), 0.0)) or 0.0)


def _known_capture_layout(cfg: StitchConfig, cameras: Dict[int, Camera]) -> bool:
    return (cfg.capture_layout == "ring6_zenith_nadir"
            and (set(cameras) == set(range(6))
                 or set(cameras) == set(range(8))))


def _force_polar_caps(comp_warps: List[WarpedImage],
                      seam_masks: Dict[int, np.ndarray],
                      scale: float) -> None:
    """Make the labelled zenith and nadir own the true polar caps.

    Seam finding is appearance-driven. In this capture, the six horizontal
    views can claim almost all of the seam mask from the polar views, leaving
    black caps even though images 7 and 8 technically matched. The polar
    camera geometry is known, so above/below 60 degrees we explicitly give
    ownership to the corresponding polar image. The boundary leaves an
    overlap band for blending.
    """
    by_index = {warped.index: warped for warped in comp_warps}
    if 6 not in by_index or 7 not in by_index:
        return
    cap_angle = np.deg2rad(60.0)
    for index, upper in ((6, True), (7, False)):
        polar_warp = by_index[index]
        polar_height, polar_width = polar_warp.mask.shape
        polar_rows = (np.arange(
            polar_warp.corner[1], polar_warp.corner[1] + polar_height,
            dtype=np.float64) / max(scale, 1e-12))
        polar_latitude = -polar_rows[:, None]
        polar_region = ((polar_latitude >= cap_angle) if upper else
                        (polar_latitude <= -cap_angle))
        polar_region = np.broadcast_to(polar_region,
                                       (polar_height, polar_width))
        polar_valid = polar_region & (polar_warp.mask > 0)
        if not polar_valid.any():
            continue

        for ring_index in range(6):
            ring_warp = by_index.get(ring_index)
            ring_mask = seam_masks.get(ring_index)
            if ring_warp is None or ring_mask is None:
                continue
            ring_height, ring_width = ring_mask.shape
            ring_rows = (np.arange(
                ring_warp.corner[1], ring_warp.corner[1] + ring_height,
                dtype=np.float64) / max(scale, 1e-12))
            ring_latitude = -ring_rows[:, None]
            ring_region = ((ring_latitude >= cap_angle) if upper else
                           (ring_latitude <= -cap_angle))
            ring_region = np.broadcast_to(ring_region,
                                          (ring_height, ring_width))
            ring_mask[ring_region] = 0
        seam_masks[index][polar_valid] = 255


def _close_pole_rows(pano: np.ndarray, label: np.ndarray,
                     max_rows: int | None = None) -> None:
    """Fill uncovered pixels within a few rows of either pole.

    The projection rounds a row or two past the canvas, and where the polar
    frames also stop short the result is a black cap -- often only in the
    middle columns, so a whole-row test misses it entirely.  Walking outward
    from the pole, each black pixel copies the last covered row *in its own
    column*.  That is exact at the pole, where every longitude converges to a
    single point, and a bounded stretch at most a couple of degrees away.
    """
    height = pano.shape[0]
    if max_rows is None:
        # The gap is angular, so the number of rows it occupies scales with
        # the panorama height: about 1.3% of it.
        max_rows = max(8, int(round(height * 0.030)))
    if height < 4 or max_rows < 1:
        return
    black = pano.sum(axis=2) == 0
    width = pano.shape[1]

    def walk(rows):
        source = np.full(width, -1, np.int32)
        for row in rows:
            free = black[row]
            if source.size and (source >= 0).any():
                fill = free & (source >= 0)
                if fill.any():
                    columns = np.flatnonzero(fill)
                    pano[row, columns] = pano[source[fill], columns]
                    label[row, columns] = label[source[fill], columns]
            covered = ~free
            source[covered] = row

    walk(range(min(max_rows, height) - 1, -1, -1))                      # top
    walk(range(max(height - max_rows, 0), height))                      # bottom


def _connected(num_images: int, pairs: List[PairMatch]) -> bool:
    """True when every image belongs to one verified component."""
    parent = list(range(num_images))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in pairs:
        a, b = find(pair.i), find(pair.j)
        if a != b:
            parent[a] = b
    return len({find(i) for i in range(num_images)}) == 1


def _scale_correction(correction: np.ndarray, factor: float) -> np.ndarray:
    """A pinhole correction is scale invariant; keep the call sites uniform."""
    return correction


def estimate_patch_corrections(cameras, topo, scale, surface, theta_c,
                               patch_start, correction_points=None):
    """Fit a projective panorama correction for each hand-held patch.

    The patch is not rotated about the panohead centre; it is carried and
    tilted over a close floor.  Rotation alone leaves tens of pixels of plane
    parallax even with the reference's own control points.  For each patch, its
    verified correspondences give (panorama u,v) in the other cameras and
    (camera u,v) in the patch; a homography supplies the missing
    plane/translation term.  The ring and poles are frozen.
    """
    corrections = {}
    # The nadir pair and the patch share the floor plane; correcting only the
    # patch leaves it referenced to pole poses that carry the same plane
    # error.  Fit each near-pole frame against the frozen ring.
    for index in [key for key in cameras if key >= 6]:
        camera = cameras[index]
        sources = []
        destinations = []
        for (a, b), pair in topo.edges.items():
            if index not in (a, b):
                continue
            other = b if a == index else a
            # Never use the hand-held patch as a reference for another
            # correction; the ring and the pole frames are the fixed evidence.
            if other >= patch_start:
                continue
            patch_points = pair.pts_i if a == index else pair.pts_j
            other_points = pair.pts_j if a == index else pair.pts_i
            supplied = (correction_points or {}).get((min(a, b), max(a, b)))
            if supplied:
                # Use the supplied correspondences for the correction only;
                # the solve and ownership remain the automatic result.
                values = np.asarray(supplied, dtype=np.float64)
                if a == index:
                    patch_points = values[:, 0:2]
                    other_points = values[:, 2:4]
                else:
                    patch_points = values[:, 2:4]
                    other_points = values[:, 0:2]
            patch_rays, valid_patch = pixels_to_rays(
                patch_points, camera.size, camera.focal, camera.center,
                camera.fisheye_factor, camera.fisheye_distortion,
                camera.fisheye_crop_radius)
            other_camera = cameras[other]
            other_rays, valid_other = pixels_to_rays(
                other_points, other_camera.size, other_camera.focal,
                other_camera.center, other_camera.fisheye_factor,
                other_camera.fisheye_distortion,
                other_camera.fisheye_crop_radius)
            keep = valid_patch & valid_other
            if int(keep.sum()) < 4:
                continue
            patch_q = patch_rays[keep]
            patch_q = patch_q[:, :2] / np.where(
                np.abs(patch_q[:, 2:3]) > 1e-9, patch_q[:, 2:3], 1.0)
            other_world = other_rays[keep] @ other_camera.R.T
            reference = other_world @ camera.R
            reference = reference[:, :2] / np.where(
                np.abs(reference[:, 2:3]) > 1e-9, reference[:, 2:3], 1.0)
            destinations.append(patch_q)
            sources.append(reference)
        if not sources:
            continue
        source = np.vstack(sources)
        destination = np.vstack(destinations)
        if len(source) < 8:
            continue
        correction, inliers = cv2.findHomography(
            source, destination, cv2.RANSAC, 0.02)
        if correction is None or inliers is None:
            continue
        if int(inliers.sum()) >= 6:
            corrections[int(index)] = correction
    return corrections


def _patch_footprint(indices, images, cameras, cfg, scale_full, theta_c,
                     pole_offsets, warps,
                     corrections=None) -> List[Tuple[Tuple[int, int],
                                                     np.ndarray]]:
    """The panohead hole: the nadir frames' coverage before and after masking.

    The masks on the two nadir frames remove the panohead.  What they remove
    is the only area a hand-held patch is meant to fill: warp those frames
    once more without their painted masks and subtract the masked coverage.
    Both warps share the camera, scale, longitude and pole offset, so their
    corners coincide and the difference is exactly the masked region.
    """
    masked = {warped.index: warped for warped in warps}
    footprint = []
    for index in indices:
        warped = masked.get(index)
        if warped is None or index not in cameras:
            continue
        image = images[index]
        height, width = image.shape[:2]
        factor = min(1.0, math.sqrt(cfg.seam_megapix * 1e6
                                    / (width * height)))
        small = (cv2.resize(image, None, fx=factor, fy=factor,
                            interpolation=cv2.INTER_AREA)
                 if factor < 1 else image)
        camera = scaled_camera(cameras[index], small.shape[1] / width)
        offset = pole_offsets.get(index, (0.0, 0.0))
        correction = (corrections or {}).get(index)
        before = warp_image(
            small, camera, scale_full * factor, cfg.surface, theta_c[index],
            source_mask=None,
            shift=(offset[0] * factor, offset[1] * factor),
            correction=(_scale_correction(correction, factor)
                        if correction is not None else None))
        hole = (before.mask > 0) & ~(warped.mask > 0)
        if hole.any():
            footprint.append((before.corner, hole))
    return footprint


# The ring sees down to about 65 degrees below the horizon; the nadir pair is
# only needed below that, where the ring has no coverage.  A flat 43-degree cap
# (the highest point of the panohead arm) also caught scene at 45-60 degrees,
# such as the plant pot, and handed it to a lens that sees it from above.
NADIR_CAP_DEG = 62.0
# The zenith cap stays at the measured footprint edge: the ceiling is scene the
# ring sees at its upper edge, and the zenith fills the hole above it.
ZENITH_CAP_DEG = 43.0


def _polar_cap_rows(images, cfg, scale_full) -> Dict[int, Tuple[float, str]]:
    """Panorama row beyond which a polar frame may not own pixels.

    The photographer's model for this rig is explicit: images 1-6, the ring,
    own the scene; image 7 fills the zenith cap; images 8-9 fill the nadir cap;
    image 10 fills the panohead footprint.  A polar frame that steals a sofa
    slat is not adding detail, it is replacing a frame that saw it face-on.

    The cap is the measured edge of the panohead footprint, 43 degrees from the
    horizon.  Ring frames own the band between the two caps.
    """
    rows: Dict[int, Tuple[float, str]] = {}
    for index, direction in ((6, "below"), (7, "above"), (8, "above")):
        if index < 0 or index >= len(images):
            continue
        height, width = images[index].shape[:2]
        factor = min(1.0, math.sqrt(cfg.seam_megapix * 1e6
                                    / (width * height)))
        cap_deg = ZENITH_CAP_DEG if direction == "below" else NADIR_CAP_DEG
        angle = math.radians(cap_deg) * scale_full * factor
        # "above" keeps the row and everything below it (nadir); "below" keeps
        # the row and everything above it (zenith).
        rows[index] = (angle if direction == "above" else -angle, direction)
    return rows


def _cap_polar_warps(mains: List[WarpedImage],
                     polar_caps: Dict[int, Tuple[float, str]]
                     ) -> List[WarpedImage]:
    """Copies of the main warps with polar ownership clipped at their cap."""
    if not polar_caps:
        return mains
    capped = []
    for warped in mains:
        cap = polar_caps.get(warped.index)
        if cap is None:
            capped.append(warped)
            continue
        row, direction = cap
        mask = warped.mask.copy()
        rows = warped.corner[1] + np.arange(mask.shape[0])
        if direction == "above":
            mask[rows < row] = 0
        else:
            mask[rows > row] = 0
        capped.append(dataclasses.replace(warped, mask=mask))
    return capped


def _axis_angles(warped: WarpedImage, camera: Camera, scale: float,
                 surface: str) -> np.ndarray:
    """Angle, in degrees, between each warped pixel and the lens axis.

    This is the geometry the seam cut was missing: the frame that sees a
    surface closest to its own optical axis is the one with the least
    stretch, and it should not lose that surface to a frame seeing it at the
    edge of its lens merely because the pair happened to match there.
    """
    height, width = warped.mask.shape
    gx, gy = np.meshgrid(
        np.arange(width, dtype=np.float64) + warped.corner[0],
        np.arange(height, dtype=np.float64) + warped.corner[1])
    rays = _rays_from_uv(gx.ravel(), gy.ravel(), scale, surface)
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    axis = np.asarray(camera.R, dtype=np.float64) @ np.array([0.0, 0.0, 1.0])
    angle = np.degrees(np.arccos(np.clip(rays @ axis, -1.0, 1.0)))
    return angle.reshape(height, width).astype(np.float32)


def _assign_patches(warps: List[WarpedImage], seam_masks: Dict[int, np.ndarray],
                    patch_start: int = 9,
                    footprint=None) -> None:
    """Let patch images fill only the holes nothing else owns.

    A patch frame is hand-held: it is not the right geometry to own a large
    area of floor, but it is exactly right for the region the masks removed
    (the tripod footprint).  Ownership is decided by the rig images first and
    the patch is only allowed into what remains uncovered.

    ``footprint`` is that removed region, as ``(corner, mask)`` pairs from
    :func:`_patch_footprint`.  A patch may claim only inside it; a hand-held
    frame otherwise fills any pixel the rig left uncovered, which is how it
    used to climb the back of the sofa.  ``None`` keeps the old rule for
    captures with no masks on the nadir frames.
    """
    patches = [warped for warped in warps if warped.index >= patch_start]
    if not patches:
        return
    mains = [warped for warped in warps if warped.index < patch_start]
    if not mains:
        return
    x0 = min(warped.corner[0] for warped in warps)
    y0 = min(warped.corner[1] for warped in warps)
    x1 = max(warped.corner[0] + warped.mask.shape[1] for warped in warps)
    y1 = max(warped.corner[1] + warped.mask.shape[0] for warped in warps)
    owned = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for warped in mains:
        mask = seam_masks.get(warped.index)
        if mask is None:
            continue
        gx, gy = warped.corner[0] - x0, warped.corner[1] - y0
        hh, ww = mask.shape
        owned[gy:gy + hh, gx:gx + ww] |= mask > 0
    allowed = None
    if footprint:
        allowed = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        for corner, mask in footprint:
            gx, gy = corner[0] - x0, corner[1] - y0
            hh, ww = mask.shape
            allowed[gy:gy + hh, gx:gx + ww] |= mask
    for warped in patches:
        gx, gy = warped.corner[0] - x0, warped.corner[1] - y0
        hh, ww = warped.mask.shape
        region = owned[gy:gy + hh, gx:gx + ww]
        filled = (warped.mask > 0) & ~region
        if allowed is not None:
            filled &= allowed[gy:gy + hh, gx:gx + ww]
        seam_masks[warped.index] = (filled.astype(np.uint8) * 255)
        region |= filled


def dump_warp_masks(cfg, warps) -> None:
    """Write each warp's validity mask for post-mortem analysis.

    When a region of the panorama comes out black the only question that
    matters is whether any image was valid there, and which one.  These masks
    answer it directly instead of being inferred from final pixels.
    """
    try:
        os.makedirs(cfg.diag_dir, exist_ok=True)
        for warped in warps:
            imwrite(
                os.path.join(cfg.diag_dir, f"warp_{warped.index + 1:02d}.png"),
                (warped.mask > 0).astype(np.uint8) * 255)
            with open(os.path.join(cfg.diag_dir,
                                   f"warp_{warped.index + 1:02d}.txt"), "w") as handle:
                handle.write(f"{warped.corner[0]} {warped.corner[1]} "
                             f"{warped.image.shape[1]} {warped.image.shape[0]}\n")
    except Exception as exc:
        print("warp dump failed:", type(exc).__name__, exc)


def pano_probe_shape(warps) -> tuple:
    """Canvas size spanned by a list of warped images."""
    x0 = min(w.corner[0] for w in warps)
    y0 = min(w.corner[1] for w in warps)
    x1 = max(w.corner[0] + w.image.shape[1] for w in warps)
    y1 = max(w.corner[1] + w.image.shape[0] for w in warps)
    return (y1 - y0, x1 - x0)


# Shared with forked warp workers.  Set in the parent immediately before the
# pool is created, so children inherit the arrays copy-on-write.
_WARP_CONTEXT: dict = {}


def _peak_memory_mb() -> float:
    """Peak resident memory of this process, in MB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _physical_cores() -> int:
    """Count real cores, not hyperthreads.

    Warping is memory-bandwidth-bound, so extra logical CPUs of a hyperthreaded
    pair add little; using the physical count avoids spawning workers that
    compete for the same bandwidth and RAM.
    """
    try:
        pairs = set()
        base = "/sys/devices/system/cpu"
        for entry in os.listdir(base):
            if not entry.startswith("cpu") or not entry[3:].isdigit():
                continue
            topo = os.path.join(base, entry, "topology")
            try:
                with open(os.path.join(topo, "physical_package_id")) as handle:
                    package = handle.read().strip()
                with open(os.path.join(topo, "core_id")) as handle:
                    core = handle.read().strip()
            except OSError:
                continue
            pairs.add((package, core))
        return max(1, len(pairs))
    except OSError:
        return max(1, os.cpu_count() or 1)


def _warp_task(idx: int):
    context = _WARP_CONTEXT
    img = context["images"][idx]
    cameras = context["cameras"]
    cfg = context["cfg"]
    scale_full = context["scale_full"]
    theta_c = context["theta_c"]
    offsets = context["pole_offsets"]
    mask_arrays = context["mask_arrays"]

    h, w = img.shape[:2]
    factor = 1.0
    if cfg.compose_megapix > 0:
        factor = min(1.0, math.sqrt(cfg.compose_megapix * 1e6 / (w * h)))
    big = (cv2.resize(img, None, fx=factor, fy=factor,
                      interpolation=cv2.INTER_AREA) if factor < 1 else img)
    camera = scaled_camera(cameras[idx], big.shape[1] / w)
    offset = offsets.get(idx, (0.0, 0.0))
    corrections = context.get("corrections", {})
    correction = (corrections.get(idx) if isinstance(corrections, dict)
                  else None)
    warped = warp_image(
        big, camera, scale_full * factor, cfg.surface, theta_c[idx],
        source_mask=(resize_mask(mask_arrays[idx],
                                 (big.shape[1], big.shape[0]))
                     if idx in mask_arrays else None),
        shift=(offset[0] * factor, offset[1] * factor),
        correction=(_scale_correction(correction, factor)
                    if correction is not None else None))
    folder = context["folder"]
    np.save(os.path.join(folder, f"image_{idx}.npy"), warped.image)
    np.save(os.path.join(folder, f"mask_{idx}.npy"), warped.mask)
    return idx, factor, tuple(warped.corner)


def _warp_in_processes(indices, images, cameras, cfg, scale_full, theta_c,
                       pole_offsets, mask_arrays, workers, corrections=None):
    """Warp frames in parallel using forked workers.

    Each worker writes its result into /dev/shm and the parent maps it back, so
    no large array is ever pickled.  Returns the same (factor, WarpedImage)
    pairs the serial path produces, or an empty list if parallelism is not
    available on this platform.
    """
    global _WARP_CONTEXT
    try:
        context = multiprocessing.get_context("fork")
    except ValueError:
        return []
    folder = tempfile.mkdtemp(prefix="panostitch-warps-", dir="/dev/shm")
    _WARP_CONTEXT = {
        "images": images, "cameras": cameras, "cfg": cfg,
        "scale_full": scale_full, "theta_c": theta_c,
        "pole_offsets": pole_offsets, "mask_arrays": mask_arrays,
        "corrections": corrections or {},
        "folder": folder,
    }
    try:
        with context.Pool(processes=workers) as pool:
            done = pool.map(_warp_task, list(indices))
        results = []
        for idx, factor, corner in done:
            image = np.load(os.path.join(folder, f"image_{idx}.npy"),
                            mmap_mode="r")
            mask = np.load(os.path.join(folder, f"mask_{idx}.npy"),
                           mmap_mode="r")
            results.append((factor, WarpedImage(index=idx, corner=corner,
                                                image=image, mask=mask)))
        return results
    except Exception as exc:  # pragma: no cover - diagnostic path
        import sys as _sys
        print(f"[warp] parallel path unavailable: {exc}", file=_sys.stderr)
        return []
    finally:
        _WARP_CONTEXT = {}
        shutil.rmtree(folder, ignore_errors=True)


class PanoStitcher:
    def __init__(self, cfg: Optional[StitchConfig] = None):
        self.cfg = (cfg or StitchConfig()).validate()

    def stitch(self, images: List[np.ndarray], manual_points=None,
               optimize: bool = True,
               render: bool = True,
               progress: Callable[[int, str], None] | None = None,
               require_all_images: bool = False,
               strict_alignment: bool = False,
               mask_polygons=None,
               mask_images=None,
               features=None,
               pairs=None,
               cancel_check=None,
               correction_points=None) -> StitchResult:
        cfg = self.cfg
        timer = StageTimer()
        diag = cfg.save_diagnostics and optimize
        def notify(percent: int, message: str) -> None:
            if progress:
                progress(max(0, min(100, int(percent))), message)
        if diag:
            os.makedirs(cfg.diag_dir, exist_ok=True)

        sizes = [image.shape[1::-1] for image in images]
        mask_arrays = build_masks(mask_polygons, sizes)
        for index, painted in (mask_images or {}).items():
            painted = np.asarray(painted, dtype=bool)
            if painted.ndim == 3:
                painted = painted.any(axis=2)
            mask_arrays[int(index)] = resize_mask(painted, sizes[int(index)])

        with timer.stage("1 detect"):
            if features is None:
                notify(2, "Detecting features")
                features = detect_features(
                    images, cfg,
                    lambda done, total: notify(
                        2 + int(18 * done / max(total, 1)),
                        f"Detecting features ({done}/{total})"),
                    manual_points=manual_points,
                    masks=mask_arrays,
                )

        with timer.stage("2 match"):
            notify(22, "Matching image pairs")
            candidates = candidate_pairs(len(images), cfg.capture_layout)
            attempted = (list(candidates) if candidates is not None
                         else list(itertools.combinations(range(len(images)), 2)))
            if pairs is None:
                pairs = match_all_pairs(
                    features, cfg, manual_points,
                    lambda done, total: notify(
                        22 + int(23 * done / max(total, 1)),
                        f"Matching image pairs ({done}/{total})"),
                    candidates=candidates,
                )
            if pairs is None and candidates is not None and not _connected(len(images), pairs):
                # A pruned graph that does not span every image is worse than
                # a slow one: fall back to the full set before giving up.
                notify(45, "Re-checking pairs outside the expected layout")
                pairs = match_all_pairs(features, cfg, manual_points)
                attempted = list(itertools.combinations(range(len(images)), 2))

        with timer.stage("3 topology"):
            notify(47, "Building the overlap graph")
            topo = build_topology(
                len(images), pairs, require_all=require_all_images)

        with timer.stage("4 camera init"):
            notify(50, "Initializing camera poses")
            cameras = initialize_cameras(features, topo, cfg)
        cameras_init = copy.deepcopy(cameras)

        with timer.stage("5 bundle adjust" if optimize else "5 initial cameras"):
            notify(54, "Optimizing camera poses" if optimize else "Preparing initial camera poses")
            if optimize:
                report = bundle_adjust(cameras, topo, cfg)
            else:
                report = BAReport(
                    rms_before=0.0, rms_after=0.0,
                    mean_before=0.0, mean_after=0.0,
                    iterations=0,
                    residual_norms_before=np.zeros(0, dtype=np.float64),
                    residual_norms_after=np.zeros(0, dtype=np.float64),
                    cost_history=[], converged=False,
                )

        if (strict_alignment and require_all_images and optimize
                and cfg.lens_model == "circular_fisheye"):
            # A panorama with a connected graph can still be geometrically
            # wrong.  Do not let a very large residual become a saved image
            # full of double doors, broken tile lines, and a missing nadir.
            # The limit is expressed relative to the portrait fisheye focal
            # length, with a small absolute floor for smaller previews.
            quality_ok, residual_limit = alignment_quality(report, cameras)
            if not quality_ok:
                raise ValueError(
                    f"Global alignment residual is {report.rms_after:.1f}px "
                    f"(target <= {residual_limit:.1f}px). Refusing to "
                    "render a panorama with this alignment. Add or correct "
                    "control points, then Preview again; all uploaded images "
                    "must agree with the same camera layout."
                )

        with timer.stage("6 wave correct"):
            notify(65, "Correcting panorama wave")
            # Wave correction is useful for an unconstrained handheld set,
            # but it is an unnecessary second pose solver for a levelled
            # panohead.  Applying it after the explicit ring/polar geometry
            # would rotate the zenith and nadir axes away from their known
            # positions.
            if cfg.wave_correct and not _known_capture_layout(cfg, cameras):
                wave_correct(cameras)

        # The control-point editor needs a cheap optimizer-only path.  It must
        # update the camera layout without entering the expensive warp, seam,
        # and blend stages or replacing the panorama the user is inspecting.
        if not render:
            notify(100, "Image positions optimized")
            return StitchResult(
                panorama=np.zeros((1, 1, 3), dtype=np.uint8),
                corner=(0, 0),
                label_map=np.zeros((1, 1), dtype=np.int32),
                cameras=cameras, cameras_init=cameras_init,
                features=features, pairs=pairs, topology=topo,
                ba_report=report, surface_scale=float(
                    np.median([c.focal for c in cameras.values()])),
                timer=timer, attempted_pairs=attempted,
            )

        if diag:
            save_match_graph(pairs, topo, len(images),
                             os.path.join(cfg.diag_dir, "match_graph.png"))
            if pairs:
                best = max(pairs, key=lambda p: len(p.pts_i))
                save_inlier_matches(images, best,
                                    os.path.join(cfg.diag_dir, "inliers_best_pair.png"))
            save_error_histogram(report,
                                 os.path.join(cfg.diag_dir, "reproj_hist.png"))
            save_camera_layout(cameras,
                               os.path.join(cfg.diag_dir, "camera_layout.png"))
            save_mean_overlay(images, cameras_init, cfg.surface,
                              os.path.join(cfg.diag_dir, "overlay_pre_ba.png"))
            save_mean_overlay(images, cameras, cfg.surface,
                              os.path.join(cfg.diag_dir, "overlay_post_ba.png"))

        scale_full = float(np.median([c.focal for c in cameras.values()]))

        theta_c = unwrap_longitudes(
            cameras, topo.tree_edges, topo.reference, cfg.capture_layout)
        # Frames that are not on the ring can be translated as well as
        # rotated.  Measure how far each is out in panorama space, so the
        # warp can put it where its neighbours expect it.
        patch_start = 9 if cfg.capture_layout == "ring6_zenith_nadir" else len(cameras)
        # Only calibrated fisheye cameras have the lens centre and crop used
        # by estimate_offsets. A seventh pinhole view is a regular frame.
        pole_offsets = estimate_offsets(
            cameras, topo, scale_full, cfg.surface,
            theta_c.get(topo.reference, 0.0),
            [index for index in cameras if index >= 6]
        ) if cfg.lens_model == "circular_fisheye" else {}
        patch_corrections = (
            estimate_patch_corrections(
                cameras, topo, scale_full, cfg.surface, theta_c, patch_start,
                correction_points=correction_points)
            if cfg.patch_correction else {})
        for index in patch_corrections:
            # The projective correction already carries the alignment; a
            # second 2D shift would double-count it.
            pole_offsets[index] = (0.0, 0.0)


        def build_seam_warps():
            warps: List[WarpedImage] = []
            radius_maps: Dict[int, object] = {}
            for idx in sorted(cameras):
                if cancel_check is not None:
                    cancel_check()
                img = images[idx]
                h, w = img.shape[:2]
                sf = min(1.0, math.sqrt(cfg.seam_megapix * 1e6 / (w * h)))
                small = cv2.resize(img, None, fx=sf, fy=sf,
                                   interpolation=cv2.INTER_AREA) if sf < 1 else img
                cam_s = scaled_camera(cameras[idx], small.shape[1] / w)
                offset = pole_offsets.get(idx, (0.0, 0.0))
                warps.append(warp_image(
                    small, cam_s, scale_full * sf, cfg.surface, theta_c[idx],
                    source_mask=(resize_mask(
                        mask_arrays[idx], (small.shape[1], small.shape[0]))
                        if idx in mask_arrays else None),
                    shift=(offset[0] * sf, offset[1] * sf),
                    correction=(_scale_correction(
                        patch_corrections[idx], sf)
                        if idx in patch_corrections else None)))
                if cfg.vignetting_correction and cfg.lens_model == "circular_fisheye":
                    _, radius = warp_radius_map(cam_s, scale_full * sf,
                                                cfg.surface, theta_c[idx])
                    radius_maps[idx] = radius
            return warps, radius_maps

        with timer.stage("7 warp (seam res)"):
            notify(70, "Warping images for seam analysis")
            images = list(images)
            seam_warps, seam_radii = build_seam_warps()

        # Photometric observations come from the matched points (the same
        # surfaces in both frames), not from overlap-pixel medians, which can
        # be dominated by different objects in each frame.
        pair_photometry = [
            p for p in topo.edges.values()
            if getattr(p, "pts_i", None) is not None and len(p.pts_i) >= 2
        ]

        if seam_radii:
            with timer.stage("7b vignetting"):
                notify(73, "Correcting lens falloff")
                if pair_photometry:
                    coefficients = estimate_vignetting_from_pairs(
                        pair_photometry, images, cameras, mask_arrays, cfg)
                else:
                    coefficients = estimate_vignetting(seam_warps, seam_radii, cfg)
                if np.any(coefficients):
                    for idx in sorted(cameras):
                        camera = cameras[idx]
                        images[idx] = apply_vignetting(
                            images[idx], coefficients, camera.size,
                            camera.center, camera.fisheye_crop_radius)
                    # The seam-resolution warps were sampled from the
                    # uncorrected pixels; rebuild them from the corrected
                    # sources so the gain solve and the seam finder both see
                    # the same photometry as the final composite.
                    seam_warps, _ = build_seam_warps()

        with timer.stage("8 gain compensation"):
            notify(78, "Balancing exposure")
            raw_seam_warps = [dataclasses.replace(
                warped, image=warped.image.copy(), mask=warped.mask.copy())
                for warped in seam_warps]
            if pair_photometry:
                gains = compute_gains_from_pairs(
                    pair_photometry, images, mask_arrays, cfg)
            else:
                gains = compute_gains(seam_warps, cfg)
            for w in seam_warps:
                w.image = apply_gain(w.image, gains[w.index])

        with timer.stage("9 seam finding"):
            notify(82, "Finding blend seams")
            # Patch frames (index 9 and up) never take part in the cut: they
            # are hand-held and would steal floor from the nadir frames.
            patch_start = 9
            mains = [w for w in seam_warps if w.index < patch_start]
            # The masks removed the panohead from the two nadir frames.  The
            # patch exists to fill exactly that opening, so measure it before
            # ownership is handed out.  Only the known ten-frame panohead rig
            # labels images 8 and 9 this way.
            seam_scales = {
                index: scale_full * min(1.0, math.sqrt(
                    cfg.seam_megapix * 1e6
                    / (images[index].shape[0] * images[index].shape[1])))
                for index in cameras
            }
            patch_footprint = None
            polar_caps = {}
            if cfg.capture_layout == "ring6_zenith_nadir":
                patch_footprint = _patch_footprint(
                    (patch_start - 2, patch_start - 1), images, cameras, cfg,
                    scale_full, theta_c, pole_offsets, seam_warps,
                    corrections=patch_corrections)
                polar_caps = _polar_cap_rows(images, cfg, scale_full)
            capped_mains = _cap_polar_warps(mains, polar_caps)
            # Only the six ring frames are arbitrated by lens direction.  The
            # polar frames are governed by the cap above; letting the term
            # choose them too pulled the nadir frame back over the floor.
            angles = {
                warped.index: _axis_angles(
                    warped, cameras[warped.index],
                    seam_scales[warped.index], cfg.surface)
                for warped in capped_mains if warped.index < 6
            }
            # The ring is the panorama.  Cut its seams among the six ring
            # frames only, exactly as the clean six-frame result does, then
            # give each polar frame its capped mask.  Letting the polar nodes
            # into the same max-flow changed the ring's sofa cut even though
            # their own ownership was capped.
            if cfg.find_optimum_seams and capped_mains:
                if patch_corrections:
                    # Experimental: cut the corrected poles with the ring.
                    seam_masks_small = find_seams(
                        capped_mains, angles=angles,
                        cancel_check=cancel_check)
                else:
                    # Default: the ring alone owns the cut.  Letting the
                    # uncorrected poles into the same max-flow moved the sofa
                    # seam, which is why this is the shipped behaviour.
                    ring_mains = [warped for warped in capped_mains
                                  if warped.index < 6]
                    seam_masks_small = find_seams(
                        ring_mains, angles=angles,
                        cancel_check=cancel_check)
                    for warped in capped_mains:
                        if warped.index >= 6:
                            seam_masks_small[warped.index] = warped.mask.copy()
            else:
                seam_masks_small = {
                    warped.index: warped.mask.copy()
                    for warped in (capped_mains or seam_warps)
                }
            _assign_patches(seam_warps, seam_masks_small, patch_start,
                            footprint=patch_footprint)

        if cfg.full_resolution:
            pano, label, corner = self._render_full_bands(
                images, cameras, gains, seam_masks_small, scale_full,
                theta_c, pole_offsets, cfg, cancel_check, notify,
                mask_arrays, patch_footprint, patch_start,
                patch_corrections)
            # The native render's seam masks leave a thin gap along the
            # patch's dark rim about 6.7% above the pole.  Let the pole
            # closure walk that far; it copies the last covered row in each
            # column, which is the floor immediately outside the gap.
            _close_pole_rows(pano, label,
                             max_rows=max(8, int(round(pano.shape[0] * 0.08))))
            pano = apply_tone_mapping(pano, cfg, label >= 0, band_rows=512)
            flat = label.ravel()
            counts = np.bincount(flat[flat >= 0].astype(np.int64))
            coverage_pixels = {int(i): int(counts[i])
                               for i in range(len(counts))}
            timer.durations["peak rss (MB)"] = _peak_memory_mb()
            notify(100, "Full-resolution panorama ready")
            return StitchResult(
                panorama=pano, corner=corner, label_map=label,
                cameras=cameras, cameras_init=cameras_init,
                features=features, pairs=pairs, topology=topo,
                ba_report=report, surface_scale=scale_full, timer=timer,
                coverage_pixels=coverage_pixels, attempted_pairs=attempted,
                render_cache=None)

        # Gain and seam ownership are settled, and the untouched copies for the
        # render cache were taken before the gains were applied.  These warps are
        # therefore dead; holding them through the compose warp and the blend
        # keeps an extra set of warped pixels alive beside the ones being blended.
        del seam_warps, mains

        with timer.stage("10 warp (compose)"):
            notify(86, "Warping images for preview")
            comp_warps: List[WarpedImage] = []
            raw_comp_warps: List[WarpedImage] = []
            compose_factor = 1.0
            ordered_cameras = sorted(cameras)

            def compose_one(idx: int):
                img = images[idx]
                h, w = img.shape[:2]
                cf = 1.0
                if cfg.compose_megapix > 0:
                    cf = min(1.0, math.sqrt(cfg.compose_megapix * 1e6 / (w * h)))
                big = cv2.resize(img, None, fx=cf, fy=cf,
                                 interpolation=cv2.INTER_AREA) if cf < 1 else img
                cam_c = scaled_camera(cameras[idx], big.shape[1] / w)
                offset = pole_offsets.get(idx, (0.0, 0.0))
                wi = warp_image(
                    big, cam_c, scale_full * cf, cfg.surface, theta_c[idx],
                    source_mask=(resize_mask(
                        mask_arrays[idx], (big.shape[1], big.shape[0]))
                        if idx in mask_arrays else None),
                    shift=(offset[0] * cf, offset[1] * cf),
                    correction=(_scale_correction(
                        patch_corrections[idx], cf)
                        if idx in patch_corrections else None))
                return cf, wi

            # Warps are independent, but thread-level parallelism does not
            # help: the map arithmetic holds the interpreter lock, and two
            # workers measured slightly slower than one.  Separate processes do
            # help, because the frame data is inherited through fork and the
            # result comes back through a RAM-backed file rather than a pickle.
            requested = int(getattr(cfg, "cpu_threads", 0) or 0)
            physical = _physical_cores()
            # Only worth doing when there are real cores to spare and the
            # machine was not asked to stay within a small thread budget.
            workers = min(requested or physical, physical)
            results = []
            if workers >= 3:
                results = _warp_in_processes(
                    ordered_cameras, images, cameras, cfg, scale_full,
                    theta_c, pole_offsets, mask_arrays, workers,
                    corrections=patch_corrections)
            if not results:
                results = []
                for idx in ordered_cameras:
                    if cancel_check is not None:
                        cancel_check()
                    results.append(compose_one(idx))
            for position, (cf, wi) in enumerate(results, 1):
                if cancel_check is not None:
                    cancel_check()
                if not comp_warps:
                    compose_factor = cf
                raw_comp_warps.append(dataclasses.replace(
                    wi, image=wi.image.copy(), mask=wi.mask.copy()))
                wi.image = apply_gain(wi.image, gains[wi.index])
                comp_warps.append(wi)
                notify(
                    86 + int(4 * position / max(len(ordered_cameras), 1)),
                    f"Warping image {position}/{len(ordered_cameras)} for preview")

        with timer.stage("11 blend"):
            notify(94, "Blending the panorama")
            seam_masks: Dict[int, np.ndarray] = {}
            for wi in comp_warps:
                sm = seam_masks_small[wi.index]
                sm = cv2.resize(sm, (wi.image.shape[1], wi.image.shape[0]),
                                interpolation=cv2.INTER_NEAREST)

                seam_masks[wi.index] = cv2.bitwise_and(sm, wi.mask)

            if (cfg.lens_model == "circular_fisheye"
                    and cfg.capture_layout == "ring6_zenith_nadir"
                    and set(cameras) == set(range(8))):
                _force_polar_caps(comp_warps, seam_masks,
                                  scale_full * compose_factor)

            cx0 = min(w.corner[0] for w in comp_warps)
            cy0 = min(w.corner[1] for w in comp_warps)
            cx1 = max(w.corner[0] + w.image.shape[1] for w in comp_warps)
            cy1 = max(w.corner[1] + w.image.shape[0] for w in comp_warps)
            owned = np.zeros((cy1 - cy0, cx1 - cx0), bool)
            for wi in comp_warps:
                gx, gy = wi.corner[0] - cx0, wi.corner[1] - cy0
                hh, ww = wi.mask.shape
                owned[gy:gy + hh, gx:gx + ww] |= seam_masks[wi.index] > 0
            for wi in comp_warps:
                # Uncovered seam pixels inside a patch's own valid mask are
                # filled by the patch; the painted mask keeps the sofa out.
                gx, gy = wi.corner[0] - cx0, wi.corner[1] - cy0
                hh, ww = wi.mask.shape
                region = owned[gy:gy + hh, gx:gx + ww]
                orphan = (~region) & (wi.mask > 0)
                if orphan.any():
                    seam_masks[wi.index][orphan] = 255
                    region |= orphan
            coverage_warnings: List[int] = []
            if require_all_images:
                # A connected camera can still be completely erased by seam
                # cutting when its estimated pose is bad.  Do not write a
                # plausible-looking panorama in that case: the user asked
                # for every uploaded image to participate in the result.
                seam_missing = []
                seam_too_small = []
                for wi in comp_warps:
                    valid_pixels = int(np.count_nonzero(wi.mask))
                    owned_pixels = int(np.count_nonzero(
                        seam_masks[wi.index] > 0))
                    if owned_pixels == 0:
                        seam_missing.append(wi.index)
                    elif owned_pixels < max(500, int(valid_pixels * 0.03)):
                        seam_too_small.append(wi.index)
                coverage_warnings = sorted(set(seam_missing + seam_too_small))
                if strict_alignment and coverage_warnings:
                    labels = ", ".join(str(index + 1)
                                        for index in seam_missing)
                    if seam_too_small:
                        if labels:
                            labels += "; "
                        labels += ", ".join(
                            str(index + 1) for index in seam_too_small)
                    raise ValueError(
                        "Images " + labels +
                        " were connected but did not receive meaningful "
                        "panorama coverage after seam finding. Refusing to "
                        "save a partial panorama; add or correct control "
                        "points and Preview again."
                    )
            blend_warps = comp_warps
            crop_x0 = min(w.corner[0] for w in comp_warps)
            spherical_y_bounds = None
            spherical_target_height = None
            if cfg.surface == "spherical":
                period = max(1, int(round(2.0 * math.pi * scale_full
                                          * compose_factor)))
                # A full sphere is exactly twice as wide as it is tall.  Rounding
                # the width and the height independently can leave the result one
                # pixel off 2:1, and strict players (Pano2VR among them) treat
                # that as a cropped equirectangular and clamp the tilt so the
                # poles cannot be reached.  Derive the height from the width.
                spherical_target_height = max(1, period // 2)
                spherical_y0 = int(round(
                    -0.5 * math.pi * scale_full * compose_factor))
                spherical_y_bounds = (
                    spherical_y0, spherical_y0 + spherical_target_height)
                crop_x1 = crop_x0 + period
                periodic: List[WarpedImage] = []
                for wi in comp_warps:
                    for shift in (-period, 0, period):
                        shifted_x0 = wi.corner[0] + shift
                        shifted_x1 = shifted_x0 + wi.image.shape[1]
                        if shifted_x1 > crop_x0 and shifted_x0 < crop_x1:
                            periodic.append(dataclasses.replace(
                                wi, corner=(shifted_x0, wi.corner[1])))
                if periodic:
                    blend_warps = periodic
            pano, corner, label, band_viz = blend(
                blend_warps, seam_masks, cfg.blend_bands, collect_bands=diag,
                y_bounds=spherical_y_bounds, cancel_check=cancel_check)
            if blend_warps is not comp_warps:
                # The periodic copies that close the 360-degree seam can start
                # left of crop_x0, so the blended canvas is wider than one
                # revolution.  Pad rather than skip the crop: skipping it
                # silently returns a canvas one image wide, which is not a
                # 2:1 equirectangular image at all.
                left = crop_x0 - corner[0]
                right = left + period
                if left < 0:
                    pano = np.pad(pano, ((0, 0), (-left, 0), (0, 0)))
                    label = np.pad(label, ((0, 0), (-left, 0)),
                                   constant_values=-1)
                    left, right = 0, period
                if right > pano.shape[1]:
                    pad = right - pano.shape[1]
                    pano = np.pad(pano, ((0, 0), (0, pad), (0, 0)))
                    label = np.pad(label, ((0, 0), (0, pad)),
                                   constant_values=-1)
                pano = pano[:, left:right]
                label = label[:, left:right]
                corner = (crop_x0, corner[1])
            if spherical_target_height is not None:
                # Multiband padding rounds the canvas up to a power-of-two
                # band size.  Keep the saved artifact an exact 2:1
                # equirectangular image so its black polar caps represent
                # missing angular coverage instead of a cropped canvas.
                pano = pano[:spherical_target_height]
                label = label[:spherical_target_height]

            # Keep the solved, blended pixels before the photographer changes
            # display colour.  The live Panorama Stitch Map can then update
            # tone/exposure controls without repeating seam finding and
            # multiband blending on every slider movement.
            if spherical_target_height is not None:
                _close_pole_rows(pano, label)
            if diag:
                dump_warp_masks(cfg, comp_warps)
                try:
                    labels_path = os.path.join(cfg.diag_dir, "labels.npy")
                    np.save(labels_path, label)
                    with open(os.path.join(cfg.diag_dir, "geometry.txt"), "w") as handle:
                        handle.write(f"crop_x0 {crop_x0} y0 {spherical_y0 if spherical_target_height else 0} "
                                     f"scale {scale_full * compose_factor}\n")
                except Exception as exc:
                    print("label dump failed:", type(exc).__name__, exc)
            # The cache keeps the untouched warps, so the gain-applied copies are
            # only needed for the optional diagnostic dump.  Dropping them frees
            # a second full set of compose-resolution pixels while the panorama
            # stays open in the app.
            if not diag:
                del comp_warps
            base_panorama = pano.copy()
            base_label = label.copy()
            base_corner = tuple(corner)

            with timer.stage("12 tone mapping"):
                notify(98, "Applying panorama tone mapping")
                pano = apply_tone_mapping(pano, cfg, label >= 0)

            # A connected match graph does not prove that a camera contributed
            # pixels.  Record the final seam ownership so the UI can report
            # the real contribution of every uploaded image.
            coverage_pixels = {
                int(index): int(np.count_nonzero(label == index))
                for index in sorted(cameras)
            }

        if diag:
            save_seam_labels(label, os.path.join(cfg.diag_dir, "seam_labels.png"))
            save_band_images(band_viz, cfg.diag_dir)
            timer.save(os.path.join(cfg.diag_dir, "timings.json"))

        notify(100, "Panorama preview ready")
        timer.durations["peak rss (MB)"] = _peak_memory_mb()
        return StitchResult(
            panorama=pano, corner=corner, label_map=label,
            cameras=cameras, cameras_init=cameras_init,
            features=features, pairs=pairs, topology=topo,
            ba_report=report, surface_scale=scale_full, timer=timer,
            coverage_warnings=coverage_warnings,
            coverage_pixels=coverage_pixels,
            attempted_pairs=attempted,
            render_cache={
                "seam_warps": raw_seam_warps,
                "comp_warps": raw_comp_warps,
                "cameras": copy.deepcopy(cameras),
                "cameras_init": copy.deepcopy(cameras_init),
                "features": features,
                "pairs": pairs,
                "topology": topo,
                "ba_report": report,
                "surface_scale": scale_full,
                "theta_c": dict(theta_c),
                "compose_factor": compose_factor,
                "base_panorama": base_panorama,
                "base_label": base_label,
                "base_corner": base_corner,
                "coverage_warnings": list(coverage_warnings),
                "patch_footprint": patch_footprint,
                "polar_caps": polar_caps,
                "seam_scale": seam_scales,
                "seam_masks_comp": {key: value.copy()
                                    for key, value in seam_masks.items()},
                "gain_key": _gain_signature(cfg),
                "pair_gains": gains,
                "pair_auto_key": _auto_gain_signature(cfg),
                "pair_auto_gains": {
                    index: np.asarray(value) / (2.0 ** _manual_ev(cfg, index))
                    for index, value in gains.items()
                },
            },
        )

    def _render_full_bands(self, images, cameras, gains, seam_masks_small,
                           scale_full, theta_c, pole_offsets, cfg,
                           cancel_check, notify, mask_arrays=None,
                           patch_footprint=None, patch_start=9,
                           corrections=None):
        """Compose the native-scale panorama one horizontal strip at a time.

        Only the strip's warped frames and seam masks are live at once.  The
        output image and its label map are the only full-size allocations, so
        a 112 MP panorama needs roughly 1.5 GB rather than the 16 GB the
        all-in-memory compose would need.
        """
        from .project import _finalise_mask, _roi, _warp_maps

        surface = cfg.surface
        scale = scale_full * max(0.02, float(cfg.full_scale_factor))
        period = max(1, int(round(2.0 * math.pi * scale)))
        height = max(1, period // 2)
        y_origin = int(round(-0.5 * math.pi * scale))
        rois = {}
        for index, camera in cameras.items():
            x0, y0, x1, y1 = _roi(
                camera, scale, surface, theta_c[index])
            rois[index] = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
        crop_x0 = min(roi[0] for roi in rois.values())
        crop_x1 = crop_x0 + period
        pano = np.zeros((height, period, 3), np.uint8)
        label = np.full((height, period), -1, np.int8)
        band_rows = 256
        for top in range(0, height, band_rows):
            bottom = min(height, top + band_rows)
            by, ey = y_origin + top, y_origin + bottom
            warps = []
            masks = {}
            warp_masks = {}
            for index, camera in cameras.items():
                if index not in seam_masks_small:
                    continue
                correction = (corrections or {}).get(index)
                (x0, y0), map_x, map_y, valid = _warp_maps(
                    camera, scale, surface, theta_c[index],
                    shift=pole_offsets.get(index, (0.0, 0.0)),
                    rows=(by, ey),
                    correction=(_scale_correction(
                        correction, cfg.full_scale_factor)
                        if correction is not None else None))
                if map_x.size == 0:
                    continue
                band = cv2.remap(
                    images[index], map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                h, w = band.shape[:2]
                mask = np.where(valid, 255, 0).astype(np.uint8)
                fx0, fy0, fw, fh = rois[index]
                # Resize the small ownership mask to the full warp, then crop
                # this band.  That is the same mapping the single-image
                # compose uses; resizing a proportionally cropped mask instead
                # left black wedges at the polar caps and a dotted pole edge.
                full_mask = cv2.resize(
                    np.ascontiguousarray(seam_masks_small[index]), (fw, fh),
                    interpolation=cv2.INTER_NEAREST)
                r0, c0 = y0 - fy0, x0 - fx0
                seam = np.zeros((h, w), np.uint8)
                rs, cs = max(0, r0), max(0, c0)
                re, ce = min(fh, r0 + h), min(fw, c0 + w)
                if re > rs and ce > cs:
                    seam[rs-r0:re-r0, cs-c0:ce-c0] = full_mask[rs:re, cs:ce]
                source = (mask_arrays or {}).get(index)
                # Use the same mask finalisation as the single-image warp:
                # validity, the dark fisheye rim, and the painted mask.  Using
                # validity alone admitted the black lens rim, which the orphan
                # fill then handed to a frame as black wedges.
                warp_mask = _finalise_mask(
                    images[index], camera, map_x, map_y, valid,
                    np.asarray(source).astype(np.uint8)
                    if source is not None else None) > 0
                mask = cv2.bitwise_and(mask, seam)
                mask = np.where(warp_mask, mask, 0).astype(np.uint8)
                if not mask.any():
                    continue
                band = apply_gain(band, gains[index])
                warps.append(WarpedImage(index, (x0, y0), band, mask))
                masks[index] = mask
                warp_masks[index] = warp_mask
            if not warps:
                continue
            # The single-image compose gives every unowned pixel inside a
            # warp's valid mask back to that warp.  Without the same fill the
            # cap boundary keeps the seam's gaps and the full render shows
            # black wedges.  The patch is exempt exactly as in compose: its
            # ownership is already settled and must not reclaim the sofa.
            cx0 = min(warp.corner[0] for warp in warps)
            cx1 = max(warp.corner[0] + warp.image.shape[1] for warp in warps)
            owned = np.zeros((ey - by, cx1 - cx0), bool)
            for warp in warps:
                gy = warp.corner[1] - by
                gx = warp.corner[0] - cx0
                hh, ww = warp.image.shape[:2]
                if gy < 0 or gx < 0 or gy + hh > owned.shape[0] or gx + ww > owned.shape[1]:
                    continue
                owned[gy:gy + hh, gx:gx + ww] |= masks[warp.index] > 0
            for warp in warps:
                gy = warp.corner[1] - by
                gx = warp.corner[0] - cx0
                hh, ww = warp.image.shape[:2]
                if gy < 0 or gx < 0 or gy + hh > owned.shape[0] or gx + ww > owned.shape[1]:
                    continue
                region = owned[gy:gy + hh, gx:gx + ww]
                orphan = (~region) & warp_masks[warp.index]
                if orphan.any():
                    masks[warp.index][orphan] = 255
                    region |= orphan
            periodic = []
            for warp in warps:
                for shift in (-period, 0, period):
                    sx = warp.corner[0] + shift
                    sx1 = sx + warp.image.shape[1]
                    if sx1 > crop_x0 and sx < crop_x1:
                        periodic.append(dataclasses.replace(
                            warp, corner=(sx, warp.corner[1])))
            band_pano, corner, band_label, _ = blend(
                periodic or warps, masks, cfg.blend_bands,
                y_bounds=(by, ey), cancel_check=cancel_check)
            # The blend rounds its canvas height up to the multiband step;
            # the final strip is shorter than that.  Keep exactly the rows
            # this band owns.
            target_height = bottom - top
            if band_pano.shape[0] > target_height:
                band_pano = band_pano[:target_height]
                band_label = band_label[:target_height]
            elif band_pano.shape[0] < target_height:
                pad = target_height - band_pano.shape[0]
                band_pano = np.pad(band_pano, ((0, pad), (0, 0), (0, 0)))
                band_label = np.pad(band_label, ((0, pad), (0, 0)),
                                    constant_values=-1)
            left = crop_x0 - corner[0]
            right = left + period
            if left < 0:
                band_pano = np.pad(band_pano, ((0, 0), (-left, 0), (0, 0)))
                band_label = np.pad(band_label, ((0, 0), (-left, 0)),
                                    constant_values=-1)
                left, right = 0, period
            if right > band_pano.shape[1]:
                pad = right - band_pano.shape[1]
                band_pano = np.pad(band_pano, ((0, 0), (0, pad), (0, 0)))
                band_label = np.pad(band_label, ((0, 0), (0, pad)),
                                    constant_values=-1)
            pano[top:bottom, :] = band_pano[:, left:left + period]
            label[top:bottom, :] = band_label[:, left:left + period].astype(
                np.int8)
            notify(10 + int(80 * bottom / height),
                   "Rendering full-resolution band")
        return pano, label, (crop_x0, y_origin)

    def render_from_cache(self, cache: Dict[str, object],
                          progress: Callable[[int, str], None] | None = None,
                          require_all_images: bool = False,
                          strict_alignment: bool = False,
                          appearance_only: bool = False,
                          keep_base: bool = False,
                          cancel_check=None) -> StitchResult:
        """Redraw a solved panorama without repeating feature matching or BA.

        The Panorama Stitch Map is an editing surface, so changing exposure,
        seams, blend width, or tone should be a render operation rather than a
        new alignment.  The cache contains the unmodified warped images from
        the completed solve; this method reapplies the current render options
        to those pixels and returns a normal ``StitchResult``.
        """
        cfg = self.cfg
        timer = StageTimer()

        def notify(percent: int, message: str) -> None:
            if progress:
                progress(max(0, min(100, int(percent))), message)

        # Tone mapping, exposure fusion, and post-processing operate on the
        # already blended panorama.  They are intentionally kept separate
        # from structural rendering so dragging a colour slider is immediate
        # instead of rerunning seam finding and multiband blending.
        current_gain = _gain_signature(cfg)
        fast_masks = (cache.get("seam_masks_comp")
                      if appearance_only else None)
        if (appearance_only and fast_masks is not None
                and current_gain == cache.get("gain_key")
                and "base_panorama" in cache
                and "base_label" in cache and "base_corner" in cache):
            notify(20, "Applying live colour settings")
            base_panorama = np.asarray(cache["base_panorama"])
            base_label = np.asarray(cache["base_label"])
            pano = apply_tone_mapping(
                base_panorama.copy(), cfg, base_label >= 0)
            cameras = copy.deepcopy(cache["cameras"])  # type: ignore[arg-type]
            cameras_init = copy.deepcopy(cache["cameras_init"])  # type: ignore[arg-type]
            features = cache["features"]  # type: ignore[assignment]
            pairs = cache["pairs"]  # type: ignore[assignment]
            topo = cache["topology"]  # type: ignore[assignment]
            report = cache["ba_report"]  # type: ignore[assignment]
            coverage_warnings = list(cache.get("coverage_warnings", []))
            coverage_pixels = {
                int(index): int(np.count_nonzero(base_label == index))
                for index in sorted(cameras)
            }
            notify(100, "Panorama Stitch Map updated")
            return StitchResult(
                panorama=pano, corner=tuple(cache["base_corner"]),
                label_map=base_label.copy(), cameras=cameras,
                cameras_init=cameras_init, features=features, pairs=pairs,
                topology=topo, ba_report=report,
                surface_scale=float(cache["surface_scale"]), timer=timer,
                coverage_warnings=coverage_warnings,
                coverage_pixels=coverage_pixels, render_cache=cache,
            )

        updated_cache = dict(cache)

        def clone(items: List[WarpedImage]) -> List[WarpedImage]:
            return [dataclasses.replace(
                item, image=item.image.copy(), mask=item.mask.copy())
                for item in items]

        if fast_masks is not None:
            # A gain change moves no seam.  Reuse the cached warped pixels and
            # masks instead of copying them and cutting the seams again.
            seam_warps = list(cache["seam_warps"])  # type: ignore[arg-type]
            raw_comp_warps = list(cache["comp_warps"])  # type: ignore[arg-type]
        else:
            seam_warps = clone(cache["seam_warps"])  # type: ignore[arg-type]
            raw_comp_warps = clone(cache["comp_warps"])  # type: ignore[arg-type]
        cameras = copy.deepcopy(cache["cameras"])  # type: ignore[arg-type]
        cameras_init = copy.deepcopy(cache["cameras_init"])  # type: ignore[arg-type]
        features = cache["features"]  # type: ignore[assignment]
        pairs = cache["pairs"]  # type: ignore[assignment]
        topo = cache["topology"]  # type: ignore[assignment]
        report = cache["ba_report"]  # type: ignore[assignment]
        scale_full = float(cache["surface_scale"])
        theta_c = dict(cache["theta_c"])  # type: ignore[arg-type]
        compose_factor = float(cache["compose_factor"])

        with timer.stage("8 gain compensation"):
            notify(12, "Balancing exposure")
            # Reuse the pair-based gains that the solve already computed;
            # recomputing from overlap pixels would bring the old bias back
            # as soon as a colour slider moved.
            auto_gains = cache.get("pair_auto_gains")
            if (auto_gains is not None
                    and _auto_gain_signature(cfg) == cache.get("pair_auto_key")):
                gains = {
                    int(index): np.asarray(value)
                    * (2.0 ** _manual_ev(cfg, int(index)))
                    for index, value in auto_gains.items()  # type: ignore[union-attr]
                }
            elif current_gain == cache.get("gain_key") and cache.get("pair_gains") is not None:
                gains = cache["pair_gains"]  # type: ignore[assignment]
            else:
                gains = compute_gains(seam_warps, cfg)
            if fast_masks is None:
                # The seam search measures edges on the gained pixels; a
                # gain-only update reuses the seams already cut.
                for warped in seam_warps:
                    warped.image = apply_gain(
                        warped.image, gains[warped.index])

        with timer.stage("9 seam finding"):
            if fast_masks is None:
                notify(28, "Finding blend seams")
                # Patch frames (index 9 and up) never take part in the cut: they
                # are hand-held and would steal floor from the nadir frames.
                patch_start = 9
                mains = [w for w in seam_warps if w.index < patch_start]
                polar_caps = cache.get("polar_caps") or {}
                seam_scales = cache.get("seam_scale") or {}
                capped_mains = _cap_polar_warps(mains, polar_caps)
                angles = {
                    warped.index: _axis_angles(
                        warped, cameras[warped.index],
                        seam_scales[warped.index], cfg.surface)
                    for warped in capped_mains
                    if warped.index < 6 and warped.index in seam_scales
                }
                if cfg.find_optimum_seams and capped_mains:
                    seam_masks_small = find_seams(
                        capped_mains, angles=angles or None,
                        cancel_check=cancel_check)
                else:
                    seam_masks_small = {
                        warped.index: warped.mask.copy()
                        for warped in (capped_mains or seam_warps)
                    }
                patch_footprint = cache.get("patch_footprint")
                _assign_patches(
                    seam_warps, seam_masks_small, patch_start,
                    footprint=patch_footprint)

        with timer.stage("10 compose"):
            notify(45, "Preparing the live stitch map")
            comp_warps = []
            for warped in raw_comp_warps:
                current = dataclasses.replace(
                    warped, image=apply_gain(warped.image, gains[warped.index]))
                comp_warps.append(current)

        with timer.stage("11 blend"):
            notify(58, "Blending the panorama")
            if fast_masks is not None:
                seam_masks = {
                    warped.index: cv2.bitwise_and(
                        fast_masks[warped.index], warped.mask)
                    for warped in comp_warps
                }
            else:
                seam_masks: Dict[int, np.ndarray] = {}
                for warped in comp_warps:
                    small = seam_masks_small[warped.index]
                    resized = cv2.resize(
                        small, (warped.image.shape[1], warped.image.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
                    seam_masks[warped.index] = cv2.bitwise_and(
                        resized, warped.mask)

                indices = set(cameras)
                if (cfg.lens_model == "circular_fisheye"
                        and cfg.capture_layout == "ring6_zenith_nadir"
                        and indices == set(range(8))):
                    _force_polar_caps(comp_warps, seam_masks,
                                      scale_full * compose_factor)

                cx0 = min(warped.corner[0] for warped in comp_warps)
                cy0 = min(warped.corner[1] for warped in comp_warps)
                cx1 = max(warped.corner[0] + warped.image.shape[1]
                          for warped in comp_warps)
                cy1 = max(warped.corner[1] + warped.image.shape[0]
                          for warped in comp_warps)
                owned = np.zeros((cy1 - cy0, cx1 - cx0), bool)
                for warped in comp_warps:
                    gx, gy = warped.corner[0] - cx0, warped.corner[1] - cy0
                    hh, ww = warped.mask.shape
                    owned[gy:gy + hh, gx:gx + ww] |= (
                        seam_masks[warped.index] > 0)
                for warped in comp_warps:
                    # Same fill as the stitch path.
                    gx, gy = warped.corner[0] - cx0, warped.corner[1] - cy0
                    hh, ww = warped.mask.shape
                    region = owned[gy:gy + hh, gx:gx + ww]
                    orphan = (~region) & (warped.mask > 0)
                    if orphan.any():
                        seam_masks[warped.index][orphan] = 255
                        region |= orphan

            coverage_warnings: List[int] = []
            if require_all_images:
                for warped in comp_warps:
                    valid = int(np.count_nonzero(warped.mask))
                    owned_pixels = int(np.count_nonzero(
                        seam_masks[warped.index] > 0))
                    if owned_pixels == 0 or owned_pixels < max(
                            500, int(valid * 0.03)):
                        coverage_warnings.append(warped.index)
            if strict_alignment and coverage_warnings:
                labels = ", ".join(str(index + 1)
                                    for index in sorted(set(coverage_warnings)))
                raise ValueError(
                    "Images " + labels +
                    " did not receive meaningful panorama coverage after "
                    "the live seam update.")

            if cfg.save_diagnostics:
                dump_warp_masks(cfg, comp_warps)
            if False:
                # Ground truth for a black region: who was valid there, who
                # owned it, and where each warp's validity ended.  Guessing
                # from the final pixels has cost more time than this dump.
                try:
                    os.makedirs(cfg.diag_dir, exist_ok=True)
                    palette = np.zeros((256, 3), np.uint8)
                    for slot in range(1, 32):
                        palette[slot] = ((slot * 67) % 255, (slot * 131) % 255,
                                         (slot * 197) % 255)
                    owner = np.zeros(pano_probe_shape(comp_warps), np.uint8)
                    for warped in comp_warps:
                        gx = warped.corner[0] - min(w.corner[0] for w in comp_warps)
                        gy = warped.corner[1] - min(w.corner[1] for w in comp_warps)
                        hh, ww = warped.mask.shape
                        tile = (seam_masks[warped.index] > 0).astype(np.uint8)
                        owner[gy:gy + hh, gx:gx + ww] = np.maximum(
                            owner[gy:gy + hh, gx:gx + ww],
                            tile * (warped.index + 1))
                        valid = (warped.mask > 0).astype(np.uint8) * 255
                        imwrite(Path(cfg.diag_dir) / f"warp_{warped.index + 1:02d}.png", valid)
                    imwrite(Path(cfg.diag_dir) / "ownership.png", palette[owner])
                except Exception as exc:
                    print("diag dump failed:", type(exc).__name__, exc)
            blend_warps = comp_warps
            crop_x0 = min(warped.corner[0] for warped in comp_warps)
            spherical_y_bounds = None
            spherical_target_height = None
            if cfg.surface == "spherical":
                period = max(1, int(round(2.0 * math.pi * scale_full
                                          * compose_factor)))
                # A full sphere is exactly twice as wide as it is tall.  Rounding
                # the width and the height independently can leave the result one
                # pixel off 2:1, and strict players (Pano2VR among them) treat
                # that as a cropped equirectangular and clamp the tilt so the
                # poles cannot be reached.  Derive the height from the width.
                spherical_target_height = max(1, period // 2)
                spherical_y0 = int(round(
                    -0.5 * math.pi * scale_full * compose_factor))
                spherical_y_bounds = (
                    spherical_y0, spherical_y0 + spherical_target_height)
                crop_x1 = crop_x0 + period
                periodic: List[WarpedImage] = []
                for warped in comp_warps:
                    for shift in (-period, 0, period):
                        shifted_x0 = warped.corner[0] + shift
                        shifted_x1 = shifted_x0 + warped.image.shape[1]
                        if shifted_x1 > crop_x0 and shifted_x0 < crop_x1:
                            periodic.append(dataclasses.replace(
                                warped, corner=(shifted_x0, warped.corner[1])))
                if periodic:
                    blend_warps = periodic
            pano, corner, label, _ = blend(
                blend_warps, seam_masks, cfg.blend_bands,
                y_bounds=spherical_y_bounds, cancel_check=cancel_check)
            if blend_warps is not comp_warps:
                # The periodic copies that close the 360-degree seam can start
                # left of crop_x0, so the blended canvas is wider than one
                # revolution.  Pad rather than skip the crop: skipping it
                # silently returns a canvas one image wide, which is not a
                # 2:1 equirectangular image at all.
                left = crop_x0 - corner[0]
                right = left + period
                if left < 0:
                    pano = np.pad(pano, ((0, 0), (-left, 0), (0, 0)))
                    label = np.pad(label, ((0, 0), (-left, 0)),
                                   constant_values=-1)
                    left, right = 0, period
                if right > pano.shape[1]:
                    pad = right - pano.shape[1]
                    pano = np.pad(pano, ((0, 0), (0, pad), (0, 0)))
                    label = np.pad(label, ((0, 0), (0, pad)),
                                   constant_values=-1)
                pano = pano[:, left:right]
                label = label[:, left:right]
                corner = (crop_x0, corner[1])
            if spherical_target_height is not None:
                pano = pano[:spherical_target_height]
                label = label[:spherical_target_height]
                # The cached-render path needs the same pole closure as a
                # fresh stitch; without it a band of black rows survives at
                # the top and bottom of every composed panorama.
                _close_pole_rows(pano, label)

            if not keep_base:
                # A provisional one-band preview must not become the cached
                # base: the release event follows with the exact blend.
                updated_cache.update(
                    base_panorama=pano.copy(), base_label=label.copy(),
                    base_corner=tuple(corner),
                    coverage_warnings=list(coverage_warnings),
                    gain_key=current_gain,
                )

        with timer.stage("12 tone mapping"):
            notify(88, "Applying live colour settings")
            pano = apply_tone_mapping(pano, cfg, label >= 0)

        coverage_pixels = {
            int(index): int(np.count_nonzero(label == index))
            for index in sorted(cameras)
        }
        notify(100, "Panorama Stitch Map updated")
        return StitchResult(
            panorama=pano, corner=corner, label_map=label,
            cameras=cameras, cameras_init=cameras_init,
            features=features, pairs=pairs, topology=topo,
            ba_report=report, surface_scale=scale_full, timer=timer,
            coverage_warnings=sorted(set(coverage_warnings)),
            coverage_pixels=coverage_pixels,
            render_cache=(cache if keep_base else updated_cache),
        )
