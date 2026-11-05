from __future__ import annotations

import copy
import dataclasses
import math
import os
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .bundle_adjust import BAReport, bundle_adjust
from .camera import Camera, initialize_cameras, layout_rotation
from .config import StitchConfig
from .detector import ImageFeatures, detect_features
from .diagnostics import (StageTimer, save_band_images, save_camera_layout,
                          save_error_histogram, save_inlier_matches,
                          save_match_graph, save_mean_overlay,
                          save_seam_labels)
from .gain_compensate import apply_gain, compute_gains
from .match_graph import PanoramaTopology, build_topology
from .matcher import PairMatch, match_all_pairs
from .multiband_blend import blend
from .project import (WarpedImage, scaled_camera, unwrap_longitudes,
                      warp_image, warp_mask, warp_radius_map)
from .seam_find import find_seams
from .tone_mapping import apply_tone_mapping
from .vignetting import apply_vignetting, estimate_vignetting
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


def _regularize_ring_polar_boundary(
        comp_warps: List[WarpedImage], seam_masks: Dict[int, np.ndarray],
        cameras: Dict[int, Camera], cfg: StitchConfig,
        scale: float, theta_c: Dict[int, float]) -> None:
    """Keep the six-image polar hole on the level panohead geometry.

    The image pixels continue to use the optimized camera rotations. Only the
    outer validity boundary is compared with a second, nominal level-ring
    footprint. This removes the small curved/uneven excursions caused by
    per-image pitch and roll corrections, while leaving scene alignment
    corrections intact. Eight-image runs are excluded because their polar
    images own the caps explicitly.
    """
    if not cfg.regularize_polar_hole:
        return
    if cfg.lens_model != "circular_fisheye":
        return
    indices = {warped.index for warped in comp_warps}
    if cfg.capture_layout != "ring6_zenith_nadir" or indices != set(range(6)):
        return

    cx0 = min(w.corner[0] for w in comp_warps)
    cy0 = min(w.corner[1] for w in comp_warps)
    cx1 = max(w.corner[0] + w.image.shape[1] for w in comp_warps)
    cy1 = max(w.corner[1] + w.image.shape[0] for w in comp_warps)
    nominal_union = np.zeros((cy1 - cy0, cx1 - cx0), dtype=bool)

    for index in range(6):
        current = cameras[index]
        yaw = (np.radians(cfg.ring_step_deg * index)
               + np.radians(cfg.ring_yaw_offsets_deg[index]))
        nominal = dataclasses.replace(
            current, R=layout_rotation(index, yaw, cfg))
        warped = next(item for item in comp_warps if item.index == index)
        factor = warped.image.shape[1] / max(current.size[0], 1)
        nominal = scaled_camera(nominal, factor)
        corner, mask = warp_mask(
            nominal, scale, cfg.surface, theta_c[index])
        x0 = max(corner[0], cx0)
        y0 = max(corner[1], cy0)
        x1 = min(corner[0] + mask.shape[1], cx1)
        y1 = min(corner[1] + mask.shape[0], cy1)
        if x0 >= x1 or y0 >= y1:
            continue
        nominal_union[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] |= (
            mask[y0 - corner[1]:y1 - corner[1],
                 x0 - corner[0]:x1 - corner[0]] > 0)

    # The union of the six level circular-fisheye footprints is the regular
    # six-sided boundary. Restrict each current seam mask to that
    # union; the scene image itself remains the optimized warp.
    for warped in comp_warps:
        gx0 = warped.corner[0] - cx0
        gy0 = warped.corner[1] - cy0
        hh, ww = warped.mask.shape
        local = nominal_union[gy0:gy0 + hh, gx0:gx0 + ww]
        seam_masks[warped.index][~local] = 0


class PanoStitcher:
    def __init__(self, cfg: Optional[StitchConfig] = None):
        self.cfg = (cfg or StitchConfig()).validate()

    def stitch(self, images: List[np.ndarray], manual_points=None,
               optimize: bool = True,
               render: bool = True,
               progress: Callable[[int, str], None] | None = None,
               require_all_images: bool = False,
               strict_alignment: bool = False) -> StitchResult:
        cfg = self.cfg
        timer = StageTimer()
        diag = cfg.save_diagnostics and optimize
        def notify(percent: int, message: str) -> None:
            if progress:
                progress(max(0, min(100, int(percent))), message)
        if diag:
            os.makedirs(cfg.diag_dir, exist_ok=True)

        with timer.stage("1 detect"):
            notify(2, "Detecting features")
            features = detect_features(
                images, cfg,
                lambda done, total: notify(
                    2 + int(18 * done / max(total, 1)),
                    f"Detecting features ({done}/{total})"),
                manual_points=manual_points,
            )

        with timer.stage("2 match"):
            notify(22, "Matching image pairs")
            pairs = match_all_pairs(
                features, cfg, manual_points,
                lambda done, total: notify(
                    22 + int(23 * done / max(total, 1)),
                    f"Matching image pairs ({done}/{total})"),
            )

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
                timer=timer,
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

        def build_seam_warps():
            warps: List[WarpedImage] = []
            radius_maps: Dict[int, object] = {}
            for idx in sorted(cameras):
                img = images[idx]
                h, w = img.shape[:2]
                sf = min(1.0, math.sqrt(cfg.seam_megapix * 1e6 / (w * h)))
                small = cv2.resize(img, None, fx=sf, fy=sf,
                                   interpolation=cv2.INTER_AREA) if sf < 1 else img
                cam_s = scaled_camera(cameras[idx], small.shape[1] / w)
                warps.append(warp_image(small, cam_s, scale_full * sf,
                                        cfg.surface, theta_c[idx]))
                if cfg.vignetting_correction and cfg.lens_model == "circular_fisheye":
                    _, radius = warp_radius_map(cam_s, scale_full * sf,
                                                cfg.surface, theta_c[idx])
                    radius_maps[idx] = radius
            return warps, radius_maps

        with timer.stage("7 warp (seam res)"):
            notify(70, "Warping images for seam analysis")
            images = list(images)
            seam_warps, seam_radii = build_seam_warps()

        if seam_radii:
            with timer.stage("7b vignetting"):
                notify(73, "Correcting lens falloff")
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
            gains = compute_gains(seam_warps, cfg)
            for w in seam_warps:
                w.image = apply_gain(w.image, gains[w.index])

        with timer.stage("9 seam finding"):
            notify(82, "Finding blend seams")
            if cfg.find_optimum_seams:
                seam_masks_small = find_seams(seam_warps)
            else:
                seam_masks_small = {
                    warped.index: warped.mask.copy() for warped in seam_warps
                }

        with timer.stage("10 warp (compose)"):
            notify(86, "Warping images for preview")
            comp_warps: List[WarpedImage] = []
            raw_comp_warps: List[WarpedImage] = []
            compose_factor = 1.0
            ordered_cameras = sorted(cameras)
            for position, idx in enumerate(ordered_cameras, 1):
                img = images[idx]
                h, w = img.shape[:2]
                cf = 1.0
                if cfg.compose_megapix > 0:
                    cf = min(1.0, math.sqrt(cfg.compose_megapix * 1e6 / (w * h)))
                big = cv2.resize(img, None, fx=cf, fy=cf,
                                 interpolation=cv2.INTER_AREA) if cf < 1 else img
                if not comp_warps:
                    compose_factor = cf
                cam_c = scaled_camera(cameras[idx], big.shape[1] / w)
                wi = warp_image(big, cam_c, scale_full * cf, cfg.surface,
                                theta_c[idx])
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
            elif (cfg.lens_model == "circular_fisheye"
                  and cfg.capture_layout == "ring6_zenith_nadir"
                  and set(cameras) == set(range(6))):
                _regularize_ring_polar_boundary(
                    comp_warps, seam_masks, cameras, cfg,
                    scale_full * compose_factor, theta_c)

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
                gx, gy = wi.corner[0] - cx0, wi.corner[1] - cy0
                hh, ww = wi.mask.shape
                region = owned[gy:gy + hh, gx:gx + ww]
                orphan = (~region) & (wi.mask > 0)
                if orphan.any():
                    seam_masks[wi.index][orphan] = 255
                    region |= orphan
            # The orphan fill is useful for ordinary overlaps, but it must
            # not reintroduce pixels outside the calibrated six-sided polar
            # boundary. Reapply the restriction after ownership repair so
            # zenith and nadir use the same level-ring geometry.
            if (cfg.lens_model == "circular_fisheye"
                    and cfg.capture_layout == "ring6_zenith_nadir"
                    and set(cameras) == set(range(6))):
                _regularize_ring_polar_boundary(
                    comp_warps, seam_masks, cameras, cfg,
                    scale_full * compose_factor, theta_c)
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
                spherical_target_height = max(
                    1, int(round(math.pi * scale_full * compose_factor)))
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
                y_bounds=spherical_y_bounds)
            if blend_warps is not comp_warps:
                left = crop_x0 - corner[0]
                right = left + period
                if 0 <= left < right <= pano.shape[1]:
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
        return StitchResult(
            panorama=pano, corner=corner, label_map=label,
            cameras=cameras, cameras_init=cameras_init,
            features=features, pairs=pairs, topology=topo,
            ba_report=report, surface_scale=scale_full, timer=timer,
            coverage_warnings=coverage_warnings,
            coverage_pixels=coverage_pixels,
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
            },
        )

    def render_from_cache(self, cache: Dict[str, object],
                          progress: Callable[[int, str], None] | None = None,
                          require_all_images: bool = False,
                          strict_alignment: bool = False,
                          appearance_only: bool = False) -> StitchResult:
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
        if (appearance_only and "base_panorama" in cache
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
            gains = compute_gains(seam_warps, cfg)
            for warped in seam_warps:
                warped.image = apply_gain(warped.image, gains[warped.index])

        with timer.stage("9 seam finding"):
            notify(28, "Finding blend seams")
            if cfg.find_optimum_seams:
                seam_masks_small = find_seams(seam_warps)
            else:
                seam_masks_small = {
                    warped.index: warped.mask.copy() for warped in seam_warps
                }

        with timer.stage("10 compose"):
            notify(45, "Preparing the live stitch map")
            comp_warps = []
            for warped in raw_comp_warps:
                current = dataclasses.replace(
                    warped, image=apply_gain(warped.image, gains[warped.index]))
                comp_warps.append(current)

        with timer.stage("11 blend"):
            notify(58, "Blending the panorama")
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
            elif (cfg.lens_model == "circular_fisheye"
                  and cfg.capture_layout == "ring6_zenith_nadir"
                  and indices == set(range(6))):
                _regularize_ring_polar_boundary(
                    comp_warps, seam_masks, cameras, cfg,
                    scale_full * compose_factor, theta_c)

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
                gx, gy = warped.corner[0] - cx0, warped.corner[1] - cy0
                hh, ww = warped.mask.shape
                region = owned[gy:gy + hh, gx:gx + ww]
                orphan = (~region) & (warped.mask > 0)
                if orphan.any():
                    seam_masks[warped.index][orphan] = 255
                    region |= orphan
            if (cfg.lens_model == "circular_fisheye"
                    and cfg.capture_layout == "ring6_zenith_nadir"
                    and indices == set(range(6))):
                _regularize_ring_polar_boundary(
                    comp_warps, seam_masks, cameras, cfg,
                    scale_full * compose_factor, theta_c)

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

            blend_warps = comp_warps
            crop_x0 = min(warped.corner[0] for warped in comp_warps)
            spherical_y_bounds = None
            spherical_target_height = None
            if cfg.surface == "spherical":
                period = max(1, int(round(2.0 * math.pi * scale_full
                                          * compose_factor)))
                spherical_target_height = max(
                    1, int(round(math.pi * scale_full * compose_factor)))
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
                y_bounds=spherical_y_bounds)
            if blend_warps is not comp_warps:
                left = crop_x0 - corner[0]
                right = left + period
                if 0 <= left < right <= pano.shape[1]:
                    pano = pano[:, left:right]
                    label = label[:, left:right]
                    corner = (crop_x0, corner[1])
            if spherical_target_height is not None:
                pano = pano[:spherical_target_height]
                label = label[:spherical_target_height]

            updated_cache.update(
                base_panorama=pano.copy(), base_label=label.copy(),
                base_corner=tuple(corner),
                coverage_warnings=list(coverage_warnings),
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
            render_cache=updated_cache,
        )
