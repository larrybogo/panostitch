from __future__ import annotations

import copy
import dataclasses
import math
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

from .bundle_adjust import BAReport, bundle_adjust
from .camera import Camera, initialize_cameras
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
                      warp_image)
from .seam_find import find_seams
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


class PanoStitcher:
    def __init__(self, cfg: Optional[StitchConfig] = None):
        self.cfg = (cfg or StitchConfig()).validate()

    def stitch(self, images: List[np.ndarray]) -> StitchResult:
        cfg = self.cfg
        timer = StageTimer()
        diag = cfg.save_diagnostics
        if diag:
            os.makedirs(cfg.diag_dir, exist_ok=True)

        with timer.stage("1 detect"):
            features = detect_features(images, cfg)

        with timer.stage("2 match"):
            pairs = match_all_pairs(features, cfg)

        with timer.stage("3 topology"):
            topo = build_topology(len(images), pairs)

        with timer.stage("4 camera init"):
            cameras = initialize_cameras(features, topo, cfg.shared_focal)
        cameras_init = copy.deepcopy(cameras)

        with timer.stage("5 bundle adjust"):
            report = bundle_adjust(cameras, topo, cfg)

        with timer.stage("6 wave correct"):
            if cfg.wave_correct:
                wave_correct(cameras)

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

        theta_c = unwrap_longitudes(cameras, topo.tree_edges, topo.reference)

        with timer.stage("7 warp (seam res)"):
            seam_warps: List[WarpedImage] = []
            for idx in sorted(cameras):
                img = images[idx]
                h, w = img.shape[:2]
                sf = min(1.0, math.sqrt(cfg.seam_megapix * 1e6 / (w * h)))
                small = cv2.resize(img, None, fx=sf, fy=sf,
                                   interpolation=cv2.INTER_AREA) if sf < 1 else img
                cam_s = scaled_camera(cameras[idx], small.shape[1] / w)
                seam_warps.append(warp_image(small, cam_s, scale_full * sf,
                                             cfg.surface, theta_c[idx]))

        with timer.stage("8 gain compensation"):
            gains = compute_gains(seam_warps, cfg)
            for w in seam_warps:
                w.image = apply_gain(w.image, gains[w.index])

        with timer.stage("9 seam finding"):
            seam_masks_small = find_seams(seam_warps)

        with timer.stage("10 warp (compose)"):
            comp_warps: List[WarpedImage] = []
            for idx in sorted(cameras):
                img = images[idx]
                h, w = img.shape[:2]
                cf = 1.0
                if cfg.compose_megapix > 0:
                    cf = min(1.0, math.sqrt(cfg.compose_megapix * 1e6 / (w * h)))
                big = cv2.resize(img, None, fx=cf, fy=cf,
                                 interpolation=cv2.INTER_AREA) if cf < 1 else img
                cam_c = scaled_camera(cameras[idx], big.shape[1] / w)
                wi = warp_image(big, cam_c, scale_full * cf, cfg.surface,
                                theta_c[idx])
                wi.image = apply_gain(wi.image, gains[wi.index])
                comp_warps.append(wi)

        with timer.stage("11 blend"):
            seam_masks: Dict[int, np.ndarray] = {}
            for wi in comp_warps:
                sm = seam_masks_small[wi.index]
                sm = cv2.resize(sm, (wi.image.shape[1], wi.image.shape[0]),
                                interpolation=cv2.INTER_NEAREST)

                seam_masks[wi.index] = cv2.bitwise_and(sm, wi.mask)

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
            pano, corner, label, band_viz = blend(
                comp_warps, seam_masks, cfg.blend_bands, collect_bands=diag)

        if diag:
            save_seam_labels(label, os.path.join(cfg.diag_dir, "seam_labels.png"))
            save_band_images(band_viz, cfg.diag_dir)
            timer.save(os.path.join(cfg.diag_dir, "timings.json"))

        return StitchResult(
            panorama=pano, corner=corner, label_map=label,
            cameras=cameras, cameras_init=cameras_init,
            features=features, pairs=pairs, topology=topo,
            ba_report=report, surface_scale=scale_full, timer=timer,
        )
