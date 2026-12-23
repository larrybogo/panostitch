"""Alignment diagnostics for a saved .panostitch project.

Runs only the geometric half of the pipeline (detect -> match -> topology ->
camera init -> bundle adjustment) so we can inspect residuals without paying
for a full-resolution composite.

Examples
--------
    python tools/diagnose_project.py "/path/to/project.panostitch"
    python tools/diagnose_project.py project.panostitch --variant generic
    python tools/diagnose_project.py project.panostitch --cache .cache/feat.npz
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panostitch.bundle_adjust import bundle_adjust          # noqa: E402
from panostitch.camera import Camera, initialize_cameras     # noqa: E402
from panostitch.config import StitchConfig                   # noqa: E402
from panostitch.detector import detect_features  # noqa: E402
from panostitch.gui import _build_config                     # noqa: E402
from panostitch.image_io import imread                      # noqa: E402
from panostitch.services.frames import _ordered_image_files  # noqa: E402
from panostitch.match_graph import PanoramaTopology, build_topology  # noqa: E402
from panostitch.matcher import match_all_pairs               # noqa: E402


def load_project(path: str):
    with open(path, encoding="utf-8") as handle:
        project = json.load(handle)
    files = _ordered_image_files(project["image_folder"], project.get("image_order"),
                                 set(project.get("excluded_images") or []))
    if not files:
        raise SystemExit("No readable source frames were selected.")
    return project, files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--variant", choices=("layout", "generic"),
                    default="layout",
                    help="layout = known 6-ring solve, generic = free 3-DOF rotations")
    ap.add_argument("--cache", default="", help="feature/pair cache (.pkl)")
    ap.add_argument("--max-features", type=int, default=0)
    ap.add_argument("--work-megapix", type=float, default=0.0)
    ap.add_argument("--shared-focal", action="store_true")
    ap.add_argument("--ba-iters", type=int, default=0)
    ap.add_argument("--free-focal", action="store_true",
                    help="let the solver refine the fisheye focal length")
    ap.add_argument("--ransac-deg", type=float, default=0.0,
                    help="override the fisheye rotation RANSAC threshold")
    ap.add_argument("--ratio", type=float, default=0.0,
                    help="override Lowe ratio")
    ap.add_argument("--min-inliers", type=int, default=0)
    ap.add_argument("--max-matches", type=int, default=0,
                    help="override the per-edge match cap")
    args = ap.parse_args(argv)

    project, files = load_project(args.project)
    cfg: StitchConfig = _build_config(project.get("settings", {}),
                                      Path("/tmp/panostitch-diag"))
    if args.max_features:
        cfg.max_features = args.max_features
    if args.work_megapix:
        cfg.work_megapix = args.work_megapix
    if args.ba_iters:
        cfg.ba_max_iters = args.ba_iters
    cfg.shared_focal = bool(args.shared_focal) or cfg.shared_focal
    cfg.fisheye_optimize_focal = bool(args.free_focal)
    if args.ransac_deg:
        cfg.fisheye_ransac_threshold_deg = args.ransac_deg
    if args.ratio:
        cfg.ratio = args.ratio
    if args.min_inliers:
        cfg.min_inliers = args.min_inliers
    if args.max_matches:
        cfg.max_matches_per_edge = args.max_matches
    if args.variant == "generic":
        cfg.capture_layout = "auto"
    cfg.save_diagnostics = False

    print(f"project      : {args.project}")
    print(f"images       : {len(files)} ({files[0]})")
    print(f"lens         : {cfg.lens_model} fov={cfg.fisheye_horizontal_fov_deg} "
          f"factor={cfg.fisheye_factor} a/b/c={cfg.fisheye_a}/{cfg.fisheye_b}/{cfg.fisheye_c}")
    print(f"crop radius  : {cfg.fisheye_crop_diameter_px}px ref-height "
          f"{cfg.fisheye_crop_reference_height_px}px")
    print(f"layout       : {cfg.capture_layout} (variant={args.variant})")
    print(f"detector     : {cfg.detector} max_features={cfg.max_features} "
          f"work_megapix={cfg.work_megapix}")

    images = []
    for f in files:
        image = imread(f)
        if image is None:
            raise SystemExit(f"failed to read {f}")
        images.append(image)

    cached = None
    if args.cache and os.path.exists(args.cache):
        with open(args.cache, "rb") as handle:
            cached = pickle.load(handle)
        print(f"cache        : {args.cache}")

    t0 = time.time()
    if cached:
        features, pairs = cached["features"], cached["pairs"]
    else:
        features = detect_features(images, cfg)
        t1 = time.time()
        pairs = match_all_pairs(features, cfg)
        print(f"detect {t1 - t0:.1f}s   match {time.time() - t1:.1f}s")
        if args.cache:
            os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
            with open(args.cache, "wb") as handle:
                pickle.dump({"features": features, "pairs": pairs}, handle)

    print(f"\nfeatures per image: "
          f"{[len(f.keypoints) for f in features]}")
    print(f"{'pair':>6} {'inl':>5} {'conf':>7} {'rot(deg)':>9}")
    for pm in sorted(pairs, key=lambda p: (p.i, p.j)):
        rot = ""
        if getattr(pm, "R", None) is not None:
            trace = float(np.clip((np.trace(pm.R) - 1.0) * 0.5, -1.0, 1.0))
            rot = f"{np.degrees(np.arccos(trace)):8.2f}"
        print(f"{pm.i + 1}-{pm.j + 1:<4} {len(pm.pts_i):5d} {pm.confidence:7.2f} {rot:>9}")

    topo: PanoramaTopology = build_topology(len(images), pairs)
    print(f"\nkept={topo.kept} rejected={topo.rejected} ref={topo.reference}")
    cameras = initialize_cameras(features, topo, cfg)
    report = bundle_adjust(cameras, topo, cfg)

    print(f"\nBA: rms {report.rms_before:.2f} -> {report.rms_after:.2f} px, "
          f"mean {report.mean_before:.2f} -> {report.mean_after:.2f} px, "
          f"iters={report.iterations} converged={report.converged}")

    # Pixel-space residuals, bucketed by radius.  A pose error shifts the
    # overlap uniformly; a focal or distortion error grows with radius.
    from panostitch.fisheye import crop_radius as _crop_radius
    from panostitch.fisheye import pixels_to_rays, rays_to_pixels

    buckets = [[] for _ in range(5)]
    for pm in sorted(pairs, key=lambda p: (p.i, p.j)):
        ca, cb = cameras[pm.i], cameras[pm.j]
        rays_b, ok = pixels_to_rays(pm.pts_j, cb.size, cb.focal, cb.center,
                                    cb.fisheye_factor, cb.fisheye_distortion,
                                    cb.fisheye_crop_radius)
        rays_a, ok_a = pixels_to_rays(pm.pts_i, ca.size, ca.focal, ca.center,
                                      ca.fisheye_factor, ca.fisheye_distortion,
                                      ca.fisheye_crop_radius)
        keep = ok & ok_a
        if not keep.any():
            continue
        forward = rays_b[keep] @ (ca.R.T @ cb.R).T
        projected, valid = rays_to_pixels(
            forward, ca.focal, ca.center, ca.fisheye_factor, ca.size,
            ca.fisheye_distortion, ca.fisheye_crop_radius)
        keep_idx = np.where(keep)[0][valid]
        error = projected[valid] - pm.pts_i[keep_idx]
        observed = pm.pts_i[keep_idx]
        radius = _crop_radius(ca.size, cfg.fisheye_crop_diameter_px,
                              cfg.fisheye_crop_reference_height_px)
        frac = np.linalg.norm(observed - np.asarray(ca.center), axis=1) / radius
        norm = np.linalg.norm(error, axis=1)
        for b in range(5):
            sel = (frac >= b * 0.2) & (frac < (b + 1) * 0.2)
            buckets[b].extend(norm[sel].tolist())
        print(f"  {pm.i + 1}-{pm.j + 1}: px rms={np.sqrt(np.mean(norm ** 2)):6.2f} "
              f"p50={np.percentile(norm, 50):5.2f} p95={np.percentile(norm, 95):6.2f}")

    print("\nresidual rms by radius fraction (0-0.2 ... 0.8-1.0 of lens radius):")
    for b in range(5):
        values = np.asarray(buckets[b])
        if len(values):
            print(f"  r {b * 0.2:.1f}-{(b + 1) * 0.2:.1f}: n={len(values):4d} "
                  f"rms={np.sqrt(np.mean(values ** 2)):6.2f} px "
                  f"median={np.median(values):5.2f}")

    print("\ncameras:")
    for index in sorted(cameras):
        cam = cameras[index]
        yaw = _yaw_deg(cam)
        print(f"  {index + 1}: f={cam.focal:8.1f}px yaw={yaw:8.2f} deg "
              f"R_diag={np.diag(cam.R).round(4)}")
    return 0


def _rays(points: np.ndarray, camera: Camera):
    from panostitch.fisheye import pixels_to_rays
    return pixels_to_rays(points, camera.size, camera.focal, camera.center,
                          camera.fisheye_factor, camera.fisheye_distortion,
                          camera.fisheye_crop_radius)


def _yaw_deg(camera: Camera) -> float:
    forward = camera.R[:, 2]
    return float(np.degrees(np.arctan2(forward[0], forward[2])))


if __name__ == "__main__":
    raise SystemExit(main())
