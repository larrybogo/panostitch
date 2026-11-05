"""Sweep lens-model parameters against the matched points of a project.

For each candidate horizontal field of view (and fisheye projection factor)
the pairwise rotation is re-fitted with Kabsch on the cached correspondences
and the residual is reported in pixels.  The minimum tells us whether the
bundled lens profile is the thing limiting the stitch.

    python tools/lens_sweep.py "/path/project.panostitch" --cache .cache/feat.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panostitch2.config import StitchConfig                    # noqa: E402
from panostitch2.fisheye import (crop_radius, focal_pixels, lens_center,  # noqa: E402
                                 kabsch_rotation, pixels_to_rays, rays_to_pixels)
from panostitch2.gui import _build_config                      # noqa: E402


def evaluate(pairs, sizes, cfg: StitchConfig, fov_deg: float, factor: float,
             shift=(0.0, 0.0), distort_scale: float = 1.0) -> float:
    errs = []
    for pm in pairs:
        size_i, size_j = sizes[pm.i], sizes[pm.j]
        crop_i = crop_radius(size_i, cfg.fisheye_crop_diameter_px,
                             cfg.fisheye_crop_reference_height_px)
        crop_j = crop_radius(size_j, cfg.fisheye_crop_diameter_px,
                             cfg.fisheye_crop_reference_height_px)
        f_i = focal_pixels(size_i, fov_deg, factor, crop_i)
        f_j = focal_pixels(size_j, fov_deg, factor, crop_j)
        c_i = lens_center(size_i, cfg.lens_shift_long_pct, cfg.lens_shift_short_pct)
        c_j = lens_center(size_j, cfg.lens_shift_long_pct, cfg.lens_shift_short_pct)
        c_i = (c_i[0] + shift[0], c_i[1] + shift[1])
        c_j = (c_j[0] + shift[0], c_j[1] + shift[1])
        dist = tuple(v * distort_scale for v in
                     (cfg.fisheye_a, cfg.fisheye_b, cfg.fisheye_c))
        rays_i, ok_i = pixels_to_rays(pm.pts_i, size_i, f_i, c_i, factor, dist, crop_i)
        rays_j, ok_j = pixels_to_rays(pm.pts_j, size_j, f_j, c_j, factor, dist, crop_j)
        keep = ok_i & ok_j
        if keep.sum() < 6:
            continue
        R = kabsch_rotation(rays_j[keep], rays_i[keep])
        pred = rays_j[keep] @ R.T
        angular = np.degrees(np.arccos(np.clip(np.sum(pred * rays_i[keep], axis=1), -1, 1)))
        errs.append(np.median(angular) * np.pi / 180.0 * f_i)
    return float(np.median(errs)) if errs else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--step", type=float, default=5.0)
    args = ap.parse_args(argv)

    import json
    with open(args.project) as handle:
        project = json.load(handle)
    cfg = _build_config(project.get("settings", {}), Path("/tmp/panostitch2-sweep"))
    with open(args.cache, "rb") as handle:
        cached = pickle.load(handle)
    pairs = cached["pairs"]
    sizes = [tuple(f.size) for f in cached["features"]]
    print(f"{len(pairs)} pairs, baseline fov={cfg.fisheye_horizontal_fov_deg} "
          f"factor={cfg.fisheye_factor}")

    print("\nfisheye horizontal FOV sweep (factor fixed):")
    best = (1e9, None)
    for fov in np.arange(100.0, 180.1, args.step):
        err = evaluate(pairs, sizes, cfg, float(fov), cfg.fisheye_factor)
        flag = ""
        if err < best[0]:
            best = (err, fov)
            flag = " <-"
        print(f"  fov {fov:6.1f} deg -> median residual {err:6.2f} px{flag}")
    print(f"best fov {best[1]:.1f} deg at {best[0]:.2f} px "
          f"(baseline {cfg.fisheye_horizontal_fov_deg} deg)")

    print("\nprincipal-point (lens shift) sweep, +/-60 px:")
    best_shift = (1e9, 0.0, 0.0)
    for dx in np.arange(-60, 61, 15):
        row = []
        for dy in np.arange(-60, 61, 15):
            err = evaluate(pairs, sizes, cfg, cfg.fisheye_horizontal_fov_deg,
                           cfg.fisheye_factor, shift=(float(dx), float(dy)))
            row.append(f"{err:5.1f}")
            if err < best_shift[0]:
                best_shift = (err, float(dx), float(dy))
        print(f"  dx={dx:+5.0f}: " + " ".join(row))
    print(f"  best shift dx={best_shift[1]:+.0f} dy={best_shift[2]:+.0f} "
          f"-> {best_shift[0]:.2f} px")

    print("\ndistortion (a,b,c) scale sweep:")
    for ds in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        err = evaluate(pairs, sizes, cfg, cfg.fisheye_horizontal_fov_deg,
                       cfg.fisheye_factor, distort_scale=ds)
        print(f"  scale {ds:4.2f} -> {err:6.2f} px")

    print("\nprojection factor sweep (best fov):")
    for factor in (-0.35, -0.4, -0.5, -0.6, -0.75, -1.0):
        err = evaluate(pairs, sizes, cfg, best[1], factor)
        print(f"  factor {factor:5.2f} -> median residual {err:6.2f} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
