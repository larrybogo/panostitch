"""Decompose the pairwise residual into radial and tangential parts.

A constant radial offset is a principal-point error, a radial offset that
grows with radius is a focal-length error, a radial offset that grows with
r^3 is the a/b/c distortion polynomial, and an unstructured scatter is
matching noise or parallax.

    python tools/residual_field.py "/path/project.panostitch" --cache .cache/feat.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panostitch.bundle_adjust import bundle_adjust                     # noqa: E402
from panostitch.camera import initialize_cameras                      # noqa: E402
from panostitch.fisheye import (crop_radius, pixels_to_rays,          # noqa: E402
                                 rays_to_pixels)
from panostitch.gui import _build_config                              # noqa: E402
from panostitch.match_graph import build_topology                     # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--variant", choices=("layout", "generic"), default="layout")
    args = ap.parse_args(argv)

    with open(args.project, encoding="utf-8") as handle:
        project = json.load(handle)
    cfg = _build_config(project.get("settings", {}), Path("/tmp/panostitch-field"))
    if args.variant == "generic":
        cfg.capture_layout = "auto"
    with open(args.cache, "rb") as handle:
        cached = pickle.load(handle)
    features, pairs = cached["features"], cached["pairs"]

    topo = build_topology(len(features), pairs)
    cameras = initialize_cameras(features, topo, cfg)
    report = bundle_adjust(cameras, topo, cfg)
    print(f"BA rms {report.rms_before:.2f} -> {report.rms_after:.2f} px "
          f"converged={report.converged}")

    rows = []
    for pm in pairs:
        ca, cb = cameras[pm.i], cameras[pm.j]
        rays_b, ok_b = pixels_to_rays(pm.pts_j, cb.size, cb.focal, cb.center,
                                      cb.fisheye_factor, cb.fisheye_distortion,
                                      cb.fisheye_crop_radius)
        rays_a, ok_a = pixels_to_rays(pm.pts_i, ca.size, ca.focal, ca.center,
                                      ca.fisheye_factor, ca.fisheye_distortion,
                                      ca.fisheye_crop_radius)
        keep = ok_a & ok_b
        forward = rays_b[keep] @ (ca.R.T @ cb.R).T
        projected, valid = rays_to_pixels(
            forward, ca.focal, ca.center, ca.fisheye_factor, ca.size,
            ca.fisheye_distortion, ca.fisheye_crop_radius)
        idx = np.flatnonzero(keep)[valid]
        observed = pm.pts_i[idx]
        error = projected[valid] - observed

        center = np.asarray(ca.center, dtype=np.float64)
        offset = observed - center
        radius = crop_radius(ca.size, cfg.fisheye_crop_diameter_px,
                             cfg.fisheye_crop_reference_height_px)
        frac = np.linalg.norm(offset, axis=1) / radius
        unit = offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-9)
        radial = np.sum(error * unit, axis=1)
        tangential = error[:, 0] * (-unit[:, 1]) + error[:, 1] * unit[:, 0]
        for k in range(len(error)):
            rows.append((pm.i, pm.j, frac[k], radial[k], tangential[k]))

    data = np.asarray(rows)
    print(f"\n{len(data)} observations\n")
    print(" radius    n    radial mean   radial sd   tangential sd   |err| p50")
    for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)):
        sel = (data[:, 2] >= lo) & (data[:, 2] < hi)
        if sel.sum() < 5:
            continue
        r = data[sel, 3]
        t = data[sel, 4]
        print(f" {lo:.1f}-{hi:.1f} {sel.sum():5d}   {r.mean():+9.2f}px  "
              f"{r.std():9.2f}px  {t.std():11.2f}px  "
              f"{np.percentile(np.hypot(r, t), 50):8.2f}px")

    # A focal-length error is antisymmetric under 180 degrees in the image
    # (left column shifts out, right column shifts in).  Fit radial = alpha*r
    # to see how much of the residual a single focal scale could remove.
    r = data[:, 3]
    f = data[:, 2]
    alpha = float(np.sum(r * f) / max(np.sum(f * f), 1e-9))
    print(f"\nbest single-parameter radial scale: {alpha:+.3f} px per unit radius")
    print(f"  residual after removing it: {np.std(r - alpha * f):.2f}px "
          f"(was {np.std(r):.2f}px)")

    for i, j in sorted({(int(a), int(b)) for a, b in data[:, :2]}):
        sel = (data[:, 0] == i) & (data[:, 1] == j)
        r = data[sel, 3]
        t = data[sel, 4]
        print(f"  {i + 1}-{j + 1}: n={sel.sum():3d} radial {r.mean():+6.2f}±{r.std():5.2f} "
              f"tangential {t.mean():+6.2f}±{t.std():5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
