"""Estimate how strongly this lens vignettes, from the matched points.

For every verified correspondence the same world point is seen at two radii
in two images, so

    log I_i - log I_j = (log g_j - log g_i) + log V(r_i) - log V(r_j)

With V(r) = 1 - a*r^2 - b*r^4 this is linear in (a, b) plus one gain per
image, so a single least-squares fit tells us both.  If the fitted falloff at
r = 1 is a few percent, a global gain is enough; if it is large, per-pixel
vignetting correction is required for seamless overlaps.

    python tools/vignetting_report.py "/path/project.panostitch" --cache .cache/feat.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panostitch.bundle_adjust import bundle_adjust                      # noqa: E402
from panostitch.camera import initialize_cameras                       # noqa: E402
from panostitch.fisheye import crop_radius                             # noqa: E402
from panostitch.gui import _build_config                               # noqa: E402
from panostitch.image_io import imread                                # noqa: E402
from panostitch.services.frames import _ordered_image_files            # noqa: E402
from panostitch.match_graph import build_topology                      # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--patch", type=int, default=2,
                    help="half-size of the intensity sampling patch")
    args = ap.parse_args(argv)

    with open(args.project, encoding="utf-8") as handle:
        project = json.load(handle)
    cfg = _build_config(project.get("settings", {}), Path("/tmp/panostitch-vig"))
    folder = Path(project["image_folder"])
    names = [p.name for p in _ordered_image_files(str(folder), project.get("image_order"),
                                                 set(project.get("excluded_images") or []))]
    images = [imread(folder / name, cv2.IMREAD_GRAYSCALE) for name in names]
    if any(image is None for image in images):
        raise SystemExit("could not read every source image")

    with open(args.cache, "rb") as handle:
        cached = pickle.load(handle)
    features, pairs = cached["features"], cached["pairs"]
    topo = build_topology(len(images), pairs)
    cameras = initialize_cameras(features, topo, cfg)
    bundle_adjust(cameras, topo, cfg)

    radius = crop_radius(images[0].shape[::-1], cfg.fisheye_crop_diameter_px,
                         cfg.fisheye_crop_reference_height_px)
    n = len(images)
    rows, rhs, stats = [], [], []
    for pm in pairs:
        for (xi, yi), (xj, yj) in zip(pm.pts_i, pm.pts_j):
            ii = _sample(images[pm.i], xi, yi, args.patch)
            jj = _sample(images[pm.j], xj, yj, args.patch)
            if ii is None or jj is None:
                continue
            if ii <= 8 or jj <= 8:
                continue
            ci = cameras[pm.i].center
            cj = cameras[pm.j].center
            ri = min(1.0, float(np.hypot(xi - ci[0], yi - ci[1])) / radius)
            rj = min(1.0, float(np.hypot(xj - cj[0], yj - cj[1])) / radius)
            # unknowns: log gains for images 1..n-1, then a, b
            row = np.zeros(n + 1)
            if pm.i != 0:
                row[pm.i - 1] = 1.0
            if pm.j != 0:
                row[pm.j - 1] = -1.0
            row[n - 1] = -(ri ** 2) + (rj ** 2)       # coefficient of a
            row[n] = -(ri ** 4) + (rj ** 4)           # coefficient of b
            rows.append(row)
            rhs.append(np.log(jj) - np.log(ii))
            stats.append((ri, rj, ii, jj))

    if len(rows) < 20:
        raise SystemExit("not enough usable correspondences")
    A = np.asarray(rows)
    b = np.asarray(rhs)
    solution, *_ = np.linalg.lstsq(A, b, rcond=None)
    a, bb = solution[n - 1], solution[n]
    print(f"{len(rows)} correspondences from {len(pairs)} pairs")
    print("\nvignetting model V(r) = 1 - a*r^2 - b*r^4")
    print(f"  a = {a:+.4f}   b = {bb:+.4f}")
    for r in (0.25, 0.5, 0.75, 0.9, 1.0):
        v = 1.0 - a * r ** 2 - bb * r ** 4
        print(f"  r={r:.2f}: V={v:5.3f}  ({100 * (v - 1):+5.1f}%)")
    print("\nimplied exposure gain per image (1.0 = reference):")
    for index in range(n):
        value = 1.0 if index == 0 else float(np.exp(-solution[index - 1]))
        print(f"  image {index + 1}: {value:5.3f}")
    return 0


def _sample(image: np.ndarray, x: float, y: float, patch: int):
    ix, iy = int(round(x)), int(round(y))
    if ix < patch or iy < patch or ix >= image.shape[1] - patch or iy >= image.shape[0] - patch:
        return None
    block = image[iy - patch:iy + patch + 1, ix - patch:ix + patch + 1]
    return float(block.mean())


if __name__ == "__main__":
    raise SystemExit(main())
