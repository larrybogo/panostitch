"""Report the per-image exposure gains an overlap solve would apply.

Reproduces the pipeline up to gain compensation and prints the multipliers,
so a brightness step between images can be attributed to exposure rather than
to scene content.

    python tools/exposure_report.py "/path/project.panostitch" --cache .cache/feat.pkl
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panostitch.bundle_adjust import bundle_adjust                     # noqa: E402
from panostitch.camera import initialize_cameras                      # noqa: E402
from panostitch.gain_compensate import compute_gains      # noqa: E402
from panostitch.gui import _build_config                              # noqa: E402
from panostitch.image_io import imread                               # noqa: E402
from panostitch.services.frames import _ordered_image_files           # noqa: E402
from panostitch.match_graph import build_topology                     # noqa: E402
from panostitch.project import scaled_camera, unwrap_longitudes, warp_image  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--seam-megapix", type=float, default=0.3)
    ap.add_argument("--linear", action="store_true",
                    help="estimate gains in linear light instead of sRGB")
    args = ap.parse_args(argv)

    with open(args.project, encoding="utf-8") as handle:
        project = json.load(handle)
    folder = project["image_folder"]
    files = _ordered_image_files(folder, project.get("image_order"), set(project.get("excluded_images") or []))
    cfg = _build_config(project.get("settings", {}), Path("/tmp/panostitch-exp"))
    cfg.exposure_compensation = True
    cfg.save_diagnostics = False

    with open(args.cache, "rb") as handle:
        cached = pickle.load(handle)
    features, pairs = cached["features"], cached["pairs"]
    images = [imread(f) for f in files]
    if any(image is None for image in images):
        raise SystemExit("could not read every source image")

    topo = build_topology(len(images), pairs)
    cameras = initialize_cameras(features, topo, cfg)
    report = bundle_adjust(cameras, topo, cfg)
    print(f"BA rms {report.rms_before:.2f} -> {report.rms_after:.2f} px "
          f"converged={report.converged}")

    theta = unwrap_longitudes(cameras, topo.tree_edges, topo.reference,
                              cfg.capture_layout)
    scale_full = float(np.median([c.focal for c in cameras.values()]))
    warps = []
    for index in sorted(cameras):
        img = images[index]
        h, w = img.shape[:2]
        sf = min(1.0, math.sqrt(args.seam_megapix * 1e6 / (w * h)))
        small = (cv2.resize(img, None, fx=sf, fy=sf, interpolation=cv2.INTER_AREA)
                 if sf < 1 else img)
        cam = scaled_camera(cameras[index], small.shape[1] / w)
        if args.linear:
            small = _to_linear(small)
        warps.append(warp_image(small, cam, scale_full * sf, cfg.surface, theta[index]))

    gains = compute_gains(warps, cfg)
    print(f"\nper-image gains (exposure_compensation=True, "
          f"white_balance={cfg.white_balance}):")
    for index in sorted(gains):
        g = gains[index]
        print(f"  image {index + 1}: R {g[0]:5.3f}  G {g[1]:5.3f}  B {g[2]:5.3f}   "
              f"luma {0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]:5.3f}")

    # Overlap brightness ratio before compensation, the thing the gain hides.
    print("\nraw mean luma over each overlap (before gain):")
    for pm in pairs:
        a, b = warps[pm.i], warps[pm.j]
        sa, sb = _overlap(a, b)
        if sa is None:
            continue
        both = (a.mask[sa] > 0) & (b.mask[sb] > 0)
        if both.sum() < 50:
            continue
        la = cv2.cvtColor(a.image[sa], cv2.COLOR_BGR2GRAY)[both].mean()
        lb = cv2.cvtColor(b.image[sb], cv2.COLOR_BGR2GRAY)[both].mean()
        print(f"  {pm.i + 1}-{pm.j + 1}: {la:6.1f} vs {lb:6.1f}  "
              f"ratio {lb / max(la, 1e-6):5.3f}  (n={int(both.sum())})")

    if args.linear:
        print("\n(linear-light gains are relative to linear values; apply with "
              "the same sRGB round-trip to compare)")
    return 0


def _overlap(a, b):
    ax, ay = a.corner
    bx, by = b.corner
    ah, aw = a.mask.shape
    bh, bw = b.mask.shape
    x0, x1 = max(ax, bx), min(ax + aw, bx + bw)
    y0, y1 = max(ay, by), min(ay + ah, by + bh)
    if x0 >= x1 or y0 >= y1:
        return None, None
    return ((slice(y0 - ay, y1 - ay), slice(x0 - ax, x1 - ax)),
            (slice(y0 - by, y1 - by), slice(x0 - bx, x1 - bx)))


def _to_linear(img: np.ndarray) -> np.ndarray:
    table = np.arange(256, dtype=np.float32) / 255.0
    linear = np.where(table <= 0.04045, table / 12.92,
                      ((table + 0.055) / 1.055) ** 2.4) * 255.0
    return cv2.LUT(img, linear.astype(np.float32))


if __name__ == "__main__":
    raise SystemExit(main())
