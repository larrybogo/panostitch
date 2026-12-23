"""Per-pair residual report for a capture.

Solves the capture and prints the angular residual for every pair, converted to
pixels at the capture's own scale, so it is obvious which connections carry the
error. Built for the nadir work: an overall median hides that the bottom of the
panorama is where the disagreement lives.

    PANOSTITCH_SAMPLE=~/Panos/terrace ./.venv/bin/python tools/residuals.py \
        [--project FILE] [--top 10]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from panostitch.bundle_adjust import (  # noqa: E402
    _fisheye_observations, _fisheye_residuals, bundle_adjust,
)
from panostitch.camera import initialize_cameras  # noqa: E402
from panostitch.detector import detect_features  # noqa: E402
from panostitch.gui import _build_config  # noqa: E402
from panostitch.image_io import imread  # noqa: E402
from panostitch.services.frames import _ordered_image_files  # noqa: E402
from panostitch.match_graph import build_topology  # noqa: E402
from panostitch.matcher import candidate_pairs, match_all_pairs  # noqa: E402

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="")
    parser.add_argument("--top", type=int, default=0, help="Show the N worst pairs (default: all)")
    parser.add_argument("--megapix", type=float, default=1.5)
    args = parser.parse_args()

    project = json.loads(Path(args.project).read_text(encoding="utf-8")) if args.project else {}
    folder = os.environ.get("PANOSTITCH_SAMPLE") or project.get("image_folder")
    if not folder:
        print("set PANOSTITCH_SAMPLE or choose a project with --project", file=sys.stderr)
        return 2
    files = _ordered_image_files(folder, project.get("image_order"), set(project.get("excluded_images") or []))
    if not files:
        print("no frames in", folder, file=sys.stderr)
        return 2
    settings = project.get("settings", {})
    images = [imread(path) for path in files]
    if any(image is None for image in images):
        raise SystemExit("Could not read every source frame.")

    cfg = _build_config(settings, ROOT / ".cache" / "residuals")
    cfg.save_diagnostics = False
    cfg.work_megapix = args.megapix
    if not cfg.capture_layout:
        cfg.capture_layout = "ring6_zenith_nadir"

    features = detect_features(images, cfg)
    pairs = match_all_pairs(features, cfg,
                            candidates=candidate_pairs(len(features), cfg.capture_layout))
    topology = build_topology(len(features), pairs)
    cameras = initialize_cameras(features, topology, cfg)
    report = bundle_adjust(cameras, topology, cfg)

    observations = _fisheye_observations(cameras, topology, cfg.manual_observation_weight)
    order = sorted(cameras)
    slot = {key: index for index, key in enumerate(order)}
    per_pair: dict[tuple[int, int], list[np.ndarray]] = {}
    for observation in observations:
        residual = _fisheye_residuals([cameras[key] for key in order], [observation],
                                      slot, weighted=False)
        pixels = np.linalg.norm(residual.reshape(-1, 3), axis=1) * cameras[observation.target].focal
        key = (min(observation.source, observation.target),
               max(observation.source, observation.target))
        per_pair.setdefault(key, []).append(pixels)

    print(f"frames {len(features)} | pairs {len(pairs)} | kept {len(topology.kept)}")
    print(f"bundle adjustment: rms {report.rms_before:.0f} -> {report.rms_after:.1f}")
    print()
    print(f"{'pair':>7} {'observations':>12} {'median':>8} {'p90':>8} {'max':>8}")
    rows = []
    for (a, b), values in per_pair.items():
        flat = np.concatenate(values)
        rows.append((a + 1, b + 1, len(flat), float(np.median(flat)),
                     float(np.percentile(flat, 90)), float(flat.max())))
    for row in sorted(rows, key=lambda r: -r[3])[:max(0, args.top) or None]:
        if row[0] >= 10 or row[1] >= 10:
            marker = "  <- patch (not solved, fills holes only)"
        elif row[0] > 6 or row[1] > 6:
            marker = "  <- polar"
        else:
            marker = ""
        print(f"{row[0]:>3}-{row[1]:<3} {row[2]:>12} {row[3]:>8.2f} "
              f"{row[4]:>8.2f} {row[5]:>8.2f}{marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
