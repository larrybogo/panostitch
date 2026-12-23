"""Reproduce a stitch in an isolated interpreter and compare it to a baseline.

Run once with --record on the unmodified tree, then with --check on the
working tree. Use the same Python environment for both. No user state is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from fixture_ring import generate_ring

RINGS = ("ring6", "ring8", "ring9", "ring10")


def fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--record", type=Path, metavar="DIRECTORY")
    modes.add_argument("--check", type=Path, metavar="DIRECTORY")
    parser.add_argument("--scenes", nargs="+",
                        default=["horizontal5", "exposure", "handheld", "outlier", "near360", *RINGS])
    parser.add_argument("--alignment-only", action="store_true",
                        help="Compare poses and inliers on builds without a working renderer.")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from panostitch import __version__
    from panostitch.config import StitchConfig
    from panostitch.stitcher import PanoStitcher
    from panostitch.synthetic import SCENARIOS, generate

    root = args.record or args.check
    print(f"Panostitch {__version__} | OpenCV {cv2.__version__} | NumPy {np.__version__}")
    failures = []
    cv2.setNumThreads(1)
    for scene in args.scenes:
        if scene not in SCENARIOS and scene not in RINGS:
            parser.error(f"Unknown scene: {scene}")
        directory = root / scene
        manifest = directory / ("alignment.json" if args.alignment_only else "result.json")
        if args.record:
            if manifest.exists():
                parser.error(f"Refusing to overwrite a reference: {manifest}")
            directory.mkdir(parents=True, exist_ok=True)
            if not any(directory.glob("img_*.png")):
                if scene in RINGS:
                    generate_ring(directory, int(scene[4:]))
                else:
                    generate(scene, str(directory), seed=3 if scene == "outlier" else 11)
        files = sorted(directory.glob("img_*.png"))
        if not files:
            parser.error(f"Missing source frames: {directory}")
        images = [cv2.imread(str(p)) for p in files]
        cv2.setRNGSeed(11)
        start = time.perf_counter()
        cfg = StitchConfig(save_diagnostics=False, seam_megapix=0.05)
        if scene in RINGS:
            from panostitch.gui import _build_config

            cfg = _build_config({"cpu_threads": 1}, directory)
            cfg.compose_megapix = 1.0
        result = PanoStitcher(cfg).stitch(images, render=not args.alignment_only)
        elapsed = time.perf_counter() - start
        stats = {
            "frames": [fingerprint(img) for img in images],
            "kept": list(map(int, result.topology.kept)),
            "rejected": list(map(int, result.topology.rejected)),
            "shape": list(result.panorama.shape),
            "pixels": fingerprint(result.panorama),
            "owners": fingerprint(result.label_map),
            "rms": float(result.ba_report.rms_after),
            "cameras": {str(i): fingerprint(c.R) for i, c in result.cameras.items()},
            "focal": {str(i): float(c.focal) for i, c in result.cameras.items()},
        }
        if args.record:
            manifest.write_text(json.dumps(stats, indent=2), encoding="utf-8")
            outcome = "recorded"
        else:
            expected = json.loads(manifest.read_text(encoding="utf-8"))
            changed = [k for k in stats if stats[k] != expected.get(k)]
            outcome = "identical" if not changed else "DIFFERENT: " + ", ".join(changed)
            if changed:
                failures.append(scene)
        h, w = result.panorama.shape[:2]
        size = "alignment" if args.alignment_only else f"{w}x{h}"
        print(f"{scene}: {size}, {len(stats['kept'])}/{len(files)} kept, "
              f"RMS {stats['rms']:.5f}px, {elapsed:.2f}s: {outcome}",
              flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
