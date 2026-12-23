from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

import numpy as np

from .config import StitchConfig
from .image_io import imread
from .services.storage import write_image
from .stitcher import PanoStitcher
from .synthetic import SCENARIOS, generate

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def load_images(path: str) -> List[np.ndarray]:
    root = Path(path).expanduser()
    if not root.is_dir():
        sys.exit(f"image directory not found: {path!r}")
    files = sorted((f for f in root.iterdir() if f.is_file() and not f.name.startswith(".")
                    and f.suffix.lower() in IMG_EXTS), key=lambda f: f.name)
    if not files:
        sys.exit(f"no images found in {path!r}")
    imgs = []
    for f in files:
        im = imread(f)
        if im is None:
            sys.exit(f"failed to read {f!r}")
        imgs.append(im)
    print(f"loaded {len(imgs)} images from {path}")
    return imgs


def _add_stitch_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--surface", choices=("spherical", "cylindrical"),
                   default="spherical")
    p.add_argument("--detector", choices=("sift", "orb", "akaze"),
                   default="sift")
    p.add_argument("--shared-focal", action="store_true")
    p.add_argument("--no-wave-correct", action="store_true")
    p.add_argument("--capture-layout",
                   choices=("auto", "custom", "ring6_zenith_nadir"),
                   default="auto",
                   help="capture geometry; use ring6_zenith_nadir for six level ring images plus optional zenith/nadir")
    p.add_argument("--seam-megapix", type=float, default=0.1)
    p.add_argument("--compose-megapix", type=float, default=-1.0)
    p.add_argument("--blend-bands", type=int, default=5)
    p.add_argument("--min-inliers", type=int, default=30)
    p.add_argument("--diag-dir", default=None,
                   help="diagnostics output dir (default: <out>_diag)")
    p.add_argument("--no-diagnostics", action="store_true")


def _config_from(args, default_diag: str) -> StitchConfig:
    return StitchConfig(
        surface=args.surface,
        detector=args.detector,
        shared_focal=args.shared_focal,
        wave_correct=not args.no_wave_correct,
        capture_layout=args.capture_layout,
        seam_megapix=args.seam_megapix,
        compose_megapix=args.compose_megapix,
        blend_bands=args.blend_bands,
        min_inliers=args.min_inliers,
        save_diagnostics=not args.no_diagnostics,
        diag_dir=args.diag_dir or default_diag,
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="panostitch")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a synthetic test dataset")
    g.add_argument("--scenario", choices=SCENARIOS, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=11)

    s = sub.add_parser("stitch", help="stitch a directory of images")
    s.add_argument("input", help="directory of overlapping images")
    s.add_argument("--out", default="panorama.png")
    _add_stitch_flags(s)

    b = sub.add_parser("benchmark",
                       help="compare vs cv2.Stitcher and homography chaining")
    b.add_argument("input")
    b.add_argument("--out", default="benchmark_out")
    _add_stitch_flags(b)

    ui = sub.add_parser("gui", help="open the local panorama workspace in a browser")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8765)
    ui.add_argument("--path", default="")
    ui.add_argument("--no-browser", action="store_true")
    ui.add_argument("--allow-multiple", action="store_true",
                    help="start another server even if one is already running")

    desk = sub.add_parser("desktop",
                          help="open the same interface in a Panostitch window")
    desk.add_argument("--host", default="127.0.0.1")
    desk.add_argument("--port", type=int, default=8765)
    desk.add_argument("--path", default="")
    desk.add_argument("--allow-multiple", action="store_true",
                      help="start another server even if one is already running")

    args = ap.parse_args(argv)

    if args.cmd == "generate":
        paths = generate(args.scenario, args.out, args.seed)
        print(f"wrote {len(paths)} views + ground_truth.json to {args.out}")
        return

    if args.cmd == "stitch":
        target = Path(args.out).expanduser()
        if target.exists() and target.parent.resolve() == Path(args.input).expanduser().resolve():
            ap.error("Choose an output outside the source images or use a new filename.")
        images = load_images(args.input)
        cfg = _config_from(args, os.path.splitext(str(target))[0] + "_diag")
        result = PanoStitcher(cfg).stitch(images)
        try:
            write_image(target, result.panorama)
        except OSError as error:
            sys.exit(f"could not save {target}: {error}")
        r = result.ba_report
        print(f"\nkept {len(result.topology.kept)} images, "
              f"rejected {result.topology.rejected or 'none'}")
        print(f"BA: rms {r.rms_before:.2f}px -> {r.rms_after:.2f}px "
              f"in {r.iterations} iterations (converged={r.converged})")
        print("\n" + result.timer.table())
        print(f"\npanorama ({result.panorama.shape[1]}x"
              f"{result.panorama.shape[0]}) -> {args.out}")
        if cfg.save_diagnostics:
            print(f"diagnostics -> {cfg.diag_dir}/")
        return

    if args.cmd == "benchmark":
        from .benchmark import run_benchmark
        cfg = _config_from(args, os.path.join(args.out, "diag"))
        run_benchmark(args.input, args.out, cfg)
        return

    if args.cmd == "gui":
        from .gui import launch
        launch(args.host, args.port, args.path, not args.no_browser,
               args.allow_multiple)

    if args.cmd == "desktop":
        from .desktop import main as desktop_main
        desktop_main(args.host, args.port, args.path, args.allow_multiple)


if __name__ == "__main__":
    main()
