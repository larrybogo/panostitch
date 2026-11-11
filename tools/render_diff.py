"""Compare two screenshots and report which regions moved.

Layout work needs a way to see what a change actually did.  This reports the
bounding boxes of changed areas so "everything shifted 3 px" is visible without
inspecting the whole image.

    ./.venv/bin/python tools/render_diff.py before.png after.png [--out diff.png]
"""
from __future__ import annotations

import argparse
import sys

from PIL import Image, ImageChops


def regions(a: Image.Image, b: Image.Image, threshold: int = 24,
            gap: int = 6) -> list[tuple[int, int, int, int]]:
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    mask = diff.convert("L").point(lambda value: 255 if value > threshold else 0)
    boxes = mask.getbbox()
    if boxes is None:
        return []
    # Split the changed area into row bands so separate moved elements are
    # reported separately rather than as one full-page rectangle.
    width, height = mask.size
    pixels = mask.load()
    bands: list[tuple[int, int]] = []
    start = None
    for y in range(height):
        row_changed = any(pixels[x, y] for x in range(0, width, 3))
        if row_changed and start is None:
            start = y
        elif not row_changed and start is not None:
            if y - start > gap:
                bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, height))
    out = []
    for top, bottom in bands:
        strip = mask.crop((0, top, width, bottom))
        box = strip.getbbox()
        if box:
            out.append((box[0], top + box[1], box[2], top + box[3]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--out", default="")
    parser.add_argument("--threshold", type=int, default=24)
    args = parser.parse_args()

    a = Image.open(args.before)
    b = Image.open(args.after)
    if a.size != b.size:
        print(f"size changed: {a.size} -> {b.size}")
    changed = regions(a, b, args.threshold)
    if not changed:
        print("no visible change")
        return 0
    print(f"{len(changed)} changed region(s):")
    for left, top, right, bottom in changed:
        print(f"  x {left:4d}-{right:4d}  y {top:4d}-{bottom:4d}  "
              f"({right - left}x{bottom - top})")
    if args.out:
        diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        diff.save(args.out)
        print("diff image:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
