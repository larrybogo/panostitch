"""Render the Panostitch page and save a screenshot.

Starts the app against a scratch HOME, optionally loads a folder, optionally
clicks elements, then screenshots and reports any JavaScript errors alongside
the image.  That way a page that looks fine but is broken in the console does
not pass unnoticed.

    ./.venv/bin/python tools/ui_shot.py --out .cache/ui.png [--folder PATH]
                                        [--click setupCamera] [--full]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uiserver import open_page, running_app  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=".cache/ui.png")
    parser.add_argument("--folder", default="")
    parser.add_argument("--click", action="append", default=[])
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--width", type=int, default=1366)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--wait", type=float, default=1.5)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with running_app(args.folder) as url:
        playwright, browser, page, errors = open_page(url)
        try:
            page.set_viewport_size({"width": args.width, "height": args.height})
            for element_id in args.click:
                page.click(f"#{element_id}")
                page.wait_for_timeout(700)
            page.wait_for_timeout(int(args.wait * 1000))
            page.screenshot(path=str(out), full_page=args.full)
        finally:
            browser.close()
            playwright.stop()
    print(out)
    if errors:
        print("JavaScript errors on this page:", file=sys.stderr)
        for error in errors[:5]:
            print("  -", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
