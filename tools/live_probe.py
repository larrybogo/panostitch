"""Measure a brightness change from the real slider to a decoded panorama.

    python tools/live_probe.py --folder /path/to/fisheye-frames

The capture can also be selected with PANOSTITCH_SAMPLE. All edits use a
temporary home. A failed request, provisional render or page error fails the
check, even when the old panorama is still visible.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from readme_shots import wait
from uiserver import open_page, running_app


def probe(page, folder):
    wait(page, "idle")
    page.evaluate("folder => loadFolder(folder)", str(folder.resolve()))
    wait(page, "loaded")
    page.click("#run")
    state = wait(page, "aligned")
    if not page.is_enabled("#preview"):
        raise RuntimeError(f"No usable cameras after matching {state['images']} frames.")
    page.click("#preview")
    wait(page, "done")
    page.evaluate("$('panoImg').decode()")
    before = page.locator("#panoImg").get_attribute("src")
    slider = page.locator("#panoToneBrightness")
    slider.evaluate("el => { el.closest('details').open = true; }")
    slider.focus()
    value = float(slider.input_value())
    started = time.perf_counter()
    with page.expect_request("**/api/preview", timeout=10000) as sent:
        slider.press("ArrowRight" if value < 1 else "ArrowLeft")
    payload = sent.value.post_data_json
    if not payload.get("live") or payload["settings"]["tone_brightness"] == value:
        raise RuntimeError("No live brightness adjustment reached the server.")
    page.wait_for_function("""src => !busy() && (lastState.status === 'error' ||
        ($('panoImg').getAttribute('src') !== src && !lastState.provisional))""", arg=before,
                           timeout=120000)
    if not page.is_enabled("#save"):
        raise RuntimeError(page.inner_text("#status"))
    page.evaluate("$('panoImg').decode()")
    elapsed = time.perf_counter() - started
    print(f"Brightness {value:g} → {float(slider.input_value()):g}: "
          f"{elapsed:.2f} s to a decoded preview ({payload['live_mode']}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=os.environ.get("PANOSTITCH_SAMPLE"))
    args = parser.parse_args()
    if not args.folder or not args.folder.is_dir():
        parser.error("Supply a capture with --folder or PANOSTITCH_SAMPLE.")
    with running_app() as url:
        playwright, browser, page, errors = open_page(url)
        try:
            probe(page, args.folder)
            if errors:
                raise RuntimeError("; ".join(errors[:3]))
        finally:
            browser.close()
            playwright.stop()


if __name__ == "__main__":
    main()
