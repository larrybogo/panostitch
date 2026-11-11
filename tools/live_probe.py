"""Measure how long a colour-slider change takes to reach the panorama.

Aligns, stitches, then moves the brightness slider in a real browser and
reports the request that was sent and the time until the panorama image
changes.  Slow editing is invisible from the outside otherwise: the page can
look idle for half a minute without saying what it is doing.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uiserver import open_page, post, running_app  # noqa: E402

FOLDER = "/home/des/Downloads/Sample Pano /10 opencv_merged"


def wait_idle(url: str, limit: float) -> dict:
    started = time.time()
    while time.time() - started < limit:
        with urllib.request.urlopen(url + "/api/state", timeout=5) as reply:
            state = json.loads(reply.read())
        if state.get("status") not in ("running", "loaded", "idle"):
            return state
        time.sleep(2.0)
    return state


def main() -> int:
    with running_app(FOLDER) as url:
        port = int(url.rsplit(":", 1)[1])
        post(port, "/api/run", {"path": FOLDER,
                                "settings": {"capture_layout": "ring6_zenith_nadir"},
                                "manual_points": {}, "project": {"settings": {}}})
        started = time.time()
        state = wait_idle(url, 400)
        print(f"align: {state.get('status')} {time.time() - started:.1f}s", flush=True)

        started = time.time()
        post(port, "/api/preview", {"settings": {}, "live": False, "live_mode": "render"})
        state = wait_idle(url, 900)
        print(f"stitch: {state.get('status')} {time.time() - started:.1f}s "
              f"panorama={state.get('panorama')}", flush=True)

        playwright, browser, page, errors = open_page(url)
        sent: list[str] = []
        page.on("request", lambda r: sent.append(r.post_data or "")
                if "/api/preview" in r.url else None)
        before = page.evaluate("() => document.getElementById('panoImg').src")
        print("panoramaBase set:", page.evaluate("() => Boolean(window.panoramaBase)"), flush=True)
        page.evaluate("""() => { const e = document.getElementById('toneBrightness');
            e.value = String(Number(e.value) + 0.15);
            e.dispatchEvent(new Event('input', {bubbles:true})); }""")
        started = time.time()
        changed = None
        for _ in range(120):
            page.wait_for_timeout(500)
            if page.evaluate("() => document.getElementById('panoImg').src") != before:
                changed = time.time() - started
                break
        print("slider to visible change:", "none" if changed is None else f"{changed:.1f}s", flush=True)
        print("preview requests:", sent[-3:], flush=True)
        print("errors:", errors[:2] or "none", flush=True)
        browser.close()
        playwright.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
