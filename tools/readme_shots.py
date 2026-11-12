"""Capture the screenshots used in the README from the terrace sample set.

Aligns and stitches the ten frames, then saves three views: the workflow with
the frames loaded, the control-point overlay for a pair, and the stitched
panorama with the seam map.  Slow by nature -- it runs the real pipeline.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uiserver import open_page, post, running_app  # noqa: E402

FOLDER = os.environ.get("PANOSTITCH_SAMPLE", "")
OUT = Path(__file__).resolve().parent.parent / "assets"


def wait_done(url: str, limit: float) -> dict:
    started = time.time()
    state = {}
    while time.time() - started < limit:
        with urllib.request.urlopen(url + "/api/state", timeout=5) as reply:
            state = json.loads(reply.read())
        if state.get("status") not in ("running", "idle", "loaded"):
            return state
        time.sleep(3.0)
    return state


def main() -> int:
    OUT.mkdir(exist_ok=True)
    with running_app(FOLDER) as url:
        port = int(url.rsplit(":", 1)[1])
        playwright, browser, page, errors = open_page(url)
        try:
            page.screenshot(path=str(OUT / "workflow.png"))
            # dropped-down camera settings
            page.click("#setupCamera"); page.wait_for_timeout(600)
            page.screenshot(path=str(OUT / "camera-setup.png"))
            page.click("#setupCamera"); page.wait_for_timeout(300)

            post(port, "/api/run", {"path": FOLDER,
                                    "settings": {"capture_layout": "ring6_zenith_nadir"},
                                    "manual_points": {}, "project": {"settings": {}}})
            state = wait_done(url, 400)
            print("align:", state.get("status"), flush=True)
            page.wait_for_timeout(1500)
            page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "pair-overlay.png"))

            post(port, "/api/preview", {"settings": {}, "live": False, "live_mode": "render"})
            state = wait_done(url, 900)
            print("stitch:", state.get("status"), flush=True)
            page.reload(wait_until="load"); page.wait_for_timeout(2500)
            page.evaluate("""() => { const t = document.getElementById('panoMapToggle');
                if (t && !t.disabled) t.click(); }""")
            page.wait_for_timeout(1200)
            page.evaluate("() => document.getElementById('panoPanel').scrollIntoView({block:'start'})")
            page.wait_for_timeout(600)
            page.screenshot(path=str(OUT / "stitch-map.png"))
            print("errors:", errors[:3] or "none", flush=True)
        finally:
            browser.close(); playwright.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
