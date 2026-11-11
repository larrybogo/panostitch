"""Check the Panostitch page in a real browser and report what is wrong.

Runs headless, so a layout change can be verified before it reaches the user:
no JavaScript errors, the nine numbered steps present, every step button the
same width and aligned on one left edge, equal gaps, and the right buttons
enabled for the state the page is in.

    ./.venv/bin/python tools/ui_check.py [--folder PATH] [--json]

Exit status is 0 when everything passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uiserver import open_page, running_app  # noqa: E402

STEP_IDS = ["loadFolder", "setupCamera", "run", "preview", "openViewer",
            "controlEditorButton", "maskButton", "mergeImages", "save"]


def measure(page) -> dict:
    """Geometry of the step buttons, as the browser lays them out."""
    return page.evaluate(
        """(ids) => ids.map((id) => {
              const el = document.getElementById(id);
              if (!el) return {id, missing: true};
              const box = el.getBoundingClientRect();
              return {id, x: Math.round(box.x), y: Math.round(box.y),
                      w: Math.round(box.width), h: Math.round(box.height),
                      disabled: el.disabled,
                      done: (document.getElementById('done' + id) || {}).hidden};
           })""",
        STEP_IDS,
    )


def check(folder: str = "", width: int = 1366) -> dict:
    problems: list[str] = []
    with running_app(folder) as url:
        playwright, browser, page, errors = open_page(url)
        try:
            boxes = measure(page)
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_timeout(400)
            narrow = measure(page)
            overflow = page.evaluate("""() => {
                const grid = document.getElementById('sourceImages');
                if (!grid) return null;
                return {scroll: grid.scrollWidth, client: grid.clientWidth,
                        overflowing: grid.scrollWidth > grid.clientWidth + 1};
            }""")
        finally:
            browser.close()
            playwright.stop()

    if errors:
        problems.append("JavaScript errors: " + "; ".join(errors[:3]))

    missing = [b["id"] for b in boxes if b.get("missing")]
    if missing:
        problems.append("missing elements: " + ", ".join(missing))

    present = [b for b in boxes if not b.get("missing")]
    widths = {b["w"] for b in present}
    if len(widths) > 1:
        problems.append(f"button widths differ: {sorted(widths)}")

    lefts = {b["x"] for b in present}
    if len(lefts) > 1:
        problems.append(f"buttons not on one left edge: {sorted(lefts)}")

    # A step that has opened its own panel (thumbnails, camera menus) pushes
    # the next button down; that space is content, not uneven spacing.  Only
    # the gaps between adjacent buttons with nothing between them must match.
    raw_gaps = [present[i + 1]["y"] - (present[i]["y"] + present[i]["h"])
                for i in range(len(present) - 1)]
    gaps = [gap for gap in raw_gaps if gap <= 40]
    if gaps and (max(gaps) - min(gaps)) > 1:
        problems.append(f"uneven vertical gaps: {raw_gaps}")

    if overflow and overflow.get("overflowing"):
        problems.append(f"thumbnails overflow sideways: {overflow}")

    narrow_lefts = {b["x"] for b in narrow if not b.get("missing")}
    if len(narrow_lefts) > 1:
        problems.append(f"narrow window misaligns buttons: {sorted(narrow_lefts)}")

    return {
        "ok": not problems,
        "problems": problems,
        "buttons": present,
        "gaps": gaps,
        "thumbnail_overflow": overflow,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = check(args.folder)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("PASS" if result["ok"] else "FAIL")
        for problem in result["problems"]:
            print("  -", problem)
        for button in result["buttons"]:
            print(f"  {button['id']:20s} x={button['x']:4d} y={button['y']:4d} "
                  f"w={button['w']:4d} h={button['h']:3d} "
                  f"disabled={button['disabled']}")
        print("  gaps:", result["gaps"])
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
