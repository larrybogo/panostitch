"""Capture real Panostitch views in Chromium using a disposable local home.

    python tools/readme_shots.py --folder "sample" --out .cache/shots --responsive

Use a folder of circular fisheye frames in capture order. Nothing is exported
into that folder. The default destination is .cache/shots. --publish also
replaces the compressed screenshots in assets/ after a successful run.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from uiserver import ROOT, open_page, running_app

SIZES = [(1440, 900), (1366, 768), (1328, 667), (1024, 768), (850, 680), (390, 844)]


def wait(page, status: str):
    page.wait_for_function(
        """expected => receivedState && !busy() &&
            [expected, "error", "cancelled"].includes(lastState.status)""",
        arg=status, timeout=900000)
    state = page.evaluate("""() => {
      const {status, message, images, verified, panorama_size, optimizer, elapsed_seconds, stitch_seconds} = lastState;
      return {status, message, images, verified, panorama_size, rms: optimizer?.rms_after,
              elapsed_seconds, stitch_seconds};
    }""")
    if state["status"] != status:
        raise RuntimeError(state["message"])
    del state["message"]
    print(state, flush=True)
    return state


def shot(page, dest: Path, key: str):
    page.mouse.move(1, 1)
    page.evaluate("""async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].filter(i => i.src && i.getClientRects().length)
        .map(i => i.decode()));
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    }""")
    page.screenshot(path=str(dest / (key + ".png")), animations="disabled")


def check_layout(page, size, view):
    overflow = page.evaluate("""() => {
      const selectors = ['.topbar', '#workspace', '#canvas', '#sourceImages',
        '.canvas-bar', '.toolbar', '#inspectorContent', '#filmstrip', 'footer',
        '.editor-topbar', '.editor-footer', '.control-workbench', '.mask-body'];
      return [...document.querySelectorAll(selectors.join(','))]
        .filter(el => el.clientWidth && el.scrollWidth > el.clientWidth + 2)
        .map(el => [el.id || el.className, el.scrollWidth, el.clientWidth]);
    }""")
    if overflow:
        raise RuntimeError(f"{size}, {view} has horizontal overflow: {overflow}")


def resize(page, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_function("""() => document.body.classList.contains('rail-compact') ===
      matchMedia('(max-width: 1050px)').matches""")


def capture(page, dest, errors, args):
    sizes = SIZES if args.responsive else SIZES[:1]
    resize(page, sizes[0])
    wait(page, "idle")
    shot(page, dest, "start")
    page.evaluate("path => loadFolder(path)", str(args.folder.resolve()))
    wait(page, "loaded")
    if args.full:
        page.select_option("#outputRes", "full")
    shot(page, dest, "workflow")
    page.click("#setupCamera")
    shot(page, dest, "camera-setup")
    page.click("#run")
    wait(page, "aligned")
    if page.is_disabled("#preview"):
        raise RuntimeError(page.inner_text("#status"))
    for mode, key in (("points", "pair-overlay"), ("matches", "matches"), ("warp", "warp")):
        page.click(f"#{mode}Mode")
        page.wait_for_selector("#viewerImg:visible")
        shot(page, dest, key)
    page.click("#pointsMode")
    page.click("#preview")
    final = wait(page, "done")
    if page.is_disabled("#save"):
        raise RuntimeError(page.inner_text("#status"))
    shot(page, dest, "panorama")
    page.click("#panoMapToggle")
    page.wait_for_selector("#mapHint:visible")
    shot(page, dest, "stitch-map")
    page.click("#openViewer")
    page.wait_for_function("sphere.data && sphere.source === $('panoImg').src && !$('sphereWrap').hidden")
    shot(page, dest, "viewer")
    page.click("#panoFullscreen")
    shot(page, dest, "fullscreen")
    page.keyboard.press("Escape")
    page.click("#nadirPatch")
    page.click("#sphereCanvas")
    page.wait_for_function("patchState.ready && !patchState.working && !$('patchUseFile').disabled")
    shot(page, dest, "patch")
    page.click("#patchClose")
    page.wait_for_selector("#patchPanel", state="hidden")
    page.click("#sphereToggle")
    with page.expect_popup() as popup:
        page.click("#controlEditorButton")
    editor = popup.value
    editor.on("pageerror", lambda exc: errors.append(str(exc)))
    editor.wait_for_load_state()
    editor.wait_for_function("receivedState && $('editorRightImg').naturalWidth && $('editorLeftImg').naturalWidth")
    for size in sizes:
        resize(editor, size)
        name = "points" if size == sizes[0] else f"points-{size[0]}"
        shot(editor, dest, name)
        check_layout(editor, size, name)
    editor.click("#editorBack")
    for size in sizes:
        resize(page, size)
        for tab in ("sources", "alignment", "panorama"):
            page.click(f"#{tab}Tab")
            if size != sizes[0]:
                shot(page, dest, f"{tab}-{size[0]}")
            check_layout(page, size, tab)
    resize(page, sizes[0])
    page.click("#maskButton")
    page.wait_for_function("maskState.ready")
    # Demonstrate the actual brush on a scratch layer after the panorama shots.
    box = page.locator("#maskCanvas").bounding_box()
    x = box["x"] + box["width"] * 0.48
    y = box["y"] + box["height"] * 0.75
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + box["width"] * 0.14, y - box["height"] * 0.03, steps=8)
    page.mouse.up()
    page.wait_for_function("!maskState.dirty && lastState.masked_images.length")
    for size in sizes:
        resize(page, size)
        name = "mask" if size == sizes[0] else f"mask-{size[0]}"
        shot(page, dest, name)
        check_layout(page, size, name)
    (dest / "result.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=os.environ.get("PANOSTITCH_SAMPLE"))
    parser.add_argument("--out", type=Path, default=ROOT / ".cache" / "shots")
    parser.add_argument("--responsive", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if not args.folder or not args.folder.is_dir():
        parser.error("Supply a capture folder with --folder or PANOSTITCH_SAMPLE.")
    if args.out.resolve() == args.folder.resolve():
        parser.error("Save screenshots outside the source frames.")
    args.out.mkdir(parents=True, exist_ok=True)
    with running_app() as url:
        playwright, browser, page, errors = open_page(url)
        try:
            capture(page, args.out, errors, args)
        except Exception:
            print("Last status:", page.inner_text("#status"), "Errors:", errors[:3])
            raise
        finally:
            browser.close()
            playwright.stop()
    if errors:
        raise RuntimeError("Browser errors: " + "; ".join(errors[:5]))
    if args.publish:
        from PIL import Image
        for key in ("workflow", "pair-overlay", "stitch-map", "panorama", "viewer"):
            with Image.open(args.out / (key + ".png")) as image:
                image.convert("RGB").save(ROOT / "assets" / (key + ".jpg"),
                                          quality=92, subsampling=0, optimize=True)
    print("Saved screenshots:", args.out)


if __name__ == "__main__":
    main()
