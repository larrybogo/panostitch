"""Exercise Qt, the control-point child, stitching and the spherical viewer.

Run from the checkout with ``python tools/desktop_check.py`` or pass
``--installed`` to exercise the copy on PYTHONPATH. Requires PyQt6 WebEngine.
On headless Linux run under xvfb-run. A scratch home keeps the test isolated.
Supply ``--folder`` for a circular fisheye capture instead of the test strip.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def sample(folder):
    import cv2
    import numpy as np

    from panostitch.image_io import imwrite
    from panostitch.synthetic import _R, render_view

    folder.mkdir()
    rng = np.random.default_rng(40)
    texture = rng.integers(0, 255, (640, 1280, 3), np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0.6)
    for i, yaw in enumerate((-12, 0, 12)):
        image = render_view(texture, _R(yaw, 0, 0), 365, (400, 300))
        if not imwrite(folder / f"frame{i}.png", image):
            raise OSError("Could not create desktop smoke test inputs.")


def check(folder, timeout, *, fisheye=False, screenshots=None):
    from PyQt6 import QtWidgets
    from PyQt6.QtCore import QT_VERSION_STR, QTimer
    from PyQt6.QtGui import QImage
    from PyQt6.QtWebEngineWidgets import QWebEngineView

    from panostitch import __version__, desktop

    print("Panostitch", __version__, "Qt", QT_VERSION_STR, desktop.__file__, flush=True)
    deadline = time.monotonic() + timeout

    class Driver(QtWidgets.QApplication):
        """Observe real windows and click the same buttons as the photographer."""

        phase = "load"
        waiting = False
        last = None
        opened = 0
        previous_frame = None
        frame_since = 0
        last_photo = None

        def capture(self, view, name):
            if not screenshots:
                return True
            # Decoding an <img> completes before Qt presents the frame. Wait
            # for a stable, populated canvas so a capture cannot record the
            # empty surround or the preceding view.
            import numpy as np

            frame = view.grab()
            tile = frame.scaled(160, 100).toImage().convertToFormat(QImage.Format.Format_RGB888)
            sample = tile.constBits().asstring(tile.sizeInBytes())
            if self.previous_frame != (name, sample):
                self.previous_frame = (name, sample)
                self.frame_since = time.monotonic()
                return False
            if time.monotonic() - self.frame_since < 0.6:
                return False
            pixels = np.frombuffer(sample, np.uint8).reshape(100, 160, 3)
            center = pixels[25:75, 40:120]
            if center.std() < 6:
                return False
            if name == "panorama":
                self.last_photo = center.copy()
            if name == "viewer" and np.array_equal(center, self.last_photo):
                return False
            if not frame.save(str(screenshots / f"{name}.png")):
                raise OSError(f"Could not capture {name} in {screenshots}")
            return True

        def __init__(self, argv):
            super().__init__(argv)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(200)

        def tick(self):
            if time.monotonic() > deadline:
                self.fail(f"Timeout during {self.phase}: {self.last}")
                return
            if self.waiting:
                return
            windows = self.topLevelWidgets()
            parent = next((w for w in windows if isinstance(w, QtWidgets.QMainWindow)), None)
            child = next((w for w in windows if isinstance(w, QWebEngineView) and w.isVisible()), None)
            if not parent:
                return
            if self.phase == "closing":
                if child or parent.centralWidget()._children:
                    return
                if self.opened == 2:
                    self.phase = "stitch"
                    parent.centralWidget().page().runJavaScript("$('preview').click()")
                    return
                self.phase = "aligned"
            view = child if self.phase == "child" else parent.centralWidget()
            if not view:
                return
            self.waiting = True
            view.page().runJavaScript("""(() => {
                if (typeof receivedState === 'undefined' || !receivedState || busy()) return '';
                return JSON.stringify([lastState.status, $('status').textContent,
                    editorPage, editorPage && ['Left', 'Right'].every(side => {
                        const img = editorEl(side, 'Img'), viewport = editorEl(side, 'Viewport');
                        return img.complete && img.naturalWidth && img.width &&
                            img.width <= viewport.clientWidth + 1 && img.height <= viewport.clientHeight + 1;
                    }),
                    document.querySelectorAll('#steps button').length,
                    getComputedStyle(document.body).getPropertyValue('--accent'),
                    lastState.can_preview, $('panoImg').naturalWidth, !$('save').disabled,
                    !$('sphereWrap').hidden && sphere.source === $('panoImg').src &&
                      sphere.frame?.width > 100 && sphere.frame.data.some((c, i) => i % 4 !== 3 && c > 10),
                    [...document.querySelectorAll('#sourceImages img')].every(img => img.naturalWidth),
                    $('viewerImg').naturalWidth]);
            })()""", 0, lambda result: self.on_state(view, result))

        def fail(self, error):
            print("FAIL:", error, file=sys.stderr, flush=True)
            self.exit(1)

        def on_state(self, view, result):
            self.waiting = False
            if not result:
                return
            try:
                self.advance(view, result)
            except Exception as exc:
                self.fail(str(exc))

        def advance(self, view, result):
            self.last = json.loads(result)
            status, message, editor, width, buttons, accent, solved, photo, export, sphere, thumbs, pair = self.last
            if status == "error" or buttons != 8 or not accent:
                self.fail(f"{status}: {message}; controls={buttons}, accent={accent}")
                return
            if self.phase == "load" and status == "loaded" and thumbs:
                if not self.capture(view, "sources"):
                    return
                self.phase = "aligned"
                if not fisheye:
                    view.page().runJavaScript("""
                        $('lensModel').value = 'rectilinear';
                        $('lensModel').dispatchEvent(new Event('change'));
                    """)
                view.page().runJavaScript("$('run').click()")
            elif self.phase == "aligned" and status == "aligned" and pair:
                if not solved:
                    self.fail(f"No usable alignment: {message}")
                    return
                if not self.opened and not self.capture(view, "alignment"):
                    return
                self.phase = "child"
                view.page().runJavaScript("$('controlEditorButton').click()")
            elif self.phase == "child" and editor and width:
                if not self.opened and not self.capture(view, "points"):
                    return
                self.phase = "closing"
                self.opened += 1
                view.page().runJavaScript("$('editorBack').click()")
            elif self.phase == "stitch" and status == "done" and photo and export:
                if not self.capture(view, "panorama"):
                    return
                self.phase = "viewer"
                view.page().runJavaScript("$('openViewer').click()")
            elif self.phase == "viewer" and sphere:
                if not self.capture(view, "viewer"):
                    return
                print("PASS: loading, alignment, two editor open/close cycles, "
                      f"{photo}px panorama, export enabled and 360° viewer.", flush=True)
                self.exit(0)

    QtWidgets.QApplication = Driver
    try:
        desktop.main(port=0, initial_path=str(folder), allow_multiple=True)
    finally:
        QtWidgets.QApplication = Driver.__bases__[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--folder", type=Path, help="Read a known circular fisheye test capture")
    parser.add_argument("--screenshots", type=Path, help="Capture the five Qt views as PNG files")
    args = parser.parse_args()
    if args.folder and args.screenshots and args.folder.resolve() == args.screenshots.resolve():
        parser.error("Save screenshots outside the source frames.")
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    if args.folder and not args.folder.is_dir():
        parser.error("Choose an existing folder of photographs.")
    if not args.installed:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with tempfile.TemporaryDirectory(prefix="panostitch-qt-") as base:
        os.environ.update(HOME=base, USERPROFILE=base, XDG_CONFIG_HOME=base, XDG_CACHE_HOME=base,
                          XDG_DATA_HOME=base, APPDATA=base, LOCALAPPDATA=base, MPLCONFIGDIR=base)
        os.environ.pop("PANOSTITCH_STATE_DIR", None)
        os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")
        if sys.platform == "win32":
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        root = args.folder.resolve() if args.folder else Path(base) / "Test capture"
        if not args.folder:
            sample(root)
        check(root, args.timeout, fisheye=bool(args.folder), screenshots=args.screenshots)
