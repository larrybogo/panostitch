"""Panostitch's own desktop window.

The existing local server and web interface remain the source of truth; this
module only gives the same interface a native Qt window instead of a browser
tab.  The browser command (``panostitch gui`` and the default desktop entry)
is deliberately left untouched while the window is being tested.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

from . import __version__


def _icon_path() -> str:
    candidates = [
        Path("/usr/share/icons/hicolor/512x512/apps/panostitch.png"),
        Path(__file__).resolve().parent.parent / "assets" / "panostitch.png",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return ""


def main(host: str = "127.0.0.1", port: int = 8765, initial_path: str = "",
         allow_multiple: bool = False) -> None:
    try:
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QIcon
        from PyQt6.QtWidgets import QApplication, QMainWindow
        from PyQt6.QtWebEngineWidgets import QWebEngineView
    except ImportError:
        raise SystemExit(
            "Panostitch's desktop window needs the Qt6 WebEngine Python "
            "bindings.  Install them with:\n"
            "  sudo apt install python3-pyqt6 python3-pyqt6.qtwebengine\n"
            "The browser interface is still available with: panostitch gui")

    from . import gui

    app = QApplication(sys.argv)
    app.setApplicationName("Panostitch")
    app.setApplicationVersion(__version__)

    # A window.open() from the interface (the Control Points editor, for
    # example) opens a second Panostitch window rather than failing.  The
    # parent must keep a Python reference: a locally-created view is collected
    # by Python as soon as createWindow returns, leaving Qt with a dangling
    # page and crashing when the child window is used.
    class View(QWebEngineView):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._children = []

        def createWindow(self, _window_type):
            child = View()
            self._children.append(child)
            # The Control Points editor closes itself with window.close().
            # Qt does not close a child QWebEngineView automatically; without
            # this the "Back to main menu" button did nothing.
            child.page().windowCloseRequested.connect(child.close)
            child.setWindowTitle("Panostitch")
            child.resize(1280, 860)
            child.show()
            return child

    window = QMainWindow()
    window.setWindowTitle(f"Panostitch — 360° image stitching — v{__version__}")
    icon = _icon_path()
    if icon:
        app.setWindowIcon(QIcon(icon))
        window.setWindowIcon(QIcon(icon))
    view = View(window)
    window.setCentralWidget(view)
    window.resize(1440, 900)

    # Start the existing server in a thread and learn which URL it chose.
    found = threading.Event()
    urls: list[str] = []

    def ready(url: str) -> None:
        urls.append(url)
        found.set()

    thread = threading.Thread(
        target=gui.launch,
        args=(host, port, initial_path, False),
        kwargs={"allow_multiple": allow_multiple, "ready": ready},
        daemon=True,
    )
    thread.start()
    if not found.wait(25) or not urls:
        raise SystemExit(
            "Panostitch could not start its local server for the desktop "
            "window.  Try running 'panostitch gui --no-browser' to see why.")
    view.load(QUrl(urls[0]))
    window.show()
    sys.exit(app.exec())
