"""Package the same local workspace for source, wheel and desktop installs."""
from __future__ import annotations

from html import escape
from importlib.resources import files
from pathlib import Path

from . import __version__


def load_workspace(initial_path: str = "") -> tuple[str, dict[str, tuple[bytes, str]]]:
    web = files("panostitch").joinpath("web")
    page = web.joinpath("index.html").read_text(encoding="utf-8")
    page = (page.replace("__APP_VERSION__", __version__)
            .replace("__DEFAULT_SAVE__", escape(str(Path.home() / "Pictures" / "panostitch-panorama.jpg")))
            .replace("__INITIAL_PATH__", escape(initial_path or "")))
    types = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
             ".svg": "image/svg+xml", ".png": "image/png"}
    assets = {}
    for item in web.iterdir():
        mime = types.get(Path(item.name).suffix)
        if item.is_file() and mime:
            assets["/web/" + item.name] = (item.read_bytes(), mime)
    return page, assets
