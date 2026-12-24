"""Serve the local photography workspace in a browser or a Qt WebEngine window."""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import cv2

from . import __version__
from .image_io import imread
from .services import platform
from .services.application import Conflict, Workspace
from .services.mask_store import mask_payload, restore_masks
from .services.sessions import (
    _instance_file,
    _mask_dir,
    _mask_folder,
    _mask_key,
    _masked_image_indices,
    _prune_sessions,
    _reset_recovery_for_new_build,
    _running_instance,
    _ui_log,
    _ui_log_tail,
)
from .services.settings import _apply_threads, _available_memory_bytes
from .workspace import load_workspace

# Compatibility with the existing analysis tools and project import helpers.
from .services.frames import _load_images_with_progress as _load_images_with_progress
from .services.retouch import _apply_pending_patches as _apply_pending_patches
from .services.settings import _build_config as _build_config


def _adopt_project_masks(project: dict) -> bool:
    masks = project.pop("masks", None)
    if not isinstance(masks, dict):
        return False
    if project.get("image_folder"):
        _mask_folder["key"] = _mask_key(project["image_folder"])
    _restore_project_masks(masks)
    return True


def _project_masks_payload() -> dict[str, str]:
    return mask_payload(_mask_dir())


def _restore_project_masks(masks: dict[str, str]) -> None:
    restore_masks(_mask_dir(), masks)


def _build_stamp() -> str:
    root = Path(__file__).resolve().parent
    build = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in {".py", ".css", ".js", ".html", ".svg", ".png"} and path.is_file():
            build.update(path.read_bytes())
    return build.hexdigest()[:12]


_BUILD = _build_stamp()


def _version_info() -> dict:
    return {"name": "panostitch", "version": __version__, "build": _BUILD, "pid": os.getpid(),
            "source": str(Path(__file__).resolve().parent.parent)}


def _choose(action: str, payload: dict) -> dict:
    initial = str(payload.get("path") or "")
    if action == "choose-project-path":
        path, error = platform._choose_project_path(initial, save=payload.get("mode") == "save")
    else:
        picker = {"choose-folder": platform._choose_folder, "choose-file": platform._choose_image_file,
                  "choose-save-path": platform._choose_save_path}
        if action not in picker:
            raise LookupError("Unknown chooser.")
        path, error = picker[action](initial)
    if not path:
        raise ValueError(error or "No location was selected.")
    return {"path": path}


def _install_update(requested: dict | None = None) -> tuple[dict, int]:
    info = platform._check_for_updates("")
    latest = info.get("latest")
    if info.get("error") or not info.get("newer") or not latest:
        raise ValueError(info.get("error") or "No newer release is available on GitHub.")
    if requested is not None and requested != latest:
        raise Conflict("The available release has changed. Check for updates again.")
    package, error = platform._download_update_package(latest)
    if package is None:
        return {"error": f"Could not download the update. {error}", "command": info.get("command", "")}, 400
    installed, detail = platform._install_update_package(str(package))
    if not installed:
        return {"error": f"Installation failed. {detail}", "command": info.get("command", "")}, 400
    return {"ok": True, "message": f"Panostitch {latest['version']} installed. Reopen to use it."}, 200


def _handler(workspace: Workspace, initial_path: str):
    page, assets = load_workspace(initial_path)
    assets["/"] = (page.encode(), "text/html; charset=utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _headers(self, size: int, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()

        def _send(self, body: bytes, content_type: str, status: int = 200):
            self._headers(len(body), content_type, status)
            if body:
                self.wfile.write(body)

        def _json(self, data: dict, status: int = 200):
            self._send(json.dumps(data, allow_nan=False).encode(), "application/json", status)

        def _artifact(self, name: str):
            with workspace.lock:
                directory = workspace.state.get("artifact_dir")
            if not directory or not re.fullmatch(r"(?:patches/)?[\w.-]+\.(?:jpg|jpeg|png|json)", name):
                raise LookupError("Unknown artifact.")
            target = Path(directory) / name
            if not target.is_file() or not target.resolve().is_relative_to(Path(directory).resolve()):
                raise LookupError("Artifact no longer available.")
            # A display copy limits browser memory for native panoramas. The
            # control editor needs the original source coordinate system.
            if name.startswith(("panorama", "initial_panorama")) and name.endswith(".jpg"):
                image = imread(target)
                if image is not None and image.shape[1] > 4096:
                    height = max(1, round(image.shape[0] * 4096 / image.shape[1]))
                    display = cv2.resize(image, (4096, height), interpolation=cv2.INTER_AREA)
                    ok, encoded = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if ok:
                        return self._send(encoded.tobytes(), "image/jpeg")
            with target.open("rb") as handle:
                self._headers(os.fstat(handle.fileno()).st_size,
                              mimetypes.guess_type(name)[0] or "application/octet-stream")
                shutil.copyfileobj(handle, self.wfile)

        def _get(self, path: str, query: dict):
            if path in assets:
                return self._send(*assets[path])
            if path == "/favicon.ico":
                return self._send(b"", "image/x-icon", HTTPStatus.NO_CONTENT)
            if path.startswith("/artifact/"):
                return self._artifact(urllib.parse.unquote(path[10:]))
            if match := re.fullmatch(r"/api/mask/(mask_\d+\.png)", path):
                target = _mask_dir() / match[1]
                if not target.is_file():
                    raise LookupError("No mask for this frame.")
                return self._send(target.read_bytes(), "image/png")
            if path == "/api/state":
                return self._json(workspace.snapshot(compact="progress" in query))
            if path == "/api/version":
                return self._json(_version_info())
            if path == "/api/ui-log":
                return self._json({"lines": _ui_log_tail()})
            if path == "/api/system":
                return self._json({"available_gb": round(_available_memory_bytes() / 1e9, 1),
                                   "full_gb": round(20.3 * 1e6 * 0.55 * 10 * 145 / 1e9, 1)})
            if path == "/api/editors":
                return self._json({"editors": platform._detect_editors()})
            if path == "/api/viewers":
                return self._json({"viewers": platform._detect_viewers()})
            if path == "/api/masks":
                return self._json({"masked": _masked_image_indices()})
            if path == "/api/update-check":
                return self._json(platform._check_for_updates(query.get("folder", [""])[0]))
            if path in ("/api/resume-recovery", "/api/dismiss-recovery"):
                return self._json(workspace.execute(path[5:], {}))
            raise LookupError("Unknown page.")

        def _post(self, path: str):
            if not path.startswith("/api/"):
                raise LookupError("Unknown operation.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 128 * 1024 * 1024:
                raise ValueError("Invalid request size.")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            action = path[5:]
            if action == "ui-log":
                _ui_log(str(payload.get("level") or "info"), str(payload.get("message") or "")[:2000])
                return self._json({"ok": True})
            if action.startswith("choose-"):
                return self._json(_choose(action, payload))
            if action == "update-install":
                return self._json(*_install_update(payload.get("package")))
            self._json(workspace.execute(action, payload))

        def _dispatch(self):
            parsed = urllib.parse.urlsplit(self.path)
            try:
                origin = self.headers.get("Origin")
                if (parsed.path.startswith("/api/") and
                        (self.headers.get("Sec-Fetch-Site") == "cross-site"
                         or (origin and origin != "http://" + self.headers.get("Host", "")))):
                    return self._json({"error": "Open Panostitch in its own window."}, 403)
                if self.command == "GET":
                    self._get(parsed.path, urllib.parse.parse_qs(parsed.query))
                else:
                    self._post(parsed.path)
            except ConnectionError:
                return  # normal when a view or source is changed mid-download
            except Conflict as exc:
                self._json({"error": str(exc)}, 409)
            except (ValueError, OSError, TypeError, KeyError, cv2.error, OverflowError) as exc:
                self._json({"error": str(exc)}, 400)
            except LookupError as exc:
                self._json({"error": str(exc)}, 404)

        do_GET = do_POST = _dispatch

    return Handler


class _WorkspaceServer(ThreadingHTTPServer):
    # A browser opens several connections at once for scripts, styles and
    # photos. The default backlog of five can drop a required script while
    # another window opens or a render occupies the CPU.
    request_queue_size = 64


def launch(host: str = "127.0.0.1", port: int = 8765, initial_path: str = "",
           open_browser: bool = True, allow_multiple: bool = False,
           ready: Callable[[str], None] | None = None) -> None:
    def announce(url: str):
        print(f"Panostitch GUI: {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        if ready is not None:
            ready(url)

    # Reuse matching instances. Never terminate another editing session on startup.
    existing = None if allow_multiple else _running_instance()
    if (existing and existing.get("version") == __version__ and existing.get("build") == _BUILD
            and existing.get("host") == host and existing.get("requested_port", port) == port):
        announce(f"http://{host}:{existing['port']}/")
        return
    _apply_threads(0)
    _prune_sessions()
    _reset_recovery_for_new_build()
    handler = _handler(Workspace(), initial_path)
    for candidate in range(port, min(65536, port + 61)):
        try:
            server = _WorkspaceServer((host, candidate), handler)
            break
        except OSError:
            continue
    else:
        server = _WorkspaceServer((host, 0), handler)
    with server:
        if not allow_multiple:
            try:
                _instance_file().write_text(json.dumps({
                    **_version_info(), "host": host, "port": server.server_port,
                    "requested_port": port,
                }), encoding="utf-8")
            except OSError:
                pass
        announce(f"http://{host}:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if not allow_multiple:
                try:
                    data = json.loads(_instance_file().read_text(encoding="utf-8"))
                    if data.get("pid") == os.getpid():
                        _instance_file().unlink()
                except (OSError, ValueError):
                    pass


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Start the Panostitch workspace")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--path", default="")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--allow-multiple", action="store_true")
    args = parser.parse_args(argv)
    launch(args.host, args.port, args.path, not args.no_browser, args.allow_multiple)
