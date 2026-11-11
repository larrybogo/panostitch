"""Start the Panostitch page for automated checks.

The app keeps its state under $HOME, so these helpers point HOME at a scratch
directory inside the project.  That keeps a test run from touching the real
sessions, masks or recovery checkpoint.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BROWSER_PATH = ROOT / ".cache" / "pw"
SCRATCH_HOME = ROOT / ".cache" / "uihome"


def free_port(start: int = 8800) -> int:
    for port in range(start, start + 60):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port")


def wait_for(port: int, seconds: float = 120.0) -> bool:
    deadline = time.time() + seconds
    url = f"http://127.0.0.1:{port}/api/version"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except OSError:
            time.sleep(0.3)
    return False


def post(port: int, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


@contextlib.contextmanager
def running_app(folder: str = ""):
    """Yield the base URL of a freshly started app, then stop it."""
    SCRATCH_HOME.mkdir(parents=True, exist_ok=True)
    port = free_port()
    env = dict(os.environ, HOME=str(SCRATCH_HOME), PYTHONPATH=str(ROOT))
    server = subprocess.Popen(
        [sys.executable, "-m", "panostitch2", "gui", "--no-browser",
         "--host", "127.0.0.1", "--port", str(port), "--allow-multiple"],
        env=env, cwd=str(ROOT),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_for(port):
            raise RuntimeError("the app did not start")
        if folder:
            post(port, "/api/load", {"path": folder, "project": {"settings": {}}})
            time.sleep(1.5)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


def open_page(url: str):
    """Launch Chromium and return (playwright, browser, page, errors list).

    Errors collects console errors and uncaught exceptions, which is how a
    broken page is caught from a picture that otherwise looks fine.
    """
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSER_PATH)
    from playwright.sync_api import sync_playwright

    playwright = sync_playwright().start()
    browser = playwright.chromium.launch()
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    errors: list[str] = []
    page.on("console", lambda m: errors.append(f"console: {m.text}")
            if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"uncaught: {e}"))
    # "networkidle" never happens: the page polls /api/state while it is open.
    page.goto(url + "/", wait_until="load")
    page.wait_for_selector("#loadFolder", timeout=15000)
    page.wait_for_timeout(1200)
    return playwright, browser, page, errors
