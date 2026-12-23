"""Start the Panostitch page for automated checks.

The app keeps its state under $HOME, so these helpers point HOME at a scratch
directory inside the project.  That keeps a test run from touching the real
sessions, masks or recovery checkpoint.
"""
from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BROWSER_PATH = ROOT / ".cache" / "pw"
SCRATCH_HOME = ROOT / ".cache" / "uihome"


def chrome_executable() -> str | None:
    """Use explicitly selected Chrome, or an existing Windows install."""
    if path := os.environ.get("PANOSTITCH_CHROME"):
        return path
    if sys.platform == "win32":
        for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            candidate = Path(os.environ.get(key, "")) / "Google/Chrome/Application/chrome.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def server_url(server: subprocess.Popen, seconds: float = 30.0) -> str:
    """Use the OS-assigned port, even when checks run concurrently."""
    messages = queue.Queue()
    assert server.stdout is not None
    threading.Thread(target=lambda: messages.put(server.stdout.readline()), daemon=True).start()
    try:
        line = messages.get(timeout=seconds).decode().strip()
    except queue.Empty as exc:
        raise TimeoutError("The app did not announce its address.") from exc
    if not line.startswith("Panostitch GUI: http://127.0.0.1:"):
        raise RuntimeError(f"The app did not start: {line}")
    url = line.split(" ", 2)[2].rstrip("/")
    with urllib.request.urlopen(url + "/api/version", timeout=5) as response:
        # A Windows venv launcher starts a child Python with a different PID.
        info = json.load(response)
        if info["name"] != "panostitch" or Path(info["source"]).resolve() != ROOT:
            raise RuntimeError("The test server is serving a different checkout.")
    return url


def post(port: int, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


@contextlib.contextmanager
def running_app(folder: str = "", *, home: Path | None = None):
    """Yield the base URL of a freshly started app, then stop it."""
    SCRATCH_HOME.mkdir(parents=True, exist_ok=True)
    if home is None:
        with tempfile.TemporaryDirectory(dir=SCRATCH_HOME) as scratch:
            with running_app(folder, home=Path(scratch)) as url:
                yield url
        return
    (home / "Pictures").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home), PYTHONPATH=str(ROOT),
               MPLCONFIGDIR=str(home / "mpl"), PYTHONUTF8="1")
    env.pop("PANOSTITCH_STATE_DIR", None)
    server = subprocess.Popen(
        [sys.executable, "-m", "panostitch", "gui", "--no-browser",
         "--host", "127.0.0.1", "--port", "0", "--allow-multiple"],
        env=env, cwd=str(ROOT),
        stdout=subprocess.PIPE,
    )
    try:
        url = server_url(server)
        if folder:
            port = int(url.rsplit(":", 1)[1])
            post(port, "/api/load", {"path": folder, "project": {"settings": {}}})
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                with urllib.request.urlopen(url + "/api/state", timeout=5) as response:
                    state = json.load(response)
                if state["status"] == "loaded":
                    break
                if state["status"] != "running":
                    raise RuntimeError(state["message"])
                time.sleep(0.1)
            else:
                raise TimeoutError("Loading the source folder timed out")
        yield url
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        server.stdout.close()


def open_page(url: str):
    """Launch Chromium and return (playwright, browser, page, errors list).

    Errors collects console errors and uncaught exceptions, which is how a
    broken page is caught from a picture that otherwise looks fine.
    """
    if BROWSER_PATH.exists():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(BROWSER_PATH))
    from playwright.sync_api import sync_playwright

    playwright = sync_playwright().start()
    browser = playwright.chromium.launch(executable_path=chrome_executable())
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    errors: list[str] = []
    page.on("console", lambda m: errors.append(f"console: {m.text}")
            if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"uncaught: {e}"))
    page.goto(url + "/", wait_until="load")
    page.wait_for_selector("#loadFolder", timeout=15000)
    page.wait_for_function("typeof poll === 'function' && receivedState")
    return playwright, browser, page, errors
