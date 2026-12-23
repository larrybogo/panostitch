"""Exercise an installed Panostitch using a disposable home and generated photos.

    python3 tools/install_check.py                  # installed Debian launcher
    python tools/install_check.py --python        # installed Python wheel
    python tools/install_check.py --checkout      # current source

This launches only the local HTTP service. It needs neither a display nor
Playwright. It never opens a photographer's project or runs a system update.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from desktop_check import sample


def request(url: str, action: str, body=None, *, binary=False):
    req = urllib.request.Request(url + action, headers={"Content-Type": "application/json"},
                                 data=json.dumps(body).encode() if body is not None else None)
    with urllib.request.urlopen(req, timeout=60) as reply:
        return reply.read() if binary else json.load(reply)


def job(url, action, payload, expected, limit):
    request(url, "/api/" + action, payload)
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        state = request(url, "/api/state?progress=1")
        if state["status"] != "running":
            if state["status"] != expected:
                raise RuntimeError(f"{action}: {state['message']}")
            return state
        time.sleep(0.2)
    raise TimeoutError(f"Timed out during {action}")


def verify(url, root, expected_root, version, timeout):
    info = request(url, "/api/version")
    print("Testing", info["name"], info["version"], "from", info["source"], flush=True)
    if (info["version"] != version or Path(info["source"]).resolve() != expected_root
            or info["name"] != "panostitch"):
        raise RuntimeError("The launcher served a different version or checkout.")
    html = request(url, "/", binary=True).decode()
    assets = set(re.findall(r'(?:src|href)="(/web/[^"]+)"', html)) | {"/web/icons.svg"}
    if "Panostitch" not in html or "/web/studio.js" not in assets or version not in html:
        raise RuntimeError("The installed workspace HTML is incomplete.")
    for path in sorted(assets):
        if not request(url, path, binary=True):
            raise RuntimeError(f"Missing asset: {path}")
    if request(url, "/api/state")["recovery_available"]:
        raise RuntimeError("The smoke test did not start in a clean home.")
    print(f"Loaded the page and {len(assets)} assets.", flush=True)
    settings = {"lens_model": "rectilinear", "capture_layout": "custom", "cpu_threads": 1}
    capture = str(root / "Test café")
    loaded = job(url, "load", {"path": capture, "project": {"settings": settings}}, "loaded", timeout)
    aligned = job(url, "run", {"path": capture, "project": loaded["project"]}, "aligned", timeout)
    if (aligned["images"] != 3 or not aligned["verified"] or not aligned["can_preview"]
            or aligned["kept_images"] != [0, 1, 2] or aligned["rejected_images"]):
        raise RuntimeError("The test alignment did not retain all three frames.")
    print(f"Aligned three frames, {aligned['verified']} verified pairs.", flush=True)
    stitched = job(url, "preview", {}, "done", timeout)
    target = root / "Panorama ✓.jpg"
    saved = job(url, "save", {"path": str(target)}, "done", timeout)
    panorama = request(url, "/artifact/" + stitched["panorama"], binary=True)
    decoded = cv2.imdecode(np.frombuffer(panorama, np.uint8), cv2.IMREAD_COLOR)
    if (saved["unsaved"] or panorama != target.read_bytes() or decoded is None
            or decoded.std() < 1 or list(decoded.shape[1::-1]) != stitched["panorama_size"]):
        raise RuntimeError("Export did not match the current panorama.")
    project_path = str(root / "Test.panostitch")
    request(url, "/api/save-project", {"path": project_path, "project": stitched["project"]})
    project = request(url, "/api/open-project", {"path": project_path})["project"]
    reopened = job(url, "load", {"path": capture, "project": project}, "loaded", timeout)
    if reopened["project"]["image_order"] != loaded["project"]["image_order"]:
        raise RuntimeError("The saved project did not reopen in capture order.")
    print(f"PASS: stitched {decoded.shape[1]} × {decoded.shape[0]}, "
          "verified JPEG bytes and reopened the project.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--python", action="store_true", help="Test the installed Python wheel")
    group.add_argument("--checkout", action="store_true", help="Test this source directory")
    parser.add_argument("--timeout", type=int, default=120, help="Timeout per operation (seconds)")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("Choose a positive timeout.")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PANOSTITCH_STATE_DIR", None)
    if args.checkout or args.python:
        command = [sys.executable, "-m", "panostitch", "gui"]
        if args.checkout:
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            sys.path.insert(0, env["PYTHONPATH"])
    else:
        command = ["/usr/bin/panostitch"]
        sys.path.insert(0, "/usr/lib/panostitch")
    with tempfile.TemporaryDirectory(prefix="panostitch-check-") as home:
        root = Path(home)
        env.update(HOME=home, USERPROFILE=home, XDG_STATE_HOME=home, MPLCONFIGDIR=home, PYTHONUTF8="1")
        os.environ.update(HOME=home, USERPROFILE=home, MPLCONFIGDIR=home)
        import panostitch
        sample(root / "Test café")
        proc = subprocess.Popen([*command, "--no-browser", "--port", "0", "--allow-multiple"],
                                cwd=home, env=env, stdout=subprocess.PIPE)
        try:
            lines = queue.Queue()
            threading.Thread(target=lambda: lines.put(proc.stdout.readline()), daemon=True).start()
            try:
                line = lines.get(timeout=args.timeout).decode().strip()
            except queue.Empty as exc:
                raise TimeoutError("The launcher did not announce a local address.") from exc
            match = re.fullmatch(r"Panostitch GUI: (http://127\.0\.0\.1:\d+)/", line)
            if not match:
                raise RuntimeError(f"Could not start the workspace: {line!r}")
            verify(match[1], root, Path(panostitch.__file__).resolve().parents[1],
                   panostitch.__version__, args.timeout)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()


if __name__ == "__main__":
    main()
