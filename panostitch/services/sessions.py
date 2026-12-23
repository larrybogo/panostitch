"""Session directories, masks, checkpoints and timing history."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List

import cv2

from .. import __version__
from ..image_io import imread


def _state_root() -> Path:
    """Where masks, sessions and timings live.

    The program used to write under a differently named directory.  On the
    first run after the rename that directory is adopted as-is, so masks,
    saved projects and session artifacts are not orphaned.  If the rename
    fails the old path keeps being used, which is better than starting empty.
    """
    if override := os.environ.get("PANOSTITCH_STATE_DIR"):
        return Path(override).expanduser().resolve()
    base = Path.home() / ".local" / "state"
    current = base / "panostitch"
    previous = base / "panostitch2"
    if not current.exists() and previous.exists():
        try:
            previous.rename(current)
        except OSError:
            return previous
    return current


def _session_root() -> Path:
    return _state_root() / "sessions"


def _instance_file() -> Path:
    root = _session_root().parent
    root.mkdir(parents=True, exist_ok=True)
    return root / "instance.json"


def _running_instance() -> Dict[str, Any] | None:
    """The app that is already serving, if any.

    Clicking the icon twice, or opening the installed copy while a development
    copy runs, used to start a second server on the next free port.  From the
    user's side that is two tabs, two versions and no way to tell which one the
    change applied to.  One instance is enough.
    """
    from http.client import HTTPConnection, HTTPException
    try:
        data = json.loads(_instance_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    port = data.get("port")
    if not isinstance(port, int) or not 0 < port < 65536:
        return None
    # The OS can reassign a previous port to another service after a crash.
    # Confirm the actual process before directing a photographer's browser to it.
    host = data.get("host") or "127.0.0.1"
    if host not in ("127.0.0.1", "localhost", "0.0.0.0"):
        return None
    connection = HTTPConnection("127.0.0.1", port, timeout=0.8)
    try:
        connection.request("GET", "/api/version")
        response = connection.getresponse()
        if response.status != 200:
            return None
        info = json.loads(response.read(4096))
        fields = ("name", "pid", "version", "build")
        if (isinstance(info, dict) and info.get("name") == "panostitch"
                and all(k in info and info[k] == data.get(k) for k in fields)):
            return data
    except (OSError, ValueError, HTTPException):
        pass
    finally:
        connection.close()
    return None


def _prune_sessions(keep: int = 2) -> None:
    """Delete old per-run artifact folders.

    Every Align writes source previews, pair overlays and a panorama into a
    new session folder; a ten-frame run is ~300-800 MB and nothing used to
    remove them.  Left alone that fills the disk, and a full disk shows up as
    unrelated failures (a control-point view that 'could not be written').
    The two most recent folders are kept, plus whichever one the recovery
    checkpoint still points at.
    """
    root = _session_root()
    if not root.is_dir():
        return
    try:
        folders = sorted((path for path in root.iterdir() if path.is_dir()
                          and re.match(r"^(load|run)-\d{8}-\d{6}-\d+-\d+$", path.name)),
                         key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return
    keep_paths = {str(path) for path in folders[:keep]}
    try:
        recovered = _read_recovery() or {}
        if recovered.get("artifact_dir"):
            keep_paths.add(str(recovered["artifact_dir"]))
    except (OSError, ValueError):
        pass
    for folder in folders[keep:]:
        if str(folder) in keep_paths:
            continue
        shutil.rmtree(folder, ignore_errors=True)


def _free_gigabytes(path: Path) -> float:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return 0.0
    return usage.free / (1024 ** 3)


def _new_session_dir(prefix: str) -> Path:
    root = _session_root()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{time.time_ns()}"
    target.mkdir(parents=True, exist_ok=True)
    return target


_mask_folder: Dict[str, str] = {"key": "default"}


def _mask_key(image_dir: str | None) -> str:
    """A stable, filesystem-safe key for one source folder."""
    if not image_dir:
        return "default"
    digest = hashlib.sha1(os.path.abspath(image_dir).encode("utf-8")).hexdigest()
    return digest[:16]


def _mask_dir() -> Path:
    """Where painted masks live for the current project.

    Masks are keyed by source folder.  A single global directory meant that
    loading any other folder either applied the wrong masks or wiped the ones
    the photographer had just painted, which is exactly what happened when a
    set was reloaded after masking.
    """
    root = _session_root().parent / "masks" / _mask_folder["key"]
    root.mkdir(parents=True, exist_ok=True)
    return root


def _masked_image_indices() -> List[int]:
    """Which images currently have a painted mask (white pixels)."""
    masked: List[int] = []
    for path in sorted(_mask_dir().glob("mask_*.png")):
        try:
            index = int(path.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        data = imread(path, cv2.IMREAD_GRAYSCALE)
        if data is not None and bool((data > 127).any()):
            masked.append(index)
    return masked


def _clear_masks() -> None:
    root = _mask_dir()
    for path in root.glob("mask_*.png"):
        try:
            path.unlink()
        except OSError:
            pass


def _recovery_path() -> Path:
    root = _session_root()
    root.mkdir(parents=True, exist_ok=True)
    return root.parent / "recovery.json"


def _project_from_spec(spec: Dict[str, Any],
                       manual_points: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Build the reopenable project description from an alignment spec."""
    points = manual_points if manual_points is not None else spec.get("manual_points") or {}
    return {
        "format": "panostitch-project",
        "version": 2,
        "image_folder": str(spec.get("image_dir") or ""),
        "excluded_images": list(spec.get("excluded_images") or []),
        "image_order": list(spec.get("image_order") or []),
        "settings": dict(spec.get("settings") or {}),
        "manual_points": points,
        "save_path": str(spec.get("save_path") or ""),
        "alignment": {},
    }


def _write_recovery(state: Dict[str, Any], lock: threading.Lock) -> None:
    """Atomically save enough state to reopen a session after a crash."""
    keys = (
        "status", "progress", "operation", "message", "images", "verified",
        "best_inliers", "pairs", "panorama", "panorama_overlay",
        "panorama_stage", "quality_ok",
        "coverage_warnings", "coverage_pixels", "can_preview", "source_images",
        "manual_points", "run_spec", "lens", "optimizer", "layout",
        "kept_images", "rejected_images", "alignment_warning", "artifact_dir",
        "recovery_pending", "capture_roles", "project", "pending_patches",
        "patch_list", "patch_draft", "preview_generation", "saved_generation",
        "saved_path", "panorama_size", "full_resolution", "provisional",
        "elapsed_seconds", "stitch_seconds", "timings", "unreadable", "alignment_changed",
    )
    with lock:
        payload = {key: state[key] for key in keys if key in state}
    artifact_dir = payload.get("artifact_dir")
    if not artifact_dir or not Path(artifact_dir).is_dir():
        return
    payload["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    target = _recovery_path()
    temporary = target.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
    except (OSError, TypeError, ValueError) as error:
        with lock:
            state["recovery_error"] = f"Could not save the recovery checkpoint: {error}"
        _ui_log("error", str(error))
    else:
        with lock:
            state.pop("recovery_error", None)
    finally:
        temporary.unlink(missing_ok=True)


def _reset_recovery_for_new_build() -> None:
    """Record the running version without deleting a photographer's checkpoint."""
    stamp = _recovery_path().parent / "last_version"
    try:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(__version__, encoding="utf-8")
    except OSError:
        pass


def _read_recovery() -> Dict[str, Any] | None:
    target = _recovery_path()
    try:
        with target.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    artifact_dir = payload.get("artifact_dir")
    if not artifact_dir or not Path(artifact_dir).is_dir():
        return None
    previous = payload.get("status", "unknown")
    if not isinstance(payload.get("project"), dict):
        spec = payload.get("run_spec")
        if isinstance(spec, dict):
            payload["project"] = _project_from_spec(
                spec, payload.get("manual_points") or spec.get("manual_points") or {})
    payload["status"] = "recovered"
    payload.setdefault("recovery_pending", previous in ("running", "optimized"))
    payload["message"] = (
        "Recovered the last Panostitch session from local checkpoint "
        f"({previous}). Your uploaded images and saved manual points are still available."
    )
    return payload


def _clear_recovery() -> None:
    try:
        _recovery_path().unlink()
    except FileNotFoundError:
        pass


def _ui_log_path() -> Path:
    root = _session_root().parent
    root.mkdir(parents=True, exist_ok=True)
    return root / "ui.log"


def _ui_log(level: str, message: str) -> None:
    """Record what the browser reports, so a silent button is not a mystery."""
    try:
        with open(_ui_log_path(), "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{level}] {message}\n")
    except OSError:
        pass


def _ui_log_tail(limit: int = 80) -> List[str]:
    try:
        lines = _ui_log_path().read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return lines[-limit:]


def _record_timing(started_at: float, settings: Dict[str, Any],
                   image_count: int, verified: int,
                   stages: Dict[str, float] | None = None, *,
                   operation: str = "Align") -> List[Dict[str, Any]]:
    """Append this operation's duration to a small history file.

    The progress dialog shows one run at a time; a history is what turns
    "it feels slow" into a number that can be compared across builds and
    settings.
    """
    elapsed = round(time.time() - started_at, 1)
    entry = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "operation": operation,
        "seconds": elapsed,
        "images": image_count,
        "verified_pairs": verified,
        "layout": settings.get("capture_layout"),
        "detect": settings.get("work_megapix", 1.5),
    }
    if stages:
        # The breakdown is what makes "too slow" actionable: without it the
        # next optimisation is a guess.
        entry["stages"] = {name: round(float(seconds), 2)
                           for name, seconds in stages.items()}
    path = _session_root().parent / "timings.jsonl"
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError:
        pass
    history: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            history = [json.loads(line) for line in deque(handle, maxlen=20) if line.strip()]
    except (OSError, ValueError):
        history = [entry]
    return history


def _format_duration(seconds: float) -> str:
    """Human duration for the alignment banner."""
    total = int(round(seconds))
    minutes, rest = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if minutes:
        parts.append(f"{minutes} minute" + ("s" if minutes != 1 else ""))
    if rest or not parts:
        parts.append(f"{rest} second" + ("s" if rest != 1 else ""))
    return " ".join(parts)


def _format_duration_message(seconds: float) -> str:
    return f" Alignment completed in {_format_duration(seconds)}."
