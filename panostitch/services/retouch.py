"""Preserve and composite user-edited nadir patches."""
from __future__ import annotations

import base64
import hashlib
import math
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

import cv2
import numpy as np

from .. import patches as patch_tools
from ..image_io import imread
from .platform import _detect_editors
from .storage import staged_files, write_image


def _project_patches_payload(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every saved patch, with its geometry, for a project file."""
    payload = list(state.get("pending_patches") or [])
    for entry in state.get("patch_list") or []:
        data = Path(entry["file"]).read_bytes()
        payload.append({
            "lat": float(entry["lat"]),
            "lon": float(entry["lon"]),
            "half": float(entry["half"]),
            "png": base64.b64encode(data).decode(),
        })
    return payload


def _read_picture(path: Path) -> "np.ndarray | None":
    """Load a picture, including formats only an editor can produce.

    PhotoCraft saves Photoshop files by default, and OpenCV cannot read those.
    ImageMagick can flatten the visible layers, so the composite the user sees
    is what gets used.
    """
    try:
        picture = imread(path)
    except Exception:
        picture = None
    if picture is not None:
        return picture
    if path.suffix.lower() in (".psd", ".psb", ".xcf", ".tga", ".exr"):
        for tool in ("magick", "convert"):
            executable = shutil.which(tool)
            if not executable:
                continue
            try:
                result = subprocess.run(
                    [executable, f"{path}[0]", "-flatten", "png:-"],
                    check=False, capture_output=True, timeout=120)
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode == 0 and result.stdout:
                data = np.frombuffer(result.stdout, np.uint8)
                flattened = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if flattened is not None:
                    return flattened
    return None


def _newest_edited_picture(patch_path: Path, since: float) -> Path | None:
    """The newest picture an editor wrote near the patch, if any.

    Editors save where they please: the patches folder, the session folder it
    was opened from, or the state directory.  The patch is the oldest thing
    here, so the newest picture after it is the one that was just saved.
    """
    suffixes = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp",
                ".psd", ".psb", ".xcf", ".tga")
    skip = ("source_", "panorama", "initial_panorama")
    roots = [patch_path.parent, patch_path.parent.parent,
             patch_path.parent.parent.parent]
    best: Path | None = None
    best_time = since
    for root in roots:
        if not root or not root.is_dir():
            continue
        try:
            candidates = list(root.iterdir())
        except OSError:
            continue
        for item in candidates:
            try:
                if not item.is_file() or item == patch_path:
                    continue
                if item.suffix.lower() not in suffixes:
                    continue
                if item.name.startswith(skip):
                    continue
                stamped = item.stat().st_mtime
                if stamped > best_time:
                    best, best_time = item, stamped
            except OSError:
                continue
    return best


def _geometry(item: dict) -> tuple[float, float, float]:
    lat, lon, half = (float(item[key]) for key in ("lat", "lon", "half"))
    if not (-math.pi / 2 <= lat <= math.pi / 2 and math.isfinite(lon) and 0 < half < math.pi / 2):
        raise ValueError("Invalid patch geometry.")
    return lat, lon, half


def validate_saved_patch(item: dict) -> None:
    """Reject incomplete project edits before replacing the user's session."""
    try:
        _geometry(item)
        raw = base64.b64decode(item["png"], validate=True)
        if raw and cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) is not None:
            return
    except (KeyError, TypeError, ValueError, OverflowError, cv2.error) as exc:
        raise ValueError("The saved patch is incomplete or unreadable.") from exc
    raise ValueError("The saved patch is incomplete or unreadable.")


def _image(path: Path) -> np.ndarray:
    image = imread(path)
    if image is None:
        raise ValueError(f"Could not read {path.name}. Your existing edits have been kept.")
    return image


def _compose(base: Path, entries: list[dict], *, staged: Path | None = None) -> np.ndarray:
    result = _image(base)
    for entry in entries:
        path = Path(entry["file"])
        if staged and (staged / path.name).is_file():
            path = staged / path.name
        result = patch_tools.apply(result, _image(path), *_geometry(entry))
    return result


def stage_render_edits(stage: Path, out_dir: Path, panorama: str, state: dict) -> list[dict]:
    """Apply edits to a staged render. Never paint on the stitch map."""
    base = stage / "panorama_base.jpg"
    shutil.copy2(stage / panorama, base)
    entries = list(state.get("patch_list") or [])
    for item in state.get("pending_patches") or []:
        lat, lon, half = _geometry(item)
        raw = base64.b64decode(item["png"], validate=True)
        name = f"patch_restored_{len(entries)}.png"
        (stage / name).write_bytes(raw)
        entries.append({"id": f"restored-{len(entries)}", "lat": lat, "lon": lon,
                        "half": half, "file": str(out_dir / name), "url": name})
    if entries:
        result = _compose(base, entries, staged=stage)
        write_image(stage / panorama, result, [cv2.IMWRITE_JPEG_QUALITY, 100])
    return entries


def _apply_pending_patches(out_dir: Path, panorama: str,
                           state: Dict[str, Any],
                           lock: threading.Lock) -> int:
    """Put a project's patches back after its panorama has been built."""
    if not state.get("pending_patches"):
        return 0
    with staged_files(out_dir) as stage:
        shutil.copy2(out_dir / panorama, stage / panorama)
        entries = stage_render_edits(stage, out_dir, panorama, state)
    with lock:
        state.update(patch_list=entries, pending_patches=[])
    return len(entries)


def _extract(root: Path, base: Path, payload: dict) -> dict:
    half = float(payload.get("half", math.radians(60)))
    if not math.isfinite(half):
        raise ValueError("Invalid patch size.")
    lat, lon, half = _geometry({"lat": payload.get("lat", 0), "lon": payload.get("lon", 0),
                                "half": max(math.radians(8), min(math.radians(85), half))})
    image = _image(base)
    size = int(payload.get("size") or 0)
    if size <= 0:
        size = max(768, min(3072, image.shape[1] // 3))
    if size > 8192:
        raise ValueError("Choose a patch size up to 8192 pixels.")
    patch_id = uuid4().hex[:12]
    path = root / "patches" / f"patch_{patch_id}.png"
    write_image(path, patch_tools.extract(image, lat, lon, half, size))
    return {"id": patch_id, "lat": lat, "lon": lon, "half": half,
            "file": str(path), "url": f"patches/{path.name}",
            "digest": hashlib.sha256(path.read_bytes()).hexdigest()}


def _adopt_edit(draft: dict) -> tuple[bool, str]:
    path = Path(draft["file"])
    if draft.get("digest") != hashlib.sha256(path.read_bytes()).hexdigest():
        return True, ""
    newest = _newest_edited_picture(path, path.stat().st_mtime)
    picture = _read_picture(newest) if newest else None
    if picture is None:
        return False, ""
    write_image(path, picture)
    return True, newest.name


def _paint(path: Path, data: str) -> None:
    raw = base64.b64decode(data.split(",", 1)[-1], validate=True)
    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("The brush mask was not readable.")
    picture = _image(path)
    if mask.shape[:2] != picture.shape[:2]:
        mask = cv2.resize(mask, (picture.shape[1], picture.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    write_image(path, cv2.inpaint(picture, mask, 4, cv2.INPAINT_TELEA))


def patch_action(action: str, payload: dict, state: dict, lock: threading.Lock) -> dict:
    """Edit one draft or rebuild the saved patch stack from its clean base."""
    with lock:
        root = Path(state["artifact_dir"])
        panorama = root / state["panorama"]
        draft = state.get("patch_draft")
        items = list(state.get("patch_list") or [])
    base = root / "panorama_base.jpg"
    if action == "extract":
        if "previous" in payload and payload["previous"] != (draft or {}).get("id"):
            raise ValueError("The patch changed in another window. Reload to see the current draft.")
        entry = _extract(root, base if base.is_file() else panorama, payload)
        with lock:
            state["patch_draft"] = entry
        if draft:
            Path(draft["file"]).unlink(missing_ok=True)
        return {"ok": True, **entry}

    wanted = payload.get("id")
    item = next((e for e in ([draft] if draft else []) + items if e["id"] == wanted), None)
    if action == "discard" and (item is None or (payload.get("draft_only") and item is not draft)):
        # Another window may have replaced or already applied this draft.
        return {"ok": True}
    if action in ("save", "apply", "discard"):
        if action != "discard" and wanted and (not draft or wanted != draft["id"]):
            raise ValueError("This patch has been replaced. Select a new area.")
        if action == "discard" and draft and item is draft:
            Path(draft["file"]).unlink(missing_ok=True)
            with lock:
                state["patch_draft"] = None
            return {"ok": True}
        if not base.is_file():
            if items:
                raise ValueError("The unpatched panorama is missing. Stitch again to recreate it.")
            shutil.copy2(panorama, base)
        edited, adopted = True, ""
        if action == "discard":
            items.remove(item)
        elif draft:
            edited, adopted = _adopt_edit(draft)
            if not edited:
                # Reprojecting an untouched cut and encoding it again can
                # alter pixels. Keep the draft open and the photo byte-exact.
                return {"ok": True, "applied": len(items), "changed": False,
                        "edited": False, "adopted": "", "patch_file": draft["file"]}
            items.append(draft)
        elif not items:
            raise ValueError("No patch has been made yet.")
        result = _compose(base, items)
        previous = _image(panorama)
        changed = previous.shape != result.shape or (
            cv2.norm(previous, result, cv2.NORM_L1) / result.size > 0.05)
        if items:
            write_image(panorama, result, [cv2.IMWRITE_JPEG_QUALITY, 100])
        else:
            with staged_files(root) as stage:
                shutil.copy2(base, stage / panorama.name)
        with lock:
            state.update(patch_list=items, preview_generation=state.get("preview_generation", 0) + 1)
            if action != "discard":
                state["patch_draft"] = None
        if action == "discard":
            Path(item["file"]).unlink(missing_ok=True)
        return {"ok": True, "applied": len(items), "changed": changed, "edited": edited,
                "adopted": adopted, "patch_file": draft["file"] if draft else ""}
    if not item:
        raise ValueError("Unknown patch.")
    if item is not draft and (draft or payload.get("draft_only")):
        raise ValueError("This patch has already been applied. Select a new area.")
    path = Path(item["file"])
    if action == "replace":
        picture = _read_picture(Path(payload["path"]))
        if picture is None:
            raise ValueError("The editor could not read that image.")
        write_image(path, picture)
    elif action == "open":
        editor = next((e for e in _detect_editors() if e["id"] == payload.get("editor")), None)
        if editor is None:
            raise ValueError("Choose an installed image editor or use the built-in brush.")
        subprocess.Popen([editor["command"], str(path)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    elif action == "paint":
        _paint(path, payload["mask"])
    else:
        raise ValueError("Unknown patch operation.")
    # A reloaded browser must be able to apply a brush stroke or an external
    # edit. The file digest is still checked at apply time.
    with lock:
        item["edited"] = True
    return {"ok": True}
