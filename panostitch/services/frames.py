"""Capture ordering, frame loading, thumbnails and progress."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from ..cli import IMG_EXTS
from ..image_io import imread, imwrite

# Exclude generated panoramas when a user saves back into the source folder.
_OUTPUT_PREFIXES = ("panostitch-panorama", "panostitch_panorama",
                    "panostitch2-panorama", "panostitch2_panorama")


def _looks_like_output(path: Path) -> bool:
    stem = path.stem.lower()
    return any(stem == prefix or stem.startswith(prefix + "-")
               or stem.startswith(prefix + "_")
               for prefix in _OUTPUT_PREFIXES)


def _image_files(image_dir: str) -> List[Path]:
    root = Path(image_dir)
    return sorted(
        (path for path in root.iterdir()
         if path.is_file() and path.suffix.lower() in IMG_EXTS
         and not _looks_like_output(path)),
        key=lambda path: path.name,
    )


def _ordered_image_files(image_dir: str, image_order: List[str] | None = None,
                         excluded_names: set[str] | None = None) -> List[Path]:
    """Return files in the order confirmed in the source-image strip."""
    files = _image_files(image_dir)
    if excluded_names:
        files = [path for path in files if path.name not in excluded_names]
    if not image_order:
        return files
    by_name = {path.name: path for path in files}
    # The confirmed order is also the selection. Files written later (for
    # example an export in the same directory) must never become new frames.
    selected = [name for name in image_order if not excluded_names or name not in excluded_names]
    if len(selected) != len(set(selected)):
        raise ValueError("There are duplicate frames in the capture order.")
    missing = [name for name in selected if name not in by_name]
    if missing:
        raise ValueError(f"Missing source frame: {missing[0]}. Check the original folder.")
    return [by_name[name] for name in selected]


def _set_progress(state: Dict[str, Any], lock: threading.Lock,
                  percent: int, message: str,
                  operation: str = "Working") -> None:
    with lock:
        state.update(status="running", progress=max(0, min(100, int(percent))),
                     message=message, operation=operation)


class _AlignmentOnly(Exception):
    """Raised to skip panorama construction without reporting a failure."""


class _OperationCancelled(Exception):
    pass


def _raise_if_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise _OperationCancelled()


def _load_images_with_progress(image_dir: str, state: Dict[str, Any],
                               lock: threading.Lock,
                               excluded_names: set[str] | None = None,
                               image_order: List[str] | None = None,
                               progress_start: int = 0,
                               progress_end: int = 100,
                               cancel: threading.Event | None = None,
                               skipped: List[str] | None = None
                               ) -> Tuple[List[Path], List[np.ndarray]]:
    files = _ordered_image_files(image_dir, image_order, excluded_names)
    if not files:
        raise ValueError(f"No images found in {image_dir!r}")
    images: List[np.ndarray] = []
    usable: List[Path] = []
    for index, path in enumerate(files, 1):
        _raise_if_cancelled(cancel)
        with lock:
            fraction = index / max(len(files), 1)
            progress = progress_start + int((progress_end - progress_start) * fraction)
            state.update(status="running", progress=progress,
                         operation="Loading images",
                         message=f"Loading image {index}/{len(files)}: {path.name}")
        image = imread(path)
        if image is None:
            # One unreadable file used to abandon the whole folder, so a
            # leftover zero-byte JPEG looked like a broken program.  Skipping
            # is opt-in: the stitching paths must still refuse to silently
            # drop a frame the layout expects.
            if skipped is None:
                raise ValueError(f"Failed to read {path.name!r}")
            skipped.append(path.name)
            continue
        usable.append(path)
        images.append(image)
    _raise_if_cancelled(cancel)
    if not images:
        names = ", ".join(skipped or [path.name for path in files[:5]])
        raise ValueError(f"No image in this folder could be read: {names}")
    return usable, images


def _load_selected_pair_with_progress(
        image_dir: str, state: Dict[str, Any], lock: threading.Lock,
        selected_pair: Tuple[int, int], excluded_names: set[str] | None = None,
        image_order: List[str] | None = None,
        progress_start: int = 0, progress_end: int = 100,
        cancel: threading.Event | None = None
        ) -> Tuple[List[Path], List[np.ndarray]]:
    """Load only the two active editor images for a targeted optimization."""
    files = _ordered_image_files(image_dir, image_order, excluded_names)
    a, b = selected_pair
    if a == b or a < 0 or b < 0 or a >= len(files) or b >= len(files):
        raise ValueError("The selected control-point image pair is no longer available.")
    selected_files = [files[a], files[b]]
    images: List[np.ndarray] = []
    for number, path in enumerate(selected_files, 1):
        _raise_if_cancelled(cancel)
        with lock:
            fraction = number / len(selected_files)
            progress = progress_start + int((progress_end - progress_start) * fraction)
            state.update(
                status="running", progress=progress,
                operation="Loading selected images",
                message=f"Loading selected image {number}/2: {path.name}",
            )
        image = imread(path)
        if image is None:
            raise ValueError(f"Failed to read {path.name!r}")
        images.append(image)
    _raise_if_cancelled(cancel)
    return selected_files, images


def _save_source_previews(files: List[Path], images: List[np.ndarray],
                          out_dir: Path) -> List[Dict[str, Any]]:
    previews: List[Dict[str, Any]] = []
    for index, (path, image) in enumerate(zip(files, images), 1):
        height, width = image.shape[:2]
        scale = min(1.0, 260.0 / max(height, width))
        thumb = image if scale >= 0.999 else cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        name = f"source_{index}.jpg"
        target = out_dir / name
        if not imwrite(target, thumb):
            raise ValueError(f"Could not write preview for {path.name!r}")
        editor_name = f"source_editor_{index}.jpg"
        editor_target = out_dir / editor_name
        if not imwrite(editor_target, image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError(f"Could not write editor image for {path.name!r}")
        previews.append({
            "index": index,
            "name": path.name,
            "width": width,
            "height": height,
            "thumbnail": name,
            "editor": editor_name,
        })
    return previews
