"""Write the current panorama with cancellation and atomic replacement."""
from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path
from typing import Any, Dict

import cv2

from ..image_io import imread, imwrite
from .frames import _set_progress


class _SaveCancelled(Exception):
    pass


def _save_job(target: Path, source: Path, state: Dict[str, Any],
              lock: threading.Lock, cancel: threading.Event,
              generation: int = 0) -> None:
    temporary: Path | None = None
    try:
        if cancel.is_set():
            raise _SaveCancelled()
        _set_progress(state, lock, 10, "Reading the optimized panorama…",
                      "Saving panorama")
        temporary = target.with_name(
            f".{target.stem}.panostitch-{os.getpid()}-{threading.get_ident()}"
            f"{target.suffix}"
        )
        same_jpeg = (source.suffix.lower() in (".jpg", ".jpeg")
                     and target.suffix.lower() in (".jpg", ".jpeg"))
        if same_jpeg:
            _set_progress(state, lock, 45, "Copying the stitched JPEG…",
                          "Saving panorama")
            shutil.copyfile(source, temporary)
        else:
            image = imread(source)
            if image is None:
                raise ValueError("Could not read the optimized panorama")
            if cancel.is_set():
                raise _SaveCancelled()
            _set_progress(state, lock, 45, "Encoding the selected output format…",
                          "Saving panorama")
            suffix = target.suffix.lower()
            params = []
            if suffix in (".jpg", ".jpeg"):
                params = [cv2.IMWRITE_JPEG_QUALITY, 100]
            elif suffix == ".webp":
                params = [cv2.IMWRITE_WEBP_QUALITY, 100]
            if not imwrite(temporary, image, params):
                raise ValueError("Could not write the equirectangular image")
        if cancel.is_set():
            raise _SaveCancelled()
        _set_progress(state, lock, 90, "Finalizing the saved file…",
                      "Saving panorama")
        os.replace(temporary, target)
        temporary = None
        message = f"Saved equirectangular panorama to {target}."
        with lock:
            state.update(status="done", progress=100,
                         operation="Save complete", message=message,
                         saved_path=str(target),
                         saved_generation=generation)
    except _SaveCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Save cancelled",
                         message="Panorama save cancelled; no incomplete file was kept.")
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Save failed",
                         message=f"Could not save the panorama: {exc}")
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
