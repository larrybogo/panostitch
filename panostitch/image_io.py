"""Use Python's Unicode file paths where Windows OpenCV uses a narrow C path."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Keep OpenCV's usual None result for missing, empty or unreadable files."""
    name = os.fspath(path)
    if os.name != "nt" or name.isascii():
        return cv2.imread(name, flags)
    try:
        data = np.fromfile(name, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> bool:
    """Use the same codec options for the in-memory and normal OpenCV paths."""
    name = os.fspath(path)
    if os.name != "nt" or name.isascii():
        return cv2.imwrite(name, image, params or [])
    ok, encoded = cv2.imencode(Path(name).suffix, image, params or [])
    if not ok:
        return False
    return Path(name).write_bytes(memoryview(encoded)) == encoded.nbytes
