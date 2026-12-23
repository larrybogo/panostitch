"""Stage writes on the same filesystem, publishing only complete artifacts."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from ..image_io import imwrite


@contextmanager
def staged_files(directory: Path, *, remove: Iterable[str] = ()) -> Iterator[Path]:
    """Publish a related set of files, rolling back any incomplete replacements."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".stage-") as tmp:
        stage = Path(tmp)
        yield stage
        new = {file.name for file in stage.iterdir() if file.is_file()}
        backup = stage / ".previous"
        backup.mkdir()
        installed = []
        try:
            for name in sorted(new | set(remove)):
                target = directory / name
                if target.exists():
                    # Keep the current version available for concurrent readers.
                    try:
                        os.link(target, backup / name)
                    except OSError:
                        import shutil
                        shutil.copy2(target, backup / name)
                if name in new:
                    os.replace(stage / name, target)
                else:
                    target.unlink(missing_ok=True)
                installed.append(name)
        except OSError:
            for name in reversed(installed):
                if (backup / name).exists():
                    os.replace(backup / name, directory / name)
                else:
                    (directory / name).unlink(missing_ok=True)
            raise


def write_image(path: Path, image: np.ndarray, params: list[int] | None = None) -> None:
    """OpenCV reports some write failures with False, others with cv2.error."""
    with staged_files(path.parent) as stage:
        try:
            ok = imwrite(stage / path.name, image, params)
        except cv2.error as exc:
            raise OSError(f"Could not encode {path.name}. Check the image format.") from exc
        if not ok:
            raise OSError(f"Could not write {path.name}. Check free space and permissions.")
