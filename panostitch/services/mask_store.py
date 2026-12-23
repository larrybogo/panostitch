"""Painted masks are indexed for the solver and associated with source names on disk."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from .storage import staged_files, write_image


def decode_mask(data: str) -> tuple[bytes, np.ndarray]:
    try:
        raw = base64.b64decode(data.split(",", 1)[-1], validate=True)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    except (AttributeError, TypeError, ValueError, cv2.error) as exc:
        raise ValueError("Mask image could not be decoded.") from exc
    if image is None:
        raise ValueError("Mask image could not be decoded.")
    return raw, image


def mask_payload(root: Path) -> dict[str, str]:
    return {str(int(path.stem[5:])): base64.b64encode(path.read_bytes()).decode()
            for path in sorted(root.glob("mask_*.png")) if path.stem[5:].isdigit()}


def restore_masks(root: Path, masks: dict[str, str], order: list[str] | None = None,
                  inactive: dict[str, str] | None = None) -> None:
    previous = [path.name for path in root.glob("mask_*.png")]
    with staged_files(root, remove=previous) as stage:
        for key, data in masks.items():
            if not str(key).isdigit() or (order is not None and int(key) >= len(order)):
                raise ValueError(f"Mask {key} has no corresponding frame.")
            raw, _ = decode_mask(data)
            (stage / f"mask_{int(key)}.png").write_bytes(raw)
        if order is not None:
            (stage / "order.json").write_text(
                json.dumps({"order": order, "inactive": inactive or {}}), encoding="utf-8")


def arrange_masks(root: Path, order: list[str], masks: dict[str, str] | None = None) -> None:
    """A drag or exclusion changes indices. Move the paint with its source."""
    if masks is not None:
        restore_masks(root, masks, order)
        return
    record = root / "order.json"
    if not record.exists():
        # Legacy folders used positional indices only. Adopt their current order.
        with staged_files(root) as stage:
            (stage / record.name).write_text(json.dumps({"order": order}), encoding="utf-8")
        return
    saved = json.loads(record.read_text(encoding="utf-8"))
    old = saved["order"]
    if old == order:
        return
    by_name = dict(saved.get("inactive", {}))
    for key, data in mask_payload(root).items():
        if int(key) >= len(old):
            raise ValueError("Cannot identify the frame for an existing mask. Check the capture order.")
        by_name[old[int(key)]] = data
    masks = {str(i): by_name.pop(name) for i, name in enumerate(order) if name in by_name}
    restore_masks(root, masks, order, by_name)


def save_mask(root: Path, index: int, data: str | None) -> None:
    target = root / f"mask_{index}.png"
    if not data:
        target.unlink(missing_ok=True)
        return
    _, image = decode_mask(data)
    write_image(target, image)
