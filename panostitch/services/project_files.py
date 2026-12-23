"""Read and atomically save Panostitch project documents."""
from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict

from .retouch import validate_saved_patch


def _check_manual_points(points: dict) -> None:
    for key, values in points.items():
        if not re.fullmatch(r"\d+-\d+", key) or not isinstance(values, list):
            raise ValueError("Invalid project control point pair.")
        for point in values:
            if (not isinstance(point, list) or len(point) != 4
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point)):
                raise ValueError(f"Invalid control point coordinates for pair {key}.")


def _project_file_path(value: str) -> Path:
    if not value.strip():
        raise ValueError("Choose a location for the project.")
    target = Path(os.path.expanduser(value.strip()))
    if not target.is_absolute():
        target = Path.cwd() / target
    if target.suffix.lower() not in (".panostitch", ".json"):
        target = target.with_name(target.name + ".panostitch")
    return target


def _read_project_file(path: str) -> Dict[str, Any]:
    target = Path(os.path.expanduser(path)).resolve()
    if not target.is_file():
        raise ValueError(f"Project file does not exist: {target}")
    with target.open("r", encoding="utf-8") as handle:
        project = json.load(handle)
    if not isinstance(project, dict) or project.get("format") != "panostitch-project":
        raise ValueError("This is not a Panostitch project file.")
    version = int(project.get("version", 0))
    if version not in (1, 2):
        raise ValueError("This Panostitch project version is not supported.")
    project.setdefault("image_folder", "")
    project.setdefault("excluded_images", [])
    project.setdefault("image_order", [])
    project.setdefault("settings", {})
    project.setdefault("manual_points", {})
    project.setdefault("save_path", "")
    project.setdefault("alignment", {})
    if not isinstance(project["image_folder"], str):
        raise ValueError("The project needs a source folder path.")
    for key in ("settings", "manual_points", "masks"):
        if key in project and not isinstance(project[key], dict):
            raise ValueError(f"Invalid project field: {key}.")
    _check_manual_points(project["manual_points"])
    for key in ("excluded_images", "image_order"):
        names = project[key]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(f"Invalid project field: {key}.")
        if len(set(names)) != len(names):
            raise ValueError("A source frame appears more than once in the project order.")
    patches = project.get("patches", [])
    if not isinstance(patches, list) or any(not isinstance(p, dict) for p in patches):
        raise ValueError("Invalid patch list.")
    for patch in patches:
        validate_saved_patch(patch)
    # Version 1 projects are still valid.  Upgrade them in memory so the next
    # save writes the current native schema without requiring a conversion
    # command from the user.
    project["version"] = 2
    return project


def _write_project_file(path: str, project: Dict[str, Any]) -> Path:
    target = _project_file_path(path)
    if not target.parent.is_dir():
        raise ValueError("The project folder does not exist.")
    payload = dict(project)
    payload.pop("_open_id", None)
    payload.update(format="panostitch-project", version=2)
    temporary = target.with_name(
        f".{target.name}.tmp-{os.getpid()}-{threading.get_ident()}"
    )
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def _project_alignment_snapshot(state: Dict[str, Any]) -> Dict[str, Any]:
    """Return the solved alignment metadata that belongs in a project file.

    The source photographs stay referenced by path; the project itself stores
    the reproducible settings and the solved camera layout, not a second copy
    of every photograph or the temporary rendered JPEGs.
    """
    snapshot: Dict[str, Any] = {}
    for key in (
            "status", "panorama_stage", "quality_ok", "optimizer",
            "kept_images", "rejected_images", "coverage_warnings",
            "coverage_pixels", "layout"):
        if key in state and state[key] is not None:
            snapshot[key] = state[key]
    artifact_dir = state.get("artifact_dir")
    layout_name = state.get("layout")
    if artifact_dir and layout_name:
        layout_path = Path(artifact_dir) / str(layout_name)
        try:
            with layout_path.open("r", encoding="utf-8") as handle:
                layout = json.load(handle)
            if isinstance(layout, dict):
                snapshot["camera_layout"] = layout
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return snapshot
