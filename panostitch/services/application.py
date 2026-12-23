"""Coordinate a single local editing session and its background operations."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import jobs
from .exports import _save_job
from .mask_store import mask_payload, save_mask
from .platform import _open_in_viewer
from .project_files import _project_alignment_snapshot, _read_project_file, _write_project_file
from .retouch import _project_patches_payload, patch_action
from .sessions import (
    _clear_recovery,
    _mask_dir,
    _mask_folder,
    _mask_key,
    _masked_image_indices,
    _read_recovery,
    _write_recovery,
)


class Conflict(ValueError):
    """An operation would replace active work or apply edits to the wrong capture."""


def _folder(value: str) -> Path:
    if not value.strip() or not (path := Path(value.strip()).expanduser()).is_dir():
        raise ValueError("Image folder does not exist.")
    return path.absolute()


def _image_order(project: dict, key: str) -> list[str]:
    names = project.get(key) or []
    if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
            or len(names) != len(set(names))):
        raise ValueError("Check the source image order for duplicate or invalid names.")
    return names


class Workspace:
    def __init__(self):
        self.state: dict[str, Any] = {"status": "idle", "message": "Ready."}
        self.lock = threading.Lock()
        # Serialize mutations, but let the browser keep reading progress and cancel.
        self._commands = threading.Lock()
        self.cancel = threading.Event()
        self._worker: threading.Thread | None = None
        self.recovery = _read_recovery()
        self._opening: tuple[str, Path, dict] | None = None
        _mask_folder["key"] = "default"

    @property
    def busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    @property
    def session_id(self) -> str:
        return Path(self.state.get("artifact_dir") or "").name

    def snapshot(self, compact: bool = False) -> dict:
        with self.lock:
            state = self.state
            if compact and self.busy:
                return {"status": "running", "progress": state.get("progress", 0),
                        "message": state.get("message"), "operation": state.get("operation")}
            result = {k: v for k, v in state.items()
                      if k not in ("artifact_dir", "render_cache", "pending_patches")}
            if self.busy:
                result["status"] = "running"
            result["session_id"] = self.session_id
            result["recovery_available"] = self.recovery is not None and state["status"] == "idle"
            result["unsaved"] = state.get("preview_generation", 0) > state.get("saved_generation", 0)
            result["patch_count"] = len(state.get("patch_list", [])) + len(state.get("pending_patches", []))
            result.setdefault("masked_images", [])
            return result

    def _start(self, title: str, target, *args) -> None:
        self.cancel.clear()
        with self.lock:
            self.state.update(status="running", progress=0, operation=title, message=title + "…")

        def run():
            try:
                target(*args)
                if self.state.get("status") in {"loaded", "aligned", "done", "merged", "optimized"}:
                    self.recovery = None
                    if target is _save_job:
                        _write_recovery(self.state, self.lock)
            except Exception as exc:
                with self.lock:
                    self.state.update(status="error", progress=100, message=f"{title} failed: {exc}")

        self._worker = threading.Thread(target=run, name=title, daemon=True)
        self._worker.start()

    def execute(self, action: str, payload: dict) -> dict:
        if action in ("cancel", "cancel-save"):
            if self.busy:
                self.cancel.set()
            return {"ok": True}
        with self._commands:
            if self.busy:
                raise Conflict("Finish or cancel the current operation first.")
            if payload.get("session_id") and payload["session_id"] != self.session_id:
                raise Conflict("The active capture has changed. Reopen the editor from the workspace.")
            if action.startswith("patch/"):
                self._require_panorama()
                response = patch_action(action[6:], payload, self.state, self.lock)
                _write_recovery(self.state, self.lock)
                return response
            if self.state.get("patch_draft"):
                # A second window can otherwise invalidate the image being
                # retouched and make its draft impossible to apply or close.
                invalidates = action == "checkpoint" and any(
                    payload.get(key) for key in ("order_changed", "stale", "recovery_pending"))
                if invalidates or action in {"load", "run", "preview", "merge", "optimize", "mask", "save"}:
                    raise Conflict("Apply or discard the open patch before continuing.")
            handler = {
                "new-project": self._new,
                "open-project": self._open,
                "save-project": self._save_project,
                "resume-recovery": self._resume,
                "dismiss-recovery": self._dismiss,
                "checkpoint": self._checkpoint,
                "load": self._load,
                "run": self._align,
                "preview": self._preview,
                "optimize": self._optimize,
                "merge": self._merge,
                "mask": self._mask,
                "save": self._export,
                "open-viewer": self._viewer,
            }.get(action)
            if handler is None:
                raise LookupError("Unknown operation.")
            return handler(payload) or {"ok": True}

    def _dismiss(self, _payload):
        self.recovery = None
        _clear_recovery()

    def _new(self, payload):
        self._dismiss(payload)
        self._opening = None
        with self.lock:
            _mask_folder["key"] = "default"
            self.state.clear()
            self.state.update(status="idle", message="New project ready.")

    def _resume(self, _payload):
        if not self.recovery or self.state.get("status") != "idle":
            raise ValueError("There is no session to resume.")
        with self.lock:
            self.state.clear()
            self.state.update(self.recovery)
            self.recovery = None
            folder = ((self.state.get("project") or {}).get("image_folder")
                      or (self.state.get("run_spec") or {}).get("image_dir"))
            _mask_folder["key"] = _mask_key(folder)
            self.state["masked_images"] = _masked_image_indices()

    def _open(self, payload):
        project = _read_project_file(payload.get("path", ""))
        folder = _folder(project["image_folder"])
        # Keep binary edits server-side and separate from the active project
        # until the new folder has been decoded successfully.
        edits = {k: project.pop(k) for k in ("patches", "masks") if k in project}
        project["_open_id"] = uuid4().hex
        self._opening = project["_open_id"], folder, edits
        return {"project": project}

    def _save_project(self, payload):
        if not isinstance(payload.get("project"), dict):
            raise ValueError("No project data was provided.")
        project = dict(payload["project"])
        project["alignment"] = ({} if self.state.get("alignment_changed")
                                else _project_alignment_snapshot(self.state))
        masks = mask_payload(_mask_dir())
        order = _image_order(project, "image_order")
        old = [s["name"] for s in self.state.get("source_images", [])]
        if old and order and order != old:
            positions = {name: i for i, name in enumerate(order)}
            masks = {str(positions[old[int(i)]]): value for i, value in masks.items()
                     if int(i) < len(old) and old[int(i)] in positions}
            project["alignment"] = {}
        project["masks"] = masks
        project["patches"] = _project_patches_payload(self.state)
        target = _write_project_file(payload.get("path", ""), project)
        return {"ok": True, "path": str(target)}

    def _checkpoint(self, payload):
        state = self.state
        if not state.get("artifact_dir"):
            raise ValueError("Load images before saving recovery data.")
        project = payload.get("project")
        if state.get("alignment_changed") and not isinstance(project, dict):
            raise Conflict("The alignment has changed. Reopen Control points after aligning again.")
        points = payload.get("manual_points", state.get("manual_points", {}))
        if not isinstance(points, dict):
            raise ValueError("Invalid control points.")
        with self.lock:
            if isinstance(project, dict):
                state["project"] = project
            state.setdefault("project", {})["manual_points"] = points
            state["manual_points"] = points
            if "recovery_pending" in payload:
                state["recovery_pending"] = bool(payload["recovery_pending"])
            if "run_spec" in state:
                spec = state["run_spec"]
                spec["manual_points"] = points
                if isinstance(project, dict):
                    spec["settings"] = dict(project.get("settings") or spec["settings"])
                    spec["save_path"] = project.get("save_path", "")
                if payload.get("order_changed") or state.get("alignment_changed"):
                    # Do not renumber the on-disk masks here. The next Align
                    # remaps them by filename after decoding the new selection.
                    state.update(alignment_changed=True, can_preview=False, pairs=[], layout=None,
                                 panorama=None, panorama_overlay=None, panorama_stage="stale",
                                 render_cache=None, recovery_pending=False, optimizer=None,
                                 alignment_warning=None, rejected_images=[], kept_images=[],
                                 quality_ok=False, coverage_warnings=[], coverage_pixels={})
            if payload.get("stale") and state.get("panorama"):
                state.update(panorama_stage="stale", render_cache=None)
        _write_recovery(state, self.lock)
        if state.get("recovery_error"):
            raise ValueError(state["recovery_error"])

    def _load(self, payload):
        folder = _folder(payload.get("path", ""))
        project = dict(payload.get("project") or {})
        token = project.pop("_open_id", None)
        edits = {}
        if token:
            if not self._opening or self._opening[:2] != (token, folder):
                raise Conflict("Reopen this project before loading its edits.")
            edits = self._opening[2]
        self._opening = None
        self._start("Loading images", jobs._load_job, str(folder), self.state, self.lock,
                    self.cancel, project, edits)

    def _align(self, payload):
        folder = _folder(payload.get("path", ""))
        project = dict(payload.get("project") or {})
        project.pop("_open_id", None)
        settings = payload.get("settings", project.get("settings")) or {}
        points = payload.get("manual_points", project.get("manual_points")) or {}
        order = _image_order({**project, **payload}, "image_order")
        excluded = _image_order({**project, **payload}, "excluded_images")
        project.update(image_folder=str(folder), manual_points=points, excluded_images=excluded)
        self._start("Aligning images", jobs._run_job, str(folder), settings, points, excluded,
                    order, self.state, self.lock, self.cancel, project)

    def _require_alignment(self, *, refining: bool = False) -> None:
        # A failed automatic match still has a pair report. Manual points can
        # supply the missing overlap; a render still needs a working solution.
        usable = self.state.get("can_preview") or (refining and self.state.get("pairs"))
        if self.state.get("alignment_changed") or not self.state.get("run_spec") or not usable:
            raise ValueError("Align the source images first.")

    def _require_panorama(self) -> Path:
        state = self.state
        if not state.get("panorama") or state.get("panorama_stage") not in ("optimized", "initial"):
            raise ValueError("Stitch a current panorama first.")
        if state.get("recovery_pending") or state.get("provisional"):
            raise ValueError("Apply the pending changes before exporting or editing the panorama.")
        if (state.get("run_spec", {}).get("settings", {}).get("output_full")
                and not state.get("full_resolution")):
            raise ValueError("Stitch at full resolution to apply these edits before export.")
        return Path(state["artifact_dir"]) / state["panorama"]

    def _view_panorama(self) -> Path:
        """The last completed panorama, even when newer edits are pending."""
        state = self.state
        name = state.get("completed_panorama") or state.get("panorama")
        directory = state.get("artifact_dir")
        if not name or not directory:
            raise ValueError("Stitch a panorama first.")
        path = Path(directory) / name
        if not path.is_file():
            raise ValueError("The previous panorama is no longer available. Stitch again.")
        return path

    def _preview(self, payload):
        self._require_alignment()
        settings = payload.get("settings")
        live = bool(payload.get("live"))
        if live and (self.state.get("panorama_stage") == "stale" or self.state.get("recovery_pending")):
            raise Conflict("Stitch the panorama again to apply the pending edits.")
        mode = payload.get("live_mode")
        if mode not in ("appearance", "appearance_fast", "render"):
            mode = "render"
        if isinstance(settings, dict):
            with self.lock:
                self.state["run_spec"]["settings"].update(settings)
        self._start("Building panorama", jobs._preview_job, self.state, self.lock,
                    payload.get("manual_points"), self.cancel, live, mode)

    def _optimize(self, payload):
        self._require_alignment(refining=True)
        pair = payload.get("selected_pair")
        if not pair or len(pair) != 2:
            raise ValueError("Choose the two images to optimize.")
        self._start("Optimizing control points", jobs._optimize_job, self.state, self.lock,
                    payload.get("manual_points"), tuple(map(int, pair)), self.cancel)

    def _merge(self, payload):
        self._require_alignment(refining=True)
        self._start("Refining alignment", jobs._merge_job, self.state, self.lock,
                    payload.get("manual_points"), self.cancel)

    def _mask(self, payload):
        index = int(payload.get("index", -1))
        if not 0 <= index < len(self.state.get("source_images", [])):
            raise ValueError("Choose a source image for this mask.")
        save_mask(_mask_dir(), index, payload.get("png"))
        with self.lock:
            self.state.update(masked_images=_masked_image_indices(), render_cache=None)
            if self.state.get("panorama"):
                self.state["panorama_stage"] = "stale"
        _write_recovery(self.state, self.lock)

    def _viewer(self, payload):
        source = self._view_panorama()
        message = _open_in_viewer(source, str(payload.get("viewer") or "").strip())
        return {"ok": True, "message": message.strip()}

    def _export(self, payload):
        source = self._require_panorama()
        path = str(payload.get("path") or "").strip()
        if not path:
            raise ValueError("Enter a save path.")
        target = Path(os.path.expanduser(path)).absolute()
        if not target.suffix:
            target = target.with_suffix(".jpg")
        if not target.parent.is_dir():
            raise ValueError("The save folder does not exist.")
        if target.resolve().is_relative_to(source.parent.resolve()):
            raise ValueError("Save outside the temporary workspace.")
        folder = Path(self.state["run_spec"]["image_dir"])
        if target.exists() and target.parent.resolve() == folder.resolve():
            names = {item["name"] for item in self.state["source_images"]}
            names.update(self.state["run_spec"].get("excluded_images") or [])
            if any(target.resolve() == (folder / name).resolve() for name in names):
                raise ValueError("Choose a different filename to preserve the source photograph.")
        self._start("Saving panorama", _save_job, target, source, self.state, self.lock,
                    self.cancel, self.state.get("preview_generation", 0))
