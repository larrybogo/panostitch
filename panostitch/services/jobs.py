"""Background loading, alignment, stitching and control-point refinement."""
from __future__ import annotations

import copy
import itertools
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

from ..detector import detect_features
from ..image_io import imwrite
from ..masks import load_mask_files
from ..match_graph import build_topology
from ..matcher import candidate_pairs
from ..stitcher import PanoStitcher, alignment_quality
from .alignment import (
    _load_alignment_cache,
    _merge_cached_alignment,
    _save_alignment_cache,
    _save_layout_artifact,
)
from .frames import (
    _AlignmentOnly,
    _load_images_with_progress,
    _load_selected_pair_with_progress,
    _OperationCancelled,
    _raise_if_cancelled,
    _save_source_previews,
    _set_progress,
)
from .mask_store import arrange_masks
from .reports import (
    _editor_control_payload,
    _pair_report,
    _reports_from_global_result,
    _reports_from_selected_pair,
    _save_control_point_views,
    _save_control_points,
    _save_overlay,
    _save_panorama_editor_overlay,
    _save_warp_preview,
)
from .retouch import _apply_pending_patches, _project_patches_payload, stage_render_edits
from .sessions import (
    _format_duration_message,
    _mask_dir,
    _mask_folder,
    _mask_key,
    _masked_image_indices,
    _new_session_dir,
    _project_from_spec,
    _prune_sessions,
    _record_timing,
    _write_recovery,
)
from .settings import (
    _apply_threads,
    _build_config,
    _capture_role_message,
    _capture_roles,
    _coverage_message,
    _normalize_manual_points,
)
from .storage import staged_files


def _capture_settings(settings: dict, count: int) -> dict:
    options = dict(settings)
    if options.get("capture_layout") == "auto" or options.get("capture_layout_mode") == "auto":
        options["capture_layout_mode"] = "auto"
        options["capture_layout"] = "ring6_zenith_nadir" if count in (6, 8, 9, 10) else "custom"
    return options


def _load_job(image_dir: str, state: Dict[str, Any],
              lock: threading.Lock, cancel: threading.Event,
              project: Dict[str, Any] | None = None,
              edits: dict | None = None) -> None:
    previous_key = _mask_folder["key"]
    try:
        image_dir = os.path.abspath(os.path.expanduser(image_dir))
        out_dir = _new_session_dir("load")
        project = dict(project or {})
        edits = edits or {}
        project.setdefault("format", "panostitch-project")
        project.setdefault("version", 2)
        project.setdefault("alignment", {})
        project["image_folder"] = image_dir
        excluded_images = [str(name) for name in (project.get("excluded_images") or [])]
        image_order = [str(name) for name in (project.get("image_order") or [])]
        unreadable: List[str] = []
        files, images = _load_images_with_progress(
            image_dir, state, lock, set(excluded_images), image_order,
            progress_start=0, progress_end=100, cancel=cancel,
            skipped=unreadable)
        names = [path.name for path in files]
        if image_order and any(name not in names for name in image_order if name not in excluded_images):
            raise ValueError("The project references missing or unreadable frames. Check the source folder.")
        project["image_order"] = names
        project["excluded_images"] = excluded_images
        project["settings"] = _capture_settings(project.get("settings") or {}, len(files))
        source_images = _save_source_previews(files, images, out_dir)
        _raise_if_cancelled(cancel)
        _mask_folder["key"] = _mask_key(image_dir)
        arrange_masks(_mask_dir(), names, edits.get("masks"))
        with lock:
            state.clear()
            message = f"Loaded {len(images)} images from {image_dir}."
            if unreadable:
                shown = ", ".join(unreadable[:3])
                if len(unreadable) > 3:
                    shown += "…"
                message += (f" Skipped {len(unreadable)} unreadable "
                            f"{'file' if len(unreadable) == 1 else 'files'}: {shown}.")
            state.update(
                status="loaded",
                progress=100,
                message=message,
                unreadable=unreadable,
                images=len(images),
                source_images=source_images,
                artifact_dir=str(out_dir),
                project=project,
                masked_images=_masked_image_indices(),
                pending_patches=edits.get("patches", []),
                manual_points=project.get("manual_points", {}),
            )
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        _mask_folder["key"] = previous_key
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Load cancelled",
                         message="Image loading cancelled.")
    except Exception as exc:
        _mask_folder["key"] = previous_key
        with lock:
            state.update(status="error", operation="Load failed", message=f"Could not load images: {exc}")


def _run_job(image_dir: str, settings: Dict[str, Any],
             manual_points: Dict[str, Any],
             excluded_images: List[str],
             image_order: List[str],
             state: Dict[str, Any], lock: threading.Lock,
             cancel: threading.Event,
             project: Dict[str, Any] | None = None) -> None:
    started_at = time.time()
    previous_key = _mask_folder["key"]
    previous_order = [s["name"] for s in state.get("source_images", [])]
    try:
        image_dir = os.path.abspath(os.path.expanduser(image_dir))
        same_folder = previous_key == _mask_key(image_dir)
        pending = _project_patches_payload(state) if same_folder else []
        out_dir = _new_session_dir("run")
        files, images = _load_images_with_progress(
            image_dir, state, lock, set(excluded_images or []), image_order,
            progress_start=0, progress_end=12, cancel=cancel)
        _raise_if_cancelled(cancel)
        source_images = _save_source_previews(files, images, out_dir)
        settings = _capture_settings(settings, len(files))
        if project is not None:
            project = dict(project, settings=settings, image_order=[p.name for p in files])
        cfg = _build_config(settings, out_dir)
        _apply_threads(getattr(cfg, "cpu_threads", 0))
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 14,
                      f"Loaded {len(images)} images. Detecting features…",
                      "Aligning images")
        def detect_progress(done: int, total: int) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 14 + int(16 * done / max(total, 1)),
                f"Detecting features ({done}/{total})", "Aligning images")

        _mask_folder["key"] = _mask_key(image_dir)
        arrange_masks(_mask_dir(), [path.name for path in files])
        mask_arrays = load_mask_files(_mask_dir())
        phase_started = time.time()
        features = detect_features(images, cfg, detect_progress,
                                   masks=mask_arrays)
        phase_times = {"detect": time.time() - phase_started}
        phase_started = time.time()
        reports: List[Dict[str, Any]] = []
        pairs: List[Any] = []
        combinations = (candidate_pairs(len(features), cfg.capture_layout)
                        or list(itertools.combinations(range(len(features)), 2)))
        for pair_number, (a, b) in enumerate(combinations, 1):
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 30 + int(25 * (pair_number - 1) / max(len(combinations), 1)),
                f"Matching image pair {a + 1} → {b + 1} ({pair_number}/{len(combinations)})",
                "Aligning images")
            report, points, homography, pair_match = _pair_report(
                features[a], features[b], cfg,
                normalized_manual.get((a, b), []))
            if pair_match is not None:
                pairs.append(pair_match)
            report["overlay"] = f"pair_{a + 1}_{b + 1}.jpg"
            report["control"] = f"control_{a + 1}_{b + 1}.jpg"
            report["warp"] = f"warp_{a + 1}_{b + 1}.jpg"
            report["control_points"] = _editor_control_payload(
                points, len(normalized_manual.get((a, b), [])))
            # Failed pairs remain selectable. Use the original editor images
            # for these, as there is no verified transformation to illustrate.
            report["has_overlay"] = report["verified"]
            if report["verified"]:
                _save_overlay(images, report, points, out_dir / report["overlay"])
                _save_control_points(images, report, points, out_dir / report["control"])
                _save_control_point_views(images, report, points, out_dir)
                _save_warp_preview(images, report, homography, out_dir / report["warp"])
            reports.append(report)
        _raise_if_cancelled(cancel)
        phase_times["match+report"] = time.time() - phase_started
        verified = sum(1 for r in reports if r["verified"])
        best = max((r["inliers"] for r in reports), default=0)
        pair_label = "pair" if len(reports) == 1 else "pairs"
        message = f"Inspected {len(images)} images and {len(reports)} {pair_label}; {verified} verified."
        initial_panorama = None
        initial_panorama_overlay = None
        initial_layout = None
        initial_message = " Initial panorama unavailable until the overlap graph has enough connected pairs."
        initial_coverage_warnings: List[int] = []
        initial_coverage_pixels: Dict[str, int] = {}
        # Alignment solves the cameras. Defer warping, seams and blending
        # until the photographer requests a stitch.
        build_panorama = bool(settings.get("build_panorama_on_align", False))
        initial_result = None
        if build_panorama:
            _set_progress(state, lock, 57,
                          message + " Building the initial alignment panorama…",
                          "Building initial panorama")
        try:
            if not build_panorama:
                # Solve the cameras without rendering anything: warp, seam and
                # blend are the expensive stages and Preview does them on
                # request. Store the features and camera layout for later
                # control-point adjustments.
                solve_started = time.time()
                solver_cfg = copy.copy(cfg)
                solver_cfg.min_inliers = min(cfg.min_inliers, 6)
                solver_cfg.min_confidence = 0.0
                initial_result = PanoStitcher(solver_cfg).stitch(
                    images, normalized_manual, optimize=True, render=False,
                    features=features, mask_images=mask_arrays)
                _save_alignment_cache(initial_result, out_dir / "alignment_cache.pkl")
                _save_layout_artifact(initial_result, out_dir / "global_layout.json")
                initial_layout = "global_layout.json"
                phase_times["solve"] = time.time() - solve_started
                raise _AlignmentOnly()
            initial_cfg = copy.copy(cfg)
            initial_cfg.min_inliers = min(cfg.min_inliers, 6)
            initial_cfg.min_confidence = 0.0
            # The initial panorama is the user's first visual result, so it
            # must use the same constrained camera optimization as Preview.
            # Otherwise the UI would show the known-layout starting poses and
            # hide the better alignment already available to the optimizer.
            # Cap the optional on-align render; a later stitch uses the
            # output resolution selected by the photographer.
            initial_cfg.compose_megapix = 0.9
            initial_cfg.ba_max_iters = max(initial_cfg.ba_max_iters, 12)
            def initial_progress(percent: int, detail: str) -> None:
                _raise_if_cancelled(cancel)
                _set_progress(
                    state, lock, 57 + int(42 * percent / 100),
                    detail, "Building initial panorama")

            initial_result = PanoStitcher(initial_cfg).stitch(
                images, normalized_manual, optimize=True,
                require_all_images=True,
                progress=initial_progress,
                mask_images=mask_arrays,
                features=features)
            _raise_if_cancelled(cancel)
            _save_alignment_cache(initial_result, out_dir / "alignment_cache.pkl")
            _save_layout_artifact(initial_result, out_dir / "global_layout.json")
            initial_layout = "global_layout.json"
            initial_coverage_warnings = list(initial_result.coverage_warnings)
            initial_coverage_pixels = {
                str(index + 1): int(count)
                for index, count in initial_result.coverage_pixels.items()
            }
            initial_panorama = "initial_panorama.jpg"
            initial_panorama_overlay = "initial_panorama_editor.jpg"
            with staged_files(out_dir) as stage:
                if not imwrite(stage / initial_panorama, initial_result.panorama,
                               [cv2.IMWRITE_JPEG_QUALITY, 100]):
                    raise ValueError("Could not write the initial panorama.")
                _save_panorama_editor_overlay(
                    initial_result.panorama, initial_result.label_map,
                    stage / initial_panorama_overlay)
                _raise_if_cancelled(cancel)
            initial_message = " Initial panorama ready for inspection."
            initial_message += _coverage_message(initial_result.coverage_pixels)
            if initial_coverage_warnings:
                labels = ", ".join(str(index + 1)
                                    for index in initial_coverage_warnings)
                initial_message += (
                    f" Images {labels} have limited seam coverage in this"
                    " diagnostic view; Stitch Image will show the full result."
                )
        except _AlignmentOnly:
            initial_message = " Cameras solved."
        except _OperationCancelled:
            raise
        except Exception as exc:
            initial_panorama = initial_panorama_overlay = None
            initial_message = f" Initial panorama unavailable: {exc}"
        if initial_result is not None:
            # The solved graph is authoritative even when the user deferred
            # rendering. Rectilinear pair reports contain no PairMatch object.
            kept_images = [int(index) for index in initial_result.topology.kept]
            rejected_images = [int(index) for index in initial_result.topology.rejected]
        else:
            # No solve was available. Show what the diagnostic pairs support.
            try:
                graph = build_topology(len(features), pairs)
                kept_images = [int(index) for index in graph.kept]
                rejected_images = [int(index) for index in graph.rejected]
            except Exception:
                kept_images = []
                rejected_images = list(range(len(images)))
        _raise_if_cancelled(cancel)
        edits = {"pending_patches": pending}
        if initial_panorama:
            _apply_pending_patches(out_dir, initial_panorama, edits, lock)
        completed_panorama = None
        completed_size = None
        if initial_panorama and initial_result is not None:
            shutil.copy2(out_dir / initial_panorama, out_dir / "completed_panorama.jpg")
            completed_panorama = "completed_panorama.jpg"
            completed_size = [initial_result.panorama.shape[1], initial_result.panorama.shape[0]]
        with lock:
            state.clear()
            state.update(edits)
            state.update(status="aligned", progress=100,
                         operation="Alignment complete",
                         message=(message + initial_message
                                  + _format_duration_message(time.time() - started_at)
                                  + _capture_role_message(_capture_roles(settings, len(images)))),
                         elapsed_seconds=round(time.time() - started_at, 1),
                         timings=_record_timing(
                             started_at, settings, len(images), verified,
                             dict(initial_result.timer.durations,
                                  **phase_times)
                             if (initial_panorama and initial_result)
                             else phase_times),
                         images=len(images),
                         masked_images=_masked_image_indices(),
                         verified=verified, best_inliers=best, pairs=reports,
                         panorama=initial_panorama,
                         panorama_overlay=initial_panorama_overlay,
                         completed_panorama=completed_panorama,
                         completed_panorama_size=completed_size,
                         completed_full_resolution=False if completed_panorama else None,
                         panorama_stage="initial" if initial_panorama else None,
                         preview_generation=1 if initial_panorama else 0,
                         render_cache=(initial_result.render_cache
                                       if (initial_panorama and initial_result) else None),
                         layout=initial_layout,
                         kept_images=kept_images,
                         rejected_images=rejected_images,
                         quality_ok=False,
                         coverage_warnings=initial_coverage_warnings,
                         coverage_pixels=initial_coverage_pixels,
                         can_preview=bool(initial_layout or verified), artifact_dir=str(out_dir),
                         source_images=source_images,
                         manual_points=manual_points,
                         run_spec={"image_dir": image_dir,
                                   "settings": settings,
                                   "manual_points": manual_points,
                                   "excluded_images": excluded_images,
                                   "image_order": [path.name for path in files]},
                         project=(dict(project) if isinstance(project, dict)
                                  else _project_from_spec(
                                      {"image_dir": image_dir,
                                       "settings": settings,
                                       "manual_points": manual_points,
                                       "excluded_images": excluded_images,
                                       "image_order": [path.name for path in files]},
                                      manual_points)),
                         capture_roles=_capture_roles(settings, len(images)),
                         lens={"model": cfg.lens_model,
                               "field_of_view_deg": cfg.fisheye_horizontal_fov_deg,
                               "projection_factor": cfg.fisheye_factor})
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Alignment cancelled",
                         message="Alignment cancelled.")
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Alignment failed",
                         message=f"Could not align images: {exc}")
    finally:
        if state.get("status") in ("cancelled", "error"):
            _mask_folder["key"] = previous_key
            if previous_order:
                arrange_masks(_mask_dir(), previous_order)


def _preview_job(state: Dict[str, Any], lock: threading.Lock,
                 updated_manual_points: Dict[str, Any] | None = None,
                 cancel: threading.Event | None = None,
                 live: bool = False,
                 live_mode: str = "render") -> None:
    started_at = time.time()
    try:
        with lock:
            spec = dict(state.get("run_spec") or {})
            artifact_dir = state.get("artifact_dir")
        if not spec or not artifact_dir:
            raise ValueError("Align images before creating a panorama preview")
        image_dir = str(spec["image_dir"])
        settings = dict(spec.get("settings") or {})
        manual_points = (dict(updated_manual_points)
                         if updated_manual_points is not None
                         else dict(spec.get("manual_points") or {}))
        excluded_images = list(spec.get("excluded_images") or [])
        image_order = list(spec.get("image_order") or [])
        out_dir = Path(artifact_dir)
        spec["manual_points"] = manual_points
        with lock:
            render_cache = state.get("render_cache") if live else None
            state.update(run_spec=spec, manual_points=manual_points)
        appearance_only = (live
                           and live_mode in ("appearance", "appearance_fast")
                           and bool(render_cache))
        if live and render_cache:
            _set_progress(state, lock, 8,
                          ("Applying live colour settings…"
                           if appearance_only else
                           "Reusing the solved camera layout for the live map…"),
                          "Updating Panorama Stitch Map")
            images = None
        else:
            _set_progress(state, lock, 2,
                          "Loading the selected images for panorama preview…",
                          "Building panorama preview")
            _, images = _load_images_with_progress(
                image_dir, state, lock, set(excluded_images), image_order,
                progress_start=2, progress_end=10, cancel=cancel)
        cfg = _build_config(settings, out_dir)
        _apply_threads(getattr(cfg, "cpu_threads", 0))
        if live and live_mode == "appearance_fast":
            # One band is a provisional colour preview while the slider
            # moves; the release event asks for the exact blend.
            cfg.blend_bands = 1
        # Preview by default, because it is for inspection.  When the output
        # size is set to full, compose at native resolution instead: the file
        # Save writes is this render, so the setting is what decides whether an
        # export is 6 MP or 112 MP.
        if settings.get("output_full") and not live:
            # Native scale is rendered in horizontal bands.  Only one strip of
            # warps is live at a time, so the 112 MP result fits this machine
            # instead of needing the 16 GB all-in-memory compose.
            # Live slider edits never take this path: a slider move must be a
            # preview-scale appearance render, not a ten-minute export.
            cfg.full_resolution = True
            cfg.compose_megapix = 1.0
            _set_progress(state, lock, 12,
                          "Rendering at full resolution in bands to limit memory use…",
                          "Stitching at full resolution")
        else:
            cfg.compose_megapix = 1.0
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 12,
                      ("Applying live colour settings…"
                       if appearance_only else
                       "Redrawing seams, blending, and colour settings…"
                       if live else
                       "Running optimizer and building panorama preview…"),
                      "Updating Panorama Stitch Map" if live
                      else "Building panorama preview")
        def preview_progress(percent: int, detail: str) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(
                state, lock, 12 + int(84 * percent / 100),
                detail, "Updating Panorama Stitch Map" if live
                else "Building panorama preview")

        stitcher = PanoStitcher(cfg)
        if live and render_cache:
            result = stitcher.render_from_cache(
                render_cache, require_all_images=True,
                progress=preview_progress,
                appearance_only=appearance_only,
                keep_base=(live and live_mode == "appearance_fast"),
                cancel_check=lambda: _raise_if_cancelled(cancel))
        else:
            result = stitcher.stitch(
                images, normalized_manual, require_all_images=True,
                progress=preview_progress,
                mask_images=load_mask_files(_mask_dir()),
                cancel_check=lambda: _raise_if_cancelled(cancel))
        _raise_if_cancelled(cancel)
        panorama = "panorama.jpg"
        _set_progress(state, lock, 98, "Writing the preview image…",
                      "Building panorama preview")
        panorama_overlay = "panorama_editor.jpg"
        # A cancelled or failed re-render must leave the previous photo,
        # unpatched base, and ownership map in sync.
        with staged_files(out_dir) as stage:
            if not imwrite(stage / panorama, result.panorama, [cv2.IMWRITE_JPEG_QUALITY, 100]):
                raise ValueError("Could not write panorama preview")
            _save_panorama_editor_overlay(
                result.panorama, result.label_map, stage / panorama_overlay)
            entries = stage_render_edits(stage, out_dir, panorama, state)
            _raise_if_cancelled(cancel)
        report = result.ba_report
        quality_ok, residual_limit = alignment_quality(report, result.cameras)
        coverage_warnings = list(result.coverage_warnings)
        warning_parts = []
        if not quality_ok:
            warning_parts.append(
                f"Alignment warning: RMS {report.rms_after:.2f}px is above "
                f"the {residual_limit:.2f}px save target."
            )
        if coverage_warnings:
            labels = ", ".join(str(index + 1) for index in coverage_warnings)
            subject = f"Frame {labels} has" if len(coverage_warnings) == 1 else f"Frames {labels} have"
            warning_parts.append(f"{subject} limited seam coverage. Check the stitch map.")
        height, width = result.panorama.shape[:2]
        provisional = live and live_mode == "appearance_fast"
        completed_name = None
        completed_size = None
        completed_full = None
        if not provisional:
            shutil.copy2(out_dir / panorama, out_dir / "completed_panorama.jpg")
            completed_name = "completed_panorama.jpg"
            completed_size = [width, height]
            completed_full = cfg.full_resolution
        size_note = f" Rendered at {width} × {height}."
        resolution = "Full resolution" if cfg.full_resolution else "Preview"
        message = (f"{resolution} complete. Optimizer RMS: "
                   f"{report.rms_before:.2f}px → {report.rms_after:.2f}px."
                   + size_note
                   + _coverage_message(result.coverage_pixels)
                   + (" " + " ".join(warning_parts) if warning_parts else ""))
        with lock:
            # A full-resolution export has no preview cache of its own.  Keep
            # the previous preview cache so the next slider move is a fast
            # appearance render instead of a fresh solve.
            finished_cache = result.render_cache
            if (settings.get("output_full") and not live
                    and finished_cache is None):
                finished_cache = state.get("render_cache")
            state.update(status="done", progress=100,
                         operation="Preview complete", message=message,
                         panorama=panorama, panorama_overlay=panorama_overlay,
                         panorama_size=[width, height], full_resolution=cfg.full_resolution,
                         completed_panorama=(completed_name or state.get("completed_panorama")),
                         completed_panorama_size=(completed_size or state.get("completed_panorama_size")),
                         completed_full_resolution=(completed_full if completed_name else state.get("completed_full_resolution")),
                         provisional=provisional,
                         patch_list=entries, pending_patches=[],
                         panorama_stage="optimized", can_preview=True,
                         preview_generation=int(
                             state.get("preview_generation") or 0) + 1,
                         stitch_seconds=(state.get("stitch_seconds") if live
                                         else round(time.time() - started_at, 1)),
                         timings=(state.get("timings") if live else _record_timing(
                              started_at, settings, len(images),
                              int(state.get("verified") or 0),
                              dict(result.timer.durations or {}), operation=resolution)),
                         quality_ok=quality_ok and not coverage_warnings,
                         alignment_warning=(" ".join(warning_parts) or None),
                         coverage_warnings=coverage_warnings,
                         coverage_pixels={str(index + 1): int(count) for index, count in result.coverage_pixels.items()},
                         recovery_pending=False,
                         render_cache=finished_cache,
                         run_spec=spec,
                         manual_points=manual_points,
                         project=_project_from_spec(spec, manual_points),
                         optimizer={"rms_before": report.rms_before,
                                    "rms_after": report.rms_after,
                                    "iterations": report.iterations,
                                    "converged": report.converged})
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        with lock:
            if live and state.get("panorama"):
                state.update(panorama_stage="stale", render_cache=None,
                             project=_project_from_spec(spec, manual_points))
            state.update(status="cancelled", progress=100,
                         operation="Preview cancelled",
                         message=("Colour update cancelled. Stitch again to apply your settings." if live
                                  else "Stitch cancelled. Any previous panorama is unchanged."))
        _write_recovery(state, lock)
    except Exception as exc:
        with lock:
            if live and state.get("panorama"):
                state.update(panorama_stage="stale", render_cache=None,
                             project=_project_from_spec(state["run_spec"]))
            state.update(status="error", progress=100,
                         operation="Stitch failed", message=f"Could not stitch the panorama: {exc}")
        _write_recovery(state, lock)


def _optimize_job(state: Dict[str, Any], lock: threading.Lock,
                  updated_manual_points: Dict[str, Any] | None = None,
                  selected_pair: Tuple[int, int] | None = None,
                  cancel: threading.Event | None = None) -> None:
    """Save manual correspondences and optimize the selected pair only.

    Unlike the panorama preview job, this never warps, blends, or writes a
    panorama.  The existing panorama remains available for inspection while
    the selected pair's recalibrated layout and point data are stored in the
    current project state.
    """
    try:
        with lock:
            spec = dict(state.get("run_spec") or {})
            artifact_dir = state.get("artifact_dir")
            previous_reports = list(state.get("pairs") or [])
        if not spec or not artifact_dir:
            raise ValueError("Align images before optimizing control points")
        image_dir = str(spec["image_dir"])
        settings = dict(spec.get("settings") or {})
        manual_points = (dict(updated_manual_points)
                         if updated_manual_points is not None
                         else dict(spec.get("manual_points") or {}))
        excluded_images = list(spec.get("excluded_images") or [])
        image_order = list(spec.get("image_order") or [])
        if selected_pair is None:
            raise ValueError("Choose the two images to optimize in the control-points editor.")
        selected_pair = tuple(sorted((int(selected_pair[0]), int(selected_pair[1]))))
        out_dir = Path(artifact_dir)
        spec["manual_points"] = manual_points
        normalized_manual = _normalize_manual_points(manual_points)
        pair_manual = normalized_manual.get(selected_pair, [])
        _set_progress(state, lock, 2,
                      "Loading the two selected images for control-point optimization…",
                      "Optimizing control points")
        with lock:
            state.update(run_spec=spec, manual_points=manual_points)
        _, images = _load_selected_pair_with_progress(
            image_dir, state, lock, selected_pair, set(excluded_images), image_order,
            progress_start=2, progress_end=10, cancel=cancel)
        cfg = _build_config(settings, out_dir)

        def optimize_progress(percent: int, detail: str) -> None:
            _raise_if_cancelled(cancel)
            _set_progress(state, lock, 10 + int(0.88 * percent),
                          detail, "Optimizing control points")

        result = PanoStitcher(cfg).stitch(
            images, {(0, 1): pair_manual}, optimize=True, render=False,
            progress=optimize_progress)
        _raise_if_cancelled(cancel)
        reports = _reports_from_selected_pair(
            previous_reports, result, selected_pair, normalized_manual)
        layout_name = f"pair_layout_{selected_pair[0] + 1}_{selected_pair[1] + 1}.json"
        _save_layout_artifact(result, out_dir / layout_name,
                              image_indices=list(selected_pair))
        report = result.ba_report
        verified = sum(1 for item in reports if item["verified"])
        best = max((item["inliers"] for item in reports), default=0)
        message = (f"Saved {len(pair_manual)} manual control point(s) and optimized only images {selected_pair[0] + 1} and {selected_pair[1] + 1}. "
                   f"Optimizer RMS: {report.rms_before:.2f}px → {report.rms_after:.2f}px. "
                    "Stitch again to apply the new alignment.")
        with lock:
            state.update(status="optimized", progress=100,
                         operation="Control points optimized", message=message,
                         images=state.get("images", len(images)), verified=verified,
                          best_inliers=best, pairs=reports,
                          can_preview=True, run_spec=spec,
                          panorama_stage="stale", render_cache=None,
                         manual_points=manual_points,
                         project=_project_from_spec(spec, manual_points),
                         layout=layout_name,
                         quality_ok=False,
                         alignment_warning=("The selected-pair alignment was "
                                            "updated; rebuild Preview before saving."),
                         optimizer={"rms_before": report.rms_before,
                                    "rms_after": report.rms_after,
                                    "iterations": report.iterations,
                                    "converged": report.converged})
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Optimization cancelled",
                          message="Control-point optimization cancelled. The previous panorama and saved points remain available.")
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Optimization failed",
                          message=f"Could not optimize control points: {exc}")
        _write_recovery(state, lock)


def _merge_job(state: Dict[str, Any], lock: threading.Lock,
               updated_manual_points: Dict[str, Any] | None = None,
               cancel: threading.Event | None = None) -> None:
    """Apply all edited control points to one global panorama layout.

    This deliberately stops before warping and blending.  The separate Preview
    action renders the newly aligned panorama after the user has confirmed the
    global merge.
    """
    try:
        with lock:
            spec = dict(state.get("run_spec") or {})
            artifact_dir = state.get("artifact_dir")
            previous_reports = list(state.get("pairs") or [])
        if not spec or not artifact_dir:
            raise ValueError("Align images before merging control points")
        image_dir = str(spec["image_dir"])
        settings = dict(spec.get("settings") or {})
        manual_points = (dict(updated_manual_points)
                         if updated_manual_points is not None
                         else dict(spec.get("manual_points") or {}))
        excluded_images = list(spec.get("excluded_images") or [])
        image_order = list(spec.get("image_order") or [])
        out_dir = Path(artifact_dir)
        spec["manual_points"] = manual_points
        normalized_manual = _normalize_manual_points(manual_points)
        _set_progress(state, lock, 2,
                      "Loading the saved alignment for global realignment…",
                      "Merging images")
        with lock:
            state.update(run_spec=spec, manual_points=manual_points,
                         recovery_pending=True)
        cfg = _build_config(settings, out_dir)
        cache = _load_alignment_cache(out_dir / "alignment_cache.pkl")
        if cache is not None:
            _set_progress(state, lock, 20,
                          "Reusing the saved feature and match data; full-resolution images are not reloaded.",
                          "Merging images")
            result = _merge_cached_alignment(cache, normalized_manual, cfg)
            image_count = len(result.features)
        else:
            # Compatibility fallback for sessions created before the local
            # alignment cache existed.
            _set_progress(state, lock, 8,
                          "Saved alignment unavailable; loading images once to rebuild it…",
                          "Merging images")
            files, images = _load_images_with_progress(
                image_dir, state, lock, set(excluded_images), image_order,
                progress_start=8, progress_end=16, cancel=cancel)

            def merge_progress(percent: int, detail: str) -> None:
                _raise_if_cancelled(cancel)
                _set_progress(state, lock, 16 + int(0.82 * percent),
                              detail, "Merging images")

            result = PanoStitcher(cfg).stitch(
                images, normalized_manual, optimize=True, render=False,
                require_all_images=True,
                progress=merge_progress)
            image_count = len(images)
        _raise_if_cancelled(cancel)
        layout_name = "global_layout.json"
        _save_layout_artifact(result, out_dir / layout_name)
        reports = _reports_from_global_result(
            previous_reports, result, normalized_manual)
        report = result.ba_report
        quality_ok, residual_limit = alignment_quality(report, result.cameras)
        verified = sum(1 for item in reports if item["verified"])
        best = max((item["inliers"] for item in reports), default=0)
        rejected = ", ".join(str(index + 1) for index in result.topology.rejected)
        coverage = (f" Images kept in the global panorama: "
                    f"{len(result.topology.kept)}/{image_count}.")
        if rejected:
            coverage += f" Images rejected from the panorama: {rejected}."
        message = (f"Alignment refined. RMS: {report.rms_before:.2f}px → "
                   f"{report.rms_after:.2f}px." + coverage +
                   " Stitch again to apply these control points.")
        if not quality_ok:
            message += (f" Alignment warning: RMS {report.rms_after:.2f}px is "
                         f"above the {residual_limit:.2f}px save target.")
        with lock:
            state.update(status="merged", progress=100,
                         operation="Images merged and realigned",
                         message=message + _capture_role_message(_capture_roles(settings, image_count)), images=image_count,
                         verified=verified, best_inliers=best,
                         pairs=reports, can_preview=True,
                         run_spec=spec, manual_points=manual_points,
                         project=_project_from_spec(spec, manual_points),
                         layout=layout_name,
                         kept_images=[int(index) for index in result.topology.kept],
                         rejected_images=[int(index) for index in result.topology.rejected],
                         panorama_stage="stale",
                         render_cache=None,
                         quality_ok=False,
                         recovery_pending=False,
                         alignment_warning=(None if quality_ok else
                                            f"RMS {report.rms_after:.2f}px is above "
                                            f"the {residual_limit:.2f}px save target."),
                         optimizer={"rms_before": report.rms_before,
                                    "rms_after": report.rms_after,
                                    "iterations": report.iterations,
                                    "converged": report.converged})
        _write_recovery(state, lock)
        _prune_sessions()
    except _OperationCancelled:
        with lock:
            state.update(status="cancelled", progress=100,
                         operation="Merge cancelled",
                         message="Refinement cancelled. The previous panorama remains available.")
    except Exception as exc:
        with lock:
            state.update(status="error", progress=100,
                         operation="Merge failed",
                         message=f"Could not refine the alignment: {exc}")
        _write_recovery(state, lock)
