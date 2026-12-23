"""Convert UI options into the existing solver configuration."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from ..config import StitchConfig


def _number(settings: Dict[str, Any], name: str, default: float) -> float:
    try:
        value = float(settings.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _flag(settings: Dict[str, Any], name: str, default: bool) -> bool:
    value = settings.get(name, default)
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _resolve_threads(value: Any) -> int:
    """Threads for OpenCV, from the setting: 0 means every available core."""
    import os as _os
    try:
        requested = int(value)
    except (TypeError, ValueError):
        requested = 0
    available = _os.cpu_count() or 1
    if requested <= 0:
        return max(1, available)
    return max(1, min(requested, available))


def _apply_threads(value: Any) -> int:
    count = _resolve_threads(value)
    cv2.setNumThreads(count)
    return count


def _available_memory_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _safe_compose_megapix(image_count: int, wanted: float) -> tuple[float, str]:
    """Largest composition scale that fits in the memory this machine has.

    Measured rather than guessed: a full-resolution attempt at 112 MP on an
    8 GB machine reached 7.4 GB of RAM and 8.8 GB of swap before it stopped
    making progress, which implies about 145 bytes of working set per panorama
    pixel -- warped frames, blend pyramids and the result all live at once.
    Stitching should never put a machine into swap, so the scale is reduced to
    fit and the caller is told what happened and why.
    """
    if wanted <= 0:
        return wanted, ""
    available = _available_memory_bytes()
    if not available:
        return wanted, ""
    # Measured, not guessed: a 29.8 MP stitch peaked at 6.78 GB of resident
    # memory, which is about 244 bytes per panorama pixel once the interpreter,
    # the loaded frames and the features are counted.  The earlier figures of 6
    # and then 145 bytes were both optimistic, and an optimistic guard is how a
    # machine ends up in swap instead of finishing a stitch.
    # Measured again after the blend was banded: a 30.4 MP stitch peaked at
    # 4287 MB, against 6938 MB for the same size before.  That is 141 bytes per
    # panorama pixel; 160 is used here to keep a margin, since the figure came
    # from one machine and one capture.
    bytes_per_panorama_pixel = 160.0
    fill = 0.55                      # panorama area per frame, times frames
    budget = available * 0.85
    limit_mp = budget / (bytes_per_panorama_pixel * fill * max(1, image_count)
                         * 1e6)
    if wanted <= limit_mp:
        return wanted, ""
    capped = max(0.6, round(limit_mp, 1))
    panorama_mp = capped * fill * max(1, image_count)
    needed = (wanted * 1e6 * fill * image_count
              * bytes_per_panorama_pixel / 1e9)
    return capped, (f"This machine has {available / 1e9:.1f} GB free. Full "
                    f"resolution would need about {needed:.0f} GB of working "
                    f"memory and would push the machine into swap, so the "
                    f"stitch is running at {panorama_mp:.0f} MP instead.")


def _exposure_overrides(value: Any) -> Dict[int, float]:
    """Per-source EV offsets, keyed by integer source index."""
    if not isinstance(value, dict):
        return {}
    result: Dict[int, float] = {}
    for key, raw in value.items():
        try:
            index = int(key)
            ev = float(raw)
        except (TypeError, ValueError):
            continue
        if 0 <= index < 100:
            result[index] = max(-5.0, min(5.0, ev))
    return result


def _build_config(settings: Dict[str, Any], out_dir: Path) -> StitchConfig:
    return StitchConfig(
        cpu_threads=_resolve_threads(settings.get("cpu_threads", 0)),
        # Keep feature detection bounded, but give the difficult sofa/planter
        # and roof overlaps enough reliable points for a dense
        # control-point solve. Composition remains at the selected preview or
        # full output resolution below.
        max_features=6000,
        work_megapix=float(settings.get("work_megapix") or 1.5),
        # The known six-around layout now solves per-image yaw plus small
        # bounded pitch/roll corrections.  Give that constrained solve enough
        # iterations to settle before rendering the baseline preview.
        ba_max_iters=12,
        compose_megapix=-1.0,
        full_scale_factor=float(settings.get("full_scale_factor") or 1.0),
        # Seam routing needs enough spatial detail to bend around
        # furniture, roof beams, pots, and tile edges instead of producing
        # broad geometry-only cuts.  The direct six-image comparison showed
        # that 0.20 MP changes ownership paths substantially while preserving
        # the solved camera geometry and RMS.
        seam_megapix=0.60,
        exposure_compensation=_flag(settings, "exposure_compensation", True),
        image_exposure_ev=_exposure_overrides(settings.get("image_exposure_ev")),
        find_optimum_seams=_flag(settings, "find_optimum_seams", True),
        blend_bands=max(1, min(int(_number(settings, "blend_bands", 4)), 10)),
        tone_mapping=_flag(settings, "tone_mapping", True),
        tone_brightness=_number(settings, "tone_brightness", 0.20),
        tone_shadow_boost=max(0.0, _number(settings, "tone_shadow_boost", 0.18)),
        tone_highlight_reduce=max(0.0, _number(settings, "tone_highlight_reduce", 0.12)),
        tone_compression=max(0.0, _number(settings, "tone_compression", 0.15)),
        post_exposure_ev=_number(settings, "post_exposure_ev", 0.0),
        post_saturation=max(0.0, _number(settings, "post_saturation", 1.0)),
        white_balance=_flag(settings, "white_balance", False),
        post_process=_flag(settings, "post_process", True),
        save_diagnostics=False,
        lens_model=str(settings.get("lens_model", "circular_fisheye")),
        fisheye_optimize_distortion=_flag(
            settings, "fisheye_optimize_distortion", False),
        fisheye_optimize_focal=_flag(
            settings, "fisheye_optimize_focal", False),
        capture_layout=str(settings.get("capture_layout", "ring6_zenith_nadir")),
        surface=str(settings.get("surface", "spherical")),
        ratio=min(max(_number(settings, "ratio", 0.75), 0.5), 0.99),
        ransac_thresh_px=max(_number(settings, "ransac_thresh_px", 3.0), 0.5),
        min_inliers=max(int(_number(settings, "min_inliers", 30)), 4),
        diag_dir=str(out_dir / "diag"),
    ).validate()


def _capture_roles(settings: Dict[str, Any], count: int) -> List[str]:
    """Describe the intentional capture geometry in source-image order."""
    layout = str(settings.get("capture_layout", "ring6_zenith_nadir"))
    if layout == "ring6_zenith_patch":
        return (["ring"] * 6 + ["zenith", "patch"]
                if count == 8 else ["unspecified"] * count)
    if layout != "ring6_zenith_nadir":
        return ["unspecified"] * count
    if count == 6:
        return ["ring"] * 6
    if count == 8:
        return ["ring"] * 6 + ["zenith", "nadir"]
    if count == 9:
        return ["ring"] * 6 + ["zenith", "nadir", "nadir"]
    if count == 10:
        return ["ring"] * 6 + ["zenith", "nadir", "nadir", "patch"]
    return ["unspecified"] * count


def _capture_role_message(roles: List[str]) -> str:
    if roles == ["ring"] * 6:
        return " Capture roles: images 1–6 form the level 360° ring."
    if roles == ["ring"] * 6 + ["zenith", "patch"]:
        return (" Capture roles: images 1–6 ring, image 7 Zenith, "
                "image 8 the floor patch.")
    if roles == ["ring"] * 6 + ["zenith", "nadir"]:
        return " Capture roles: images 1–6 ring, image 7 Zenith, image 8 Nadir."
    if roles == ["ring"] * 6 + ["zenith", "nadir", "nadir"]:
        return (" Capture roles: images 1–6 ring, image 7 Zenith, "
                "images 8–9 the nadir pair.")
    if roles == ["ring"] * 6 + ["zenith", "nadir", "nadir", "patch"]:
        return (" Capture roles: images 1–6 ring, image 7 Zenith, images 8–9 "
                "the nadir pair, image 10 the floor patch.")
    return " Capture roles are unspecified for this image count/layout."


def _coverage_message(coverage_pixels: Dict[int, int]) -> str:
    if not coverage_pixels:
        return " Source pixel ownership is not available for this stage."
    ordered = sorted((int(index), int(count)) for index, count in coverage_pixels.items())
    detail = ", ".join(f"image {index + 1}: {count:,} px" for index, count in ordered)
    return " Source pixel ownership: " + detail + "."


def _normalize_manual_points(manual_points: Dict[str, Any]
                             ) -> Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]:
    normalized: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = {}
    for key, values in (manual_points or {}).items():
        try:
            a, b = (int(v) for v in str(key).split("-", 1))
        except (TypeError, ValueError):
            continue
        clean: List[Tuple[float, float, float, float]] = []
        for value in values or []:
            try:
                point = tuple(float(v) for v in value)
            except (TypeError, ValueError):
                continue
            if len(point) == 4:
                clean.append(point)
        if clean:
            normalized[(a, b)] = clean
    return normalized
