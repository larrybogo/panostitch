from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StitchConfig:
    detector: str = "sift"
    max_features: int = 3000
    work_megapix: float = 1.0

    # Lens metadata supplied by the project setup UI.  The current camera
    # optimizer still uses its pinhole model; keeping these values in the
    # shared config makes the calibration choice explicit for that next step.
    lens_model: str = "rectilinear"
    lens_focal_mm: float | None = None
    crop_factor: float = 1.0
    sensor_width_mm: float = 36.0
    # Initial profile from the user's PTGui lens database result for the
    # Rokinon/Samyang 7.5 mm circular fisheye on the Sony APS-C body.
    # This is the empirically working profile for the current six-image ring.
    fisheye_horizontal_fov_deg: float = 91.5
    fisheye_factor: float = -0.5
    lens_shift_long_pct: float = 0.0
    lens_shift_short_pct: float = 0.0
    fisheye_ransac_threshold_deg: float = 2.5

    ratio: float = 0.75
    mutual_check: bool = True
    ransac_thresh_px: float = 3.0
    min_inliers: int = 30
    # RANSAC inlier count is the meaningful confidence signal for the
    # calibrated fisheye rotation model; the old planar confidence formula
    # is not a useful gate for wide-angle overlaps.
    min_confidence: float = 0.0
    manual_min_inliers: int = 6

    ba_max_iters: int = 60
    ba_huber_delta_px: float = 2.0
    ba_ftol: float = 1e-9
    ba_xtol: float = 1e-9
    shared_focal: bool = False
    max_matches_per_edge: int = 200

    surface: str = "spherical"
    wave_correct: bool = True
    compose_megapix: float = -1.0
    seam_megapix: float = 0.1
    blend_bands: int = 5
    gain_sigma_n: float = 10.0
    gain_sigma_g: float = 0.1

    save_diagnostics: bool = True
    diag_dir: str = "diagnostics"

    seed: int = 0

    def validate(self) -> "StitchConfig":
        assert self.detector in ("sift", "orb", "akaze"), self.detector
        assert self.surface in ("spherical", "cylindrical"), self.surface
        assert self.lens_model in (
            "rectilinear", "full_frame_fisheye", "circular_fisheye"
        ), self.lens_model
        assert self.lens_focal_mm is None or self.lens_focal_mm > 0.0
        assert self.crop_factor > 0.0
        assert self.sensor_width_mm > 0.0
        assert 30.0 < self.fisheye_horizontal_fov_deg < 220.0
        assert -1.0 <= self.fisheye_factor <= 1.0
        assert self.fisheye_ransac_threshold_deg > 0.0
        assert 0.0 < self.ratio < 1.0
        assert self.blend_bands >= 1
        assert self.manual_min_inliers >= 4
        return self
