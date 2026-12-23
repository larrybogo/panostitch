from __future__ import annotations

from dataclasses import dataclass, field

from typing import Dict


@dataclass
class StitchConfig:
    detector: str = "sift"
    max_features: int = 6000
    # 0 = use every core the machine has.  Kept as a setting because the right
    # answer depends on the computer: a two-core laptop should give everything
    # to the stitch, while an eight-core desktop may want to leave a core free
    # so the desktop stays responsive during a long render.
    cpu_threads: int = 0
    work_megapix: float = 2.0

    # Lens metadata supplied by the project setup UI.  The current camera
    # optimizer still uses its pinhole model; keeping these values in the
    # shared config makes the calibration choice explicit for that next step.
    lens_model: str = "rectilinear"
    # Measured calibration for the user's portrait circular-fisheye setup.
    # The circular crop is the shorter image side; using the whole portrait
    # rectangle here incorrectly filled most of the zenith and nadir.
    fisheye_horizontal_fov_deg: float = 131.36
    fisheye_factor: float = -0.5
    fisheye_a: float = 0.03
    fisheye_b: float = 0.082
    fisheye_c: float = -0.018
    # Calibration crop for this lens: the circular lens image has a 5164 px
    # diameter in a 6000 px-tall source frame.  This is not user cropping.
    fisheye_crop_diameter_px: float = 5164.0
    fisheye_crop_reference_height_px: float = 6000.0
    # Values remain in the calibration file's optical sign convention; fisheye.lens_center
    # converts them to image-pixel coordinates.
    #
    # These two are the principal-point calibration.  They were re-fitted by
    # tools/lens_sweep.py against the six-image house-terrace ring: five of the
    # six overlaps independently preferred the same centre, and the correction
    # took the pairwise median residual from ~7 px to ~2 px at 6000x3376.
    # The previous 0.82 / 0.49 values (taken straight from the lens report)
    # left the rays cast from an origin roughly 45 px left and 10 px low.
    # TODO: expose these as optimised parameters in the bundle adjustment
    # instead of a per-lens constant.
    lens_shift_long_pct: float = 1.07
    lens_shift_short_pct: float = -0.84
    fisheye_ransac_threshold_deg: float = 2.5

    # Capture geometry.  The GUI sets this explicitly, while ``auto`` keeps
    # the library safe for generic non-panoramic callers.  The ring layout is
    # deliberately a first-class solver mode rather than a UI-only label.
    capture_layout: str = "auto"
    ring_step_deg: float = 60.0
    # Small, repeatable departures from the nominal 60-degree detents seen
    # in the user's optimized ring: 0, 60.3, 120.1, 179.9, 240.2,
    # 300 degrees.  These are priors, not hard camera movements.
    ring_yaw_offsets_deg: tuple[float, ...] = (0.0, 0.3, 0.1, -0.1, 0.2, 0.0)
    # Optimized polar yaw values provide a good phase starting point;
    # the polar stage may still refine them against the ring.
    polar_yaw_deg: tuple[float, float] = (-9.9, 81.1)
    # Automatic polar matches are deliberately disabled by default.  In this
    # capture they can agree on a wrong repeated-wood/foliage phase; the
    # optimized polar poses are safer patch geometry.
    # The zenith/nadir frames are captured at an arbitrary yaw about the
    # vertical axis.  Pinning them to a nominal angle leaves the caps rotated
    # by tens of degrees: on the eight-image sample the polar solve reported a
    # 1989 px residual and the ceiling was silently misregistered.  Letting the
    # yaw solve brings it to 31 px on the same data.
    polar_optimize_yaw: bool = True
    # In the constrained ring solver this is a dimensionless ray residual
    # weight.  It is strong enough to keep a known level panohead from
    # drifting several degrees when a seam contains weak foliage matches.
    layout_yaw_prior_weight: float = 0.25
    # Manual seam corrections may need a small pitch/roll adjustment even when
    # the panohead was level.  Manual points get a little more freedom because
    # they are deliberate user constraints, but the solution is still softly
    # anchored to the level panohead geometry.
    manual_tilt_limit_deg: float = 2.0
    manual_tilt_prior_weight: float = 0.25
    # A per-image optimizer routinely finds small residual pitch/roll
    # offsets on a carefully levelled panohead.  They are usually mounting,
    # lens-centre, and calibration residuals rather than a visibly tilted
    # tripod.  Allow the automatic six-image ring to solve those offsets too,
    # but keep the bounds tighter than the manual-point path.
    auto_tilt_limit_deg: float = 1.5
    auto_tilt_prior_weight: float = 0.40
    fisheye_optimize_focal: bool = False
    # Fit the radial distortion (a,b,c) globally after the pose solve, as
    # The reference does.  The ring lives near the lens centre and is already 1-2 px,
    # but the poles and the hand-held patch use the lens edge where a fixed
    # distortion cannot fit both.
    fisheye_optimize_distortion: bool = False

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
    # Manual correspondences are deliberate geometric constraints.  They are
    # kept separate from automatic texture matches and receive extra weight
    # during the ray-space bundle adjustment.
    # This is deliberately strong but finite: four good manual points should
    # dominate a seam's automatic texture matches, while the robust loss
    # still leaves room for a few pixels of click error.
    manual_observation_weight: float = 32.0
    ba_ftol: float = 1e-9
    ba_xtol: float = 1e-9
    shared_focal: bool = False
    max_matches_per_edge: int = 200

    surface: str = "spherical"
    wave_correct: bool = True
    compose_megapix: float = -1.0
    # Render the panorama in horizontal bands at native scale.  The banded
    # path holds one strip of warps plus the output image, not every warped
    # frame at once, so 112 MP fits on an 8 GB machine.
    full_resolution: bool = False
    # Debug only: render the banded path at a fraction of native scale.
    full_scale_factor: float = 1.0
    # Experimental plane homography for the hand-held patch.  It aligned the
    # control points but broke the patch seam in testing, so it stays off
    # until the model is right.
    patch_correction: bool = False
    seam_megapix: float = 0.1
    # Rendering controls exposed in the GUI.  Exposure fusion here means a
    # single-render dynamic-range adjustment: it can be used on an ordinary
    # stitched panorama and does not require bracketed source files.
    exposure_compensation: bool = True
    # Radial lens-falloff correction, estimated from the overlaps and applied
    # to the source images before warping (vignetting optimisation).
    vignetting_correction: bool = True
    find_optimum_seams: bool = True
    # Keep the seam transition narrow enough to preserve roof beams, tile
    # joints, and furniture edges. Higher values remain available as a live
    # control when a softer transition is preferred.
    blend_bands: int = 4
    tone_mapping: bool = True
    tone_brightness: float = 0.20
    tone_shadow_boost: float = 0.18
    tone_highlight_reduce: float = 0.12
    tone_compression: float = 0.15
    post_exposure_ev: float = 0.0
    post_saturation: float = 1.0
    white_balance: bool = False
    post_process: bool = True
    # Per-source exposure offsets in EV, keyed by source index.  This is the
    # photographer's manual override for a frame whose automatic gain is wrong;
    # zero leaves the automatic solve untouched.
    image_exposure_ev: Dict[int, float] = field(default_factory=dict)
    # A level panohead gives the six ring lenses a common polar boundary.
    # Keep corrected scene poses for alignment, but use the nominal level ring
    # footprint so small pitch/roll corrections do not curve the regular
    # zenith/nadir holes.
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
        assert 30.0 < self.fisheye_horizontal_fov_deg < 220.0
        assert -1.0 <= self.fisheye_factor <= 1.0
        for value in (self.fisheye_a, self.fisheye_b, self.fisheye_c):
            assert abs(value) < 2.0
        assert self.fisheye_crop_diameter_px > 0.0
        assert self.fisheye_crop_reference_height_px > 0.0
        assert self.fisheye_ransac_threshold_deg > 0.0
        assert self.capture_layout in (
            "auto", "custom", "ring6_zenith_nadir", "ring6_zenith_patch"
        ), self.capture_layout
        assert 0.0 < self.ring_step_deg < 180.0
        assert len(self.ring_yaw_offsets_deg) == 6
        assert len(self.polar_yaw_deg) == 2
        assert self.layout_yaw_prior_weight >= 0.0
        assert self.manual_tilt_limit_deg >= 0.0
        assert self.manual_tilt_prior_weight >= 0.0
        assert self.auto_tilt_limit_deg >= 0.0
        assert self.auto_tilt_prior_weight >= 0.0
        assert 0.0 < self.ratio < 1.0
        assert self.blend_bands >= 1
        assert self.tone_shadow_boost >= 0.0
        assert self.tone_highlight_reduce >= 0.0
        assert self.tone_compression >= 0.0
        assert self.post_saturation >= 0.0
        assert self.manual_min_inliers >= 4
        assert self.manual_observation_weight >= 1.0
        return self


def patch_start_for(cfg: StitchConfig) -> int:
    """First image index that is a handheld patch, not a rig camera."""
    return 7 if cfg.capture_layout == "ring6_zenith_patch" else 9
