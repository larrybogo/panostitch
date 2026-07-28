from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StitchConfig:
    detector: str = "sift"
    max_features: int = 3000
    work_megapix: float = 1.0

    ratio: float = 0.75
    mutual_check: bool = True
    ransac_thresh_px: float = 3.0
    min_inliers: int = 30
    min_confidence: float = 1.0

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
        assert 0.0 < self.ratio < 1.0
        assert self.blend_bands >= 1
        return self
