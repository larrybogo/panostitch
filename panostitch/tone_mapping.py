from __future__ import annotations

import cv2
import numpy as np

from .config import StitchConfig


def _transform(band: np.ndarray, cfg: StitchConfig,
               post_exposure: float, post_saturation: float) -> np.ndarray:
    """Apply a restrained, photographer-controlled display tone transform.

    The panorama is an 8-bit render rather than an HDR bracket, so this does
    not pretend to recover clipped detail. It lifts dark interior pixels,
    gently protects bright sky and white walls, and keeps invalid polar-cap
    pixels exactly black.
    """
    rgb = band.astype(np.float32) / 255.0
    if abs(post_exposure) > 1e-9:
        rgb *= float(2.0 ** post_exposure)

    if cfg.tone_mapping:
        # The displayed brightness value is a gentle display lift, not an
        # unrestricted exposure multiplier.
        rgb *= float(1.0 + 0.55 * np.clip(cfg.tone_brightness, -1.0, 1.0))
        rgb = np.clip(rgb, 0.0, 1.0)
        luminance = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        shadow = np.square(np.clip(1.0 - luminance * 1.35, 0.0, 1.0))
        rgb += (shadow[..., None]
                * float(np.clip(cfg.tone_shadow_boost, 0.0, 1.0)) * 0.22)

        luminance = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_BGR2GRAY)
        highlight = np.square(np.clip((luminance - 0.55) / 0.45, 0.0, 1.0))
        reduce = (1.0 - float(np.clip(cfg.tone_highlight_reduce, 0.0, 1.0))
                  * highlight[..., None] * 0.25)
        rgb *= reduce

        compression = float(np.clip(cfg.tone_compression, 0.0, 1.0))
        if compression:
            # Compress contrast around the midtone pivot without flattening it.
            pivot = 0.5
            rgb = pivot + (rgb - pivot) * (1.0 - 0.35 * compression)

    saturation = max(0.0, post_saturation)
    if abs(saturation - 1.0) > 1e-9:
        gray = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_BGR2GRAY)
        rgb = gray[..., None] + (rgb - gray[..., None]) * saturation

    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_tone_mapping(image: np.ndarray, cfg: StitchConfig,
                       valid_mask: np.ndarray | None = None,
                       band_rows: int = 768) -> np.ndarray:
    """Apply the display transform a horizontal band at a time.

    The transform needs several full-precision temporaries per pixel, and doing
    them for a whole panorama at once was costing about 0.8 GB at 30 MP -- more
    than the blend, for a stage that finished in a fraction of a second.  A band
    fits in cache, so the peak is a band's worth instead of the panorama's.
    """
    post_exposure = float(cfg.post_exposure_ev) if cfg.post_process else 0.0
    post_saturation = float(cfg.post_saturation) if cfg.post_process else 1.0
    needs_transform = (
        cfg.tone_mapping
        or abs(post_exposure) > 1e-9
        or abs(post_saturation - 1.0) > 1e-9
    )
    if not needs_transform:
        return image

    height = image.shape[0]
    if not band_rows or height <= band_rows * 2:
        output = _transform(image, cfg, post_exposure, post_saturation)
    else:
        output = np.empty_like(image)
        for top in range(0, height, band_rows):
            bottom = min(height, top + band_rows)
            output[top:bottom] = _transform(
                image[top:bottom], cfg, post_exposure, post_saturation)
    if valid_mask is not None:
        output[~valid_mask.astype(bool)] = 0
    return output
