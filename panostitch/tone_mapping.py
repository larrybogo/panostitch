from __future__ import annotations

import cv2
import numpy as np

from .config import StitchConfig


def apply_tone_mapping(image: np.ndarray, cfg: StitchConfig,
                       valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Apply a restrained, photographer-controlled display tone transform.

    The panorama is an 8-bit render rather than an HDR bracket, so this does
    not pretend to recover clipped detail. It lifts dark interior pixels,
    gently protects bright sky and white walls, and keeps invalid polar-cap
    pixels exactly black.
    """
    post_exposure = float(cfg.post_exposure_ev) if cfg.post_process else 0.0
    post_saturation = float(cfg.post_saturation) if cfg.post_process else 1.0
    needs_transform = (
        cfg.exposure_fusion or cfg.tone_mapping
        or abs(post_exposure) > 1e-9
        or abs(post_saturation - 1.0) > 1e-9)
    if not needs_transform:
        return image

    rgb = image.astype(np.float32) / 255.0
    if abs(post_exposure) > 1e-9:
        rgb *= float(2.0 ** post_exposure)

    if cfg.exposure_fusion:
        # This is a live single-panorama dynamic-range pass.  It deliberately
        # does not require a bracket stack: the sliders reshape the rendered
        # luminance so interior shadows and bright outdoor areas can be
        # balanced while the photographer inspects the stitch.
        brightness = float(np.clip(cfg.exposure_fusion_brightness, 0.0, 1.0))
        rgb *= 1.0 + (brightness - 0.5) * 0.8
        luminance = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_BGR2GRAY)
        sigma = max(float(cfg.exposure_fusion_sigma), 0.03)
        shadow_mask = np.power(
            np.clip((0.58 - luminance) / 0.58, 0.0, 1.0),
            1.0 / sigma)
        shadow_ev = float(np.clip(cfg.exposure_fusion_shadow_ev, -2.0, 2.0))
        rgb += shadow_mask[..., None] * (2.0 ** shadow_ev - 1.0) * 0.35

        highlight_mask = np.power(
            np.clip((luminance - 0.52) / 0.48, 0.0, 1.0),
            1.0 / sigma)
        highlight_ev = float(np.clip(cfg.exposure_fusion_highlight_ev, 0.0, 2.0))
        rgb *= 2.0 ** (-highlight_ev * highlight_mask[..., None] * 0.35)
        rgb = np.clip(rgb, 0.0, 1.0)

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

    output = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    if valid_mask is not None:
        output[~valid_mask.astype(bool)] = 0
    return output
