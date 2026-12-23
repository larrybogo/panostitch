"""Generate a repeatable calibrated fisheye capture for integration checks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def generate_ring(directory: Path, count: int = 10, height: int = 864,
                  texture: np.ndarray | None = None) -> None:
    """Reproject a textured sphere into the default portrait lens and rig."""
    from panostitch.camera import layout_rotation
    from panostitch.config import StitchConfig
    from panostitch.fisheye import crop_radius, focal_pixels, lens_center, pixels_to_rays
    from panostitch.synthetic import make_texture

    if count not in (6, 8, 9, 10):
        raise ValueError("Choose a 6, 8, 9 or 10 frame rig.")
    directory.mkdir(parents=True, exist_ok=True)
    cfg = StitchConfig(lens_model="circular_fisheye", capture_layout="ring6_zenith_nadir")
    if texture is None:
        texture = make_texture(width=2048, seed=83)
    width = round(height * 3376 / 6000)
    size = (width, height)
    radius = crop_radius(size, cfg.fisheye_crop_diameter_px, cfg.fisheye_crop_reference_height_px)
    focal = focal_pixels(size, cfg.fisheye_horizontal_fov_deg, cfg.fisheye_factor, radius)
    center = lens_center(size, cfg.lens_shift_long_pct, cfg.lens_shift_short_pct)
    y, x = np.indices((height, width), dtype=np.float64)
    rays, valid = pixels_to_rays(
        np.column_stack((x.ravel(), y.ravel())), size, focal, center, cfg.fisheye_factor,
        (cfg.fisheye_a, cfg.fisheye_b, cfg.fisheye_c), radius,
    )
    yaw = [60 * i + cfg.ring_yaw_offsets_deg[i] for i in range(6)]
    yaw.extend([*cfg.polar_yaw_deg, cfg.polar_yaw_deg[1], 37.0])
    for index in range(count):
        rotation = layout_rotation(7 if index == 9 else index, np.radians(yaw[index]), cfg)
        world = rays @ rotation.T
        u = np.arctan2(world[:, 0], world[:, 2]) / (2 * np.pi) + 0.5
        v = 0.5 - np.arcsin(np.clip(world[:, 1], -1, 1)) / np.pi
        frame = cv2.remap(
            texture, (u * texture.shape[1]).reshape(y.shape).astype(np.float32),
            (v * (texture.shape[0] - 1)).reshape(y.shape).astype(np.float32),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP,
        )
        frame[~valid.reshape(y.shape)] = 0
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise OSError("Failed to write the synthetic source frame")
        (directory / f"img_{index:02d}.png").write_bytes(memoryview(encoded))


def photo_texture(path: Path, exposure: float = 7.0) -> np.ndarray:
    """Read a 2:1 test scene. Only HDR fixtures need a display transform."""
    texture = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if texture is None or texture.shape[1] != 2 * texture.shape[0]:
        raise ValueError("Choose a readable 2:1 equirectangular photograph.")
    if texture.dtype == np.uint8:
        return texture
    linear = np.maximum(texture.astype(np.float32, copy=False), 0)
    level = float(np.median(linear)) * exposure
    if not np.isfinite(linear).all() or not level > 0:
        raise ValueError("Invalid exposure or empty HDR scene.")
    linear /= level
    return np.rint(255 * np.power(linear / (1 + linear), 1 / 2.2)).astype(np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, choices=(6, 8, 9, 10), default=8)
    parser.add_argument("--height", type=int, default=1400)
    parser.add_argument("--texture", type=Path, help="Optional 2:1 scene (HDR or 8-bit)")
    parser.add_argument("--exposure", type=float, default=7.0, help="HDR median divisor")
    args = parser.parse_args()
    if args.directory.exists() and any(args.directory.iterdir()):
        parser.error("Choose an empty output directory.")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    photo = photo_texture(args.texture, args.exposure) if args.texture else None
    generate_ring(args.directory, args.count, args.height, photo)
