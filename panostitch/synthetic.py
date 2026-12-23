from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .geometry import exp_so3
from .image_io import imwrite


def make_texture(width: int = 4096, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    H, W = width // 2, width

    base = np.zeros((H, W, 3), np.float32)
    for octave, amp in ((8, 45), (32, 35), (128, 30), (512, 25)):
        small = rng.uniform(0, 1, (octave, 2 * octave, 3)).astype(np.float32)
        tiled = np.concatenate([small, small, small], axis=1)
        up = cv2.resize(tiled, (3 * W, H), interpolation=cv2.INTER_CUBIC)
        base += amp * up[:, W:2 * W]
    base += 60.0

    strip = np.concatenate([np.clip(base, 0, 255).astype(np.uint8)] * 3, axis=1)

    for _ in range(1400):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        kind = int(rng.integers(0, 4))
        if kind == 0:
            r = int(rng.integers(2, 25))
            for off in (0, W, 2 * W):
                cv2.circle(strip, (x + off, y), r, color, -1)
        elif kind == 1:
            w2, h2 = int(rng.integers(4, 45)), int(rng.integers(4, 45))
            for off in (0, W, 2 * W):
                cv2.rectangle(strip, (x + off, y), (x + off + w2, y + h2),
                              color, -1)
        elif kind == 2:
            pts = np.array([[x, y]]) + rng.integers(-35, 35, (3, 2))
            for off in (0, W, 2 * W):
                cv2.fillPoly(strip, [(pts + [off, 0]).astype(np.int32)], color)
        else:
            dx, dy = int(rng.integers(-60, 60)), int(rng.integers(-60, 60))
            t = int(rng.integers(1, 4))
            for off in (0, W, 2 * W):
                cv2.line(strip, (x + off, y), (x + off + dx, y + dy), color, t)

    for _ in range(400):
        x, y = int(rng.integers(0, W)), int(rng.integers(20, H))
        s = "".join(chr(int(c)) for c in rng.integers(65, 91, 4))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        fs = rng.uniform(0.4, 1.2)
        for off in (0, W, 2 * W):
            cv2.putText(strip, s, (x + off, y), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, color, 2, cv2.LINE_AA)

    return strip[:, W:2 * W].copy()


def render_view(env: np.ndarray, R: np.ndarray, focal: float,
                size: Tuple[int, int]) -> np.ndarray:
    w, h = size
    He, We = env.shape[:2]
    K_inv = np.array([[1.0 / focal, 0, -(w - 1) * 0.5 / focal],
                      [0, 1.0 / focal, -(h - 1) * 0.5 / focal],
                      [0, 0, 1.0]])
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64),
                         np.arange(h, dtype=np.float64))
    pix = np.stack([xs, ys, np.ones_like(xs)], axis=-1)
    d = np.einsum("ab,ijb->ija", R @ K_inv, pix)
    theta = np.arctan2(d[..., 0], d[..., 2])
    phi = np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2]))
    ex = (theta + np.pi) / (2 * np.pi) * We
    ey = (phi + np.pi / 2) / np.pi * (He - 1)
    ex = np.mod(ex, We)

    return cv2.remap(env, ex.astype(np.float32), ey.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _photometric(img: np.ndarray, gain: float, bias: float, gamma: float,
                 noise_sigma: float, rng) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    x = np.clip(gain * (x ** gamma) + bias, 0, 1)
    x = x * 255.0 + rng.normal(0, noise_sigma, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def _R(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    Ry = exp_so3(np.radians(yaw_deg) * np.array([0, 1, 0.0]))
    Rx = exp_so3(np.radians(pitch_deg) * np.array([1, 0, 0.0]))
    Rz = exp_so3(np.radians(roll_deg) * np.array([0, 0, 1.0]))
    return Ry @ Rx @ Rz


VIEW_SIZE = (800, 600)
FOCAL = 800.0


def _views_for(scenario: str, rng) -> List[dict]:
    jit = lambda s: float(rng.normal(0, s))
    views = []
    if scenario in ("horizontal5", "exposure"):
        for k, yaw in enumerate(np.arange(-40, 41, 20.0)):
            views.append(dict(yaw=yaw + jit(0.6), pitch=jit(0.6), roll=jit(0.6)))
    elif scenario == "handheld":
        for k, yaw in enumerate(np.linspace(-52, 52, 8)):
            views.append(dict(yaw=yaw + jit(2.0),
                              pitch=float(rng.uniform(-8, 8)),
                              roll=float(rng.uniform(-7, 7))))
    elif scenario == "outlier":
        for yaw in np.arange(-30, 31, 20.0):
            views.append(dict(yaw=yaw + jit(0.5), pitch=jit(0.5), roll=jit(0.5)))
        views.append(dict(yaw=0.0, pitch=0.0, roll=0.0, alien=True))
    elif scenario == "near360":
        for yaw in np.arange(-180, 181, 30.0):
            views.append(dict(yaw=yaw + jit(1.0),
                              pitch=jit(1.5), roll=jit(1.5)))
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    return views


def _photo_params(scenario: str, k: int, rng) -> Tuple[float, float, float]:
    if scenario == "exposure":
        gain = 1.45 if k % 2 == 0 else 0.62
        gamma = 1.15 if k % 2 == 0 else 0.9
        return gain, float(rng.uniform(-0.02, 0.02)), gamma
    return (float(rng.uniform(0.95, 1.05)), float(rng.uniform(-0.01, 0.01)),
            float(rng.uniform(0.97, 1.03)))


SCENARIOS = ("horizontal5", "exposure", "handheld", "outlier", "near360")


def generate(scenario: str, out_dir: str, seed: int = 11) -> List[str]:
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    env = make_texture(seed=seed)
    env_alien = make_texture(seed=seed + 999)

    views = _views_for(scenario, rng)
    gt: Dict = {"scenario": scenario, "focal": FOCAL,
                "view_size": list(VIEW_SIZE), "images": []}
    paths = []
    for k, v in enumerate(views):
        R = _R(v["yaw"], v["pitch"], v["roll"])
        src = env_alien if v.get("alien") else env
        img = render_view(src, R, FOCAL, VIEW_SIZE)
        gain, bias, gamma = _photo_params(scenario, k, rng)
        img = _photometric(img, gain, bias, gamma, noise_sigma=1.5, rng=rng)
        p = os.path.join(out_dir, f"img_{k:02d}.png")
        if not imwrite(p, img):
            raise OSError(f"Could not write synthetic view {p}")
        paths.append(p)
        gt["images"].append(dict(
            file=os.path.basename(p),
            yaw=v["yaw"], pitch=v["pitch"], roll=v["roll"],
            R=R.tolist(), gain=gain, gamma=gamma,
            alien=bool(v.get("alien", False)),
        ))
    with open(os.path.join(out_dir, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=2)
    return paths
