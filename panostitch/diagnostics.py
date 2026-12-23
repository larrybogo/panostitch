from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .bundle_adjust import BAReport
from .camera import Camera
from .image_io import imwrite
from .matcher import PairMatch
from .match_graph import PanoramaTopology
from .project import WarpedImage, scaled_camera, warp_image


class StageTimer:
    def __init__(self):
        self.durations: Dict[str, float] = {}

    def stage(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t0 = time.perf_counter()
                return self

            def __exit__(self, *exc):
                timer.durations[name] = timer.durations.get(name, 0.0) + (
                    time.perf_counter() - self.t0
                )
                # Resident memory after each stage.  Knowing which stage owns
                # the peak is the difference between diagnosing a stitch's
                # memory and guessing at it.
                try:
                    with open("/proc/self/status", encoding="utf-8") as handle:
                        for line in handle:
                            if line.startswith("VmHWM:"):
                                peak = int(line.split()[1]) / 1024.0
                                timer.durations[f"mem@{name}"] = round(peak)
                                break
                except OSError:
                    pass
                return False

        return _Ctx()

    def table(self) -> str:
        total = sum(self.durations.values())
        lines = [f"{'stage':<22}{'seconds':>9}"]
        for k, v in self.durations.items():
            lines.append(f"{k:<22}{v:>9.2f}")
        lines.append(f"{'TOTAL':<22}{total:>9.2f}")
        return "\n".join(lines)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.durations, f, indent=2)


def _ensure(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    return d


def save_match_graph(pairs: List[PairMatch], topo: PanoramaTopology,
                     n_images: int, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ang = 2 * np.pi * np.arange(n_images) / max(n_images, 1)
    xs, ys = np.cos(ang), np.sin(ang)
    tree = {tuple(sorted(e)) for e in topo.tree_edges}
    for pm in pairs:
        in_tree = tuple(sorted((pm.i, pm.j))) in tree
        ax.plot([xs[pm.i], xs[pm.j]], [ys[pm.i], ys[pm.j]],
                lw=0.5 + min(pm.confidence, 6.0),
                color="tab:red" if in_tree else "tab:blue",
                alpha=0.9 if in_tree else 0.45, zorder=1)
        mx, my = (xs[pm.i] + xs[pm.j]) / 2, (ys[pm.i] + ys[pm.j]) / 2
        ax.text(mx, my, str(len(pm.pts_i)), fontsize=8, ha="center",
                color="dimgray")
    for k in range(n_images):
        rej = k in topo.rejected
        ax.scatter([xs[k]], [ys[k]], s=650,
                   c="lightgray" if rej else "gold",
                   edgecolors="black", zorder=2)
        tag = f"{k}\n(ref)" if k == topo.reference else (
            f"{k}\n(rej)" if rej else str(k))
        ax.text(xs[k], ys[k], tag, ha="center", va="center", fontsize=9,
                zorder=3)
    ax.set_title("match graph - red: spanning tree, labels: inlier counts")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def save_inlier_matches(images: List[np.ndarray], pm: PairMatch,
                        path: str, max_draw: int = 80) -> None:
    a, b = images[pm.i], images[pm.j]
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h, a.shape[1] + b.shape[1], 3), np.uint8)
    canvas[: a.shape[0], : a.shape[1]] = a
    canvas[: b.shape[0], a.shape[1]:] = b
    idx = np.linspace(0, len(pm.pts_i) - 1,
                      min(max_draw, len(pm.pts_i))).astype(int)
    for k in idx:
        p = tuple(np.round(pm.pts_i[k]).astype(int))
        q = tuple(np.round(pm.pts_j[k] + [a.shape[1], 0]).astype(int))
        cv2.line(canvas, p, q, (0, 220, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, (0, 0, 255), -1)
        cv2.circle(canvas, q, 3, (255, 0, 0), -1)
    imwrite(path, canvas)


def save_error_histogram(report: BAReport, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    hi = np.percentile(np.concatenate([report.residual_norms_before,
                                       report.residual_norms_after]), 98)
    bins = np.linspace(0, max(hi, 1e-3), 60)
    ax.hist(report.residual_norms_before, bins=bins, alpha=0.55,
            label=f"before BA (rms {report.rms_before:.2f}px)")
    ax.hist(report.residual_norms_after, bins=bins, alpha=0.55,
            label=f"after BA (rms {report.rms_after:.2f}px)")
    ax.set_xlabel("reprojection error (px)")
    ax.set_ylabel("matches")
    ax.legend()
    ax.set_title(f"bundle adjustment: {report.iterations} LM iterations")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def save_camera_layout(cams: Dict[int, Camera], path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for idx, c in sorted(cams.items()):
        z = c.R[:, 2]
        ax.annotate("", xy=(z[0], z[2]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="tab:blue"))
        ax.text(z[0] * 1.12, z[2] * 1.12, f"{idx}\nf={c.focal:.0f}",
                ha="center", fontsize=8)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="lightgray", lw=1)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.set_title("camera optical axes (top-down, world x-z)")
    ax.set_xlabel("world x")
    ax.set_ylabel("world z")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def save_mean_overlay(images: List[np.ndarray], cams: Dict[int, Camera],
                      surface: str, path: str, megapix: float = 0.3) -> None:
    med_f = float(np.median([c.focal for c in cams.values()]))
    warps: List[WarpedImage] = []
    for idx, cam in sorted(cams.items()):
        img = images[idx]
        sf = min(1.0, np.sqrt(megapix * 1e6 / (img.shape[0] * img.shape[1])))
        small = cv2.resize(img, None, fx=sf, fy=sf) if sf < 1 else img
        c = scaled_camera(cam, small.shape[1] / img.shape[1])
        warps.append(warp_image(small, c, med_f * sf, surface))
    x0 = min(w.corner[0] for w in warps)
    y0 = min(w.corner[1] for w in warps)
    x1 = max(w.corner[0] + w.image.shape[1] for w in warps)
    y1 = max(w.corner[1] + w.image.shape[0] for w in warps)
    accum = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    count = np.zeros((y1 - y0, x1 - x0, 1), np.float32)
    for w in warps:
        cx, cy = w.corner[0] - x0, w.corner[1] - y0
        h, wd = w.image.shape[:2]
        m = (w.mask > 0).astype(np.float32)[..., None]
        accum[cy:cy + h, cx:cx + wd] += w.image.astype(np.float32) * m
        count[cy:cy + h, cx:cx + wd] += m
    out = (accum / np.maximum(count, 1)).astype(np.uint8)
    imwrite(path, out)


def save_seam_labels(label: np.ndarray, path: str) -> None:
    rng = np.random.default_rng(42)
    n = int(label.max()) + 1 if label.max() >= 0 else 1
    colors = rng.integers(60, 255, size=(max(n, 1), 3), dtype=np.uint8)
    viz = np.zeros((*label.shape, 3), np.uint8)
    for k in range(n):
        viz[label == k] = colors[k]
    edge = np.zeros(label.shape, bool)
    left, right = label[:, :-1], label[:, 1:]
    top, bottom = label[:-1, :], label[1:, :]
    edge[:, :-1] |= (left != right) & (left >= 0) & (right >= 0)
    edge[:-1, :] |= (top != bottom) & (top >= 0) & (bottom >= 0)
    viz[edge] = 0
    imwrite(path, viz)


def save_band_images(bands: Optional[List[np.ndarray]], out_dir: str) -> None:
    if not bands:
        return
    for l, b in enumerate(bands):
        imwrite(os.path.join(out_dir, f"band_{l}.png"), b)
