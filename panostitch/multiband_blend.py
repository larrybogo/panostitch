from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .project import WarpedImage

# The panorama is accumulated one horizontal slice at a time, so the float
# buffers never grow with the output size.  This is the budget for the
# full-resolution accumulator of one slice; the collapse buffers add roughly
# another three quarters of it, and the finished panorama is one uint8 image
# plus its ownership map.
REGION_BYTES = 96 * 1024 * 1024


def _pull_push_fill(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    w = valid.astype(np.float32)[..., None]
    imgs = [img * w]
    ws = [w]
    while min(imgs[-1].shape[:2]) > 4:
        imgs.append(cv2.pyrDown(imgs[-1]))
        ws.append(cv2.pyrDown(ws[-1])[..., None] if ws[-1].ndim == 2
                  else cv2.pyrDown(ws[-1][..., 0])[..., None])
    fill = imgs[-1] / np.maximum(ws[-1], 1e-6)
    for lvl in range(len(imgs) - 2, -1, -1):
        h, wd = imgs[lvl].shape[:2]
        up = cv2.pyrUp(fill, dstsize=(wd, h))
        have = ws[lvl][..., 0] > 1e-3
        fill = imgs[lvl] / np.maximum(ws[lvl], 1e-6)
        fill[~have] = up[~have]
    return fill


def _blend_region(warped: List[WarpedImage],
                  seam_masks: Dict[int, np.ndarray],
                  bands: int, step: int, width: int, x0: int,
                  y_base: int, ry0: int, ry1: int,
                  collect_bands: bool = False, cancel_check=None
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                             Optional[List[np.ndarray]]]:
    """Blend rows ``ry0:ry1`` of the panorama.

    ``ry0`` and ``ry1`` are rows relative to the canvas origin, which sits at
    global ``(x0, y_base)``.  Both are multiples of ``step``, so every pyramid
    level keeps the same sample grid it would have in a whole-canvas blend.
    """
    height = ry1 - ry0
    acc = [np.zeros((height >> l, width >> l, 3), np.float32)
           for l in range(bands + 1)]
    wacc = [np.zeros((height >> l, width >> l, 1), np.float32)
            for l in range(bands + 1)]
    label = np.full((height, width), -1, np.int32)
    union = np.zeros((height, width), bool)

    for wimg in warped:
        if cancel_check is not None:
            cancel_check()
        gx0, gy0 = wimg.corner[0] - x0, wimg.corner[1] - y_base - ry0
        ih, iw = wimg.image.shape[:2]
        if gy0 + ih <= 0 or gy0 >= height or gx0 + iw <= 0 or gx0 >= width:
            continue

        ax0 = max(0, (gx0 // step) * step - step)
        ay0 = max(0, (gy0 // step) * step - step)
        ax1 = min(width, -(-(gx0 + iw) // step) * step + step)
        ay1 = min(height, -(-(gy0 + ih) // step) * step + step)

        tile = np.zeros((ay1 - ay0, ax1 - ax0, 3), np.float32)
        smask = np.zeros((ay1 - ay0, ax1 - ax0), np.float32)
        vmask = np.zeros((ay1 - ay0, ax1 - ax0), bool)
        ty, tx = gy0 - ay0, gx0 - ax0
        dx0, dy0 = max(0, tx), max(0, ty)
        dx1, dy1 = min(tile.shape[1], tx + iw), min(tile.shape[0], ty + ih)
        sx0, sy0 = dx0 - tx, dy0 - ty
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        if dx1 > dx0 and dy1 > dy0:
            tile[dy0:dy1, dx0:dx1] = wimg.image[sy0:sy1, sx0:sx1].astype(np.float32)
            sm = seam_masks[wimg.index]
            smask[dy0:dy1, dx0:dx1] = (sm[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
            vmask[dy0:dy1, dx0:dx1] = wimg.mask[sy0:sy1, sx0:sx1] > 0

        label_region = label[ay0:ay1, ax0:ax1]
        label_region[smask > 0] = wimg.index
        union[ay0:ay1, ax0:ax1] |= vmask

        tile = _pull_push_fill(tile, vmask)

        gp = [smask]
        for _ in range(bands):
            gp.append(cv2.pyrDown(gp[-1]))

        lp = []
        cur = tile
        for _ in range(bands):
            down = cv2.pyrDown(cur)
            lp.append(cur - cv2.pyrUp(down, dstsize=(cur.shape[1], cur.shape[0])))
            cur = down
        lp.append(cur)

        for l in range(bands + 1):
            oy, ox = ay0 >> l, ax0 >> l
            wl = gp[l][..., None]
            acc[l][oy:oy + lp[l].shape[0], ox:ox + lp[l].shape[1]] += lp[l] * wl
            wacc[l][oy:oy + lp[l].shape[0], ox:ox + lp[l].shape[1]] += wl

    for l in range(bands + 1):
        acc[l] /= np.maximum(wacc[l], 1e-5)

    band_viz: Optional[List[np.ndarray]] = [] if collect_bands else None
    if collect_bands:
        for l in range(bands + 1):
            viz = acc[l] if l == bands else acc[l] + 128.0
            band_viz.append(np.clip(viz, 0, 255).astype(np.uint8))

    out = acc[bands]
    for l in range(bands - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(acc[l].shape[1], acc[l].shape[0])) + acc[l]

    region = np.clip(out, 0, 255).astype(np.uint8)
    region[~union] = 0
    label[~union] = -1
    return region, label, union, band_viz


def blend(warped: List[WarpedImage], seam_masks: Dict[int, np.ndarray],
          num_bands: int, collect_bands: bool = False,
          y_bounds: Tuple[int, int] | None = None,
          region_bytes: int | None = None, cancel_check=None
          ) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray,
                     Optional[List[np.ndarray]]]:
    x0 = min(w.corner[0] for w in warped)
    x1 = max(w.corner[0] + w.image.shape[1] for w in warped)
    if y_bounds is None:
        y0 = min(w.corner[1] for w in warped)
        y1 = max(w.corner[1] + w.image.shape[0] for w in warped)
    else:
        y0, y1 = map(int, y_bounds)
        if y1 <= y0:
            raise ValueError("invalid blend y bounds")

    bands = max(1, min(num_bands, int(np.log2(max(8, min(x1 - x0, y1 - y0)))) - 2))
    step = 1 << bands
    W = (x1 - x0 + step - 1) // step * step
    H = (y1 - y0 + step - 1) // step * step

    # Band visualisation needs every level of the whole canvas at once, which is
    # the diagnostic path only; it is not worth paying for on a large render.
    single_pass = collect_bands
    if not single_pass:
        budget = int(region_bytes if region_bytes is not None else REGION_BYTES)
        rows = max(step, budget // max(1, W * 12) // step * step)
        single_pass = rows >= H

    pano = np.zeros((H, W, 3), np.uint8)
    label = np.full((H, W), -1, np.int32)
    band_viz: Optional[List[np.ndarray]] = [] if collect_bands else None

    if single_pass:
        pano[:, :], label[:, :], _, band_viz = _blend_region(
            warped, seam_masks, bands, step, W, x0, y0, 0, H,
            collect_bands=collect_bands, cancel_check=cancel_check)
        return pano, (x0, y0), label, band_viz

    # A slice needs context for the pyramid filters to behave as they do on the
    # whole canvas: two samples per level, plus the block the coarse levels are
    # built from.
    margin = 4 * step
    for sy in range(0, H, rows):
        sy1 = min(H, sy + rows)
        cy0 = max(0, ((sy - margin) // step) * step)
        cy1 = min(H, -(-(sy1 + margin) // step) * step)
        if cancel_check is not None:
            cancel_check()
        region, region_label, _, _ = _blend_region(
            warped, seam_masks, bands, step, W, x0, y0, cy0, cy1,
            cancel_check=cancel_check)
        pano[sy:sy1] = region[sy - cy0:sy1 - cy0]
        label[sy:sy1] = region_label[sy - cy0:sy1 - cy0]

    return pano, (x0, y0), label, band_viz
