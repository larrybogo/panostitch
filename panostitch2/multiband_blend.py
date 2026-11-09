from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .project import WarpedImage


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


def blend(warped: List[WarpedImage], seam_masks: Dict[int, np.ndarray],
          num_bands: int, collect_bands: bool = False,
          y_bounds: Tuple[int, int] | None = None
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

    acc = [np.zeros((H >> l, W >> l, 3), np.float32) for l in range(bands + 1)]
    wacc = [np.zeros((H >> l, W >> l, 1), np.float32) for l in range(bands + 1)]
    label = np.full((H, W), -1, np.int32)
    union = np.zeros((H, W), bool)

    for wimg in warped:
        gx0, gy0 = wimg.corner[0] - x0, wimg.corner[1] - y0
        ih, iw = wimg.image.shape[:2]

        ax0 = max(0, (gx0 // step) * step - step)
        ay0 = max(0, (gy0 // step) * step - step)
        ax1 = min(W, -(-(gx0 + iw) // step) * step + step)
        ay1 = min(H, -(-(gy0 + ih) // step) * step + step)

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

    band_viz: Optional[List[np.ndarray]] = [] if collect_bands else None
    for l in range(bands + 1):
        acc[l] /= np.maximum(wacc[l], 1e-5)
        if collect_bands:
            viz = acc[l] if l == bands else acc[l] + 128.0
            band_viz.append(np.clip(viz, 0, 255).astype(np.uint8))

    out = acc[bands]
    for l in range(bands - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=(acc[l].shape[1], acc[l].shape[0])) + acc[l]

    pano = np.clip(out, 0, 255).astype(np.uint8)
    pano[~union] = 0
    label[~union] = -1
    return pano, (x0, y0), label, band_viz
