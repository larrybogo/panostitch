from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

from .maxflow import solver
from .project import WarpedImage

# Weight of the structure term in the cut cost.  Cutting through a strong
# edge leaves a visible step even when the two images agree on average,
# because a pixel of misregistration moves the edge itself.
EDGE_WEIGHT = 0.6

_INF = 1e18
_EPS_CAP = 1.0
_MAX_DIRECT = 3000
_BAND_RADIUS = 4


def _rect(w: WarpedImage):
    x, y = w.corner
    h, wd = w.mask.shape
    return x, y, x + wd, y + h


def find_seams(warped: List[WarpedImage]) -> Dict[int, np.ndarray]:
    masks = {w.index: (w.mask > 0).copy() for w in warped}
    imgs = {w.index: w.image.astype(np.int16) for w in warped}

    order = sorted(range(len(warped)), key=lambda k: warped[k].corner[0])
    for oi in range(len(order)):
        for oj in range(oi + 1, len(order)):
            wa, wb = warped[order[oi]], warped[order[oj]]
            _cut_pair(wa, wb, imgs, masks)

    return {idx: (m.astype(np.uint8) * 255) for idx, m in masks.items()}


def _cut_pair(wa: WarpedImage, wb: WarpedImage,
              imgs: Dict[int, np.ndarray],
              masks: Dict[int, np.ndarray]) -> None:
    ax0, ay0, ax1, ay1 = _rect(wa)
    bx0, by0, bx1, by1 = _rect(wb)
    x0, x1 = max(ax0, bx0), min(ax1, bx1)
    y0, y1 = max(ay0, by0), min(ay1, by1)
    if x0 >= x1 or y0 >= y1:
        return

    sa = (slice(y0 - ay0, y1 - ay0), slice(x0 - ax0, x1 - ax0))
    sb = (slice(y0 - by0, y1 - by0), slice(x0 - bx0, x1 - bx0))
    ma, mb = masks[wa.index][sa], masks[wb.index][sb]
    both = ma & mb
    if not both.any():
        return

    only_a = ma & ~mb
    only_b = mb & ~ma
    if not only_a.any() or not only_b.any():
        if only_a.any() or not only_b.any():
            mb[both] = False
        else:
            ma[both] = False
        return

    Ia = imgs[wa.index][sa]
    Ib = imgs[wb.index][sb]
    diff = np.abs(Ia - Ib).sum(axis=2).astype(np.float64)
    if EDGE_WEIGHT:
        grey = (Ia.astype(np.float32) + Ib.astype(np.float32)) * 0.5
        grey = grey.mean(axis=2)
        gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
        diff = diff + EDGE_WEIGHT * np.hypot(gx, gy)

    keep_a = _multilevel_cut(both, only_a, only_b, diff)

    ma[both & ~keep_a] = False
    mb[both & keep_a] = False


def _multilevel_cut(both: np.ndarray, src_anchor: np.ndarray,
                    snk_anchor: np.ndarray, diff: np.ndarray) -> np.ndarray:
    n = int(both.sum())
    if n == 0:
        return np.zeros_like(both)
    if n <= _MAX_DIRECT or min(both.shape) < 8:
        return _cut_once(both, src_anchor, snk_anchor, diff)

    H, W = both.shape
    He, We = (H + 1) // 2 * 2, (W + 1) // 2 * 2
    pad = lambda m: np.pad(m, ((0, He - H), (0, We - W)))
    a_val = pad(both | src_anchor)
    b_val = pad(both | snk_anchor)
    a_c = a_val.reshape(He // 2, 2, We // 2, 2).any(axis=(1, 3))
    b_c = b_val.reshape(He // 2, 2, We // 2, 2).any(axis=(1, 3))
    both_c = a_c & b_c
    diff_c = pad(diff).reshape(He // 2, 2, We // 2, 2).mean(axis=(1, 3))

    keep_c = _multilevel_cut(both_c, a_c & ~b_c, b_c & ~a_c, diff_c)

    keep_up = keep_c.repeat(2, axis=0).repeat(2, axis=1)[:H, :W]

    a_lbl = (both & keep_up) | src_anchor
    b_lbl = (both & ~keep_up) | snk_anchor
    edge = np.zeros_like(both)
    edge[:, :-1] |= a_lbl[:, :-1] & b_lbl[:, 1:]
    edge[:, :-1] |= b_lbl[:, :-1] & a_lbl[:, 1:]
    edge[:-1, :] |= a_lbl[:-1, :] & b_lbl[1:, :]
    edge[:-1, :] |= b_lbl[:-1, :] & a_lbl[1:, :]
    k = 2 * _BAND_RADIUS + 1
    band = cv2.dilate(edge.astype(np.uint8),
                      np.ones((k, k), np.uint8)).astype(bool)

    free = both & band
    if not free.any():
        return both & keep_up

    src2 = src_anchor | (both & ~band & keep_up)
    snk2 = snk_anchor | (both & ~band & ~keep_up)
    keep_band = _cut_once(free, src2, snk2, diff)
    return (both & ~band & keep_up) | keep_band


def _cut_once(nodes: np.ndarray, src_anchor: np.ndarray,
              snk_anchor: np.ndarray, diff: np.ndarray) -> np.ndarray:
    H, W = nodes.shape
    n_nodes = int(nodes.sum())
    if n_nodes == 0:
        return np.zeros_like(nodes)
    node_id = np.full((H, W), -1, np.int64)
    node_id[nodes] = np.arange(n_nodes)
    S, T = n_nodes, n_nodes + 1
    g = solver(n_nodes + 2)

    is_src = np.zeros(n_nodes, bool)
    is_snk = np.zeros(n_nodes, bool)
    for shift in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        is_src |= _collect(nodes, src_anchor, node_id, shift, n_nodes)
        is_snk |= _collect(nodes, snk_anchor, node_id, shift, n_nodes)

    is_snk &= ~is_src
    for u in np.nonzero(is_src)[0]:
        g.add_edge(S, int(u), _INF)
    for u in np.nonzero(is_snk)[0]:
        g.add_edge(int(u), T, _INF)

    for axis in (0, 1):
        if axis == 0:
            p, q = (slice(0, H - 1), slice(None)), (slice(1, H), slice(None))
        else:
            p, q = (slice(None), slice(0, W - 1)), (slice(None), slice(1, W))
        pair = nodes[p] & nodes[q]
        wgt = diff[p][pair] + diff[q][pair] + _EPS_CAP
        if hasattr(g, "add_edges_batch"):
            g.add_edges_batch(node_id[p][pair], node_id[q][pair], wgt)
        else:
            for u, v, c in zip(node_id[p][pair], node_id[q][pair], wgt):
                g.add_edge(int(u), int(v), float(c), rcap=float(c))

    if not is_src.any():
        return np.zeros_like(nodes)
    if not is_snk.any():
        return nodes.copy()

    g.max_flow(S, T)
    keep_nodes = g.source_side(S)[:n_nodes]
    out = np.zeros((H, W), bool)
    out[nodes] = keep_nodes
    return out


def _collect(nodes, anchor, node_id, shift, n_nodes) -> np.ndarray:
    touch = nodes & _shifted(anchor, shift)
    out = np.zeros(n_nodes, bool)
    out[node_id[touch]] = True
    return out


def _shifted(m: np.ndarray, shift) -> np.ndarray:
    dy, dx = shift
    out = np.zeros_like(m)
    H, W = m.shape
    ys = slice(max(dy, 0), H + min(dy, 0))
    xs = slice(max(dx, 0), W + min(dx, 0))
    ys_src = slice(max(-dy, 0), H + min(-dy, 0))
    xs_src = slice(max(-dx, 0), W + min(-dx, 0))
    out[ys, xs] = m[ys_src, xs_src]
    return out
