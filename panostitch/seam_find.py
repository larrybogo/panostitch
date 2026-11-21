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

# Cost, per degree, of taking a pixel from a lens that sees it further from
# its centre.  Appearance still decides the cut; this term stops a frame that
# sees a surface at 50 degrees from outbidding one that sees it at 25 degrees.
# It is deliberately small next to the pixel-difference term: it breaks ties
# and moves boundaries, it does not overrule visible texture disagreement.
CENTRALITY_WEIGHT = 1.5

# Lens direction must not move a seam through a strong edge.  A seam there
# shows as a doubled post or doorframe, which is worse than a slightly less
# central lens.  The bias is faded out as the local gradient rises: full
# strength on a plain wall or sofa cushion, none on a hard edge.
STRUCTURE_GUARD = 40.0

_INF = 1e18
_EPS_CAP = 1.0
_MAX_DIRECT = 3000
_BAND_RADIUS = 4


def _rect(w: WarpedImage):
    x, y = w.corner
    h, wd = w.mask.shape
    return x, y, x + wd, y + h


def find_seams(warped: List[WarpedImage],
               angles: Dict[int, np.ndarray] | None = None,
               cancel_check=None
               ) -> Dict[int, np.ndarray]:
    """Cut the overlaps, optionally preferring the more direct lens.

    ``angles`` maps a frame index to the angle, in degrees, between each of its
    panorama pixels and that camera's optical axis.  It is geometry, not
    appearance: the frame pointing most directly at a surface is the one least
    stretched and least likely to disagree with its neighbour there.
    """
    masks = {w.index: (w.mask > 0).copy() for w in warped}
    imgs = {w.index: w.image.astype(np.int16) for w in warped}

    order = sorted(range(len(warped)), key=lambda k: warped[k].corner[0])
    for oi in range(len(order)):
        for oj in range(oi + 1, len(order)):
            if cancel_check is not None:
                cancel_check()
            wa, wb = warped[order[oi]], warped[order[oj]]
            _cut_pair(wa, wb, imgs, masks, angles)

    return {idx: (m.astype(np.uint8) * 255) for idx, m in masks.items()}


def _cut_pair(wa: WarpedImage, wb: WarpedImage,
              imgs: Dict[int, np.ndarray],
              masks: Dict[int, np.ndarray],
              angles: Dict[int, np.ndarray] | None = None) -> None:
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
    grey = (Ia.astype(np.float32) + Ib.astype(np.float32)) * 0.5
    grey = grey.mean(axis=2)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    if EDGE_WEIGHT:
        diff = diff + EDGE_WEIGHT * grad

    bias = None
    if angles is not None and wa.index in angles and wb.index in angles:
        # Positive bias prefers b (the sink side): b is the more direct lens.
        # Fade it out on strong edges so it cannot drag a seam across a post.
        bias = ((angles[wa.index][sa].astype(np.float64)
                 - angles[wb.index][sb].astype(np.float64))
                / (1.0 + grad / STRUCTURE_GUARD))
    keep_a = _multilevel_cut(both, only_a, only_b, diff, bias)

    ma[both & ~keep_a] = False
    mb[both & keep_a] = False


def _multilevel_cut(both: np.ndarray, src_anchor: np.ndarray,
                    snk_anchor: np.ndarray, diff: np.ndarray,
                    bias: np.ndarray | None = None) -> np.ndarray:
    n = int(both.sum())
    if n == 0:
        return np.zeros_like(both)
    if n <= _MAX_DIRECT or min(both.shape) < 8:
        return _cut_once(both, src_anchor, snk_anchor, diff, bias)

    H, W = both.shape
    He, We = (H + 1) // 2 * 2, (W + 1) // 2 * 2
    pad = lambda m: np.pad(m, ((0, He - H), (0, We - W)))
    a_val = pad(both | src_anchor)
    b_val = pad(both | snk_anchor)
    a_c = a_val.reshape(He // 2, 2, We // 2, 2).any(axis=(1, 3))
    b_c = b_val.reshape(He // 2, 2, We // 2, 2).any(axis=(1, 3))
    both_c = a_c & b_c
    diff_c = pad(diff).reshape(He // 2, 2, We // 2, 2).mean(axis=(1, 3))
    bias_c = (pad(bias).reshape(He // 2, 2, We // 2, 2).mean(axis=(1, 3))
              if bias is not None else None)

    keep_c = _multilevel_cut(both_c, a_c & ~b_c, b_c & ~a_c, diff_c, bias_c)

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
    keep_band = _cut_once(free, src2, snk2, diff, bias)
    return (both & ~band & keep_up) | keep_band


def _cut_once(nodes: np.ndarray, src_anchor: np.ndarray,
              snk_anchor: np.ndarray, diff: np.ndarray,
              bias: np.ndarray | None = None) -> np.ndarray:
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

    if bias is not None:
        # Unary cost: claiming a pixel from the further lens is charged in
        # proportion to how much further it is.  The pixel-cost terms below
        # are unchanged, so texture still decides where the two lenses agree.
        pref = bias[nodes] * CENTRALITY_WEIGHT
        ids = node_id[nodes]
        positive = pref > 0
        if positive.any():
            add_batch = getattr(g, "add_edges_batch", None)
            if add_batch is not None:
                add_batch(ids[positive], np.full(int(positive.sum()), T), pref[positive])
            else:
                for u, c in zip(ids[positive], pref[positive]):
                    g.add_edge(int(u), T, float(c))
        negative = pref < 0
        if negative.any():
            add_batch = getattr(g, "add_edges_batch", None)
            if add_batch is not None:
                add_batch(np.full(int(negative.sum()), S), ids[negative], -pref[negative])
            else:
                for u, c in zip(ids[negative], -pref[negative]):
                    g.add_edge(S, int(u), float(c))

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
