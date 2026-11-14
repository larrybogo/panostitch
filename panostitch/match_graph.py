from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import numpy as np

from .matcher import PairMatch


@dataclasses.dataclass
class PanoramaTopology:
    kept: List[int]
    rejected: List[int]
    reference: int
    tree_edges: List[Tuple[int, int]]
    edges: Dict[Tuple[int, int], PairMatch]


def _components(n: int, pairs: List[PairMatch]) -> List[List[int]]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pm in pairs:
        ra, rb = find(pm.i), find(pm.j)
        if ra != rb:
            parent[ra] = rb
    comps: Dict[int, List[int]] = {}
    for v in range(n):
        comps.setdefault(find(v), []).append(v)
    return sorted(comps.values(), key=len, reverse=True)


def build_topology(num_images: int, pairs: List[PairMatch],
                   require_all: bool = False) -> PanoramaTopology:
    if not pairs:
        raise ValueError("no verified pairwise matches - cannot build a panorama")

    comps = _components(num_images, pairs)
    kept = sorted(comps[0])
    if len(kept) < 2:
        raise ValueError("largest connected component has fewer than 2 images")
    rejected = sorted(set(range(num_images)) - set(kept))
    if rejected and require_all:
        labels = ", ".join(str(index + 1) for index in rejected)
        raise ValueError(
            "Images " + labels +
            " are not connected to the global panorama graph. "
            "Panostitch will not silently omit uploaded images; add reliable "
            "control points for those image pairs and align again."
        )
    kept_set = set(kept)

    edges = {(pm.i, pm.j): pm for pm in pairs
             if pm.i in kept_set and pm.j in kept_set}

    score = {v: 0.0 for v in kept}
    for (a, b), pm in edges.items():
        score[a] += pm.confidence
        score[b] += pm.confidence
    reference = max(kept, key=lambda v: score[v])

    in_tree = {reference}
    tree_edges: List[Tuple[int, int]] = []
    adj: Dict[int, List[Tuple[float, int]]] = {v: [] for v in kept}
    for (a, b), pm in edges.items():
        adj[a].append((pm.confidence, b))
        adj[b].append((pm.confidence, a))
    while len(in_tree) < len(kept):
        best = None
        for p in in_tree:
            for conf, c in adj[p]:
                if c not in in_tree and (best is None or conf > best[0]):
                    best = (conf, p, c)
        if best is None:
            raise RuntimeError("spanning tree construction failed")
        tree_edges.append((best[1], best[2]))
        in_tree.add(best[2])

    return PanoramaTopology(kept, rejected, reference, tree_edges, edges)


def edge_homography(topo: PanoramaTopology, a: int, b: int) -> np.ndarray:
    if (a, b) in topo.edges:
        return topo.edges[(a, b)].H
    if (b, a) in topo.edges:
        return np.linalg.inv(topo.edges[(b, a)].H)
    raise KeyError(f"no edge between {a} and {b}")


def edge_rotation(topo: PanoramaTopology, a: int, b: int) -> np.ndarray:
    """Return the ray rotation mapping image b rays into image a rays."""
    if (a, b) in topo.edges:
        rotation = topo.edges[(a, b)].R
        if rotation is None:
            raise KeyError(f"edge {a}-{b} has no ray rotation")
        return rotation
    if (b, a) in topo.edges:
        rotation = topo.edges[(b, a)].R
        if rotation is None:
            raise KeyError(f"edge {b}-{a} has no ray rotation")
        return rotation.T
    raise KeyError(f"no edge between {a} and {b}")
