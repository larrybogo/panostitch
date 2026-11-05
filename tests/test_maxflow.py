import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from panostitch2.maxflow import Dinic


def _scipy_max_flow(n, edges, source, sink):
    dense = np.zeros((n, n), dtype=np.int32)
    for u, v, cap in edges:
        dense[u, v] += cap
    return int(maximum_flow(csr_matrix(dense), source, sink).flow_value)


def _dinic_max_flow(n, edges, source, sink):
    g = Dinic(n)
    for u, v, cap in edges:
        g.add_edge(u, v, float(cap))
    return g.max_flow(source, sink)


@pytest.mark.parametrize("seed", range(25))
def test_matches_scipy_on_random_graphs(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 14))
    edges = []
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.35:
                edges.append((u, v, int(rng.integers(1, 20))))
    if not edges:
        pytest.skip("empty graph")
    source, sink = 0, n - 1
    expected = _scipy_max_flow(n, edges, source, sink)
    assert _dinic_max_flow(n, edges, source, sink) == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(10))
def test_matches_scipy_on_grid_graphs(seed):
    rng = np.random.default_rng(100 + seed)
    rows, cols = 5, 6
    n = rows * cols + 2
    source, sink = rows * cols, rows * cols + 1
    node = lambda r, c: r * cols + c
    edges = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                cap = int(rng.integers(1, 12))
                edges.append((node(r, c), node(r, c + 1), cap))
                edges.append((node(r, c + 1), node(r, c), cap))
            if r + 1 < rows:
                cap = int(rng.integers(1, 12))
                edges.append((node(r, c), node(r + 1, c), cap))
                edges.append((node(r + 1, c), node(r, c), cap))
        edges.append((source, node(r, 0), 1000))
        edges.append((node(r, cols - 1), sink, 1000))
    expected = _scipy_max_flow(n, edges, source, sink)
    assert _dinic_max_flow(n, edges, source, sink) == pytest.approx(expected)


def test_min_cut_partition_saturates_the_crossing_edges():
    edges = [(0, 1, 10), (0, 2, 5), (1, 3, 4), (2, 3, 9)]
    g = Dinic(4)
    for u, v, cap in edges:
        g.add_edge(u, v, float(cap))
    flow = g.max_flow(0, 3)
    side = g.source_side(0)
    assert side[0] and not side[3]
    crossing = sum(cap for u, v, cap in edges if side[u] and not side[v])
    assert crossing == pytest.approx(flow)


def test_disconnected_sink_gives_zero_flow():
    g = Dinic(4)
    g.add_edge(0, 1, 7.0)
    assert g.max_flow(0, 3) == 0.0
    assert not g.source_side(0)[3]
