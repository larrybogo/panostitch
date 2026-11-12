from __future__ import annotations

from collections import deque

import numpy as np


class Dinic:
    def __init__(self, n_nodes: int):
        self.n = n_nodes
        self.head = [-1] * n_nodes
        self.nxt: list = []
        self.to: list = []
        self.cap: list = []
        self.level = None

    def add_edge(self, u: int, v: int, cap: float, rcap: float = 0.0) -> None:
        for a, b, c in ((u, v, cap), (v, u, rcap)):
            self.nxt.append(self.head[a])
            self.head[a] = len(self.to)
            self.to.append(b)
            self.cap.append(float(c))

    def _bfs(self, s: int, t: int) -> bool:
        level = [-1] * self.n
        level[s] = 0
        dq = deque([s])
        head, nxt, to, cap = self.head, self.nxt, self.to, self.cap
        while dq:
            u = dq.popleft()
            e = head[u]
            while e != -1:
                v = to[e]
                if level[v] < 0 and cap[e] > 1e-12:
                    level[v] = level[u] + 1
                    dq.append(v)
                e = nxt[e]
        self.level = level
        return level[t] >= 0

    def _dfs_blocking(self, s: int, t: int) -> float:
        total = 0.0
        level, nxt, to, cap = self.level, self.nxt, self.to, self.cap
        it = list(self.head)
        while True:
            path = []
            u = s
            while u != t:
                e = it[u]
                advanced = False
                while e != -1:
                    v = to[e]
                    if cap[e] > 1e-12 and level[v] == level[u] + 1:
                        path.append(e)
                        u = v
                        advanced = True
                        break
                    e = nxt[e]
                    it[u] = e
                if not advanced:
                    if not path:
                        return total

                    level[u] = -10
                    path.pop()
                    u = s if not path else to[path[-1]]

            bott = min(cap[e] for e in path)
            for e in path:
                cap[e] -= bott
                cap[e ^ 1] += bott
            total += bott

    def max_flow(self, s: int, t: int) -> float:
        flow = 0.0
        while self._bfs(s, t):
            flow += self._dfs_blocking(s, t)
        return flow

    def source_side(self, s: int) -> np.ndarray:
        seen = np.zeros(self.n, dtype=bool)
        seen[s] = True
        dq = deque([s])
        head, nxt, to, cap = self.head, self.nxt, self.to, self.cap
        while dq:
            u = dq.popleft()
            e = head[u]
            while e != -1:
                v = to[e]
                if not seen[v] and cap[e] > 1e-12:
                    seen[v] = True
                    dq.append(v)
                e = nxt[e]
        return seen


class PyMaxflowSolver:
    """C++ Boykov-Kolmogorov solver, with the same interface as Dinic.

    The Python implementation is correct but its breadth-first search and
    blocking-flow passes dominate a stitch: at 22 MP they were 66 seconds of an
    85-second seam stage.  This backend does the same work in C++.  It is used
    when PyMaxflow is importable and falls back to Dinic otherwise.
    """

    def __init__(self, n_nodes: int):
        import maxflow as _maxflow

        self._maxflow = _maxflow
        self.n = n_nodes
        self.g = _maxflow.GraphFloat()
        self.ids = self.g.add_nodes(n_nodes)
        self._s = None
        self._t = None

    def add_edge(self, u: int, v: int, cap: float, rcap: float = 0.0) -> None:
        self.g.add_edge(int(u), int(v), float(cap), float(rcap))

    def add_edges_batch(self, u, v, cap) -> None:
        """Add many symmetric edges in one call."""
        self.g.add_edges(np.asarray(u, dtype=np.int32),
                         np.asarray(v, dtype=np.int32),
                         np.asarray(cap, dtype=np.float64),
                         np.asarray(cap, dtype=np.float64))

    def max_flow(self, s: int, t: int) -> float:
        self._s, self._t = int(s), int(t)
        # add_tedge, not mark_node: the latter only applies to grid graphs and
        # segfaults otherwise.
        self.g.add_tedge(self._s, float("inf"), 0.0)
        self.g.add_tedge(self._t, 0.0, float("inf"))
        return float(self.g.maxflow())

    def source_side(self, s: int) -> np.ndarray:
        # get_segment returns 0 for the source side and 1 for the sink side.
        get = self.g.get_segment
        return np.fromiter((get(i) == 0 for i in range(self.n)), dtype=bool,
                           count=self.n)


def solver(n_nodes: int):
    """Return the fastest available max-flow solver."""
    try:
        return PyMaxflowSolver(n_nodes)
    except Exception:
        return Dinic(n_nodes)
