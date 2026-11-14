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


class ScipySolver:
    """C implementation from scipy, with the same interface as Dinic.

    Chosen over PyMaxflow deliberately: scipy is BSD-3, is packaged in every
    distribution this project targets, and does the same work in C.  PyMaxflow
    is GPL-3, which would have made the combined program GPL, and it is not
    packaged, so a .deb could not have relied on it.

    Capacities are scaled to integers because scipy's implementation is an
    integer one; the quantisation (1/256 of a cost unit) is far below the
    differences the cut is choosing between.
    """

    SCALE = 256.0
    INF = 1_000_000

    def __init__(self, n_nodes: int):
        self.n = n_nodes
        self._u: list = []
        self._v: list = []
        self._c: list = []
        self._reach = np.zeros(n_nodes, dtype=bool)

    def add_edge(self, u: int, v: int, cap: float, rcap: float = 0.0) -> None:
        self._u.append(int(u)); self._v.append(int(v))
        self._c.append(float(cap))
        self._u.append(int(v)); self._v.append(int(u))
        self._c.append(float(rcap))

    def add_edges_batch(self, u, v, cap) -> None:
        u = np.asarray(u, dtype=np.int64); v = np.asarray(v, dtype=np.int64)
        c = np.asarray(cap, dtype=np.float64)
        self._u.extend(u.tolist()); self._v.extend(v.tolist()); self._c.extend(c.tolist())
        self._u.extend(v.tolist()); self._v.extend(u.tolist()); self._c.extend(c.tolist())

    def max_flow(self, s: int, t: int) -> float:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import breadth_first_order, maximum_flow

        caps = np.clip(np.asarray(self._c, dtype=np.float64) * self.SCALE,
                       0.0, float(self.INF)).astype(np.int32)
        graph = csr_matrix((caps, (self._u, self._v)), shape=(self.n, self.n))
        result = maximum_flow(graph, int(s), int(t))
        residual = (graph - result.flow).tocsr()
        # Source side of the cut: nodes reachable from the source over residual
        # capacity.  The traversal is done by scipy in C; an earlier Python
        # loop here was slower than the flow itself.
        residual.data = (residual.data > 0).astype(np.int8)
        residual.eliminate_zeros()
        order = breadth_first_order(residual, int(s), directed=True,
                                    return_predecessors=False)
        reach = np.zeros(self.n, dtype=bool)
        reach[order] = True
        self._reach = reach
        return float(result.flow_value) / self.SCALE

    def source_side(self, s: int) -> np.ndarray:
        return self._reach


def solver(n_nodes: int):
    """Return the fastest permissively licensed max-flow solver available."""
    try:
        import scipy  # noqa: F401
        return ScipySolver(n_nodes)
    except Exception:
        return Dinic(n_nodes)
