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
