"""Nearest-point lookups without scipy (the installed Atlas leaves scipy out to stay small).

Points are filed in square buckets; a lookup searches outward ring by ring until the nearest point found is
closer than anything an unsearched bucket could hold."""
import math

import numpy as np


class Points:
    def __init__(self, pts, bucket=None):
        P = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        self.P = P
        if bucket is None:
            span = float(np.ptp(P, axis=0).max()) if len(P) else 1.0
            bucket = max(2.0, span / max(1.0, math.sqrt(len(P) / 4.0)))
        self.b = float(bucket)
        self.cells = {}
        if len(P):
            k = np.floor(P / self.b).astype(np.int64)
            order = np.lexsort((k[:, 1], k[:, 0]))
            ks = k[order]
            brk = np.nonzero(np.any(np.diff(ks, axis=0) != 0, axis=1))[0] + 1
            for grp in np.split(order, brk):
                if len(grp):
                    self.cells[(int(k[grp[0], 0]), int(k[grp[0], 1]))] = grp
            self.kmin = k.min(0)
            self.kmax = k.max(0)

    def _one(self, x, y):
        cx, cy = int(math.floor(x / self.b)), int(math.floor(y / self.b))
        best_d, best_i = math.inf, -1
        reach = int(max(abs(cx - self.kmin[0]), abs(cx - self.kmax[0]), abs(cy - self.kmin[1]), abs(cy - self.kmax[1]))) + 1
        for r in range(0, reach + 1):
            if best_i >= 0 and (r - 1) * self.b > best_d:
                break
            for gx in range(cx - r, cx + r + 1):
                for gy in (range(cy - r, cy + r + 1) if gx in (cx - r, cx + r) else (cy - r, cy + r)):
                    idx = self.cells.get((gx, gy))
                    if idx is None:
                        continue
                    d = np.hypot(self.P[idx, 0] - x, self.P[idx, 1] - y)
                    j = int(np.argmin(d))
                    if d[j] < best_d:
                        best_d, best_i = float(d[j]), int(idx[j])
        return best_d, best_i

    def query(self, pts):
        """Distance to, and index of, the nearest point for one point (x, y) or an array of them."""
        Q = np.asarray(pts, dtype=np.float64)
        if Q.ndim == 1:
            return self._one(Q[0], Q[1])
        out = [self._one(x, y) for x, y in Q]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out], dtype=np.int64)

    def query_ball_point(self, pt, r):
        x, y = float(pt[0]), float(pt[1])
        got = []
        for gx in range(int(math.floor((x - r) / self.b)), int(math.floor((x + r) / self.b)) + 1):
            for gy in range(int(math.floor((y - r) / self.b)), int(math.floor((y + r) / self.b)) + 1):
                idx = self.cells.get((gx, gy))
                if idx is not None:
                    d = np.hypot(self.P[idx, 0] - x, self.P[idx, 1] - y)
                    got.extend(int(i) for i in idx[d <= r])
        return got
