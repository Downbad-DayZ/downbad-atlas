"""Road network between locations: which places connect, and the path each road takes over the land."""
import heapq
import math
import numpy as np
from .noise import slope_deg, box_blur, distance_cells
from .locations import SETTLEMENTS


def _edges(locs):
    n = len(locs)
    if n < 2:
        return []
    pts = np.array([[l["x"], l["z"]] for l in locs], dtype=np.float64)
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    in_tree = {0}
    edges = set()
    while len(in_tree) < n:  # minimum spanning tree: everything is reachable
        best = None
        for i in in_tree:
            for j in range(n):
                if j not in in_tree and (best is None or d[i, j] < best[0]):
                    best = (d[i, j], i, j)
        edges.add((min(best[1], best[2]), max(best[1], best[2])))
        in_tree.add(best[2])
    for i in range(n):  # a few loops so the network is not a pure tree
        if locs[i]["type"] in SETTLEMENTS or locs[i]["type"] in ("airfield", "port"):
            near = [j for j in np.argsort(d[i]) if j != i][:2]
            for j in near:
                if d[i, j] < 1.6 * np.sort(d[i])[1] + 1:
                    edges.add((min(i, int(j)), max(i, int(j))))
    return sorted(edges)


def _astar(cost, start, goal):
    """Cheapest path over the cost grid. Searches only a window around the two ends and works on plain
    lists, which is many times quicker than stepping through the whole map array cell by cell."""
    n = cost.shape[0]
    sx, sy = start
    gx, gy = goal
    span = max(abs(gx - sx), abs(gy - sy))
    for grow in (0.45, 1.2, None):  # widen the window only if no route was found inside it
        if grow is None:
            x0, y0, x1, y1 = 0, 0, n, n
        else:
            padc = int(span * grow) + 40
            x0, x1 = max(0, min(sx, gx) - padc), min(n, max(sx, gx) + padc + 1)
            y0, y1 = max(0, min(sy, gy) - padc), min(n, max(sy, gy) + padc + 1)
        w, hh = x1 - x0, y1 - y0
        sub = cost[y0:y1, x0:x1]
        c = sub.ravel().tolist()
        k = float(sub.min()) * 1.25  # leans toward the goal a little: far fewer cells looked at, route barely changes
        INF = float("inf")
        dist = [INF] * (w * hh)
        prev = [-1] * (w * hh)
        s_i, g_i = (sy - y0) * w + (sx - x0), (gy - y0) * w + (gx - x0)
        tx, ty = gx - x0, gy - y0
        dist[s_i] = 0.0
        pq = [(0.0, 0.0, s_i)]
        hyp, pop, push = math.hypot, heapq.heappop, heapq.heappush
        nb = ((1, 0, 0.5), (-1, 0, 0.5), (0, 1, 0.5), (0, -1, 0.5),
              (1, 1, 0.7071), (1, -1, 0.7071), (-1, 1, 0.7071), (-1, -1, 0.7071))
        while pq:
            _, g, i = pop(pq)
            if i == g_i:
                break
            if g > dist[i]:
                continue
            y, x = divmod(i, w)
            ci = c[i]
            for dx, dy, wt in nb:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < hh:
                    j = ny * w + nx
                    ng = g + wt * (c[j] + ci)
                    if ng < dist[j]:
                        dist[j] = ng
                        prev[j] = i
                        push(pq, (ng + k * hyp(tx - nx, ty - ny), ng, j))
        if dist[g_i] < INF:
            path = [g_i]
            while path[-1] != s_i:
                path.append(prev[path[-1]])
            return [(i % w + x0, i // w + y0) for i in path[::-1]]
    return None


def _smooth(pts, rounds=2):
    for _ in range(rounds):
        if len(pts) < 3:
            return pts
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            out.append((a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25))
            out.append((a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75))
        out.append(pts[-1])
        pts = out
    return pts


def build_roads(h, locs, size_m, log=print):
    """Returns a list of roads: {a, b, kind, points:[[x,z],...]} in world metres."""
    n = h.shape[0]
    cell = size_m / n
    step = max(1, int(round(20.0 / cell)))  # route on a ~20 m grid
    hc = h[::step, ::step]
    cc = cell * step
    m = hc.shape[0]
    slope = box_blur(slope_deg(hc, cc), 1)
    cost = 1.0 + (slope / 7.0) ** 2
    cost = np.where(hc < 0.6, 60.0 + np.clip(-hc, 0, 40), cost)  # water: only as a last resort (bridge)
    # A place that brings its own streets (copied from a finished map, or one of your own builds) is not somewhere
    # a connecting road should wander through: crossing it costs a lot, except right at the ends of its own roads.
    yy_, xx_ = np.mgrid[0:m, 0:m]
    wx_ = xx_ * cc
    wz_ = (m - 1 - yy_) * cc + (n - 1 - (m - 1) * step) * cell
    dear = np.ones((m, m), np.float64)
    for l in locs:
        if l.get("exits") and l.get("radius"):
            dear = np.where(np.hypot(wx_ - l["x"], wz_ - l["z"]) < 0.9 * float(l["radius"]), 7.0, dear)
    for l in locs:
        for ex, ez in (l.get("exits") or []):
            dear = np.where(np.hypot(wx_ - ex, wz_ - ez) < 45.0, 1.0, dear)
    cost = cost * dear
    roads = []
    road_cells = np.zeros((m, m), dtype=bool)
    for i, j in _edges(locs):
        a, b = locs[i], locs[j]
        def end(l, other):
            """Where a road meets this location: its middle, or for a copied place the road exit facing the other end."""
            ex = l.get("exits") or []
            if not ex:
                return (l["x"], l["z"]), (min(m - 1, l["_gx"] // step), min(m - 1, l["_gy"] // step))
            px, pz = min(ex, key=lambda e: (e[0] - other["x"]) ** 2 + (e[1] - other["z"]) ** 2)
            cx = int(np.clip(round(px / cc), 0, m - 1))
            cy_ = int(np.clip(round((m - 1) - (pz - (n - 1 - (m - 1) * step) * cell) / cc), 0, m - 1))
            return (px, pz), (cx, cy_)
        pa, s = end(a, b)
        pb, g = end(b, a)
        c = np.where(road_cells, cost * 0.35, cost)  # reuse existing roads where it makes sense
        path = _astar(c, s, g)
        if not path:
            continue
        # Where this route runs along a road that is already there, nothing new is laid: only its own stretches
        # become road, each joined to the old road at the cell where it leaves or meets it. (Laying the shared
        # part again put two roads on top of each other.)
        old = [bool(road_cells[y, x]) for x, y in path]
        for x, y in path:
            road_cells[y, x] = True
        main = a["type"] in ("city", "town", "airfield", "port") and b["type"] in ("city", "town", "airfield", "port")
        k = 0
        while k < len(path):
            if old[k]:
                k += 1
                continue
            e = k
            while e + 1 < len(path) and not old[e + 1]:
                e += 1
            lo, hi = max(k - 1, 0), min(e + 1, len(path) - 1)
            part = path[lo:hi + 1]
            k = e + 1
            if len(part) < 3:
                continue
            pts = _smooth([(x * cc, (m - 1 - y) * cc + (n - 1 - (m - 1) * step) * cell) for x, y in part[::2] + [part[-1]]])
            if lo == 0:
                pts[0] = pa
            if hi == len(path) - 1:
                pts[-1] = pb
            bridges = int(sum(1 for x, y in part if hc[y, x] < 0.6))
            roads.append(dict(a=a["id"], b=b["id"], kind="main" if main else "minor",
                              points=[[round(float(x), 1), round(float(z), 1)] for x, z in pts],
                              water_cells=bridges))
    # country tracks: reach into the parts of the map that no road goes near, so the whole map is connected
    land = (hc > 3.0) & (slope < 16)
    want = 9 if size_m <= 5120 else 26 if size_m <= 10240 else 40
    tracks = 0
    for _ in range(want * 3):
        if tracks >= want or not road_cells.any():
            break
        d = distance_cells(road_cells, max_d=90).astype(np.float64)
        d[~land] = -1
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        if d[y, x] < 13:  # nothing left that is more than ~260 m from a road
            break
        ry, rx = np.nonzero(road_cells)
        k = int(np.argmin((rx - x) ** 2 + (ry - y) ** 2))
        path = _astar(np.where(road_cells, cost * 0.35, cost), (int(rx[k]), int(ry[k])), (int(x), int(y)))
        land[max(0, y - 5):y + 6, max(0, x - 5):x + 6] = False
        if not path or len(path) < 8 or any(hc[py, px] < 0.6 for px, py in path):
            continue
        for px, py in path:
            road_cells[py, px] = True
        pts = _smooth([(px * cc, (m - 1 - py) * cc + (n - 1 - (m - 1) * step) * cell) for px, py in path[::2] + [path[-1]]])
        roads.append(dict(a="", b="", kind="track", points=[[round(float(px), 1), round(float(pz), 1)] for px, pz in pts], water_cells=0))
        tracks += 1
    log(f"Roads: {len(roads) - tracks} connections, {sum(1 for r in roads if r['kind'] == 'main')} main, plus {tracks} country tracks")
    return roads
