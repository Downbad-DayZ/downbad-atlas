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


def _astar(cost, start, goal, stop=None):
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
        stp = stop[y0:y1, x0:x1].ravel().tolist() if stop is not None else None
        dist = [INF] * (w * hh)
        prev = [-1] * (w * hh)
        done = [False] * (w * hh)
        s_i, g_i = (sy - y0) * w + (sx - x0), (gy - y0) * w + (gx - x0)
        tx, ty = gx - x0, gy - y0
        dist[s_i] = 0.0
        pq = [(0.0, 0.0, s_i)]
        hyp, pop, push = math.hypot, heapq.heappop, heapq.heappush
        nb = ((1, 0, 0.5), (-1, 0, 0.5), (0, 1, 0.5), (0, -1, 0.5),
              (1, 1, 0.7071), (1, -1, 0.7071), (-1, 1, 0.7071), (-1, -1, 0.7071))
        while pq:
            _, g, i = pop(pq)
            if i == g_i or (stp is not None and stp[i] and i != s_i):
                g_i = i               # an existing road was reached first: the new road ends there
                break
            if g > dist[i] or done[i]:
                continue
            done[i] = True            # each cell is settled once: a long route no longer re-opens the same cells over and over
            y, x = divmod(i, w)
            ci = c[i]
            for dx, dy, wt in nb:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < hh:
                    j = ny * w + nx
                    ng = g + wt * (c[j] + ci)
                    if ng < dist[j] and not done[j]:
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


RANK = {"city": 0, "town": 1, "airfield": 2, "port": 2, "industrial": 3, "military_base": 3, "village": 4,
        "castle": 5, "military_fob": 5, "camp": 6}


def build_roads(h, locs, size_m, log=print, lakes=None, streams=None):
    """Returns a list of roads: {a, b, kind, road, points:[[x,z],...]} in world metres.

    The network is laid out the way a real one grows. One highway runs the length of the land, past the cities and
    towns that lie along its way. Every other place gets one road of its own that runs to the nearest road already
    there (so roads branch off the highway, and smaller roads branch off those), sized to the place it serves. A few
    country tracks then reach into the empty corners."""
    n = h.shape[0]
    cell = size_m / n
    step = max(1, int(round(20.0 / cell)))  # route on a ~20 m grid
    hc = h[::step, ::step]
    cc = cell * step
    m = hc.shape[0]
    off = (n - 1 - (m - 1) * step) * cell
    slope = box_blur(slope_deg(hc, cc), 1)
    cost = 1.0 + (slope / 7.0) ** 2
    cost = np.where(hc < 0.6, 60.0 + np.clip(-hc, 0, 40), cost)  # water: only as a last resort (bridge)
    if lakes is not None and lakes.shape == h.shape:      # lakes in the hills: roads go round them
        cost = np.where(lakes[::step, ::step][:m, :m], 400.0, cost)
    if streams is not None and streams.shape == h.shape:  # streams: crossed where needed, never followed
        cost = np.where(streams[::step, ::step][:m, :m], cost + 12.0, cost)
    # A place that brings its own streets (copied from a finished map, or one of your own builds) is not somewhere
    # a connecting road should wander through: crossing it costs a lot, except right at the ends of its own roads.
    yy_, xx_ = np.mgrid[0:m, 0:m]
    wx_ = xx_ * cc
    wz_ = (m - 1 - yy_) * cc + off
    dear = np.ones((m, m), np.float64)
    for l in locs:
        if l.get("exits") and l.get("radius"):
            dear = np.where(np.hypot(wx_ - l["x"], wz_ - l["z"]) < 0.9 * float(l["radius"]), 7.0, dear)
    for l in locs:     # building spots: a road goes to its own spot, never across another one
        if str(l.get("id", "")).startswith("Y") and l.get("own"):
            d_ = np.hypot(wx_ - l["x"], wz_ - l["z"])
            r_ = float(l.get("radius") or 40)
            dear = np.where(d_ < r_ * 1.1, 9.0, np.where(d_ < r_ + 90.0, np.maximum(dear, 3.5), dear))
    for l in locs:
        for ex, ez in (l.get("exits") or []):
            dear = np.where(np.hypot(wx_ - ex, wz_ - ez) < 45.0, 1.0, dear)
    cost = cost * dear
    edge_c = np.minimum.reduce([xx_, yy_, m - 1 - xx_, m - 1 - yy_]) * cc    # keep off the very edge of the map
    cost = cost * np.where(edge_c < 200.0, 1.0 + 4.0 * (1.0 - edge_c / 200.0), 1.0)
    roads = []
    road_cells = np.zeros((m, m), dtype=bool)

    def to_cell(px, pz):
        return (int(np.clip(round(px / cc), 0, m - 1)), int(np.clip(round((m - 1) - (pz - off) / cc), 0, m - 1)))

    def to_world(x, y):
        return (x * cc, (m - 1 - y) * cc + off)

    def end(l, toward):
        """Where a road meets this location: its middle, or for a copied place the road exit facing `toward`."""
        ex = l.get("exits") or []
        if not ex:
            return (l["x"], l["z"]), (min(m - 1, l["_gx"] // step), min(m - 1, l["_gy"] // step))
        px, pz = min(ex, key=lambda e: (e[0] - toward[0]) ** 2 + (e[1] - toward[1]) ** 2)
        return (px, pz), to_cell(px, pz)

    def lay(path, pa, pb, a_id, b_id, kind, road, tier):
        """Adds the stretches of this route that are not road already. Returns how many cells were new."""
        old = [bool(road_cells[y, x]) for x, y in path]
        for x, y in path:
            road_cells[y, x] = True
        k = fresh = 0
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
            fresh += len(part)
            pts = _smooth([to_world(x, y) for x, y in part[::2] + [part[-1]]])
            if lo == 0 and pa is not None:
                pts[0] = pa
            if hi == len(path) - 1 and pb is not None:
                pts[-1] = pb
            roads.append(dict(a=a_id, b=b_id, kind=kind, road=road, tier=tier,
                              points=[[round(float(x), 1), round(float(z), 1)] for x, z in pts],
                              water_cells=int(sum(1 for x, y in part if hc[y, x] < 0.6))))
        return fresh

    # 1. the highway: from one end of the land to the other, past the cities and towns along the way
    served = set()
    land = hc > 2.0
    if land.sum() > 50:
        ly, lx = np.nonzero(land)
        P = np.stack([lx * cc, (m - 1 - ly) * cc + off], 1)
        mid = P.mean(0)
        _, _, vt = np.linalg.svd((P - mid)[:: max(1, len(P) // 20000)], full_matrices=False)
        u = vt[0]
        v = np.array([-u[1], u[0]])
        t = (P - mid) @ u
        inland = distance_cells(~land, max_d=40).astype(np.float64)[ly, lx]
        gentle = slope[ly, lx] < 12
        free = dear[ly, lx] <= 1.0

        def far_end(sel):
            score = np.where(sel & gentle & free, np.minimum(inland, 12.0) - 0.004 * np.abs((P - mid) @ v), -1e9)
            k = int(np.argmax(score))
            return (float(P[k, 0]), float(P[k, 1])), (int(lx[k]), int(ly[k]))
        lo_t, hi_t = np.percentile(t, 3.0), np.percentile(t, 97.0)
        A, B = far_end(t <= lo_t), far_end(t >= hi_t)
        corridor = max(900.0, 0.17 * float(hi_t - lo_t))
        stops = []
        for l in locs:
            if l["type"] in ("city", "town"):
                q = np.array([l["x"], l["z"]]) - mid
                tl, dl = float(q @ u), float(abs(q @ v))
                if lo_t < tl < hi_t and dl <= corridor * (1.6 if l["type"] == "city" else 1.0):
                    stops.append((tl, dl, l))
        stops.sort(key=lambda s_: s_[0])
        changed = True
        while changed and stops:                 # no doubling back: drop the stop that forces the sharpest turn
            changed = False
            chain = [np.array(A[0])] + [np.array([s_[2]["x"], s_[2]["z"]]) for s_ in stops] + [np.array(B[0])]
            worst, wk = 0.35, None               # cosine of the turn; below this is a turn sharper than about 70 degrees
            for k in range(1, len(chain) - 1):
                a_, b_ = chain[k] - chain[k - 1], chain[k + 1] - chain[k]
                cs = float(a_ @ b_) / (float(np.linalg.norm(a_) * np.linalg.norm(b_)) or 1.0)
                if cs < worst:
                    worst, wk = cs, k - 1
            if wk is not None:
                stops.pop(wk)
                changed = True
        nodes = [("", A[0], A[1], A[0], A[1])]
        for k, (_, _, l) in enumerate(stops):
            before = nodes[-1][3]
            after = (stops[k + 1][2]["x"], stops[k + 1][2]["z"]) if k + 1 < len(stops) else B[0]
            pin_, cin = end(l, before)
            pout, cout = end(l, after)
            nodes.append((l["id"], pin_, cin, pout, cout))
            served.add(l["id"])
        nodes.append(("", B[0], B[1], B[0], B[1]))
        length = 0
        for (ida, _, _, pa, ca), (idb, pb, cb, _, _) in zip(nodes[:-1], nodes[1:]):
            path = _astar(np.where(road_cells, cost * 0.35, cost), ca, cb)
            if path:
                length += lay(path, pa if ida else None, pb if idb else None, ida, idb, "main", "asf1", "highway")
        if length:
            log(f"Roads: one highway, {length * cc / 1000:.1f} km, runs the length of the land"
                + (" past " + ", ".join(s_[2]["name"] for s_ in stops) if stops else "") + ".")

    # 2. every other place: one road of its own to the nearest road there is, biggest places first
    def nearest_road(px, pz):
        ry, rx = np.nonzero(road_cells)
        if not len(rx):
            return None
        cx, cy = to_cell(px, pz)
        k = int(np.argmin((rx - cx) ** 2 + (ry - cy) ** 2))
        return int(rx[k]), int(ry[k])
    rest = sorted((l for l in locs if l["id"] not in served), key=lambda l: (RANK.get(l["type"], 4), l["id"]))
    links = 0
    for l in rest:
        g = nearest_road(l["x"], l["z"])
        if g is None:                             # no highway could be laid (tiny island): start the network here
            road_cells[min(m - 1, l["_gy"] // step), min(m - 1, l["_gx"] // step)] = True
            continue
        pa, s = end(l, to_world(*g))
        g = nearest_road(*pa) or g
        if (abs(g[0] - s[0]) <= 1 and abs(g[1] - s[1]) <= 1) or road_cells[s[1], s[0]]:
            continue                              # a road already passes its gate
        path = _astar(np.where(road_cells, cost * 0.35, cost), s, g, stop=road_cells)
        if not path:
            continue
        rank = RANK.get(l["type"], 4)
        kind, road = ("main", "asf2") if rank <= 2 else ("minor", "asf3") if rank <= 4 else ("minor", "grav")
        if lay(path, pa, None, l["id"], "", kind, road, "branch"):
            links += 1

    # 3. country tracks: reach into the parts of the map that no road goes near
    land = (hc > 3.0) & (slope < 16)
    want = 3 if size_m <= 5120 else 8 if size_m <= 10240 else 14
    tracks = 0
    for _ in range(want * 3):
        if tracks >= want or not road_cells.any():
            break
        d = distance_cells(road_cells, max_d=90).astype(np.float64)
        d[~land] = -1
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        if d[y, x] < 30:  # nothing left that is more than ~600 m from a road
            break
        path = _astar(np.where(road_cells, cost * 0.35, cost), (int(x), int(y)), nearest_road(*to_world(int(x), int(y))), stop=road_cells)
        land[max(0, y - 8):y + 9, max(0, x - 8):x + 9] = False
        if not path or len(path) < 8 or any(hc[py, px] < 0.6 for px, py in path):
            continue
        path = path[::-1]
        for px, py in path:
            road_cells[py, px] = True
        pts = _smooth([to_world(px, py) for px, py in path[::2] + [path[-1]]])
        roads.append(dict(a="", b="", kind="track", road="mud", tier="track",
                          points=[[round(float(px), 1), round(float(pz), 1)] for px, pz in pts], water_cells=0))
        tracks += 1
    log(f"Roads: {links} places joined by a road of their own, {sum(1 for r in roads if r['kind'] == 'main' and r.get('tier') != 'highway')} "
        f"of them main roads, plus {tracks} country tracks.")
    return roads
