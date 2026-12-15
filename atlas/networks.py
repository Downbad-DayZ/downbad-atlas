"""The networks that tie a region together, for maps with a region plan (region.py).

Planned on the land (pipeline.make_world):
  water()        mountain lakes in natural hollows above the sea, and streams that drain the hills along the real
                 drainage lines into the sea or a lake. Both are cut into the land before places are set out.
  after_roads()  the railway (port, industry, depot and towns, graded to a rail's gentle climb), the power grid
                 (power station, big pylons to a substation outside every town) and footpaths to the camps,
                 castles and viewpoints.

Laid as objects (populate):
  place()        pond squares for the lakes and stream pieces for the streams, the track, level crossings,
                 stations and signals, the pylons with their wires, the substations and the poles into town.

How the pieces fit was measured on real maps: rail bends turn 5 or 10 degrees over 25 m (10: 24.8 m ahead and
2.2 m to the side; 5: 24.9 m and 1.1 m), straights join every 25 m; big pylons stand 239 m apart with the wire
span centred between them 3 m above the pylon's base point; stream pieces are 24 m long; lakes are tiled with
overlapping 50 m pond squares at one water level, a couple of metres above the bed."""
import math
import numpy as np
from .noise import blur, slope_deg, box_blur, distance_cells, fbm, smoothstep


def _cell(spec, h):
    return spec["size_m"] / h.shape[0]


def _g(h, size_m, x, z):
    n = h.shape[0]
    c = size_m / n
    i = int(np.clip(x / c, 0, n - 1))
    j = int(np.clip((size_m - z) / c, 0, n - 1))
    return float(h[j, i])


def _resample(pts, step):
    P = np.asarray(pts, np.float64)
    if len(P) < 2:
        return P
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < step:
        return P[[0, -1]]
    t = np.arange(0.0, s[-1], step)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], axis=1)


def _smooth(P, passes=6, window=7):
    from .populate import _smooth_line
    return np.asarray(_smooth_line(P, passes=passes, window=window, edge_fix=True), np.float64)


def _route(h, size_m, a, b, cost, stop=None):
    """Cheapest path a -> b over a cost grid laid on the land at about 20 m. Returns world points or None."""
    from .roads import _astar
    n = h.shape[0]
    cell = size_m / n
    step = max(1, int(round(20.0 / cell)))
    m = cost.shape[0]
    cc = size_m / m

    def to_c(p):
        return (int(np.clip(p[0] / cc, 0, m - 1)), int(np.clip((size_m - p[1]) / cc, 0, m - 1)))
    path = _astar(cost, to_c(a), to_c(b), stop)
    if not path:
        return None
    return np.array([[(x + 0.5) * cc, size_m - (y + 0.5) * cc] for x, y in path], np.float64)


def _coarse(h, size_m, metres=20.0):
    n = h.shape[0]
    cell = size_m / n
    step = max(1, int(round(metres / cell)))
    hc = h[::step, ::step].astype(np.float32)
    return hc, size_m / hc.shape[0]


def _sites_mask(locs, m, size_m, grow=1.0):
    """1 inside every place's footprint on an m x m grid."""
    cc = size_m / m
    out = np.zeros((m, m), np.float32)
    yy, xx = np.mgrid[0:m, 0:m]
    wx, wz = (xx + 0.5) * cc, size_m - (yy + 0.5) * cc
    for l in locs:
        if "x" not in l:
            continue
        r = float(l.get("radius") or 100) * grow
        out[(wx - l["x"]) ** 2 + (wz - l["z"]) ** 2 < r * r] = 1.0
    return out


def _simplify(P, tol):
    """Douglas-Peucker: the fewest corners that stay within tol metres of the line."""
    P = np.asarray(P, np.float64)
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    L = math.hypot(*ab) or 1.0
    d = np.abs((P[:, 0] - a[0]) * ab[1] - (P[:, 1] - a[1]) * ab[0]) / L
    i = int(np.argmax(d))
    if d[i] <= tol:
        return np.array([a, b])
    left = _simplify(P[:i + 1], tol)
    right = _simplify(P[i:], tol)
    return np.vstack([left[:-1], right])


def _mst(pts):
    n = len(pts)
    if n < 2:
        return []
    P = np.asarray(pts, np.float64)
    d = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    inside = {0}
    out = []
    while len(inside) < n:
        best = None
        for i in inside:
            for j in range(n):
                if j not in inside and (best is None or d[i, j] < best[0]):
                    best = (d[i, j], i, j)
        out.append((best[1], best[2]))
        inside.add(best[2])
    return out


# =============================================================== water

def _flow(hc, land):
    """Water routed downhill on a coarse grid: (accumulated area, steepest-descent target index or -1)."""
    from .landform import _fill_hollows
    m = hc.shape[0]
    hs = _fill_hollows(hc.astype(np.float32), ~land, 7)
    p = np.pad(hs, 1, mode="edge")
    nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:], p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]])
    drop = hs[None] - nb
    drop[4:] /= 1.41421
    best = np.argmax(drop, axis=0)
    can = np.max(drop, axis=0) > 0
    dy = np.array([-1, 1, 0, 0, -1, -1, 1, 1])[best]
    dx = np.array([0, 0, -1, 1, -1, 1, -1, 1])[best]
    yy, xx = np.mgrid[0:m, 0:m]
    tgt = np.where(can, np.clip(yy + dy, 0, m - 1) * m + np.clip(xx + dx, 0, m - 1), -1).ravel()
    acc = np.ones(m * m, np.float32)
    lr = land.ravel()
    for i in np.argsort(hs, axis=None)[::-1]:
        t = tgt[i]
        if t >= 0 and lr[i]:
            acc[t] += acc[i]
    return acc.reshape(m, m), tgt


def water(h, spec, log=print):
    """Mountain lakes and streams, cut into the land. Fills spec["_lakes_hi"], spec["_streams"] and the region's
    keep-out mask (no place is set on water)."""
    from . import region as _region
    opt = _region.options(spec)
    spec["_lakes_hi"], spec["_streams"] = [], []
    if not opt.get("water"):
        return
    size_m = spec["size_m"]
    n = h.shape[0]
    cell = size_m / n
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 3301)
    wet = np.zeros((n, n), bool)
    yy, xx = np.mgrid[0:n, 0:n]
    land = h > 0.8
    to_sea = distance_cells(~land, max_d=int(np.clip(900 / cell, 8, 200))).astype(np.float32) * cell
    sl = slope_deg(np.maximum(h, 0), cell)

    # --- lakes: in the natural hollows of the hills, well above the sea
    k_lakes = int(np.clip(opt.get("lakes", 2), 0, 12))
    lake_scale = {"small": 0.6, "medium": 1.0, "large": 1.6}.get(str(opt.get("lake_size") or "medium"), 1.0)
    if k_lakes:
        hollow = blur(h, max(2, int(160 / cell)), 2) - h
        edge = np.minimum.reduce([xx, yy, n - 1 - xx, n - 1 - yy]) * cell
        score = hollow - blur(sl, 2, 1) * 0.6
        far = float(np.clip(size_m * 0.06, 250.0, 600.0))   # small maps: lakes may sit closer to the sea and the edge
        ok = land & (h > 12.0) & (to_sea > far) & (edge > far * 0.85)
        score = np.where(ok, score, -1e9)
        took = []
        tries = 0
        gy_, gx_ = np.gradient(blur(h, max(2, int(300 / cell)), 2))     # which way each valley runs
        while len(took) < k_lakes and tries < k_lakes * 40:
            tries += 1
            j, i = np.unravel_index(int(np.argmax(score)), score.shape)
            if score[j, i] < -1e8:
                break
            cx, cz = (i + 0.5) * cell, size_m - (j + 0.5) * cell
            r = float(rng.uniform(70, 170)) * (1.25 if size_m >= 15000 else 1.0) * lake_scale
            if to_sea[j, i] < r * 1.6 + 120.0 and to_sea[j, i] < 880.0:
                score[max(0, j - 2):j + 3, max(0, i - 2):i + 3] = -1e9   # too near the sea for a lake this big
                continue
            # a natural outline: stretched along the valley it lies in, with bays and points all round
            axis = float(np.arctan2(gx_[j, i], -gy_[j, i])) + np.pi / 2 if abs(gx_[j, i]) + abs(gy_[j, i]) > 1e-4 else rng.uniform(0, 3.14)
            stretch = float(rng.uniform(1.3, 2.4))
            # everything for this lake happens in a window of the map around it (fast on the biggest maps)
            R_ = int((r * 6.6 + 80.0) / cell) + 2
            y0, y1, x0, x1 = max(0, j - R_), min(n, j + R_ + 1), max(0, i - R_), min(n, i + R_ + 1)
            hw = h[y0:y1, x0:x1]
            dx_, dy_ = (xx[y0:y1, x0:x1] - i) * cell, (yy[y0:y1, x0:x1] - j) * cell
            u = dx_ * np.cos(axis) + dy_ * np.sin(axis)
            v = -dx_ * np.sin(axis) + dy_ * np.cos(axis)
            d = np.hypot(u / stretch ** 0.5, v * stretch ** 0.5)
            ang = np.arctan2(v, u)
            wob = np.ones_like(d)
            for kk in range(2, 9):
                wob += float(rng.uniform(0.03, 0.17)) / kk ** 0.55 * np.sin(kk * ang + rng.uniform(0, 6.3))
            wob = np.clip(wob, 0.55, 1.6)
            for _fit in range(5):     # a lake fits its hollow: on a slope it is made smaller, not cut deep into the hill
                rr = r * wob
                ring = (d > rr * 0.95) & (d < rr * 1.25)
                rim = float(np.percentile(hw[ring], 20)) if ring.any() else float(h[j, i])
                t = np.clip(d / rr, 0, 50.0)
                de = np.hypot(dx_, dy_)
                shore0 = t < 1.0
                r_far = float(de[shore0].max()) if shore0.any() else r
                # the water level sits just under the lowest ground around the lake, so on a slope the lake is simply
                # lower and smaller on its downhill side: no dam, and no water can show outside it
                outer = (t >= 1.0) & (de < r_far * 1.4 + 45.0)
                low = float(np.percentile(hw[outer], 1.5)) if outer.any() else rim
                level = max(min(rim - 1.6, low - 0.6), 6.0)
                hi_ = float(np.percentile(hw[outer], 60)) if outer.any() else level
                if hi_ - level < 18.0 or r < 55.0 * lake_scale:
                    break
                r *= 0.85
            depth = float(rng.uniform(3.0, 6.0))
            bed = level - 0.7 - depth * np.clip(1 - t * t, 0, 1)
            inside = t < 1.0
            hw[inside] = np.minimum(hw[inside], bed[inside])
            # a gentle shore: the ground rises from the water's edge instead of standing as a cut wall
            shore = (t >= 1.0) & (t < 2.6)
            q_ = t[shore] - 1.0
            cap_ = level + 0.45 + q_ * rr[shore] * 0.22 + q_ * q_ * rr[shore] * 0.4
            fade_ = 1.0 - smoothstep(0.5, 1.6, q_)          # the cut eases out to nothing: no edge, no ring
            hs_ = hw[shore]
            hw[shore] = np.where(hs_ > cap_, hs_ - (hs_ - cap_) * fade_, hs_)
            # and never lower than just above the water right at the edge
            lip = (t >= 1.0) & (t < 1.25)
            hw[lip] = np.maximum(hw[lip], level + 0.35)
            wet[y0:y1, x0:x1] |= t < 1.15
            took.append(dict(x=round(cx, 1), z=round(cz, 1), r=round(max(r, r_far), 1), level=round(level, 2)))
            gap_ = max(r * 4.5, min(1500.0, size_m / (1.2 * k_lakes ** 0.5 + 1.0)))
            G_ = int(gap_ / cell) + 2
            gy0, gy1, gx0, gx1 = max(0, j - G_), min(n, j + G_ + 1), max(0, i - G_), min(n, i + G_ + 1)
            # (the outline's own stretch counts too: measured the same way as the lake's shape)
            dd_ = np.hypot((xx[gy0:gy1, gx0:gx1] - i) * cell, (yy[gy0:gy1, gx0:gx1] - j) * cell)
            score[gy0:gy1, gx0:gx1][dd_ < gap_] = -1e9
        spec["_lakes_hi"] = took

    # --- streams: down the real drainage lines, from the hills to the sea or a lake
    k_streams = int(np.clip(opt.get("streams", 3), 0, 12))
    if k_streams:
        hc, cc = _coarse(h, size_m, 40.0 if size_m > 11000 else 20.0)    # big maps: a coarser drainage grid is plenty
        m = hc.shape[0]
        landc = hc > 0.8
        acc, tgt = _flow(hc, landc)
        thr = max(40.0, float(np.percentile(acc[landc], 99.0)) if landc.any() else 40.0)
        used = np.zeros(m * m, bool)
        lines = []
        # sources: cells just over the threshold, highest first
        src = np.argwhere((acc >= thr * 0.3) & (acc < thr * 2.2) & landc)
        order = np.argsort(-hc[src[:, 0], src[:, 1]])
        st_ = max(1, int(round(cc / cell)))
        lakec = wet[::st_, ::st_][:m, :m]      # the lakes made above, on the same coarse grid
        for s_i in order:
            j0, i0 = src[s_i]
            k = j0 * m + i0
            path = []
            guard = 0
            ends_well = False     # a stream must end somewhere water can go, never stop dead in a field
            while k >= 0 and guard < 4 * m:
                guard += 1
                if used[k] and path:
                    path.append(k)        # joins a stream already there
                    ends_well = True
                    break
                path.append(k)
                j, i = divmod(k, m)
                if not landc[j, i] or (lakec[j, i] and len(path) > 3):
                    ends_well = True
                    break          # reached the sea or a lake
                if min(i, j, m - 1 - i, m - 1 - j) < 8:
                    # near the map's edge: run straight out across it rather than along the border
                    e_ = int(np.argmin([i, j, m - 1 - i, m - 1 - j]))
                    while 0 < i < m - 1 and 0 < j < m - 1:
                        i, j = (i - 1, j) if e_ == 0 else (i, j - 1) if e_ == 1 else (i + 1, j) if e_ == 2 else (i, j + 1)
                        path.append(j * m + i)
                    ends_well = True
                    break
                k = int(tgt[k])
            if not ends_well or len(path) * cc < min(1000.0, size_m * 0.1):
                continue
            used[path] = True
            P = np.array([[(p % m + 0.5) * cc, size_m - (p // m + 0.5) * cc] for p in path])
            lines.append(P)
            if len(lines) >= k_streams:
                break
        made = []
        for P in lines:
            P = _smooth(P, passes=3, window=5)
            Q = _resample(P, 6.0)
            if len(Q) < 10:
                continue
            gi = np.clip((Q[:, 0] / cell).astype(int), 0, n - 1)
            gj = np.clip(((size_m - Q[:, 1]) / cell).astype(int), 0, n - 1)
            g = h[gj, gi].astype(np.float64)
            # the water only ever runs downhill: 1 m below the ground, never higher than upstream
            wl = g - 1.0
            wl = np.minimum.accumulate(wl)
            k_ = 9
            if len(wl) > k_:
                pad = np.concatenate([np.repeat(wl[:1], k_), wl, np.repeat(wl[-1:], k_)])
                wl = np.minimum(np.convolve(pad, np.ones(2 * k_ + 1) / (2 * k_ + 1), "valid"), wl)
                wl = np.minimum.accumulate(wl)
            end = len(Q)
            for e in range(len(Q)):
                if g[e] <= 0.3:          # reached the sea
                    end = e + 1
                    break
            Q, wl = Q[:end], wl[:end]
            if len(Q) < 10:
                continue
            # cut the channel: a bed under the water wide enough that the land cannot rise over the water anywhere
            # across the stream piece (at least a couple of height squares), banks rising gently beyond it.
            # Distances are measured from the stream's own line, not from the nearest square.
            bedw = max(4.5, 0.65 * cell)
            for (x, z), w in zip(Q, wl):
                i, j = int(x / cell), int((size_m - z) / cell)
                rad = int((bedw + 16) / cell) + 1
                x0, x1, y0, y1 = max(0, i - rad), min(n, i + rad + 1), max(0, j - rad), min(n, j + rad + 1)
                if x0 >= x1 or y0 >= y1:
                    continue
                d = np.hypot((xx[y0:y1, x0:x1] + 0.5) * cell - x, size_m - (yy[y0:y1, x0:x1] + 0.5) * cell - z)
                prof = np.where(d < bedw, w - 0.8, w + 0.25 + (d - bedw) * 0.4)
                sub = h[y0:y1, x0:x1]
                cut = (d < bedw + 16) & (sub > prof)
                sub[cut] = prof[cut]
                wet[y0:y1, x0:x1] |= d < bedw + 5
            made.append(dict(points=[[round(float(a), 1), round(float(b), 1)] for a, b in Q],
                             level=[round(float(v), 2) for v in wl]))
        spec["_streams"] = made
    _region.WET["mask"] = wet
    spec["_wetmask"] = wet
    if spec["_lakes_hi"] or spec["_streams"]:
        km = sum(float(np.hypot(*np.diff(np.asarray(s["points"]), axis=0).T).sum()) for s in spec["_streams"]) / 1000
        log(f"Water: {len(spec['_lakes_hi'])} lake{'s' if len(spec['_lakes_hi']) != 1 else ''} in the hills "
            f"and {len(spec['_streams'])} stream{'s' if len(spec['_streams']) != 1 else ''} ({km:.1f} km) running down to the sea.")


# =============================================================== rail, power, trails

RAIL_JOBS = ("rail", "harbour", "mine", "sawmill", "factory", "power")


def after_roads(h, spec, locs, rds, log=print):
    from . import region as _region
    opt = _region.options(spec)
    spec["_rail"], spec["_power"] = None, None
    if opt.get("rail"):
        _rail_plan(h, spec, locs, rds, log)
    if opt.get("power"):
        _power_plan(h, spec, locs, log)
    if opt.get("trails"):
        _trails(h, spec, locs, rds, log)


def _rail_plan(h, spec, locs, rds, log):
    """A trunk line through the depot, the port and the main towns, the way railways are built, then a few
    short spurs off it to the industry that needs a railway (mines, sawmills, factories, the power station)."""
    size_m = spec["size_m"]
    placed = [l for l in locs if "x" in l]
    key = [l for l in placed if l.get("job") == "rail"] + [l for l in placed if l.get("job") == "harbour" or l.get("type") == "port"] \
        + [l for l in placed if l.get("type") == "city"] + [l for l in placed if l.get("type") == "town"]
    seen, trunk_pool = set(), []
    for l in key:
        if id(l) not in seen:
            seen.add(id(l)); trunk_pool.append(l)
    n_trunk = 2 + int(size_m // 5000)
    if len(trunk_pool) < 2:
        return
    # trunk stops: the depot, the port, the city, then towns (in that order of need), visited nearest-first
    stops = [trunk_pool[0]]
    rest = trunk_pool[1:n_trunk]
    while rest and len(stops) < n_trunk:
        nxt = min(rest, key=lambda l: math.hypot(l["x"] - stops[-1]["x"], l["z"] - stops[-1]["z"]))
        stops.append(nxt); rest.remove(nxt)
    hc, cc = _coarse(h, size_m)
    m = hc.shape[0]
    sl = box_blur(slope_deg(hc, cc), 1)
    cost = 1.0 + (sl / 1.8) ** 2 * 3.0
    cost = np.where(hc < 0.8, 600.0, cost)                       # no railway over the sea
    if spec.get("_wetmask") is not None:
        f_ = max(1, h.shape[0] // m)
        cost = cost + np.asarray(spec["_wetmask"])[::f_, ::f_][:m, :m] * 25.0
    inside = _sites_mask(locs, m, size_m, grow=0.85)
    lines, laid = [], np.zeros((m, m), bool)

    def mark(P):
        for x, z in P:
            laid[int(np.clip((size_m - z) / cc, 0, m - 1)), int(np.clip(x / cc, 0, m - 1))] = True

    def run(la, target_pt, lb=None, stop=None):
        own = _sites_mask([la] + ([lb] if lb else []), m, size_m, grow=0.85)
        c = np.maximum(cost + (inside - own).clip(0, 1) * 120.0, 0.4)
        P = _route(h, size_m, (la["x"], la["z"]), target_pt, c, stop)
        if P is None or len(P) < 4:
            return None
        keep = np.hypot(P[:, 0] - la["x"], P[:, 1] - la["z"]) > float(la.get("radius") or 100) * 0.9
        if lb is not None:
            keep &= np.hypot(P[:, 0] - lb["x"], P[:, 1] - lb["z"]) > float(lb.get("radius") or 100) * 0.9
        if keep.sum() < 4:
            return None
        idx = np.nonzero(keep)[0]
        P = _smooth(P[idx[0]:idx[-1] + 1], passes=8, window=11)    # a railway bends gently
        return P
    for k_, (la, lb) in enumerate(zip(stops[:-1], stops[1:])):
        if k_ == 0:
            P = run(la, (lb["x"], lb["z"]), lb)
        else:
            # every later stop is joined from its own end to the nearest track already laid, so no stretch of
            # line is laid twice
            P = run(lb, (la["x"], la["z"]), None, laid)
        if P is not None:
            mark(P)
            lines.append(dict(points=P, a=la.get("name") if k_ == 0 else lb.get("name"), b=lb.get("name") if k_ == 0 else None))
    # spurs to the industry that needs the railway, if it is not too far from the trunk
    if lines:
        spur_jobs = ("mine", "sawmill", "power", "factory")
        cands = [l for l in placed if l.get("job") in spur_jobs and l not in stops]
        allP = np.vstack([l["points"] for l in lines])
        cands.sort(key=lambda l: float(np.hypot(allP[:, 0] - l["x"], allP[:, 1] - l["z"]).min()))
        for l in cands[:1 + int(size_m // 7000)]:
            d = np.hypot(allP[:, 0] - l["x"], allP[:, 1] - l["z"])
            k = int(np.argmin(d))
            if d[k] > 2600 or d[k] < float(l.get("radius") or 100) * 1.2:
                continue
            P = run(l, tuple(allP[k]), None, laid)
            if P is not None and len(P) >= 4:
                mark(P)
                lines.append(dict(points=P, a=l.get("name"), b=None))
                allP = np.vstack([allP, P])
    nodes = stops
    if not lines:
        return
    from .terrain import grade_highways
    grade_highways(h, size_m, [np.asarray(_resample(l["points"], 4.0)) for l in lines], lambda s: None,
                   half_w=5.5, skirt=30.0, max_grade=0.025)
    # level crossings: wherever a road line actually crosses the track line
    crossings = []

    def _hit(p, q, r_, s_):
        d = (q[0] - p[0]) * (s_[1] - r_[1]) - (q[1] - p[1]) * (s_[0] - r_[0])
        if abs(d) < 1e-9:
            return None
        t = ((r_[0] - p[0]) * (s_[1] - r_[1]) - (r_[1] - p[1]) * (s_[0] - r_[0])) / d
        u = ((r_[0] - p[0]) * (q[1] - p[1]) - (r_[1] - p[1]) * (q[0] - p[0])) / d
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) if 0 <= t <= 1 and 0 <= u <= 1 else None
    for l in lines:
        R = _resample(l["points"], 8.0)
        for r in rds or []:
            Pr = np.asarray(r.get("points") or [], np.float64)
            if len(Pr) < 2:
                continue
            for a0, a1 in zip(R[:-1], R[1:]):
                lo = np.minimum(a0, a1) - 30; hi = np.maximum(a0, a1) + 30
                near = np.nonzero((Pr[:, 0] > lo[0]) & (Pr[:, 0] < hi[0]) & (Pr[:, 1] > lo[1]) & (Pr[:, 1] < hi[1]))[0]
                for q in near:
                    if q + 1 >= len(Pr):
                        continue
                    hit = _hit(a0, a1, Pr[q], Pr[q + 1])
                    if hit is not None:
                        nb = Pr[q + 1] - Pr[q]
                        crossings.append((float(hit[0]), float(hit[1]), math.degrees(math.atan2(nb[0], nb[1]))))
    # merge crossings closer than 40 m
    merged = []
    for c in crossings:
        if all(math.hypot(c[0] - o[0], c[1] - o[1]) > 40 for o in merged):
            merged.append(c)
    # stations at the edge of the towns and cities the line serves
    stations = []
    for l in lines:
        for nm in (l["a"], l["b"]):
            lo = next((x for x in locs if x.get("name") == nm), None)
            if lo is None or lo.get("type") not in ("city", "town") or any(s[3] == nm for s in stations):
                continue
            P = np.asarray(l["points"])
            d = np.hypot(P[:, 0] - lo["x"], P[:, 1] - lo["z"])
            k = int(np.argmin(d))
            nb = P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)]
            stations.append((float(P[k, 0]), float(P[k, 1]), math.degrees(math.atan2(nb[0], nb[1])), nm))
    spec["_rail"] = dict(lines=[[[round(float(x), 1), round(float(z), 1)] for x, z in l["points"]] for l in lines],
                         crossings=[[round(a, 1), round(b, 1), round(c, 1)] for a, b, c in merged],
                         stations=[[round(a, 1), round(b, 1), round(c, 1), s] for a, b, c, s in stations])
    km = sum(float(np.hypot(*np.diff(l["points"], axis=0).T).sum()) for l in lines) / 1000
    log(f"Railway: {km:.1f} km of track joining {len(nodes)} places, {len(merged)} level crossings, {len(stations)} stations.")


def _power_plan(h, spec, locs, log):
    size_m = spec["size_m"]
    stations = [l for l in locs if l.get("job") == "power" and "x" in l]
    towns = [l for l in locs if l.get("type") in ("city", "town") and "x" in l]
    if not stations or not towns:
        return
    hc, cc = _coarse(h, size_m)
    m = hc.shape[0]
    sl = box_blur(slope_deg(hc, cc), 1)
    cost = 1.0 + (sl / 9.0) ** 2
    cost = np.where(hc < 0.8, 300.0, cost)
    inside = _sites_mask(locs, m, size_m, grow=1.05)
    cost = cost + inside * 80.0
    if spec.get("_wetmask") is not None:
        f = max(1, h.shape[0] // m)
        cost = cost + np.asarray(spec["_wetmask"])[::f, ::f][:m, :m] * 8.0
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 4401)
    subs = []
    for t in towns:
        st = min(stations, key=lambda s: math.hypot(s["x"] - t["x"], s["z"] - t["z"]))
        ang = math.atan2(st["x"] - t["x"], st["z"] - t["z"]) + float(rng.uniform(-0.6, 0.6))
        best = None
        for extra in (140, 200, 260, 330):
            for da in (0, 0.35, -0.35, 0.7, -0.7):
                r = float(t.get("radius") or 150) + extra
                x, z = t["x"] + math.sin(ang + da) * r, t["z"] + math.cos(ang + da) * r
                if not (60 < x < size_m - 60 and 60 < z < size_m - 60):
                    continue
                g = _g(h, size_m, x, z)
                i, j = int(x / cc), int((size_m - z) / cc)
                if g < 2.0 or inside[min(j, m - 1), min(i, m - 1)] > 0:
                    continue
                s = float(sl[min(j, m - 1), min(i, m - 1)])
                if best is None or s < best[0]:
                    best = (s, x, z)
            if best and best[0] < 7:
                break
        if best:
            subs.append(dict(x=round(best[1], 1), z=round(best[2], 1), town=t.get("name"),
                             yaw=round(math.degrees(ang), 1), tx=t["x"], tz=t["z"], tr=float(t.get("radius") or 150)))
    if not subs:
        return
    nodes = [(s["x"], s["z"]) for s in stations] + [(s["x"], s["z"]) for s in subs]
    # stations first in the tree, so every substation hangs off a station
    lines = []
    for a, b in _mst(nodes):
        P = _route(h, size_m, nodes[a], nodes[b], cost)
        if P is None or len(P) < 2:
            continue
        P = np.vstack([[nodes[a]], P, [nodes[b]]])
        lines.append(_simplify(P, 90.0))
    towers, spans = [], []
    for L in lines:
        pts = []
        for p0, p1 in zip(L[:-1], L[1:]):
            d = math.hypot(*(p1 - p0))
            k = max(1, int(round(d / 239.0)))
            for s in range(k):
                pts.append(p0 + (p1 - p0) * s / k)
        pts.append(L[-1])
        for i, p in enumerate(pts):
            a = pts[max(i - 1, 0)]; b = pts[min(i + 1, len(pts) - 1)]
            yaw = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
            towers.append([round(float(p[0]), 1), round(float(p[1]), 1), round(yaw, 1)])
            if i:
                spans.append([round(float(pts[i - 1][0]), 1), round(float(pts[i - 1][1]), 1), round(float(p[0]), 1), round(float(p[1]), 1)])
    spec["_power"] = dict(towers=towers, spans=spans, subs=subs, stations=[[s["x"], s["z"]] for s in stations])
    km = sum(math.hypot(s[2] - s[0], s[3] - s[1]) for s in spans) / 1000
    log(f"Power: {len(stations)} power station{'s' if len(stations) > 1 else ''}, {len(towers)} pylons over {km:.1f} km "
        f"to {len(subs)} substations, one outside every town and city.")


TRAIL_TYPES = ("camp", "castle")


def _trails(h, spec, locs, rds, log):
    """Footpaths worn into the ground from the camps, castles and a few viewpoints to the nearest road."""
    size_m = spec["size_m"]
    road_pts = np.vstack([np.asarray(r["points"], np.float64) for r in rds or [] if len(r.get("points") or []) >= 2]) if rds else None
    if road_pts is None or not len(road_pts):
        return
    hc, cc = _coarse(h, size_m)
    m = hc.shape[0]
    sl = box_blur(slope_deg(hc, cc), 1)
    cost = 1.0 + (sl / 14.0) ** 2
    cost = np.where(hc < 0.8, 500.0, cost)
    starts = [(l["x"], l["z"]) for l in locs if (l.get("type") in TRAIL_TYPES or l.get("job") == "logging") and "x" in l]
    # viewpoints: the highest ground away from places
    hp = np.where(hc > 0.8, hc, -1e9)
    for _ in range(3):
        j, i = np.unravel_index(int(np.argmax(hp)), hp.shape)
        if hp[j, i] < 30:
            break
        starts.append(((i + 0.5) * cc, size_m - (j + 0.5) * cc))
        yy, xx = np.mgrid[0:m, 0:m]
        hp[np.hypot(yy - j, xx - i) * cc < 1500] = -1e9
    paint = []
    made = 0
    for sx, sz in starts:
        d = np.hypot(road_pts[:, 0] - sx, road_pts[:, 1] - sz)
        k = int(np.argmin(d))
        if d[k] < 60 or d[k] > 2500:
            continue
        P = _route(h, size_m, (sx, sz), tuple(road_pts[k]), cost)
        if P is None or len(P) < 3:
            continue
        P = _resample(_smooth(P, passes=2, window=3), 1.6)
        rng = np.random.default_rng(int(sx * 7 + sz))
        paint += [("dirt", float(x + rng.normal(0, 0.25)), float(z + rng.normal(0, 0.25)), 1.25, -1) for x, z in P]
        made += 1
    if paint:
        spec["paint"] = list(spec.get("paint") or []) + paint
        spec["_trails"] = made
        log(f"Trails: {made} footpaths worn from camps, castles and viewpoints to the nearest road.")


# =============================================================== the objects

def _put(objs, model, x, y, z, yaw, pitch=0.0, scale=1.0, tag="network"):
    """A model whose middle (as the game stores positions) goes exactly at x, y, z."""
    from . import edits as _ed
    objs.mats.append(_ed.matrix([x, y, z], [yaw, pitch, 0.0], scale))
    objs.names.append(model["p"])
    objs.tags.append(tag)


def _first(cat, *stems):
    for s in stems:
        m = cat.by_stem.get(s)
        if m is not None:
            return m
    return None


RAIL_PIECES = (   # stem, ahead, to the side, turn (positive: to the right), measured on real maps
    ("rail_tracke_25", 25.0, 0.0, 0.0), ("rail_tracke_l25_5", 24.92, -1.11, -5.03), ("rail_tracke_r25_5", 24.92, 1.13, 5.03),
    ("rail_tracke_l25_10", 24.83, -2.17, -10.0), ("rail_tracke_r25_10", 24.83, 2.16, 9.96),
)


def place(objs, cat, occ, spec, rng, log, locs=()):
    """Lays the planned networks as objects (called by populate after the places)."""
    made = dict(ponds=0, stream=0, rail=0, crossings=0, stations=0, pylons=0, wires=0, subs=0, poles=0)
    size_m = objs.size_m
    # ---- lakes: overlapping pond squares at the lake's level, edges hidden under the banks
    # (pond_50x50 first: it is built around its middle. Livonia's enoch_50x50 has its corner at the origin, so
    # each square landed 25 m off: half the lake dry and water spilling over the land beside it)
    pond = _first(cat, "pond_50x50", "lake_50x50", "enoch_50x50", "enoch_50x50_clear")
    for lk in spec.get("_lakes_hi") or []:
        if pond is None:
            break
        sy = pond["max"][1] - pond["min"][1]
        r = lk["r"] * 1.3
        step = 40.0
        k = int(math.ceil(r / step))
        for a in range(-k, k + 1):
            for b in range(-k, k + 1):
                x, z = lk["x"] + a * step, lk["z"] + b * step
                if math.hypot(a * step, b * step) > r + 10:
                    continue
                if float(objs.ground(x, z)) > lk["level"] + 1.2:
                    continue        # dry land all over this square
                _put(objs, pond, x, lk["level"] - sy / 2, z, 0.0, tag="water")
                made["ponds"] += 1
        occ.mark_disc(lk["x"], lk["z"], lk["r"] * 1.12)
    # ---- streams: 24 m stream pieces along the channel, tipped to the fall of the water
    piece = _first(cat, "stream_14_24", "river_24_24")
    stones = [m for m in (_first(cat, "stones_moss_group_1"), _first(cat, "stones_sand_group_1"), _first(cat, "stones_leaf_bar"),
                          _first(cat, "stones_moss_bar")) if m is not None]
    for st in spec.get("_streams") or []:
        if piece is None:
            break
        P = np.asarray(st["points"], np.float64)
        W = np.asarray(st["level"], np.float64)
        sy = piece["max"][1] - piece["min"][1]
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        for t in np.arange(12.0, s[-1] - 12.0, 23.0):
            x, z = np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])
            w0, w1 = np.interp(t - 12, s, W), np.interp(t + 12, s, W)
            xa, za = np.interp(t - 12, s, P[:, 0]), np.interp(t - 12, s, P[:, 1])
            xb, zb = np.interp(t + 12, s, P[:, 0]), np.interp(t + 12, s, P[:, 1])
            if occ.taken(float(x), float(z), 1.0):
                continue            # under a road or a place: the stream runs through a culvert there
            if float(objs.ground(x, z)) > (w0 + w1) / 2 + 0.3:
                continue            # a road bank was built over it later: no water piece buried in the ground
            yaw = math.degrees(math.atan2(xb - xa, zb - za))
            pitch = math.degrees(math.atan2(w1 - w0, 24.0))
            _put(objs, piece, float(x), float((w0 + w1) / 2) - sy / 2, float(z), yaw, pitch, tag="water")
            made["stream"] += 1
            if stones and rng.random() < 0.18:
                m = stones[int(rng.integers(0, len(stones)))]
                side = 5.5 if rng.random() < 0.5 else -5.5
                t_ = math.radians(yaw)
                objs.add(m, float(x + math.cos(t_) * side), float(z - math.sin(t_) * side), float(yaw), tag="water", sink=0.2)
        for x, z in P[::3]:
            occ.mark_disc(float(x), float(z), 6.0)
    # ---- railway
    rail = spec.get("_rail") or {}
    pieces = [(cat.by_stem.get(sname), a, sd, tn) for sname, a, sd, tn in RAIL_PIECES]
    pieces = [p for p in pieces if p[0] is not None]
    xblock = _first(cat, "rail_crossing_block_25")
    barrier = _first(cat, "rail_crossing_barrier")
    signal = _first(cat, "rail_signals")
    crossings = [tuple(c) for c in rail.get("crossings") or []]
    if pieces:
        for line in rail.get("lines") or []:
            made["rail"] += _lay_rail(objs, occ, np.asarray(line, np.float64), pieces, xblock, crossings, signal)
        for cx, cz, rh in crossings:
            if barrier is None:
                continue
            t = math.radians(rh)
            fx, fz, rx, rz = math.sin(t), math.cos(t), math.cos(t), -math.sin(t)
            for along, side in ((-8.0, 4.5), (8.0, -4.5)):
                objs.add(barrier, cx + fx * along + rx * side, cz + fz * along + rz * side, rh + (0 if along < 0 else 180), tag="network")
            made["crossings"] += 1
        st_big, st_small = _first(cat, "rail_station_big"), _first(cat, "rail_station_small")
        plat = _first(cat, "rail_platform_segment")
        for sx, sz, yaw, nm in rail.get("stations") or []:
            mdl = st_small or st_big
            if mdl is None:
                break
            t = math.radians(yaw)
            rx, rz = math.cos(t), -math.sin(t)
            for side in (1.0, -1.0):
                bx, bz = sx + rx * 15.0 * side, sz + rz * 15.0 * side
                if not occ.taken(bx, bz, 6.0) and float(objs.ground(bx, bz)) > 1.0:
                    objs.add(mdl, bx, bz, yaw + (90.0 if side > 0 else -90.0), tag="network")
                    occ.mark_disc(bx, bz, 9.0)
                    if plat is not None:
                        fx, fz = math.sin(t), math.cos(t)
                        for q in range(-3, 4):
                            px = sx + rx * 6.6 * side + fx * q * 6.6
                            pz = sz + rz * 6.6 * side + fz * q * 6.6
                            objs.add(plat, px, pz, yaw, tag="network")
                    made["stations"] += 1
                    break
    # ---- power: pylons, wires, substations, poles into town
    pw = spec.get("_power") or {}
    tower = _first(cat, "power_vhv_tower")
    wire, wire_short = _first(cat, "power_vhv_wires_direct"), _first(cat, "power_vhv_wires_direct_short")
    if tower is not None:
        placed = {}
        for x, z, yaw in pw.get("towers") or []:
            key = (round(x), round(z))
            if key in placed:
                continue
            objs.add(tower, x, z, yaw, tag="network")
            placed[key] = objs.mats[-1][10]
            occ.mark_disc(x, z, 9.0)
            made["pylons"] += 1
        for x0, z0, x1, z1 in pw.get("spans") or []:
            if wire is None:
                break
            y0 = placed.get((round(x0), round(z0)))
            y1 = placed.get((round(x1), round(z1)))
            if y0 is None or y1 is None:
                continue
            span = math.hypot(x1 - x0, z1 - z0)
            if span < 30:
                continue
            mdl = wire_short if (span < 215 and wire_short is not None) else wire
            base = 198.6 * 0.96 if mdl is wire_short else 239.0
            yaw = math.degrees(math.atan2(x1 - x0, z1 - z0))
            pitch = math.degrees(math.atan2(y1 - y0, span))
            _put(objs, mdl, (x0 + x1) / 2, (y0 + y1) / 2 + 3.0, (z0 + z1) / 2, yaw, pitch, span / base, tag="network")
            made["wires"] += 1
    sub_m = _first(cat, "power_transformerstation_big", "power_transformer_build")
    small_tr = _first(cat, "power_transformer_build", "power_transformer_small")
    pole = _first(cat, "power_pole_wood2", "power_pole_conc3", "power_pole_wood1")
    for s in pw.get("subs") or []:
        if sub_m is not None:
            objs.add(sub_m, s["x"], s["z"], s["yaw"], tag="network")
            occ.mark_disc(s["x"], s["z"], 14.0)
            made["subs"] += 1
            if small_tr is not None:
                t = math.radians(s["yaw"])
                objs.add(small_tr, s["x"] + math.cos(t) * 14, s["z"] - math.sin(t) * 14, s["yaw"], tag="network")
        if pole is not None:       # a line of poles from the substation to the edge of its town
            dx, dz = s["tx"] - s["x"], s["tz"] - s["z"]
            d = math.hypot(dx, dz) or 1.0
            yaw = math.degrees(math.atan2(dx, dz))
            for t_ in np.arange(30.0, max(30.0, d - s["tr"] * 0.85), 40.0):
                px, pz = s["x"] + dx / d * t_, s["z"] + dz / d * t_
                if occ.taken(px, pz, 1.0) or float(objs.ground(px, pz)) < 1.0:
                    continue
                objs.add(pole, px, pz, yaw, tag="network", sink=0.15)
                occ.mark_disc(px, pz, 2.0)
                made["poles"] += 1
    if any(made.values()):
        log("Networks laid: " + ", ".join(f"{v:,} {k}" for k, v in made.items() if v) + ".")
    return made


def _rail_line(P, max_turn=9.0):
    """Smooths a planned route until no 25 m stretch turns more than max_turn degrees (a 10 degree bend piece
    is the tightest the game has), then returns it as 25 m chords."""
    P = np.asarray(P, np.float64)
    for _ in range(14):
        C = _resample(P, 25.0)
        if len(C) < 3:
            return C
        hd = np.degrees(np.arctan2(np.diff(C[:, 0]), np.diff(C[:, 1])))
        turn = np.abs((np.diff(hd) + 180) % 360 - 180)
        if turn.max() <= max_turn:
            return C
        P = _smooth(P, passes=3, window=9)
    return _resample(P, 25.0)


def _lay_rail(objs, occ, line, pieces, xblock, crossings, signal):
    """Track along a planned line: the line is cut into 25 m chords and each chord gets the piece whose bend
    matches the turn there (straight, 5 or 10 degrees left or right), set at the middle of the chord along the
    chord's heading. A level-crossing block goes where a road crosses."""
    C = _rail_line(line)
    if len(C) < 3:
        return 0
    by_turn = {}
    for model, a, sd, tn in pieces:
        by_turn[int(round(tn / 5.0)) * 5] = model
    hd = np.degrees(np.arctan2(np.diff(C[:, 0]), np.diff(C[:, 1])))
    n = 0
    since_signal = 0.0
    for k in range(len(C) - 1):
        x0, z0 = C[k]
        x1, z1 = C[k + 1]
        th = float(hd[k])
        nxt = float(hd[min(k + 1, len(hd) - 1)])
        tn = (nxt - th + 180) % 360 - 180
        q = int(np.clip(round(tn / 5.0) * 5, -10, 10))
        model = by_turn.get(q) or by_turn.get(0)
        if model is None:
            continue
        mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
        if q == 0 and xblock is not None and any(math.hypot(mx - c[0], mz - c[1]) < 13 for c in crossings):
            model = xblock
        g0, g1 = float(objs.ground(x0, z0)), float(objs.ground(x1, z1))
        gm = float(objs.ground(mx, mz))
        cy = (model["max"][1] + model["min"][1]) / 2
        pitch = math.degrees(math.atan2(g1 - g0, 25.0))
        _put(objs, model, mx, max(gm, (g0 + g1) / 2) + cy + 0.05, mz, th + q / 2.0, pitch, tag="rail")
        for s_ in range(0, 13):
            f = s_ / 12
            occ.mark_disc(x0 + (x1 - x0) * f, z0 + (z1 - z0) * f, 5.0)
        since_signal += 25.0
        if signal is not None and since_signal > 1100:
            t = math.radians(th)
            objs.add(signal, mx + math.cos(t) * 4.2, mz - math.sin(t) * 4.2, th, tag="rail")
            since_signal = 0.0
        n += 1
    return n
