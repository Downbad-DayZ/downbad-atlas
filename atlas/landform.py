"""Land generator 2: land built the way real DayZ maps are shaped.

Measured on five finished maps (Bitterroot, Chiemsee, PNW, Nyheim, Lux), their land has
  - a lot of flat ground: 22 to 40 percent of it is under 5 degrees (valley floors, plains, farmland),
  - real steep ground: 6 to 20 percent is over 25 degrees (ridges, cliffs, valley sides),
  - big landforms: whole valleys, ranges and plains a few kilometres across, not the same small bumps everywhere,
  - and, where land meets the map edge, either a mountain wall or country that simply rolls on past the border.

Generator 1 (terrain.generate_heights) made height grow with distance from the shore and then capped every slope
at about 18 degrees, which gave the same small hills all over and almost no flat or steep ground. Maps built
with generator 1 keep it: terrain.gen in the map's settings says which one a map uses, so rebuilding an older
map (Selva) gives exactly the land it had.

Everything here is numpy only (the installed Atlas has no scipy)."""
import math
import numpy as np
from .noise import fbm, smoothstep, blur, box_blur

EDGE_M = 650.0         # how far in from the map edge the land turns into rolling hills
ROLLING_RISE = (14.0, 42.0)   # height range of the rolling hills at the border, above their base level


def _rank(a):
    """Values replaced by their rank, 0..1, so a field is evenly spread whatever its shape."""
    r = np.empty(a.size, np.float32)
    r[np.argsort(a, axis=None, kind="stable")] = np.linspace(0, 1, a.size, dtype=np.float32)
    return r.reshape(a.shape)


def _resize(a, n):
    """Bilinear resize of a square float grid to n x n."""
    from PIL import Image
    if a.shape[0] == n:
        return a.astype(np.float32)
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((n, n), Image.BILINEAR), dtype=np.float32)


def _warp(f, wx, wy, amt):
    """Samples f at positions pushed around by the two warp fields: bends straight noise into natural shapes."""
    n = f.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x = np.clip(xx + (wx - 0.5) * amt * n, 0, n - 1.001)
    y = np.clip(yy + (wy - 0.5) * amt * n, 0, n - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = x - x0, y - y0
    return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x0 + 1] * fx * (1 - fy)
            + f[y0 + 1, x0] * (1 - fx) * fy + f[y0 + 1, x0 + 1] * fx * fy).astype(np.float32)


def ridged(n, seed, octaves=3, base_beta=3.2):
    """Ridged noise: sharp crests and long sloping sides, the shape of real mountain ranges. The big ridges carry
    most of the height; the smaller ones are spurs running off them, not crinkles all over."""
    out = np.zeros((n, n), np.float32)
    amp, tot = 1.0, 0.0
    prev = np.ones((n, n), np.float32)
    for o in range(octaves):
        r = 1.0 - np.abs(fbm(n, beta=base_beta - 0.2 * o, seed=seed + 17 * o) * 2.0 - 1.0)
        r = r * r
        out += r * amp * (0.35 + 0.65 * prev)   # spurs grow off the bigger ridges
        prev = r
        tot += amp
        amp *= 0.38
    return out / tot


def sea_connected(sea, border_sea=True):
    """The sea cells joined to open water. Open water is the map border (border_sea) or else the largest body of
    sea. Pockets below sea level that are cut off are not sea: in a real map they would be dry low ground."""
    n = sea.shape[0]
    f = max(1, n // 256)
    small = sea.reshape(n // f, f, n // f, f).mean(axis=(1, 3)) > 0.5 if n % f == 0 else sea[::f, ::f]
    seed_small = np.zeros_like(small)
    if border_sea:
        seed_small[0, :] = small[0, :]; seed_small[-1, :] = small[-1, :]
        seed_small[:, 0] = small[:, 0]; seed_small[:, -1] = small[:, -1]
    if not seed_small.any():
        seed_small = small.copy()
    cur = seed_small & small
    for _ in range(small.size):
        p = np.pad(cur, 1)
        nxt = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & small
        if (nxt == cur).all():
            break
        cur = nxt
    # back to full size, then grow inside the full-size sea until nothing more joins
    big = np.repeat(np.repeat(cur, f, axis=0), f, axis=1)[:n, :n] & sea
    if border_sea:
        big[0, :] |= sea[0, :]; big[-1, :] |= sea[-1, :]; big[:, 0] |= sea[:, 0]; big[:, -1] |= sea[:, -1]
    for _ in range(4 * n):
        p = np.pad(big, 1)
        nxt = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & sea
        if (nxt == big).all():
            break
        big = nxt
    return big


def flow_valleys(h, land, seed, depth_m):
    """Rivers carve valleys. Water is routed downhill from every cell (on a coarse grid), and the ground along
    the paths that collect a lot of water is cut down into valleys that widen and deepen downstream.
    Returns how much to lower each cell, full size."""
    n = h.shape[0]
    m = min(n, 384)
    hs = _resize(h, m)
    ls = _resize(land.astype(np.float32), m) > 0.5
    # a little noise so flat ground still drains somewhere
    hs = hs + (fbm(m, beta=2.0, seed=seed + 401) - 0.5) * 2.0
    hs = _fill_hollows(hs, ~ls, seed)
    order = np.argsort(hs, axis=None)[::-1]
    acc = np.ones(m * m, np.float32)
    flat = hs.ravel()
    # steepest-descent neighbour of every cell
    p = np.pad(hs, 1, mode="edge")
    nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:],
                   p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]])
    drop = hs[None] - nb
    drop[4:] /= 1.41421
    best = np.argmax(drop, axis=0)
    can = np.max(drop, axis=0) > 0
    dy = np.array([-1, 1, 0, 0, -1, -1, 1, 1])[best]
    dx = np.array([0, 0, -1, 1, -1, 1, -1, 1])[best]
    yy, xx = np.mgrid[0:m, 0:m]
    tgt = np.clip(yy + dy, 0, m - 1) * m + np.clip(xx + dx, 0, m - 1)
    tgt = np.where(can, tgt, -1).ravel()
    lsr = ls.ravel()
    for i in order:                 # highest first: each cell hands its water on
        t = tgt[i]
        if t >= 0 and lsr[i]:
            acc[t] += acc[i]
    a = acc.reshape(m, m)
    a = np.where(ls, a, 0)
    # cut: deeper where more water has gathered, nothing on the small rills
    k = np.clip((np.log1p(a) - math.log(150.0)) / math.log(m * 0.6), 0.0, 1.0)
    cut = np.power(k, 0.7) * depth_m
    # a valley is much wider than its stream, and wider still downstream: spread each cut sideways (the
    # deeper cuts spread further) and round off its sides
    for _ in range(max(2, m // 96)):
        p_ = np.pad(cut, 1, mode="edge")
        grown = np.maximum.reduce([p_[:-2, 1:-1], p_[2:, 1:-1], p_[1:-1, :-2], p_[1:-1, 2:]]) * 0.93
        cut = np.maximum(cut, grown)
    cut = blur(cut, max(1, m // 128), 3)
    cut = cut * np.where(ls, 1.0, 0.0)
    return _resize(cut, n)


def _fill_hollows(hs, outlet, seed=0):
    """Priority flood: raises every hollow to the level of its lowest way out, plus a tiny tilt, so water
    always has somewhere downhill to go, ending in the sea (outlet) or off the map edge."""
    import heapq
    m = hs.shape[0]
    out = np.full(hs.shape, np.inf, np.float64)
    done = np.zeros(hs.shape, bool)
    heap = []
    edge = np.zeros(hs.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    for y, x in zip(*np.nonzero(outlet | edge)):
        out[y, x] = hs[y, x]
        done[y, x] = True
        heap.append((float(hs[y, x]), int(y), int(x)))
    heapq.heapify(heap)
    flat = hs.astype(np.float64)
    nbr = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    # the step each filled cell rises by is random: water crossing a filled flat then wanders the way a stream
    # across a plain does, instead of running in a ruler-straight line
    step = (np.random.default_rng(seed + 409).random(hs.shape) * 2e-3 + 2e-4)
    while heap:
        z, y, x = heapq.heappop(heap)
        for dy, dx in nbr:
            yy, xx = y + dy, x + dx
            if 0 <= yy < m and 0 <= xx < m and not done[yy, xx]:
                done[yy, xx] = True
                v = max(flat[yy, xx], z + step[yy, xx])
                out[yy, xx] = v
                heapq.heappush(heap, (v, yy, xx))
    return out.astype(np.float32)


def thermal(h, cell, talus_deg, iters, land):
    """Loose ground slides off slopes steeper than the talus angle and piles at their foot: softens the very
    steepest spots into scree slopes the way weather does, without flattening everything."""
    t = float(np.tan(np.radians(talus_deg)) * cell)
    g = h.astype(np.float32).copy()
    for _ in range(iters):
        p = np.pad(g, 1, mode="edge")
        moved = np.zeros_like(g)
        for sl in ((slice(None, -2), slice(1, -1)), (slice(2, None), slice(1, -1)),
                   (slice(1, -1), slice(None, -2)), (slice(1, -1), slice(2, None))):
            d = g - p[sl]
            ex = np.clip(d - t, 0, None) * 0.12
            moved -= ex
        # what leaves a cell lands on its lower neighbours: spread it back with a small blur
        g = g + moved * land
        g = g + (box_blur(-moved, 1) * land) * 0.95
    return g


SHAPE_CELL_M = 20.0    # the big shapes of the land are worked out on a grid this coarse, then smoothed up


def _resize_cubic(a, n):
    from PIL import Image
    if a.shape[0] == n:
        return a.astype(np.float32)
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((n, n), Image.BICUBIC), dtype=np.float32)


def relief(s, pn, u, v, ca, sa, t, seed, cell, relief_m, rugged, style):
    """Heights for generator 2, given the land shape s (land where s > 0) and pn (0 at the shore rising inland).
    Returns heights in metres (sea negative).

    Real terrain is smooth at the scale you walk on, with distinct features standing out of it: knolls, banks,
    gullies. Noise on the full grid gives an even sandpaper grain instead. So the land is shaped on a 20 m
    grid, smoothed up to the full grid, and then the small features are added one by one."""
    n = s.shape[0]
    size_m = n * cell
    m = int(np.clip(round(size_m / SHAPE_CELL_M), 128, n))
    if m >= n:
        h = _relief_grid(s, pn, u, v, ca, sa, t, seed, cell, relief_m, rugged, style)
    else:
        f = lambda a: _resize(a, m)
        hc = _relief_grid(f(s), f(pn), f(u), f(v), ca, sa, t, seed, size_m / m, relief_m, rugged, style, compose_sea=False)
        h = _resize_cubic(hc, n)
    land = s > 0
    h = h + knolls(n, cell, seed, land, relief_m) * (h > 2.0)
    neg = np.clip(-s, 0, None)
    h_sea = -np.power(np.clip(neg / max(float(neg.max()), 1e-6), 0, 1), 0.7) * 85.0 - neg * 12.0
    return np.where(land, np.maximum(h, 0.4), h_sea).astype(np.float32)


def knolls(n, cell, seed, land, relief_m):
    """Round hillocks, low banks and hummocks scattered over the land: a few to the square kilometre, from a
    couple of metres to twenty high, the small landmarks real maps have everywhere."""
    rng = np.random.default_rng(seed + 601)
    size_m = n * cell
    k = int(size_m * size_m / 1e6 * 2.2)
    out = np.zeros((n, n), np.float32)
    for _ in range(k):
        x, z = rng.uniform(0, size_m, 2)
        r = float(rng.uniform(45, 190))
        ht = float(rng.uniform(2.0, 9.0) * (1.0 + rng.random() ** 3 * 2.0)) * min(1.0, relief_m / 250.0 + 0.4)
        el = float(rng.uniform(0.55, 1.0))          # stretched a little, not perfectly round
        ang = float(rng.uniform(0, math.pi))
        c, s_ = math.cos(ang), math.sin(ang)
        rr = int(r * 2.2 / cell) + 1
        cx, cy = int(x / cell), int(z / cell)
        y0, y1, x0, x1 = max(0, cy - rr), min(n, cy + rr), max(0, cx - rr), min(n, cx + rr)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = (xx - cx) * cell, (yy - cy) * cell
        a_, b_ = (dx * c + dy * s_) / r, (-dx * s_ + dy * c) / (r * el)
        out[y0:y1, x0:x1] += ht * np.exp(-(a_ * a_ + b_ * b_) * 1.6)
    return out


def _relief_grid(s, pn, u, v, ca, sa, t, seed, cell, relief_m, rugged, style, compose_sea=True):
    n = s.shape[0]
    # pn comes from the coastline shape, which is deliberately ragged; as a height it would print that grain
    # all over the land, so only its broad trend is used here (the coastline itself still comes from s)
    pn = np.clip(blur(pn, max(2, int(120.0 / cell)), 3), 0, None) * (s > 0)
    size_m = n * cell
    land = s > 0
    mtn = t.get("mountains", "rolling")
    rng = np.random.default_rng(seed + 501)

    # 1. what kind of country each part of the map is: plains, rolling hills or mountains. A slow field, bent
    #    by warp noise so the regions have natural outlines, a few kilometres across.
    wx, wy = fbm(n, beta=3.2, seed=seed + 511), fbm(n, beta=3.2, seed=seed + 517)
    kind = _rank(_warp(fbm(n, beta=3.4, seed=seed + 503), wx, wy, 0.22))
    # the mountain setting moves the high country where it was asked for
    if mtn == "spine":
        d = np.abs(u * -sa + v * ca + (wx - 0.5) * 0.25)
        kind = 0.45 * kind + 0.75 * np.exp(-(d / 0.26) ** 2)
    elif mtn == "edge":
        kind = 0.45 * kind + 0.7 * smoothstep(-0.1, 0.8, u * ca + v * sa + (wx - 0.5) * 0.3)
    elif mtn == "massif":
        kind = 0.45 * kind + 0.75 * np.exp(-((u + (wx - 0.5) * 0.3) ** 2 + (v + (wy - 0.5) * 0.3) ** 2) / 0.16)
    elif mtn == "scattered":
        M = np.zeros_like(u)
        for _ in range(int(rng.integers(5, 9))):
            cx, cy = rng.uniform(-0.65, 0.65, 2)
            r = rng.uniform(0.12, 0.2)
            M = np.maximum(M, np.exp(-((u - cx) ** 2 + (v - cy) ** 2) / (r * r)))
        kind = 0.5 * kind + 0.7 * M
    elif mtn == "lowland":
        kind = kind * 0.62
    elif mtn == "plateau":
        kind = 0.55 * kind + 0.45 * smoothstep(0.35, 0.6, pn)
    kind = np.clip(kind, 0, 1.2)
    rg = 0.75 + 0.5 * rugged                                   # ruggedness 0..1 makes everything bolder
    hills_w = smoothstep(0.10, 0.40, kind)                     # 0 on the plains
    mount_w = np.power(smoothstep(0.52, 0.90, kind), 1.2)      # 0 below the foothills

    # 2. the ground itself
    # distance from the sea, in metres (the same everywhere far inland, and on a map with no sea)
    from .noise import distance_cells
    far = 4000.0
    if (~land).any():
        dist = distance_cells(~land, max_d=int(np.clip(far / cell, 8, 220))).astype(np.float32) * cell
        dist = blur(dist, 1, 2)
    else:
        dist = np.full(land.shape, far, np.float32)
    rise = relief_m * 0.14 * smoothstep(0.0, 3000.0, dist)       # the country climbs gently away from the sea
    plains = (fbm(n, beta=3.0, seed=seed + 521) - 0.5) * 9.0   # a few metres of swell on the flat land
    hills = (0.65 * fbm(n, beta=2.65, seed=seed + 523) + 0.35 * ridged(n, seed + 527, octaves=2, base_beta=2.75))
    hills = np.power(hills, 1.2) * relief_m * 0.42 * rg
    mount = np.power(ridged(n, seed + 531, base_beta=3.0), 1.3) * relief_m * 1.1 * rg
    fine = (fbm(n, beta=2.8, seed=seed + 529) - 0.5) * (1.0 + 3.0 * hills_w)   # small lumps and gullies
    # rolling country: swells and dips a few hundred metres across, which is what makes hills walk like hills
    swell = (fbm(n, beta=2.3, seed=seed + 533) - 0.5) * relief_m * 0.26 * rg
    h = rise + plains * (1 - hills_w) + hills * hills_w + mount * mount_w + fine + swell * (0.25 + 0.75 * hills_w)
    if mtn == "plateau":
        top = smoothstep(0.55, 0.62, kind)                     # a flat-topped table with steep sides
        h = h * (1 - top) + (relief_m * 0.55 + plains) * top
    # valley floors: low ground inside the hills flattens out instead of being V-shaped
    loc = blur(h, max(2, n // 48), 2)
    below = np.clip(loc - h, 0, None)
    h = h + below * 0.5 * hills_w * (1 - mount_w)
    # the shore stays low and walkable: land meets the sea on a gentle shelf
    beach_reach = {"narrow": 70.0, "normal": 150.0, "wide": 320.0}.get(t.get("beaches", "normal"), 150.0)
    h = h * (0.08 + 0.92 * smoothstep(0.0, beach_reach * 2.2, dist)) + np.minimum(dist, 500.0) / 100.0

    # 3. rivers cut valleys through it, then loose ground slides off the steepest spots
    h = np.where(land, h, 0.0)
    h = h - flow_valleys(h, land, seed, depth_m=min(90.0, relief_m * 0.3)) * (0.3 + 0.7 * hills_w)
    h = thermal(h, cell, talus_deg=38.0 + 6.0 * rugged, iters=24, land=land.astype(np.float32))
    # the land comes down to the sea on a slope: gentle along most of the coast, steeper in places (bluffs),
    # never a mountain cut off at the waterline
    if (~land).any():
        ang = 12.0 + 20.0 * np.power(fbm(n, beta=2.6, seed=seed + 561), 1.4)
        cap = 2.5 + dist * np.tan(np.radians(ang))
        near = 1.0 - smoothstep(180.0, 750.0, dist)               # only the last few hundred metres to the sea
        h = np.where(land, h * (1 - near) + np.minimum(h, cap) * near, h)
        h = np.where(land & (dist < 600.0), 0.6 * h + 0.4 * blur(h, 1, 1), h)

    # 4. where land runs into the map border, it turns into rolling hills that carry on past the edge
    #    (the game draws more rolling ground beyond the border: see the OutsideTerrain settings in export.py)
    h = rolling_edges(h, land, cell, seed, relief_m)
    if not compose_sea:
        return np.where(land, h, -2.0).astype(np.float32)

    # 5. sea
    neg = np.clip(-s, 0, None)
    h_sea = -np.power(np.clip(neg / max(float(neg.max()), 1e-6), 0, 1), 0.7) * 85.0 - neg * 12.0
    h = np.where(land, np.maximum(h, 0.4), h_sea).astype(np.float32)
    return h


def rolling_edges(h, land, cell, seed, relief_m):
    """Land within EDGE_M of the map border fades into gentle rolling hills at a steady level, so the map
    neither stops at a cliff nor at a mountain cut in half, and the ground the game draws beyond the border
    continues it naturally."""
    n = h.shape[0]
    if not (land[0].any() or land[-1].any() or land[:, 0].any() or land[:, -1].any()):
        return h
    idx = np.arange(n, dtype=np.float32) * cell
    to_edge = np.minimum.reduce([idx[:, None] + 0 * idx[None, :], (idx[-1] - idx)[:, None] + 0 * idx[None, :],
                                 idx[None, :] + 0 * idx[:, None], (idx[-1] - idx)[None, :] + 0 * idx[:, None]])
    # 1 at the border, 0 from somewhere between about half and twice EDGE_M in: the band's inner edge wanders,
    # so it never shows as a line running parallel to the border
    reach = EDGE_M * (0.55 + 1.4 * fbm(n, beta=3.0, seed=seed + 549))
    t_ = np.clip(to_edge / reach, 0.0, 1.0)
    w = 1.0 - t_ * t_ * t_ * (t_ * (t_ * 6 - 15) + 10)        # smootherstep: no visible fold where it ends
    if not (w > 0).any():
        return h
    # the level the hills sit at: the land's own level near the edge, smoothed a long way along the border,
    # and kept modest so a mountain range never runs off the map at full height
    base = blur(np.where(land, h, 0.0), max(4, int(1500.0 / cell / 3)), 3)
    cap = max(25.0, relief_m * 0.28)
    base = np.minimum(base, cap)
    roll = fbm(n, beta=2.5, seed=seed + 541)
    lo, hi = ROLLING_RISE
    amp = lo + (hi - lo) * fbm(n, beta=3.2, seed=seed + 547)
    target = base + (roll - 0.5) * 2.0 * amp * 0.6 + amp * 0.4
    target = np.maximum(target, 3.0)
    out = h * (1 - w) + target * w
    return np.where(land, out, h).astype(np.float32)


def outside_level(h):
    """Height the ground beyond the border is drawn at: nothing to do in the file itself, kept for reference."""
    return float(np.median(np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])))
