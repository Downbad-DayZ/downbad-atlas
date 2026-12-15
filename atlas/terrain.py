"""Heightmap generation. All rasters are north-up: row 0 is the north edge."""
import math
import numpy as np
from .noise import fbm, smoothstep, blur, slope_deg

STYLES = ("island", "coastal", "inland", "archipelago", "peninsula", "twin", "bay")
COASTS = ("smooth", "normal", "rugged", "fjords")
MOUNTAINS = ("rolling", "spine", "edge", "massif", "scattered", "plateau", "lowland")
BEACHES = ("narrow", "normal", "wide")


def generate_heights(spec, log=print):
    if (spec.get("terrain") or {}).get("real"):
        from . import real
        h = real.heights(spec, log)
        cell = spec["size_m"] / spec["grid"]
        return limit_slope(h, cell, 55.0)  # real ground keeps its real slopes; only impossible cliffs are trimmed
    n = spec["grid"]
    cell = spec["size_m"] / n
    seed = int(spec.get("seed", 1))
    t = spec.get("terrain", {})
    style = t.get("style", "island")
    land = float(np.clip(t.get("land_percent", 55), 10, 100)) / 100.0
    relief = float(np.clip(t.get("max_height_m", 320), 40, 1500))
    rugged = float(np.clip(t.get("ruggedness", 5), 0, 10)) / 10.0

    base = fbm(n, beta=2.6 - 0.5 * rugged, seed=seed)
    detail = fbm(n, beta=1.9, seed=seed + 11)
    ridge = 1.0 - np.abs(fbm(n, beta=2.2, seed=seed + 23) * 2.0 - 1.0)
    warp = fbm(n, beta=2.8, seed=seed + 37)

    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / (n - 1) * 2 - 1
    v = yy / (n - 1) * 2 - 1
    radial = np.sqrt(u * u + v * v) / 1.25
    square = np.maximum(np.abs(u), np.abs(v))
    edge = square  # 0 centre .. 1 border

    shape = base * 0.72 + detail * 0.10 + ridge * base * (0.15 + 0.35 * rugged)
    coast = t.get("coast", "normal")
    wig = {"smooth": 0.22, "normal": 0.45, "rugged": 0.75, "fjords": 0.55}.get(coast, 0.45)
    rng_ = np.random.default_rng(seed + 71)
    ang = (seed * 2.399963) % (2 * np.pi)      # which way the land faces (the sea side, the bay, the channel...)
    ca, sa = np.cos(ang), np.sin(ang)
    if style == "island":
        fall = 0.55 * radial + 0.45 * square + (warp - 0.5) * wig
        shape = shape - 0.95 * fall
        border = smoothstep(0.86, 0.985, edge)
    elif style == "archipelago":
        # four to seven islands of different sizes, with channels between them
        k = int(rng_.integers(5, 8))
        d = np.full_like(u, 9.0)
        a0 = rng_.uniform(0, 2 * np.pi)
        for i in range(k):
            r = 0.26 if i == 0 else float(rng_.uniform(0.12, 0.22))
            a_ = a0 + i * 2 * np.pi / max(k - 1, 1) + rng_.uniform(-0.4, 0.4)
            reach = float(rng_.uniform(0.0, 0.12)) if i == 0 else float(rng_.uniform(0.56, 0.72))
            cx_, cy_ = reach * np.cos(a_), reach * np.sin(a_)
            d = np.minimum(d, np.hypot(u - cx_, v - cy_) / r)
        fall = 0.75 * d + 0.25 * square + (warp - 0.5) * (wig + 0.35) + (detail - 0.5) * 0.25
        shape = shape * 0.9 - 0.7 * fall
        land = min(land, 0.36)
        border = smoothstep(0.86, 0.985, edge)
    elif style == "peninsula":
        # land joined to the map edge on one side and reaching out into the sea
        ax_, az_ = -ca, -sa
        tpos = np.clip(-(u * ax_ + v * az_), -1.2, 0.55)          # along the peninsula, ending short of the far side
        px_, pz_ = -ax_ * tpos, -az_ * tpos
        across = np.hypot(u - px_, v - pz_)
        fall = across * 1.6 + smoothstep(0.35, 0.75, -(u * ax_ + v * az_)) * 1.2 + (warp - 0.5) * (wig + 0.2)
        shape = shape * 0.95 - 0.6 * fall
        land = min(land, 0.42)
        side = (u * ax_ + v * az_) * 0.5 + 0.5
        border = smoothstep(0.86, 0.985, edge) * smoothstep(0.35, 0.65, 1.0 - side)
    elif style == "twin":
        # two islands either side of a channel that runs right across the map
        fall = 0.55 * radial + 0.45 * square + (warp - 0.5) * wig
        line = np.abs(u * -sa + v * ca + (warp - 0.5) * 0.25)
        shape = shape - 0.95 * fall - 0.9 * (1.0 - smoothstep(0.03, 0.22, line))
        border = smoothstep(0.86, 0.985, edge)
    elif style == "bay":
        # an island with a wide bay biting into one side: sheltered water and a long inner shore
        fall = 0.55 * radial + 0.45 * square + (warp - 0.5) * wig
        bx, bz = 0.62 * ca, 0.62 * sa
        bite = 1.0 - smoothstep(0.18, 0.5, np.hypot(u - bx, v - bz) + (warp - 0.5) * 0.15)
        shape = shape - 0.95 * fall - 1.1 * bite
        border = smoothstep(0.86, 0.985, edge)
    elif style == "coastal":
        side = (u * ca + v * sa) * 0.5 + 0.5    # which side the sea is on
        shape = shape - 0.85 * side - (warp - 0.5) * (wig * 0.55)
        border = smoothstep(0.9, 1.0, side) * smoothstep(0.8, 0.99, edge)
    else:  # inland
        border = np.zeros_like(shape)
        land = 1.0

    if style != "inland":
        thr0 = np.quantile(shape, 1.0 - land) if land < 0.999 else shape.min()
        near = np.exp(-((shape - thr0) / 0.08) ** 2)          # only the land and sea close to the shoreline change
        if coast == "smooth":
            # long sweeping shores and bays: the shoreline is drawn from a blurred copy of the land
            shape = shape * (1 - near) + blur(shape, max(2, n // 128), 2) * near
        elif coast == "rugged":
            # broken rocky shores, coves and offshore islets
            shape = shape + (fbm(n, beta=1.3, seed=seed + 53) - 0.5) * 0.55 * near
        elif coast == "fjords":
            # long narrow inlets cut into the land from the sea, running a long way inland
            fj = 1.0 - np.abs(fbm(n, beta=2.5, seed=seed + 61) * 2.0 - 1.0)
            above = shape - thr0
            reach = smoothstep(-0.05, 0.0, above) * (1.0 - smoothstep(0.15, 0.5, above))   # cut into the land only
            shape = shape - (above + 0.08) * smoothstep(0.82, 0.93, fj) * reach
    if land >= 0.999:
        thr = shape.min() - 0.02
    else:
        thr = np.quantile(shape, 1.0 - land)
    s = shape - thr
    s = s - border * (np.abs(s) + 0.25)  # force open water at the map border

    gen = int(t.get("gen", 1) or 1)
    if gen >= 2 and style != "inland":
        # pockets below sea level cut off from open water would be grey puddles: they become low dry ground
        from . import landform
        sea = s <= 0
        s = np.where(sea & ~landform.sea_connected(sea, border_sea=True), 0.004, s).astype(np.float32)
    pos = np.clip(s, 0, None)
    top = max(float(np.quantile(pos[pos > 0], 0.995)) if (pos > 0).any() else 1.0, 1e-6)
    pn = np.clip(pos / top, 0, 1.2)
    if gen >= 2:
        return _generate_v2(s, pn, u, v, ca, sa, t, seed, cell, relief, rugged, style, log, exact=bool(spec.get("land_only")))
    curve = 1.25 + 0.9 * (1 - rugged)
    h_land = np.power(pn, curve) * relief
    mtn = t.get("mountains", "rolling")
    if mtn != "rolling":
        h_land = _mountains(h_land, pn, u, v, ca, sa, mtn, relief, rugged, seed, n)
    # gentle coastal shelf so beaches are walkable; how far it reaches is the beach width
    shelf = {"narrow": 0.06, "normal": 0.12, "wide": 0.22}.get(t.get("beaches", "normal"), 0.12)
    h_land = h_land * (0.35 + 0.65 * smoothstep(0.0, shelf, pn)) + pn * 6.0
    neg = np.clip(-s, 0, None)
    h_sea = -np.power(np.clip(neg / max(neg.max(), 1e-6), 0, 1), 0.7) * 85.0 - neg * 12.0
    h = np.where(s > 0, h_land, h_sea).astype(np.float32)

    # soften: remove single-cell spikes, then cap how steep any hillside can be
    h = 0.7 * h + 0.3 * blur(h, 1, 1)
    cap = max_slope_deg(t)
    land_now = h > 1.0
    if land_now.any():
        # bring the whole landscape down until hillsides are mostly under the limit, so the limit
        # only trims the last few steep spots instead of turning every hill into the same cone
        h = np.where(h > 0, 0.45 * h + 0.55 * np.maximum(blur(h, 2, 2), 0.0), h)
        p85 = float(np.percentile(slope_deg(np.maximum(h, 0), cell)[land_now], 85))
        want = cap * 0.85
        if p85 > want:
            h = np.where(h > 0, h * np.tan(np.radians(want)) / np.tan(np.radians(p85)), h)
    h = limit_slope(h, cell, cap)
    h = np.where(h > 0, 0.6 * h + 0.4 * np.maximum(blur(h, 1, 1), 0.0), h)
    h = np.where(np.abs(h) < 0.25, np.where(h >= 0, 0.35, -0.35), h).astype(np.float32)
    if h.max() < relief * 0.8:
        log(f"Hills were lowered to keep slopes under {cap:.0f} degrees: highest point is {h.max():.0f} m "
            f"(asked for {relief:.0f}). Raise ruggedness for taller, steeper hills.")
    log(f"Terrain: {n}x{n} cells at {cell:g} m, land {100 * float((h > 0).mean()):.0f}%, "
        f"highest point {h.max():.0f} m, deepest {h.min():.0f} m")
    return h


def _generate_v2(s, pn, u, v, ca, sa, t, seed, cell, relief, rugged, style, log, exact=False):
    """Land generator 2 (see landform.py). Only maps whose settings say terrain.gen = 2 use it."""
    from . import landform
    h = landform.relief(s, pn, u, v, ca, sa, t, seed, cell, relief, rugged, style)
    cap = max_slope_deg(t)
    h = limit_slope(h, cell, cap)
    if exact:
        # the map generator promises a highest peak: the land is raised (or lowered) until its top reaches it,
        # a few rounds, since the slope limit trims sharp tops again each time
        for _ in range(4):
            top = float(h.max())
            if top <= 1.0 or abs(top - relief) < relief * 0.03:
                break
            h = np.where(h > 0, h * (relief / top), h).astype(np.float32)
            h = limit_slope(h, cell, cap)
    h = np.where(np.abs(h) < 0.25, np.where(h >= 0, 0.35, -0.35), h).astype(np.float32)
    land = h > 0
    if land.any():
        sl = slope_deg(np.maximum(h, 0), cell)[land]
        log(f"Terrain: {h.shape[0]}x{h.shape[0]} cells at {cell:g} m, land {100 * float(land.mean()):.0f}%, "
            f"highest point {h.max():.0f} m; {100 * float((sl < 5).mean()):.0f}% of the land is flat (under 5 degrees), "
            f"{100 * float((sl > 25).mean()):.0f}% is steep (over 25 degrees).")
    return h


def _mountains(h_land, pn, u, v, ca, sa, mtn, relief, rugged, seed, n):
    """Where the high ground goes. rolling: wherever the noise puts it (the old way). spine: a ridge along the length
    of the land. edge: a mountain range along one side, low country on the other. massif: one big group in the
    middle. scattered: a handful of separate peaks. plateau: a high flat-topped table land with steep-ish sides.
    lowland: low rolling country, nothing much above a third of the highest ground."""
    rng = np.random.default_rng(seed + 83)
    ridge = 1.0 - np.abs(fbm(n, beta=2.1, seed=seed + 91) * 2.0 - 1.0)
    inland = smoothstep(0.02, 0.25, pn)            # the coast keeps its shape: mountains rise behind it
    if mtn == "lowland":
        return h_land * 0.33
    if mtn == "plateau":
        top = smoothstep(0.42, 0.62, pn + (ridge - 0.5) * 0.25)
        return h_land * 0.35 + top * inland * relief * (0.45 + 0.2 * ridge)
    if mtn == "spine":
        d = np.abs(u * -sa + v * ca + (ridge - 0.5) * 0.18)
        M = np.exp(-(d / 0.22) ** 2)
    elif mtn == "edge":
        side = u * ca + v * sa
        M = smoothstep(0.05, 0.75, side + (ridge - 0.5) * 0.25)
    elif mtn == "massif":
        M = np.exp(-((u + (ridge - 0.5) * 0.25) ** 2 + (v + (ridge - 0.5) * 0.25) ** 2) / 0.1)
    else:   # scattered
        M = np.zeros_like(u)
        for _ in range(int(rng.integers(5, 9))):
            cx, cy = rng.uniform(-0.6, 0.6, 2)
            r = rng.uniform(0.09, 0.17)
            M = np.maximum(M, np.exp(-((u - cx) ** 2 + (v - cy) ** 2) / (r * r)) * rng.uniform(0.6, 1.0))
    peaks = M * inland * relief * (0.6 + 0.5 * ridge) * (0.75 + 0.3 * rugged)
    return h_land * (0.3 + 0.25 * (1.0 - M)) + peaks


def max_slope_deg(t):
    """Steepest hillside allowed, from the ruggedness setting (0 = rolling, 10 = mountainous)."""
    if t.get("real"):
        return 55.0
    if t.get("max_slope_deg"):
        return float(np.clip(t["max_slope_deg"], 8, 60))
    if int(t.get("gen", 1) or 1) >= 2:
        # real maps have properly steep ridges and valley sides; only cliffs nobody could climb are trimmed
        return 34.0 + 2.0 * float(np.clip(t.get("ruggedness", 5), 0, 10))
    return 9.0 + 1.8 * float(np.clip(t.get("ruggedness", 5), 0, 10))


def limit_slope(h, cell, max_deg):
    """Shaves hills so no land slope is steeper than max_deg. Only ever lowers ground; the sea is untouched."""
    step = float(np.tan(np.radians(max_deg)) * cell)
    g = np.maximum(h, 0.0).astype(np.float32)
    for _ in range(4 * h.shape[0]):
        p = np.pad(g, 1, mode="edge")
        lo = np.minimum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]) + step
        lo = np.minimum(lo, np.minimum.reduce([p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]]) + step * 1.41421)
        new = np.minimum(g, lo)
        if float((g - new).max()) < 0.01:
            break
        g = new
    return np.where(h > 0, np.minimum(h, g), h).astype(np.float32)


def place_ground(place):
    """The ground a copied place stood on, as a filled grid of heights relative to its middle, plus a
    weight grid that is 1 on and around its objects and fades to 0 away from them (never a circle)."""
    half, step = int(place["ground_half"]), float(place["ground_step"])
    n = 2 * half
    G = np.full((n, n), np.nan, np.float32)
    g = place["ground"]
    for k in range(0, len(g), 3):
        G[g[k + 1], g[k]] = g[k + 2]          # [z index, x index]
    known = np.isfinite(G)
    F = np.where(known, G, 0.0).astype(np.float32)
    for _ in range(80):                        # fill the gaps from their neighbours
        if known.all():
            break
        p = np.pad(F, 1, mode="edge")
        kp = np.pad(known, 1, mode="edge").astype(np.float32)
        cnt = kp[:-2, 1:-1] + kp[2:, 1:-1] + kp[1:-1, :-2] + kp[1:-1, 2:]
        tot = (p[:-2, 1:-1] * kp[:-2, 1:-1] + p[2:, 1:-1] * kp[2:, 1:-1] + p[1:-1, :-2] * kp[1:-1, :-2] + p[1:-1, 2:] * kp[1:-1, 2:])
        fill = (~known) & (cnt > 0)
        F[fill] = tot[fill] / cnt[fill]
        known = known | fill
    F = 0.5 * F + 0.5 * blur(F, 1, 1)
    occ = np.zeros((n, n), bool)
    wide = half * step
    for o in place["objects"]:
        i, j = int((o[1] + wide) // step), int((o[2] + wide) // step)
        if 0 <= i < n and 0 <= j < n:
            occ[j, i] = True
    from .noise import distance_cells
    d = distance_cells(occ, max_d=20).astype(np.float32)
    W = 1.0 - smoothstep(3.0, 13.0, d)         # full within ~25 m of anything built, gone by ~105 m
    return F, W, step, wide


def stamp_place(h, size_m, loc, place):
    """Reshapes the land under a copied place into the ground that place was built on, turned to the
    place's new bearing and blended into the surrounding land. Records the footprint on the location."""
    n = h.shape[0]
    cell = size_m / n
    F, W, step, wide = place_ground(place)
    turn = math.radians(float(loc["place"].get("turn", 0.0)))
    c, s_ = math.cos(turn), math.sin(turn)
    R = int(math.ceil(wide * 1.45 / cell))
    gx, gy = loc["_gx"], loc["_gy"]
    x0, x1, y0, y1 = max(0, gx - R), min(n, gx + R + 1), max(0, gy - R), min(n, gy + R + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    X = (xx - gx) * cell                        # east
    Z = -(yy - gy) * cell                       # north (rows grow southward)
    dx = X * c - Z * s_                         # back into the place's own frame
    dz = X * s_ + Z * c
    fi = (dx + wide) / step - 0.5
    fj = (dz + wide) / step - 0.5
    m = F.shape[0]
    inside = (fi >= 0) & (fi <= m - 1) & (fj >= 0) & (fj <= m - 1)
    i0 = np.clip(np.floor(fi).astype(int), 0, m - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, m - 2)
    u, v = np.clip(fi - i0, 0, 1), np.clip(fj - j0, 0, 1)

    def samp(A):
        return (A[j0, i0] * (1 - u) * (1 - v) + A[j0, i0 + 1] * u * (1 - v) + A[j0 + 1, i0] * (1 - u) * v + A[j0 + 1, i0 + 1] * u * v)
    rel = samp(F)
    w = samp(W) * inside
    win = h[y0:y1, x0:x1]
    core = w > 0.85
    if not core.any():
        return float(win.mean())
    g0 = float(place.get("g0") or 0.0)
    # A place stays tied to the sea only when it really stood at the water and is being set down at the water.
    # (A harbour town dropped in the hills used to dig a hole down to sea level under itself.)
    had_sea = bool(place.get("coastal")) and g0 < 15.0 and float(rel[core].min()) + g0 < 1.5
    at_sea = bool((win[core] < 3.0).mean() > 0.03)
    if had_sea and at_sea:
        base = g0
    else:
        if g0 + float(rel[core].min()) < 0.6 and g0 < 60.0:
            rel = np.maximum(rel, 0.6 - g0)     # its old sea bed becomes level ground at its old shoreline
            loc["_sea_floor"] = 0.6 - g0
        base = float(np.median(win[core] - rel[core]))
        base = max(base, 4.0 - float(rel[core].min()))
    loc["height"] = round(base, 2)
    loc["_foot"] = (y0, y1, x0, x1, w.astype(np.float32))
    loc["_core"] = (y0, y1, x0, x1, core, (base + rel).astype(np.float32))
    return base


def blend_places(h, cell, locs):
    """Sets every copied place's own ground into the land in one pass. Under each place the ground is exactly its
    own. Around the places the land is not replaced: it is lifted or lowered by a correction that is the full
    difference at a place's edge and eases to nothing with distance. Because all places are done together, two
    that stand close no longer overwrite each other's edges, and the correction between them is one smooth
    surface with no creases or steps."""
    from .noise import distance_cells
    n = h.shape[0]
    T = np.zeros((n, n), np.float32)
    best = np.zeros((n, n), np.float32)
    tot = np.zeros((n, n), np.float32)
    owner = np.full((n, n), -1, np.int32)
    todo = [l for l in locs if l.get("_core") is not None]
    if not todo:
        return
    for k, l in enumerate(todo):
        y0, y1, x0, x1, core, target = l["_core"]
        w = l["_foot"][4]
        # Where two places overlap, the ground is a mix of the two, each counting for more the nearer it is to its
        # own buildings and for nothing at its own edge: so there is no step where one place's ground ends.
        wt = np.where(core, 0.02 + smoothstep(0.85, 1.0, w), 0.0).astype(np.float32)
        tot[y0:y1, x0:x1] += wt
        T[y0:y1, x0:x1] += wt * target
        sub_b, sub_o = best[y0:y1, x0:x1], owner[y0:y1, x0:x1]
        take = core & (w > sub_b)
        sub_b[take] = w[take]
        sub_o[take] = k
    np.divide(T, tot, out=T, where=tot > 0)
    for k, l in enumerate(todo):                 # every place's exact ground is now this shared surface
        y0, y1, x0, x1, core, target = l["_core"]
        l["_core"] = (y0, y1, x0, x1, core, T[y0:y1, x0:x1].copy())
    mask = owner >= 0
    before = h.copy()
    delta = np.where(mask, T - h, 0.0).astype(np.float32)
    m = mask.astype(np.float32)
    ext = delta.copy()
    known = mask.copy()
    for r in (2, 4, 8, 16, 32):                  # carry the correction outwards, a wider average each time
        num, den = blur(delta * m, r, 2), blur(m, r, 2)
        new = (~known) & (den > 0.01)
        ext[new] = num[new] / den[new]
        known |= new
    ext[~known] = 0.0
    for _ in range(3):
        ext = np.where(mask, ext, blur(ext, 3, 1))
    dist = distance_cells(mask, max_d=72).astype(np.float32)
    reach = np.clip(np.abs(ext) / math.tan(math.radians(6.0)) / cell, 12.0, 64.0)   # a 6 degree ramp at most
    fall = 1.0 - smoothstep(0.0, 1.0, dist / reach)
    out = h + ext * fall
    out = np.where((before > 1.0) & (out < 0.8), 0.8, out)      # never digs new sea into dry land beside a place
    h[...] = np.where(mask, T, out)


def settle_sites(h, cell, locs, max_deg, log=lambda s: None, skirt_deg=None):
    """Last terrain step. Keeps every levelled site exactly level, fills under sites that would
    otherwise sit on a ledge, and re-applies the hillside limit everywhere else. skirt_deg (if given) is how
    steep the ground built up around a site may be, when that should be gentler than the land's own limit."""
    n = h.shape[0]
    step = float(np.tan(np.radians(min(max_deg, skirt_deg or max_deg))) * cell)
    pad = np.full((n, n), -1e9, np.float32)
    g = np.full((n, n), -1e9, np.float32)
    for l in locs:
        if l.get("_foot") is not None:  # a copied place brings its own ground; it is not levelled
            continue
        gx, gy = l["_gx"], l["_gy"]
        ht = float(l["height"])
        # only the land near the site matters: the fill under a site slopes away and runs out at sea level
        half = (l["strip"]["length"] + 160) / cell / 2 if l.get("strip") else l["radius"] / cell * 1.4
        reach = int(half + max(ht, 0.0) / max(step, 1e-6) + 4)
        x0, x1, y0, y1 = max(0, gx - reach), min(n, gx + reach + 1), max(0, gy - reach), min(n, gy + reach + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        if l.get("strip"):
            a = np.radians(l.get("angle", 0.0))
            dx, dy = xx - gx, -(yy - gy)
            along = np.abs(dx * np.cos(a) + dy * np.sin(a)) - (l["strip"]["length"] + 160) / cell / 2
            across = np.abs(-dx * np.sin(a) + dy * np.cos(a)) - (l["strip"]["width"] + 180) / cell / 2
            out_d = np.hypot(np.maximum(along, 0), np.maximum(across, 0))  # cells outside the strip, 0 inside
        else:
            out_d = np.maximum(np.hypot(xx - gx, yy - gy) - (l["radius"] / cell * site_outline(l, xx - gx, yy - gy) + 1.0), 0)
        inside = out_d <= 0
        sub = pad[y0:y1, x0:x1]
        sub[inside] = np.maximum(sub[inside], np.float32(ht))
        gs = g[y0:y1, x0:x1]
        np.maximum(gs, (ht - out_d * step).astype(np.float32), out=gs)
    is_pad = pad > -1e8
    h[is_pad] = pad[is_pad]
    fill = (g > h) & (g > 0.4) & ~is_pad
    h[fill] = g[fill]
    out = limit_slope(h, cell, max_deg)
    out[is_pad] = pad[is_pad]
    h[...] = out
    for l in locs:  # the ground under a copied place is never altered: everything on it was built to fit it
        if l.get("_core") is not None:
            y0, y1, x0, x1, core, target = l["_core"]
            sub = h[y0:y1, x0:x1]
            sub[core] = target[core]
    return h


def site_outline(loc, dx, dy):
    """How far a site reaches in each direction, as a multiple of its radius (about 0.7 to 1.35).
    Sites are uneven blobs instead of perfect circles; the outline is fixed per site by its name, so the
    flat ground, the tree clearing and the map marker all follow the same edge. dx is east, dy is down the grid."""
    sh = loc.get("_shape")
    if sh is None:
        import zlib
        rng = np.random.default_rng(zlib.crc32(str(loc.get("name", "")).encode()) + 17 * len(str(loc.get("type", ""))))
        sh = loc["_shape"] = [(k, float(a * rng.uniform(0.45, 1.0)), float(rng.uniform(0, 6.283)))
                              for k, a in ((2, 0.17), (3, 0.13), (4, 0.08), (5, 0.05))]
    th = np.arctan2(dy, dx)
    f = 1.0
    for k, a, ph in sh:
        f = f + a * np.sin(k * th + ph)
    return np.clip(f, 0.68, 1.38)


def flatten_disc(h, cell, cx, cy, radius_m, strength=1.0, min_h=4.0, skirt_deg=11.0, loc=None):
    """Makes the ground dead level out to radius_m around grid position (cx, cy), then eases back
    into the surrounding land over a skirt wide enough to stay gentle. Returns the pad height."""
    n = h.shape[0]
    r = radius_m / cell
    grow = 1.4 if loc is not None else 1.0
    R0 = int(np.ceil(r * grow)) + 2
    wy0, wy1, wx0, wx1 = max(0, int(cy) - R0), min(n, int(cy) + R0 + 1), max(0, int(cx) - R0), min(n, int(cx) + R0 + 1)
    yy, xx = np.mgrid[wy0:wy1, wx0:wx1]
    d0 = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    if loc is not None:
        d0 = d0 / site_outline(loc, xx - cx, yy - cy)  # measured against the site's own uneven edge
    w0 = h[wy0:wy1, wx0:wx1]
    core = w0[d0 <= max(r * 0.6, 1.5)]
    target = max(float(np.median(core)) if core.size else float(w0.mean()), min_h)
    rim = w0[(d0 > r * 0.8) & (d0 <= r + 1)]
    diff = float(np.abs(np.maximum(rim, 0.0) - target).max()) if rim.size else 0.0
    skirt = float(np.clip(diff / np.tan(np.radians(skirt_deg)), 50.0, 450.0)) / cell
    R = int(np.ceil(r * grow + skirt)) + 2
    x0, x1 = max(0, int(cx) - R), min(n, int(cx) + R + 1)
    y0, y1 = max(0, int(cy) - R), min(n, int(cy) + R + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    if loc is not None:
        d = d - r * (site_outline(loc, xx - cx, yy - cy) - 1.0)  # the easing skirt starts at the uneven edge
    win = h[y0:y1, x0:x1]
    w = (1.0 - smoothstep(r + 1.0, r + 1.0 + skirt, d)) * strength
    h[y0:y1, x0:x1] = win * (1 - w) + target * w
    return target


def _old_flatten_disc(h, cell, cx, cy, radius_m, strength=0.88, min_h=4.0):
    n = h.shape[0]
    r = radius_m / cell
    R = int(np.ceil(r * 1.7)) + 2
    x0, x1 = max(0, int(cx) - R), min(n, int(cx) + R + 1)
    y0, y1 = max(0, int(cy) - R), min(n, int(cy) + R + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    win = h[y0:y1, x0:x1]
    core = win[d <= max(r * 0.6, 1.5)]
    target = max(float(np.median(core)) if core.size else float(win.mean()), min_h)
    w = (1.0 - smoothstep(r * 0.85, r * 1.6, d)) * strength
    h[y0:y1, x0:x1] = win * (1 - w) + target * w
    return target


def flatten_strip(h, cell, cx, cy, length_m, width_m, angle_deg, min_h=5.0):
    """Level an oriented rectangle (airfields). angle 0 = east-west, measured anticlockwise."""
    n = h.shape[0]
    L = length_m / cell / 2
    W = width_m / cell / 2
    R = int(np.ceil(np.hypot(L, W) + 18)) + 2
    x0, x1 = max(0, int(cx) - R), min(n, int(cx) + R + 1)
    y0, y1 = max(0, int(cy) - R), min(n, int(cy) + R + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    a = np.radians(angle_deg)
    dx, dy = xx - cx, -(yy - cy)  # image rows grow southward
    along = dx * np.cos(a) + dy * np.sin(a)
    across = -dx * np.sin(a) + dy * np.cos(a)
    out = np.maximum(np.abs(along) - L, np.abs(across) - W)  # <0 inside
    win = h[y0:y1, x0:x1]
    inside = out <= 0
    target = max(float(np.median(win[inside])) if inside.any() else float(win.mean()), min_h)
    w = 1.0 - smoothstep(0.0, 14.0, out)
    h[y0:y1, x0:x1] = win * (1 - w) + target * w
    return target


__all__ = ["generate_heights", "flatten_disc", "flatten_strip", "slope_deg", "STYLES"]


LAST_CUT_MASK = None


def apply_cuts(h, size_m, cuts, log=lambda s: None):
    """Digs the marked underground works into the finished land, last of all so nothing smooths them away.
    pit:    a flat-floored hole of the given radius and depth, for a bunker complex.
    tunnel: a trench between two points with a floor that runs straight from one end to the other, each end
            `depth` below the surface there, and a ramp back up to ground level beyond each end.
    Heights are stored every `cell` metres, so walls are one cell wide: steep, not vertical."""
    global LAST_CUT_MASK
    n = h.shape[0]
    cell = size_m / n
    mask = np.zeros((n, n), bool)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    X, Z = xx * cell, (n - 1 - yy) * cell

    def ground(px, pz):
        i, j = int(np.clip(round(px / cell), 0, n - 1)), int(np.clip(round((n - 1) - pz / cell), 0, n - 1))
        return float(h[j, i])
    for c in cuts or []:
        try:
            depth = float(np.clip(float(c.get("depth", 6)), 1.5, 60))
            a = c.get("a")
            if not a:
                continue
            if c.get("kind") == "pit":
                r = float(np.clip(float(c.get("radius", 40)), cell * 1.5, 400))
                inside = np.hypot(X - a[0], Z - a[1]) <= r
                if not inside.any():
                    continue
                floor = max(float(np.median(h[inside])) - depth, 1.0)
                h[inside] = np.minimum(h[inside], floor)
                mask |= inside
                log(f"Pit '{c.get('name', '')}': {2 * r:.0f} m across, floor at {floor:.0f} m, up to {float(ground(a[0], a[1] + r + cell) - floor):.0f} m deep at its rim")
            else:
                b = c.get("b")
                if not b:
                    continue
                w = float(np.clip(float(c.get("width", 12)), cell, 80))
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                if L < cell * 2:
                    continue
                ux, uz = (b[0] - a[0]) / L, (b[1] - a[1]) / L
                fa, fb = max(ground(*a) - depth, 1.0), max(ground(*b) - depth, 1.0)
                ramp = max(depth / math.tan(math.radians(12.0)), cell * 2)
                t = (X - a[0]) * ux + (Z - a[1]) * uz              # distance along the tunnel
                off = np.abs(-(X - a[0]) * uz + (Z - a[1]) * ux)    # distance to its centre line
                body = (off <= w / 2) & (t >= 0) & (t <= L)
                floor = fa + (fb - fa) * np.clip(t / L, 0, 1)
                h[body] = np.minimum(h[body], floor[body])
                ra = (off <= w / 2) & (t < 0) & (t >= -ramp)        # ramps climb back to the surface past each end
                rb = (off <= w / 2) & (t > L) & (t <= L + ramp)
                h[ra] = np.minimum(h[ra], (fa + depth * (-t / ramp))[ra])
                h[rb] = np.minimum(h[rb], (fb + depth * ((t - L) / ramp))[rb])
                mask |= body | ra | rb
                log(f"Tunnel cut '{c.get('name', '')}': {L:.0f} m long, {w:.0f} m wide, floor from {fa:.0f} m to {fb:.0f} m, {ramp:.0f} m ramps")
        except (TypeError, ValueError, IndexError):
            continue
    LAST_CUT_MASK = mask if mask.any() else None
    return mask

# ---------------------------------------------------------------------------------------------------------------
# Land shaped by hand in DownBad Architect (F7): areas painted "flat" and lines painted "highway".

def _groups(pts):
    """Brush marks that touch each other belong to one area. pts: list of (x, z, r). Returns lists of indices."""
    n = len(pts)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    arr = np.asarray(pts, dtype=np.float64)
    for i in range(n):
        d = np.hypot(arr[i + 1:, 0] - arr[i, 0], arr[i + 1:, 1] - arr[i, 1])
        for j in np.nonzero(d <= arr[i + 1:, 2] + arr[i, 2] + 1.0)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def flatten_painted(h, size_m, marks, log=lambda s: None, min_h=3.0, skirt_deg=14.0):
    """Every painted area becomes one dead-level pad at the middle height of the land it covers, easing back into
    its surroundings over a gentle skirt. marks: list of (x, z, r) in metres. Returns the number of pads."""
    if not marks:
        return 0
    n = h.shape[0]
    cell = size_m / n
    made = 0
    for idx in _groups(marks):
        g = np.asarray([marks[i] for i in idx], dtype=np.float64)
        gx, gy, gr = g[:, 0] / cell, (size_m - g[:, 1]) / cell, np.maximum(g[:, 2] / cell, 0.75)

        def reach(pad):
            x0, x1 = max(0, int(gx.min() - gr.max() - pad)), min(n, int(gx.max() + gr.max() + pad) + 2)
            y0, y1 = max(0, int(gy.min() - gr.max() - pad)), min(n, int(gy.max() + gr.max() + pad) + 2)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.full(xx.shape, 1e9)
            for a, b, r in zip(gx, gy, gr):      # distance outside the painted shape, in cells (0 inside)
                d = np.minimum(d, np.sqrt((xx - a) ** 2 + (yy - b) ** 2) - r)
            return x0, x1, y0, y1, np.maximum(d, 0.0)
        x0, x1, y0, y1, d = reach(4)
        if x0 >= x1 or y0 >= y1:
            continue
        win = h[y0:y1, x0:x1]
        inside = d <= 0
        if not inside.any():
            continue
        target = max(float(np.median(win[inside])), min_h)
        rim = win[(d > 0) & (d <= 3)]
        diff = float(np.abs(np.maximum(rim, 0.0) - target).max()) if rim.size else 0.0
        skirt = float(np.clip(diff / np.tan(np.radians(skirt_deg)), 25.0, 300.0)) / cell
        x0, x1, y0, y1, d = reach(skirt + 2)
        win = h[y0:y1, x0:x1]
        w = 1.0 - smoothstep(0.5, 0.5 + skirt, d)
        h[y0:y1, x0:x1] = win * (1 - w) + target * w
        made += 1
    log(f"Flattened {made} hand-painted area{'s' if made != 1 else ''}.")
    return made


def highway_lines(strokes, step=4.0, join_m=60.0):
    """Hand-drawn lines tidied into smooth routes. strokes: list of point lists [(x, z), ...] in drawing order."""
    out = []
    # A long road is drawn in sections. Sections whose ends lie close together (within 60 m) are one road.
    parts = [list(map(tuple, pts)) for pts in strokes if len(pts) >= 2]
    joined = True
    while joined and len(parts) > 1:
        joined = False
        best = None
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                for ei in (0, -1):
                    for ej in (0, -1):
                        dd = float(np.hypot(parts[i][ei][0] - parts[j][ej][0], parts[i][ei][1] - parts[j][ej][1]))
                        if dd <= join_m and (best is None or dd < best[0]):
                            best = (dd, i, j, ei, ej)
        if best:
            _, i, j, ei, ej = best
            a = parts[i] if ei == -1 else parts[i][::-1]      # a ends at the meeting point
            b = parts[j] if ej == 0 else parts[j][::-1]       # b starts there
            parts[i] = a + b
            del parts[j]
            joined = True
    for pts in parts:
        p = np.asarray(pts, dtype=np.float64)
        if len(p) < 2:
            continue
        seg = np.hypot(*np.diff(p, axis=0).T)
        keep = np.concatenate([[True], seg > 0.5])
        p = p[keep]
        if len(p) < 2:
            continue
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        if s[-1] < 30.0:
            continue
        t = np.arange(0.0, s[-1] + step * 0.5, step)
        q = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=1)
        k = 9                                            # a hand wobbles: average over about 36 m, ends held in place
        if len(q) > k + 2:
            pad = np.concatenate([np.repeat(q[:1], k // 2, 0), q, np.repeat(q[-1:], k // 2, 0)])
            ker = np.ones(k) / k
            q = np.stack([np.convolve(pad[:, 0], ker, "valid"), np.convolve(pad[:, 1], ker, "valid")], axis=1)
        out.append(q)
    return out


def grade_highways(h, size_m, lines, log=lambda s: None, half_w=None, skirt=26.0, max_grade=0.13, done=None):
    """Cuts and fills a level roadbed along each route: smooth along its length, flat across its width, easing
    into the land beside it."""
    if not lines:
        return 0
    n = h.shape[0]
    cell = size_m / n
    if half_w is None:
        # the level bed reaches past the road's edge by more than one square of land, so every square the road
        # touches is level right across (a square that is half bed and half hillside tilts and swallows the road)
        half_w = 6.5 + 1.45 * cell
    if done is None or done.shape != h.shape:
        done = np.zeros(h.shape, np.float32)     # how fully each square already belongs to a road graded before
    total = 0.0
    for q in lines:
        q = np.asarray(q, np.float64)
        if len(q) < 2:
            continue
        gx, gy = q[:, 0] / cell, (size_m - q[:, 1]) / cell
        ix = np.clip(gx.astype(int), 0, n - 1); iy = np.clip(gy.astype(int), 0, n - 1)
        prof = h[iy, ix].astype(np.float64)
        k = max(3, int(round(90.0 / 4.0)) | 1)          # the road rises and falls gently: average over about 90 m
        if len(prof) > k:
            pad = np.concatenate([np.repeat(prof[:1], k // 2), prof, np.repeat(prof[-1:], k // 2)])
            prof = np.convolve(pad, np.ones(k) / k, "valid")
        prof = np.maximum(prof, 2.5)
        # no stretch steeper than a road can be: where the land climbs faster, the road cuts in or is banked up
        seg = np.concatenate([[4.0], np.hypot(*np.diff(q, axis=0).T)]) * max_grade
        fwd, back = prof.copy(), prof.copy()
        for i in range(1, len(prof)):
            fwd[i] = min(max(fwd[i], fwd[i - 1] - seg[i]), fwd[i - 1] + seg[i])
        for i in range(len(prof) - 2, -1, -1):
            back[i] = min(max(back[i], back[i + 1] - seg[i + 1]), back[i + 1] + seg[i + 1])
        raw = h[iy, ix].astype(np.float64)
        prof = (fwd + back) / 2
        # an end that joins a road already graded meets it at that road's own height: the difference is eased out
        # along the last stretch, so the two beds run into each other with no step or ridge at the junction
        sd = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        for e, dist in ((0, sd), (len(prof) - 1, sd[-1] - sd)):
            if done[iy[e], ix[e]] > 0.9:
                diff = float(h[iy[e], ix[e]]) - prof[e]
                fade = 1.0 - smoothstep(0.0, max(120.0, abs(diff) / (max_grade * 0.6)), dist)
                prof = prof + diff * fade
        total += float(sd[-1])
        # this road's own patch of land
        sk_all = np.clip(np.abs(prof - raw) / 0.4, skirt, 180.0)
        mg = int(np.ceil((half_w + float(sk_all.max())) / cell)) + 2
        X0, X1 = max(0, int(gx.min()) - mg), min(n, int(gx.max()) + mg + 1)
        Y0, Y1 = max(0, int(gy.min()) - mg), min(n, int(gy.max()) + mg + 1)
        W = np.zeros((Y1 - Y0, X1 - X0), np.float32)
        C = np.zeros(W.shape, bool)              # the bed itself, as opposed to its sloping sides
        X = np.zeros(W.shape, bool)              # ground beside a stretch where the road crosses water (a causeway)
        A = np.zeros(W.shape, np.float64)
        K = np.zeros(W.shape, np.float64)
        for a, b, t, sk, r0_ in zip(gx, gy, prof, sk_all, raw):
            k0 = int(np.ceil((half_w + sk) / cell)) + 1
            x0, x1 = max(X0, int(a) - k0), min(X1, int(a) + k0 + 1)
            y0, y1 = max(Y0, int(b) - k0), min(Y1, int(b) + k0 + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt((xx - a) ** 2 + (yy - b) ** 2) * cell
            w = (1.0 - smoothstep(half_w, half_w + sk, d)).astype(np.float32)
            # each bit of ground takes its height from the road points around it, the nearest counting by far the
            # most: the bed is level across, and where two legs of a bend pass close at different heights the
            # ground runs smoothly from one to the other instead of standing up as a wall between them
            kk = 1.0 / (d / cell + 0.35) ** 4
            sl_ = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
            A[sl_] += kk * t
            K[sl_] += kk
            np.maximum(W[sl_], w, out=W[sl_])
            C[sl_] |= d <= half_w + 0.5 * cell
            if r0_ < 0.5:      # the road itself is crossing water here: its banked sides slope down into it,
                X[sl_] |= d <= half_w + 14.0      # just beside the road, never a long way up and down the river
        sub = h[Y0:Y1, X0:X1]
        T = np.where(K > 0, A / np.maximum(K, 1e-30), sub)
        new = sub * (1 - W) + T * W
        # the sloping sides never fill in water beside the road (a river, the sea): only the bed itself may cross it
        # (but a causeway, where the road itself crosses the water, gets proper sloping sides, not sheer walls)
        new = np.where((sub < 0.5) & ~C & ~X & (new > sub), sub, new)
        sub[...] = new
        np.maximum(done[Y0:Y1, X0:X1], W, out=done[Y0:Y1, X0:X1])
    log(f"Graded {len(lines)} hand-drawn highway{'s' if len(lines) != 1 else ''} ({total / 1000:.1f} km).")
    return len(lines)


def apply_paint(h, spec, log=lambda s: None):
    """Reads the hand-painted marks in spec["paint"], reshapes the land for the flat areas and highways, and
    leaves spec["_flat"] (marks to keep clear of trees) and spec["_highways"] (routes for the road pieces)."""
    size_m = spec["size_m"]
    flat, strokes = [], {}
    for mark in spec.get("paint") or ():
        kind, x, z, r = mark[0], mark[1], mark[2], mark[3]
        if kind == "flat":
            flat.append((x, z, r))
        elif kind == "highway":
            strokes.setdefault(mark[4] if len(mark) > 4 else 0, []).append((x, z))
    lines = highway_lines(list(strokes.values()))
    flatten_painted(h, size_m, flat, log)
    grade_highways(h, size_m, lines, log)
    spec["_flat"] = flat
    spec["_rocks"] = [(m[0], m[1], m[2], m[3]) for m in spec.get("paint") or () if m[0] in ("rocks", "bigrocks")]
    spec["_clear"] = [(m[1], m[2], m[3]) for m in spec.get("paint") or () if m[0] == "clear"]   # painted clearings
    spec["_highways"] = [[(float(a), float(b)) for a, b in q] for q in lines]
    # the ground under a highway is painted bare so no grass grows up through the road
    extra = [("cement", float(a), float(b), 7.0, -1) for q in lines for a, b in q[::2]]
    spec["paint"] = [m for m in (spec.get("paint") or ()) if not (len(m) > 4 and m[4] == -1)] + extra


def fit_to_pieces(h, cell, pts, iters=10, max_deg=8.0, log=lambda s: None):
    """Makes the ground under every copied piece exactly the ground that piece stood on in its own map.

    pts is a list of (x, z, height) in world metres: for each piece, where it stands and how high the ground under it
    was (moved to its new place). The land is fitted to all of them together, a few small corrections at a time, so
    the squares under a street, a kerb or a doorstep end up at the heights its makers built for. The change is then
    carried out into the land around, easing to nothing over a ramp of at most max_deg degrees, so no step is left at
    the edge of what was fitted. Returns how far off the ground was before and after (share of pieces off by more
    than 0.3 m)."""
    from .noise import distance_cells
    if not pts:
        return 0.0, 0.0
    n = h.shape[0]
    P = np.asarray(pts, dtype=np.float64)
    X, Z, want = P[:, 0], P[:, 1], P[:, 2]
    u = np.clip(X / cell, 0, n - 1.001)
    v = np.clip((n - 1) - Z / cell, 0, n - 1.001)
    i0 = np.floor(u).astype(int)
    j0 = np.floor(v).astype(int)
    fu, fv = u - i0, v - j0
    W = ((0, 0, (1 - fu) * (1 - fv)), (0, 1, fu * (1 - fv)), (1, 0, (1 - fu) * fv), (1, 1, fu * fv))
    before = h.copy()
    f = h.astype(np.float64)

    def at(A):
        return sum(A[j0 + dj, i0 + di] * w for dj, di, w in W)

    err0 = float((np.abs(at(f) - want) > 0.3).mean())
    den = np.zeros_like(f)
    for dj, di, w in W:
        np.add.at(den, (j0 + dj, i0 + di), w)
    touched = den > 1e-6
    for _ in range(iters):
        e = want - at(f)
        num = np.zeros_like(f)
        for dj, di, w in W:
            np.add.at(num, (j0 + dj, i0 + di), e * w)
        f += np.where(touched, num / np.maximum(den, 1e-6), 0.0) * 0.9
    err1 = float((np.abs(at(f) - want) > 0.3).mean())
    # carry the change out into the untouched land around, a wider average each time, then ease it away
    delta = np.where(touched, f - before, 0.0).astype(np.float32)
    m = touched.astype(np.float32)
    ext = delta.copy()
    known = touched.copy()
    for r in (1, 2, 4, 8, 16):
        num, dn = blur(delta * m, r, 2), blur(m, r, 2)
        new = (~known) & (dn > 0.01)
        ext[new] = num[new] / dn[new]
        known |= new
    ext[~known] = 0.0
    dist = distance_cells(touched, max_d=48).astype(np.float32)
    reach = np.clip(np.abs(ext) / math.tan(math.radians(max_deg)) / cell, 3.0, 40.0)
    fall = 1.0 - smoothstep(0.0, 1.0, dist / reach)
    out = before + ext * fall
    out = np.where((before > 1.0) & (out < 0.8) & ~touched, 0.8, out)   # never digs new sea beside a place
    h[...] = np.where(touched, f, out).astype(h.dtype)
    fit_to_pieces.touched = touched
    log(f"Ground fitted under {len(P)} copied pieces: {100 * err0:.1f}% were off by more than 0.3 m, now {100 * err1:.1f}%.")
    return err0, err1
