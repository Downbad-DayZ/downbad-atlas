"""The wild-island plan: the whole land is jungle, and Atlas itself decides where the building ground and the
roads go. It reads the land the way a surveyor would - towns on low flat ground by the coast, a road round the
island and a few across it through the valleys, farms just off the roads, lookouts on the hilltops, camps deep in
the trees - then levels a lot for each site, grades the roads, and leaves the fields the painter of the ground
and the tree planter work from. Nothing here is round: every lot has its own uneven outline."""
import math
import numpy as np
from PIL import Image, ImageDraw
from .noise import fbm, box_blur, slope_deg, distance_cells, smoothstep
from .roads import _astar, _smooth

# type, how many on a 110 km2 island, radius of the lot in metres, what the team might build there
SITES = (("city", 3, 280, "City"), ("town", 10, 190, "Town"), ("port", 5, 100, "Port / docks"),
         ("airfield", 2, 300, "Airfield"), ("military", 4, 170, "Military base"), ("industrial", 11, 120, "Industrial site"),
         ("village", 34, 100, "Village"), ("farm", 34, 65, "Farm / plantation"),
         ("roadside", 20, 38, "Roadside stop (fuel, shop, checkpoint)"), ("outpost", 14, 45, "Outpost / lookout"),
         ("landmark", 10, 35, "Landmark (tower, ruins, lighthouse)"), ("camp", 24, 28, "Hidden camp"))
ROAD_WIDTH = dict(main=16.0, minor=13.0, track=9.0, path=3.5)     # width of the gap in the trees
FIELDS = {}          # big arrays for the ground painter and the tree planter (kept out of the saved settings)
MAX_TREES = 1_700_000


def _rank(a):
    r = np.empty(a.size, np.float32)
    r[np.argsort(a, axis=None)] = np.linspace(0, 1, a.size, dtype=np.float32)
    return r.reshape(a.shape)


def _outline(site, grow=1.0, pts=56):
    """The lot's edge in world metres: a stretched, lumpy shape turned to lie along the land."""
    a, b, ang = site["a"] * grow, site["b"] * grow, math.radians(site["angle"])
    ca, sa = math.cos(ang), math.sin(ang)
    out = []
    for i in range(pts):
        t = 2 * math.pi * i / pts
        f = 1.0 + sum(amp * math.sin(k * t + ph) for k, amp, ph in site["lumps"])
        u, v = a * f * math.cos(t), b * f * math.sin(t)
        out.append((site["x"] + u * ca - v * sa, site["z"] + u * sa + v * ca))
    return out


CLEARED = ("city", "town", "port", "airfield", "military")      # opened up and eased now; the rest stay jungle
DEEPEST = dict(airfield=5.0, port=2.0)                             # most a lot may cut or fill, in metres


def _level_lot(h, cell, site, again=False):
    """A truly flat pad: the whole lot is set to one height. Round it the land may rise or fall away no steeper
    than a bank you could walk up, however much higher or lower it stood, so there is never a wall or a pit."""
    n = h.shape[0]
    reach = int(260.0 / cell) + 2
    R = int((max(site["a"], site["b"]) * 1.3) / cell) + reach + 2
    gx, gy = int(round(site["x"] / cell)), int(round((n - 1) - site["z"] / cell))
    x0, x1, y0, y1 = max(0, gx - R), min(n, gx + R + 1), max(0, gy - R), min(n, gy + R + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    im = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(im).polygon([(x / cell - x0, (n - 1) - z / cell - y0) for x, z in _outline(site)], fill=255)
    core = np.asarray(im) > 127
    if core.sum() < 2:
        return
    sub = h[y0:y1, x0:x1]
    pad = float(site["height"]) if again and "height" in site else max(float(np.median(sub[core])), 2.3 if site["type"] == "port" else 2.7)
    d = distance_cells(core, max_d=reach).astype(np.float32) * cell
    lim = np.where(d >= (reach - 1) * cell, 1e6, d * 0.40)
    new = np.clip(sub, pad - lim, pad + lim)
    new = np.where(core, pad, box_blur(new, 1))
    if site["type"] != "port":
        new = np.where(sub < -0.5, sub, new)             # the sea bed is left alone
    h[y0:y1, x0:x1] = new
    site["height"] = round(pad, 1)


def relevel(h, cell, sites):
    """After the roads are graded: every pad is set flat again, so no roadbed leaves a dip or a ramp across one."""
    for s in sites:
        if not s.get("user"):
            _level_lot(h, cell, s, again=True)


RIVER = {}
AIR = {}


def _axis(main, cc, off, m):
    """The island's long axis: for every cell, how far along it (-1 one end, +1 the other) and how far across."""
    yy, xx = np.nonzero(main)
    wx, wz = xx * cc, (m - 1 - yy) * cc + off
    cx, cz = wx.mean(), wz.mean()
    cov = np.cov(np.vstack([wx - cx, wz - cz]))
    val, vec = np.linalg.eigh(cov)
    u = vec[:, 1]
    if u[1] < 0:
        u = -u                       # "+1" is the northern end
    v = np.array([-u[1], u[0]])
    Y, X = np.mgrid[0:m, 0:m]
    WX, WZ = X * cc - cx, (m - 1 - Y) * cc + off - cz
    along, across = WX * u[0] + WZ * u[1], WX * v[0] + WZ * v[1]
    la = np.abs(along[main]).max() or 1.0
    lc = np.quantile(np.abs(across[main]), 0.97) or 1.0
    return along / la, across / lc, (cx, cz)


def reshape_interior(h, spec, log=lambda m: None):
    """A new island inside the same coastline. The shore, the beaches and the sea bed stay exactly as they were;
    inland, the old hills are replaced by a designed landscape: one long winding lowland valley from end to end
    (the river's course), mountain country on both sides of it gathered into a few massifs, rolling coastal
    lowlands, and two broad level plains in the north-middle and south-middle for the airfields."""
    n = h.shape[0]
    size = float(spec["size_m"])
    cell = size / n
    seed = int(spec.get("seed", 1)) * 31 + int(spec.get("plan_seed", 0)) * 977 + 5
    rng = np.random.default_rng(seed)
    k = max(1, int(round(30.0 / cell)))
    hc = h[::k, ::k].astype(np.float32)
    m = hc.shape[0]
    cc = cell * k
    off = (n - 1 - (m - 1) * k) * cell
    from .locations import mainland_mask
    land = hc > 0.6
    main = mainland_mask(h)[::k, ::k][:m, :m] & land
    if main.sum() < 200:
        return
    sea_d = distance_cells(~land, max_d=200).astype(np.float32) * cc            # metres inland
    along, across, _ = _axis(main, cc, off, m)
    ph = rng.random(4) * 6.283
    course = 0.30 * np.sin(1.6 * np.pi * along + ph[0]) + 0.13 * np.sin(4.3 * np.pi * along + ph[1])     # where the valley runs
    off_valley = np.abs(across - course)
    valley = 1.0 - smoothstep(0.10, 0.34, off_valley)                           # 1 on the valley floor
    groups = _rank(fbm(m, beta=3.0, seed=seed + 1))                             # a few mountain massifs, not one long wall
    massif = smoothstep(0.30, 0.70, groups) * (1.0 - valley) * smoothstep(0.14, 0.50, off_valley)
    hills = _rank(fbm(m, beta=2.6, seed=seed + 6))                              # foothills and broken country between the massifs
    ridge = 1.0 - np.abs(2.0 * fbm(m, beta=2.1, seed=seed + 2) - 1.0)           # sharp crests
    ridge = ridge * ridge
    rolling = fbm(m, beta=2.5, seed=seed + 3)
    peak = float(spec.get("mountain_height", 380.0))
    E = 6.0 + 34.0 * rolling + 55.0 * (1.0 - valley) * smoothstep(0.1, 0.5, off_valley) \
        + 95.0 * smoothstep(0.45, 0.9, hills) * (1.0 - valley) * (0.5 + 0.5 * ridge) \
        + peak * massif * (0.30 + 0.70 * ridge)
    E = E * (0.25 + 0.75 * (1.0 - valley)) + 4.0 * valley
    inland = smoothstep(0.0, 1700.0, sea_d) ** 0.75                             # the land climbs away from the sea
    E = 2.5 + (E - 2.5) * inland
    # the two airfield plains: north-middle and south-middle of the island
    yy, xx = np.nonzero(main)
    wx, wz = xx * cc, (m - 1 - yy) * cc + off
    x_mid = float(np.median(wx))
    AIR.clear()
    AIR["targets"] = []
    Y, X = np.mgrid[0:m, 0:m]
    WX, WZ = X * cc, (m - 1 - Y) * cc + off
    for q in (0.80, 0.22):
        tz = float(np.quantile(wz, q))
        score = np.where(main & (sea_d > 650), -np.hypot(WX - x_mid, WZ - tz) - 900.0 * (off_valley < 0.10), -1e12)
        cy, cx_ = divmod(int(np.argmax(score)), m)
        px, pz = float(WX[cy, cx_]), float(WZ[cy, cx_])
        AIR["targets"].append((px, pz))
        w_ = 1.0 - smoothstep(650.0, 1250.0, np.hypot(WX - px, WZ - pz))
        E = E * (1 - w_) + np.minimum(E, 14.0 + 3.0 * rolling) * w_
    E = box_blur(E, 1)
    # onto the full grid, keeping the shore exactly as it is
    up = lambda a: np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((n, n), Image.BICUBIC), np.float32)
    E_f, d_f = up(E), up(sea_d)
    keep = smoothstep(90.0, 900.0, d_f)                                          # 0 at the shore: old land; 1 inland: new land
    detail = (fbm(n, beta=2.3, seed=seed + 4) - 0.5) * (5.0 + 0.07 * np.clip(E_f, 0, None))
    new = np.where(h > 0.6, h * (1 - keep) + (E_f + detail) * keep, h)
    new = np.where((h > 0.6) & (new < 1.0), 1.0, new)                            # land stays land: the outline cannot change
    h[:] = new
    log(f"New interior: mountains to about {float(h.max()):.0f} m in a few massifs, one long valley from end to end for the river, "
        f"and level plains for the two airfields. The coastline is unchanged.")


def _water(h, cell, seed, log, meander=False):
    """Lakes and a river. Three low inland basins near the island's south-east to north-west line are dug into
    broad uneven lakes, and one river is cut from the south-east coast to the north-west coast through all of
    them, keeping to the lowest ground it can find. Its banks open out as the land rises, never a trench."""
    n = h.shape[0]
    size = n * cell
    rng = np.random.default_rng(seed + 505)
    k = max(1, int(round(30.0 / cell)))
    hc = h[::k, ::k].astype(np.float32)
    cc = cell * k
    m = hc.shape[0]
    off = (n - 1 - (m - 1) * k) * cell
    from .locations import mainland_mask
    land = hc > 1.5
    main = mainland_mask(h)[::k, ::k][:m, :m] & land
    if main.sum() < 50:
        return
    yy, xx = np.mgrid[0:m, 0:m]
    wx, wz = xx * cc, (m - 1 - yy) * cc + off
    al_, ac_, _ = _axis(main, cc, off, m)
    diag = -al_                                      # runs from one end of the island to the other
    across = ac_ * 2000.0                            # position across that line, in rough metres
    mid = 0.0
    cd = distance_cells(~land, max_d=60).astype(np.float32) * cc
    sl = box_blur(slope_deg(hc, cc), max(1, int(150 / cc)))
    low = box_blur(hc, max(1, int(260 / cc))) - hc
    ok = main & (cd > 650) & (sl < 7.5) & (hc > 3) & (hc < 26)
    lakes = []
    for _ in range(3):
        sc = np.where(ok, low * 0.6 - sl - hc * 0.08 - np.abs(across - mid) / 420.0, -1e9)
        cy, cx = divmod(int(np.argmax(sc)), m)
        if sc[cy, cx] < -1e8:
            break
        r = float(170 + 130 * rng.random())
        lakes.append(dict(x=float(wx[cy, cx]), z=float(wz[cy, cx]), a=r * 1.35, b=r * 0.8, angle=float(rng.random() * 180), _c=(cx, cy),
                          lumps=[(j, float(0.08 + 0.1 * rng.random()), float(rng.random() * 6.283)) for j in (2, 3, 4, 5)]))
        kk = int(2400 / cc)
        ok[max(0, cy - kk):cy + kk + 1, max(0, cx - kk):cx + kk + 1] = False
    # the river: lowest ground from the south-east shore, lake to lake, to the north-west shore
    dm = np.where(main, diag, np.nan)
    se = divmod(int(np.nanargmax(dm)), m)
    nw = divmod(int(np.nanargmin(dm)), m)
    order = lambda l: -float(diag[l["_c"][1], l["_c"][0]])
    stops = [(se[1], se[0])] + [l["_c"] for l in sorted(lakes, key=order)] + [(nw[1], nw[0])]
    cost = ((1.0 + (np.clip(hc, 0, None) / 6.0) ** 1.3) * (0.35 + 2.4 * _rank(fbm(m, beta=2.3, seed=seed + 517)))).astype(np.float32)
    cost[hc < 0.5] = 0.4            # the uneven cost makes the river wind across level ground instead of running straight
    ed_ = np.minimum.reduce([xx, yy, m - 1 - xx, m - 1 - yy]).astype(np.float32) * cc
    cost *= np.where(ed_ < 350.0, 1.0 + 6.0 * (1.0 - ed_ / 350.0), 1.0)     # it may leave the map, never run along its edge
    line = []
    for a, b in zip(stops[:-1], stops[1:]):
        path = _astar(cost, a, b) or []
        line += [(x * cc, (m - 1 - y) * cc + off) for x, y in path[::2]] + ([(b[0] * cc, (m - 1 - b[1]) * cc + off)] if path else [])
    made = False
    if len(line) >= 6:
        line = _smooth(_smooth(line))
        if meander:
            line = _meander(line, seed, n * cell, h, cell)
        im = Image.new("L", (n, n), 0)
        ImageDraw.Draw(im).line([(x / cell, (n - 1) - z / cell) for x, z in line], fill=255, width=1)
        reach = int(300.0 / cell)
        d = distance_cells(np.asarray(im) > 127, max_d=reach).astype(np.float32) * cell
        wide = 13.0 + 7.0 * np.tile(fbm(256, beta=2.0, seed=seed + 509), (n // 256 + 1, n // 256 + 1))[:n, :n]
        bed = np.where(d >= (reach - 1) * cell, 1e6, -2.6 + np.clip(d - wide, 0, None) * 0.40)
        cut = bed < h
        h[:] = np.where(cut, bed, h)
        h[:] = np.where(d < reach * cell * 0.9, box_blur(h, 1), h)
        RIVER["mask"] = d < 34.0
        made = True
    for lake in lakes:
        R = int(lake["a"] * 2.2 / cell)
        gx, gy = int(round(lake["x"] / cell)), int(round((n - 1) - lake["z"] / cell))
        x0, x1, y0, y1 = max(0, gx - R), min(n, gx + R + 1), max(0, gy - R), min(n, gy + R + 1)
        im = Image.new("L", (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(im).polygon([(px / cell - x0, (n - 1) - pz / cell - y0) for px, pz in _outline(lake)], fill=255)
        core = np.asarray(im) > 127
        reach = int(110.0 / cell) + 2
        dd = distance_cells(core, max_d=reach).astype(np.float32) * cell
        bed = np.where(dd >= (reach - 1) * cell, 1e6, -4.0 + dd * 0.36)
        sub = h[y0:y1, x0:x1]
        h[y0:y1, x0:x1] = box_blur(np.minimum(sub, bed), 1)
    log(f"Water: {len(lakes)} lakes" + (" and a river running the whole length of the island through them." if made else "."))


def _meander(line, seed, size_m, h=None, cell=None):
    """A river found on a coarse grid runs in straight reaches with sharp turns. Real rivers swing from side to
    side: the line is redrawn evenly, pushed out to alternate sides in loops of uneven length (never at its two
    ends, which stay where they meet the sea or the map's edge), then rounded."""
    p = np.asarray(line, np.float64)
    seg = np.hypot(*np.diff(p, axis=0).T)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(t[-1])
    if L < 600.0:
        return line
    u = np.arange(0.0, L, 15.0)
    x, z = np.interp(u, t, p[:, 0]), np.interp(u, t, p[:, 1])
    for _ in range(6):        # a softer centre line first, so the loops swing about the valley, not each kink
        x[1:-1] = (x[:-2] + 2 * x[1:-1] + x[2:]) / 4
        z[1:-1] = (z[:-2] + 2 * z[1:-1] + z[2:]) / 4
    dx, dz = np.gradient(x), np.gradient(z)
    ln = np.hypot(dx, dz) + 1e-9
    nx, nz = -dz / ln, dx / ln
    rng = np.random.default_rng(seed + 733)
    # loops of uneven length: each stretch of about 300 m gets its own wavelength (350 to 750 m), and the
    # wavelength itself changes smoothly, so the river swings steadily from side to side
    knots = rng.uniform(350.0, 750.0, int(L / 300.0) + 2)
    wl = np.interp(u, np.arange(len(knots)) * 300.0, knots)
    phase = np.cumsum(2 * math.pi * 15.0 / wl) + rng.uniform(0, 6.3)
    amp = float(np.clip(size_m / 100.0, 40.0, 110.0)) * (0.6 + 0.4 * np.abs(np.sin(u / 1700.0 + rng.uniform(0, 6.3))))
    taper = np.clip(np.minimum(u, L - u) / 300.0, 0, 1)
    off = amp * taper * np.sin(phase)
    if h is not None:
        # a bend only swings out as far as the land stays near the river's own level: never up into a hillside,
        # where it would cut a gorge
        n_ = h.shape[0]
        def at(px_, pz_):
            i_ = np.clip((px_ / cell).astype(int), 0, n_ - 1); j_ = np.clip(((size_m - pz_) / cell).astype(int), 0, n_ - 1)
            return h[j_, i_]
        base = at(x, z)
        best = np.zeros_like(off)
        for f in (1.0, 0.75, 0.5, 0.25):
            ok_ = (at(x + nx * off * f, z + nz * off * f) - base < 3.0) & (best == 0)
            best = np.where(ok_, f, best)
        off = off * best
        for _ in range(8):    # and the swing changes gently along the river, never in a jerk
            off[1:-1] = (off[:-2] + 2 * off[1:-1] + off[2:]) / 4
    x, z = x + nx * off, z + nz * off
    for _ in range(3):
        x[1:-1] = (x[:-2] + 2 * x[1:-1] + x[2:]) / 4
        z[1:-1] = (z[:-2] + 2 * z[1:-1] + z[2:]) / 4
    return [(float(a), float(b)) for a, b in zip(x, z)]


def _join(lines, reach=45.0, back=38.0):
    """Every road end that stops near another road is brought to meet it squarely: the last stretch (where the
    route found on the coarse grid wobbles beside the older road) is replaced by one easy run-in that ends exactly
    on the other road's line."""
    def dense(pts, step=4.0):
        p = np.asarray(pts, np.float64)
        seg = np.hypot(*np.diff(p, axis=0).T)
        t = np.concatenate([[0.0], np.cumsum(seg)])
        if t[-1] < step:
            return p
        u = np.linspace(0.0, t[-1], max(2, int(t[-1] / step) + 1))
        return np.stack([np.interp(u, t, p[:, 0]), np.interp(u, t, p[:, 1])], 1)
    L = [[t, dense(p)] for t, p in lines if len(p) >= 2]
    for _ in range(2):
        for i, (tier, p) in enumerate(L):
            for end in (0, -1):
                if len(p) < 6:
                    break
                e = p[end]
                best = None
                for j, (_, q) in enumerate(L):
                    if j == i:
                        continue
                    d = ((q - e) ** 2).sum(1)
                    k = int(np.argmin(d))
                    if d[k] < reach * reach and (best is None or d[k] < best[0]):
                        best = (float(d[k]), q[k].copy())
                if best is None or best[0] < 1.0:
                    continue
                J = best[1]
                far = np.hypot(*(p - J).T) > back
                if end == -1:
                    cut = len(p) - 1
                    while cut > 1 and not far[cut]:
                        cut -= 1
                    keep = p[:cut + 1]
                    if len(keep) < 2:
                        continue
                    a = keep[-1]
                    k_ = max(2, int(np.hypot(*(J - a)) / 4.0))
                    tail = np.stack([a + (J - a) * f for f in np.linspace(0, 1, k_ + 1)[1:]])
                    p = np.concatenate([keep, tail])
                    lo = max(1, len(keep) - 6)
                    for _r in range(4):         # round the corner where the run-in starts; the end itself stays put
                        p[lo:-1] = (p[lo - 1:-2] + 2 * p[lo:-1] + p[lo + 1:]) / 4.0
                else:
                    cut = 0
                    while cut < len(p) - 2 and not far[cut]:
                        cut += 1
                    keep = p[cut:]
                    if len(keep) < 2:
                        continue
                    a = keep[0]
                    k_ = max(2, int(np.hypot(*(J - a)) / 4.0))
                    head = np.stack([J + (a - J) * f for f in np.linspace(0, 1, k_ + 1)[:-1]])
                    p = np.concatenate([head, keep])
                    hi = min(len(p) - 1, len(head) + 6)
                    for _r in range(4):
                        p[1:hi] = (p[0:hi - 1] + 2 * p[1:hi] + p[2:hi + 1]) / 4.0
                L[i][1] = p
    return [(t, [(float(a), float(b)) for a, b in p]) for t, p in L]


def causeways(h, cell, lines, log=lambda m: None):
    """Wherever a road would run under water it is carried on a low earth causeway."""
    n = h.shape[0]
    wet = Image.new("L", (n, n), 0)
    wd = ImageDraw.Draw(wet)
    fords = 0
    for tier, pts in lines:
        was = False
        for x, z in pts:
            gx_, gy_ = int(np.clip(x / cell, 0, n - 1)), int(np.clip((n - 1) - z / cell, 0, n - 1))
            low_ = h[gy_, gx_] < 1.6
            if low_:
                q = 17.0 / cell
                wd.ellipse([gx_ - q, gy_ - q, gx_ + q, gy_ + q], fill=255)
            fords += int(low_ and not was)
            was = low_
    if fords:
        wm = box_blur(np.asarray(wet, np.float32) / 255.0, max(1, int(8.0 / cell)))
        h[:] = h + (np.maximum(h, 2.0) - h) * np.clip(wm * 1.6, 0, 1)
        log(f"Water crossings: {fords} earth causeways carry the roads over water.")
    return fords


def plan(h, spec, log=lambda m: None, sculpt=None, shapes=None, lock=None):
    """Lays out the island. Changes h (lots levelled) and returns the plan; the roads are graded by the caller.
    sculpt is the hand-sculpted layer that will be laid on afterwards: the plan is made looking at the land WITH
    it, so roads and lots keep clear of sculpted lakes and mountains. shapes are the lakes, rivers, mountains and
    airfields drawn in the Studio. lock is an earlier plan to keep exactly (same lots, same roads)."""
    shapes = shapes or []
    n = h.shape[0]
    size_m = float(spec["size_m"])
    cell = size_m / n
    seed = int(spec.get("seed", 1))
    rng = np.random.default_rng(seed + 404 + 7919 * int(spec.get("plan_seed", 0)))
    RIVER.clear()
    if spec.get("relief") and not spec.get("_reshaped"):
        reshape_interior(h, spec, log)
        spec["_reshaped"] = True
    if spec.get("lakes", True) and not any(u.get("type") in ("lake", "river") for u in shapes):
        _water(h, cell, seed, log)      # Atlas only adds its own lakes and river when none were drawn by hand
    hd = h if sculpt is None else h + sculpt        # the land the plan is made for
    step = max(1, int(round(20.0 / cell)))
    hc = hd[::step, ::step].astype(np.float32)
    m = hc.shape[0]
    cc = cell * step
    off = (n - 1 - (m - 1) * step) * cell
    c2w = lambda cx, cy: (cx * cc, (m - 1 - cy) * cc + off)
    w2c = lambda x, z: (int(np.clip(round(x / cc), 0, m - 1)), int(np.clip(round((m - 1) - (z - off) / cc), 0, m - 1)))

    land = hc > 1.2
    from .locations import mainland_mask
    main = mainland_mask(hd)[::step, ::step][:m, :m] & land
    slope = box_blur(slope_deg(hc, cc), 1)
    cd = distance_cells(~land, max_d=140).astype(np.float32) * cc          # metres to the sea
    relief = hc - box_blur(hc, max(2, int(240 / cc)))                       # + on hills and ridges, - in valleys
    land_km2 = float(main.sum()) * cc * cc / 1e6
    scale = float(np.clip(land_km2 / 110.0, 0.12, 1.6)) * float(spec.get("site_scale", 1.0))
    flat = {}

    def flat_at(r):
        k = max(1, int(r / cc))
        if k not in flat:
            flat[k] = box_blur(slope, k)
        return flat[k]

    edge = np.zeros((m, m), bool)
    sites, by_type = [], {}
    yy, xx = np.mgrid[0:m, 0:m]

    def add(kind, cx, cy, r, label):
        x, z = c2w(cx, cy)
        gy_, gx_ = np.gradient(box_blur(hc, 4)[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]) if 2 <= cx < m - 2 and 2 <= cy < m - 2 else (np.zeros((1, 1)), np.zeros((1, 1)))
        ang = math.degrees(math.atan2(float(gx_.mean()), float(gy_.mean())))      # along the contour (map y runs south)
        stretch = dict(airfield=2.3, roadside=1.5, port=1.5).get(kind, float(1.05 + 0.4 * rng.random()))
        a = r * stretch
        s = dict(id=f"S{len(sites) + 1:03d}", type=kind, label=label, x=round(float(x), 1), z=round(float(z), 1), r=float(r),
                 a=round(a, 1), b=round(r * r / a, 1), angle=round(ang + float(rng.normal(0, 8)), 1),
                 tilt=dict(airfield=0.006, port=0.0, landmark=0.0, outpost=0.01, city=0.03, town=0.03).get(kind, 0.022),
                 lumps=[(k, float(0.05 + 0.07 * rng.random()), float(rng.random() * 6.283)) for k in (2, 3, 4, 5, 7)],
                 _c=(cx, cy))
        sites.append(s); by_type.setdefault(kind, []).append(s)
        return s

    def pick(kind, count, r, label, score, ok, gap, tries=500):
        """Takes the best-scoring spots one at a time, each clear of every lot already chosen."""
        count = max(1, int(round(count * scale))) if count else 0
        pad = int((r + 140) / cc) + 1
        if kind != "port":      # dry ground only: no lot reaches down onto the beach or into water
            ok = ok & (box_blur((hc < 2.4).astype(np.float32), max(1, int(r * 1.2 / cc))) < 0.01)
        okm = ok & (xx > pad) & (xx < m - pad) & (yy > pad) & (yy < m - pad)
        s = np.where(okm, score + rng.random((m, m)).astype(np.float32) * 0.35, -1e9).astype(np.float32)
        got = []
        for _ in range(tries):
            if len(got) >= count:
                break
            i = int(np.argmax(s))
            if s.flat[i] < -1e8:
                break
            cy, cx = divmod(i, m)
            x, z = c2w(cx, cy)
            clash = any(math.hypot(x - t["x"], z - t["z"]) < t["a"] + r * 1.3 + 45 for t in sites)
            k = max(2, int((gap if not clash else r * 0.6) / cc))
            s[max(0, cy - k):cy + k + 1, max(0, cx - k):cx + k + 1] = -1e9
            if not clash:
                got.append(add(kind, cx, cy, r, label))
        return got

    TN = dict(main=1, minor=2, track=3, path=4)
    lines = []
    if lock:
        sites = [dict(t) for t in lock["sites"]]
        lines = [(t, [(float(x), float(z)) for x, z in pts]) for t, pts in lock["roads"]]
        log(f"Island plan: locked. Keeping the same {len(sites)} lots and the same roads as before.")
    else:
        T = {k: (c, r, lab) for k, c, r, lab in SITES}

        def want(kind):
            return T[kind]

        # ---- the big places first: they decide where the roads have to go
        c, r, lab = want("city")
        f = flat_at(r)
        pick("city", c, r, lab, -f - np.abs(cd - 420) / 380, main & (f < 5.0) & (cd > 160) & (cd < 1300) & (hc > 3) & (hc < 60), 3300)
        c, r, lab = want("airfield")
        f = flat_at(r)
        drawn = [u for u in shapes if u.get("type") == "airfield" and len(u.get("pts") or []) >= 2]
        for u in drawn:        # airfields drawn by hand go exactly where they were drawn
            (ax, az), (bx, bz) = u["pts"][0], u["pts"][-1]
            s_ = add("airfield", *w2c((ax + bx) / 2, (az + bz) / 2), r, lab + " (placed by hand)")
            s_.update(x=round((ax + bx) / 2, 1), z=round((az + bz) / 2, 1), a=round(math.hypot(bx - ax, bz - az) / 2 + 60, 1), b=70.0,
                      angle=round(math.degrees(math.atan2(bz - az, bx - ax)), 1), lumps=[(2, 0.0, 0.0)], user=True)
        for tx_, tz_ in (() if drawn else AIR.get("targets") or ()):       # one in the north-middle, one in the south-middle
            near_ = np.hypot(xx * cc - tx_, (m - 1 - yy) * cc + off - tz_) < 1100.0
            pick("airfield", 1.0 / max(scale, 1e-6), r, lab, -f * 2, main & near_ & (f < 7.0) & (cd > 200) & (hc > 3), 2500)
        for lim in (() if (drawn or by_type.get("airfield")) else (3.0, 4.2, 5.5)):
            if pick("airfield", c - len(by_type.get("airfield", [])), r, lab, -f * 2, main & (f < lim) & (cd > 250) & (hc > 3), 4000):
                if len(by_type.get("airfield", [])) >= max(1, int(round(c * scale))):
                    break
        c, r, lab = want("port")
        f = flat_at(r)
        pick("port", c, r, lab, -f, main & (f < 8.0) & (cd > 45) & (cd < 135) & (hc > 1.5), 2400)
        c, r, lab = want("town")
        f = flat_at(r)
        pick("town", c, r, lab, -f - np.clip(cd - 2500, 0, None) / 1500, main & (f < 5.5) & (cd > 130) & (hc > 3), 1900)
        c, r, lab = want("military")
        f = flat_at(r)
        pick("military", c, r, lab, -f + np.clip(cd, 0, 2500) / 900, main & (f < 6.5) & (cd > 700) & (hc > 4), 2600)

        # ---- roads: a few main ones that follow the coast and the valleys
        wander = fbm(m, beta=2.4, seed=seed + 409)         # roads drift a little even over level ground, as real ones do
        cost = (1.0 + (slope / 6.5) ** 2) * (0.55 + 1.9 * wander) + np.where(cd < 60, 2.5, 0.0)
        riv = np.zeros((m, m), bool)                # the river can be crossed (on a causeway); the sea and the lakes cannot
        if RIVER.get("mask") is not None:
            riv = box_blur(RIVER["mask"][::step, ::step][:m, :m].astype(np.float32), 1) > 0.05
        rim = Image.new("L", (m, m), 0)
        for u in shapes:        # rivers drawn by hand can be crossed too
            if u.get("type") == "river" and len(u.get("pts") or []) >= 2:
                ImageDraw.Draw(rim).line([((x / cc), (m - 1) - (z - off) / cc) for x, z in u["pts"]], fill=255,
                                         width=max(3, int((float(u.get("width", 30)) + 70) / cc)))
        riv |= np.asarray(rim) > 127
        cost = np.where(hc < 0.8, np.where(riv, 45.0, 4000.0), cost).astype(np.float32)
        road = np.zeros((m, m), bool)
        tier_of = np.zeros((m, m), np.uint8)      # 1 main, 2 minor, 3 track, 4 path
        TN = dict(main=1, minor=2, track=3, path=4)
        lines = []                                # (tier, [(x, z), ...])

        def route(a, b, tier, c=None, reuse=True):
            base = cost if c is None else c
            path = _astar(np.where(road, base * 0.15, base) if reuse else base, a, b)
            if not path or any(hc[y, x] < 0.8 and not riv[y, x] for x, y in path):
                return False
            run = []
            def flush():
                if len(run) >= 3:
                    pts = _smooth([c2w(x, y) for x, y in run[::2] + [run[-1]]]) if len(run) > 4 else [c2w(x, y) for x, y in run]
                    lines.append((tier, [(float(x), float(z)) for x, z in pts]))
            prev = None
            for x, y in path:              # only the new stretches become road: where it joins an older road it stops
                if road[y, x]:
                    if run:
                        run.append((x, y)); flush(); run = []
                    prev = (x, y)
                else:
                    if not run and prev is not None:
                        run.append(prev)
                    run.append((x, y))
            flush()
            for x, y in path:
                if not road[y, x]:
                    road[y, x] = True; tier_of[y, x] = TN[tier]
            return True

        def to_network(cx, cy, tier, far=10 ** 9):
            if not road.any():
                return False
            ry, rx = np.nonzero(road)
            d2 = (rx - cx) ** 2 + (ry - cy) ** 2
            k = int(np.argmin(d2))
            if d2[k] * cc * cc > far * far:
                return False
            return route((cx, cy), (int(rx[k]), int(ry[k])), tier)

        my, mx = np.nonzero(main)
        if len(mx):
            ox, oy = float(mx.mean()), float(my.mean())
            ang = np.arctan2(yy - oy, xx - ox)
            coastal = [s for s in sites if s["type"] in ("city", "town", "port") and cd[s["_c"][1], s["_c"][0]] < 950]
            stops = sorted(((math.atan2(s["_c"][1] - oy, s["_c"][0] - ox), s["_c"]) for s in coastal), key=lambda t: t[0])
            ring = main & (cd > 180) & (cd < 650) & (slope < 9)
            filled = list(stops)
            angs = [t[0] for t in stops] or [-math.pi]
            for i in range(len(angs) if stops else 1):       # bridge the long empty stretches of coast with waypoints
                a0 = angs[i]
                a1 = angs[(i + 1) % len(angs)] + (2 * math.pi if i + 1 >= len(angs) else 0)
                gap = a1 - a0 if stops and len(stops) > 1 else 2 * math.pi
                k = int(gap // math.radians(26))
                for j in range(1, k + 1):
                    t = a0 + gap * j / (k + 1)
                    t = (t + math.pi) % (2 * math.pi) - math.pi
                    near = ring & (np.abs((ang - t + math.pi) % (2 * math.pi) - math.pi) < math.radians(5))
                    if near.any():
                        sc = np.where(near, -slope - np.abs(cd - 380) / 200, -1e9)
                        cy, cx = divmod(int(np.argmax(sc)), m)
                        filled.append((t, (cx, cy)))
            filled.sort(key=lambda t: t[0])
            loop_cost = cost * (1.0 + np.clip((cd - 350) / 500, 0, 3) * 0.7)
            W = [c_ for _, c_ in filled]
            done = 0
            for i in range(len(W)):
                if len(W) > 1 and route(W[i], W[(i + 1) % len(W)], "main", loop_cost, reuse=False):
                    done += 1
            # across the island: opposite sides of the ring joined through the middle
            for j in range(3 if len(W) >= 6 else 1 if len(W) >= 3 else 0):
                a = W[(j * len(W)) // 3]
                b = W[((j * len(W)) // 3 + len(W) // 2) % len(W)]
                route(a, b, "main")
            # the empty middle: a crossroads town where the land is furthest from any road, joined to both sides
            for _ in range(int(round(2 * min(scale, 1.0)))):
                if not road.any() or len(W) < 4:
                    break
                far = distance_cells(road, max_d=120).astype(np.float32) * cc
                f_ = flat_at(190)
                dry_ = box_blur((hc < 2.4).astype(np.float32), max(2, int(330 / cc))) < 0.005
                sc = np.where(main & (f_ < 7.0) & (hc > 4) & dry_, far - f_ * 60, -1e9)
                cy, cx = divmod(int(np.argmax(sc)), m)
                if sc[cy, cx] < 1400:
                    break
                hub = add("town", cx, cy, 190, "Town (inland crossroads)")
                near = sorted(W, key=lambda w_: (w_[0] - cx) ** 2 + (w_[1] - cy) ** 2)[:max(4, len(W) // 2)]
                a = near[0]
                a_ang = math.atan2(a[1] - cy, a[0] - cx)
                b = max(near, key=lambda w_: abs((math.atan2(w_[1] - cy, w_[0] - cx) - a_ang + math.pi) % (2 * math.pi) - math.pi))
                route((cx, cy), a, "main")
                route((cx, cy), b, "main")
            for s in sites:
                cx, cy = s["_c"]
                if not road[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3].any():
                    to_network(cx, cy, "main" if s["type"] in ("city", "town", "airfield") else "minor")

        def road_dist():
            return distance_cells(road, max_d=80).astype(np.float32) * cc if road.any() else np.full((m, m), 1e4, np.float32)

        def settled(rad):
            out = np.zeros((m, m), bool)
            for s in sites:
                if s["type"] in ("city", "town", "village", "port", "airfield", "military", "industrial"):
                    cx, cy = s["_c"]
                    k = int((s["a"] + rad) / cc)
                    out[max(0, cy - k):cy + k + 1, max(0, cx - k):cx + k + 1] = True
            return out

        # ---- the smaller places, set out along and off those roads
        rd = road_dist()
        c, r, lab = want("industrial")
        f = flat_at(r)
        for s in pick("industrial", c, r, lab, -f, main & (f < 6.5) & (rd > 70) & (rd < 600) & (hc > 3), 1400):
            to_network(*s["_c"], "minor")
        c, r, lab = want("village")
        f = flat_at(r)
        on_road = int(round(c * 0.6))
        pick("village", on_road, r, lab, -f, main & (f < 6.5) & (rd < 70) & (hc > 3) & ~settled(350), 850)
        rd = road_dist()
        for s in pick("village", c - on_road, r, lab, -f - np.abs(rd - 600) / 500, main & (f < 6.5) & (rd > 320) & (rd < 1100) & (hc > 3) & (cd > 120) & ~settled(350), 850):
            to_network(*s["_c"], "minor")
        rd = road_dist()
        mains = tier_of == 1
        c, r, lab = want("roadside")
        f = flat_at(r)
        pick("roadside", c, r, lab, -f, mains & (f < 9) & ~settled(450) & (hc > 2.5), 900)
        c, r, lab = want("outpost")
        half = int(round(c * 0.45))
        pick("outpost", half, r, lab + " (road checkpoint)", -flat_at(r), (road & (tier_of <= 2)) & (flat_at(r) < 10) & ~settled(600) & (hc > 2.5), 1300)
        tops = relief - 0.25 * flat_at(60)
        for s in pick("outpost", c - half, r, lab + " (hilltop)", tops, main & (relief > 6) & (flat_at(60) < 17) & (rd > 120) & (rd < 1300), 1200):
            to_network(*s["_c"], "track")
        c, r, lab = want("farm")
        f = flat_at(r)
        rd = road_dist()
        for s in pick("farm", c, r, lab, -f - np.abs(rd - 200) / 300, main & (f < 7.5) & (rd > 90) & (rd < 520) & (cd > 200) & (hc > 3) & ~settled(120), 520):
            to_network(*s["_c"], "track")
        c, r, lab = want("landmark")
        peaks = int(round(c * 0.6))
        rd = road_dist()
        for s in pick("landmark", peaks, r, lab + " (summit)", relief + hc / 40.0, main & (relief > 9) & (flat_at(60) < 20), 1500):
            to_network(*s["_c"], "track", far=2500)
        crowd = box_blur(land.astype(np.float32), max(2, int(320 / cc)))
        for s in pick("landmark", c - peaks, r, lab + " (headland)", -crowd * 6 - flat_at(r) * 0.2, main & (cd > 45) & (cd < 140) & (flat_at(r) < 12) & (hc > 2), 2200):
            to_network(*s["_c"], "track", far=2500)
        c, r, lab = want("camp")
        rd = road_dist()
        f = flat_at(r)
        for s in pick("camp", c - 4, r, lab, rd / 150.0 - f * 0.4, main & (f < 10) & (rd > 330) & (cd > 280) & (hc > 3), 650):
            to_network(*s["_c"], "path", far=1800)
        pick("camp", 4, r, lab + " (small island, no road)", -f, land & ~main & (f < 9) & (cd > 50) & (hc > 2.5), 500)

    for s in sites:
        s["cleared"] = True
        s["big"] = s["type"] in CLEARED
        if not s.get("user"):       # a lot drawn by hand was already shaped in the Studio
            _level_lot(h, cell, s)
    # ---- the fields the ground painter and the tree planter work from, on the height grid
    hf = h if sculpt is None else h + sculpt
    hb = box_blur(hf, 1)
    sl = slope_deg(hb, cell)
    rel = hf - box_blur(hf, max(2, int(180 / cell)))
    v = 0.80 + 0.14 * np.clip(-rel / 6.0, -1, 1)
    v *= 1.0 - 0.8 * smoothstep(27.0, 41.0, sl)
    v *= 0.70 + 0.44 * fbm(n, beta=2.2, seed=seed + 311)
    glade = _rank(fbm(n, beta=1.7, seed=seed + 317))
    v *= 1.0 - 0.93 * smoothstep(0.945, 0.962, glade) * (sl < 11)
    # the island is not one carpet of trees. Three things open it up the way real tropical islands are open:
    # grassy tops on the gentle high ground, a thin palm belt behind the beaches, and thinner forest up high.
    landh = hf[hf > 2.0]
    h_mid, h_top = (float(np.quantile(landh, 0.55)), float(np.quantile(landh, 0.985))) if landh.size else (10.0, 100.0)
    high = np.clip((hf - h_mid) / max(h_top - h_mid, 1.0), 0, 1)
    m_noise = _rank(fbm(n, beta=2.5, seed=seed + 367))
    meadow = smoothstep(0.60, 0.74, 0.50 * m_noise + 0.30 * np.clip(rel / 9.0, 0, 1) + 0.28 * high) * (sl < 13) * (hf > 6)
    v = v * (1.0 - 0.96 * meadow) * (1.0 - 0.30 * high)
    k_sea = max(2, int(round(110.0 / cell)))
    sea_d = distance_cells(hf < 1.2, max_d=k_sea + 1).astype(np.float32) * cell
    belt = 1.0 - smoothstep(45.0, 110.0, sea_d)
    v = v * (1.0 - 0.62 * belt)
    tone = np.clip(0.5 + 0.9 * (m_noise - 0.5) * 0.5 - 0.22 * high + 0.25 * np.clip(-rel / 8.0, -1, 1) - 0.18 * meadow, 0, 1)
    im = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(im)
    for tier, pts in lines:
        d.line([(x / cell, (n - 1) - z / cell) for x, z in pts], fill=255, width=max(1, int(round(ROAD_WIDTH[tier] / cell))))
    road_core = np.asarray(im, np.float32) / 255.0 > 0.5
    big_im = Image.new("L", (n, n), 0)
    bd = ImageDraw.Draw(big_im)
    for s in sites:
        d.polygon([(x / cell, (n - 1) - z / cell) for x, z in _outline(s)], fill=255)
        if s["big"]:
            bd.polygon([(x / cell, (n - 1) - z / cell) for x, z in _outline(s)], fill=255)
    core = np.asarray(im, np.float32) / 255.0
    yard = (np.asarray(big_im) > 127) & ~road_core
    # farmland round the towns and villages: uneven plots of pasture, tilled earth and palm or banana groves,
    # with the jungle left standing in lines between them
    kind = np.zeros((n, n), np.uint8)                 # 1 pasture, 2 tilled, 3 and 5 groves (two row directions), 4 yard
    kind[yard] = 4
    kind[(meadow > 0.5) & (kind == 0) & ~road_core] = 6           # open grassy high ground
    plots = 0
    for s in sites:
        reach = dict(city=620.0, town=520.0, village=340.0).get(s["type"])
        if not reach:
            continue
        R = int((s["a"] + reach) / cell)
        gx, gy = int(round(s["x"] / cell)), int(round((n - 1) - s["z"] / cell))
        x0, x1, y0, y1 = max(0, gx - R), min(n, gx + R + 1), max(0, gy - R), min(n, gy + R + 1)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        gap = float(85 + 45 * rng.random()) / cell
        t = math.radians(s["angle"])
        seeds = []
        for i in range(-int(R / gap) - 1, int(R / gap) + 2):
            for j in range(-int(R / gap) - 1, int(R / gap) + 2):
                u, w_ = (i + 0.7 * rng.random()) * gap, (j + 0.7 * rng.random()) * gap
                sx, sy = gx + u * math.cos(t) - w_ * math.sin(t), gy + u * math.sin(t) + w_ * math.cos(t)
                if x0 <= sx < x1 and y0 <= sy < y1:
                    seeds.append((sx, sy))
        if len(seeds) < 3:
            continue
        d1 = np.full(X.shape, 1e9, np.float32); d2 = d1.copy(); who = np.zeros(X.shape, np.int32)
        for i, (sx, sy) in enumerate(seeds):
            dd = np.hypot(X - sx, Y - sy)
            closer = dd < d1
            d2 = np.where(closer, d1, np.minimum(d2, dd))
            who = np.where(closer, i, who)
            d1 = np.where(closer, dd, d1)
        hedge = (d2 - d1) < (9.0 / cell)
        for i, (sx, sy) in enumerate(seeds):
            far = math.hypot(sx - gx, sy - gy) * cell
            iy, ix = int(np.clip(sy, 0, n - 1)), int(np.clip(sx, 0, n - 1))
            if far > (s["a"] if s["type"] == "village" else 0) + reach * (0.45 + 0.55 * rng.random()) or (s["type"] == "village" and far < 55):
                continue
            if sl[iy, ix] > 7.5 or hf[iy, ix] < 3.2 or rng.random() < 0.28:
                continue
            k_ = int(rng.choice([1, 2, 3, 5], p=[0.36, 0.22, 0.21, 0.21]))
            mine = (who == i) & ~hedge & (sl[y0:y1, x0:x1] < 10) & (hf[y0:y1, x0:x1] > 2.8) & (kind[y0:y1, x0:x1] == 0) & ~road_core[y0:y1, x0:x1]
            kind[y0:y1, x0:x1][mine] = k_
            plots += 1
    k = max(1, int(round(22.0 / cell)))
    soft = box_blur(box_blur(core, k), k)
    jit = np.tile(_rank(fbm(256, beta=1.5, seed=seed + 331)), (n // 256 + 1, n // 256 + 1))[:n, :n]
    keep = smoothstep(0.05, 0.78, 1.0 - soft * 1.5 + (jit - 0.5) * 1.1)       # ragged, thinning edges
    v = np.clip(v, 0, 0.93) * keep
    v[(kind > 0) & (kind != 4) & (kind != 6)] = 0.0                                          # fields are open; their hedges keep the jungle
    lone = (core > 0.5) & (soft < 0.86) & (jit > 0.78)                         # a few trees left standing at a lot's rim
    v = np.where(core > 0.5, np.where(lone, 0.10, 0.0), v)
    im2 = Image.new("L", (n, n), 0)                                            # but never on a road
    d2 = ImageDraw.Draw(im2)
    for tier, pts in lines:
        d2.line([(x / cell, (n - 1) - z / cell) for x, z in pts], fill=255, width=max(1, int(round(ROAD_WIDTH[tier] / cell))))
    v[np.asarray(im2) > 127] = 0.0
    v[hf < 2.0] = 0.0
    spacing = 5.0
    trees = float(v.sum()) * cell * cell / (spacing * spacing)
    if trees > MAX_TREES - 100_000:
        v *= (MAX_TREES - 100_000) / trees
        log(f"Jungle: thinned evenly to about {MAX_TREES - 100_000:,} trees so the map stays smooth to play (it wanted {int(trees):,}).")
    # rock: steep faces, ridgelines and gullies, broken up so it comes in patches
    rs = smoothstep(27.0, 39.0, sl) + 0.6 * ((rel > 4) & (sl > 14)) + 0.5 * ((rel < -4) & (sl > 16))
    rs = rs * (_rank(fbm(n, beta=1.9, seed=seed + 347)) > 0.45) * (core < 0.5) * (hf > 2.5)
    rocks = []
    want_n = int(land_km2 * 7.0 * float(spec.get("rock_scale", 1.0)))
    p = rs.ravel().astype(np.float64)
    if p.sum() > 0 and want_n > 0:
        idx = rng.choice(p.size, size=min(want_n, int((p > 0).sum())), replace=False, p=p / p.sum())
        rim = Image.new("L", (n, n), 0)
        rdraw = ImageDraw.Draw(rim)
        for i in idx:
            gy, gx = divmod(int(i), n)
            x, z, r = gx * cell, (n - 1 - gy) * cell, float(8 + 14 * rng.random())
            rocks.append(("rocks", x, z, r))
            if rng.random() < 0.33:
                rocks.append(("bigrocks", x, z, float(12 + 14 * rng.random())))
        rock_f = np.zeros((n, n), np.float32)
    else:
        rock_f = np.zeros((n, n), np.float32)
    FIELDS.clear()
    worn = np.tile(_rank(fbm(256, beta=1.6, seed=seed + 359)), (n // 256 + 1, n // 256 + 1))[:n, :n]
    grass_f = np.isin(kind, (1, 3, 5, 6)) | ((kind == 4) & (worn <= 0.76))
    dirt_f = (kind == 2) | ((kind == 4) & (worn > 0.76))
    FIELDS.update(density=v.astype(np.float32), rock=rock_f.astype(np.float32), key=(n, seed), kind=kind,
                  grass=grass_f.astype(np.float32), dirt=dirt_f.astype(np.float32), tone=tone.astype(np.float32))
    log(f"Farmland: {plots} plots of pasture, tilled earth and palm and banana groves round the towns and villages.")

    from .terrain import highway_lines
    joined = []
    for tier, pts in lines:      # each stretch smoothed into long easy curves (never joined: a join can double back)
        joined += [(tier, [(float(a), float(b)) for a, b in q]) for q in highway_lines([pts])]
    if not lock:                 # a kept plan's roads are already smooth
        lines = joined
    lines = _join(lines)         # side roads run squarely into the road they meet
    causeways(h, cell, lines, log)
    clear = []
    for s in sites:      # the heart of every opened lot stays free of bushes and lone trees too
        if not s["cleared"]:
            continue
        ang = math.radians(s["angle"])
        for t in (-0.55, 0.0, 0.55):
            clear.append((s["x"] + t * s["a"] * math.cos(ang), s["z"] + t * s["a"] * math.sin(ang), s["b"] * 0.8))
    for s in sites:
        s.pop("_c", None)
    km = {t: 0.0 for t in TN}
    for tier, pts in lines:
        km[tier] += sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)) / 1000.0
    counts = {}
    for s in sites:
        counts[s["type"]] = counts.get(s["type"], 0) + 1
    log("Island plan: " + ", ".join(f"{v_} {k_}" for k_, v_ in counts.items()) + f" - {len(sites)} building lots in all.")
    log(f"Island plan: {km['main']:.0f} km of main road, {km['minor']:.0f} km of side road, {km['track']:.0f} km of track, "
        f"{km['path']:.0f} km of footpath; {len(rocks):,} rock outcrops on the steep ground.")
    return dict(sites=sites, roads=[(t, p) for t, p in lines], rocks=rocks, clear=clear)
