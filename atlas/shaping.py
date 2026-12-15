"""Hand shaping for the map generator: brush strokes from the terrain editor, and flat building spots.

Strokes are kept with the map's settings (spec["sculpt"]) as [mode, x, z, radius, strength] in metres, so the same
land comes back every time the map is rebuilt or its code is shared. Building spots (spec["spots"]) are levelled
pads Atlas finds by itself on flat-ish ground; people remove the ones they don't want and add their own.
"""
import math
import numpy as np

MODES = ("raise", "lower", "flatten", "smooth")
SPOT_SIZES = {"small": 40.0, "medium": 75.0, "large": 125.0}     # half the width across: 80, 150 and 250 m


def make_shape(rng):
    """A natural outline for one building spot: stretched one way by a random amount, with a few gentle bulges
    and dents round its edge. Every spot gets its own."""
    return dict(stretch=float(rng.uniform(1.0, 1.7)), angle=float(rng.uniform(0, math.pi)),
                amp=[float(rng.uniform(0.04, 0.16)) / k ** 0.5 for k in (2, 3, 4, 5)],
                phase=[float(rng.uniform(0, 2 * math.pi)) for _ in range(4)])


def spot_t(s, X, Z):
    """How far (X, Z) is from a spot's middle, as a share of the way to its edge in that direction: under 1
    inside the spot, 1 on its edge."""
    r = float(s["r"])
    sh = s.get("shape")
    dx, dz = np.asarray(X, np.float64) - s["x"], np.asarray(Z, np.float64) - s["z"]
    if not sh:
        return np.hypot(dx, dz) / r
    ca, sa = math.cos(sh["angle"]), math.sin(sh["angle"])
    u, v = dx * ca + dz * sa, -dx * sa + dz * ca
    k = sh["stretch"] ** 0.5
    d = np.hypot(u / k, v * k)
    ang = np.arctan2(v, u)
    wob = 1.0 + sum(a * np.sin((i + 2) * ang + p) for i, (a, p) in enumerate(zip(sh["amp"], sh["phase"])))
    return d / (r * np.maximum(wob, 0.6))


def spot_reach(s):
    """The furthest a spot's edge gets from its middle, in metres."""
    sh = s.get("shape")
    if not sh:
        return float(s["r"])
    return float(s["r"]) * sh["stretch"] ** 0.5 * (1.0 + sum(sh["amp"]))


def spot_extent(s):
    """Rough length x width of a spot, in metres."""
    sh = s.get("shape") or dict(stretch=1.0)
    k = sh["stretch"] ** 0.5
    return 2 * float(s["r"]) * k, 2 * float(s["r"]) / k


def mark_spot(occ, s, grow=1.08):
    """Keeps trees, rocks and bushes off the whole of a spot's natural outline (not just a circle round it)."""
    R = spot_reach(s) * grow + 6.0
    g = np.arange(-R, R + 0.1, 10.0)
    X, Z = np.meshgrid(s["x"] + g, s["z"] + g)
    inside = spot_t(s, X, Z) < grow
    for x, z in zip(X[inside], Z[inside]):
        occ.mark_disc(float(x), float(z), 8.0)


def _window(h, cell, x, z, r):
    """Index window and fall-off (1 in the middle, 0 at the edge) of a round brush at world x, z."""
    n = h.shape[0]
    size_m = n * cell
    gx, gy = x / cell, (size_m - z) / cell
    rc = max(1.0, r / cell)
    x0, x1 = max(0, int(gx - rc) - 1), min(n, int(gx + rc) + 2)
    y0, y1 = max(0, int(gy - rc) - 1), min(n, int(gy + rc) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - gx, yy - gy) / rc
    t = np.clip(1.0 - d, 0.0, 1.0)
    fall = (t * t * (3.0 - 2.0 * t)).astype(np.float32)        # smooth edge, no ridge where the brush ends
    return (y0, y1, x0, x1), fall


def apply_strokes(h, spec, log=lambda s: None):
    """Lays the terrain editor's brush strokes onto the land, in the order they were made."""
    strokes = spec.get("sculpt") or []
    if not strokes:
        return 0
    n = h.shape[0]
    cell = float(spec["size_m"]) / n
    done = 0
    for st in strokes[:4000]:
        try:
            mode, x, z, r, amt = str(st[0]), float(st[1]), float(st[2]), float(st[3]), float(st[4])
        except (TypeError, ValueError, IndexError):
            continue
        if mode not in MODES or r <= 0:
            continue
        w = _window(h, cell, x, z, min(r, 2000.0))
        if w is None:
            continue
        (y0, y1, x0, x1), fall = w
        sub = h[y0:y1, x0:x1]
        k = float(np.clip(amt, 0.0, 10.0)) / 10.0
        if mode == "raise":
            sub += fall * (1.5 + 10.0 * k)                       # metres added in the middle of one dab
        elif mode == "lower":
            sub -= fall * (1.5 + 10.0 * k)
        elif mode == "flatten":
            gy, gx = int(np.clip((float(spec["size_m"]) - z) / cell, 0, n - 1)), int(np.clip(x / cell, 0, n - 1))
            target = float(h[gy, gx])
            a = np.clip(fall * (0.25 + 0.75 * k) * 1.6, 0, 1)
            sub[...] = sub + (target - sub) * a
        else:      # smooth: towards the average of the ground around
            pad = np.pad(sub, 2, mode="edge")
            avg = sum(pad[2 + dy:2 + dy + sub.shape[0], 2 + dx:2 + dx + sub.shape[1]]
                      for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)) / 25.0
            sub[...] = sub + (avg - sub) * np.clip(fall * (0.3 + 0.7 * k), 0, 1)
        done += 1
    log(f"Terrain editor: {done} brush strokes laid on the land.")
    return done


def _slope(h, cell):
    gy, gx = np.gradient(h.astype(np.float32), cell)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def _big_land(land, share=0.1):
    """The landmasses that hold at least a tenth of all the land (the main island, or both of twin islands),
    without the small islands off the coast."""
    from PIL import Image as _Im, ImageDraw as _ID
    if not land.any():
        return land
    im = _Im.fromarray(np.where(land, 255, 0).astype(np.uint8), "L").copy()
    total = int(land.sum())
    keep = np.zeros_like(land)
    for _ in range(400):
        a = np.asarray(im)
        left = np.argwhere(a == 255)
        if not len(left):
            break
        j, i = left[0]
        _ID.floodfill(im, (int(i), int(j)), 128)
        comp = np.asarray(im) == 128
        if comp.sum() >= share * total:
            keep |= comp
        im.paste(0, mask=_Im.fromarray((comp * 255).astype(np.uint8), "L"))
    return keep if keep.any() else land


def find_spots(h, spec, log=lambda s: None):
    """Flat building spots: picked on the flattest open land away from the sea and from each other, minus the
    ones removed by hand, plus the ones added by hand. Returns a list of spots (not yet levelled)."""
    opt = spec.get("spots") or {}
    want = int(np.clip(int(opt.get("count", 0) or 0), 0, 60))
    r = SPOT_SIZES.get(str(opt.get("size") or "medium"), SPOT_SIZES["medium"])
    removed = [(float(p[0]), float(p[1])) for p in (opt.get("removed") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
    added = [(float(p[0]), float(p[1])) for p in (opt.get("added") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
    n = h.shape[0]
    size_m = float(spec["size_m"])
    cell = size_m / n
    step = max(1, int(round(20.0 / cell)))
    hc = h[::step, ::step]
    m = hc.shape[0]
    cc = cell * step
    sl = _slope(hc, cc)
    land = hc > 3.0
    land &= _big_land(land)   # never on a small island off the coast: a road would have to cross the sea to it
    # metres to the sea, roughly: grow the sea a ring at a time
    sea_d = np.full(hc.shape, 1e9, np.float32)
    ring = ~land
    sea_d[ring] = 0
    grown = ring.copy()
    for k in range(1, int(300 / cc) + 1):
        nb = grown.copy()
        nb[1:] |= grown[:-1]; nb[:-1] |= grown[1:]; nb[:, 1:] |= grown[:, :-1]; nb[:, :-1] |= grown[:, 1:]
        new = nb & ~grown
        sea_d[new] = k * cc
        grown = nb
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 6151)
    # how steep the ground is over a whole spot's width, not just at its middle (a 250 m spot needs a wide
    # gentle area, or levelling it would cut deep into the hill)
    from .noise import box_blur
    sl_area = np.maximum(sl, box_blur(sl, max(1, int(r * 0.8 / cc))))
    ok = land & (sea_d > r * 1.4 + 40) & (sl_area < 11.0)
    # never in or beside a lake or stream (a lake bed is flat, so it would otherwise be a favourite)
    wet = spec.get("_wetmask")
    if wet is not None and wet.shape == h.shape and wet.any():
        from PIL import Image as _Im, ImageFilter as _IF
        wc = wet[::step, ::step][:m, :m]
        grow = int((r + 30.0) / cc) * 2 + 1
        wc = np.asarray(_Im.fromarray((wc * 255).astype(np.uint8)).filter(_IF.MaxFilter(min(grow | 1, 41)))) > 0
        ok &= ~wc
    edge = int(max(r + 30.0, 250.0) / cc) + 1            # never right at the edge of the map
    ok[:edge] = ok[-edge:] = False
    ok[:, :edge] = ok[:, -edge:] = False
    score = -sl_area + rng.random(sl.shape) * 4.0
    score[~ok] = -1e9
    order = np.argsort(score, axis=None)[::-1]
    gap = max(3.4 * r, size_m / max(4.0, math.sqrt(max(want, 1)) * 2.2))
    spots = []

    def near(x, z, pts, d):
        return any((x - a) ** 2 + (z - b) ** 2 < d * d for a, b in pts)

    taken = list(added)
    for idx in order:
        if len(spots) >= want:
            break
        j, i = divmod(int(idx), m)
        if score[j, i] < -1e8:
            break
        x, z = i * cc, size_m - j * cc
        if near(x, z, taken, gap) or near(x, z, removed, r + 30.0):
            continue
        taken.append((x, z))
        spots.append(dict(x=round(x, 1), z=round(z, 1), r=r, hand=False, shape=make_shape(rng)))
    def dry(x, z):
        if wet is None or wet.shape != h.shape:
            return True
        i_, j_ = int(np.clip(x / cell, 0, n - 1)), int(np.clip((size_m - z) / cell, 0, n - 1))
        return not wet[max(0, j_ - 2):j_ + 3, max(0, i_ - 2):i_ + 3].any()

    for x, z in added:
        if 0 < x < size_m and 0 < z < size_m and dry(x, z):
            spots.append(dict(x=round(x, 1), z=round(z, 1), r=r, hand=True, shape=make_shape(rng)))
    spots.sort(key=lambda s: (-s["z"], s["x"]))      # numbered north to south, west to east
    for k, s in enumerate(spots):
        s["id"] = f"Y{k + 1:02d}"
    if want or added:
        log(f"Building spots: {len(spots)} flat spots ({len(added)} added by hand, {len(removed)} removed), "
            f"each about {2 * r:.0f} m across, every one its own natural shape.")
    return spots


def level_spots(h, spec, spots, log=lambda s: None):
    """Levels each spot to one height, easing the ground around it so the pad sits naturally in the land."""
    if not spots:
        return
    n = h.shape[0]
    cell = float(spec["size_m"]) / n
    for s in spots:
        r = s["r"]
        # the slope from the pad out to the natural land: wider where the pad sits far above or below the land
        # around it, so it eases in gently instead of standing as a bank or a pit
        w0 = _window(h, cell, s["x"], s["z"], spot_reach(s) + 60.0)
        skirt = max(60.0, r * 0.9)
        if w0 is not None:
            (a0, a1, b0, b1), _ = w0
            yy0, xx0 = np.mgrid[a0:a1, b0:b1].astype(np.float32)
            t0 = spot_t(s, (xx0 + 0.5) * cell, float(spec["size_m"]) - (yy0 + 0.5) * cell)
            sub0 = h[a0:a1, b0:b1]
            inner0 = t0 <= 1.0
            if inner0.any():
                ht0 = max(float(np.median(sub0[inner0])), 2.5)
                ring0 = (t0 > 1.0) & (t0 * r < r + 60.0)
                if ring0.any():
                    skirt = float(np.clip(np.percentile(np.abs(sub0[ring0] - ht0), 90) * 6.0, skirt, 300.0))
        w = _window(h, cell, s["x"], s["z"], spot_reach(s) + skirt)
        if w is None:
            continue
        (y0, y1, x0, x1), _ = w
        size_m = float(spec["size_m"])
        gx, gy = s["x"] / cell, (size_m - s["z"]) / cell
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        tt = spot_t(s, (xx + 0.5) * cell, size_m - (yy + 0.5) * cell)
        d = tt * r                                          # metres from the middle, along the spot's own shape
        sub = h[y0:y1, x0:x1]
        inner = d <= r
        if not inner.any():
            continue
        ht = float(np.median(sub[inner]))
        ht = max(ht, 2.5)                                   # never a pad that floods
        t = np.clip((d - r) / skirt, 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        sub[...] = ht + (sub - ht) * t
        # then smooth the slope round the pad (not the pad itself): no creases where the uneven outline bends,
        # and the blend runs into the natural land without a seam
        from .noise import box_blur
        k_ = max(1, int(round(18.0 / cell)))
        ring = (d - r) / skirt
        # full smoothing over the slope, fading out toward the natural land, and a light touch on the pad's own
        # outer edge (the last few metres), so pad and slope meet without a crease
        wgt = np.where(ring < 0, np.clip(1.0 + ring * skirt / max(8.0, 0.06 * r), 0, 1) * 0.5,
                       np.clip((1.0 - ring) / 0.35, 0, 1)).astype(np.float32)
        for _ in range(4):
            soft = box_blur(sub, k_)
            sub[...] = sub + (soft - sub) * wgt
        s["height"] = round(ht, 1)


def as_sites(spots, size_m, n):
    """Spots as sites the road network, the ground painter and the planting understand."""
    cell = float(size_m) / n
    return [dict(id=s["id"], type="poi", size="S", name=f"Building spot {s['id'][1:]}", hint="", notes="",
                 x=s["x"], z=s["z"], radius=float(spot_reach(s)), height=float(s.get("height", 0.0)), own=True, exits=[],
                 shape=s.get("shape"), r=float(s["r"]),
                 _gx=int(min(max(round(s["x"] / cell), 0), n - 1)), _gy=int(min(max(round(n - 1 - s["z"] / cell), 0), n - 1)))
            for s in spots]


def as_lots(spots):
    """Spots in the form the map export marks with an X (yellow) and lists in the building-lots file."""
    return [dict(id=s["id"], label="Building spot" + (" (added by hand)" if s.get("hand") else ""), x=s["x"], z=s["z"],
                 a=round(spot_extent(s)[0] / 2, 1), b=round(spot_extent(s)[1] / 2, 1), r=s["r"], big=True,
                 height=s.get("height", 0.0), shape=s.get("shape"), reach=round(spot_reach(s), 1)) for s in spots]
