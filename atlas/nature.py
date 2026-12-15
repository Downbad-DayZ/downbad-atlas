"""Nature and the things between places, for maps on land generator 2 (terrain.gen = 2).

The numbers come from measuring five finished maps (Bitterroot, Chiemsee, PNW, Nyheim, Lux) against an Atlas map:

                                      real maps        Atlas before
  trees per hectare inside forest       50 - 170         276
  bushes per km2 of land               860 - 2700        315
  natural rocks per km2                 28 - 800           0
  car wrecks per km2                    23 - 53          0.3
  power poles per km2                   16 - 32          1.9
  land with no trees at all            6 - 15 %          24 %

So forests here are thinner and patchier with undergrowth, deadwood, young trees at their edges, lone trees and
copses out in the open; rocks break out of the steep ground; wrecks sit along the roads; power lines follow them.

Biomes: a map can have one biome or several. With several, the map is split by climate: the colder biomes take
the north and the high ground, the warmer ones the south and the lowlands, with ragged natural borders between.
Maps on generator 1 (Selva and everything built before) never come here, so they rebuild exactly as before."""
import math
import re
import numpy as np
from .noise import fbm, blur, slope_deg

COLD = {"tropical": 0, "dry": 1, "temperate": 2, "northern": 3, "snow": 4}
ROLES = 7          # ground kinds per biome: gravel/beach, dirt, grass, tall grass, forest floor, rock, concrete


def gen2(spec):
    return int(((spec.get("terrain") or {}).get("gen", 1)) or 1) >= 2 and not spec.get("wild")


def biome_list(spec):
    """The biomes this map has, warmest first."""
    t = spec.get("terrain") or {}
    bl = t.get("biomes")
    if isinstance(bl, (list, tuple)):
        bl = [b for b in bl if b in COLD]
    if not bl:
        bl = [t.get("biome") if t.get("biome") in COLD else "temperate"]
    return sorted(set(bl), key=lambda b: COLD[b])


def biome_field(h, spec):
    """For a map with more than one biome: dict(names, score, cuts). score is a grid (north-up) and each cell's
    biome is the number of cuts its score is above. None for a one-biome map."""
    names = biome_list(spec)
    if len(names) < 2 or not gen2(spec):
        return None
    n = min(512, h.shape[0])
    f = max(1, h.shape[0] // n)
    hs = h[::f, ::f][:n, :n].astype(np.float32)
    seed = int(spec.get("seed", 1))
    rows = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None] * np.ones((1, n), np.float32)
    north = 1.0 - rows                                     # row 0 is the north edge: coldest
    land = hs > 0.5
    top = max(float(np.percentile(hs[land], 99)) if land.any() else 1.0, 1.0)
    alt = np.clip(hs / top, 0, 1)
    # which side is cold can be turned by the map's settings: "north" (default), "south", "east", "west"
    side = str((spec.get("terrain") or {}).get("cold_side") or "north")
    if side == "south":
        north = rows
    elif side in ("east", "west"):
        cols = np.linspace(0.0, 1.0, n, dtype=np.float32)[None, :] * np.ones((n, 1), np.float32)
        north = cols if side == "east" else 1.0 - cols
    # the cold-to-warm direction is bent about by two noise fields, so on flat ground (where height says
    # nothing) the border between biomes still wanders instead of running dead straight across the map
    north = north + (fbm(n, beta=2.7, seed=seed + 703) - 0.5) * 0.3 + (fbm(n, beta=2.0, seed=seed + 707) - 0.5) * 0.08
    wob = fbm(n, beta=3.0, seed=seed + 701)
    score = 0.58 * north + 0.34 * alt + 0.28 * (wob - 0.5)
    score = blur(score, 2, 2)
    vals = score[land] if land.any() else score.ravel()
    share = np.array([0.6 if b == "snow" else 1.0 for b in names], np.float64)   # snow is the smaller cap of the map
    edges = np.cumsum(share)[:-1] / share.sum()
    cuts = [float(np.quantile(vals, e)) for e in edges]
    return dict(names=names, score=score.astype(np.float32), cuts=cuts)


def biome_at(field, size_m, xs, zs, jitter=None):
    """Biome number for world points (0 when the map has one biome)."""
    xs = np.asarray(xs, np.float64)
    if field is None:
        return np.zeros(xs.shape, np.int32)
    sc = field["score"]
    n = sc.shape[0]
    i = np.clip((xs / size_m * n).astype(int), 0, n - 1)
    j = np.clip(((size_m - np.asarray(zs, np.float64)) / size_m * n).astype(int), 0, n - 1)
    v = sc[j, i] + (0.0 if jitter is None else jitter)
    return np.searchsorted(np.asarray(field["cuts"]), v).astype(np.int32)


def biome_px(field, px):
    """Biome number for every pixel of a px x px picture of the map (north-up), with a slightly ragged border."""
    if field is None:
        return None
    sc = field["score"]
    from PIL import Image
    big = np.asarray(Image.fromarray(sc, mode="F").resize((px, px), Image.BILINEAR), dtype=np.float32)
    # the border between two biomes is a broken, patchy zone a couple of hundred metres wide, not a line
    spread = float(np.std(sc)) or 0.1
    mid = fbm(512, beta=2.0, seed=809)
    fine = fbm(512, beta=1.4, seed=811)
    # mid-size patches, the same across the whole map, blended smoothly between their points (looked up square
    # by square they showed as blocky steps along the border)
    midb = np.asarray(Image.fromarray(mid.astype(np.float32), mode="F").resize((px, px), Image.BICUBIC), dtype=np.float32)
    k = (np.arange(px) % 512)                                 # fine speckle, repeating every 512 pixels
    big = big + (midb - 0.5) * 0.28 * spread + (fine[np.ix_(k, k)] - 0.5) * 0.12 * spread
    return np.searchsorted(np.asarray(field["cuts"]), big).astype(np.uint8)


# ---------------------------------------------------------------- forests

def _stem(m):
    return m["p"].split("\\")[-1][:-4].lower()


def _pools(cat, biome):
    """(tall conifers, small conifers, tall broadleaf, small broadleaf, bushes, deadwood) for a biome."""
    season = "_winter" if biome == "snow" else "_summer"
    con = cat.trees(("piceaabies", "pinussylvestris", "larixdecidua"), "23", season=season)
    con_s = cat.trees(("piceaabies", "pinussylvestris"), "1", season=season)
    bro = cat.trees(("fagussylvatica", "quercusrobur", "carpinus", "fraxinusexcelsior", "betulapendula",
                     "acer", "tilia", "alnus", "populus", "sorbus"), "23", season=season)
    bro_s = cat.trees(("fagussylvatica", "betulapendula", "carpinus", "alnus"), "1", season=season)
    if biome == "snow":
        snow = lambda ms: [m for m in ms if re.search(r"_(winter|frozen)$", _stem(m))]
        con, con_s = snow(con) or con, snow(con_s) or con_s
        birch = snow(cat.trees(("betulapendula",), "123", season="_winter"))
        bro, bro_s = birch or bro, birch or bro_s
    elif biome == "northern":
        birch = cat.trees(("betulapendula",), "23")
        bro = birch or bro
    bushes = cat.bushes(season="_winter" if biome == "snow" else "_summer")
    if biome == "snow":
        bushes = [m for m in bushes if re.search(r"_(winter|frozen)$", _stem(m))] or bushes
    dead = [m for s, m in cat.by_stem.items() if s.startswith("d_") and m["p"].startswith("dz\\plants")
            and ("fallen" in s or "stump" in s)]
    if biome == "snow":
        dead = [m for m in dead if _stem(m).endswith("_winter")] or dead
    else:
        dead = [m for m in dead if not re.search(r"_(winter|frozen|dark|latefall)$", _stem(m))] or dead
    con = con or bro
    bro = bro or con
    return con, con_s or con, bro, bro_s or bro, bushes, dead


def _grid(size_m, step, rng, mask_fn=None):
    n = int(size_m / step)
    gx, gz = np.meshgrid(np.arange(n), np.arange(n))
    xs = ((gx + rng.random((n, n))) * step).ravel()
    zs = ((gz + rng.random((n, n))) * step).ravel()
    return xs, zs


def _sample(mask, size_m, xs, zs):
    S = mask.shape[0]
    mpp = size_m / S
    px = np.clip((xs / mpp).astype(int), 0, S - 1)
    py = np.clip(((size_m - zs) / mpp).astype(int), 0, S - 1)
    return mask[py, px]


def _field(size_m, xs, zs, seed, beta, n=256):
    f = fbm(n, beta=beta, seed=seed)
    f = (f - f.min()) / max(float(f.max() - f.min()), 1e-6)
    i = np.clip((xs / size_m * (n - 1)).astype(int), 0, n - 1)
    j = np.clip((zs / size_m * (n - 1)).astype(int), 0, n - 1)
    return f[j, i]


def _away(xs, zs, locs, grow=1.25, extra=20.0):
    ok = np.ones(len(xs), bool)
    for l in locs:
        r = float(l.get("radius") or 100.0) * grow + extra
        ok &= (xs - l["x"]) ** 2 + (zs - l["z"]) ** 2 > r * r
    return ok


def _put(objs, pool, xs, zs, rng, scale_lo, scale_hi, tag, sink=0.25):
    if not pool or len(xs) == 0:
        return 0
    pick = rng.integers(0, len(pool), len(xs))
    for gi, model in enumerate(pool):
        ii = np.nonzero(pick == gi)[0]
        if len(ii):
            sc = scale_lo + rng.random(len(ii)) * (scale_hi - scale_lo)
            objs.add_many(model, xs[ii], zs[ii], rng.random(len(ii)) * 360.0, sc, tag=tag, sink=sink)
    return len(xs)


def hedge_points(size_m, seed, amount):
    """Hedgerows: the lines of trees and bushes that split open farmland into fields. A patchwork of gently wavy
    field boundaries, turned to a random angle for the map, with fields of uneven size. Not every boundary has a
    hedge, and the ones that do have gaps in them. Returns the points along the kept hedges (x, z), about 4 m
    apart. amount 0..10: 0 none, 10 small fields and almost every boundary hedged."""
    if amount <= 0:
        return np.zeros(0), np.zeros(0)
    r = np.random.default_rng(seed + 977)
    k = float(amount) / 10.0
    spacing = 620.0 - 380.0 * k                  # field width: about 580 m at 1, 240 m at 10
    keep = 0.30 + 0.45 * k                       # share of field boundaries that have a hedge
    ang0 = r.uniform(0, np.pi / 2)
    cx = cz = size_m / 2.0
    D = size_m * 0.75
    xs_all, zs_all = [], []
    for fam in range(2):
        ang = ang0 + fam * np.pi / 2 + r.normal(0, 0.06)
        ux, uz = np.cos(ang), np.sin(ang)        # along the lines
        vx, vz = -uz, ux                          # across them
        off = -D + r.uniform(0, spacing)
        while off < D:
            t = np.arange(-D, D, 4.0)
            # gentle bends: two long waves and a slow drift, so boundaries follow the lie of the land loosely
            w = (r.uniform(25, 60) * np.sin(t / r.uniform(380, 800) + r.uniform(0, 6.3))
                 + r.uniform(8, 22) * np.sin(t / r.uniform(120, 260) + r.uniform(0, 6.3)) + t * r.normal(0, 0.06))
            # the line is cut into lengths about one field long; each length has a hedge or not
            seglen = spacing * r.uniform(0.7, 1.4)
            seg = np.floor((t + r.uniform(0, seglen)) / seglen).astype(int)
            has = r.random(seg.max() - seg.min() + 1) < keep
            on = has[seg - seg.min()]
            # gaps: field gates and broken stretches, 10 to 30 m, now and then
            gate = np.sin(t / r.uniform(60, 140) + r.uniform(0, 6.3)) > 0.93
            on &= ~gate
            px_ = cx + ux * t + vx * (off + w) + r.normal(0, 1.0, len(t))
            pz_ = cz + uz * t + vz * (off + w) + r.normal(0, 1.0, len(t))
            ins = on & (px_ > 5) & (px_ < size_m - 5) & (pz_ > 5) & (pz_ < size_m - 5)
            xs_all.append(px_[ins]); zs_all.append(pz_[ins])
            off += spacing * r.uniform(0.65, 1.35)
    if not xs_all:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(xs_all), np.concatenate(zs_all)


def _hedges(objs, occ, hx_all, hz_all, fm, region, cls, locs, trees, bushes, rng, size_m):
    """Plants the hedgerow points that fall on open grass of this climate's part of the map: trees with bushes
    between them, and a looser second row of bushes along part of it so it reads as a hedge."""
    from .surface import GRASS, TALL
    if not len(hx_all) or not (trees or bushes):
        return 0
    hc = _sample(cls, size_m, hx_all, hz_all)
    ok = ((hc == GRASS) | (hc == TALL)) & (_sample(fm, size_m, hx_all, hz_all) == 0) & \
         (_sample(region.astype(np.uint8), size_m, hx_all, hz_all) > 0) & _away(hx_all, hz_all, locs)
    hx, hz = hx_all[ok], hz_all[ok]
    if not len(hx):
        return 0
    ok = ~occ.lookup(hx, hz) & (objs.ground(hx, hz) > 2.5)
    hx, hz = hx[ok], hz[ok]
    tr = rng.random(len(hx)) < (0.5 if bushes else 0.8)
    n = _put(objs, trees, hx[tr], hz[tr], rng, 0.75, 1.2, "tree", sink=0.25)
    if bushes:
        ex = rng.random(len(hx)) < 0.7
        bx = np.concatenate([hx[~tr], hx[ex] + rng.normal(0, 2.5, int(ex.sum()))])
        bz = np.concatenate([hz[~tr], hz[ex] + rng.normal(0, 2.5, int(ex.sum()))])
        ok = ~occ.lookup(bx, bz)
        n += _put(objs, bushes, bx[ok], bz[ok], rng, 0.8, 1.3, "bush", sink=0.05)
    return n


def plant(objs, cat, occ, forest_mask, cls, spec, rng, log, locs=(), mod_trees=(), mod_bushes=(), share=0.0,
          lib_trees=(), lib_bushes=()):
    """Forests and everything that grows, one biome at a time."""
    from . import populate as _pop
    from .surface import GRASS, TALL
    size_m = objs.size_m
    field = spec.get("_biomes")
    names = biome_list(spec)
    seed = int(spec.get("seed", 1))
    S = forest_mask.shape[0]
    bpx = None
    if field is not None:
        bpx = biome_px(field, S)
    total = dict(trees=0, bushes=0, dead=0, lone=0, hedge=0)
    spread = float(np.clip((spec.get("terrain") or {}).get("tree_spread", 0) or 0, 0, 10)) / 10.0
    hedges = float(np.clip((spec.get("terrain") or {}).get("hedgerows", 0) or 0, 0, 10))
    hx_all, hz_all = hedge_points(size_m, seed, hedges)
    for bi, biome in enumerate(names):
        region = (bpx == bi) if bpx is not None else np.ones(forest_mask.shape, bool)
        if not region.any():
            continue
        fm = np.where(region, forest_mask, 0).astype(forest_mask.dtype)
        if biome in ("tropical", "dry", "mods"):
            # warm-climate forests keep the planting the jungle maps were tuned with
            sp = dict(spec, terrain=dict(spec.get("terrain") or {}, biome=biome))
            n0 = objs.count()
            _pop.plant_forests(objs, cat, occ, fm, cls, sp, rng, log, mod_trees, mod_bushes, share, lib_trees, lib_bushes, locs=locs)
            total["trees"] += objs.count() - n0
            if len(hx_all):    # hedgerows of the same trees and bushes this climate's forests were just planted with
                from collections import Counter as _C
                tg_ = objs.tags[n0:] if hasattr(objs, "tags") else []
                nm_ = objs.names[n0:]
                tp = [cat.by_path[p_] for p_, c_ in _C(p_ for p_, t_ in zip(nm_, tg_) if t_ == "tree").most_common(12) if p_ in cat.by_path]
                bp = [cat.by_path[p_] for p_, c_ in _C(p_ for p_, t_ in zip(nm_, tg_) if t_ == "bush").most_common(8) if p_ in cat.by_path]
                total["hedge"] += _hedges(objs, occ, hx_all, hz_all, fm, region, cls, locs, tp, bp, rng, size_m)
            continue
        con, con_s, bro, bro_s, bushes, dead = _pools(cat, biome)
        if mod_trees and share > 0 and biome != "snow":
            big = [m for m in mod_trees if _pop.Catalog.size(m)[1] >= 7.0] or list(mod_trees)
            bro = _pop._blend(bro, big, share)
        if not con and not bro:
            log(f"WARNING: no tree models for the {biome} part of the map; it was left without forest.")
            continue

        # --- forest: thick in some stands, thin in others, never the same carpet everywhere
        xs, zs = _grid(size_m, 4.5, rng)
        inside = (_sample(fm, size_m, xs, zs) > 0)
        xs, zs = xs[inside], zs[inside]
        dens = _field(size_m, xs, zs, seed + 31 + bi, beta=2.3)
        dens = np.clip(dens + _field(size_m, xs, zs, seed + 37 + bi, beta=1.7, n=512) * 0.25 - 0.12, 0, 1)
        per_ha = 40.0 + 200.0 * np.power(dens, 1.3)               # trees per hectare: about 40 to 240
        keep = rng.random(len(xs)) < per_ha / (1e4 / 4.5 ** 2)
        if spread > 0:   # tree spread: the woods thin out and clearings open up where the gap field is high
            gaps = _field(size_m, xs, zs, seed + 311 + bi, beta=1.8)
            keep &= rng.random(len(xs)) > np.clip(spread * (0.1 + 0.45 * gaps), 0.0, 0.5)
        xs, zs, dens = xs[keep], zs[keep], dens[keep]
        free = ~occ.lookup(xs, zs)
        xs, zs, dens = xs[free], zs[free], dens[free]
        # how close to the forest edge: young trees and more bushes there
        soft = blur((fm > 0).astype(np.float32), max(2, int(S / size_m * 12)), 2)
        if spread > 0:   # nearness to the woods over a few hundred metres, 0..1
            wide = blur((fm > 0).astype(np.float32), max(3, int(S / size_m * 180)), 2)
            wide = wide / max(float(wide.max()), 1e-6)
        edge = _sample(soft, size_m, xs, zs) < 0.8
        hgt = objs.ground(xs, zs)
        hmax = max(float(objs.h.max()), 1.0)
        stand = _field(size_m, xs, zs, seed + 77 + bi, beta=2.2)
        base_con = {"temperate": 0.2, "northern": 0.72, "snow": 0.85}.get(biome, 0.3)
        p_con = np.clip(base_con + 0.8 * (hgt / hmax) + (stand - 0.5) * 0.9, 0.03, 0.97)
        is_con = rng.random(len(xs)) < p_con
        small = rng.random(len(xs)) < np.where(edge, 0.45, 0.16)
        for pool, sel in ((con, is_con & ~small), (con_s, is_con & small), (bro, ~is_con & ~small), (bro_s, ~is_con & small)):
            idx = np.nonzero(sel)[0]
            if len(idx) == 0 or not pool:
                continue
            pick = rng.integers(0, len(pool), len(idx))
            for gi, model in enumerate(pool):
                ii = idx[pick == gi]
                if len(ii):
                    sc = np.clip((0.72 + rng.random(len(ii)) * 0.5) * (0.88 + 0.25 * stand[ii]), 0.6, 1.35)
                    objs.add_many(model, xs[ii], zs[ii], rng.random(len(ii)) * 360.0, sc, tag="tree", sink=0.25)
            total["trees"] += len(idx)

        # --- undergrowth inside the forest, in patches
        bx, bz = _grid(size_m, 9.0, rng)
        ins = _sample(fm, size_m, bx, bz) > 0
        bx, bz = bx[ins], bz[ins]
        patch = _field(size_m, bx, bz, seed + 41 + bi, beta=1.8, n=512)
        ok = (rng.random(len(bx)) < 0.04 + 0.26 * np.power(patch, 2.2)) & ~occ.lookup(bx, bz)
        total["bushes"] += _put(objs, bushes, bx[ok], bz[ok], rng, 0.75, 1.3, "bush", sink=0.05)

        # --- a thick band of bushes and saplings along every forest edge
        ex, ez = _grid(size_m, 5.0, rng)
        e = _sample(soft, size_m, ex, ez)
        band = (e > 0.12) & (e < 0.75) & (_sample(region.astype(np.uint8), size_m, ex, ez) > 0)
        ex, ez = ex[band], ez[band]
        ok = (rng.random(len(ex)) < 0.22) & ~occ.lookup(ex, ez) & (objs.ground(ex, ez) > 1.2)
        total["bushes"] += _put(objs, bushes, ex[ok], ez[ok], rng, 0.7, 1.25, "bush", sink=0.05)

        # --- fallen trunks and stumps on the forest floor
        dx_, dz_ = _grid(size_m, 18.0, rng)
        ins = _sample(fm, size_m, dx_, dz_) > 0
        dx_, dz_ = dx_[ins], dz_[ins]
        ok = (rng.random(len(dx_)) < 0.11) & ~occ.lookup(dx_, dz_)
        total["dead"] += _put(objs, dead, dx_[ok], dz_[ok], rng, 0.8, 1.15, "tree", sink=0.18)

        # --- out in the open: lone trees, small copses and the odd bush, kept off building sites
        ox, oz = _grid(size_m, 22.0, rng)
        c0 = _sample(cls, size_m, ox, oz)
        openg = ((c0 == GRASS) | (c0 == TALL)) & (_sample(fm, size_m, ox, oz) == 0) & \
                (_sample(region.astype(np.uint8), size_m, ox, oz) > 0) & _away(ox, oz, locs)
        ox, oz = ox[openg], oz[openg]
        spot = _field(size_m, ox, oz, seed + 53 + bi, beta=1.4, n=512)
        # tree spread carries trees out from the woods: many close to them, fewer far off, and more copses
        near = _sample(wide, size_m, ox, oz) if spread > 0 else 0.0
        cut = 0.9 - 0.1 * spread
        lone = (rng.random(len(ox)) < 0.07 + spread * (0.08 + 0.8 * near)) | (spot > cut)
        lx, lz = ox[lone], oz[lone]
        # a copse: a few more trees around the spots where the field is highest
        cp = spot[lone] > cut
        if cp.any():
            k = 7
            ang = rng.random((int(cp.sum()), k)) * 2 * np.pi
            rad = 4.0 + rng.random((int(cp.sum()), k)) * 14.0
            lx = np.concatenate([lx, (lx[cp][:, None] + np.cos(ang) * rad).ravel()])
            lz = np.concatenate([lz, (lz[cp][:, None] + np.sin(ang) * rad).ravel()])
        ok = ~occ.lookup(lx, lz) & (objs.ground(lx, lz) > 1.5)
        lx, lz = lx[ok], lz[ok]
        big_pool = (bro + con) if biome == "temperate" else (con + bro)
        total["lone"] += _put(objs, big_pool, lx, lz, rng, 0.85, 1.3, "tree", sink=0.25)
        pickb = rng.random(len(ox)) < 0.06 + 0.25 * (spot > 0.8)      # bushes gather where the copses are
        bx, bz = ox[pickb] + rng.normal(0, 6, int(pickb.sum())), oz[pickb] + rng.normal(0, 6, int(pickb.sum()))
        ok = ~occ.lookup(bx, bz)
        total["bushes"] += _put(objs, bushes, bx[ok], bz[ok], rng, 0.7, 1.2, "bush", sink=0.05)
        # --- hedgerows across the open fields: trees with bushes between them, only on open grass
        total["hedge"] += _hedges(objs, occ, hx_all, hz_all, fm, region, cls, locs, (bro + con) if biome == "temperate" else (con + bro), bushes, rng, size_m)
        log(f"Forests ({biome}): {total['trees']:,} trees so far")
    land_km2 = float((objs.h > 1.0).sum()) * objs.cell ** 2 / 1e6
    if total["hedge"]:
        log(f"Hedgerows: {total['hedge']:,} trees and bushes in lines splitting up the open fields.")
    log(f"Forests: {total['trees']:,} trees, {total['lone']:,} lone trees and copses in the open, {total['bushes']:,} bushes "
        f"({total['bushes'] / max(land_km2, 1e-6):,.0f} per km2), {total['dead']:,} fallen trunks and stumps.")
    return sum(total.values())


# ---------------------------------------------------------------- rocks

ROCK_BIG = ("rock_monolith2", "rock_monolith3", "rock_monolith4", "rock_apart1", "rock_apart2", "rock_spike2",
            "rock_spike3", "rock_wallh3", "rock_wallh4", "rock_wallh5", "rock_wallh6")
ROCK_SMALL = ("stone1", "stone2", "stone3", "stone4", "stone5", "stone6", "stone7", "stone8", "stone9", "stone10",
              "stone6_moss", "stone7_moss", "stone8_moss", "stone9_moss", "stone10_moss")


def _rock_models(cat, names, snow, sand=False):
    out = []
    for n in names:
        if sand:      # Nasdara's sandstone (the Badlands DLC, DZ\rocks_takistan); the stock rock where it has none
            m = cat.by_stem.get(n.replace("rock_", "rock_sand_", 1) if n.startswith("rock_") else n + "_sand")
            if m is not None and m["p"].startswith("dz\\rocks"):
                out.append(m)
                continue
        m = cat.by_stem.get(("snow_" + n) if snow else n) or (None if snow else None)
        if m is None and snow:
            m = cat.by_stem.get(n + "_snow")
        if m is None:
            m = cat.by_stem.get(n)
        if m is not None and m["p"].startswith("dz\\rocks"):
            out.append(m)
    return out


def natural_rocks(objs, cat, occ, spec, rng, log, locs=()):
    """Bedrock breaking out of the steep ground, boulders on the hillsides, the odd stone in the fields. Every
    rock is set well into the ground (between a third and four fifths of it buried) so it reads as part of the
    land, not something dropped on it."""
    from .populate import Catalog
    size_m = objs.size_m
    h = objs.h
    cell = objs.cell
    sl = slope_deg(np.maximum(h, 0), cell)
    field = spec.get("_biomes")
    names = biome_list(spec)
    rugged = float(np.clip((spec.get("terrain") or {}).get("ruggedness", 5), 0, 10)) / 10.0
    made = 0
    lo = spec.get("leave_out")
    amount = float(np.clip(float(spec.get("rock_scale", 1.0) or 0.0), 0.0, 2.5))
    if (isinstance(lo, (list, tuple)) and "rocks" in lo) or amount <= 0.0:
        log("Rocks: none, as asked.")
        return 0

    def slope_at(xs, zs):
        n = h.shape[0]
        i = np.clip((xs / cell).astype(int), 0, n - 1)
        j = np.clip(((size_m - zs) / cell).astype(int), 0, n - 1)
        return sl[j, i]

    plans = (
        # (grid step m, slope from, slope to, chance, big rocks?, buried from, buried to)
        (16.0, 30.0, 90.0, 0.30 + 0.25 * rugged, True, 0.35, 0.6),     # outcrops on the steep faces
        (24.0, 17.0, 30.0, 0.10 + 0.08 * rugged, False, 0.4, 0.75),    # boulders on the hillsides
        (70.0, 0.0, 17.0, 0.05, False, 0.5, 0.8),                      # the odd stone on flatter ground
    )
    for step, s0, s1, chance, big, b0, b1 in plans:
        xs, zs = _grid(size_m, step, rng)
        s = slope_at(xs, zs)
        ok = (s >= s0) & (s < s1) & (objs.ground(xs, zs) > 1.0) & (rng.random(len(xs)) < min(0.95, chance * amount))
        ok &= _away(xs, zs, locs, grow=1.1, extra=10.0) & ~occ.lookup(xs, zs)
        ok &= (xs > 8) & (xs < size_m - 8) & (zs > 8) & (zs < size_m - 8)
        xs, zs = xs[ok], zs[ok]
        bio = biome_at(field, size_m, xs, zs)
        for bi, biome in enumerate(names):
            sel = bio == bi
            pool = _rock_models(cat, ROCK_BIG if big else ROCK_SMALL, biome == "snow", sand=biome == "dry")
            if not pool or not sel.any():
                continue
            for x, z in zip(xs[sel], zs[sel]):
                m = pool[int(rng.integers(0, len(pool)))]
                sc = float(0.6 + rng.random() * 0.7) if big else float(0.7 + rng.random() * 0.8)
                hgt = float(m["max"][1] - m["min"][1])
                buried = b0 + (b1 - b0) * float(rng.random())
                sink = (float(m["max"][1]) - (1.0 - buried) * hgt) * sc
                if spec.get("land_only"):
                    sink *= 1.3          # the map generator sets its rocks 30% deeper into the land
                objs.add(m, float(x), float(z), float(rng.random() * 360.0), scale=sc, tag="rock", sink=sink)
                wd = Catalog.size(m)
                occ.mark_disc(float(x), float(z), max(1.0, 0.35 * max(wd[0], wd[2]) * sc))
                made += 1
    land_km2 = float((h > 1.0).sum()) * cell ** 2 / 1e6
    log(f"Rocks: {made:,} set into the land ({made / max(land_km2, 1e-6):.0f} per km2), outcrops on the steep ground, "
        "boulders on the hillsides, the odd stone in the fields.")
    return made


# ---------------------------------------------------------------- along the roads

def _road_lines(roads, tiers):
    out = []
    for r in roads or []:
        if isinstance(r, dict) and r.get("tier") in tiers and len(r.get("points") or []) >= 2:
            out.append(np.asarray(r["points"], np.float64))
    return out


def _walk(line, step, start=0.0):
    """Points every `step` metres along a polyline, with the direction of travel at each."""
    seg = np.diff(line, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(L)])
    out = []
    d = start
    while d < cum[-1]:
        k = int(np.searchsorted(cum, d, side="right") - 1)
        k = min(k, len(L) - 1)
        f = (d - cum[k]) / max(L[k], 1e-6)
        p = line[k] + seg[k] * f
        out.append((float(p[0]), float(p[1]), float(seg[k, 0] / max(L[k], 1e-6)), float(seg[k, 1] / max(L[k], 1e-6))))
        d += step
    return out


WRECK_RX = r"\\wrecks\\vehicles\\.*wreck_(lada|volha|s120|s1023|sed0|hb0|ural|uaz|v3s|ikarus|caravan|offroad|sarka|gaz|hatch|tractor|bus)"


def road_wrecks(objs, cat, occ, roads, locs, spec, rng, log):
    """Burnt-out cars and trucks along the roads between places: on the shoulder, half in the ditch, now and then
    two or three together, now and then left across the road. About one every half kilometre, like the real maps
    (places bring their own wrecks)."""
    pool = [m for m in cat.models if re.search(WRECK_RX, m["p"])]
    if not pool:
        log("Wrecks: the asset library has no car wrecks; none placed. Press Scan assets on the Assets tab, then build again.")
        return 0
    size_m = objs.size_m
    made = 0
    for line in _road_lines(roads, ("highway", "main", "minor", "track")):
        L = float(np.hypot(*np.diff(line, axis=0).T).sum())
        for x, z, dx, dz in _walk(line, float(rng.uniform(380, 700)), start=float(rng.uniform(50, 300))):
            if rng.random() < 0.25:
                continue
            if not _away(np.array([x]), np.array([z]), locs, grow=1.1, extra=25.0)[0]:
                continue
            group = 1 if rng.random() < 0.7 else int(rng.integers(2, 4))
            for g in range(group):
                along = g * float(rng.uniform(6, 12))
                side = -1.0 if rng.random() < 0.5 else 1.0
                off = side * float(rng.uniform(4.2, 7.5)) if rng.random() > 0.15 else float(rng.uniform(-1.5, 1.5))
                px, pz = x + dx * along + dz * off, z + dz * along - dx * off
                if not (10 < px < size_m - 10 and 10 < pz < size_m - 10) or float(objs.ground(px, pz)) < 0.8:
                    continue
                if abs(off) > 3 and occ.taken(px, pz, 1.0):
                    continue
                m = pool[int(rng.integers(0, len(pool)))]
                yaw = math.degrees(math.atan2(dx, dz)) + (180.0 if rng.random() < 0.5 else 0.0) + float(rng.normal(0, 18))
                if abs(off) < 2 and rng.random() < 0.5:
                    yaw += 70.0                                    # left across the road
                objs.add(m, px, pz, yaw, tag="scatter", sink=0.1)
                occ.mark_disc(px, pz, 2.5)
                made += 1
    log(f"Wrecks: {made:,} cars and trucks left along the roads between places.")
    return made


POLE_SETS = (("power_pole_wood2", "power_pole_wood3"), ("power_pole_conc3",), ("power_pole_wood1",))


def power_lines(objs, cat, occ, roads, locs, spec, rng, log):
    """Power lines beside the main roads, the way the real maps run them: one kind of pole per line, a pole every
    35 to 45 metres, set back from the road, the crossarm square to the line. Not every road has one."""
    sets = []
    for names in POLE_SETS:
        ms = [cat.by_stem[n] for n in names if n in cat.by_stem]
        if ms:
            sets.append(ms)
    if not sets:
        return 0
    size_m = objs.size_m
    h, cell = objs.h, objs.cell
    sl = slope_deg(np.maximum(h, 0), cell)
    made = lines_ = 0
    for line in _road_lines(roads, ("highway", "main", "minor")):
        if rng.random() > 0.65:
            continue
        poles = sets[int(rng.integers(0, len(sets)))]
        side = -1.0 if rng.random() < 0.5 else 1.0
        setback = float(rng.uniform(8.0, 12.0))
        spacing = float(rng.uniform(35.0, 45.0))
        placed_here = 0
        for x, z, dx, dz in _walk(line, spacing, start=float(rng.uniform(0, spacing))):
            px, pz = x + dz * setback * side, z - dx * setback * side
            if not (10 < px < size_m - 10 and 10 < pz < size_m - 10):
                continue
            if not _away(np.array([px]), np.array([pz]), locs, grow=1.0, extra=0.0)[0]:
                continue
            g = float(objs.ground(px, pz))
            n = h.shape[0]
            s = sl[int(np.clip((size_m - pz) / cell, 0, n - 1)), int(np.clip(px / cell, 0, n - 1))]
            if g < 0.8 or s > 26 or occ.taken(px, pz, 1.0):
                continue
            m = poles[int(rng.integers(0, len(poles)))]
            objs.add(m, px, pz, math.degrees(math.atan2(dx, dz)) + float(rng.normal(0, 2.0)), tag="scatter", sink=0.15)
            occ.mark_disc(px, pz, 2.0)
            made += 1
            placed_here += 1
        lines_ += int(placed_here > 0)
    log(f"Power lines: {made:,} poles along {lines_} roads.")
    return made
