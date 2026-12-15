"""Ground textures (surface classes) and the satellite image, rendered from the heightmap."""
import math
import os
import numpy as np
from PIL import Image, ImageDraw
from .noise import fbm, slope_deg, upsample_band, smoothstep
from . import appdirs as _dirs

# Order matters: index 0 is the base layer. Names are vanilla DayZ surfaces in DZ\surfaces\data\terrain.
LAYERS = ["cp_gravel", "cp_dirt", "cp_grass", "cp_grass_tall", "cp_conifer_common1", "cp_rock", "cp_concrete1"]
GRAVEL, DIRT, GRASS, TALL, FOREST, ROCK, CONCRETE = range(7)
COLORS = np.array([
    (128, 118, 92),   # gravel / beach
    (84, 70, 50),     # dirt
    (62, 78, 40),     # grass
    (84, 88, 46),     # tall grass
    (38, 54, 30),     # forest floor
    (84, 80, 72),     # rock
    (96, 96, 94),     # concrete
], dtype=np.float32)
# Ground sets. Each one names the game texture used for every kind of ground and the colour that ground has in
# the satellite picture (which is what you see from a distance). All textures are stock DayZ ones.
GROUNDS = {
    "chernarus": dict(layers=list(LAYERS), colors=COLORS.copy(), beach=1.6, water=((134, 146, 118), (30, 50, 66))),
    "tropical": dict(
        # grass is Livonia's (greener, lusher plants on it than the Chernarus grass); the rest is Chernarus stock
        # beaches are Nasdara's sand (stock game data, kept in surfaces_takistan)
        layers=["nasdara_sand", "cp_dirt", "en_grass1", "en_grass2", "cp_broadleaf_dense1", "cp_rock", "cp_concrete1"],
        colors=np.array([(222, 206, 164),   # pale beach sand
                         (112, 84, 56),     # red-brown soil
                         (64, 92, 38),      # grass, kept close to the colour of the grass plants themselves
                         (82, 100, 44),     # tall grass
                         (38, 56, 32),      # jungle floor, seen between the crowns
                         (74, 72, 68),      # dark rock
                         (96, 96, 94)], dtype=np.float32),
        beach=3.4, water=((92, 176, 168), (18, 62, 96))),
}
# Snow: Sakhal's ground textures. Their exact file names are looked up on the work drive when the map is built
# (resolve_snow), by what each is called; until then these stand-ins name the Chernarus textures.
SNOW_ROLES = (r"gravel|beach|sand|pebble|shore", r"dirt|mud|soil|ground", r"snow", r"snow", r"forest|needle|conifer|spruce",
              r"rock|cliff|stone", r"concrete|asphalt|tarmac")
GROUNDS["snow"] = dict(
    layers=["cp_gravel", "cp_dirt", "cp_grass", "cp_grass_tall", "cp_conifer_common1", "cp_rock", "cp_concrete1"],
    colors=np.array([(176, 174, 168),   # snowy shingle on the shore
                     (148, 144, 138),   # frozen earth
                     (232, 236, 240),   # snow
                     (222, 228, 234),   # deep drifted snow
                     (74, 88, 84),      # snowy conifer forest seen from above: dark crowns, snow between
                     (104, 104, 108),   # dark rock
                     (150, 150, 150)], dtype=np.float32),
    beach=1.6, water=((112, 132, 140), (26, 44, 60)), resolved=False)
# Northern: Livonia's grass, soil and conifer floor (greener and darker than Chernarus), Chernarus stone and gravel
GROUNDS["northern"] = dict(
    layers=["cp_gravel", "en_soil", "en_grass1", "en_grass2", "en_forest_con", "cp_rock", "cp_concrete1"],
    colors=np.array([(120, 114, 96), (78, 66, 50), (58, 76, 42), (72, 84, 44), (34, 48, 30), (82, 80, 74), (96, 96, 94)],
                    dtype=np.float32),
    beach=1.6, water=((120, 136, 120), (26, 44, 60)))
# Desert: Nasdara's ground textures (the Badlands DLC, kept in DZ\surfaces_takistan). Their exact names are looked up
# on the work drive when the map is built (resolve_desert); until then the Chernarus textures stand in, so a PC
# without Badlands still gets a dry-looking map from the colours and the stock ground.
DESERT_ROLES = (r"pebble|gravel|shore|beach", r"dirt|soil|ground|clay", r"sand", r"dry|steppe|grass|scrub|bush",
                r"dirt|soil|ground|clay", r"rock|cliff|stone", r"concrete|asphalt|tarmac")
GROUNDS["desert"] = dict(
    layers=["nasdara_sand", "cp_dirt", "cp_gravel", "cp_grass", "cp_dirt", "cp_rock", "cp_concrete1"],
    colors=np.array([(214, 194, 150),   # pale shore sand
                     (160, 128, 90),    # hard dry earth
                     (204, 178, 128),   # open sand and gravel plain
                     (170, 150, 100),   # dry grass and scrub
                     (132, 112, 78),    # ground under olive groves and pines
                     (150, 124, 96),    # sandstone
                     (150, 150, 148)], dtype=np.float32),
    beach=2.6, water=((96, 156, 150), (22, 58, 84)), resolved=False)
GROUND = {"name": "chernarus", "beach": 1.6, "water": GROUNDS["chernarus"]["water"]}
PALETTE = None        # (biomes, 7, 3) when the map has more than one biome, else None
LAST_BIO = None       # biome number of every pixel of the last ground picture painted, for a map with several
SETS = []             # ground set names in biome order, when the map has more than one biome
BIO_SET = []          # for each biome, which of SETS its ground is


def _set_for_biome(b, multi=False):
    """Ground set for a biome. Northern ground (Livonia's) is only used on maps with several biomes, so the
    northern part looks different from the temperate part; a one-biome northern map keeps the ground it always had."""
    if b in ("tropical", "snow"):
        return b
    if b == "dry":
        return "desert"
    return "northern" if (b == "northern" and multi) else "chernarus"


def ground_for(spec):
    t = spec.get("terrain") or {}
    g = t.get("ground")
    if g not in GROUNDS:
        g = _set_for_biome(t.get("biome"))
    return g


def resolve_snow(listing, log=lambda s: None):
    """Picks Sakhal's ground textures for the snow set from the files in DZ\\surfaces_sakhal\\data\\terrain:
    a texture counts when its .rvmat, _ca.paa and _nopx.paa are all there."""
    names = sorted({f[:-6] for f in listing if f.endswith(".rvmat")
                    and f[:-6] + "_ca.paa" in listing and f[:-6] + "_nopx.paa" in listing})
    if not names:
        log("WARNING: Sakhal's ground textures were not found on the work drive (DZ\\surfaces_sakhal\\data\\terrain), so the "
            "snow ground uses Chernarus textures close up. Run Extract Game Data in DayZ Tools to fix this.")
        return False
    import re as _re
    other = r"forest|rock|cliff|road|ice|dirt|mud|gravel|sand|concrete|asphalt"
    plain_snow = sorted([n for n in names if "snow" in n and not _re.search(other, n)], key=len)
    chosen = []
    for i, rx in enumerate(SNOW_ROLES):
        if i == 2:
            pick = plain_snow[0] if plain_snow else None
        elif i == 3:
            pick = plain_snow[1] if len(plain_snow) > 1 else (plain_snow[0] if plain_snow else None)
        else:
            hits = sorted([n for n in names if _re.search(rx, n)], key=len)
            pick = hits[0] if hits else None
        chosen.append(pick)
    base = GROUNDS["snow"]["layers"]
    snow = chosen[2] or chosen[3]
    out = [c or (snow if i in (2, 3, 4) and snow else base[i]) for i, c in enumerate(chosen)]
    GROUNDS["snow"]["layers"] = out
    GROUNDS["snow"]["resolved"] = True
    log("Snow ground: Sakhal textures " + ", ".join(out))
    return True


def resolve_desert(listing, log=lambda s: None):
    r"""Picks Nasdara's ground textures for the desert set from the files in DZ\surfaces_takistan\data\terrain:
    a texture counts when its .rvmat, _ca.paa and _nopx.paa are all there."""
    names = sorted({f[:-6] for f in listing if f.endswith(".rvmat")
                    and f[:-6] + "_ca.paa" in listing and f[:-6] + "_nopx.paa" in listing})
    if not names:
        log("WARNING: Nasdara's ground textures (Badlands DLC) were not found on the work drive (DZ\\surfaces_takistan\\data\\terrain), "
            "so the desert uses Chernarus textures close up. If you own Badlands, run Extract Game Data in DayZ Tools again.")
        return False
    import re as _re
    chosen, used = [], set()
    for i, rx in enumerate(DESERT_ROLES):
        hits = sorted([n for n in names if _re.search(rx, n)], key=lambda n: (n in used and i != 4, len(n)))
        pick = hits[0] if hits else None
        chosen.append(pick)
        if pick:
            used.add(pick)
    base = GROUNDS["desert"]["layers"]
    sand = chosen[2] or chosen[0]
    out = [c or (sand if sand and i in (0, 2, 3) else base[i]) for i, c in enumerate(chosen)]
    GROUNDS["desert"]["layers"] = out
    GROUNDS["desert"]["resolved"] = True
    log("Desert ground: Nasdara textures " + ", ".join(out))
    return True


def jungle_floor(spec):
    """True when the whole land is to be jungle floor (no grass areas, building sites included) with every road
    route in sand. This is how tropical maps are painted unless the land settings say "mixed"."""
    t = spec.get("terrain") or {}
    f = t.get("floor")
    if f in ("jungle", "mixed"):
        return f == "jungle"
    return ground_for(spec) == "tropical"


def use_ground(spec):
    """Switches the ground set in place, so every part of the build (painting, tiles, config) uses the same one.
    A map with several biomes gets one set per biome, one after the other: ground kind k of biome b is layer
    7 * b + k. COLORS stays the first (warmest) biome's colours; PALETTE has every biome's."""
    global PALETTE
    from . import nature as _nature
    from . import ground as _ground
    biomes = _nature.biome_list(spec) if _nature.gen2(spec) else []
    if len(biomes) > 1:
        per_biome = [_set_for_biome(b, multi=True) for b in biomes]
        SETS[:] = list(dict.fromkeys(per_biome))            # each ground set once, even if two biomes share it
        BIO_SET[:] = [SETS.index(nm) for nm in per_biome]
        layers, pal = [], []
        for nm in SETS:
            g = GROUNDS[nm]
            lay, col = list(g["layers"]), np.array(g["colors"], np.float32).copy()
            for i, info in _ground.active(nm).items():
                lay[i], col[i] = info["name"], info["color"]
            layers += lay
            pal.append(col)
        LAYERS[:] = layers
        PALETTE = np.stack(pal)
        COLORS[:] = PALETTE[0]
        g0 = GROUNDS[SETS[0]]
        GROUND.update(name=SETS[0], beach=g0["beach"], water=g0["water"])
        return "+".join(SETS)
    SETS[:] = []
    PALETTE = None
    name = ground_for(spec)
    if name == "chernarus" and len(biomes) == 1 and biomes[0] == "snow":
        name = "snow"
    g = GROUNDS[name]
    LAYERS[:] = g["layers"]
    COLORS[:] = g["colors"]
    for i, info in _ground.active(name).items():   # your own textures take the place of the stock ones
        LAYERS[i] = info["name"]
        COLORS[i] = info["color"]
    GROUND.update(name=name, beach=g["beach"], water=g["water"])
    return name


# when a 480 m tile has more than 4 surfaces, extras are swapped for the closest kept one
# (soil and concrete never fall back to sand first: on the tropical set GRAVEL is beach sand)
_FB = {GRAVEL: (DIRT, ROCK, GRASS), DIRT: (GRASS, ROCK, GRAVEL), GRASS: (TALL, FOREST, DIRT),
       TALL: (GRASS, FOREST, DIRT), FOREST: (GRASS, TALL, DIRT), ROCK: (DIRT, GRASS, GRAVEL),
       CONCRETE: (DIRT, ROCK, GRASS)}


class _Fallback(dict):
    """FALLBACK[i]: the layers to use instead of layer i, closest first. On a map with several biomes: the
    similar kinds of ground of the same biome, then the same kind of ground in the neighbouring biomes."""
    def __missing__(self, i):
        b, k = divmod(int(i), 7)
        nb = max(1, len(LAYERS) // 7)
        out = tuple(7 * b + r for r in _FB[k]) + tuple(7 * o + k for o in sorted(range(nb), key=lambda o: abs(o - b)) if o != b)
        return out


FALLBACK = _Fallback()


def _fields(h, spec):
    n = h.shape[0]
    cell = spec["size_m"] / n
    seed = int(spec.get("seed", 1))
    forest_pct = float(np.clip(spec.get("terrain", {}).get("forest_percent", 45), 0, 90)) / 100.0
    slope = slope_deg(h, cell)
    fnoise = fbm(n, beta=2.4, seed=seed + 51)
    mnoise = fbm(n, beta=2.0, seed=seed + 67)
    land = h > 1.5
    from . import region as _region
    fb = _region.forest_bias(spec, n)
    if fb is not None:          # the region plan: forest in the logging country, open farmland in the lowlands
        fnoise = fnoise + 0.32 * fb
    thr = float(np.quantile(fnoise[land], 1.0 - forest_pct)) if land.any() and forest_pct > 0 else 2.0
    forest = (fnoise - thr) * 6.0  # >0 inside forest
    gy, gx = np.gradient(h, cell)
    sun = np.array([-0.55, 0.55, 0.63])  # light from the north-west
    nrm = np.dstack([-gx, gy, np.ones_like(h)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    shade = np.clip((nrm * sun).sum(2), 0.2, 1.0).astype(np.float32)
    out = dict(h=h, slope=slope, forest=forest.astype(np.float32), meadow=mnoise, shade=shade)
    if spec.get("_wetmask") is not None and np.asarray(spec["_wetmask"]).shape == h.shape:
        out["wet"] = np.asarray(spec["_wetmask"], np.float32)
    from . import nature as _nature
    if _nature.gen2(spec):
        # how far from water (sea, lakes, river), in metres: beach gravel only edges the water itself, so
        # low ground further back (a river valley floor, a coastal flat) stays grass like on the real maps
        from .noise import distance_cells
        out["shore_m"] = distance_cells(h <= 0.0, max_d=int(np.clip(60.0 / cell, 2, 24))).astype(np.float32) * cell
    return out


def _clear_field(n, cell, locs):
    """0..1 field that is 1 inside a location's footprint (forest gets cleared there)."""
    c = np.zeros((n, n), dtype=np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    for l in locs:
        if l.get("_foot") is not None:
            y0, y1, x0, x1, w = l["_foot"]
            c[y0:y1, x0:x1] = np.maximum(c[y0:y1, x0:x1], np.clip(w * 2.0, 0, 1))
            continue
        if l.get("shape"):      # a building spot: the clearing follows its own natural outline, edge a little ragged
            from .shaping import spot_t
            R = int(float(l["radius"]) * 1.25 / cell) + 3
            x0, x1, y0, y1 = max(0, l["_gx"] - R), min(n, l["_gx"] + R + 1), max(0, l["_gy"] - R), min(n, l["_gy"] + R + 1)
            size_m = n * cell
            t = spot_t(dict(x=l["x"], z=l["z"], r=l["r"], shape=l["shape"]), (xx[y0:y1, x0:x1] + 0.5) * cell, size_m - (yy[y0:y1, x0:x1] + 0.5) * cell)
            c[y0:y1, x0:x1] = np.maximum(c[y0:y1, x0:x1], 1.0 - smoothstep(1.0, 1.12, t))
            continue
        r = l["radius"] / cell
        R = int(r * 1.7) + 3
        x0, x1, y0, y1 = max(0, l["_gx"] - R), min(n, l["_gx"] + R + 1), max(0, l["_gy"] - R), min(n, l["_gy"] + R + 1)
        dx, dy = xx[y0:y1, x0:x1] - l["_gx"], yy[y0:y1, x0:x1] - l["_gy"]
        d = np.sqrt(dx ** 2 + dy ** 2)
        if not l.get("strip"):
            from .terrain import site_outline
            d = d / site_outline(l, dx, dy)  # the clearing follows the site's uneven edge, not a circle
        c[y0:y1, x0:x1] = np.maximum(c[y0:y1, x0:x1], 1.0 - smoothstep(r * 0.9, r * 1.15, d))
    return c


PAINTED_FOREST, PAINTED_CLUMPS = 254, 253   # marks in the forest picture: thick jungle / scattered clumps by hand


def _paint_by_hand(sat, cls, dabs, size_m, px, forest=None):
    """Ground painted in Architect or in the Atlas painter: each brush mark is a round patch of one ground type.
    Later marks win. Trees and plants follow from the ground type, so cement, sand, dirt and rock come out bare.
    Three marks are about trees instead: "trees" grows thick jungle, "clumps" scattered clumps, "clear" removes
    the trees.

    Painted ground must not show from the air as flat coloured discs, so (a) its colour is the colour that kind of
    ground already has elsewhere on this map, with the light and shade of the land it is painted on kept, and
    (b) the edge of natural ground wanders a little instead of following the round brush exactly."""
    if not len(dabs):
        return
    kinds = dict(cement=(CONCRETE, (92.0, 92.0, 92.0)), sand=(GRAVEL, COLORS[GRAVEL]), dirt=(DIRT, COLORS[DIRT]),
                 rock=(ROCK, COLORS[ROCK]), jungle=(TALL, COLORS[TALL]))
    s = px / size_m
    # what each kind of ground looks like on this map right now (after shading and detail), from a thin sample
    step = max(1, px // 1024)
    sc, ss = cls[::step, ::step], sat[::step, ::step].astype(np.float32)
    mean = {}
    for c in range(len(LAYERS)):
        if c == GRAVEL:      # sand shares its number with the sea bed, so its average colour would come out blue
            continue
        k = sc == c
        if int(k.sum()) > 200:
            mean[c] = ss[k].mean(axis=0)
    lum = lambda v: 0.30 * v[..., 0] + 0.59 * v[..., 1] + 0.11 * v[..., 2]

    def tint(win_sat, old_cls, m, target, flat):
        """Recolours the masked pixels as ground of kind `target`, keeping their own light and shade."""
        if not m.any():
            return
        goal = mean.get(target)
        if goal is None:
            goal = np.asarray(flat, dtype=np.float32)
        o = win_sat[m].astype(np.float32)
        base = np.full(len(o), float(lum(goal)), dtype=np.float32)        # how bright this spot's old ground is on average
        oc = old_cls[m]
        for c, v in mean.items():
            base[oc == c] = float(lum(v))
        shade = np.clip(lum(o) / np.maximum(base, 1.0), 0.6, 1.45)[:, None]
        win_sat[m] = np.clip(goal[None, :] * shade, 0, 255).astype(sat.dtype)

    def disc(x, z, r, rough):
        cx, cy, rp = x * s, (size_m - z) * s, max(0.75, r * s)
        pad = rp * (1.15 if rough else 1.0)
        x0, x1 = max(0, int(cx - pad)), min(px, int(cx + pad) + 2)
        y0, y1 = max(0, int(cy - pad)), min(px, int(cy + pad) + 2)
        if x0 >= x1 or y0 >= y1:
            return None
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2
        if not rough or rp < 4:
            return x0, x1, y0, y1, d2 <= rp * rp
        # the same wobble everywhere on the map, so marks that overlap still make one clean shape
        wx, wy = xx / s, yy / s
        n = 0.25 * (np.sin(wx * 0.11 + 1.3 * np.sin(wy * 0.07)) + np.sin(wy * 0.13 + 1.7 * np.sin(wx * 0.05))) \
            + 0.12 * np.sin(wx * 0.37 + wy * 0.29)
        return x0, x1, y0, y1, d2 <= (rp * (1.0 + 0.13 * n)) ** 2

    for mark in dabs:
        kind, x, z, r = mark[0], mark[1], mark[2], mark[3]
        if kind not in kinds:
            continue
        c, col = kinds[kind]
        got = disc(x, z, r, rough=kind != "cement")
        if got is None:
            continue
        x0, x1, y0, y1, m = got
        cw = cls[y0:y1, x0:x1]
        tint(sat[y0:y1, x0:x1], cw.copy(), m & (cw != c), c, col)
        cw[m] = c
    if forest is None:
        return
    for mark in dabs:
        kind, x, z, r = mark[0], mark[1], mark[2], mark[3]
        if kind not in ("trees", "clumps", "clear"):
            continue
        got = disc(x, z, r, rough=True)
        if got is None:
            continue
        x0, x1, y0, y1, m = got
        cw = cls[y0:y1, x0:x1]
        m = m & ((cw == GRASS) | (cw == TALL) | (cw == FOREST) | (cw == DIRT))
        old = cw.copy()
        if kind == "trees":      # thick jungle on fern floor
            forest[y0:y1, x0:x1][m] = PAINTED_FOREST
            tint(sat[y0:y1, x0:x1], old, m & (old != FOREST), FOREST, COLORS[FOREST])
            cw[m] = FOREST
        elif kind == "clumps":   # open floor with clumps of trees
            forest[y0:y1, x0:x1][m] = PAINTED_CLUMPS
            tint(sat[y0:y1, x0:x1], old, m & (old != TALL), TALL, COLORS[TALL])
            cw[m] = TALL
        else:                    # a clearing: the trees go, the floor turns to open grass
            forest[y0:y1, x0:x1][m] = 0
            tint(sat[y0:y1, x0:x1], old, m & (old == FOREST), TALL, COLORS[TALL])
            cw[m & (cw == FOREST)] = TALL


def _w2p(x, z, size_m, px):
    s = px / size_m
    return (x * s, (size_m - z) * s)


def _paint_copied(sat, cls, locs, size_m, px):
    """Ground under a copied place: bare, trodden earth around its buildings and along its fences, and
    short grass (not meadow) through the rest of it, so it reads as lived-in ground instead of a field."""
    try:
        from . import pipeline
        by_key = {(p["map"], p["x"], p["z"]): p for p in pipeline.real_places()}
        lib = {m["p"]: m for m in (pipeline.assets.load(_dirs.DATA_DIR) or {}).get("models", [])}
    except Exception:
        return
    mpp = size_m / px
    yard = Image.new("L", (px, px), 0)
    town = Image.new("L", (px, px), 0)
    dy, dt = ImageDraw.Draw(yard), ImageDraw.Draw(town)
    any_ = False
    for l in locs:
        pl = l.get("place")
        place = by_key.get((pl.get("map"), pl.get("x"), pl.get("z"))) if pl else None
        if not place:
            continue
        any_ = True
        t = math.radians(float(pl.get("turn", 0.0)))
        c, s_ = math.cos(t), math.sin(t)
        for mi, dx, dz, yaw, scale in (r_[:5] for r_ in place["objects"]):
            path = place["models"][mi]
            m = lib.get(path)
            if m is None or "min" not in m or "\\roads\\" in path:
                continue
            w, d = (m["max"][0] - m["min"][0]) * scale, (m["max"][2] - m["min"][2]) * scale
            x, z = l["x"] + dx * c + dz * s_, l["z"] - dx * s_ + dz * c
            cx, cy = _w2p(x, z, size_m, px)
            big = max(w, d)
            if big >= 5:
                r = (big / 2 + 3.5) / mpp
                dy.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
                r2 = (big / 2 + 16) / mpp
                dt.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=255)
            elif big >= 1.5:
                r = (big / 2 + 1.2) / mpp
                dy.ellipse([cx - r, cy - r, cx + r, cy + r], fill=150)
    if not any_:
        return
    from PIL import ImageFilter
    k = max(1, int(round(2.5 / mpp)))
    ya = np.asarray(yard.filter(ImageFilter.GaussianBlur(k)), dtype=np.float32) / 255.0
    ta = np.asarray(town.filter(ImageFilter.GaussianBlur(k * 3)), dtype=np.float32) / 255.0
    rng = np.random.default_rng(3)
    grain = rng.random((256, 256)).astype(np.float32)
    g = grain[np.ix_(np.arange(px) % 256, np.arange(px) % 256)]
    land = (cls == GRASS) | (cls == TALL) | (cls == FOREST) | (cls == DIRT)
    cls[land & (ta > 0.35) & (cls == TALL)] = GRASS
    bare = land & (ya * (0.75 + 0.5 * g) > 0.5)
    cls[bare] = DIRT
    a = np.clip(ya * 0.7, 0, 0.7)[..., None] * land[..., None]
    sat[...] = np.clip(sat * (1 - a) + np.array((92, 80, 60), np.float32) * a, 0, 255).astype(np.uint8)


def _from_photo(photo, sat, cls, forest_out, h, clear, spec, px):
    """Real-place maps: the ground colour comes from the satellite photo, and so do the forests and
    the kind of ground (grass, dry grass, bare earth), so the map looks like the place."""
    n = h.shape[0]
    hres = np.asarray(Image.fromarray(h.astype(np.float32), "F").resize((px, px), Image.BILINEAR), dtype=np.float32)
    cl = np.asarray(Image.fromarray(clear.astype(np.float32), "F").resize((px, px), Image.BILINEAR), dtype=np.float32)
    p = photo.astype(np.float32)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    v = (r + g + b) / 3.0
    green = 2 * g - r - b
    land = hres > 0.0
    lv = v[land] if land.any() else v.ravel()
    dark = float(np.percentile(lv, 45))
    c = cls.copy()
    keep = (c == ROCK) | (c == GRAVEL)
    woods = land & (green > 6) & (v < dark) & ~keep
    frac = float(woods[land].mean()) if land.any() else 0.0
    if 0.02 < frac < 0.92:
        c[land & ~keep] = GRASS
        c[land & ~keep & (r > g * 1.02) & (v > dark)] = TALL          # dry, yellow-brown ground
        c[land & ~keep & (np.abs(green) < 5) & (v > float(np.percentile(lv, 88)))] = DIRT  # pale bare ground and built-up areas
        c[woods & (cl < 0.5)] = FOREST
        forest_out = np.where(c == FOREST, 255, 0).astype(np.uint8)
    # photos are hazier and brighter than the game's ground: pull them toward its range
    q = (p - 14.0) * 0.86
    lum = q.mean(axis=2, keepdims=True)
    q = q * 0.9 + lum * 0.1
    out = sat.copy()
    out[land] = np.clip(q, 0, 255).astype(np.uint8)[land]
    return out, c, forest_out


def _enrich(sat, cls, locs, spec, size_m, px, natural=True):
    """Breaks up the flat, uniform look: broad and fine brightness variation everywhere, and worn,
    patchy ground (not a circle) where people live and work."""
    from .noise import fbm
    seed = int(spec.get("seed", 1))

    def field(n, beta, k):
        f = fbm(n, beta=beta, seed=seed + k)
        f = (f - f.min()) / max(float(f.max() - f.min()), 1e-6)
        return np.asarray(Image.fromarray((f * 255).astype(np.uint8)).resize((px, px), Image.BICUBIC), dtype=np.uint8)
    big8, fine8 = field(256, 2.3, 301), field(min(1024, px), 1.5, 302)

    class _F:  # reads a 0..1 float window from an 8-bit field, so the whole map is never held as floats
        def __init__(self, a):
            self.a = a

        def __getitem__(self, k):
            return self.a[k].astype(np.float32) / 255.0
    big, fine = _F(big8), _F(fine8)
    out = sat  # worked on in place, a band of rows at a time
    def band(r0):
        r1 = min(px, r0 + 1024)
        b, f_ = big[r0:r1], fine[r0:r1]
        o = sat[r0:r1].astype(np.float32)
        if natural:
            o *= (1.0 + 0.20 * (b - 0.5) + 0.12 * (f_ - 0.5))[..., None]
            o[..., 0] *= 1.0 + 0.07 * (b - 0.5)  # drier, warmer patches
            o[..., 2] *= 1.0 - 0.05 * (b - 0.5)
            # painted colours read as cartoonish when saturated: mute them toward grey-olive like aerial photos
            lum = o.mean(axis=2, keepdims=True)
            keep = 0.7 if GROUND["name"] == "tropical" else 0.62  # the tropics keep more of their colour
            o = (o * keep + lum * (1 - keep)) * (0.95 if keep > 0.65 else 0.93)
        else:
            o *= (1.0 + 0.08 * (f_ - 0.5))[..., None]  # a little grain so the enlarged photo is not glassy
        sat[r0:r1] = np.clip(o, 0, 255).astype(np.uint8)
    _in_bands(band, range(0, px, 1024), px)
    mpp = size_m / px
    worn = np.array((112, 104, 80), np.float32)
    for l in locs:
        if l["type"] == "airfield":
            continue
        cx, cy = _w2p(l["x"], l["z"], size_m, px)
        r = l["radius"] / mpp
        x0, x1, y0, y1 = int(max(0, cx - r - 2)), int(min(px, cx + r + 2)), int(max(0, cy - r - 2)), int(min(px, cy + r + 2))
        if x1 <= x0 or y1 <= y0:
            continue
        wy, wx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(wx - cx, wy - cy) / max(r, 1.0)
        d = d * (0.7 + 0.75 * big[y0:y1, x0:x1]) + 0.25 * (fine[y0:y1, x0:x1] - 0.5)  # ragged edge, never a clean circle
        fall = np.clip((1.0 - d) / 0.45, 0, 1)
        blob = fall * (0.25 + 0.75 * big[y0:y1, x0:x1]) * (0.5 + fine[y0:y1, x0:x1])
        strong = 0.6 if l["type"] in ("military_fob", "military_base", "industrial", "port") else 0.38
        a = np.clip(blob * strong, 0, 0.6)[..., None]
        land = (cls[y0:y1, x0:x1] == GRASS) | (cls[y0:y1, x0:x1] == TALL) | (cls[y0:y1, x0:x1] == DIRT)
        a = a * land[..., None]
        out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] * (1 - a) + worn * a, 0, 255).astype(np.uint8)
        patch = land & (blob > (0.5 if strong > 0.5 else 0.72))
        c = cls[y0:y1, x0:x1]
        c[patch] = DIRT
    return out, cls


def _in_bands(fn, starts, px):
    """Runs fn(start) for every band of rows. Bands never touch the same rows, so on a big picture several
    are worked on at once; the number is kept small because each one needs a fair amount of memory."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    starts = list(starts)
    workers = 1 if px < 3000 else max(1, min(4, os.cpu_count() or 2, len(starts)))
    if workers == 1:
        for s0 in starts:
            fn(s0)
        return
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fn, starts))


def render(h, spec, locs, roads, px, log=print, want_classes=True, water_tint=False):
    """Returns (sat uint8 [px,px,3], classes uint8 [px,px] or None, forest uint8 [px,px])."""
    n = h.shape[0]
    size_m = spec["size_m"]
    cell = size_m / n
    mpp = size_m / px  # metres per pixel
    use_ground(spec)
    beach = float(GROUND["beach"])   # how high above the sea the beach reaches, in metres
    tropical = GROUND["name"] == "tropical"
    f = _fields(h, spec)
    clear = _clear_field(n, cell, locs)
    from . import terrain as _terrain
    from .noise import box_blur
    if _terrain.LAST_CUT_MASK is not None and _terrain.LAST_CUT_MASK.shape == clear.shape:
        clear = np.maximum(clear, box_blur(_terrain.LAST_CUT_MASK.astype(np.float32), 1) > 0.05)  # no trees in or on the lip of a cut
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 7)
    grain = rng.random((512, 512)).astype(np.float32)
    jit = fbm(512, beta=1.2, seed=int(spec.get("seed", 1)) + 3)

    sat = np.empty((px, px, 3), dtype=np.uint8)
    cls = np.empty((px, px), dtype=np.uint8)
    forest_out = np.empty((px, px), dtype=np.uint8)
    cols_u = (np.arange(px) + 0.5) * mpp / cell
    B = 512
    # The same slow-changing field the tree planter uses to decide where forest is thick and where it is thin.
    # Thin forest is painted as open grass with trees standing on it, so sparsely wooded hills no longer show up
    # as bare dark-green "forest floor" from a distance.
    thin_field = None
    if (spec.get("terrain") or {}).get("biome") in ("tropical", "dry", "mods"):
        dn = fbm(256, beta=2.0, seed=int(spec.get("seed", 1)) + 91)
        thin_field = ((dn - dn.min()) / max(float(dn.max() - dn.min()), 1e-6)).astype(np.float32)
    thin_out = np.zeros((px, px), dtype=bool)
    all_jungle = jungle_floor(spec)
    wild = None
    if spec.get("_wild"):
        from . import layout as _layout
        if _layout.FIELDS.get("density") is not None and _layout.FIELDS["density"].shape == h.shape:
            wild = _layout.FIELDS
    d_cols = np.clip(((np.arange(px) + 0.5) * mpp / size_m * 255).astype(int), 0, 255)
    d_cols_f = np.clip((np.arange(px) + 0.5) * mpp / size_m * 255.0, 0, 255)
    # several biomes: which one every pixel belongs to (kept for the ground-texture tiles, see export)
    global LAST_BIO
    from . import nature as _nature
    LAST_BIO = _nature.biome_px(spec.get("_biomes"), px) if PALETTE is not None else None
    if LAST_BIO is not None:          # biome number -> ground set number
        LAST_BIO = np.asarray(BIO_SET, np.uint8)[np.minimum(LAST_BIO, len(BIO_SET) - 1)]

    def band(y0):
        y1 = min(px, y0 + B)
        rows_v = (n - 1) - (size_m - (np.arange(y0, y1) + 0.5) * mpp) / cell
        hh = upsample_band(f["h"], rows_v, cols_u)
        sl = upsample_band(f["slope"], rows_v, cols_u)
        fo = upsample_band(f["forest"], rows_v, cols_u)
        me = upsample_band(f["meadow"], rows_v, cols_u)
        sh = upsample_band(f["shade"], rows_v, cols_u)
        cl = upsample_band(clear, rows_v, cols_u)
        ty = np.arange(y0, y1) % 512
        tx = np.arange(px) % 512
        j = jit[np.ix_(ty, tx)] - 0.5
        g = grain[np.ix_(ty, tx)] - 0.5

        c = np.full(hh.shape, GRASS, dtype=np.uint8)
        c[me + j * 0.5 > 0.68] = TALL
        dry = hh > beach + 0.9
        if "shore_m" in f:      # low valley floors grow trees too, as long as they are back from the water
            dry = dry | ((hh > 0.3) & (upsample_band(f["shore_m"], rows_v, cols_u) > 45.0))
        is_forest = (fo + j * 2.5 > 0) & (sl < 33) & dry & (cl < 0.5)
        if "wet" in f:
            wet_b = upsample_band(f["wet"], rows_v, cols_u) > 0.5
            is_forest &= ~wet_b
        c[is_forest] = FOREST
        if thin_field is not None:
            # (blended between its points: looked up square by square it painted the thin forest as blocks)
            d_rows = np.clip((size_m - (np.arange(y0, y1) + 0.5) * mpp) / size_m * 255.0, 0, 255)
            tf = upsample_band(thin_field, d_rows, d_cols_f)
            # only the really sparse stretches (under about four trees in ten): fuller forest keeps its dark floor
            thin = is_forest & (tf + j * 0.06 < 0.42)
            c[thin & (me + j * 0.5 > 0.45)] = TALL
            c[thin & (me + j * 0.5 <= 0.45)] = GRASS
            thin_out[y0:y1] = thin
        if all_jungle:
            # One jungle floor over the whole land. Two kinds share the same ground texture: the open kind (fields,
            # thin forest, building sites) grows tall wild grass, the kind under thick trees grows ferns.
            dense = is_forest if thin_field is None else (is_forest & ~thin_out[y0:y1])
            c[:] = TALL
            c[dense] = FOREST
        if wild is not None:
            # the wild island: jungle wherever the plan has trees, thick floor under the thick parts, and rock
            # showing through on the outcrops
            dn_ = upsample_band(wild["density"], rows_v, cols_u)
            is_forest = (dn_ + j * 0.10 > 0.06) & (hh > beach + 0.9)
            c[:] = TALL
            c[is_forest & (dn_ > 0.5)] = FOREST
            if wild.get("grass") is not None:      # farmland and town ground: short grass and bare earth
                c[(upsample_band(wild["grass"], rows_v, cols_u) + j * 0.35 > 0.5) & (hh > beach + 0.6)] = GRASS
                c[(upsample_band(wild["dirt"], rows_v, cols_u) + j * 0.35 > 0.5) & (hh > beach + 0.6)] = DIRT
        c[(sl + j * 12 > (34 if wild is not None else 44))] = ROCK       # cliffs and steep faces are bare rock
        if "shore_m" in f:
            c[(hh < beach + j * 1.6) & (upsample_band(f["shore_m"], rows_v, cols_u) + j * 18.0 < 34.0)] = GRAVEL
        else:
            c[hh < beach + j * 1.6] = GRAVEL
        cls[y0:y1] = c
        forest_out[y0:y1] = np.where(is_forest, 255, 0) if wild is None else np.where(is_forest & (c != ROCK), np.clip(dn_ * 200.0, 1, 200), 0)

        rgb = COLORS[c] if LAST_BIO is None else PALETTE[np.minimum(LAST_BIO[y0:y1], len(PALETTE) - 1), c]
        rock_col = COLORS[ROCK] if LAST_BIO is None else PALETTE[np.minimum(LAST_BIO[y0:y1], len(PALETTE) - 1), ROCK]
        if wild is not None and wild.get("tone") is not None:
            # the island's colour drifts: deep wet green in the valleys, lighter and yellower on the high open ground
            tn = upsample_band(wild["tone"], rows_v, cols_u)[..., None]
            rgb = rgb * (np.array([1.10, 1.04, 0.86], np.float32) * (1 - tn) + np.array([0.88, 0.98, 1.02], np.float32) * tn) * (hh > beach + 0.6)[..., None] \
                + rgb * (hh <= beach + 0.6)[..., None]
        # steep ground that is not bare rock still shows some stone through the grass
        stony = np.clip((sl - 26.0) / 18.0, 0, 1)[..., None] * (c != ROCK)[..., None] * (hh > 2)[..., None]
        rgb = rgb * (1 - 0.45 * stony) + rock_col * (0.45 * stony)
        rgb = rgb * (0.82 + 0.36 * me[..., None]) * (0.5 + 0.62 * sh[..., None])
        rgb += g[..., None] * 10.0
        under = hh < 0.0
        if under.any():
            depth = np.clip(-hh / 45.0, 0, 1)[..., None]
            shallow = np.array(GROUND["water"][0], dtype=np.float32)
            deep = np.array(GROUND["water"][1], dtype=np.float32)
            if water_tint and not tropical:
                shallow, deep = np.array((74, 128, 150), dtype=np.float32), np.array((24, 52, 84), dtype=np.float32)
            wcol = shallow * (1 - depth) + deep * depth + g[..., None] * 5.0
            rgb = np.where(under[..., None], wcol, rgb)
        sat[y0:y1] = np.clip(rgb, 0, 255).astype(np.uint8)

    _in_bands(band, range(0, px, B), px)
    _paint_copied(sat, cls, locs, size_m, px)
    photo_used = False
    if (spec.get("terrain") or {}).get("real"):
        from . import real
        photo = real.imagery(spec, px, log)
        if photo is not None:
            sat, cls, forest_out = _from_photo(photo, sat, cls, forest_out, h, clear, spec, px)
            photo_used = True

    _paint_water(sat, cls, forest_out, h, spec, px, preview=water_tint)
    # man-made paint: roads, pads, runway
    sat_im = Image.fromarray(sat)
    cls_im = Image.fromarray(cls)
    ds, dc = ImageDraw.Draw(sat_im), ImageDraw.Draw(cls_im)

    def disc(l, frac, color, klass):
        x, y = _w2p(l["x"], l["z"], size_m, px)
        r = l["radius"] * frac / mpp
        ds.ellipse([x - r, y - r, x + r, y + r], fill=color)
        dc.ellipse([x - r, y - r, x + r, y + r], fill=klass)

    # (no painted discs under sites: they read as artificial circles from the air)

    for c in spec.get("cuts") or []:   # bare gravel on the floor of every pit and tunnel cut
        try:
            if c.get("kind") == "pit" and c.get("a"):
                x, y = _w2p(c["a"][0], c["a"][1], size_m, px)
                r = float(c.get("radius", 40)) / mpp
                ds.ellipse([x - r, y - r, x + r, y + r], fill=(96, 92, 86)); dc.ellipse([x - r, y - r, x + r, y + r], fill=GRAVEL)
            elif c.get("a") and c.get("b"):
                pa, pb = _w2p(c["a"][0], c["a"][1], size_m, px), _w2p(c["b"][0], c["b"][1], size_m, px)
                w = max(1, int(round(float(c.get("width", 12)) / mpp)))
                ds.line([pa, pb], fill=(96, 92, 86), width=w); dc.line([pa, pb], fill=GRAVEL, width=w)
        except (TypeError, ValueError, IndexError):
            pass
    for r in roads:
        if spec.get("land_only") and all_jungle and not spec.get("sand_tracks") and not (spec.get("spots") or {}).get("roads"):
            break       # jungle maps: no sand tracks between places; roads are painted by hand where they are wanted
            # (the map generator's building-spot roads are always painted)
        pts = [_w2p(x, z, size_m, px) for x, z in r["points"]]
        land_only = bool(spec.get("land_only"))
        wm = {"main": 11.0, "track": 5.0}.get(r["kind"], 8.0) if land_only else (8.0 if r["kind"] == "main" else 5.0)
        w = max(1, int(round(wm / mpp)))
        col = (86, 84, 80) if r["kind"] == "main" else (122, 106, 80)
        if land_only:   # a gravel bed on main routes and bare earth on the rest; road pieces go on top by hand
            col = (104, 100, 92) if r["kind"] == "main" else (112, 98, 76)
        road_cls = (GRAVEL if r["kind"] == "main" else DIRT) if land_only else (CONCRETE if r["kind"] == "main" else DIRT)
        if land_only and all_jungle:   # every route is a sand track, main or minor
            road_cls = GRAVEL
            col = tuple(int(v * (0.94 if r["kind"] == "main" else 0.88)) for v in COLORS[GRAVEL])
        ds.line(pts, fill=col, width=w, joint="curve")
        dc.line(pts, fill=road_cls, width=w, joint="curve")

    for l in locs:
        if l["type"] == "airfield" and "strip" in l:
            a = math.radians(l["angle"])
            ca, sa = math.cos(a), math.sin(a)

            def rect(cx, cz, length, width):
                pts = []
                for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    ax, cr = sx * length / 2, sz * width / 2
                    pts.append(_w2p(cx + ax * ca - cr * sa, cz + ax * sa + cr * ca, size_m, px))
                return pts
            L, W = l["strip"]["length"], l["strip"]["width"]
            run = rect(l["x"], l["z"], L, 36)
            off = W / 2 - 20
            apron = rect(l["x"] - off * sa, l["z"] + off * ca, L * 0.45, 46)
            for poly in (run, apron):
                ds.polygon(poly, fill=(92, 92, 92)); dc.polygon(poly, fill=CONCRETE)
            l["runway"] = dict(length=L, width=36)
    sat = np.array(sat_im)
    cls = np.array(cls_im)
    sat, cls = _enrich(sat, cls, locs, spec, size_m, px, natural=not photo_used)
    _paint_by_hand(sat, cls, spec.get("paint") or (), size_m, px, forest_out)
    # trees grow on forest floor, and on the grass of thin forest; anything painted over since (roads, sites) is cleared
    if all_jungle:   # the whole land is forest floor now, so the marks made before decide where trees stand
        forest_out[(cls != FOREST) & (cls != TALL)] = 0
        return sat, (cls if want_classes else None), forest_out
    forest_out[(cls != FOREST) & ~(thin_out & ((cls == GRASS) | (cls == TALL)))] = 0
    return sat, (cls if want_classes else None), forest_out


def _paint_water(sat, cls, forest_out, h, spec, px, preview=False):
    """Mountain lakes and streams from the region plan, as they look from above: water over the lake bed up to
    the lake's level, a thin line of water along each stream, muddy ground under both."""
    lakes = spec.get("_lakes_hi") or []
    streams = spec.get("_streams") or []
    if not lakes and not streams:
        return
    size_m = spec["size_m"]
    n = h.shape[0]
    mpp = size_m / px
    wcol = np.array(GROUND["water"][0], np.float32) * 0.85 + np.array((20, 40, 52), np.float32) * 0.15
    if preview:   # the app's picture shows water in the same blue as the sea
        wcol = np.array((60, 112, 138), np.float32)
    for lk in lakes:
        r = lk["r"] * 1.5
        x0, x1 = int(max(0, (lk["x"] - r) / mpp)), int(min(px, (lk["x"] + r) / mpp))
        y0, y1 = int(max(0, (size_m - lk["z"] - r) / mpp)), int(min(px, (size_m - lk["z"] + r) / mpp))
        if x0 >= x1 or y0 >= y1:
            continue
        cols_u = (np.arange(x0, x1) + 0.5) * mpp / (size_m / n)
        rows_v = (n - 1) - (size_m - (np.arange(y0, y1) + 0.5) * mpp) / (size_m / n)
        hh = upsample_band(h, rows_v, cols_u)
        gx_, gy_ = np.meshgrid((np.arange(x0, x1) + 0.5) * mpp, size_m - (np.arange(y0, y1) + 0.5) * mpp)
        under = (hh < lk["level"]) & (np.hypot(gx_ - lk["x"], gy_ - lk["z"]) < lk["r"] * 1.35)
        depth = np.clip((lk["level"] - hh) / 5.0, 0, 1)[..., None]
        shallow = wcol * 1.15
        water = shallow * (1 - depth) + wcol * 0.55 * depth
        sub = sat[y0:y1, x0:x1].astype(np.float32)
        sat[y0:y1, x0:x1] = np.where(under[..., None], water, sub).astype(np.uint8)
        cls[y0:y1, x0:x1][under] = DIRT
        forest_out[y0:y1, x0:x1][under] = 0
    if streams:
        im = Image.fromarray(sat)
        d = ImageDraw.Draw(im)
        cm = Image.fromarray(cls)
        dc = ImageDraw.Draw(cm)
        w = max(3 if preview else 2, int(round(6.0 / mpp)))
        for st in streams:
            pts = [(x / mpp, (size_m - z) / mpp) for x, z in st["points"]]
            dc.line(pts, fill=int(DIRT), width=w + max(2, int(4 / mpp)))
            d.line(pts, fill=tuple(int(v) for v in wcol), width=w)
        sat[...] = np.asarray(im)
        cls[...] = np.asarray(cm)


def preview_image(h, spec, locs, roads, px=1024):
    """A labelled picture of the map for the app."""
    hedges = float(((spec.get("terrain") or {}).get("hedgerows") or 0)) if spec.get("land_only") else 0.0
    sat, cls_p, forest_p = render(h, spec, locs, roads, px, want_classes=hedges > 0, water_tint=True)
    if hedges > 0 and cls_p is not None:
        # the hedgerows the build will plant, drawn as dark lines over the open fields (only where they will grow)
        from .nature import hedge_points
        hx, hz = hedge_points(spec["size_m"], int(spec.get("seed", 1)), hedges)
        if len(hx):
            mpp_ = spec["size_m"] / px
            pi = np.clip((hx / mpp_).astype(int), 0, px - 1); pj = np.clip(((spec["size_m"] - hz) / mpp_).astype(int), 0, px - 1)
            ok = ((cls_p[pj, pi] == GRASS) | (cls_p[pj, pi] == TALL)) & (forest_p[pj, pi] == 0)
            pi, pj = pi[ok], pj[ok]
            dark = np.array((34, 52, 26), np.float32)
            for oi, oj in ((0, 0), (1, 0), (0, 1)):
                qi, qj = np.clip(pi + oi, 0, px - 1), np.clip(pj + oj, 0, px - 1)
                sat[qj, qi] = (sat[qj, qi].astype(np.float32) * 0.35 + dark * 0.65).astype(np.uint8)
    sat = np.clip(sat.astype(np.float32) * 1.3 + 6, 0, 255).astype(np.uint8)  # in-app picture only; the game brightens the real one itself
    im = Image.fromarray(sat).convert("RGB")
    d = ImageDraw.Draw(im)
    size_m = spec["size_m"]
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=max(11, px // 52))
    except Exception:
        font = None
    marks = {"city": (255, 255, 255), "town": (235, 235, 235), "village": (220, 220, 200),
             "airfield": (255, 210, 60), "military_fob": (255, 90, 80), "military_base": (255, 90, 80),
             "port": (90, 200, 255), "industrial": (255, 160, 60)}
    for l in locs:
        x, y = _w2p(l["x"], l["z"], size_m, px)
        r = max(3, l["radius"] / (size_m / px))
        col = marks.get(l["type"], (240, 200, 255))
        if l.get("strip") or l.get("_foot") is not None or r < 5:
            d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=2)
        else:
            from .terrain import site_outline
            a = np.linspace(0, 2 * np.pi, 49)
            f = site_outline(l, np.cos(a), np.sin(a))
            d.line([(x + r * f[i] * math.cos(a[i]), y + r * f[i] * math.sin(a[i])) for i in range(49)], fill=col, width=2)
        d.text((x + r + 4, y - 8), l["name"], fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for c in spec.get("cuts") or []:
        try:
            if c.get("kind") == "pit" and c.get("a"):
                x, y = _w2p(c["a"][0], c["a"][1], spec["size_m"], px)
                r = float(c.get("radius", 40)) * px / spec["size_m"]
                d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 90, 220), width=2)
                d.text((x + r + 4, y - 8), str(c.get("name") or "Pit"), fill=(255, 90, 220), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            elif c.get("a") and c.get("b"):
                pa, pb = _w2p(c["a"][0], c["a"][1], spec["size_m"], px), _w2p(c["b"][0], c["b"][1], spec["size_m"], px)
                d.line([pa, pb], fill=(255, 90, 220), width=3)
                d.text((pb[0] + 5, pb[1] - 8), str(c.get("name") or "Tunnel"), fill=(255, 90, 220), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        except (TypeError, ValueError, IndexError):
            pass
    return im
