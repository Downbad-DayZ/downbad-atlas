"""Ties the steps together: plan -> land options -> full build."""
import base64
import io
import json
import os
import sys
import time
import traceback
import math
import numpy as np
from . import terrain, locations, roads, surface, export, build, assets
from . import appdirs as _dirs
from . import places as _places

VERSION = "1.21.1"


BIOMES = ("temperate", "northern", "tropical", "dry", "snow", "mods")


def detect_biome(text):
    """Forest type named in a description, e.g. 'a tropical island'."""
    import re as _re
    t = text.lower()
    if _re.search(r"tropic|jungle|palm|caribbean|pacific island|rainforest", t):
        return "tropical"
    if _re.search(r"desert|arid|savann|dry |dusty|mediterranean|steppe", t):
        return "dry"
    if _re.search(r"winter|snow|frozen|arctic|sakhal|tundra|glacier", t):
        return "snow"
    if _re.search(r"northern|taiga|boreal|siberia|nordic|pine forest", t):
        return "northern"
    return "temperate"


def default_spec():
    return dict(name="New Map", size_m=5120, grid=512, seed=1, summary="", prompt="",
                terrain=dict(style="island", land_percent=55, max_height_m=320, ruggedness=5, forest_percent=45),
                locations=[], asset_packs=[], cuts=[])


def clean_spec(spec):
    s = default_spec()
    s.update({k: v for k, v in spec.items() if k in s and k != "terrain"})
    s["terrain"].update(spec.get("terrain") or {})
    want = int(s["size_m"])
    s["size_m"] = (20480 if want >= 20000 else 15360 if want >= 15000 else 10240 if want >= 10240
                   else 5120 if want >= 5000 else 2560)
    # The game only loads a map whose height grid and ground-texture grid are both powers of two. 2.5, 5, 10 and
    # 20 km fit that with 10 m cells; 15.36 km needs 7.5 m cells (2048 across), which is how Chernarus itself is built.
    s["grid"] = 2048 if s["size_m"] == 15360 else s["size_m"] // 10
    if spec.get("fine_land") is True and s["size_m"] < 15360 and s["size_m"] != 20480:
        s["grid"] *= 2          # 5 m between heights instead of 10: copied places keep the shape of their ground
    s["fine_land"] = spec.get("fine_land") is True
    s["seed"] = int(s.get("seed") or 1)
    s["name"] = (str(s.get("name") or "New Map").strip() or "New Map")[:40]
    s["regenerate_locations"] = bool(spec.get("regenerate_locations"))
    if spec.get("given_land") is True:      # land and objects made outside Atlas, built exactly as given
        s["given_land"] = True
    for k in ("wild", "site_scale", "rock_scale", "retire", "lakes", "relief", "plan_seed", "no_trees", "mountain_height"):      # the island plan and its dials
        if k in spec:
            s[k] = spec[k]
    s["builds"] = [dict(b) for b in (spec.get("builds") or []) if isinstance(b, dict) and b.get("id")][:400]
    if isinstance(spec.get("leave_out"), list):
        s["leave_out"] = [k for k in spec["leave_out"] if k in ("rail", "lights", "power", "rocks", "trees")]
    # the public generator: no roads, and streams and hill lakes chosen directly (without the town planner)
    if spec.get("no_roads") is True:
        s["no_roads"] = True
    if isinstance(spec.get("water"), dict):
        s["water"] = dict(lakes=int(max(0, min(12, int(spec["water"].get("lakes") or 0)))),
                          streams=int(max(0, min(12, int(spec["water"].get("streams") or 0)))),
                          lake_size=spec["water"].get("lake_size") if spec["water"].get("lake_size") in ("small", "medium", "large") else "medium")
    if "lakes_n" in spec:
        s["lakes_n"] = spec["lakes_n"]
    if isinstance(spec.get("sculpt"), list):        # the terrain editor's brush strokes
        s["sculpt"] = [list(st)[:5] for st in spec["sculpt"][:4000] if isinstance(st, (list, tuple)) and len(st) >= 5]
    if isinstance(spec.get("spots"), dict):         # flat building spots, marked with a yellow X
        sp_ = spec["spots"]
        s["spots"] = dict(count=int(max(0, min(60, int(sp_.get("count") or 0)))),
                          size=sp_.get("size") if sp_.get("size") in ("small", "medium", "large") else "medium",
                          roads=sp_.get("roads") is True,
                          removed=[[float(a), float(b)] for a, b in (sp_.get("removed") or [])[:500]],
                          added=[[float(a), float(b)] for a, b in (sp_.get("added") or [])[:200]])
    s["land_only"] = spec.get("land_only", True) is not False   # Atlas shapes the land; people build the places
    if isinstance(spec.get("region"), dict):        # the region plan's options (region.DEFAULTS)
        from .region import DEFAULTS as _RD
        s["region"] = {k: v for k, v in spec["region"].items() if k in _RD}
    s["copy_real"] = (spec.get("copy_real", False) is True) and not s["land_only"]
    if s["terrain"].get("biome") not in BIOMES:
        s["terrain"]["biome"] = detect_biome(str(spec.get("prompt") or ""))
    # several biomes in one map (land generator 2): the list, warmest first; the first is also "biome"
    bl = s["terrain"].get("biomes")
    if isinstance(bl, (list, tuple)):
        from .nature import COLD
        bl = sorted({b for b in bl if b in COLD}, key=lambda b: COLD[b])
        if len(bl) > 1:
            s["terrain"]["biomes"] = bl
        else:
            s["terrain"].pop("biomes", None)
            if bl:
                s["terrain"]["biome"] = bl[0]
    if s["terrain"].get("ground") not in ("chernarus", "tropical"):
        s["terrain"].pop("ground", None)  # not chosen: follows the forest type
    # Which land generator: maps saved before generator 2 carry gen 1 (saved_spec sets it), so they rebuild
    # with exactly the land they had; everything new gets the land shaped like real maps.
    if s["terrain"].get("gen") not in (1, 2):
        s["terrain"]["gen"] = 2
    if s["terrain"].get("style") not in terrain.STYLES:
        s["terrain"]["style"] = "island"
    for k_, ok_, d_ in (("coast", terrain.COASTS, "normal"), ("mountains", terrain.MOUNTAINS, "rolling"), ("beaches", terrain.BEACHES, "normal")):
        if s["terrain"].get(k_) not in ok_:
            s["terrain"][k_] = d_
    if s["terrain"].get("river") not in (True, False):
        s["terrain"]["river"] = False
    return s


_PLACES = dict(mtime=None, data=[])


def real_places():
    """Locations learned from finished maps (library\real_places.json), cached between calls."""
    path = os.path.join(_dirs.DATA_DIR, "library", "real_places.json")
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return []
    if _PLACES["mtime"] != mt:
        try:
            with open(path) as f:
                d_ = json.load(f)
            from .harvest import PLACES_FORMAT
            # places learned by Atlas before 1.12.1 gave many pieces the wrong model: they are not used at all
            _PLACES["stale"] = int(d_.get("format") or 0) < PLACES_FORMAT
            _PLACES["data"] = [] if _PLACES["stale"] else d_.get("places", [])
        except (OSError, ValueError):
            _PLACES["data"] = []
        _PLACES["mtime"] = mt
    return _PLACES["data"]


_SCATTER = dict(mtime=None, data={})


def scatter_lib():
    """The little things learned from finished maps (library\\scatter.json), cached between calls."""
    path = os.path.join(_dirs.DATA_DIR, "library", "scatter.json")
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return {}
    if _SCATTER["mtime"] != mt:
        try:
            with open(path) as f:
                d_ = json.load(f)
            from .harvest import PLACES_FORMAT
            _SCATTER["data"] = d_.get("maps", {}) if int(d_.get("format") or 0) >= PLACES_FORMAT else {}
        except (OSError, ValueError):
            _SCATTER["data"] = {}
        _SCATTER["mtime"] = mt
    return _SCATTER["data"]


WANT = {"village": (5, 21), "town": (22, 59), "city": (60, 600)}


_HAVE = {"mtime": None, "set": None}


def copyable():
    """The model paths in the asset library (what a copied place can actually be rebuilt from), or None."""
    path = os.path.join(_dirs.DATA_DIR, "library", "asset_library.json")
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    if _HAVE["mtime"] != mt:
        lib = assets.load(_dirs.DATA_DIR) or {}
        _HAVE["set"] = frozenset(m["p"] for m in lib.get("models", []) if "min" in m)
        _HAVE["mtime"] = mt
    return _HAVE["set"]


def assign_places(spec):
    """Gives each requested location a real place of the same kind and about the same size to copy."""
    places = real_places()
    if not places or spec.get("copy_real") is False:
        return
    import numpy as np
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 99)
    used = set()
    by_key = {(p["map"], p["x"], p["z"]): i for i, p in enumerate(places)}
    for l in spec["locations"]:
        pl = l.get("place")
        if isinstance(pl, dict) and pl.get("keep") and (pl.get("map"), pl.get("x"), pl.get("z")) in by_key:
            i = by_key[(pl["map"], pl["x"], pl["z"])]     # picked by hand on the Places tab: not drawn again
            used.add(i)
            pl["turn"] = float(pl.get("turn") or 0.0)
            l["radius_m"] = places[i]["radius"]
            continue
        l.pop("place", None); l.pop("radius_m", None)
        t = str(l.get("type", ""))
        if t == "airfield":
            continue
        have_ = copyable()
        if l.get("job"):
            # the region plan gave this place a job: copy a real place that does that job
            from . import region as _region
            good_ = lambda p_: (lambda q_: q_[0] <= _places.GOOD_RISE and q_[1] >= _places.GOOD_FIT)(_places.quality(p_, have_))
            j_ = _region.pick_place(places, l, used, quality=good_)
            if j_ is not None and "ground" in places[j_]:
                used.add(j_)
                l["place"] = dict(map=places[j_]["map"], x=places[j_]["x"], z=places[j_]["z"], turn=round(float(rng.uniform(0, 360)), 1))
                l["radius_m"] = places[j_]["radius"]
                if places[j_].get("coastal") and not l.get("hint"):
                    l["hint"] = "coast"
                continue
        pool = [i for i, p in enumerate(places) if p["kind"] == t and i not in used and p["roads"] >= 4]
        nice = [i for i in pool if _places.quality(places[i], have_)[0] <= _places.GOOD_RISE and _places.quality(places[i], have_)[1] >= _places.GOOD_FIT]
        pool = nice or pool
        if t in WANT:
            lo, hi = WANT[t]
            third = (hi - lo) / 3.0 if t != "city" else 30
            k = {"S": 0, "M": 1, "L": 2}.get(str(l.get("size", "M")).upper()[:1], 1)
            band = [i for i in pool if lo + k * third <= places[i]["buildings"] <= (lo + (k + 1) * third if k < 2 else hi)]
            pool = band or pool
        if not pool:
            continue
        i = pool[int(rng.integers(0, len(pool)))]
        used.add(i)
        if "ground" not in places[i]:
            continue  # learned with an older version: needs "Learn places" pressed again
        l["place"] = dict(map=places[i]["map"], x=places[i]["x"], z=places[i]["z"], turn=round(float(rng.uniform(0, 360)), 1))
        if places[i].get("coastal") and not l.get("hint"):
            l["hint"] = "coast"
        l["radius_m"] = places[i]["radius"]


def _fill_pockets(h, log=print, low=0.6, to=1.6):
    """Ground at sea level the sea cannot reach (a hollow in the middle of the land) shows the sea's water in the
    game as a stray puddle. Every such hollow is filled up to just above the sea; the sea, the river and its lakes,
    all joined to the sea, stay as they are."""
    from PIL import Image as _Im, ImageDraw as _ID
    n = h.shape[0]
    wetm = (h < low)
    if not wetm.any():
        return
    pad = np.ones((n + 2, n + 2), np.uint8) * 255     # a ring of sea round the map joins everything that reaches an edge
    pad[1:-1, 1:-1] = np.where(wetm, 255, 0)
    im = _Im.fromarray(pad, "L").copy()     # (a copy: an image made straight from an array cannot be painted on)
    _ID.floodfill(im, (0, 0), 128)
    # the river and the lakes along it count as real water too, wherever they are (on an inland map they never
    # reach the sea): every hollow joined to them is kept
    from . import layout as _lay_
    rm = _lay_.RIVER.get("mask")
    if rm is not None and rm.shape == h.shape:
        for _ in range(50):
            a_ = np.asarray(im)[1:-1, 1:-1]
            seeds = np.argwhere(rm & wetm & (a_ == 255))
            if not len(seeds):
                break
            j_, i_ = seeds[0]
            _ID.floodfill(im, (int(i_) + 1, int(j_) + 1), 128)
    sea = np.asarray(im)[1:-1, 1:-1] == 128
    pockets = wetm & ~sea
    if pockets.any():
        h[pockets] = np.maximum(h[pockets], to)
        log(f"Terrain: {int(pockets.sum()):,} squares of hollow ground at sea level filled (no inland sea puddles).")


def _smooth_land(h, spec, log=print):
    """The map generator's Smoothing setting (0 to 10): rounds off the small bumps and lumps of the land the way
    weather wears real hills down, keeping the big shapes, the coastline and the highest peak as they were."""
    s_ = float(np.clip((spec.get("terrain") or {}).get("smoothing", 0) or 0, 0, 10))
    if s_ <= 0:
        return
    from .noise import box_blur
    cell = spec["size_m"] / h.shape[0]
    r = max(1, int(round((10.0 + 4.0 * s_) / cell)))
    top = float(h.max())
    soft = box_blur(box_blur(h, r), r)
    k = min(1.0, 0.3 + 0.07 * s_)
    land = h > 0
    out = h + (soft - h) * k
    out = np.where(land, np.maximum(out, 0.4), h)          # the coast stays where it was: land stays land, sea stays sea
    new_top = float(out.max())
    if new_top > 1.0 and top > new_top:                     # and the highest peak keeps its height
        out = np.where(out > 0, out * (top / new_top), out)
    h[...] = out.astype(h.dtype)
    log(f"Terrain: smoothed (setting {s_:.0f} of 10).")


def _despike(h, wet=None, log=print, passes=2):
    """Lone spikes and pits: a square (or a thin line of squares) far above or below everything around it is set to
    the middle height of its neighbours. In the game such a square stands up as a sharp spike. Water channels
    (streams, lakes) are left alone, and so is the sea floor."""
    n = h.shape[0]
    fixed = 0
    for _ in range(passes):
        out = h.copy()
        for y0 in range(1, n - 1, 256):
            y1 = min(n - 1, y0 + 256)
            nb = np.stack([h[y0 + dy:y1 + dy, 1 + dx:n - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
            mid = h[y0:y1, 1:n - 1]
            med = np.median(nb, axis=0)
            four = np.stack([h[y0 - 1:y1 - 1, 1:n - 1], h[y0 + 1:y1 + 1, 1:n - 1], h[y0:y1, 0:n - 2], h[y0:y1, 2:n]])
            up = (mid - four.max(0) > 1.2) & (mid - med > 2.0)
            down = (four.min(0) - mid > 1.2) & (med - mid > 2.0)
            bad = (up | down) & (np.maximum(mid, med) > 0.0)
            if wet is not None and wet.shape == h.shape:
                bad &= ~wet[y0:y1, 1:n - 1]
            out[y0:y1, 1:n - 1] = np.where(bad, med, mid)
            fixed += int(bad.sum())
        h[...] = out
    if fixed:
        log(f"Terrain: {fixed} lone spikes and pits smoothed out.")


def _sculpted(h, spec, log):
    """Land sculpted by hand in the 3D Studio is laid on last, exactly as it was drawn. Nothing Atlas plans (river
    valleys, lakes, level pads, road grading) is allowed to reshape it afterwards: what you sculpt is what you get."""
    from . import studio as _studio
    _studio.apply_to(h, export.class_name(spec.get("name") or ""), log)


def fit_copied_ground(h, spec, locs, log=print):
    """Fits the land under every copied place to the ground each of its pieces stood on, all places at once."""
    from . import populate as _pop
    by_key = {(p["map"], p["x"], p["z"]): p for p in real_places()}
    from . import assets as _assets
    try:
        sizes = {m["p"].lower(): float(m["max"][0]) - float(m["min"][0]) for m in _assets.load(_dirs.DATA_DIR).get("models", []) if "min" in m}
    except Exception:
        sizes = {}
    width = lambda path: sizes.get(str(path).lower(), 6.0)
    pts = []
    for l in locs:
        pl = l.get("place")
        place = by_key.get((pl.get("map"), pl.get("x"), pl.get("z"))) if pl else None
        if place is not None and l.get("_core") is not None:
            pts += _pop.piece_ground(l, place, width)
    return terrain.fit_to_pieces(h, spec["size_m"] / h.shape[0], pts, log=log)


def given_files(cls):
    """Where a map made outside Atlas keeps its land and its objects (see given_world)."""
    return (os.path.join(_dirs.DATA_DIR, "Terrain", cls + "_given.npy"),
            os.path.join(_dirs.DATA_DIR, "projects", cls, "given_objects.json"),
            os.path.join(_dirs.DATA_DIR, "projects", cls, "given.json"))


def given_world(spec, log=print):
    """A map whose land and objects were designed outside Atlas (the new map designer): the heights are used exactly
    as given, nothing is generated or levelled, and the objects are placed exactly as given. Atlas still grows the
    forest, paints the ground and writes the map, the mission and the mod."""
    cls = export.class_name(spec.get("name") or "")
    hf, of, _ = given_files(cls)
    if not os.path.isfile(hf):
        raise RuntimeError(f"The land for this map is missing: {hf}")
    h = np.load(hf).astype(np.float32)
    if h.shape != (spec["grid"], spec["grid"]):
        raise RuntimeError(f"The land in {hf} is {h.shape[0]} x {h.shape[1]} heights; this map needs {spec['grid']} x {spec['grid']}.")
    objs, clear, paint = [], [], []
    if os.path.isfile(of):
        with open(of, encoding="utf-8") as fh:
            g = json.load(fh)
        objs = [o for o in g.get("objects") or [] if o.get("model")]
        clear = [tuple(float(v) for v in c[:3]) for c in g.get("clear") or [] if len(c) >= 3]
        paint = [(str(m[0]), float(m[1]), float(m[2]), float(m[3]), -1) for m in g.get("paint") or [] if len(m) >= 4]
    spec["_given_objects"] = objs
    spec["_clear"] = list(spec.get("_clear") or []) + clear
    spec["paint"] = [m for m in (spec.get("paint") or []) if not (len(m) > 4 and m[4] == -1)] + paint
    spec["_locs"], spec["_own_sites"] = [], []
    from . import nature as _nature
    spec["_biomes"] = _nature.biome_field(h, spec)
    log(f"Given land: {h.shape[0]} x {h.shape[1]} heights used exactly as made ({float(h.min()):.0f} to {float(h.max()):.0f} m). "
        f"{len(objs):,} objects placed exactly as made, {len(clear):,} areas kept clear of trees, {len(paint):,} ground marks.")
    return h, [], []


def kept_land_file(cls):
    """A map's kept land: heights saved exactly as they must be built (row 0 at the north edge, like the other land
    files). NaN where Atlas may shape the land itself. See apply_kept_land."""
    return os.path.join(_dirs.DATA_DIR, "Terrain", cls + "_keep.npy")


def apply_kept_land(h, spec, log=print):
    """Last step of every build: where the map has kept land, the land is exactly that, whatever the steps before
    did (lots levelled, roads graded, earth causeways, sculpting). So an update can never shift the ground that a
    team built its edits on, and nothing changes but what was changed on purpose."""
    cls = export.class_name(spec.get("name") or "")
    f = kept_land_file(cls)
    if not os.path.isfile(f):
        return False
    try:
        k = np.load(f).astype(np.float32)
    except (OSError, ValueError) as e:
        log(f"WARNING: the kept land {f} could not be read ({e}); the land was built without it.")
        return False
    if k.shape != h.shape:
        log(f"WARNING: the kept land in {f} is {k.shape[0]} x {k.shape[1]} heights but this map has {h.shape[0]} x {h.shape[1]}; "
            "it was not used.")
        return False
    use = np.isfinite(k)
    if not use.any():
        return False
    moved = float(np.abs(np.where(use, k - h, 0.0)).max())
    h[use] = k[use]
    log(f"Kept land: {int(use.sum()):,} of {h.size:,} heights built exactly as saved "
        f"(the build had moved them by up to {moved:.2f} m; that is undone).")
    return True


def make_world(spec, log=print):
    """Heights with every location placed and levelled, plus roads; kept land last (see apply_kept_land)."""
    h, locs, rds = _make_world(spec, log)
    apply_kept_land(h, spec, log)
    return h, locs, rds


def _make_world(spec, log=print):
    """Heights with every location placed and levelled, plus roads."""
    if spec.get("given_land"):
        return given_world(spec, log)
    from . import region as _region
    if not _region.active(spec):
        assign_places(spec)
    if spec.get("fine_land") and spec["size_m"] < 15360 and spec["grid"] % 2 == 0:
        # the same land as always, then twice as many heights each way: the shape of the hills does not change,
        # but a copied place's own ground (kerbs, banks, terraces) has cells small enough to hold it
        from PIL import Image as _Im
        coarse = dict(spec, grid=spec["grid"] // 2)
        h0 = terrain.generate_heights(coarse, log)
        for k_, v_ in coarse.items():
            if k_ not in spec:
                spec[k_] = v_
        h = np.asarray(_Im.fromarray(h0.astype(np.float32), mode="F").resize((spec["grid"], spec["grid"]), _Im.BICUBIC), dtype=np.float32).copy()
        log(f"Fine land: one height every {spec['size_m'] / spec['grid']:.1f} m.")
    else:
        h = terrain.generate_heights(spec, log)
    if spec.get("land_only"):
        _smooth_land(h, spec, log)        # (with fine land too: it was skipped there)
    if spec.get("land_only"):
        from . import layout as _lay0
        _lay0.RIVER.clear()        # (a river from the map previewed before must not count for this one)
    if (spec.get("terrain") or {}).get("river") and not spec.get("wild"):
        from . import layout as _lay
        _lay._water(h, spec["size_m"] / h.shape[0], int(spec.get("seed", 1)), log,
                    meander=bool(spec.get("land_only")))    # lakes and a river, before places are set out
    if spec.get("land_only"):
        _fill_pockets(h, log)       # no puddles of sea water in hollows in the middle of the land
    if _region.active(spec):
        # the region plan: what each part of the land is for, a job for every place and the infrastructure a
        # working region needs; then mountain lakes and streams are cut before places are set out around them
        _region.plan(h, spec, log)
        from . import networks as _net
        _net.water(h, spec, log)
        assign_places(spec)
    else:
        _region.COSTS.clear(); _region.WET["mask"] = None
        if isinstance(spec.get("water"), dict) and (spec["water"].get("lakes") or spec["water"].get("streams")):
            from . import networks as _net
            spec["region"] = dict(spec.get("region") or {}, plan=False, water=True,
                                  lakes=spec["water"]["lakes"], streams=spec["water"]["streams"],
                                  lake_size=spec["water"].get("lake_size", "medium"))
            _net.water(h, spec, log)        # lakes in the hills and streams down to the sea, chosen directly
    if spec.get("land_only"):
        _despike(h, spec.get("_wetmask"), log)   # no single squares standing up out of the land or the beach
    if spec.get("sculpt"):
        from . import shaping as _shp
        _shp.apply_strokes(h, spec, log)        # the terrain editor's brush strokes, in the order they were made
    locs = locations.place_locations(h, spec, log)
    by_key = {(p["map"], p["x"], p["z"]): p for p in real_places()}
    for l in locs:
        pl = l.get("place")
        place = by_key.get((pl.get("map"), pl.get("x"), pl.get("z"))) if pl else None
        if place is None or "ground" not in place:
            l.pop("place", None)
            continue
        terrain.stamp_place(h, spec["size_m"], l, place)
        import math as _m
        t = _m.radians(float(pl.get("turn", 0.0)))
        l["exits"] = [[round(l["x"] + ex * _m.cos(t) + ez * _m.sin(t), 1), round(l["z"] - ex * _m.sin(t) + ez * _m.cos(t), 1)] for ex, ez in place.get("exits", [])]
    terrain.blend_places(h, spec["size_m"] / h.shape[0], locs)
    _t = spec.get("terrain", {})
    terrain.settle_sites(h, spec["size_m"] / h.shape[0], locs, terrain.max_slope_deg(_t), log,
                         skirt_deg=22.0 if int(_t.get("gen", 1) or 1) >= 2 else None)
    terrain.apply_cuts(h, spec["size_m"], spec.get("cuts") or [], log)
    terrain.apply_paint(h, spec, log)   # areas painted flat and highways drawn by hand in Architect
    if spec.get("wild"):
        # the wild island: jungle everywhere, and Atlas sets out the building lots and the road network itself
        from . import layout
        from . import studio as _st
        cls_ = export.class_name(spec.get("name") or "")
        wild = layout.plan(h, spec, log, sculpt=_st.layer_for(cls_, h.shape[0]), shapes=_st.shapes(cls_), lock=_st.lock(cls_))
        for tier, grade, hw in (("main", 0.11, None), ("minor", 0.13, None), ("track", 0.18, 3.5 + 1.2 * spec["size_m"] / h.shape[0])):
            terrain.grade_highways(h, spec["size_m"], [np.asarray(p, dtype=np.float64) for t, p in wild["roads"] if t == tier], lambda m_: None, half_w=hw, max_grade=grade)
        layout.relevel(h, spec["size_m"] / h.shape[0], wild["sites"])
        spec["_wild"] = dict(sites=wild["sites"], roads=wild["roads"])
        spec["_rocks"] = list(spec.get("_rocks") or []) + wild["rocks"]
        spec["_clear"] = list(spec.get("_clear") or []) + wild["clear"]
        # bare ground under each road, a little narrower than the road itself so none of it shows at the edges
        under = dict(main=("cement", 5.3, 3), minor=("cement", 3.9, 3), track=("dirt", 2.4, 2), path=("dirt", 1.6, 1))
        extra = []
        for tier, pts in wild["roads"]:
            kind, r, every = under[tier]
            dense = []
            for (x0, z0), (x1, z1) in zip(pts[:-1], pts[1:]):
                k = max(1, int(math.hypot(x1 - x0, z1 - z0) / (r * 0.55)))
                dense += [(x0 + (x1 - x0) * i / k, z0 + (z1 - z0) * i / k) for i in range(k)]
            extra += [(kind, float(a), float(b), r, -1) for a, b in dense + [pts[-1]]]
        spec["paint"] = list(spec.get("paint") or []) + extra
        spec["_locs"] = [dict(x=s_["x"], z=s_["z"], radius=s_.get("r") or 60.0) for s_ in wild["sites"] if "x" in s_ and "z" in s_]
        _places.apply(h, spec, log)
        _sculpted(h, spec, log)
        layout.causeways(h, spec["size_m"] / h.shape[0], wild["roads"], log)     # no road is left under sculpted water
        if not spec.get("_preview"):
            _st.remember_plan(cls_, wild["sites"], wild["roads"])
        return h, locs, []
    spec["_locs"] = [dict(x=l["x"], z=l["z"], radius=l.get("radius") or 150.0) for l in locs]
    _places.apply(h, spec, log)        # your own builds, each on the ground it was built on
    _places.carve_lakes(h, spec, log)
    fit_copied_ground(h, spec, locs, log)
    own = _places.as_sites(spec, h.shape[0])
    spec["_lots"] = []
    if spec.get("spots") and (spec["spots"].get("count") or spec["spots"].get("added")):
        from . import shaping as _shp
        spots = _shp.find_spots(h, spec, log)
        _shp.level_spots(h, spec, spots, log)
        own = own + _shp.as_sites(spots, spec["size_m"], h.shape[0])
        spec["_locs"] = list(spec.get("_locs") or []) + [dict(x=s_["x"], z=s_["z"], radius=s_["r"]) for s_ in spots]
        spec["_lots"] = _shp.as_lots(spots)
    spec["_own_sites"] = own
    want_roads = not spec.get("no_roads") or bool((spec.get("spots") or {}).get("roads") and spec.get("_lots"))
    lk_m, st_m = _water_masks(h, spec) if want_roads else (None, None)
    rds = roads.build_roads(h, locs + own, spec["size_m"], log, lakes=lk_m, streams=st_m) if want_roads else []      # the road network reaches your builds too
    from . import nature as _nature
    spec["_biomes"] = _nature.biome_field(h, spec)      # several biomes: where each one is
    from .populate import _smooth_line
    for r_ in rds:   # the line the pieces will follow is the line the road bed is graded along
        if len(r_["points"]) >= 3:
            r_["points"] = [[round(float(x_), 1), round(float(z_), 1)] for x_, z_ in _smooth_line(r_["points"], edge_fix=_nature.gen2(spec))]
    grade_roads(h, spec, locs, rds, log)
    if _region.active(spec):
        from . import networks as _net
        _net.after_roads(h, spec, locs, rds, log)      # railway, power grid, footpaths
    _sculpted(h, spec, log)
    return h, locs, rds


def _spot_outline(l_, k=40):
    """A building spot's natural outline as k points (x, z), for the app to draw."""
    from .shaping import spot_t
    out = []
    for a in np.linspace(0, 2 * np.pi, k, endpoint=False):
        lo, hi = 0.0, float(l_.get("reach") or l_["r"]) * 1.6 + 5.0
        for _ in range(18):          # walk out along the direction until the edge
            mid = (lo + hi) / 2
            if float(spot_t(l_, l_["x"] + np.cos(a) * mid, l_["z"] + np.sin(a) * mid)) < 1.0:
                lo = mid
            else:
                hi = mid
        out.append([round(float(l_["x"] + np.cos(a) * lo), 1), round(float(l_["z"] + np.sin(a) * lo), 1)])
    return out


def _water_masks(h, spec):
    """Where the lakes in the hills lie (with a margin for the road's own width) and where streams run, on the
    height grid; (None, None) when the map has neither."""
    lakes = spec.get("_lakes_hi") or []
    wet = spec.get("_wetmask")
    if not lakes and wet is None:
        return None, None
    n = h.shape[0]
    cell = spec["size_m"] / n
    yy, xx = np.mgrid[0:n, 0:n]
    lk = np.zeros(h.shape, bool)
    for l in lakes:
        lk |= np.hypot((xx + 0.5) * cell - l["x"], spec["size_m"] - (yy + 0.5) * cell - l["z"]) < l["r"] * 1.05 + 25.0
    st = (wet & ~lk) if wet is not None and wet.shape == h.shape else None
    return lk, st


def grade_roads(h, spec, locs, rds, log=print):
    """Gives every road Atlas lays a bed: level from side to side, never steeper than a road may be (8% for the
    highway, 11% for roads to places, 15% for tracks), banked up over water. The ground of a copied place is not
    touched: its own streets were fitted already, and the new road meets them at its edge."""
    if not rds:
        return
    n = h.shape[0]
    cell = spec["size_m"] / n
    keep = np.zeros(h.shape, bool)
    t = getattr(terrain.fit_to_pieces, "touched", None)
    if t is not None and t.shape == h.shape:
        keep |= t
    for l in locs:
        if l.get("_core") is not None:
            y0, y1, x0, x1, core, _ = l["_core"]
            keep[y0:y1, x0:x1] |= core
    lots = spec.get("_lots") or []
    done = np.zeros(h.shape, np.float32)      # shared, so a branch meets the highway at the highway's own height
    pad_d = None
    if lots:
        # a building spot is treated like a road already graded: a road leaving it starts at the pad's own height
        # and climbs or falls away at road grade. The pad itself is put back exactly as levelled afterwards.
        yy_, xx_ = np.mgrid[0:n, 0:n]
        pad_d = np.full(h.shape, 1e9, np.float32)      # metres outside the nearest pad's edge (negative inside)
        from .shaping import spot_t
        for l_ in lots:        # (along each spot's own outline, in a window round it)
            R_ = int((float(l_.get("reach") or l_["r"]) + 40.0) / cell) + 2
            gi_, gj_ = int(l_["x"] / cell), int((spec["size_m"] - l_["z"]) / cell)
            y0_, y1_, x0_, x1_ = max(0, gj_ - R_), min(n, gj_ + R_ + 1), max(0, gi_ - R_), min(n, gi_ + R_ + 1)
            if y0_ >= y1_ or x0_ >= x1_:
                continue
            dd = (spot_t(l_, (xx_[y0_:y1_, x0_:x1_] + 0.5) * cell, spec["size_m"] - (yy_[y0_:y1_, x0_:x1_] + 0.5) * cell) - 1.0) * float(l_["r"])
            np.minimum(pad_d[y0_:y1_, x0_:x1_], dd.astype(np.float32), out=pad_d[y0_:y1_, x0_:x1_])
        done[pad_d < -2.0] = 1.0
        pad_h = h.copy()
    before = h.copy()
    for tier, grade, hw in (("highway", 0.08, 6.0 + 1.2 * cell), ("branch", 0.11, 4.5 + 1.2 * cell), ("track", 0.15, 3.0 + 1.0 * cell)):
        lines = [np.asarray(r["points"], dtype=np.float64) for r in rds if r.get("tier") == tier and len(r["points"]) >= 2]
        terrain.grade_highways(h, spec["size_m"], lines, lambda m_: None, half_w=hw, max_grade=grade, done=done)
    # the change fades out over the last few squares before a place's own ground, so the bed runs up to it without
    # a step (a step there leaves the last road pieces standing in the air)
    from .noise import distance_cells, smoothstep
    d = distance_cells(keep, max_d=8).astype(np.float32)
    w = smoothstep(0.0, 6.0, d)
    h[...] = before + (h - before) * w
    if pad_d is not None:   # the pads exactly as levelled, blending into the graded land over a few metres
        back = 1.0 - smoothstep(0.0, 12.0, pad_d)
        h[...] = h * (1 - back) + pad_h * back
    wet = sum(int(r.get("water_cells") or 0) for r in rds)
    log(f"Road beds graded for {len(rds)} roads" + (f"; {wet} stretches over water banked up as causeways." if wet else "."))


def _png64(im):
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _crowding(locs, builds):
    """A plain warning when places stand on top of each other: their grounds fight and the land between comes out rough."""
    items = [(l["name"], float(l["x"]), float(l["z"]), float(l.get("radius") or 100)) for l in locs]
    items += [(b["name"], b["x"], b["z"], float(b["radius"])) for b in builds]
    pairs = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if math.hypot(a[1] - b[1], a[2] - b[2]) < 0.85 * (a[3] + b[3]):
                pairs.append(f"{a[0]} and {b[0]}")
    if not pairs:
        return []
    return [f"Places: {len(pairs)} pair{'s' if len(pairs) != 1 else ''} of places overlap ({', '.join(pairs[:5])}"
            + (" ..." if len(pairs) > 5 else "") + "). Where they do, the land comes out rough and streets collide: "
            "drag them apart, use fewer places or a larger map."]


def _heights(h, m):
    """The land as a small grid of whole metres (row 0 = north), for the 3D view of a proposed layout."""
    n = h.shape[0]
    if n % m == 0 and n > m:        # an even step: average each block, so the small grid has no stair-step pattern
        k = n // m
        g = h[:m * k, :m * k].reshape(m, k, m, k).mean(axis=(1, 3))
        return dict(heights=np.round(g).astype(int).tolist(), heights_n=m)
    idx = (np.arange(m) * (n - 1) / (m - 1)).round().astype(int)
    return dict(heights=np.round(h[idx][:, idx]).astype(int).tolist(), heights_n=m)


def option(spec, seed, px=640):
    """One candidate layout for the picker."""
    s = clean_spec(spec)
    s["seed"] = int(seed)
    s["_preview"] = True      # a preview must not change anything saved for a map of the same name
    lines = []
    try:
        h, locs, rds = make_world(s, lines.append)
    except (locations.PlacementError, RuntimeError) as e:
        return dict(seed=seed, error=str(e))
    im = surface.preview_image(h, s, locs, rds, px)
    return dict(seed=seed, image=_png64(im), land=round(100 * float((h > 0).mean())),
                highest=round(float(h.max())), tight=[l["name"] for l in locs if l.get("squeezed")],
                counts=locations.count_by_type(locs), size_m=s["size_m"], builds=s.get("_builds") or [],
                locs=[dict(id=l["id"], name=l["name"], type=l["type"], x=round(float(l["x"]), 1), z=round(float(l["z"]), 1),
                           radius=round(float(l.get("radius") or 100)), turn=float((l.get("place") or {}).get("turn") or 0.0),
                           copied=bool(l.get("place"))) for l in locs],
                lots=[dict(id=l_["id"], x=l_["x"], z=l_["z"], r=l_["r"], outline=_spot_outline(l_)) for l_ in (s.get("_lots") or [])],
                water=dict(lakes=len(s.get("_lakes_hi") or []), streams=len(s.get("_streams") or [])),
                hill_lakes=[[l_["x"], l_["z"], l_["r"], l_["level"]] for l_ in (s.get("_lakes_hi") or [])],
                notes=[t for t in lines if t.startswith("Places:")] + _crowding(locs, s.get("_builds") or []), lakes=[[round(v, 1) for v in l] for l in (s.get("_lakes") or [])],
                **(_heights(h, int(spec["_want_heights"]) if isinstance(spec.get("_want_heights"), int) and 64 <= int(spec["_want_heights"]) <= 512 else 160) if spec.get("_want_heights") else {}))


class Job:
    def __init__(self):
        self.lines, self.progress, self.running, self.error, self.result = [], 0.0, False, None, None

    def log(self, text):
        self.lines.append(f"[{time.strftime('%H:%M:%S')}] {text}")

    def state(self, since=0):
        return dict(running=self.running, progress=round(self.progress, 3), error=self.error, result=self.result,
                    lines=self.lines[since:], count=len(self.lines))


def _done(out_dir, cls, project_file):
    """When a map last finished building (its Play file is the last thing written), else when it was started."""
    bat = os.path.join(out_dir, f"Play-{cls}.bat")
    return os.path.getmtime(bat) if os.path.isfile(bat) else os.path.getmtime(project_file)


def project_info(settings, cls):
    """Name and plan mode of a built map, from its project file. Empty when it cannot be read."""
    import json as _json
    try:
        with open(os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas", os.path.basename(str(cls)), "source", "project.json"), encoding="utf-8") as fh:
            sp = _json.load(fh).get("spec") or {}
    except (OSError, ValueError):
        return {}
    plan = os.path.join(_dirs.DATA_DIR, "projects", os.path.basename(str(cls)), "plan.json")
    wild = bool(sp.get("wild"))
    if os.path.isfile(plan):
        try:
            with open(plan, encoding="utf-8") as fh:
                wild = bool(_json.load(fh).get("wild", wild))
        except (OSError, ValueError):
            pass
    return dict(name=sp.get("name") or cls, island_plan=wild, size_m=sp.get("size_m"))


def pending_changes(settings, cls):
    """What has been changed since the map was last built, in plain words. Empty when the built map is up to date."""
    from . import ground as _ground, studio as _studio
    out = []
    try:
        n = 0
        for path in _ground.paint_files(cls):
            try:
                with open(path, encoding="utf-8-sig") as f:
                    n += sum(1 for d in (json.load(f).get("Dabs") or []) if isinstance(d, dict) and not d.get("B"))
            except (OSError, ValueError, AttributeError):
                pass
        if n:
            out.append("new paint")
        saved, applied = _studio._files(cls)
        if os.path.isfile(saved):
            same = False
            if os.path.isfile(applied) and os.path.getsize(saved) == os.path.getsize(applied):
                with open(saved, "rb") as a, open(applied, "rb") as b:
                    same = a.read() == b.read()
            if not same:
                out.append("new sculpting")
        def _content(path):
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
                d = d.get("items", d) if isinstance(d, dict) and "items" in d else d
                return json.dumps(d or [], sort_keys=True)
            except (OSError, ValueError):
                return "[]"
        shp = os.path.join(_studio.DIR, cls + "_shapes.json")
        placed = os.path.join(_dirs.DATA_DIR, "Edits", cls, "studio.json")
        if _content(shp) != _content(shp[:-5] + "_built.json"):
            out.append("lakes, rivers, mountains or airfields drawn in the Studio")
        if _content(placed) != _content(placed[:-5] + "_built.json"):
            out.append("objects placed in the Studio")
        fixes = os.path.join(_dirs.DATA_DIR, "Edits", cls, "studio_changes.json")
        if _content(fixes) != _content(fixes[:-5] + "_built.json"):
            out.append("hand fixes to editor objects")
        try:
            built_at = os.path.getmtime(os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas", cls, "source", "heightmap.asc"))
            from . import edits as _edits
            if any(os.path.getmtime(f) > built_at + 2 for f in _edits.files(cls)):
                out.append("new or changed editor files")
        except OSError:
            pass
    except Exception:
        pass
    return out


def saved_projects(settings):
    """Maps built before, read from the work drive: [{name, cls, size_m, seed, when}], newest first."""
    import json as _json
    base = os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas")
    out = []
    if os.path.isdir(base):
        for cls in os.listdir(base):
            f = os.path.join(base, cls, "source", "project.json")
            if os.path.isfile(f):
                try:
                    with open(f, encoding="utf-8") as fh:
                        sp = _json.load(fh).get("spec") or {}
                    out_dir = settings.get("output_dir") or os.path.join(_dirs.DATA_DIR, "output")
                    lots_file = os.path.join(out_dir, cls + "-building-lots.txt")
                    out.append(dict(cls=cls, name=sp.get("name") or cls, size_m=sp.get("size_m"), seed=sp.get("seed"),
                                    island_plan=project_info(settings, cls).get("island_plan", False),
                                    pending=pending_changes(settings, cls), lots=os.path.isfile(lots_file),
                                    server_mission=os.path.isdir(os.path.join(out_dir, "Missions", "dayzOffline." + cls)),
                                    biome=(sp.get("terrain") or {}).get("biome") or "",
                                    playable=os.path.isfile(os.path.join(out_dir, f"Play-{cls}.bat")),
                                    t=_done(out_dir, cls, f), when=time.strftime("%d %b %H:%M", time.localtime(_done(out_dir, cls, f)))))
                except Exception:
                    pass
    return sorted(out, key=lambda d: -d["t"])


def map_image(settings, cls):
    """Saves pictures of a built map into the output folder: a large one for sharing and a square one sized for
    the Steam Workshop. Made from the map's own satellite picture, so no rebuild is needed. Returns the paths."""
    import re
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    cls = str(cls or "")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,60}", cls):
        raise ValueError("That is not a map name Atlas made.")
    app_dir = _dirs.DATA_DIR
    out_dir = settings.get("output_dir") or os.path.join(app_dir, "output")
    src = os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas", cls, "source", "satellite.png")
    if not os.path.isfile(src):
        raise ValueError("That map has no satellite picture yet. Build or update it first.")
    im = Image.open(src).convert("RGB")
    big = im.resize((2048, 2048), Image.LANCZOS)
    del im
    a, b = os.path.join(out_dir, f"{cls}-map.png"), os.path.join(out_dir, f"{cls}-workshop.jpg")
    big.save(a)
    q = 90
    while True:   # Steam wants the preview picture under 1 MB
        big.resize((1024, 1024), Image.LANCZOS).save(b, quality=q)
        if os.path.getsize(b) < 950_000 or q <= 60:
            break
        q -= 6
    return [a, b]


def remove_project(settings, cls):
    """Deletes one map everywhere Atlas keeps it: the project on the work drive, the packed mod, its Play file,
    its test mission and its location files. Returns the list of things removed."""
    import re
    import shutil
    cls = str(cls or "")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,60}", cls):
        raise ValueError("That is not a map name Atlas made.")
    app_dir = _dirs.DATA_DIR
    out_dir = settings.get("output_dir") or os.path.join(app_dir, "output")
    work = os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas")
    if not os.path.isfile(os.path.join(work, cls, "source", "project.json")):
        raise ValueError("No map of that name was found.")
    targets = [os.path.join(work, cls), os.path.join(out_dir, "@Atlas_" + cls), os.path.join(out_dir, f"Play-{cls}.bat"),
               os.path.join(out_dir, "Missions", "atlas." + cls), os.path.join(app_dir, "projects", cls)]
    gone = []
    for t in targets:
        try:
            if os.path.isdir(t):
                shutil.rmtree(t)
                gone.append(t)
            elif os.path.isfile(t):
                os.remove(t)
                gone.append(t)
        except OSError as e:
            raise RuntimeError(f"Could not remove {t} ({e}). Close the game and any folder windows showing it, then try again.")
    return gone


def rename_project(settings, cls, new_name, job):
    """Gives a map a new name everywhere: builds the same map (same land, same sites) under the new name, carries
    the team's location files over, and removes the old one once the new one has built without errors."""
    import shutil
    app_dir = _dirs.DATA_DIR
    new_cls = export.class_name(new_name)
    try:
        spec = saved_spec(settings, cls)
        if not new_cls or new_cls == cls:
            raise ValueError("Type a different name (letters and numbers).")
        work = os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas")
        if os.path.isdir(os.path.join(work, new_cls)):
            raise ValueError(f"There is already a map called {new_cls}. Remove it first or pick another name.")
        old_loc, new_loc = os.path.join(app_dir, "projects", cls), os.path.join(app_dir, "projects", new_cls)
        if os.path.isdir(old_loc) and not os.path.isdir(new_loc):
            shutil.copytree(old_loc, new_loc)
    except Exception as e:
        job.lines, job.error, job.running = [f"Rename stopped: {e}"], str(e), False
        return
    spec["name"] = str(new_name).strip()[:40]
    run_build(spec, settings, job)
    job.running = True   # still busy: the old copy is cleared away next
    try:
        _finish_rename(settings, cls, new_cls, job)
    finally:
        job.running = False


def _finish_rename(settings, cls, new_cls, job):
    if job.error:
        job.log(f"The old map '{cls}' was kept because the renamed build did not finish.")
        return
    try:
        remove_project(settings, cls)
        job.log(f"Renamed: '{cls}' is now '{new_cls}'. The old files were removed.")
    except Exception as e:
        job.log(f"The renamed map '{new_cls}' is built, but the old one could not be removed ({e}). Use Remove on it.")


def saved_spec(settings, cls, ground=None):
    """The exact settings an earlier map was built with, with every site pinned where it ended up, so building
    it again gives the same land and the same sites and only picks up what has changed in Atlas since."""
    import json as _json
    f = os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas", os.path.basename(cls), "source", "project.json")
    with open(f, encoding="utf-8") as fh:
        proj = _json.load(fh)
    sp = proj["spec"]
    where = {l.get("name"): l for l in proj.get("locations") or []}
    for l in sp.get("locations") or []:
        w = where.get(l.get("name"))
        if w and "x" in w and "z" in w and not l.get("pin"):
            l["pin"] = [float(w["x"]), float(w["z"])]
    sp.setdefault("terrain", {})
    sp["terrain"].setdefault("gen", 1)   # built before generator 2 existed: keep its land exactly as it was
    if ground in ("chernarus", "tropical"):
        sp["terrain"]["ground"] = ground
    sp["regenerate_locations"] = False   # the team's location files are left alone
    # a plan file beside the project changes how the map is rebuilt (e.g. the wild-island reset)
    plan = os.path.join(_dirs.DATA_DIR, "projects", os.path.basename(cls), "plan.json")
    if os.path.isfile(plan):
        with open(plan, encoding="utf-8") as fh:
            for k, v in _json.load(fh).items():
                if k == "terrain":
                    sp["terrain"].update(v)
                else:
                    sp[k] = v
    return sp


def retire_old_work(cls, token, log):
    """A fresh start: every paint file and editor file made for the map before now is moved out of the way (kept,
    not deleted) so the next build starts from the bare land. Done once per reset."""
    import shutil
    from . import ground as _ground, edits as _edits
    app = _dirs.DATA_DIR
    dest = os.path.join(app, "retired", f"{cls}_{token}")
    if os.path.isfile(os.path.join(dest, "done.txt")):
        return
    os.makedirs(dest, exist_ok=True)
    moved = 0
    for f in list(_ground.paint_files(cls)) + list(_edits.files(cls)):
        try:
            shutil.move(f, os.path.join(dest, f"{moved:02d}_" + os.path.basename(f)))
            moved += 1
        except OSError as e:
            log(f"Fresh start: could not move {f} ({e}). Close whatever has it open and update again.")
    with open(os.path.join(dest, "done.txt"), "w") as fh:
        fh.write("moved %d files\n" % moved)
    log(f"Fresh start: {moved} old paint and editor file{'s' if moved != 1 else ''} moved to {dest} (kept, not deleted).")


def _region_active(s):
    from . import region as _r
    return bool(_r.active(s))


def run_build(spec, settings, job):
    job.running, job.error, job.result, job.progress = True, None, None, 0.02
    out_dir = settings.get("output_dir") or os.path.join(_dirs.DATA_DIR, "output")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "build_log.txt")
    try:
        s = clean_spec(spec)
        job.log(f"DownBad Atlas {VERSION}: building '{s['name']}' ({s['size_m'] // 1024 * 1.024:.1f} km square, seed {s['seed']})")
        want = locations.count_by_type([locations.normalise(l, i) for i, l in enumerate(s["locations"])])
        from . import ground as _ground
        if s.get("retire"):
            retire_old_work(export.class_name(s["name"]), str(s["retire"]), job.log)
        s["paint"] = _ground.load_paint(export.class_name(s["name"]), job.log)   # ground painted in Architect
        rows, paths = build.check_setup(settings)
        on_windows = sys.platform == "win32"
        if on_windows:
            bad = [t for ok, t in rows if not ok]
            if bad:
                raise RuntimeError("Setup is not complete: " + "; ".join(bad))
        # A map that is open somewhere cannot be replaced. Find that out now, not after ten minutes of building.
        addons = os.path.join(out_dir, "@Atlas_" + export.class_name(s["name"]), "Addons")
        if on_windows and os.path.isdir(addons):
            for n in sorted(os.listdir(addons)):
                if n.lower().endswith(".pbo"):
                    try:
                        with open(os.path.join(addons, n), "ab"):
                            pass
                    except OSError:
                        raise RuntimeError(f"This map is in use, so it cannot be updated: another program has {n} open. Close DayZ "
                                           "(and DayZ Publisher if an upload is still running), then click Update again.")
        s["edits_follow_slope"] = settings.get("edits_follow_slope") is True
        s["edits_fit_land"] = settings.get("edits_fit_land") is True
        s["_work_drive"] = paths.get("work_drive")
        h, locs, rds = make_world(s, job.log)
        _places.write_edit(export.class_name(s["name"]), s, job.log)
        key = (settings.get("api_key") or "").strip()
        if key and locs and not s.get("land_only"):
            try:
                from . import planner
                briefs = planner.design_locations(s, key, settings.get("model") or "claude-sonnet-5-5")
                hit = 0
                for l in locs:
                    b = briefs.get(l["name"])
                    if b:
                        l["design"] = b
                        hit += 1
                        if b.get("story"):
                            job.log(f"Design: {l['name']}: {str(b['story'])[:160]}")
                job.log(f"Claude designed {hit} of {len(locs)} locations.")
            except Exception as e:
                job.log(f"Note: Claude could not design the locations ({e}). Built-in variety was used instead.")
        lib_places = real_places()
        if s.get("copy_real") and lib_places:
            copied = sum(1 for l in locs if l.get("_foot") is not None)
            if not any("ground" in p for p in lib_places):
                job.log("WARNING: NOTHING WAS COPIED FROM REAL MAPS. The places library was made by an older version of Atlas. "
                        "Go to the Library tab, press 'Learn places from maps' again, then rebuild. This build used generated locations.")
            else:
                job.log(f"Real places: {copied} of {len(locs)} locations are copies of real places; the rest are generated.")
        got = locations.count_by_type(locs)
        if got != want:
            raise RuntimeError(f"Location count mismatch (asked {want}, placed {got}). Nothing was built.")
        job.log("Location check passed: " + ", ".join(f"{v} x {locations.TYPES[k]['label']}" for k, v in sorted(got.items())) if got else "No locations requested.")
        job.progress = 0.12
        work = paths["work_drive"] if on_windows else os.path.join(out_dir, "_workdrive")
        from . import surface as _surface
        job.log(f"Ground textures: {_surface.use_ground(s)} set ({', '.join(_surface.LAYERS)})")
        usable = export.check_layers(work, job.log) if on_windows else None
        own_nav = build.own_navmesh(_dirs.DATA_DIR, export.class_name(s["name"]))
        nav = None if own_nav else (build.find_vanilla_navmesh(work, job.log) if on_windows else None)
        if own_nav:
            job.log("AI pathing: using this map's own pathing file. Make it again after big changes to land or buildings "
                    "(the Guide says how).")
        elif nav:
            job.log(f"AI pathing: using stock file {nav} as a stand-in. Infected and animals will not find their way "
                    "properly until this map has its own pathing file; the Guide's \"AI pathing\" steps make one.")
        app_dir = _dirs.DATA_DIR
        library = assets.load(app_dir)
        if (library is None or library.get("_stale")) and on_windows:
            # first build on this PC: without the list of the game's trees, rocks and buildings the map comes out bare.
            # An older list is scanned again once, since it missed models (the game's car wrecks).
            job.log("Scanning the game's trees, rocks and buildings (about a minute, once)..." if library is None else
                    "Scanning the game's models again: this version of Atlas also uses the game's car wrecks, ponds and "
                    "streams (about a minute, once)...")
            try:
                folders = [f.strip() for f in (settings.get("asset_folders") or "").replace(";", "\n").split("\n")
                           if f.strip() and os.path.isdir(f.strip())]
                assets.scan(paths["work_drive"], folders, job.log, lambda f: None, os.path.join(app_dir, "library"))
                library = assets.load(app_dir)
            except Exception as e:
                job.log(f"WARNING: the asset scan did not finish ({e}). The map will have no trees, rocks or buildings; "
                        "press Scan assets on the Assets tab, then update the map.")
        loc_dir = os.path.join(app_dir, "projects", export.class_name(s["name"]), "locations")
        if library is not None:
            library["_places"] = real_places() if s.get("copy_real") else []
            library["_scatter"] = scatter_lib() if s.get("copy_real") else {}
        mods = None
        if library and (int(settings.get("mod_share", 50)) > 0 or s.get("land_only")):
            from . import roles
            mods = dict(roles=roles.load(os.path.join(app_dir, "library"), library, job.log),
                        off=settings.get("mods_off", ["DownbadServer"]), share=int(settings.get("mod_share", 50)) / 100.0,
                        trees=bool(settings.get("mod_trees")))
        # Copying other mods' models into the map's own mod is only for mods the user made or may repack.
        # Off unless switched on in Settings (a copy run from source keeps the old behaviour: on).
        bundle = bool(settings.get("bundle_mods", not _dirs.FROZEN))
        proj = export.export_project(h, s, locs, rds, work, job.log,
                                     lambda f: setattr(job, "progress", 0.12 + 0.5 * f), usable, nav,
                                     library=library, locations_dir=loc_dir, regenerate=bool(s.get("regenerate_locations")), mods=mods,
                                     brand=on_windows and bundle and settings.get("brand_assets", True) is not False,
                                     game=(paths or {}).get("game"))
        job.progress = 0.62
        cls = proj["class_name"]
        spawn = export.spawn_point(locs, h, s["size_m"])
        lots = (s.get("_wild") or {}).get("sites") or s.get("_lots") or []
        stops = list(locs) + [dict(x=t["x"], z=t["z"], name=f"{t['id']} {t['label']}") for t in lots]   # C in the test mission tours the lots
        mission = export.write_mission(out_dir, cls, spawn, stops)
        if lots:
            with open(os.path.join(out_dir, cls + "-building-lots.txt"), "w", encoding="utf-8") as fh:
                fh.write(f"Building lots on {s['name']}: X marks on the map (yellow for building spots and big places, red for the rest). Position is X / Z in metres; size is the rough length x width of flat ground.\n\n")
                for t in lots:
                    fh.write(f"{t['id']}  {t['label']:<46} {t['x']:>8.0f} / {t['z']:<8.0f} about {2 * t['a']:.0f} x {2 * t['b']:.0f} m   "
                             + ("yellow X, major place" if t.get("big") else "red X") + f", flat pad at {t.get('height', 0):.0f} m\n")
            with open(os.path.join(out_dir, cls + "-building-lots.json"), "w", encoding="utf-8") as fh:
                json.dump(lots, fh, indent=1)
            job.log(f"Building lots: {len(lots)} marked with an X on the map and listed in {os.path.join(out_dir, cls + '-building-lots.txt')}")
        result = dict(class_name=cls, project=proj["root"], mission=mission, output=out_dir, log=log_path,
                      locations=loc_dir, objects=proj.get("objects", 0))
        if settings.get("server_mission", True) is not False:
            try:
                from . import mission as _mission
                net = (s.get("_wild") or {}).get("roads") or [r.get("points") for r in (rds or []) if isinstance(r, dict)]
                result["server_mission"] = _mission.write_server_mission(
                    out_dir, cls, s["name"], VERSION, h, s["size_m"], lots, locs + (s.get("_own_sites") or []), net, proj.get("buildings") or [],
                    settings, os.path.join(app_dir, "cache"), job.log, region=_region_active(s))
            except Exception as e:
                job.log(f"WARNING: the server mission could not be written ({e}). The map itself is not affected.")
        if on_windows:
            mod_name = "Atlas_" + cls
            fast = os.path.join(app_dir, "cache", "paa", cls) if settings.get("fast_pack", True) is not False else None
            mod, _ = build.pack(proj, paths, out_dir, mod_name, job.log, author=settings.get("author") or "", fast_cache=fast,
                                progress=lambda f: setattr(job, "progress", 0.62 + 0.3 * f))
            job.progress = 0.97
            result["mod"] = mod
            extra = []
            for top in proj.get("packs") or []:   # ready-made DownBad models used on this map (dead palms)
                from . import packs as _packs
                nfiles = _packs.write(top, os.path.join(mod, "Addons"), proj["class_name"], job.log, paths=paths)
                job.log(f"Added the DownBad model pack '{top}' ({nfiles} files) to the map's own mod.")
            if proj.get("addons"):
                from . import unpack
                # One mod to load: every mod model placed on the map, with the textures and materials it uses,
                # is copied into the map's own mod. Nothing else has to be subscribed to or loaded.
                wanted, found, missing = list(proj["addons"]), {}, []
                if not bundle:
                    job.log("Mod models on this map stay in their own mods, so those mods are loaded alongside the map. "
                            "(Settings has a switch to copy them into the map's own mod, for mods you made or may repack.)")
                try:
                    if not bundle:
                        raise StopIteration
                    n, lost, carried, lost_tex = unpack.bundle_models(proj.get("models") or [], paths["game"],
                                                           os.path.join(mod, "Addons"), proj["class_name"], job.log,
                                                           brand=bool(proj.get("brand")))
                    size = sum(os.path.getsize(os.path.join(mod, "Addons", f)) for f in os.listdir(os.path.join(mod, "Addons"))
                               if f.startswith(proj["class_name"] + "_x_")) / 1e6
                    job.log(f"Copied {n:,} model and texture files ({size:.0f} MB) from your mods into the map's own mod "
                            f"({', '.join(carried)}). The map now loads on its own.")
                    if proj.get("brand"):
                        carried = sorted(set(carried) | {a.lower() for a in proj["addons"]})   # all placed folders are now ours
                    if lost:
                        job.log(f"WARNING: {len(lost)} placed models were not found in any installed mod and will be "
                                f"invisible: {', '.join(lost[:6])}{' ...' if len(lost) > 6 else ''}")
                    if lost_tex:
                        folders = sorted({"\\".join(t.split("\\")[:-1]) for t in lost_tex})
                        job.log(f"WARNING: {len(lost_tex)} textures used by those models are not in any installed mod, so the "
                                f"models using them will be grey. They belong in: {', '.join(folders[:5])}. "
                                f"Subscribe to the mod that has that folder, then rebuild.")
                    wanted = [a for a in wanted if a.lower() not in carried]
                except StopIteration:
                    pass
                except Exception as e:
                    job.log(f"WARNING: could not copy the mod models into the map ({e}).")
                    if proj.get("brand"):
                        job.log("WARNING: the map file already points at the DownBad folder names, so trees and other mod "
                                "models will be missing in game until a rebuild copies them successfully.")
                if wanted:
                    found, missing = unpack.mods_providing(wanted, paths["game"])
                seen = []
                for a in wanted:
                    m = found.get(a)
                    if m and m["path"] not in seen:
                        seen.append(m["path"])
                extra = seen
                names = sorted({found[a]["name"].split("  (")[0] for a in found})
                if names:
                    job.log("This map places models from these mods, so they are loaded with it: " + ", ".join(names))
                if missing:
                    job.log("WARNING: no installed mod provides: " + ", ".join(missing) +
                            ". Objects from them will be invisible in game until that mod is installed and loaded.")
                result["needs_mods"] = names
            try:
                from . import ground as _ground
                _ground.pack_step_sounds(mod, cls, f"dba_{cls}_world", s.get("_step_sounds"), job.log)
            except Exception as e:
                job.log(f"WARNING: footstep sounds for the custom ground could not be added ({e}).")
            try:
                build.pack_navmesh(own_nav, mod, proj["prefix"], cls, job.log)     # before signing, so it is signed too
            except Exception as e:
                job.log(f"WARNING: this map's own AI pathing file could not be added ({e}).")
            if settings.get("sign_mods", True) is not False:
                try:
                    result["key"] = build.sign_mod(mod, paths, os.path.join(app_dir, "keys"), settings.get("author") or "", job.log)
                except Exception as e:
                    job.log(f"WARNING: the mod could not be signed ({e}). It still works on servers that do not check signatures.")
            try:
                nb, nsave = build.write_navmesh_helper(out_dir, mod, paths, cls, spawn, extra, _dirs.DATA_DIR)
                result["navmesh_helper"] = nb
                if not own_nav:
                    job.log(f"AI pathing: to make this map's own file, double-click {nb} and follow the four steps it shows.")
            except Exception as e:
                job.log(f"Note: the AI pathing helper could not be written ({e}).")
            result["launcher"] = build.write_launcher(out_dir, mod, mission, paths, cls, extra)
            if proj.get("server_objects"):
                sp = os.path.join(out_dir, proj["class_name"] + "-server-objects.json")
                with open(sp, "w", encoding="utf-8") as f:
                    json.dump(dict(Objects=proj["server_objects"]), f, indent=1)
                job.log(f"Server spawn file for the {len(proj['server_objects']):,} objects that are not in the map: {sp}")
            _ground.mark_baked(proj["class_name"], job.log)
            from . import studio as _studio
            _studio.mark_applied(proj["class_name"])
            job.log(f"Done. Mod folder: {mod}")
            job.log(f"Double-click {result['launcher']} (or press Play here) to walk the map.")
            job.log("In game: hold E to fly where you look, hold Q to fly fast, press C to jump to the next location.")
        else:
            job.log("Project written. Packing was skipped because this is not Windows.")
        job.result = result
        job.progress = 1.0
    except Exception as e:
        job.error = str(e)
        job.log("STOPPED: " + str(e))
        if not isinstance(e, (RuntimeError, locations.PlacementError)):
            job.log(traceback.format_exc())
    finally:
        job.running = False
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("\n".join(job.lines))
        except OSError:
            pass
