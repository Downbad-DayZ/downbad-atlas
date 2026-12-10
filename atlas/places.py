"""Places: builds made in an editor (.dze, with the .arc Architect writes beside it) kept as movable pieces.

A place is read once into its own frame: every object relative to the middle of the build, and the shape of the
ground it was built on. It can then be set down anywhere on a new map, turned to face any way: the land under it is
reshaped to the ground it was built on and blended into the land around, and every object keeps its position
relative to the others and to that ground, sunk or raised exactly as it was placed."""
import json
import math
import os
import re
import numpy as np
from . import appdirs as _dirs
from . import edits as _edits
from .locations import TYPES as _TYPES

LIB_DIR = os.path.join(_dirs.DATA_DIR, "Places")
CELL = 4.0            # metres between the points of a place's own ground
EDGE = 45.0           # metres over which a place's ground fades into the land around it
NEAR = 18.0           # metres round every object where the build's own ground is used in full
SEA_TIED = 1.2        # a build whose lowest ground is under this height (metres above the sea) stands at the water

KINDS = [   # first match wins: (kind, words looked for in type and model names, how many objects must match)
    ("airfield", ("airfield", "runway", "hangar", "atc", "airport"), 3),
    ("military_base", ("mil_", "military", "barracks", "tisy", "guardhouse", "bunker", "hbarrier", "hesco", "camonet"), 6),
    ("port", ("pier", "harbour", "dock", "container", "crane", "ship", "boat", "lighthouse", "wharf"), 4),
    ("industrial", ("industrial", "factory", "smokestack", "tank_", "silo", "workshop", "quarry", "sawmill", "pipe"), 5),
    ("castle", ("castle", "ruin", "bastion", "rampart"), 3),
    ("camp", ("tent", "camp", "fireplace", "hunting"), 3),
]


def _slug(name):
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_")[:60] or "place"


def read(path, log=lambda m: None, whole=True):
    """One editor build as a place. `path` is the .dze or the .arc; whichever exists beside it is used too.
    whole=False only reads the objects (for a file of many builds that is about to be taken apart)."""
    stem = os.path.splitext(path)[0]
    dze, arc = stem + ".dze", stem + ".arc"
    name = os.path.basename(stem)
    objs, world, ground = [], "", False
    if os.path.isfile(arc):
        with open(arc, encoding="utf-8", errors="replace") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        world = str((rows[0] if rows else {}).get("world") or "")
        for r in rows[1:]:
            x = r.get("x")
            if not isinstance(x, list) or len(x) != 12:
                continue
            g = r.get("g")
            objs.append(dict(t=str(r.get("t") or ""), m=str(r.get("m") or "").lower(), x=[float(v) for v in x],
                             s=float(r.get("s") or 1.0), g=None if g is None else float(g)))
        ground = any(o["g"] is not None for o in objs)
    elif os.path.isfile(dze):
        d = _edits.read_dze(dze)
        world = str(d.get("world") or "")
        for o in d.get("objects", []):
            m = _edits.matrix(o["pos"], o["ori"], o.get("scale", 1.0))      # 3 rows of 4: side, up, forward | position
            flat = [float(m[r][c]) for c in range(3) for r in range(3)] + [float(m[r][3]) for r in range(3)]
            objs.append(dict(t=str(o.get("type") or ""), m=str(o.get("model") or "").lower(), x=flat,
                             s=float(o.get("scale", 1.0)), g=None))
    else:
        raise ValueError(f"There is no .dze or .arc file at {stem}")
    if not objs:
        raise ValueError(f"{name} has no objects in it.")
    p = dict(name=name, world=world, objects=objs, has_ground=ground)
    return study(p) if whole else p


def study(p):
    """Works out a place's own frame: its middle, how far it reaches, what kind of place it is, the mods it uses and
    the ground it was built on."""
    pos = np.array([o["x"][9:12] for o in p["objects"]], np.float64)
    lo, hi = pos[:, [0, 2]].min(0), pos[:, [0, 2]].max(0)
    cx, cz = (lo + hi) / 2.0
    p["center"] = [float(cx), float(cz)]
    p["half"] = [float((hi[0] - lo[0]) / 2.0), float((hi[1] - lo[1]) / 2.0)]
    p["radius"] = float(np.hypot(pos[:, 0] - cx, pos[:, 2] - cz).max()) + 8.0
    names = [(o["t"] + " " + o["m"].split("\\")[-1]).lower() for o in p["objects"]]     # not the mod's folder name
    kind, best = ("village" if len(names) < 250 else "town"), 0.0
    for k, keys, need in KINDS:
        hits = sum(1 for nm in names if any(w in nm for w in keys))
        share = hits / len(names)
        if hits >= need and share >= 0.04 and share > best:       # the kind most of its telling objects point to
            kind, best = k, share
    p["kind"] = kind
    tops = {}
    for o in p["objects"]:
        top = o["m"].lstrip("\\").split("\\")[0]
        if top and top not in ("dz", "ca"):
            tops[top] = tops.get(top, 0) + 1
    p["mods"] = sorted(tops, key=lambda t: -tops[t])
    _ground(p, pos, cx, cz)
    return p


def _ground(p, pos, cx, cz):
    """The ground the place was built on, as a small grid of heights round its middle (north up, like the land)."""
    r = p["radius"] + NEAR + EDGE                          # the grid reaches as far as the build's ground does
    n = int(math.ceil(2 * r / CELL)) + 1
    xs = (np.arange(n) - (n - 1) / 2.0) * CELL                  # east
    zs = ((n - 1) / 2.0 - np.arange(n)) * CELL                  # row 0 is the north edge
    gx, gz = np.meshgrid(xs, zs)
    known = np.array([o["g"] is not None for o in p["objects"]])
    # how far each grid point is from the nearest object: the build's ground only counts close to what was built
    ax, az = pos[:, 0] - cx, pos[:, 2] - cz
    o_ = np.argsort(az)
    ax, az = ax[o_], az[o_]
    near = np.full((n, n), 1e9)
    for i in range(n):
        a, b = np.searchsorted(az, zs[i] - (NEAR + EDGE)), np.searchsorted(az, zs[i] + (NEAR + EDGE))
        if b > a:
            near[i] = np.sqrt(((gx[i][:, None] - ax[None, a:b]) ** 2 + (zs[i] - az[None, a:b]) ** 2).min(1))
    t = np.clip(1.0 - (near - NEAR) / EDGE, 0.0, 1.0)
    p["weight"] = (t * t * (3 - 2 * t)).astype(np.float32)
    if not known.any():
        p["base"] = float(np.percentile(pos[:, 1], 10))          # no ground on record: taken as flat under the build
        p["patch"] = np.zeros((n, n), np.float32)
        p["sea_tied"] = False
        return
    sx, sz = pos[known, 0] - cx, pos[known, 2] - cz
    sg = np.array([o["g"] for o in p["objects"] if o["g"] is not None], np.float64)
    base = float(np.median(sg))
    # each grid point takes the heights of the objects near it, the nearest counting most
    out = np.zeros((n, n), np.float64)
    order = np.argsort(sz)
    sx, sz, sg = sx[order], sz[order], sg[order]
    for i in range(n):
        reach = 30.0
        while True:                                        # only the objects in a band round this row
            a, b = np.searchsorted(sz, zs[i] - reach), np.searchsorted(sz, zs[i] + reach)
            if b - a >= min(12, len(sz)) or reach > 4 * r + 100:
                break
            reach *= 2
        bx, bz, bg = sx[a:b], sz[a:b], sg[a:b]
        d2 = (gx[i][:, None] - bx[None, :]) ** 2 + (zs[i] - bz[None, :]) ** 2
        w = 1.0 / (d2 + 4.0) ** 2
        out[i] = (w * bg[None, :]).sum(1) / w.sum(1)
    p["base"] = base
    p["patch"] = (out - base).astype(np.float32)
    p["sea_tied"] = bool(sg.min() < SEA_TIED)


def split(p, gap=60.0, smallest=8):
    """One file holding many builds, taken apart: objects closer than `gap` metres to each other (in a chain) are one
    build. Returns the builds largest first, named after the file with a number; groups of fewer than `smallest`
    objects (a stray sign, a lone wreck) are left out and counted. Returns (places, objects left out)."""
    pts = np.array([[o["x"][9], o["x"][11]] for o in p["objects"]], np.float64)
    step = gap / 3.0                                       # objects are joined through the squares they stand in
    key = np.floor(pts / step).astype(np.int64)
    cells = {}
    for i, k in enumerate(map(tuple, key.tolist())):
        cells.setdefault(k, []).append(i)
    label, groups = {}, {}
    for start in cells:
        if start in label:
            continue
        label[start] = start
        todo, members = [start], []
        while todo:
            cx, cz = todo.pop()
            members.extend(cells[(cx, cz)])
            for dx in range(-3, 4):
                for dz in range(-3, 4):
                    nb = (cx + dx, cz + dz)
                    if nb in cells and nb not in label:
                        label[nb] = start
                        todo.append(nb)
        groups[start] = members
    out, dropped = [], 0
    for members in sorted(groups.values(), key=len, reverse=True):
        if len(members) < smallest:
            dropped += len(members)
            continue
        q = dict(name=f"{p['name']} {len(out) + 1:02d}", world=p["world"], has_ground=p["has_ground"],
                 objects=[p["objects"][i] for i in members])
        out.append(study(q))
    return out, dropped


def card(p):
    """What the Places tab shows for one place."""
    return dict(name=p["name"], kind=p["kind"], objects=len(p["objects"]), width=round(2 * p["half"][0]),
                depth=round(2 * p["half"][1]), radius=round(p["radius"]), mods=p["mods"], world=p["world"],
                has_ground=bool(p["has_ground"]), sea_tied=bool(p.get("sea_tied")),
                relief=round(float(p["patch"].max() - p["patch"].min()), 1))


def _weights(p, n, cell, x, z, yaw_deg):
    """For every land cell near where the place is set down: how much the place's ground counts there (1 inside
    the build, fading to 0 over EDGE metres) and the place's own ground height at that spot."""
    r = p["radius"] + EDGE
    c0, c1 = max(0, int((x - r) / cell)), min(n - 1, int((x + r) / cell) + 1)
    r0, r1 = max(0, int(n - 1 - (z + r) / cell)), min(n - 1, int(n - 1 - (z - r) / cell) + 1)
    if c0 > c1 or r0 > r1:
        return None
    wx = np.arange(c0, c1 + 1) * cell - x
    wz = (n - 1 - np.arange(r0, r1 + 1)) * cell - z
    gx, gz = np.meshgrid(wx, wz)
    a = math.radians(yaw_deg)                              # turning the place clockwise seen from above
    lx = gx * math.cos(a) - gz * math.sin(a)               # back into the place's own frame
    lz = gx * math.sin(a) + gz * math.cos(a)
    patch = p["patch"]
    m = patch.shape[0]
    fx = np.clip(lx / CELL + (m - 1) / 2.0, 0, m - 1)
    fy = np.clip((m - 1) / 2.0 - lz / CELL, 0, m - 1)
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    x1, y1 = np.minimum(x0 + 1, m - 1), np.minimum(y0 + 1, m - 1)
    tx, ty = fx - x0, fy - y0
    local = (patch[y0, x0] * (1 - tx) * (1 - ty) + patch[y0, x1] * tx * (1 - ty)
             + patch[y1, x0] * (1 - tx) * ty + patch[y1, x1] * tx * ty)
    wg = p["weight"]
    w = (wg[y0, x0] * (1 - tx) * (1 - ty) + wg[y0, x1] * tx * (1 - ty) + wg[y1, x0] * (1 - tx) * ty + wg[y1, x1] * tx * ty)
    inside = (np.abs(lx) <= (m - 1) / 2.0 * CELL) & (np.abs(lz) <= (m - 1) / 2.0 * CELL)
    w = np.where(inside, w, 0.0)
    return (slice(r0, r1 + 1), slice(c0, c1 + 1)), w, local


def set_down(h, size_m, p, x, z, yaw_deg=0.0, level=None):
    """Reshapes the land `h` (row 0 = north edge) so the place stands at (x, z), turned by yaw_deg. Returns the
    height its base ground ends up at. A place that stood at the water keeps its height above the sea; any other
    takes the height of the land it is put on (or `level` when given)."""
    n = h.shape[0]
    cell = size_m / n
    got = _weights(p, n, cell, x, z, yaw_deg)
    if got is None:
        raise ValueError(f"{p['name']} was put outside the map.")
    where, w, local = got
    if level is None:
        if p.get("sea_tied"):
            level = p["base"]
        else:
            inside = w > 0.999
            level = float(np.median(h[where][inside])) if inside.any() else float(np.median(h[where]))
            level = max(level, 2.0)                        # never set an inland build down in the water
    h[where] = (h[where] * (1 - w) + (level + local) * w).astype(h.dtype)
    return float(level)


def objects_at(p, x, z, yaw_deg, level):
    """The place's objects where it now stands: (type, model, 12 numbers: side, up, forward, position, scale)."""
    a = math.radians(yaw_deg)
    ca, sa = math.cos(a), math.sin(a)
    rot = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])       # clockwise seen from above
    cx, cz = p["center"]
    lift = level - p["base"]
    out = []
    for o in p["objects"]:
        m = np.array(o["x"], np.float64)
        axes = [rot @ m[0:3], rot @ m[3:6], rot @ m[6:9]]
        rel = rot @ np.array([m[9] - cx, 0.0, m[11] - cz])
        pos = [x + rel[0], m[10] + lift, z + rel[2]]
        out.append((o["t"], o["m"], [float(v) for ax in axes for v in ax] + [float(v) for v in pos], o["s"]))
    return out


def propose(places, h, size_m, seed=1, taken=()):
    """Where each place could go on the land: the ones that stood at the water on low shore, the rest on the
    flattest free ground, none overlapping. Returns [(index, x, z, yaw)] in the order given; a place that could
    not be fitted is left out."""
    n = h.shape[0]
    cell = size_m / n
    k = max(1, int(round(24.0 / cell)))                         # look at the land every 24 m or so
    hs = h[::k, ::k].astype(np.float64)
    gy, gx = np.gradient(hs, cell * k)
    slope = np.hypot(gx, gy)
    ys, xs = np.mgrid[0:hs.shape[0], 0:hs.shape[1]]
    wx, wz = xs * k * cell, (n - 1 - ys * k) * cell
    rng = np.random.default_rng(seed)
    taken, out = [tuple(t) for t in taken], []
    order = sorted(range(len(places)), key=lambda i: (not places[i].get("sea_tied"), -places[i]["radius"]))
    for i in order:
        p = places[i]
        r = p["radius"]
        ok = (wx > r + 60) & (wx < size_m - r - 60) & (wz > r + 60) & (wz < size_m - r - 60)
        if p.get("sea_tied"):
            ok &= (hs > 0.5) & (hs < 6.0)
            score = slope + np.abs(hs - max(p["base"], 1.0)) * 0.05
        else:
            ok &= hs > 4.0
            score = slope.copy()
        for tx, tz, tr in taken:
            ok &= np.hypot(wx - tx, wz - tz) > (r + tr + 2 * EDGE + 80)
        if not ok.any():
            continue
        score = np.where(ok, score + rng.random(score.shape) * 0.01, np.inf)
        j = int(np.argmin(score))
        x, z = float(wx.flat[j]), float(wz.flat[j])
        taken.append((x, z, r))
        out.append((i, x, z, 0.0))
    out.sort(key=lambda t: t[0])
    return out


# ------------------------------------------------------------------ the builds kept in the Places folder
_CACHE = {}


def library(log=lambda m: None):
    """Every build in the Places folder, as places. A file holding several builds is taken apart; each piece has
    the id "<file>#<number>". Files are only read again when they change."""
    os.makedirs(LIB_DIR, exist_ok=True)
    stems = {}
    for fn in sorted(os.listdir(LIB_DIR)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".dze", ".arc"):
            stems.setdefault(stem, []).append(os.path.join(LIB_DIR, fn))
    out = []
    for stem, paths in stems.items():
        stamp = tuple(sorted((p, os.path.getmtime(p), os.path.getsize(p)) for p in paths))
        got = _CACHE.get(stem)
        if not got or got[0] != stamp:
            try:
                raw = read(paths[0], log, whole=False)
                parts, left = split(raw)
                if len(parts) <= 1:                    # one build: nothing is a stray, an outlying piece belongs to it
                    raw["name"] = stem
                    parts, left = [study(raw)], 0
                for k, q in enumerate(parts):
                    q["id"] = f"{stem}#{k + 1}"
                got = (stamp, parts, left, "")
            except Exception as e:
                got = (stamp, [], 0, str(e))
            _CACHE[stem] = got
        out.append(dict(file=stem, places=got[1], left_out=got[2], error=got[3]))
    for gone in set(_CACHE) - set(stems):
        _CACHE.pop(gone, None)
    return out


def get(pid):
    for f in library():
        for q in f["places"]:
            if q["id"] == pid:
                return q
    return None


def save_upload(name, data):
    """Keeps an uploaded .dze or .arc in the Places folder."""
    base = os.path.basename(str(name).replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    if ext.lower() not in (".dze", ".arc"):
        raise ValueError("Only .dze and .arc files can be added as places.")
    if len(data) > 200 * 1024 * 1024:
        raise ValueError("That file is larger than 200 MB.")
    os.makedirs(LIB_DIR, exist_ok=True)
    dest = os.path.join(LIB_DIR, _slug(stem) + ext.lower())
    with open(dest, "wb") as f:
        f.write(data)
    return dest


def remove(stem):
    n = 0
    for ext in (".dze", ".arc"):
        p = os.path.join(LIB_DIR, _slug(stem) + ext)
        if os.path.isfile(p):
            os.remove(p)
            n += 1
    return n


# ------------------------------------------------------------------ into a map
def apply(h, spec, log=lambda m: None):
    """Sets every build the map asks for (spec["builds"]: id, and x, z, yaw once it has been given a spot) down on
    the land, reshaping the ground under each. Builds with no spot yet are given one. What was done is kept in
    spec["_builds"] for the picture, for the roads and for writing the objects out."""
    asked = [b for b in (spec.get("builds") or []) if isinstance(b, dict) and b.get("id")]
    spec["_builds"] = []
    if not asked:
        return
    size_m = float(spec["size_m"])
    found = [(b, get(str(b["id"]))) for b in asked]
    for b, p in found:
        if p is None:
            log(f"Places: the build '{b['id']}' is no longer in the Places folder. It was left out.")
    found = [(b, p) for b, p in found if p is not None]
    loose = [k for k, (b, p) in enumerate(found) if not (_isnum(b.get("x")) and _isnum(b.get("z")))]
    spots = {}
    if loose:
        fixed = [(float(b["x"]), float(b["z"]), p["radius"]) for k, (b, p) in enumerate(found) if k not in loose]
        fixed += [(float(l["x"]), float(l["z"]), float(l.get("radius") or 150.0)) for l in (spec.get("_locs") or [])]
        for i, x, z, yaw in propose([found[k][1] for k in loose], h, size_m, int(spec.get("seed", 1)), taken=fixed):
            spots[loose[i]] = (x, z, yaw)
    for k, (b, p) in enumerate(found):
        if k in spots:
            x, z, yaw = spots[k]
        elif k in loose:
            log(f"Places: no room was found for '{p['name']}' on this land. It was left out; a larger map or fewer "
                "places would fit it.")
            continue
        else:
            x, z, yaw = float(b["x"]), float(b["z"]), float(b.get("yaw") or 0.0)
        r = p["radius"]
        x, z = min(max(x, r + 20), size_m - r - 20), min(max(z, r + 20), size_m - r - 20)
        n_ = h.shape[0]
        around = float(h[int(min(max(n_ - 1 - z / (size_m / n_), 0), n_ - 1)), int(min(max(x / (size_m / n_), 0), n_ - 1))])
        level = set_down(h, size_m, p, x, z, yaw)
        name_ = str(b.get("name") or p["name"])
        if p.get("sea_tied") and around > level + 6.0:
            log(f"Places: {name_} was built at the water, and the land where it now stands is {around - level:.0f} m "
                "higher, so it sits in a hollow. Move it to a shore.")
        elif p.get("sea_tied") and around < -3.0:
            log(f"Places: {name_} now stands out in the sea ({-around:.0f} m deep there), on ground raised for it. "
                "Move it to a shore.")
        spec["_builds"].append(dict(id=p["id"], name=str(b.get("name") or p["name"]), kind=str(b.get("kind") or p["kind"]),
                                    x=round(x, 1), z=round(z, 1), yaw=round(yaw, 1), level=level, radius=round(r),
                                    half=[round(v, 1) for v in p["half"]], objects=len(p["objects"])))
    if spec["_builds"]:
        log(f"Places: {len(spec['_builds'])} of your own builds set down, the land reshaped under each: "
            + ", ".join(f"{b['name']} at {b['x']:.0f}, {b['z']:.0f}" for b in spec["_builds"][:8])
            + (" ..." if len(spec["_builds"]) > 8 else ""))


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _ypr(m12):
    """Yaw, pitch, roll (degrees) and scale of a transform, the opposite of edits.matrix."""
    side, fwd = np.array(m12[0:3], np.float64), np.array(m12[6:9], np.float64)
    sc = float(np.linalg.norm(side)) or 1.0
    side, fwd = side / sc, fwd / (float(np.linalg.norm(fwd)) or 1.0)
    pitch = math.asin(max(-1.0, min(1.0, fwd[1])))
    yaw = math.atan2(fwd[0], fwd[2])
    side0 = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    up0 = np.cross(fwd, side0)
    roll = math.atan2(-float(side @ up0), float(side @ side0))
    return [math.degrees(yaw) % 360.0, math.degrees(pitch), math.degrees(roll)], sc


EDIT_NAME = "atlas_places"


def write_edit(cls, spec, log=lambda m: None):
    """Writes the builds, where they now stand, as an editor file pair in this map's Edits folder
    (atlas_places.dze and .arc). From there they are built into the map by the same path as any build made in
    Architect: exact positions, the mods' models carried along, trees kept off them."""
    import struct
    folder = os.path.join(_edits.EDITS_DIR, cls)
    dze, arc = os.path.join(folder, EDIT_NAME + ".dze"), os.path.join(folder, EDIT_NAME + ".arc")
    done = spec.get("_builds") or []
    if not done:
        for f in (dze, arc):
            if os.path.isfile(f):
                os.remove(f)
        return 0
    os.makedirs(folder, exist_ok=True)

    def s(t):
        b = str(t).encode("utf-8")
        return struct.pack("<i", len(b)) + b

    def fa(v):
        return struct.pack("<i", len(v)) + struct.pack(f"<{len(v)}f", *v)
    body, lines, n = [], [json.dumps(dict(arc=1, world=cls, build=0, by="atlas places"))], 0
    for b in done:
        p = get(b["id"])
        if p is None:
            continue
        for t, model, m12, sc in objects_at(p, b["x"], b["z"], b["yaw"], b["level"]):
            ypr, scale = _ypr(m12)
            pos = [float(np.float32(v)) for v in m12[9:12]]          # as the .dze will hold them
            m12 = list(m12[:9]) + pos
            name = t or model.split("\\")[-1]
            body.append(s(name) + s(name) + fa(pos) + fa([float(np.float32(v)) for v in ypr]) + struct.pack("<f", scale)
                        + struct.pack("<6i", 0, 0, 0, 0, 0, 0) + s("") + struct.pack("<i", 0))
            lines.append(json.dumps(dict(t=name, m=model, x=[round(float(v), 6) for v in m12], o=[round(v, 4) for v in ypr],
                                         s=round(scale, 5)), separators=(",", ":")))
            n += 1
    head = s("EditorBinned") + struct.pack("<i", 8) + s(cls) + fa([0.0, 0.0, 0.0]) + s("") + struct.pack("<i", 0) \
        + struct.pack("<2i", 0, 0) + struct.pack("<i", n)
    with open(dze, "wb") as f:
        f.write(head + b"".join(body) + struct.pack("<i", 0))
    with open(arc, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    log(f"Places: {n:,} objects from {len(done)} of your builds written for building in ({EDIT_NAME}.dze).")
    return n


_Q = {}


def quality(p, have=None):
    """How well a learned place will set down somewhere else: (rise and fall of its ground in metres, share of
    its pieces that can be copied). A town spread over a 90 m hillside turns gentle land into cliffs, and one built
    mostly from its map's own mod models comes across as a few leftovers."""
    key = (p.get("map"), p.get("x"), p.get("z"), len(p.get("objects") or ()), id(have))
    q = _Q.get(key)
    if q is None:
        rel = np.array([o[5] for o in p.get("objects") or [(0, 0, 0, 0, 0, 0.0)]], np.float32)
        rise = float(np.percentile(rel, 98) - np.percentile(rel, 2)) if len(rel) else 0.0
        g = p.get("ground")
        if g and p.get("ground_half"):
            # a wall of ground taller than 30 m between two neighbouring readings is not a hillside: the place sat at
            # the edge of its map, or over a pit or a bunker dug far below it. Such ground cannot be set down anywhere.
            nG = 2 * int(p["ground_half"])
            G = np.full((nG, nG), np.nan, np.float32)
            a_ = np.asarray(g, np.float32).reshape(-1, 3)
            G[a_[:, 1].astype(int), a_[:, 0].astype(int)] = a_[:, 2]
            with np.errstate(invalid="ignore"):
                jump = max(float(np.nanmax(np.abs(np.diff(G, axis=0)), initial=0.0)), float(np.nanmax(np.abs(np.diff(G, axis=1)), initial=0.0)))
            if jump > 30.0:
                rise = max(rise, 999.0)
            # A cliff inside the place itself (a quarry face, a castle crag) comes along to wherever it is set down,
            # and on gentle land it stands out as a wall. Steeper than 45 degrees makes a place fair at best, steeper
            # than 60 degrees awkward.
            stp = float(p.get("ground_step") or 8.0)
            if jump > stp * 1.73:
                rise = max(rise, 2 * GOOD_RISE + 1)
            elif jump > stp:
                rise = max(rise, GOOD_RISE + 1)
        fit = 1.0
        if have is not None and p.get("objects"):
            ok = np.array([m in have for m in p["models"]])
            fit = float(ok[np.array([o[0] for o in p["objects"]], int)].mean())
        q = _Q[key] = (rise, fit)
    return q


GOOD_RISE, GOOD_FIT = 25.0, 0.8


def draw(real, counts, seed=1, skip=(), have=None, max_grade=2):
    """Picks places at random from the ones learned from finished maps: counts is {kind: how many}. Returns the
    picks (never one in `skip`, never the same one twice) and what could not be found. Places that set down well
    (gentle ground, nearly every piece copyable) are drawn first; the awkward ones only when nothing else is left."""
    rng = np.random.default_rng(int(seed))
    used = {tuple(k) for k in skip}
    picks, short = [], {}
    for kind, n in counts.items():
        try:
            n = max(0, min(int(n), 60))
        except (TypeError, ValueError):
            continue
        pool = [p for p in real if p.get("kind") == kind and "ground" in p and (p["map"], p["x"], p["z"]) not in used]
        rng.shuffle(pool)
        def grade(p):
            rise, fit = quality(p, have)
            return 0 if rise <= GOOD_RISE and fit >= GOOD_FIT else 1 if rise <= 2 * GOOD_RISE and fit >= 0.6 else 2
        pool.sort(key=grade)                      # stable: still random within each grade
        pool = [p for p in pool if grade(p) <= max_grade]
        for p in pool[:n]:
            used.add((p["map"], p["x"], p["z"]))
            picks.append(real_card(p, have))
        if len(pool) < n:
            short[kind] = n - len(pool)
    return picks, short


def real_card(p, have=None):
    rise, fit = quality(p, have)
    return dict(map=p["map"], x=p["x"], z=p["z"], kind=p["kind"], buildings=int(p.get("buildings") or 0),
                objects=len(p.get("objects") or []), radius=int(p.get("radius") or 0), coastal=bool(p.get("coastal")),
                roads=int(p.get("roads") or 0), rise=int(round(rise)), fit=int(round(100 * fit)),
                awkward=bool(rise > 2 * GOOD_RISE or fit < 0.6))


def real_counts(real):
    out = {}
    for p in real:
        if "ground" in p:
            out.setdefault(p["map"], {}).setdefault(p["kind"], 0)
            out[p["map"]][p["kind"]] += 1
    return out


def exits_of(p):
    """Where the build's own roads reach its edge, in its own frame: the outermost road piece in each direction."""
    cx, cz = p["center"]
    seen = {}
    for o in p["objects"]:
        if "\\roads\\" in o["m"] or "road" in o["t"].lower():
            dx, dz = o["x"][9] - cx, o["x"][11] - cz
            d = math.hypot(dx, dz)
            if d > 0.55 * p["radius"]:
                key = int((math.degrees(math.atan2(dx, dz)) % 360) // 45)
                if key not in seen or d > seen[key][0]:
                    seen[key] = (d, dx, dz)
    return [(v[1], v[2]) for v in seen.values()]




def as_sites(spec, n):
    """The builds that were set down, as sites the road network and the loot zones can use: where each is, how big,
    what kind, and where its own roads come out."""
    size_m = float(spec["size_m"])
    cell = size_m / n
    out = []
    for k, b in enumerate(spec.get("_builds") or []):
        p = get(b["id"])
        if p is None:
            continue
        a = math.radians(b["yaw"])
        ca, sa = math.cos(a), math.sin(a)
        ex = [[round(b["x"] + dx * ca + dz * sa, 1), round(b["z"] - dx * sa + dz * ca, 1)] for dx, dz in exits_of(p)]
        kind = str(b.get("kind") or "village")
        out.append(dict(id=f"own{k + 1:02d}", type=kind if kind in _TYPES else "poi", size="M", name=b["name"], hint="", notes="",
                        x=b["x"], z=b["z"], radius=float(b["radius"]), height=float(b["level"]), own=True, exits=ex,
                        _gx=int(min(max(round(b["x"] / cell), 0), n - 1)), _gy=int(min(max(round(n - 1 - b["z"] / cell), 0), n - 1))))
    return out


def carve_lakes(h, spec, log=lambda m: None):
    """Lakes asked for on the Places tab (spec["lakes_n"]): each is dug in low, level land away from the sea and from
    every place, down to just under sea level so it fills with water. Returns [(x, z, radius)]."""
    try:
        want = max(0, min(int(spec.get("lakes_n") or 0), 12))
    except (TypeError, ValueError):
        want = 0
    if not want:
        return []
    n = h.shape[0]
    size_m = float(spec["size_m"])
    cell = size_m / n
    k = max(1, int(round(30.0 / cell)))
    hs = h[::k, ::k].astype(np.float64)
    gy, gx = np.gradient(hs, cell * k)
    slope = np.hypot(gx, gy)
    ys, xs = np.mgrid[0:hs.shape[0], 0:hs.shape[1]]
    wx, wz = xs * k * cell, (n - 1 - ys * k) * cell
    from .noise import distance_cells
    to_sea = distance_cells(hs <= 0.3, 60).astype(np.float64) * cell * k
    keep_off = [(float(l["x"]), float(l["z"]), float(l.get("radius") or 150.0)) for l in (spec.get("_locs") or [])]
    keep_off += [(b["x"], b["z"], float(b["radius"])) for b in (spec.get("_builds") or [])]
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 4242)
    made = []
    yy, xx = np.mgrid[0:n, 0:n]
    for i in range(want):
        r = float(rng.uniform(0.016, 0.034) * size_m)                # 160 to 350 m across on a 10 km map, and up
        ok = (hs > 1.5) & (to_sea > r + 250) & (wx > r + 200) & (wx < size_m - r - 200) & (wz > r + 200) & (wz < size_m - r - 200)
        for x, z, rr in keep_off + made:
            ok &= np.hypot(wx - x, wz - z) > rr * 1.1 + r * 2.3 + 60      # the whole bowl stays clear, not just the water
        if not ok.any():
            break
        score = np.where(ok, hs + slope * 60.0 + rng.random(hs.shape) * 2.0, np.inf)     # the lowest, flattest spots
        j = int(np.argmin(score))
        x, z = float(wx.flat[j]), float(wz.flat[j])
        d = np.hypot(xx * cell - x, (n - 1 - yy) * cell - z)
        wob = 1.0 + 0.18 * np.sin(np.arctan2((n - 1 - yy) * cell - z, xx * cell - x) * 3 + rng.uniform(0, 6.3))    # not a perfect circle
        t = np.clip(1.0 - d / (r * wob * 1.9), 0.0, 1.0)
        w = t * t * (3 - 2 * t)
        bed = -3.0 * np.clip(1.0 - d / (r * wob), 0.0, 1.0) ** 0.6 + np.where(d < r * wob, -0.6, 1.2)
        h[:] = (h * (1 - w) + np.minimum(h, bed) * w).astype(h.dtype)
        made.append((x, z, r))
    if made:
        log(f"Places: {len(made)} lake{'s' if len(made) != 1 else ''} dug in low ground away from the sea and from every place"
            + (f" ({want - len(made)} more would not fit)." if len(made) < want else "."))
    else:
        log("Places: no low, level ground far enough from the sea and from the places was found for a lake.")
    spec["_lakes"] = made
    return made
