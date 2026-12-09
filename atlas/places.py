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

LIB_DIR = os.path.join(_dirs.DATA_DIR, "Places")
CELL = 4.0            # metres between the points of a place's own ground
EDGE = 45.0           # metres over which a place's ground fades into the land around it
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
    r = p["radius"]
    n = int(math.ceil(2 * r / CELL)) + 1
    xs = (np.arange(n) - (n - 1) / 2.0) * CELL                  # east
    zs = ((n - 1) / 2.0 - np.arange(n)) * CELL                  # row 0 is the north edge
    gx, gz = np.meshgrid(xs, zs)
    known = np.array([o["g"] is not None for o in p["objects"]])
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
    # how far outside the build's own outline (a box round its objects, plus a little)
    dx = np.maximum(np.abs(lx) - (p["half"][0] + 8.0), 0.0)
    dz = np.maximum(np.abs(lz) - (p["half"][1] + 8.0), 0.0)
    t = np.clip(1.0 - np.hypot(dx, dz) / EDGE, 0.0, 1.0)
    w = t * t * (3 - 2 * t)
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


def propose(places, h, size_m, seed=1):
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
    taken, out = [], []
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
