"""Location placement. Every requested location is placed, or the build stops and says which one failed."""
import math
import numpy as np
from .noise import box_blur, slope_deg, distance_cells
from .terrain import flatten_disc, flatten_strip

# type -> rules. radius by size (S, M, L) in metres.
TYPES = {
    "city":          dict(label="City",          radius=(230, 330, 450), prefer="low",  map_type="City",    priority=2),
    "town":          dict(label="Town",          radius=(140, 190, 250), prefer="low",  map_type="City",    priority=3),
    "village":       dict(label="Village",       radius=(80, 110, 150),  prefer="low",  map_type="Village", priority=5),
    "airfield":      dict(label="Airfield",      radius=(430, 580, 730), prefer="flat", map_type="Local",   priority=1,
                          strip=((700, 110), (1000, 140), (1300, 160))),
    "military_fob":  dict(label="Military FOB",  radius=(70, 100, 140),  prefer="high", map_type="Local",   priority=6, away=450),
    "military_base": dict(label="Military base", radius=(160, 220, 300), prefer="any",  map_type="Local",   priority=4, away=350),
    "port":          dict(label="Port",          radius=(120, 170, 230), prefer="coast", map_type="Local",  priority=2),
    "industrial":    dict(label="Industrial",    radius=(120, 170, 230), prefer="low",  map_type="Local",   priority=5),
    "castle":        dict(label="Castle",        radius=(50, 70, 90),    prefer="high", map_type="Local",   priority=7, away=250),
    "camp":          dict(label="Camp",          radius=(40, 55, 75),    prefer="any",  map_type="Local",   priority=8),
    "poi":           dict(label="Point of interest", radius=(50, 80, 120), prefer="any", map_type="Local",  priority=8),
    # added by the region plan (region.py)
    "farm":          dict(label="Farm",          radius=(60, 90, 130),   prefer="flat", map_type="Local",   priority=6),
    "fuel":          dict(label="Fuel station",  radius=(30, 45, 60),    prefer="low",  map_type="Local",   priority=7),
}
SIZES = {"S": 0, "M": 1, "L": 2}
SETTLEMENTS = ("city", "town", "village")


class PlacementError(Exception):
    pass


def normalise(loc, i):
    t = str(loc.get("type", "poi")).lower().strip().replace(" ", "_")
    if t not in TYPES:
        t = {"fob": "military_fob", "military": "military_base", "airport": "airfield", "airstrip": "airfield",
             "harbor": "port", "harbour": "port", "docks": "port", "factory": "industrial"}.get(t, "poi")
    size = str(loc.get("size", "M")).upper()[:1]
    if size not in SIZES:
        size = "M"
    return dict(id=loc.get("id") or f"loc{i + 1:02d}", type=t, size=size,
                name=str(loc.get("name") or f"{TYPES[t]['label']} {i + 1}")[:40],
                hint=str(loc.get("hint", "") or "").lower(),
                notes=str(loc.get("notes", "") or "")[:400],
                **({"place": loc["place"]} if loc.get("place") else {}),
                **({"job": str(loc["job"])} if loc.get("job") else {}),
                **({"extra": True} if loc.get("extra") else {}),
                **({"radius_m": float(loc["radius_m"])} if _num(loc.get("radius_m")) else {}),
                **({"pin": [float(loc["pin"][0]), float(loc["pin"][1])]} if isinstance(loc.get("pin"), (list, tuple)) and len(loc["pin"]) == 2 else {}))


def _num(v):
    try:
        return float(v) >= 20
    except (TypeError, ValueError):
        return False


def _hint_penalty(hint, u, v, coast_m, elev_n):
    """u,v in -1..1 (east, north positive). Lower is better."""
    p = np.zeros_like(u)
    words = hint.replace(",", " ").replace("-", " ").split()
    for w in words:
        if w in ("north", "n"): p += (1 - v) * 0.9
        elif w in ("south", "s"): p += (1 + v) * 0.9
        elif w in ("east", "e"): p += (1 - u) * 0.9
        elif w in ("west", "w"): p += (1 + u) * 0.9
        elif w in ("northeast", "ne"): p += (2 - u - v) * 0.6
        elif w in ("northwest", "nw"): p += (2 + u - v) * 0.6
        elif w in ("southeast", "se"): p += (2 - u + v) * 0.6
        elif w in ("southwest", "sw"): p += (2 + u + v) * 0.6
        elif w in ("center", "centre", "central", "middle"): p += np.sqrt(u * u + v * v) * 1.6
        elif w in ("coast", "coastal", "shore", "beach", "seaside"): p += np.clip(coast_m / 400.0, 0, 3)
        elif w in ("inland", "interior"): p += np.clip(1.5 - coast_m / 600.0, 0, 1.5)
        elif w in ("mountain", "mountains", "highland", "highlands", "peak"): p += (1 - elev_n) * 2.0
        elif w in ("hill", "hills", "hilltop", "ridge"): p += np.abs(elev_n - 0.55) * 2.0
        elif w in ("valley", "lowland", "lowlands", "plain", "plains"): p += elev_n * 2.0
    return p


def mainland_mask(h):
    """True on the largest connected landmass (worked out on a coarse grid)."""
    n = h.shape[0]
    k = max(1, n // 256)
    land = h[::k, ::k] > 0.8
    best, remaining = None, land.copy()
    for _ in range(6):  # look at up to 6 landmasses, keep the biggest
        if not remaining.any():
            break
        idx = np.argwhere(remaining)
        seed = idx[len(idx) // 2]
        cur = np.zeros_like(land); cur[seed[0], seed[1]] = True
        while True:
            nxt = cur.copy()
            nxt[1:, :] |= cur[:-1, :]; nxt[:-1, :] |= cur[1:, :]
            nxt[:, 1:] |= cur[:, :-1]; nxt[:, :-1] |= cur[:, 1:]
            nxt &= land
            if (nxt == cur).all():
                break
            cur = nxt
        if best is None or cur.sum() > best.sum():
            best = cur
        remaining &= ~cur
        if best.sum() > remaining.sum():
            break
    if best is None:
        return np.ones_like(h, dtype=bool)
    return np.repeat(np.repeat(best, k, axis=0), k, axis=1)[:n, :n]


def place_locations(h, spec, log=print):
    """Places every location, flattens ground for it, and returns the list with positions filled in."""
    n = h.shape[0]
    size_m = spec["size_m"]
    cell = size_m / n
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 101)
    locs = [normalise(l, i) for i, l in enumerate(spec.get("locations", []))]
    seen = set()
    for l in locs:  # unique ids
        base, k = l["id"], 2
        while l["id"] in seen:
            l["id"] = f"{base}_{k}"; k += 1
        seen.add(l["id"])

    order = sorted(range(len(locs)), key=lambda i: (TYPES[locs[i]["type"]]["priority"], -SIZES[locs[i]["size"]], i))
    placed = []
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / (n - 1) * 2 - 1
    v = -(yy / (n - 1) * 2 - 1)
    margin_cells = max(3, int(120 / cell))
    mainland = mainland_mask(h)

    # worked out once: flattening a site only changes the land right under it, so these stay good for every site
    land = h > 0.8
    slope = slope_deg(h, cell)
    coast_m = distance_cells(~land, 64).astype(np.float32) * cell
    hmax = max(float(h.max()), 1.0)
    elev_n = np.clip(h / hmax, 0, 1)
    by_rc = {}
    # How deep inland each spot is, as a share of the mainland (0 = on the shore, 1 = the very middle). Sites that
    # were not asked to be anywhere in particular are each given a different depth to aim for, so they end up
    # spread over the whole island instead of all settling on the easy flat ground by the sea.
    inland_d = distance_cells(~mainland, max(64, n // 2)).astype(np.float32)
    vals = np.sort(inland_d[mainland][::7]) if mainland.any() else np.zeros(1, np.float32)
    depth = (np.searchsorted(vals, inland_d) / max(len(vals), 1)).astype(np.float32)
    PLACE_WORDS = ("coast", "coastal", "shore", "beach", "seaside", "inland", "interior", "center", "centre",
                   "central", "middle", "island", "offshore", "islet")

    def free(l):
        return (TYPES[l["type"]]["prefer"] != "coast" and not l.get("pin")
                and not any(w in l["hint"].replace(",", " ").split() for w in PLACE_WORDS))
    free_ids = [i for i in order if free(locs[i])]
    aims = {}
    for fam in (True, False):  # settlements and everything else are each spread on their own
        ids = [i for i in free_ids if (locs[i]["type"] in SETTLEMENTS) == fam]
        qs = (np.arange(len(ids)) + 0.5) / max(len(ids), 1) * 0.9 + 0.06
        rng.shuffle(qs)
        aims.update(zip(ids, qs))
    crowd = {True: np.zeros((n, n), np.float32), False: np.zeros((n, n), np.float32)}

    for idx in order:
        l = locs[idx]
        rule = TYPES[l["type"]]
        radius = rule["radius"][SIZES[l["size"]]]
        if l.get("radius_m") and l["type"] != "airfield":
            radius = float(np.clip(l["radius_m"], 30, 900))  # a size the user typed, or a copied place's real size
        rc = max(1, int(round(radius / cell)))
        if rc not in by_rc:
            by_rc[rc] = (box_blur((~land).astype(np.float32), rc), box_blur(slope, rc), box_blur(h, rc))
        water_frac, mean_slope, local_mean = by_rc[rc]

        pen = mean_slope / 12.0 + _hint_penalty(l["hint"], u, v, coast_m, elev_n)
        from . import region as _region
        rc_cost = _region.cost_for(l)
        if rc_cost is not None and rc_cost.shape == pen.shape and not l["hint"].strip():
            pen = pen + 2.2 * box_blur(rc_cost, max(1, rc // 2))      # the region plan: where this job makes sense
        pref = rule["prefer"]
        spread = idx in aims
        if pref == "low":
            pen += elev_n * (0.2 if spread else 0.9)
        elif pref == "flat":
            pen += mean_slope / 5.0 + elev_n * (0.2 if spread else 0.8)
        elif pref == "high":
            pen += np.clip(0.6 - (h - local_mean) / 25.0, 0, 1.2) + np.abs(elev_n - 0.45) * 1.2 + np.clip(1 - coast_m / 400.0, 0, 1) * 0.8
        elif pref == "coast":
            pen += np.abs(water_frac - 0.3) * 4.0
        if spread:
            pen += np.abs(depth - aims[idx]) * 3.0
        # spread things out: being close to an already placed location of the same family costs
        fam = l["type"] in SETTLEMENTS
        pen += 1.6 * crowd[fam] + 0.5 * crowd[not fam]
        pen += rng.random((n, n)).astype(np.float32) * 0.25

        ok = land.copy()
        ok[:margin_cells + rc, :] = False; ok[-(margin_cells + rc):, :] = False
        ok[:, :margin_cells + rc] = False; ok[:, -(margin_cells + rc):] = False
        if pref == "coast":
            ok &= (water_frac > 0.08) & (water_frac < 0.6)
        else:
            ok &= water_frac < 0.06
        if _region.WET["mask"] is not None and _region.WET["mask"].shape == ok.shape:
            ok &= box_blur(_region.WET["mask"].astype(np.float32), rc) < 0.02      # lakes and streams stay clear

        offshore_ok = any(w in l["hint"] for w in ("island", "offshore", "islet"))
        chosen = None
        if l.get("pin"):  # the user clicked exactly where this site goes: no searching, no second-guessing
            px_, pz_ = l["pin"]
            chosen = (int(np.clip(round(px_ / cell), 2, n - 3)), int(np.clip(round((n - 1) - pz_ / cell), 2, n - 3)), 0)
        if chosen is None:
            for relax in (1.0, 0.75, 0.5, 0.3):
                okr = ok.copy()
                if not offshore_ok and relax > 0.4:
                    okr &= mainland
                for p in placed:
                    gap = 250.0 if (l["type"] in SETTLEMENTS and p["type"] in SETTLEMENTS) else 120.0
                    gap = max(gap, rule.get("away", 0) if p["type"] in SETTLEMENTS else 0,
                              TYPES[p["type"]].get("away", 0) if l["type"] in SETTLEMENTS else 0)
                    need = (radius + p["radius"] + gap) * relax / cell
                    px, py = p["_gx"], p["_gy"]
                    x0, x1 = int(max(0, px - need)), int(min(n, px + need + 1))
                    y0, y1 = int(max(0, py - need)), int(min(n, py + need + 1))
                    sub = (xx[y0:y1, x0:x1] - px) ** 2 + (yy[y0:y1, x0:x1] - py) ** 2 < need * need
                    okr[y0:y1, x0:x1] &= ~sub
                if okr.any():
                    score = np.where(okr, pen, np.inf)
                    gy, gx = np.unravel_index(int(np.argmin(score)), score.shape)
                    chosen = (int(gx), int(gy), relax)
                    break
        if chosen is None:
            raise PlacementError(
                f"Could not place '{l['name']}' ({rule['label']}, size {l['size']}). There is no free land left that "
                f"fits it. Make the map bigger, raise the land percentage, shrink some locations, or remove one.")
        gx, gy, relax = chosen
        angle = 0.0
        if l["type"] == "airfield" and not l.get("place"):      # a copied airfield brings its own runway and ground
            length, width = rule["strip"][SIZES[l["size"]]]
            best = None
            for a in range(0, 180, 15):
                ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
                ts = np.linspace(-length / 2, length / 2, 25) / cell
                sx = np.clip(np.round(gx + ts * ca).astype(int), 0, n - 1)
                sy = np.clip(np.round(gy - ts * sa).astype(int), 0, n - 1)
                prof = h[sy, sx]
                cost = float(prof.std()) + (1000.0 if (prof < 1.0).any() else 0.0)
                if best is None or cost < best[0]:
                    best = (cost, a)
            angle = float(best[1])
            pad = flatten_strip(h, cell, gx, gy, length + 160, width + 180, angle)
            l["strip"] = dict(length=length, width=width)
        else:
            if l.get("place"):
                pad = float(h[int(gy), int(gx)])  # copied place: the land is reshaped to its own ground later
            else:
                pad = flatten_disc(h, cell, gx, gy, radius, min_h=3.0 if pref == "coast" else 4.0, loc=l)
        l.update(radius=radius, angle=angle, height=round(float(pad), 2),
                 x=round(gx * cell, 1), z=round((n - 1 - gy) * cell, 1), _gx=gx, _gy=gy,
                 squeezed=relax < 1.0)
        placed.append(l)
        crowd[fam] += np.exp(-np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2) * cell / (0.16 * size_m))
        log(f"Placed {rule['label']} '{l['name']}' at {l['x']:.0f}, {l['z']:.0f}"
            + (" (tight fit, spacing reduced)" if relax < 1.0 else ""))

    out = [locs[i] for i in range(len(locs))]
    return out


def count_by_type(locs):
    """How many of each kind of place was asked for or placed. The region plan's own additions (marked extra)
    are not counted: they are not part of what was asked for."""
    c = {}
    for l in locs:
        if l.get("extra"):
            continue
        c[l["type"]] = c.get(l["type"], 0) + 1
    return c
