"""The region plan: what each part of the land is for, worked out before anything is placed.

Real maps feel like a region that worked before the outbreak: farms on the flat lowlands, logging in the forested
hills, quarries and mines in the rocky high ground, the port in the sheltered bay, the city where the valleys meet,
the military on the high ground, a power station feeding the towns, a railway tying industry to the port. This
module reads the land Atlas just made and:

  1. maps zones: farmland, logging country, rock, sheltered coast, high ground, junctions;
  2. gives every requested place a job (a village becomes a farming, fishing or logging village; an industrial
     site becomes a sawmill, a mine, a factory...);
  3. adds the infrastructure a working region needs (power station, sawmills, quarries, farms, fuel stations, a
     rail depot, logging camps), marked "extra" so they are not counted against the places asked for;
  4. hands placement a cost map per job, so each place lands where its job makes sense;
  5. pushes forest towards the logging country and away from the farmland.

Only maps on land generator 2 with real places get a plan. Everything is numpy only."""
import math
import re
import numpy as np
from .noise import blur, slope_deg, distance_cells

# --------------------------------------------------------------- jobs of the learned places

# A place's jobs come from the game folders and names of the models it is made of.
JOB_SIGNS = {
    "sawmill": ((r"industrial\\sawmills", 3.0), (r"misc_timbers|woodpile|boardspack|woodreserve|lumber", 0.5)),
    "farm": ((r"industrial\\farms", 2.0), (r"barn|haybale|silo|misc_hutch|chickencoop|cowshed|farm_|tractor|stable", 1.0)),
    "mine": ((r"industrial\\mines", 3.0), (r"industrial\\cementworks", 2.0), (r"conveyor|crusher|quarry|gravel_pile", 2.0)),
    "power": ((r"industrial\\dieselpowerplant", 3.0), (r"power_station|transformerstation", 3.0), (r"smokestack", 0.5)),
    "fuel": ((r"specific\\fuelstation", 3.0), (r"industrial\\tanks", 1.0)),
    "rail": ((r"\\rail\\", 1.0), (r"station|depot|platform", 0.5)),
    "factory": ((r"industrial\\smokestacks", 2.0), (r"industrial\\houses|factory|workshop", 0.6), (r"industrial\\pipes", 0.5)),
    "harbour": ((r"industrial\\harbour|pier_|crane|container", 1.0),),
    "fishing": ((r"boat_small|fishy|pier_wooden|boathouse", 1.0),),
    "radio": ((r"specific\\radio|radiotower|tower_tc|antenna", 2.0),),
    "medical": ((r"residential\\medical|hospital", 2.0),),
    "logging": ((r"industrial\\sawmills", 2.0), (r"misc_timbers|woodpile|timber|logs?_", 1.0), (r"specific\\camps|tent", 0.5)),
}
_RX = {j: [(re.compile(rx), w) for rx, w in rules] for j, rules in JOB_SIGNS.items()}
JOB_MIN = 3.0          # score a place needs before it counts as doing that job


def place_jobs(place):
    """{job: score} for a learned place (cached on the place)."""
    if "_jobs" in place:
        return place["_jobs"]
    sc = {}
    for m in place.get("models") or []:
        for j, rules in _RX.items():
            for rx, w in rules:
                if rx.search(m):
                    sc[j] = sc.get(j, 0.0) + w
    place["_jobs"] = {j: s for j, s in sc.items() if s >= JOB_MIN}
    return place["_jobs"]


# which kinds of learned place can be copied for each job, best first, and the largest radius that suits it
JOB_KINDS = {
    "power": (("industrial", "port", "city", "town"), 260),
    "sawmill": (("industrial", "village", "town"), 230),
    "logging": (("camp", "industrial", "village"), 140),
    "mine": (("industrial", "village", "town"), 260),
    "fuel": (("industrial", "village", "town"), 120),
    "rail": (("industrial", "town", "village", "city"), 300),
    "farm": (("industrial", "village"), 170),
    "fishing": (("village", "port"), 200),
    "factory": (("industrial", "port"), 260),
    "harbour": (("port", "industrial"), 320),
}

# --------------------------------------------------------------- options

DEFAULTS = dict(lake_size="medium", plan=True, rail=True, power=True, water=True, lakes=2, streams=3, industry="normal", farms="normal",
                story="normal", trails=True)
AMOUNT = {"none": 0.0, "few": 0.5, "normal": 1.0, "many": 1.7}


def options(spec):
    r = dict(DEFAULTS)
    r.update({k: v for k, v in (spec.get("region") or {}).items() if k in DEFAULTS})
    return r


def active(spec):
    """True when this map gets a region plan (land generator 2, real places, not the wild island)."""
    from .nature import gen2
    return gen2(spec) and not spec.get("land_only") and options(spec)["plan"] is not False


# --------------------------------------------------------------- zones

ZONES = ("farm", "logging", "rock", "shelter", "high", "junction")
COSTS = {}       # job -> cost map (north-up, full grid) used by locations.place_locations; filled by plan()
WET = {"mask": None}    # land reserved for water (lakes, streams): no place is set on it


def zones(h, size_m):
    """0..1 maps of how well each spot suits each kind of use (north-up, same grid as h)."""
    n = h.shape[0]
    cell = size_m / n
    land = h > 0.8
    sl = blur(slope_deg(np.maximum(h, 0), cell), max(1, int(60 / cell)), 2)
    top = max(float(np.percentile(h[land], 99)) if land.any() else 1.0, 1.0)
    el = np.clip(h / top, 0, 1)
    to_sea = distance_cells(~land, max_d=int(np.clip(3000 / cell, 8, 400))).astype(np.float32) * cell
    sea_frac = blur((~land).astype(np.float32), max(2, int(700 / cell)), 2)
    prom = h - blur(h, max(2, int(600 / cell)), 2)
    mainland_depth = np.clip(to_sea / 2500.0, 0, 1)
    z = {}
    z["farm"] = np.clip(1 - sl / 7.0, 0, 1) * np.clip(1 - el / 0.45, 0, 1) * np.clip(to_sea / 250.0, 0, 1)
    z["logging"] = np.clip((sl - 4) / 10.0, 0, 1) * np.clip(1 - np.abs(el - 0.5) / 0.4, 0, 1) * np.clip(to_sea / 400.0, 0, 1)
    z["rock"] = np.clip((sl - 14) / 14.0, 0, 1) * 0.6 + np.clip((el - 0.55) / 0.35, 0, 1) * 0.4
    z["shelter"] = np.clip(1 - to_sea / 500.0, 0, 1) * np.clip(1 - np.abs(sea_frac - 0.45) / 0.3, 0, 1) * np.clip(1 - sl / 10.0, 0, 1)
    z["high"] = np.clip(prom / 30.0, 0, 1) * 0.6 + np.clip((el - 0.4) / 0.4, 0, 1) * 0.4
    z["junction"] = np.clip(1 - sl / 8.0, 0, 1) * np.clip(1 - el / 0.55, 0, 1) * (0.4 + 0.6 * mainland_depth)
    for k in z:
        v = blur(z[k].astype(np.float32), max(1, int(150 / cell)), 2)
        z[k] = np.where(land, v / max(float(v[land].max()) if land.any() else 1.0, 1e-6), 0).astype(np.float32)
    return z


# which zone mix each job wants (weights); the cost of a spot is 1 - the weighted suitability
JOB_ZONES = {
    "city": {"junction": 0.6, "shelter": 0.4},
    "town": {"junction": 0.8, "farm": 0.2},
    "farm": {"farm": 1.0},
    "fishing": {"shelter": 1.0},
    "logging": {"logging": 1.0},
    "sawmill": {"logging": 0.6, "junction": 0.4},
    "mine": {"rock": 1.0},
    "power": {"shelter": 0.5, "junction": 0.3, "rock": 0.2},
    "fuel": {"junction": 0.7, "farm": 0.3},
    "rail": {"junction": 0.7, "farm": 0.3},
    "factory": {"junction": 0.6, "shelter": 0.4},
    "harbour": {"shelter": 1.0},
    "military": {"high": 0.8, "rock": 0.2},
    "radio": {"high": 1.0},
    "castle": {"high": 1.0},
    "camp": {"logging": 0.7, "high": 0.3},
}


def _cost(z, job):
    mix = JOB_ZONES.get(job)
    if not mix:
        return None
    s = sum(z[k] * w for k, w in mix.items()) / sum(mix.values())
    return (1.0 - np.clip(s, 0, 1)).astype(np.float32)


# --------------------------------------------------------------- the plan

VILLAGE_FLAVOURS = ("farm", "fishing", "logging", "farm", "mine")
INDUSTRY_FLAVOURS = ("factory", "harbour", "fuel", "factory", "mine", "sawmill")


def plan(h, spec, log=print):
    """Works out the region plan for this land and changes spec["locations"] in place: every place gets a job,
    and the infrastructure the region needs is added. Returns the plan (also kept in spec["_region"])."""
    COSTS.clear()
    WET["mask"] = None
    if not active(spec):
        return None
    opt = options(spec)
    n = h.shape[0]
    size_m = spec["size_m"]
    cell = size_m / n
    z = zones(h, size_m)
    land = h > 0.8
    land_km2 = float(land.sum()) * cell * cell / 1e6
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 909)
    share = {k: float((z[k] > 0.45).sum()) * cell * cell / 1e6 for k in ZONES}
    locs = spec.setdefault("locations", [])
    for l in list(locs):
        if l.get("extra"):
            locs.remove(l)          # a fresh plan every build
    # 1. jobs for the places asked for
    have_sea = (~land).any() and (z["shelter"] > 0.4).any()
    vi = ii = 0
    for l in locs:
        t = str(l.get("type", ""))
        if l.get("job") and not l.get("_auto_job"):
            continue
        job = None
        if t == "village":
            for _ in range(len(VILLAGE_FLAVOURS)):
                cand = VILLAGE_FLAVOURS[vi % len(VILLAGE_FLAVOURS)]
                vi += 1
                if cand == "fishing" and not have_sea:
                    continue
                if cand == "logging" and share["logging"] < 1.0:
                    continue
                if cand == "mine" and share["rock"] < 0.5:
                    continue
                job = cand
                break
        elif t == "industrial":
            for _ in range(len(INDUSTRY_FLAVOURS)):
                cand = INDUSTRY_FLAVOURS[ii % len(INDUSTRY_FLAVOURS)]
                ii += 1
                if cand == "harbour" and not have_sea:
                    continue
                job = cand
                break
        elif t == "port":
            job = "harbour"
        elif t in ("military_base", "military_fob"):
            job = "military"
        elif t in ("city", "town", "castle", "camp"):
            job = t
        if job:
            l["job"] = job
            l["_auto_job"] = True
    # 2. the infrastructure a working region needs
    amt = AMOUNT.get(str(opt["industry"]), 1.0)
    famt = AMOUNT.get(str(opt["farms"]), 1.0)
    big = size_m >= 15000
    extras = []

    def add(t, job, name, hint=""):
        extras.append(dict(type=t, job=job, name=name, extra=True, size="M", hint=hint, _auto_job=False))

    if amt > 0:
        if opt["power"]:
            for k in range(2 if big else 1):
                add("industrial", "power", "Power station" + (f" {k + 1}" if big else ""))
        for k in range(max(1, int(round((share["logging"] / 18.0) * amt)))) if share["logging"] > 1.5 else []:
            add("industrial", "sawmill", f"Sawmill {k + 1}")
        for k in range(max(1, int(round((share["rock"] / 15.0) * amt)))) if share["rock"] > 0.8 else []:
            add("industrial", "mine", f"Quarry {k + 1}")
        for k in range(int(np.clip(round(land_km2 / 35.0 * amt), 1, 6))):
            add("fuel", "fuel", f"Fuel station {k + 1}")
        if opt["rail"]:
            add("industrial", "rail", "Rail depot")
        for k in range(int(np.clip(round(share["logging"] / 12.0 * amt), 0, 4))):
            add("camp", "logging", f"Logging camp {k + 1}")
    if famt > 0 and share["farm"] > 0.6:
        for k in range(int(np.clip(round(share["farm"] / 4.0 * famt), 1, 14))):
            add("farm", "farm", f"Farm {k + 1}")
    locs.extend(extras)
    # 3. a cost map for every job that placement uses
    for job in set(JOB_ZONES):
        c = _cost(z, job)
        if c is not None:
            COSTS[job] = c
    # 4. forest leans into the logging country and off the farmland
    fb = (z["logging"] * 0.9 + z["rock"] * 0.3 - z["farm"] * 1.1 - z["junction"] * 0.35)
    k = max(1, n // 256)
    out = dict(zones={kk: v[::k, ::k].copy() for kk, v in z.items()}, forest_bias=fb[::k, ::k].astype(np.float32),
               share=share, extras=len(extras), jobs={l.get("name"): l.get("job") for l in locs if l.get("job")})
    spec["_region"] = out
    words = {}
    for e in extras:
        words[e["job"]] = words.get(e["job"], 0) + 1
    names = dict(power="power station", sawmill="sawmill", mine="quarry", fuel="fuel station", rail="rail depot",
                 logging="logging camp", farm="farm")
    log("Region plan: farmland %.0f km2, logging country %.0f km2, rocky ground %.0f km2, sheltered coast %.0f km2. "
        % (share["farm"], share["logging"], share["rock"], share["shelter"]) +
        ("Added " + ", ".join(f"{v} {names.get(k, k)}{'s' if v > 1 else ''}" for k, v in words.items()) + "." if words else ""))
    return out


def cost_for(loc):
    """Placement cost map for a location's job (None when it has none)."""
    job = loc.get("job")
    if not job and loc.get("type") in ("military_base", "military_fob"):
        job = "military"
    return COSTS.get(job or loc.get("type"))


def forest_bias(spec, n):
    """The plan's forest push, resized to n x n (None without a plan)."""
    r = spec.get("_region")
    if not r or r.get("forest_bias") is None:
        return None
    from PIL import Image
    fb = np.asarray(r["forest_bias"], np.float32)
    return np.asarray(Image.fromarray(fb, mode="F").resize((n, n), Image.BILINEAR), np.float32)


def pick_place(places, loc, used, have=None, quality=None):
    """Index of the learned place to copy for a location with a job: one that does that job, of a suitable
    kind and size, not used yet. None when there is none (the location then copies by its type as before)."""
    job = loc.get("job")
    if job not in JOB_KINDS:
        return None
    kinds, rmax = JOB_KINDS[job]
    pool = [i for i, p in enumerate(places) if i not in used and p["kind"] in kinds and job in place_jobs(p)
            and float(p.get("radius") or 0) <= rmax]
    if not pool:
        return None
    if quality is not None:
        good = [i for i in pool if quality(places[i])]
        pool = good or pool
    # the place that does the job most clearly, ties broken by kind order, a little at random
    import zlib
    rng = np.random.default_rng(zlib.crc32(f"{loc.get('name')}|{len(used)}".encode()))
    pool.sort(key=lambda i: (-place_jobs(places[i])[job] * (1.0 + 0.3 * rng.random()), kinds.index(places[i]["kind"])))
    return pool[0]
