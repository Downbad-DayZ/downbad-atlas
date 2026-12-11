"""Wipe maps: Atlas draws a few different maps for a server's next wipe, checks every one of them, and hands back a
card for each so players can vote. The winning card holds everything needed to build that exact map again.

A map here is a seed plus a profile. The profile says how big the map is, which kinds of land it may have and how
many of each kind of place it gets. The seed picks the rest: the shape of the land, where the mountains go, which
real places are copied, how they are turned and where they are set down. The same seed and profile always give the
same map, so a card that wins the vote is built exactly as it was shown.

Every candidate is checked before it is shown. A candidate that fails is not shown at all: the places that failed
are swapped for others, and if it still fails, the seed is thrown away and a new one drawn.

Command line (from the Atlas folder):
    python -m atlas.wipe candidates weekly 3          three checked candidates for the weekly server
    python -m atlas.wipe build <candidate folder>     builds the winner (needs DayZ Tools, as a normal build does)
"""
import json
import os
import re
import sys
import time

import numpy as np

from . import appdirs as _dirs

# What each server's map looks like. Every value can be changed in wipe_profiles.json in the Atlas data folder.
PROFILES = {
    "weekly": dict(
        label="Weekly wipe", size_m=10240,
        styles=["island", "coastal", "peninsula", "bay", "twin"],
        mountains=["rolling", "spine", "edge", "massif", "scattered", "lowland"],
        coasts=["smooth", "normal", "rugged"],
        biomes=["temperate", "northern"],
        land=(45, 60), height=(220, 420), rugged=(3, 6), forest=(35, 55), lakes=(0, 2), river=0.35,
        places=dict(city=1, town=3, village=6, military_base=2, military_fob=3, airfield=1, industrial=2, port=1, camp=1),
    ),
    "biweekly": dict(
        label="Bi-weekly wipe", size_m=15360,
        styles=["island", "coastal", "peninsula", "bay", "twin", "archipelago"],
        mountains=["rolling", "spine", "edge", "massif", "scattered", "plateau", "lowland"],
        coasts=["smooth", "normal", "rugged", "fjords"],
        biomes=["temperate", "northern"],
        land=(45, 60), height=(260, 480), rugged=(3, 7), forest=(35, 55), lakes=(1, 3), river=0.5,
        places=dict(city=2, town=5, village=9, military_base=3, military_fob=4, airfield=1, industrial=3, port=2, castle=1, camp=3),
    ),
    "monthly": dict(
        label="Monthly wipe", size_m=15360,
        styles=["island", "coastal", "peninsula", "bay", "twin", "archipelago", "inland"],
        mountains=["rolling", "spine", "edge", "massif", "scattered", "plateau"],
        coasts=["smooth", "normal", "rugged", "fjords"],
        biomes=["temperate", "northern"],
        land=(50, 62), height=(300, 520), rugged=(4, 7), forest=(35, 55), lakes=(1, 3), river=0.6,
        places=dict(city=3, town=6, village=12, military_base=4, military_fob=5, airfield=2, industrial=4, port=2, castle=1, camp=4),
    ),
}

NAMES = ("Almarus", "Belovar", "Brodny", "Arkovo", "Bystrin", "Avinsk", "Bolhrad", "Atrava", "Borovets", "Alzany",
         "Brenka", "Arnovo", "Byelsk", "Akhtyr", "Balvany", "Avdora")

# what a candidate has to meet to be shown
GATE = dict(
    ground_off=0.01,        # share of copied pieces whose ground is off by more than 0.3 m, after fitting
    copied=0.75,            # share of each place's pieces that could be copied (the rest are missing models)
    road_high=0.004,        # share of Atlas road pieces standing more than 2 m off the ground
    road_grade=0.24,        # steepest stretch of road allowed (99th percentile of all stretches)
)


def profiles():
    """The built-in profiles, with any changes from wipe_profiles.json laid over them."""
    out = json.loads(json.dumps(PROFILES))
    path = os.path.join(_dirs.DATA_DIR, "wipe_profiles.json")
    try:
        with open(path, encoding="utf-8") as f:
            mine = json.load(f)
        for k, v in mine.items():
            if isinstance(v, dict):
                out.setdefault(k, {}).update(v)
    except (OSError, ValueError):
        pass
    return out


def save_profiles(data):
    path = os.path.join(_dirs.DATA_DIR, "wipe_profiles.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def _pick(rng, lo_hi):
    lo, hi = lo_hi
    return int(rng.integers(int(lo), int(hi) + 1))


def make_spec(profile, seed, skip=()):
    """The full map description for one seed: land settings and the real places to copy, each drawn from the
    profile. skip lists places (map, x, z) that must not be drawn (ones that failed the check last time)."""
    from . import pipeline, places as _places
    rng = np.random.default_rng(int(seed))
    real = pipeline.real_places()
    have = pipeline.copyable()
    terrain = dict(
        style=str(rng.choice(profile["styles"])),
        mountains=str(rng.choice(profile["mountains"])),
        coast=str(rng.choice(profile["coasts"])),
        biome=str(rng.choice(profile["biomes"])),
        beaches=str(rng.choice(["narrow", "normal", "normal", "wide"])),
        land_percent=_pick(rng, profile["land"]),
        max_height_m=_pick(rng, profile["height"]),
        ruggedness=_pick(rng, profile["rugged"]),
        forest_percent=_pick(rng, profile["forest"]),
        river=bool(rng.random() < float(profile.get("river", 0.0))),
        gen=2,
    )
    if terrain["biome"] == "mixed":
        # several biomes: two or three of the profile's other biomes, cold side drawn at random
        pool = [b for b in profile["biomes"] if b not in ("mixed", "mods")] or ["temperate", "northern", "snow"]
        if len(pool) < 2:
            pool = sorted(set(pool) | {"northern", "snow"})
        k = int(rng.integers(2, min(3, len(pool)) + 1))
        terrain["biomes"] = [str(b) for b in rng.choice(pool, size=k, replace=False)]
        terrain["biome"] = terrain["biomes"][0]
        terrain["cold_side"] = str(rng.choice(["north", "north", "south", "east", "west"]))
    if terrain["style"] == "inland":
        terrain["land_percent"] = 100
    counts = {k: int(v) for k, v in profile["places"].items() if int(v) > 0}
    if terrain["style"] == "inland":
        counts.pop("port", None)       # no sea, no harbour
    picks, short = _places.draw(real, counts, seed=int(seed) + 7, skip=skip, have=have, max_grade=1)
    seen = {}
    locs = []
    for p in picks:
        seen[p["kind"]] = seen.get(p["kind"], 0) + 1
        locs.append(dict(type=p["kind"], name=f"{p['kind'].replace('_', ' ')} {seen[p['kind']]}",
                         place=dict(map=p["map"], x=p["x"], z=p["z"], turn=round(float(rng.uniform(0, 360)), 1), keep=True),
                         hint="coast" if p.get("coastal") else ""))
    name = NAMES[int(seed) % len(NAMES)]
    spec = dict(name=name, size_m=int(profile["size_m"]), seed=int(seed), land_only=False, copy_real=True,
                locations=locs, builds=[], lakes_n=_pick(rng, profile["lakes"]), fine_land=True,
                leave_out=["rail", "lights", "power", "rocks", "trees"], terrain=terrain,
                region=dict(profile.get("region") or {}))
    return spec, short


def _place_notes(lines):
    """Per place, from the transplant lines in the log: objects copied and how many were left out for missing models."""
    out = {}
    for ln in lines:
        m = re.match(r"\s+(.+?): copied from \S+ with its own ground \((\d+) buildings, (\d+) objects", ln)
        if not m:
            continue
        made = int(m.group(3))
        miss = re.search(r"(\d+) left out because their models", ln)
        hang = re.search(r"(\d+) left out because what they stood on", ln)
        wet = re.search(r"(\d+) left out because they fell in water", ln)
        lost = sum(int(x.group(1)) for x in (miss, hang, wet) if x)
        out[m.group(1)] = dict(made=made, lost=lost, share=made / max(made + lost, 1))
    return out


def check(spec, log=lambda s: None):
    """Makes the map in memory (land, places, roads; no forests) and checks it. Returns (report, world) where
    report["ok"] says whether it passes and report["failed"] lists the places that let it down."""
    from . import pipeline, populate, assets
    s = pipeline.clean_spec(spec)
    L = []
    t0 = time.time()
    h, locs, rds = pipeline.make_world(s, L.append)
    real = pipeline.real_places()
    lib = assets.load(_dirs.DATA_DIR)
    lib["_places"] = real
    keep = (populate.plant_forests, populate.scatter_rocks, populate.beach_debris)
    populate.plant_forests = populate.scatter_rocks = populate.beach_debris = lambda *a, **k: None
    try:
        objs = populate.populate(h, s, locs, rds, np.zeros(h.shape, bool), "wipecheck", lib, L.append)
    finally:
        populate.plant_forests, populate.scatter_rocks, populate.beach_debris = keep
    rep = dict(seconds=round(time.time() - t0, 1), problems=[], failed=[], places=[])
    want = len(spec["locations"])
    got = [l for l in locs if l.get("place")]
    if len(got) < want:
        rep["problems"].append(f"only {len(got)} of {want} places could be set down")
    fit = next((ln for ln in L if ln.startswith("Ground fitted")), "")
    m = re.search(r"now ([\d.]+)%", fit)
    off = float(m.group(1)) / 100 if m else 0.0
    rep["ground_off"] = off
    if off > GATE["ground_off"]:
        rep["problems"].append(f"ground under {100 * off:.1f}% of copied pieces is not right")
    notes = _place_notes(L)
    by_name = {l["name"]: l for l in locs}
    for nm, d in notes.items():
        l = by_name.get(nm)
        pl = (l or {}).get("place") or {}
        rep["places"].append(dict(name=nm, map=pl.get("map"), share=round(d["share"], 2), made=d["made"]))
        if d["share"] < GATE["copied"]:
            rep["failed"].append((pl.get("map"), pl.get("x"), pl.get("z")))
            rep["problems"].append(f"{nm}: only {100 * d['share']:.0f}% of it could be copied")
    # roads: every place reached, pieces on the ground, no stretch too steep
    # a place is reached when a road comes to its edge (it may branch off a road that runs on past it)
    pts = np.concatenate([np.asarray(r["points"], float) for r in rds if len(r["points"])]) if rds else np.zeros((0, 2))
    lonely = []
    for l in locs:
        if not l.get("place"):
            continue
        ends = [(l["x"], l["z"])] + [tuple(e) for e in (l.get("exits") or [])]
        near = min((float(np.min(np.hypot(pts[:, 0] - ex, pts[:, 1] - ez))) for ex, ez in ends), default=1e9) if len(pts) else 1e9
        if near > float(l.get("radius") or 150.0) + 80.0:
            lonely.append(l["name"])
    if lonely:
        rep["problems"].append("no road reaches " + ", ".join(lonely[:5]))
    M = np.array(objs.mats) if objs.mats else np.zeros((0, 12))
    tags = np.array(objs.tags)
    if len(M):
        r = tags == "road"
        if r.any():
            ab = M[r, 10] - objs.ground_true(M[r, 9], M[r, 11])
            high = float((ab > 2.0).mean())
            rep["road_high"] = round(high, 4)
            if high > GATE["road_high"]:
                rep["problems"].append(f"{100 * high:.1f}% of road pieces stand more than 2 m off the ground")
    G = []
    for rd in rds:
        P = np.asarray(rd["points"], float)
        if len(P) >= 2:
            d = np.hypot(*np.diff(P, axis=0).T)
            z = objs.ground(P[:, 0], P[:, 1])
            G += list(np.abs(np.diff(z)) / np.maximum(d, 1.0))
    if G:
        g99 = float(np.percentile(G, 99))
        rep["road_grade"] = round(g99, 3)
        if g99 > GATE["road_grade"]:
            rep["problems"].append(f"the steepest roads climb {100 * g99:.0f}%")
    rep["ok"] = not rep["problems"]
    rep["log"] = [ln for ln in L if not ln.startswith("Placed")][:60]
    return rep, (h, s, locs, rds, objs)


def card(world, rep, profile, out_path, px=1100):
    """The picture players vote on: the map, its name, and a line on what kind of land and places it has."""
    from . import surface
    from PIL import Image, ImageDraw, ImageFont
    h, s, locs, rds, _ = world
    im = surface.preview_image(h, s, locs, rds, px)
    t = s["terrain"]
    W = im.width
    out = Image.new("RGB", (W, W + 150), (20, 22, 26))
    out.paste(im, (0, 150))
    d = ImageDraw.Draw(out)
    try:
        big = ImageFont.load_default(size=44)
        small = ImageFont.load_default(size=22)
    except Exception:
        big = small = ImageFont.load_default()
    d.text((24, 16), s["name"], fill=(240, 240, 240), font=big)
    km = s["size_m"] / 1000
    land = {"island": "Island", "coastal": "Coastline", "inland": "Inland, no sea", "archipelago": "Archipelago",
            "peninsula": "Peninsula", "twin": "Twin islands", "bay": "Island with a great bay"}[t["style"]]
    hills = {"rolling": "rolling hills", "spine": "a mountain spine", "edge": "a mountain range on one side",
             "massif": "a central massif", "scattered": "scattered peaks", "plateau": "a high plateau",
             "lowland": "low country"}[t["mountains"]]
    line1 = f"{land}, {km:.1f} km, {hills}, {t['coast']} coast" + (", lakes and a river" if t.get("river") else "")
    from .nature import biome_list
    bl = biome_list(dict(terrain=t))
    if bl != ["temperate"]:
        line1 += ", " + " + ".join(b.replace("temperate", "temperate woods").replace("northern", "northern forest") for b in bl)
    kinds = {}
    for l in locs:
        if l.get("place"):
            kinds[l["type"]] = kinds.get(l["type"], 0) + 1
    order = ("city", "town", "village", "airfield", "military_base", "military_fob", "port", "industrial", "castle", "camp")
    words = dict(city=("city", "cities"), town=("town", "towns"), village=("village", "villages"), airfield=("airfield", "airfields"),
                 military_base=("military base", "military bases"), military_fob=("military outpost", "military outposts"),
                 port=("port", "ports"), industrial=("industrial site", "industrial sites"), castle=("castle", "castles"), camp=("camp", "camps"))
    line2 = ", ".join(f"{kinds[k]} {words[k][kinds[k] > 1]}" for k in order if k in kinds)
    d.text((24, 74), line1, fill=(200, 205, 210), font=small)
    d.text((24, 106), line2, fill=(160, 170, 180), font=small)
    out.save(out_path)
    return line1, line2


def candidates(profile_name, n=3, start_seed=None, out_dir=None, log=print, tries=8, job=None):
    """Draws, checks and writes n candidates for a profile. Each goes in its own folder with card.png, spec.json
    (everything needed to build it) and report.json. Returns the folders."""
    profs = profiles()
    if profile_name not in profs:
        raise ValueError(f"No wipe profile called {profile_name}. There are: {', '.join(profs)}")
    profile = profs[profile_name]
    out_dir = out_dir or os.path.join(_root(), profile_name, time.strftime("%Y-%m-%d_%H%M"))
    os.makedirs(out_dir, exist_ok=True)
    seed = int(start_seed if start_seed is not None else int(time.time()) % 100000)
    made = []
    attempts = 0
    while len(made) < n and attempts < n * tries:
        attempts += 1
        if job is not None:
            job.progress = min(0.98, (len(made) + 0.5) / n)
        skip = []
        for redo in range(3):
            spec, short = make_spec(profile, seed, skip=skip)
            log(f"Seed {seed} ({spec['name']}): {spec['terrain']['style']}, {spec['terrain']['mountains']}, "
                f"{len(spec['locations'])} places" + (f", not enough of: {short}" if short else "") + (f", try {redo + 1}" if redo else ""))
            try:
                rep, world = check(spec)
            except Exception as e:     # a seed whose land cannot hold its places (too little room, say)
                rep, world = dict(ok=False, problems=[f"could not be made: {e}"], failed=[]), None
            if not rep["ok"]:
                log("  problems: " + "; ".join(rep.get("problems", [])[:4]))
            if rep["ok"] or not rep.get("failed"):
                break
            skip += rep["failed"]        # swap the places that let it down for others and try the same land again
        if rep["ok"] and world is not None:
            folder = os.path.join(out_dir, f"{len(made) + 1}_{spec['name']}_{seed}")
            os.makedirs(folder, exist_ok=True)
            l1, l2 = card(world, rep, profile, os.path.join(folder, "card.png"))
            with open(os.path.join(folder, "spec.json"), "w", encoding="utf-8") as f:
                json.dump(dict(profile=profile_name, spec=spec), f, indent=1)
            with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
                json.dump({k: v for k, v in rep.items() if k != "failed"}, f, indent=1)
            with open(os.path.join(folder, "vote.txt"), "w", encoding="utf-8") as f:
                f.write(f"Option {len(made) + 1}: {spec['name']}\n{l1}\n{l2}\n")
            log(f"  passed and saved as option {len(made) + 1}")
            made.append(folder)
        else:
            log("  not shown; drawing a new map")
        seed += 1
    if len(made) < n:
        log(f"Only {len(made)} of {n} candidates passed the check in {attempts} tries.")
    return made


def _root():
    return os.path.join(_dirs.DATA_DIR, "wipes")


def listing(profile_name):
    """Every round of candidates made for a profile, newest first: [{round, candidates:[{p, name, line1, line2,
    report}]}]. p is the candidate's folder relative to the wipes folder."""
    base = os.path.join(_root(), profile_name)
    if not profile_name or not os.path.isdir(base) or ".." in profile_name:
        return []
    out = []
    for rd in sorted(os.listdir(base), reverse=True)[:12]:
        full = os.path.join(base, rd)
        if not os.path.isdir(full):
            continue
        cands = []
        for c in sorted(os.listdir(full)):
            cf = os.path.join(full, c)
            if not os.path.isfile(os.path.join(cf, "card.png")):
                continue
            lines = ["", "", ""]
            try:
                with open(os.path.join(cf, "vote.txt"), encoding="utf-8") as f:
                    lines = (f.read().splitlines() + ["", "", ""])[:3]
            except OSError:
                pass
            rep = {}
            try:
                with open(os.path.join(cf, "report.json"), encoding="utf-8") as f:
                    rep = json.load(f)
            except (OSError, ValueError):
                pass
            cands.append(dict(p=f"{profile_name}/{rd}/{c}", name=lines[0], line1=lines[1], line2=lines[2],
                              road_grade=rep.get("road_grade"), road_high=rep.get("road_high"), seconds=rep.get("seconds")))
        if cands:
            out.append(dict(round=rd, candidates=cands))
    return out


def card_path(rel, want="card.png"):
    """The full path of a file in a candidate folder, or None if rel does not name one inside the wipes folder."""
    if not rel or ".." in rel.replace("\\", "/").split("/"):
        return None
    full = os.path.normpath(os.path.join(_root(), *rel.split("/"), want))
    if not full.startswith(os.path.normpath(_root()) + os.sep) or not os.path.isfile(full):
        return None
    return full


def build(folder, settings=None, log=print):
    """Builds a candidate exactly as it was shown (needs DayZ Tools, like any build)."""
    from . import pipeline
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as f:
        spec = json.load(f)["spec"]
    # cards drawn before land generator 2 were shown with the old land: build them with it, exactly as shown
    spec.setdefault("terrain", {}).setdefault("gen", 1)

    if settings is None:
        from . import server as _srv
        settings = _srv.load_settings()
    job = pipeline.Job()
    job.log = (lambda f: (lambda text: (f(text), log(text))))(job.log)
    return pipeline.run_build(spec, settings, job)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "candidates":
        candidates(a[1], int(a[2]) if len(a) > 2 else 3)
    elif len(a) >= 2 and a[0] == "build":
        build(a[1])
    else:
        print(__doc__)
