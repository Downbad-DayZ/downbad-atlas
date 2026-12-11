"""What happened here: the outbreak's marks on a region that was working before it.

Laid by populate on maps with a region plan, after the places and the networks, before the forests:
  checkpoints       barriers, sandbags and a guard shed across the roads just outside military sites and cities
  convoys           a line of military wrecks along a road between two military sites
  pileups           cars jammed and abandoned on the roads leading out of the cities
  crashed helicopters  in open country, away from the places
  refugee camps     tents and a medical tent on open ground at the edge of a city
  survivor camps    a tent, a fire and some crates hidden in the forest

How much of each comes from the "story" option: none, few, normal, many."""
import math
import numpy as np


def _first(cat, *stems):
    for s in stems:
        m = cat.by_stem.get(s)
        if m is not None:
            return m
    return None


def _all(cat, *stems):
    return [cat.by_stem[s] for s in stems if s in cat.by_stem]


def _road_points(roads, tiers=("highway", "main", "minor", "track")):
    out = []
    for r in roads or []:
        if isinstance(r, dict) and r.get("tier") in tiers and len(r.get("points") or []) >= 2:
            P = np.asarray(r["points"], np.float64)
            seg = np.hypot(*np.diff(P, axis=0).T)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            t = np.arange(0.0, s[-1], 8.0)
            X, Z = np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])
            H = np.degrees(np.arctan2(np.gradient(X), np.gradient(Z)))
            out.append(np.stack([X, Z, H], 1))
    return out


def _clear(objs, occ, x, z, r):
    size = objs.size_m
    return 15 < x < size - 15 and 15 < z < size - 15 and float(objs.ground(x, z)) > 1.0 and not occ.taken(x, z, r)


def _ahead(x, z, h, d, side=0.0):
    t = math.radians(h)
    return x + math.sin(t) * d + math.cos(t) * side, z + math.cos(t) * d - math.sin(t) * side


def tell(objs, cat, occ, roads, locs, spec, rng, log):
    from .region import options, AMOUNT
    amt = AMOUNT.get(str(options(spec).get("story", "normal")), 1.0)
    if amt <= 0:
        return 0
    made = dict(checkpoints=0, convoys=0, pileups=0, crashes=0, refugee=0, survivor=0)
    lines = _road_points(roads)
    civ = [m for m in cat.models if "\\wrecks\\vehicles\\" in m["p"] and any(k in m["p"] for k in ("lada", "volha", "sed0", "hb0", "s120", "s1023", "hatch", "sarka", "offroad"))]
    mil = [m for m in cat.models if "\\wrecks\\vehicles\\" in m["p"] and any(k in m["p"] for k in ("ural", "uaz", "v3s", "bmp", "brdm", "humvee", "truck"))]
    barrier = _all(cat, "hbarrier_6m", "hbarrier_4m", "roadblock_cncblocks_long", "roadblock_bags_long")
    bags = _first(cat, "roadblock_bags_curve", "roadblock_bags_long")
    shed = _first(cat, "mil_guardshed")
    mtent = _all(cat, "mil_tent_big1_1", "mil_tent_big2_1", "mil_tent_big1_2")

    def on_road_near(cx, cz, r_lo, r_hi):
        best = []
        for L in lines:
            d = np.hypot(L[:, 0] - cx, L[:, 1] - cz)
            for k in np.nonzero((d > r_lo) & (d < r_hi))[0][::6]:
                best.append(tuple(L[k]))
        return best

    # ---- checkpoints outside military sites and cities
    targets = [l for l in locs if l.get("type") in ("military_base", "military_fob", "city", "airfield") and "x" in l]
    k_cp = int(round(len(targets) * 0.6 * amt))
    rng.shuffle(targets)
    for l in targets[:k_cp]:
        r = float(l.get("radius") or 150)
        spots = on_road_near(l["x"], l["z"], r + 60, r + 220)
        if not spots or not barrier:
            continue
        x, z, h = spots[int(rng.integers(0, len(spots)))]
        if float(objs.ground(x, z)) < 1.0:
            continue
        # two barriers staggered across the road, sandbags, a guard shed, a wreck turned across
        for along, side, turn in ((0.0, 2.4, 90.0), (9.0, -2.4, 90.0)):
            bx, bz = _ahead(x, z, h, along, side)
            objs.add(barrier[int(rng.integers(0, len(barrier)))], bx, bz, h + turn, tag="story")
        if bags is not None:
            bx, bz = _ahead(x, z, h, 4.0, 8.5)
            objs.add(bags, bx, bz, h + 180, tag="story")
        if shed is not None:
            bx, bz = _ahead(x, z, h, 5.0, -9.0)
            if _clear(objs, occ, bx, bz, 2.0):
                objs.add(shed, bx, bz, h + 90, tag="story")
        if mtent and rng.random() < 0.6:
            bx, bz = _ahead(x, z, h, -14.0, 16.0)
            if _clear(objs, occ, bx, bz, 6.0):
                objs.add(mtent[int(rng.integers(0, len(mtent)))], bx, bz, h, tag="story")
                occ.mark_disc(bx, bz, 7.0)
        if mil and rng.random() < 0.7:
            bx, bz = _ahead(x, z, h, 18.0, 1.0)
            objs.add(mil[int(rng.integers(0, len(mil)))], bx, bz, h + float(rng.uniform(40, 80)), tag="story", sink=0.1)
        occ.mark_disc(x, z, 12.0)
        made["checkpoints"] += 1

    # ---- convoys between military sites
    mils = [l for l in locs if l.get("type") in ("military_base", "military_fob", "airfield") and "x" in l]
    if mil and len(mils) >= 2:
        for _ in range(int(round(min(4, len(mils)) * amt))):
            a = mils[int(rng.integers(0, len(mils)))]
            spots = on_road_near(a["x"], a["z"], float(a.get("radius") or 100) + 300, float(a.get("radius") or 100) + 1600)
            if not spots:
                continue
            x, z, h = spots[int(rng.integers(0, len(spots)))]
            n = int(rng.integers(3, 6))
            for q in range(n):
                bx, bz = _ahead(x, z, h, q * 13.0, float(rng.normal(1.4, 0.6)))
                if float(objs.ground(bx, bz)) < 1.0:
                    continue
                objs.add(mil[int(rng.integers(0, len(mil)))], bx, bz, h + float(rng.normal(0, 9)), tag="story", sink=0.1)
                occ.mark_disc(bx, bz, 3.0)
            made["convoys"] += 1

    # ---- pileups on the roads out of the cities
    cities = [l for l in locs if l.get("type") in ("city", "town") and "x" in l]
    if civ:
        for l in cities[:max(1, int(round(len(cities) * 0.5 * amt)))]:
            r = float(l.get("radius") or 200)
            spots = on_road_near(l["x"], l["z"], r + 80, r + 600)
            if not spots:
                continue
            x, z, h = spots[int(rng.integers(0, len(spots)))]
            for q in range(int(rng.integers(5, 10))):
                bx, bz = _ahead(x, z, h, float(rng.uniform(-25, 25)), float(rng.uniform(-4.5, 4.5)))
                if float(objs.ground(bx, bz)) < 1.0:
                    continue
                objs.add(civ[int(rng.integers(0, len(civ)))], bx, bz, h + float(rng.choice([0, 180])) + float(rng.normal(0, 25)), tag="story", sink=0.1)
            occ.mark_disc(x, z, 26.0)
            made["pileups"] += 1

    # ---- crashed helicopters in open country
    heli = _all(cat, "wreck_mi8_crashed", "wreck_uh1y", "wreck_mi8")
    if heli:
        want = int(round((2 + objs.size_m / 5000) * amt))
        tries = 0
        while made["crashes"] < want and tries < 400:
            tries += 1
            x, z = rng.uniform(300, objs.size_m - 300, 2)
            if not _clear(objs, occ, x, z, 14.0):
                continue
            if any(math.hypot(x - l["x"], z - l["z"]) < float(l.get("radius") or 100) + 400 for l in locs if "x" in l):
                continue
            objs.add(heli[int(rng.integers(0, len(heli)))], float(x), float(z), float(rng.uniform(0, 360)), tag="story", sink=0.6)
            occ.mark_disc(float(x), float(z), 16.0)
            made["crashes"] += 1

    # ---- refugee and medical camps at the edge of the cities
    rtent = _all(cat, "refugee_tent_big1_1", "refugee_tent_big1_2", "refugee_tent_big1_3", "refugee_tent_big5_1", "refugee_tent_big5_2")
    med = _first(cat, "medical_tent_big")
    if rtent:
        for l in [c for c in cities if c.get("type") == "city"][:max(1, int(round(2 * amt)))]:
            r = float(l.get("radius") or 250)
            for _ in range(30):
                a = rng.uniform(0, 2 * math.pi)
                cx, cz = l["x"] + math.sin(a) * (r + 90), l["z"] + math.cos(a) * (r + 90)
                if _clear(objs, occ, cx, cz, 30.0):
                    break
            else:
                continue
            yaw = float(rng.uniform(0, 360))
            for gx in range(-2, 3):
                for gz in range(-1, 2):
                    if rng.random() < 0.2:
                        continue
                    bx, bz = _ahead(cx, cz, yaw, gz * 15.0, gx * 14.0)
                    if _clear(objs, occ, bx, bz, 5.0):
                        objs.add(rtent[int(rng.integers(0, len(rtent)))], bx, bz, yaw, tag="story")
            if med is not None:
                bx, bz = _ahead(cx, cz, yaw, 30.0, 0.0)
                if _clear(objs, occ, bx, bz, 6.0):
                    objs.add(med, bx, bz, yaw + 90, tag="story")
            occ.mark_disc(cx, cz, 42.0)
            made["refugee"] += 1

    # ---- survivor camps hidden in the forest (before the trees, on open ground the trees will close round)
    camp_bits = _all(cat, "misc_fireplace", "misc_campfire", "roadblock_woodencrate", "misc_woodpile_forest", "misc_timbers_log")
    tent = _all(cat, "tent_small", "mil_tent_big1_1")
    if camp_bits or tent:
        for _ in range(int(round((2 + objs.size_m / 4000) * amt))):
            for _t in range(60):
                x, z = rng.uniform(300, objs.size_m - 300, 2)
                if _clear(objs, occ, x, z, 8.0) and not any(math.hypot(x - l["x"], z - l["z"]) < float(l.get("radius") or 100) + 250 for l in locs if "x" in l):
                    break
            else:
                continue
            if tent:
                objs.add(tent[int(rng.integers(0, len(tent)))], float(x), float(z), float(rng.uniform(0, 360)), tag="story")
            for q in range(3):
                if camp_bits:
                    a = rng.uniform(0, 2 * math.pi)
                    objs.add(camp_bits[int(rng.integers(0, len(camp_bits)))], float(x + math.sin(a) * 5), float(z + math.cos(a) * 5), float(rng.uniform(0, 360)), tag="story")
            occ.mark_disc(float(x), float(z), 7.0)
            made["survivor"] += 1
    if any(made.values()):
        words = dict(checkpoints="checkpoints", convoys="convoys", pileups="pileups", crashes="crashed helicopters",
                     refugee="refugee camps", survivor="survivor camps")
        log("What happened here: " + ", ".join(f"{v} {words[k]}" for k, v in made.items() if v) + ".")
    spec["_story"] = made
    return sum(made.values())
