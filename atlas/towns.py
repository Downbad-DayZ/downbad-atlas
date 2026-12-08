"""Town planner. Builds a settlement the way a real one is laid out instead of scattering buildings:

- an irregular street network: the through road is the main street, side streets branch off it at
  uneven spacing and angles, bend a little, and vary in length
- zones: a centre (church, square, shops, civic buildings), an inner ring, and outskirts
- every house gets a lot: set back from the street, a fenced yard with a gate gap, and yard items
  (shed, woodpile, well, garden, fruit trees) behind it
- one theme per town: one family of houses, one fence type, one kind of street lighting
- street dressing: lamps or power poles, benches and bins in the centre, parked wrecks at the kerb,
  a bus stop, a fuel station on the way out of bigger towns, a cemetery by the church, farms on the edge
"""
import math
import re
import numpy as np
from .populate import Catalog, lay_road, _place_building, _resample, _roads_in


import json
import os
_LEARNED = None


def learned():
    """Facts measured from Bohemia's own maps (Chernarus, Livonia, Sakhal): how row-house blocks join,
    which side of a building faces the street, what stands in the yard of each house, and the full
    building list of 284 real settlements."""
    global _LEARNED
    if _LEARNED is None:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "learned.json")) as f:
                _LEARNED = json.load(f)
        except (OSError, ValueError):
            _LEARNED = dict(joins={}, front={}, towns=[], companions={})
    return _LEARNED


def _stem(m):
    return m["p"].split("\\")[-1][:-4]


TARGET = {"village": (8, 12, 18), "town": (22, 32, 46), "city": (52, 80, 120)}


def pick_template(kind, size, rng):
    """A real settlement of about the right size to model this one on."""
    want = TARGET[kind][{"S": 0, "M": 1, "L": 2}.get(size, 1)]
    best = []
    for t in learned()["towns"]:
        homes = sum(v for k, v in t["items"].items() if k.startswith(("house_", "houseblock", "tenement")))
        if homes < 0.45 * t["n"] or not (0.7 * want <= t["n"] <= 1.4 * want):
            continue
        if kind == "village" and any(k.startswith(("houseblock", "tenement")) for k in t["items"]):
            continue
        if kind == "city" and not any(k.startswith("houseblock") for k in t["items"]):
            continue
        best.append(t)
    return best[int(rng.integers(0, len(best)))] if best else None


def _dirs(th):
    """(dx, dz) forward and (ax, az) right-hand unit vectors for a heading in degrees clockwise from north."""
    t = math.radians(th)
    return math.sin(t), math.cos(t), math.cos(t), -math.sin(t)


def put(objs, m, x, z, yaw, tag, scale=1.0):
    """Place a model so the centre of its footprint lands on (x, z)."""
    cx, _, cz = Catalog.centre(m)
    t = math.radians(yaw)
    ox = x - (math.cos(t) * cx + math.sin(t) * cz) * scale
    oz = z - (-math.sin(t) * cx + math.cos(t) * cz) * scale
    objs.add(m, ox, oz, yaw, scale=scale, tag=tag)


def put_along(objs, m, x, z, heading, tag):
    """Place a model with its long side running along `heading`."""
    w, _, d = Catalog.size(m)
    put(objs, m, x, z, heading if d >= w else heading - 90.0, tag)


def fence(objs, m, a, b, tag, gap_at=None, gap_w=0.0, occ=None):
    """Run fence panels from a to b. Leaves an opening gap_w wide centred gap_at metres from a."""
    if m is None:
        return 0
    w, _, d = Catalog.size(m)
    seg = max(w, d)
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = int(math.ceil(L / seg - 0.2))
    if n < 1 or seg < 1.0:
        return 0
    th = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
    ux, uz = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    start = (L - n * seg) / 2
    made = 0
    for k in range(n):
        s = start + (k + 0.5) * seg
        if gap_at is not None and abs(s - gap_at) < gap_w / 2 + seg / 2 - 0.3:
            continue
        x, z = a[0] + ux * s, a[1] + uz * s
        if float(objs.ground(x, z)) < 1.0 or (occ is not None and occ.taken(x, z, 1.2)):
            continue
        put_along(objs, m, x, z, th, tag)
        made += 1
    return made


class Kit:
    """The set of models one town is built from."""

    def __init__(self, cat, pools, kind, rng, style=None, style_walls=(), loc_size="M"):
        self.cat, self.rng, self.kind, self.style = cat, rng, kind, style
        g = self.g
        S = "dz\\structures\\"
        houses = list(pools["houses"])
        self.theme = style or "mixed"
        if not style:
            timber = [m for m in houses if re.search(r"house_[12]w", m["p"])]
            brick = [m for m in houses if re.search(r"house_(1b|2b|2w)", m["p"])]
            want_timber = rng.random() < {"village": 0.85, "town": 0.5, "city": 0.15}[kind]
            pick = timber if want_timber else brick
            if len(pick) >= 4:
                houses, self.theme = pick, ("timber" if want_timber else "brick")
        # each town uses its own handful of house models, so towns differ from one another
        uniq = {}
        for m in houses:
            uniq.setdefault(m["p"], m)
        houses = list(uniq.values())
        k = min(len(houses), int(rng.integers(5, 9)))
        self.houses = [houses[i] for i in rng.permutation(len(houses))[:k]] if houses else []
        self.big_houses = [m for m in self.houses if max(Catalog.size(m)[0], Catalog.size(m)[2]) >= 17] or self.houses
        self.blocks = list({m["p"]: m for m in pools["blocks"]}.values())
        if len(self.blocks) > 8:
            self.blocks = [self.blocks[i] for i in rng.permutation(len(self.blocks))[:8]]
        stores = list({m["p"]: m for m in pools["stores"]}.values())
        civic_rx = r"police|healthcare|hospital|municipal|office|school|firestation|medical_tent"
        self.shops = [m for m in stores if not re.search(civic_rx + "|city_stand", m["p"])]
        self.small_shops = [m for m in self.shops if max(Catalog.size(m)[0], Catalog.size(m)[2]) <= 16] or self.shops
        self.church = list(pools["church"])
        self.sheds = [m for m in pools["sheds"] if max(Catalog.size(m)[0], Catalog.size(m)[2]) <= 7.5 and min(Catalog.size(m)[0], Catalog.size(m)[2]) > 1.5]
        self.garages = [m for m in pools["sheds"] if 7.5 < max(Catalog.size(m)[0], Catalog.size(m)[2]) <= 18 and min(Catalog.size(m)[0], Catalog.size(m)[2]) > 3]
        self.farms = [m for m in pools["farms"] if not re.search(r"strawstack|watertower", m["p"])]
        self.civic = []
        L = learned()
        self.front, self.joins, self.comp = L["front"], L["joins"], L["companions"]
        self.recent = []
        self.template = None if style else pick_template(kind, loc_size, rng)
        self.terraces = []
        if self.template:
            def many(rx, skip=None):
                out = []
                for name, c in self.template["items"].items():
                    if re.search(rx, name) and not (skip and re.search(skip, name)) and name in cat.by_stem:
                        out += [cat.by_stem[name]] * int(c)
                return out
            th = many(r"^house_", r"pub")
            if len(th) >= 3:
                houses = th
                self.houses = th
                self.big_houses = [m for m in th if max(Catalog.size(m)[0], Catalog.size(m)[2]) >= 17] or th
                wood = sum(1 for m in th if re.search(r"house_[12]w", m["p"]))
                self.theme = "timber" if wood >= len(th) * 0.6 else "brick"
            self.terraces = many(r"^houseblock")
            self.blocks = many(r"^tenement")
            tf = many(r"^(barn_|farm_cowshed)")
            if tf:
                self.farms = tf
            tg = many(r"^garage_(row|small|office)")
            if tg:
                self.garages = tg
        if not style:
            if kind == "village":
                self.church = g("chapel") if rng.random() < 0.6 else g("church1_yellow")
                self.shops = g("village_store") + g("house_1b01_pub")
                self.small_shops = self.shops
            else:
                self.church = [m for m in self.church if "chapel" not in m["p"]] or self.church
                self.shops = [m for m in self.shops if "village_store" not in m["p"] or kind == "town"]
                order = (["village_policestation", "village_healthcare", "office_municipal2"] if kind == "town" else
                         ["city_policestation", "office_municipal1", "city_hospital", "city_firestation", "city_school", "office1"])
                self.civic = [m for s in order for m in g(s)]
        walls = list(style_walls)
        if not walls:
            fam = {"timber": ("wall_wood1_5", "wall_wood2_5", "wall_woodvil_4", "wall_woodf_5", "wall_wood3_4"),
                   "brick": ("wall_vilvar1_6", "wall_vilvar2_4", "wall_fen2_6", "wall_wood2_5")}.get(self.theme, ("wall_wood1_5", "wall_vilvar1_6"))
            walls = [m for s in fam for m in g(s)]
        self.walls = walls
        self.wall = walls[int(rng.integers(0, len(walls)))] if walls else None
        self.wall2 = walls[int(rng.integers(0, len(walls)))] if walls else None
        self.stone_wall = (g("wall_stone") or [self.wall])[0]
        self.lamps = g("lamp_city1", "lamp_city2") if self.theme != "timber" or kind == "city" else []
        self.poles = g("power_pole_wood1") + g("power_pole_wood1_lamp") if self.theme == "timber" else g("power_pole_conc4_lamp", "power_pole_conc1")
        self.yard = g("misc_woodpile1", "misc_woodpile2", "misc_woodreserve", "misc_doghouse", "misc_well", "misc_well_pump_yellow",
                      "misc_toilet_dry", "misc_chickencoop", "misc_hutch", "garden_plot", "misc_greenhouse", "misc_table_camp",
                      "misc_bench1", "misc_boxwooden", "misc_trailroof_small")
        self.yard_big = g("misc_polytunnel", "garden_plot", "misc_greenhouse")
        self.benches = g("misc_bench1", "misc_bench2", "misc_bench4")
        self.bins = g("garbage_bin", "garbage_container", "garbage_container_glass", "garbage_container_paper", "garbage_container_plastic")
        self.street_bits = g("misc_advertcolumn", "misc_noticeboard1", "misc_noticeboard2", "misc_postbox1", "phonebox", "misc_tree_pavement2")
        self.centre = g("misc_fountain", "monument_war1", "monument_soldiers", "statue_general", "misc_well") if kind != "village" else g("misc_well", "misc_well_pump_blue")
        self.cars = g("wreck_sed02_aban3_grey", "wreck_sed02_aban3_red", "wreck_sed02_aban3_yellow", "wreck_pickup01_aban_blue",
                      "wreck_pickup01_aban_red", "wreck_pickup01_aban_white", "wreck_uaz_aban1_police", "wreck_s1023_medic_tk")
        self.trucks = g("wreck_truck01_aban1_cistern", "wreck_truck01_aban2_cistern", "wreck_trailer_single_container")
        self.busstop = g("busstop_village" if kind == "village" else "busstop_city")
        self.fuel = dict(shed=g("fuelstation_shed"), build=g("fuelstation_build"), feed=g("fuelstation_feed"))
        self.farm_bits = g("misc_haybale", "misc_haybale_packed", "misc_haybale_packed_stack", "misc_feedrack", "misc_through_static",
                           "farm_strawstack", "misc_woodpile_forest1", "misc_timbers_log1", "misc_tire_big")
        self.graves = g("cemetery_grave1", "cemetery_grave2", "cemetery_grave3", "cemetery_grave4")
        self.stones = g(*[f"cemetery_tombstone{i}" for i in range(1, 15)]) + g("cemetery_smallcross", "cemetery_smallcross2", "cemetery_smallcross3")
        self.fruit = self.trees("t_malusdomestica_2s", "t_malusdomestica_3s", "t_pyruscommunis_2s", "t_pyruscommunis_3s", "t_prunusdomestica_2s")
        self.shade = self.trees("t_acer_2s", "t_sorbus_2s", "t_populusnigra_3sb", "t_juglansregia_2s", "t_betulapendula_2s", "t_fagussylvatica_2s")
        self.block_bits = g("garbage_container", "garbage_container_paper", "misc_bench2", "misc_carousel_small", "misc_sandbox", "misc_seesaw")

    def g(self, *stems):
        return [self.cat.by_stem[s] for s in stems if s in self.cat.by_stem]

    def trees(self, *stems):
        out = []
        for s in stems:
            m = self.cat.by_stem.get(s + "_summer") or self.cat.by_stem.get(s)
            if m:
                out.append(m)
        return out

    def one(self, pool):
        """Random pick that avoids repeating what was used for the last few plots."""
        if not pool:
            return None
        m = pool[int(self.rng.integers(0, len(pool)))]
        for _ in range(5):
            if len(pool) < 4 or m["p"] not in self.recent:
                break
            m = pool[int(self.rng.integers(0, len(pool)))]
        self.recent = (self.recent + [m["p"]])[-4:]
        return m


def _curve(a, b, bend, n=9):
    """Gently bent line from a to b; bend is the sideways offset of the middle, in metres."""
    ax, az = a
    bx, bz = b
    L = math.hypot(bx - ax, bz - az) or 1.0
    nx, nz = (bz - az) / L, -(bx - ax) / L
    cx, cz = (ax + bx) / 2 + nx * bend * 2, (az + bz) / 2 + nz * bend * 2
    ts = np.linspace(0, 1, n)
    return [((1 - t) ** 2 * ax + 2 * (1 - t) * t * cx + t * t * bx, (1 - t) ** 2 * az + 2 * (1 - t) * t * cz + t * t * bz) for t in ts]


def _streets(objs, cat, occ, loc, roads_laid, rng, reach, pattern="organic"):
    """Lays the street network. Returns [(polyline, road width, is_main)]."""
    x, z, kind, tag = loc["x"], loc["z"], loc["type"], loc["id"]
    through = sorted(_roads_in(roads_laid, x, z, reach * 1.05), key=len, reverse=True)
    streets = [(pts, 9.0, i == 0) for i, pts in enumerate(through)]
    if not through:
        th = rng.uniform(0, 180)
        dx, dz, _, _ = _dirs(th)
        pts = _curve((x - dx * reach, z - dz * reach), (x + dx * reach, z + dz * reach), rng.uniform(-0.08, 0.08) * reach)
        laid = lay_road(objs, cat, occ, pts, "city", tag=tag)
        if len(laid) >= 3:
            streets.append((laid, 9.0, True))
    if not streets:
        return streets
    lo, hi = {"city": (40, 66), "town": (40, 70), "village": (45, 90)}[kind]
    max_branches = {"city": 99, "town": 99, "village": int(rng.integers(2, 5))}[kind]
    if pattern == "linear":      # strung out along the road, few short side lanes
        lo, hi, max_branches = lo * 1.5, hi * 1.7, max(2, min(max_branches, 5))
    elif pattern == "compact":   # tight knot of streets
        lo, hi = lo * 0.82, hi * 0.82
    branches = []
    for spoke in [st[0] for st in streets]:  # every road into town grows side streets, not just one
        main, _ = _resample(spoke, 1.0)
        if len(main) < 30:
            continue
        tang = np.gradient(main, axis=0)
        head = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
        side = 1 if rng.random() < 0.5 else -1
        i = int(rng.uniform(18, 45))
        while i < len(main) - 18 and len(branches) < max_branches:
            px, pz = main[i]
            if math.hypot(px - x, pz - z) < reach * 0.95 and rng.random() < 0.88:
                th = head[i] + side * 90.0 + rng.normal(0, 11.0)
                dx, dz, _, _ = _dirs(th)
                room = 0.0
                while room < reach * 2 and math.hypot(px + dx * room - x, pz + dz * room - z) < reach:
                    room += 6.0
                L = room * rng.uniform(0.45, 1.0)
                if L >= 45:
                    kind_road = "grav" if kind == "village" else "city"
                    pts = _curve((px, pz), (px + dx * L, pz + dz * L), rng.uniform(-0.07, 0.07) * L)
                    laid = lay_road(objs, cat, occ, pts, kind_road, tag=tag, stop_at_road=True, cap_end=True)
                    if len(laid) >= 3:
                        streets.append((laid, 7.0 if kind_road == "grav" else 9.0, False))
                        branches.append((laid, th))
            if rng.random() < 0.72:
                side = -side  # usually alternate sides, but not always: avoids a ladder pattern
                i += int(rng.uniform(lo, hi) * 0.5)
            else:
                i += int(rng.uniform(lo, hi))
    # back lanes joining some side streets, so blocks form without a regular grid
    if kind != "village":
        for laid, th in branches:
            bp, _ = _resample(laid, 1.0)
            if len(bp) < 90 or rng.random() < (0.15 if kind == "city" else 0.3):
                continue
            j = int(len(bp) * rng.uniform(0.45, 0.8))
            th2 = th + (90.0 if rng.random() < 0.5 else -90.0) + rng.normal(0, 9.0)
            dx, dz, _, _ = _dirs(th2)
            L = rng.uniform(60, 150)
            ex, ez = bp[j, 0] + dx * L, bp[j, 1] + dz * L
            if math.hypot(ex - x, ez - z) > reach:
                continue
            got = lay_road(objs, cat, occ, _curve(tuple(bp[j]), (ex, ez), rng.uniform(-0.05, 0.05) * L), "city", tag=tag, stop_at_road=True, cap_end=True)
            if len(got) >= 3:
                streets.append((got, 9.0, False))
    return streets


def _zone(kind, f):
    """f = distance from the centre as a fraction of the town's reach."""
    if kind == "city":
        return "core" if f < 0.32 else "inner" if f < 0.66 else "outer"
    if kind == "town":
        return "core" if f < 0.24 else "inner" if f < 0.6 else "outer"
    return "core" if f < 0.18 else "outer"


class Town:
    def __init__(self, objs, cat, occ, loc, pools, roads_laid, rng, style=None, style_walls=()):
        self.objs, self.cat, self.occ, self.loc, self.rng = objs, cat, occ, loc, rng
        self.x, self.z, self.kind, self.tag = loc["x"], loc["z"], loc["type"], loc["id"]
        self.reach = loc["radius"] * 0.93
        self.kit = Kit(cat, pools, self.kind, rng, style, style_walls, loc.get("size", "M"))
        d = dict(loc.get("design") or {})
        self.design = dict(pattern=d.get("pattern") or str(rng.choice(["organic", "organic", "linear", "compact"])),
                           density=float(np.clip(d.get("density", rng.uniform(0.85, 1.2)), 0.6, 1.5)),
                           greenery=int(np.clip(d.get("greenery", rng.integers(0, 3)), 0, 2)),
                           wear=int(np.clip(d.get("wear", rng.integers(0, 3)), 0, 2)),
                           features=[str(f) for f in (d.get("features") if d.get("features") is not None else
                                     [f for f in ("market", "park", "allotments", "checkpoint", "fuel_station", "cemetery", "farms") if rng.random() < 0.35])])
        self.placed = 0
        self.civic_todo = list(self.kit.civic)
        self.has_church = False
        self.streets = _streets(objs, cat, occ, loc, roads_laid, rng, self.reach, self.design["pattern"])
        self.roads_only = occ.g.copy()

    # ---- helpers
    def on_road(self, x, z):
        i, j = self.occ._ix(x, z)
        n = self.occ.n
        return not (0 <= i < n and 0 <= j < n) or bool(self.roads_only[j, i])

    def frac(self, x, z):
        return math.hypot(x - self.x, z - self.z) / max(self.reach, 1.0)

    def prop(self, m, x, z, yaw, r=None, along=False):
        """Small object with a clearance check. Returns True if placed."""
        if m is None or float(self.objs.ground(x, z)) < 1.2:
            return False
        w, _, d = Catalog.size(m)
        r = r if r is not None else max(w, d) / 2
        if self.occ.taken(x, z, r):
            return False
        (put_along if along else put)(self.objs, m, x, z, yaw, self.tag)
        self.occ.mark_disc(x, z, r + 0.3)
        return True

    def tree(self, m, x, z):
        if m is None or self.occ.taken(x, z, 1.5) or float(self.objs.ground(x, z)) < 1.2:
            return False
        self.objs.add(m, x, z, self.rng.uniform(0, 360), scale=self.rng.uniform(0.85, 1.15), tag=self.tag, sink=0.2)
        self.occ.mark_disc(x, z, 2.0)
        return True

    def place(self, model, cx, cz, yaw, margin=2.0, check=True):
        """Put a building with the centre of its footprint at (cx, cz) and an exact yaw. Returns True if it fitted."""
        w, _, d = Catalog.size(model)
        if check and not self.occ.rect_free(cx, cz, yaw, w, d, 0.5):
            return False
        t = math.radians(yaw)
        rx, rz, fx, fz = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
        hs = [float(self.objs.ground(cx + rx * a + fx * b, cz + rz * a + fz * b)) for a in (-w / 2, w / 2) for b in (-d / 2, d / 2)]
        if min(hs) < 1.2 or max(hs) - min(hs) > 0.6:
            return False
        put(self.objs, model, cx, cz, yaw, self.tag)
        if margin is not None:
            self.occ.mark_rect(cx, cz, yaw, w, d, margin)
        self.placed += 1
        return True

    def face_yaw(self, model, h, side):
        """Yaw that turns the model's front to the street, or None if its front side is not known."""
        f = self.kit.front.get(_stem(model))
        if not f:
            return None
        _, _, ax, az = _dirs(h)
        ox, oz = ax * side, az * side  # away from the street
        return math.degrees(math.atan2(ox, oz)) if f[0] < 0 else math.degrees(math.atan2(-ox, -oz))

    def terrace(self, px, pz, h, side, road_w, max_n):
        """A joined row of town-house blocks, snapped together with the offsets used on the real maps.
        Returns the length of street it took up, or 0."""
        kit, rng = self.kit, self.rng
        first = kit.one(kit.terraces)
        yaw = self.face_yaw(first, h, side) if first else None
        if yaw is None:
            return 0
        dx, dz, ax, az = _dirs(h)
        ox, oz = ax * side, az * side
        t = math.radians(yaw)
        rx, rz, fx, fz = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
        going = "R" if (rx * dx + rz * dz) > 0 else "L"
        f = kit.front[_stem(first)][0]
        face = -first["min"][2] if f < 0 else first["max"][2]
        w0 = Catalog.size(first)[0]
        dist = road_w / 2 + 2.6 + rng.uniform(2.0, 4.5) + face
        along0 = w0 / 2
        x, z = px + dx * along0 + ox * dist, pz + dz * along0 + oz * dist
        row, cur = [], first
        for _ in range(max_n):
            c = Catalog.centre(cur)
            cx, cz = x + rx * c[0] + fx * c[2], z + rz * c[0] + fz * c[2]
            w, _, d = Catalog.size(cur)
            if self.frac(cx, cz) > 1.02 or not self.occ.rect_free(cx, cz, yaw, w, d, 0.3):
                break
            hs = [float(self.objs.ground(cx + rx * a + fx * b, cz + rz * a + fz * b)) for a in (-w / 2, w / 2) for b in (-d / 2, d / 2)]
            if min(hs) < 1.2 or max(hs) - min(hs) > 0.6:
                break
            row.append((cur, x, z, cx, cz, w, d))
            opts = [(k.split("|")[1], v) for k, v in kit.joins.items() if k.startswith(_stem(cur) + "|") and k.endswith(f"|{going}|0")
                    and k.split("|")[1] in self.cat.by_stem]
            if not opts:
                break
            name, v = opts[int(rng.integers(0, len(opts)))]
            nxt = self.cat.by_stem[name]
            # side walls must meet: trust the measured offset only when it agrees with the two models' real widths
            meet = (cur["max"][0] - nxt["min"][0]) if going == "R" else -(nxt["max"][0] - cur["min"][0])
            lx = v[0] if abs(v[0] - meet) < 0.8 else meet
            lz = v[1] if abs(v[1]) < 1.5 else 0.0
            x, z = x + rx * lx + fx * lz, z + rz * lx + fz * lz
            cur = nxt
        if len(row) < 2:
            return 0
        far = 0.0
        for m, mx, mz, cx, cz, w, d in row:
            self.objs.add(m, mx, mz, yaw, tag=self.tag)
            self.occ.mark_rect(cx, cz, yaw, w, d, 0.6)
            self.placed += 1
            far = max(far, (cx - px) * dx + (cz - pz) * dz + w / 2)
        # the courtyard behind a terrace: bins, a bench, washing-line clutter
        for m, mx, mz, cx, cz, w, d in row:
            if rng.random() < 0.6:
                b = kit.one(kit.block_bits)
                self.prop(b, cx + ox * (d / 2 + rng.uniform(2.5, 6)) + dx * rng.uniform(-w / 3, w / 3),
                          cz + oz * (d / 2 + rng.uniform(2.5, 6)) + dz * rng.uniform(-w / 3, w / 3), h + rng.choice([0, 90]))
        return far

    # ---- lots
    def lot(self, px, pz, h, side, road_w, model, setback, margin, back, fenced, turned=False, yard_items=0, trees=0,
            front_fence=True):
        """One plot beside a street. (px, pz) is the street centreline point opposite the middle of the plot.
        Returns the plot's width along the street, or 0 if it did not fit."""
        rng, kit = self.rng, self.kit
        w, _, d = Catalog.size(model)
        fyaw = self.face_yaw(model, h, side)  # front to the street where the real maps told us which side that is
        bw, bd = (max(w, d), min(w, d)) if not turned else (min(w, d), max(w, d))
        if fyaw is not None:
            bw, bd = w, d
        lw, ld = bw + 2 * margin, setback + bd + back
        dx, dz, ax, az = _dirs(h)
        edge = road_w / 2 + 2.6
        ox, oz = ax * side, az * side  # pointing away from the street
        lcx, lcz = px + ox * (edge + ld / 2), pz + oz * (edge + ld / 2)
        if math.hypot(lcx - self.x, lcz - self.z) > self.reach + 6:
            return 0
        if not self.occ.rect_free(lcx, lcz, h, ld, lw, 0.0):
            return 0
        bx, bz = px + ox * (edge + setback + bd / 2), pz + oz * (edge + setback + bd / 2)
        if fyaw is not None:
            if not self.place(model, bx, bz, fyaw):
                return 0
        else:
            if not _place_building(self.objs, self.occ, model, bx, bz, h + (90.0 if turned else 0.0), rng, self.tag):
                return 0
            self.placed += 1
        wall = kit.one(kit.walls) if kit.walls else None
        mates = [self.cat.by_stem[c] for c in kit.comp.get(_stem(model), []) if c in self.cat.by_stem and not c.startswith("wreck")]

        def at(along, depth):  # along the street from the plot middle, depth away from the street edge
            return px + dx * along + ox * (edge + depth), pz + dz * along + oz * (edge + depth)
        if fenced and wall is not None:
            fl, fr, bl, br = at(-lw / 2, 0), at(lw / 2, 0), at(-lw / 2, ld), at(lw / 2, ld)
            if front_fence:
                fence(self.objs, wall, fl, fr, self.tag, gap_at=lw / 2 + rng.uniform(-0.25, 0.25) * bw, gap_w=3.2)
            fence(self.objs, wall, fl, bl, self.tag)
            fence(self.objs, wall, fr, br, self.tag)
            if rng.random() < 0.8:
                fence(self.objs, wall, bl, br, self.tag)
        spots = []
        for _ in range(yard_items * 4):
            if len(spots) >= yard_items:
                break
            m = kit.one(mates) if (mates and rng.random() < 0.65) else kit.one(kit.sheds if (not spots and kit.sheds and rng.random() < 0.6) else kit.yard)
            if m is None:
                break
            pw = max(Catalog.size(m)[0], Catalog.size(m)[2])
            if back < pw + 2.5:
                m = kit.one(kit.yard)
                pw = max(Catalog.size(m)[0], Catalog.size(m)[2]) if m else 99
                if m is None or back < pw + 2.0:
                    continue
            a = rng.uniform(-lw / 2 + pw / 2 + 1.2, lw / 2 - pw / 2 - 1.2) if lw > pw + 3 else 0.0
            dep = rng.uniform(setback + bd + pw / 2 + 1.5, max(setback + bd + pw / 2 + 1.6, ld - pw / 2 - 1.0))
            sx, sz = at(a, dep)
            if any(math.hypot(sx - qx, sz - qz) < (pw + qw) / 2 + 1.0 for qx, qz, qw in spots):
                continue
            put(self.objs, m, sx, sz, h + (0 if rng.random() < 0.75 else 90) + rng.normal(0, 4.0), self.tag)
            spots.append((sx, sz, pw))
        for _ in range(trees):
            a = rng.uniform(-lw / 2 + 2, lw / 2 - 2)
            dep = rng.uniform(1.5, max(1.6, setback - 2.5)) if (rng.random() < 0.35 and setback > 5) else rng.uniform(setback + bd + 2, ld - 1.5)
            sx, sz = at(a, dep)
            if dep > setback + bd + 1.5 and not any(math.hypot(sx - qx, sz - qz) < qw / 2 + 2.5 for qx, qz, qw in spots) or dep < setback - 2:
                m = kit.one(kit.fruit)
                if m is not None and float(self.objs.ground(sx, sz)) > 1.2:
                    self.objs.add(m, sx, sz, rng.uniform(0, 360), scale=rng.uniform(0.8, 1.1), tag=self.tag, sink=0.2)
        self.occ.mark_rect(lcx, lcz, h, ld, lw, 0.4)
        return lw

    def choose(self, zone):
        """What goes on the next plot in this zone: (model, setback, side margin, back yard, fenced, turned, yard items, trees, gap after)."""
        rng, kit, kind = self.rng, self.kit, self.kind
        u = rng.random()
        if zone == "core":
            if self.civic_todo and u < 0.3:
                return self.civic_todo.pop(0), rng.uniform(4, 7), 3.0, 4.0, False, False, 0, 0, rng.uniform(4, 9)
            if kind == "city" and kit.blocks and u < 0.75:
                return kit.one(kit.blocks), rng.uniform(5, 9), 4.0, 8.0, False, False, 0, 0, rng.uniform(6, 14)
            if kit.shops and u < (0.9 if kind == "city" else 0.55):
                return kit.one(kit.shops if kind == "city" else kit.small_shops), rng.uniform(3, 5), 1.5, 4.0, False, False, 0, 0, rng.uniform(2, 6)
            m = kit.one(kit.big_houses)
            return m, rng.uniform(3, 5), 2.0, rng.uniform(7, 11), kind != "city", False, 2, 1, rng.uniform(1, 5)
        if zone == "inner":
            if self.civic_todo and u < 0.12:
                return self.civic_todo.pop(0), rng.uniform(5, 8), 3.5, 5.0, False, False, 0, 0, rng.uniform(5, 10)
            if kind == "city" and kit.blocks and u < 0.5:
                return kit.one(kit.blocks), rng.uniform(4, 8), 2.5, 9.0, False, False, 0, 0, rng.uniform(4, 10)
            if kit.small_shops and u < 0.58:
                return kit.one(kit.small_shops), rng.uniform(3, 6), 2.0, 5.0, False, False, 0, 0, rng.uniform(3, 8)
            m = kit.one(kit.houses)
            return (m, rng.uniform(4, 8), rng.uniform(2.5, 4.5), rng.uniform(9, 15), rng.random() < 0.85, rng.random() < 0.25,
                    int(rng.integers(2, 5)), int(rng.integers(1, 4)), rng.uniform(0.5, 4))
        # outskirts
        if kit.farms and kind != "city" and u < (0.2 if kind == "village" else 0.1) * (2.0 if "farms" in self.design["features"] else 1.0):
            return kit.one(kit.farms), rng.uniform(8, 14), rng.uniform(5, 9), rng.uniform(12, 20), rng.random() < 0.6, rng.random() < 0.5, 0, 1, rng.uniform(6, 16)
        if kit.garages and u < 0.3 and kind == "city":
            return kit.one(kit.garages), rng.uniform(4, 7), 2.0, 4.0, False, False, 0, 0, rng.uniform(3, 9)
        m = kit.one(kit.houses)
        return (m, rng.uniform(5, 10), rng.uniform(2.5, 5.5), rng.uniform(10, 17), rng.random() < 0.8, rng.random() < 0.3,
                int(rng.integers(2, 6)), int(rng.integers(1, 5)), rng.uniform(1, 9 if kind != "city" else 6))

    def after_plot(self, model, px, pz, h, side, road_w, lw, zone):
        """Extras that belong to particular kinds of plot."""
        rng, kit = self.rng, self.kit
        dx, dz, ax, az = _dirs(h)
        p = model["p"]
        if "\\farms\\" in p:
            for _ in range(int(rng.integers(3, 8))):
                a, dep = rng.uniform(-lw / 2, lw / 2), rng.uniform(3, 9)
                m = kit.one(kit.farm_bits)
                if m is not None and max(Catalog.size(m)[0], Catalog.size(m)[2]) < 8:
                    self.prop(m, px + dx * a + ax * side * (road_w / 2 + 2.6 + dep), pz + dz * a + az * side * (road_w / 2 + 2.6 + dep), rng.uniform(0, 360))
        elif re.search(r"houseblock|tenement|apartment|complex", p):
            for a in (-lw / 2 + 1.2, lw / 2 - 1.2):
                if rng.random() < 0.5:
                    m = kit.one(kit.block_bits)
                    self.prop(m, px + dx * a + ax * side * (road_w / 2 + 3.6), pz + dz * a + az * side * (road_w / 2 + 3.6), h + 90 * (side > 0) * 2)

    def church_and_square(self):
        """The middle of town: church on one side of the main street, an open square opposite."""
        kit, rng = self.kit, self.rng
        if not self.streets or not kit.church or (self.kind == "village" and rng.random() < 0.3):
            return
        main, _ = _resample(self.streets[0][0], 1.0)
        if len(main) < 40:
            return
        tang = np.gradient(main, axis=0)
        head = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
        c = int(np.argmin(((main - (self.x, self.z)) ** 2).sum(1)))
        w = self.streets[0][1]
        church = kit.one(kit.church)
        for off in (0, 16, -16, 30, -30, 46, -46, 62, -62, 80, -80, 100, -100):
            j = int(np.clip(c + off, 8, len(main) - 8))
            for side in ((1, -1) if rng.random() < 0.5 else (-1, 1)):
                lw = self.lot(main[j, 0], main[j, 1], head[j], side, w, church, rng.uniform(7, 11), 5.0, 6.0,
                              fenced=self.kind != "city", front_fence=False, trees=0)
                if not lw:
                    continue
                self.has_church = True
                dx, dz, ax, az = _dirs(head[j])
                # cemetery beside the church in villages and towns
                if self.kind != "city" and kit.stones and (rng.random() < 0.5 or "cemetery" in self.design["features"]):
                    self.cemetery(main, head, j + int((lw / 2 + 13) * (1 if rng.random() < 0.5 else -1)), side, w)
                # square across the street
                sq_w, sq_d = (rng.uniform(22, 32), rng.uniform(16, 24)) if self.kind != "village" else (rng.uniform(12, 16), rng.uniform(9, 12))
                edge = w / 2 + 2.6
                sx, sz = main[j, 0] - ax * side * (edge + sq_d / 2), main[j, 1] - az * side * (edge + sq_d / 2)
                if self.occ.rect_free(sx, sz, head[j], sq_d, sq_w, 0.0):
                    put(self.objs, kit.one(kit.centre), sx, sz, head[j] + (0 if side < 0 else 180), self.tag) if kit.centre else None
                    for k in range(int(rng.integers(2, 5))):
                        a = rng.uniform(-sq_w / 2 + 2, sq_w / 2 - 2)
                        b = rng.choice([-sq_d / 2 + 1.5, sq_d / 2 - 1.5])
                        m = kit.one(kit.benches)
                        if m is not None:
                            put_along(self.objs, m, sx + dx * a + ax * b, sz + dz * a + az * b, head[j], self.tag)
                    for a, b in ((-sq_w / 2 + 2, -sq_d / 2 + 2), (sq_w / 2 - 2, sq_d / 2 - 2), (sq_w / 2 - 2, -sq_d / 2 + 2), (-sq_w / 2 + 2, sq_d / 2 - 2)):
                        if rng.random() < 0.7 and kit.shade:
                            self.objs.add(kit.one(kit.shade), sx + dx * a + ax * b, sz + dz * a + az * b, rng.uniform(0, 360), scale=rng.uniform(0.8, 1.0), tag=self.tag, sink=0.2)
                    for m in (kit.one(kit.street_bits), kit.one(kit.bins)):
                        if m is not None:
                            put(self.objs, m, sx + dx * rng.uniform(-sq_w / 2 + 1, sq_w / 2 - 1) + ax * side * (sq_d / 2 - 1.0),
                                sz + dz * rng.uniform(-sq_w / 2 + 1, sq_w / 2 - 1) + az * side * (sq_d / 2 - 1.0), head[j] + rng.choice([0, 90, 180]), self.tag)
                    self.occ.mark_rect(sx, sz, head[j], sq_d, sq_w, 0.5)
                return

    def cemetery(self, main, head, j, side, road_w):
        kit, rng = self.kit, self.rng
        if j < 6 or j > len(main) - 6:
            return
        cw, cd = rng.uniform(18, 26), rng.uniform(20, 30)
        dx, dz, ax, az = _dirs(head[j])
        edge = road_w / 2 + 2.6
        cx, cz = main[j, 0] + ax * side * (edge + cd / 2), main[j, 1] + az * side * (edge + cd / 2)
        if not self.occ.rect_free(cx, cz, head[j], cd, cw, 0.0) or float(self.objs.ground(cx, cz)) < 1.5:
            return

        def at(a, dep):
            return main[j, 0] + dx * a + ax * side * (edge + dep), main[j, 1] + dz * a + az * side * (edge + dep)
        wall = kit.stone_wall if rng.random() < 0.5 else kit.wall
        fence(self.objs, wall, at(-cw / 2, 0), at(cw / 2, 0), self.tag, gap_at=cw / 2, gap_w=3.0)
        fence(self.objs, wall, at(-cw / 2, 0), at(-cw / 2, cd), self.tag)
        fence(self.objs, wall, at(cw / 2, 0), at(cw / 2, cd), self.tag)
        fence(self.objs, wall, at(-cw / 2, cd), at(cw / 2, cd), self.tag)
        for row in np.arange(4.0, cd - 3.0, rng.uniform(4.0, 5.2)):
            for a in np.arange(-cw / 2 + 3.0, cw / 2 - 2.5, rng.uniform(2.6, 3.4)):
                if rng.random() < 0.28:
                    continue
                m = kit.one(kit.graves) if (kit.graves and rng.random() < 0.3) else kit.one(kit.stones)
                gx, gz = at(a + rng.normal(0, 0.25), row + rng.normal(0, 0.3))
                put(self.objs, m, gx, gz, head[j] + (0 if side > 0 else 180) + rng.normal(0, 5.0), self.tag)
        if kit.shade:
            gx, gz = at(rng.uniform(-cw / 2 + 3, cw / 2 - 3), cd - 2.5)
            self.objs.add(kit.one(kit.shade), gx, gz, rng.uniform(0, 360), tag=self.tag, sink=0.2)
        self.occ.mark_rect(cx, cz, head[j], cd, cw, 0.5)

    def roadside_specials(self):
        """Bus stop near the middle, fuel station on the way out (towns and cities)."""
        kit, rng = self.kit, self.rng
        if not self.streets:
            return
        main, _ = _resample(self.streets[0][0], 1.0)
        if len(main) < 60:
            return
        tang = np.gradient(main, axis=0)
        head = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
        w = self.streets[0][1]
        fr = np.sqrt(((main - (self.x, self.z)) ** 2).sum(1)) / self.reach
        if kit.busstop:
            cand = np.nonzero((fr > 0.3) & (fr < 0.55))[0]
            for j in (rng.permutation(cand)[:6] if len(cand) else []):
                side = 1 if rng.random() < 0.5 else -1
                m = kit.busstop[0]
                bw, bd = max(Catalog.size(m)[0], Catalog.size(m)[2]), min(Catalog.size(m)[0], Catalog.size(m)[2])
                _, _, ax, az = _dirs(head[j])
                bx, bz = main[j, 0] + ax * side * (w / 2 + 2.6 + bd / 2), main[j, 1] + az * side * (w / 2 + 2.6 + bd / 2)
                if self.occ.rect_free(bx, bz, head[j], bd, bw, 0.0) and float(self.objs.ground(bx, bz)) > 1.2:
                    put_along(self.objs, m, bx, bz, head[j], self.tag)
                    self.occ.mark_rect(bx, bz, head[j], bd, bw, 1.0)
                    break
        if self.kind != "village" and kit.fuel["shed"] and kit.fuel["build"] and (self.kind == "city" or "fuel_station" in self.design["features"]):
            cand = np.nonzero((fr > 0.7) & (fr < 0.92))[0]
            for j in (rng.permutation(cand)[:8] if len(cand) else []):
                if j < 20 or j > len(main) - 20:
                    continue
                side = 1 if rng.random() < 0.5 else -1
                shed, shop = kit.fuel["shed"][0], kit.fuel["build"][0]
                sw, sd = max(Catalog.size(shed)[0], Catalog.size(shed)[2]), min(Catalog.size(shed)[0], Catalog.size(shed)[2])
                dx, dz, ax, az = _dirs(head[j])
                edge = w / 2 + 4.0
                lw, ld = sw + 16.0, sd + 14.0
                cx, cz = main[j, 0] + ax * side * (edge + ld / 2), main[j, 1] + az * side * (edge + ld / 2)
                if not self.occ.rect_free(cx, cz, head[j], ld, lw, 0.0):
                    continue
                sx, sz = main[j, 0] + ax * side * (edge + sd / 2) - dx * 6.0, main[j, 1] + az * side * (edge + sd / 2) - dz * 6.0
                hs = [float(self.objs.ground(sx + ax * a + dx * b, sz + az * a + dz * b)) for a in (-sd / 2, sd / 2) for b in (-sw / 2, sw / 2)]
                if min(hs) < 1.2 or max(hs) - min(hs) > 0.6:
                    continue
                put_along(self.objs, shed, sx, sz, head[j], self.tag)
                put(self.objs, shop, main[j, 0] + ax * side * (edge + sd + 8.0), main[j, 1] + az * side * (edge + sd + 8.0), head[j] + (90 if side > 0 else -90), self.tag)
                for m in (kit.one(kit.bins), kit.one(kit.cars)):
                    if m is not None:
                        put_along(self.objs, m, main[j, 0] + ax * side * (edge + sd / 2) + dx * (sw / 2 + rng.uniform(-1, 3)),
                                  main[j, 1] + az * side * (edge + sd / 2) + dz * (sw / 2 + rng.uniform(-1, 3)), head[j] + rng.normal(0, 12), self.tag)
                self.occ.mark_rect(cx, cz, head[j], ld, lw, 0.5)
                self.placed += 2
                break

    def plots(self):
        rng = self.rng
        order = sorted(self.streets, key=lambda s: not s[2])
        for pts, w, is_main in order:
            path, _ = _resample(pts, 1.0)
            if len(path) < 14:
                continue
            tang = np.gradient(path, axis=0)
            head = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
            for side in (1, -1):
                i = float(rng.uniform(3, 14))
                fails = 0
                while i < len(path) - 6:
                    j0 = int(i)
                    zone = _zone(self.kind, self.frac(path[j0, 0], path[j0, 1]))
                    if self.frac(path[j0, 0], path[j0, 1]) > 1.0:
                        i += 8
                        continue
                    if self.kit.terraces and zone != "outer" and rng.random() < (0.7 if zone == "core" else 0.4):
                        got = self.terrace(path[j0, 0], path[j0, 1], head[j0], side, w, int(rng.integers(3, 8)))
                        if got:
                            i += got + rng.uniform(4, 12)
                            fails = 0
                            continue
                    model, setback, margin, back, fenced, turned, items, trees, gap = self.choose(zone)
                    if model is None:
                        break
                    bw = (min if turned else max)(Catalog.size(model)[0], Catalog.size(model)[2])
                    lw = bw + 2 * margin
                    j = int(min(len(path) - 1, i + lw / 2))
                    got = self.lot(path[j, 0], path[j, 1], head[j], side, w, model, setback, margin, back, fenced, turned, items,
                                   trees + (self.design["greenery"] if trees else 0))
                    if got:
                        self.after_plot(model, path[j, 0], path[j, 1], head[j], side, w, got, zone)
                        i += got + gap / self.design["density"]
                        fails = 0
                        if rng.random() < {"core": 0.03, "inner": 0.07, "outer": 0.14}[zone] / self.design["density"]:
                            i += rng.uniform(10, 30)  # an empty plot now and then
                    else:
                        if model in self.kit.civic:
                            self.civic_todo.insert(0, model)
                        fails += 1
                        i += rng.uniform(2, 5) if fails < 8 else rng.uniform(8, 14)

    def dress_streets(self):
        """Lighting, benches, bins and parked wrecks along the streets."""
        rng, kit = self.rng, self.kit
        n_cars = {"city": 1 / 55.0, "town": 1 / 110.0, "village": 1 / 260.0}[self.kind] * (0.5 + 0.6 * self.design["wear"])
        junk = self.kit.g("garbage_pile1", "garbage_pile2", "garbage_pile3", "garbage_ground_6m", "garbage_groundsq_3m", "misc_tire_big", "misc_pallets1")
        for pts, w, is_main in self.streets:
            path, _ = _resample(pts, 1.0)
            if len(path) < 20:
                continue
            tang = np.gradient(path, axis=0)
            head = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
            side = 1 if rng.random() < 0.5 else -1
            i = int(rng.uniform(6, 20))
            while i < len(path) - 4:
                px, pz, h = path[i, 0], path[i, 1], head[i]
                f = self.frac(px, pz)
                if f > 1.05:
                    i += 20
                    continue
                zone = _zone(self.kind, f)
                _, _, ax, az = _dirs(h)
                use_lamp = kit.lamps and zone != "outer"
                m = kit.one(kit.lamps) if use_lamp else kit.one(kit.poles)
                if m is not None:
                    lx, lz = px + ax * side * (w / 2 + 1.1), pz + az * side * (w / 2 + 1.1)
                    if float(self.objs.ground(lx, lz)) > 1.2:
                        put(self.objs, m, lx, lz, h + (90 if side < 0 else -90), self.tag)
                if use_lamp and rng.random() < 0.6:
                    side = -side
                i += int(rng.uniform(30, 42) if use_lamp else rng.uniform(40, 55))
            # kerb items
            i = int(rng.uniform(4, 30))
            while i < len(path) - 6:
                px, pz, h = path[i, 0], path[i, 1], head[i]
                f = self.frac(px, pz)
                zone = _zone(self.kind, min(f, 0.99))
                dx, dz, ax, az = _dirs(h)
                s = 1 if rng.random() < 0.5 else -1
                if f <= 1.0 and rng.random() < n_cars * 16 and kit.cars and w >= 8:
                    m = kit.one(kit.trucks) if (zone == "outer" and kit.trucks and rng.random() < 0.2) else kit.one(kit.cars)
                    off = w / 2 - 1.5
                    put_along(self.objs, m, px + ax * s * off, pz + az * s * off, h + rng.normal(0, 3.0) + (180 if s < 0 else 0), self.tag)
                elif f <= 1.0 and self.design["wear"] and junk and rng.random() < 0.12 * self.design["wear"]:
                    self.prop(kit.one(junk), px + ax * s * (w / 2 + rng.uniform(1.5, 2.3)), pz + az * s * (w / 2 + rng.uniform(1.5, 2.3)), rng.uniform(0, 360), r=0.6)
                elif f <= 1.0 and self.design["greenery"] == 2 and kit.shade and rng.random() < 0.3:
                    self.tree(kit.one(kit.shade), px + ax * s * (w / 2 + 1.9), pz + az * s * (w / 2 + 1.9))
                elif f <= 1.0 and zone == "core" and rng.random() < 0.5:
                    m = kit.one(kit.benches + kit.bins + kit.street_bits)
                    if m is not None:
                        off = w / 2 + 1.4
                        put_along(self.objs, m, px + ax * s * off, pz + az * s * off, h, self.tag)
                i += int(rng.uniform(12, 20))

    def site(self, lw, ld, lo, hi, main_only=False):
        """Reserve a free rectangle beside a street, between lo and hi of the way out from the centre.
        Returns (at, heading, side) where at(along, depth) gives world coordinates inside it, or None."""
        rng = self.rng
        for pts, w, is_main in (self.streets if not main_only else self.streets[:1]):
            path, _ = _resample(pts, 1.0)
            if len(path) < 30:
                continue
            tang = np.gradient(path, axis=0)
            head = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
            fr = np.sqrt(((path - (self.x, self.z)) ** 2).sum(1)) / self.reach
            cand = np.nonzero((fr >= lo) & (fr <= hi))[0]
            cand = cand[(cand > lw / 2 + 2) & (cand < len(path) - lw / 2 - 2)]
            for j in (rng.permutation(cand)[:10] if len(cand) else []):
                for side in ((1, -1) if rng.random() < 0.5 else (-1, 1)):
                    dx, dz, ax, az = _dirs(head[j])
                    edge = w / 2 + 2.6
                    cx, cz = path[j, 0] + ax * side * (edge + ld / 2), path[j, 1] + az * side * (edge + ld / 2)
                    if not self.occ.rect_free(cx, cz, head[j], ld, lw, 0.0):
                        continue
                    hs = [float(self.objs.ground(cx + ax * a + dx * b, cz + az * a + dz * b)) for a in (-ld / 2, ld / 2) for b in (-lw / 2, lw / 2)]
                    if min(hs) < 1.5 or max(hs) - min(hs) > 1.0:
                        continue
                    self.occ.mark_rect(cx, cz, head[j], ld, lw, 0.4)
                    px, pz, h = path[j, 0], path[j, 1], head[j]

                    def at(a, dep, px=px, pz=pz, dx=dx, dz=dz, ax=ax, az=az, side=side, edge=edge):
                        return px + dx * a + ax * side * (edge + dep), pz + dz * a + az * side * (edge + dep)
                    return at, h, side
        return None

    def features(self):
        """Places that give a town its own character. Which ones a town gets comes from its design."""
        kit, rng, F = self.kit, self.rng, self.design["features"]
        g = kit.g
        if "market" in F and self.kind != "village":
            stalls = g("city_stand_fastfood", "city_stand_grocery", "city_stand_news1", "misc_sunshade", "misc_table_camp", "misc_boxwooden")
            got = self.site(rng.uniform(24, 34), rng.uniform(14, 20), 0.0, 0.35) if stalls else None
            if got:
                at, h, side = got
                for a in np.arange(-10, 11, rng.uniform(6.5, 8.5)):
                    for dep in (4.0, 12.0):
                        if rng.random() < 0.8:
                            m = kit.one(stalls)
                            yaw = self.face_yaw(m, h, side)
                            x, z = at(a + rng.uniform(-1, 1), dep + rng.uniform(-1, 1))
                            put(self.objs, m, x, z, (yaw if yaw is not None else h) + rng.normal(0, 5.0), self.tag)
                for m in (kit.one(kit.bins), kit.one(kit.benches), kit.one(kit.bins)):
                    if m is not None:
                        x, z = at(rng.uniform(-12, 12), rng.uniform(1, 3))
                        put_along(self.objs, m, x, z, h, self.tag)
        if "park" in F and self.kind != "village":
            lw, ld = rng.uniform(30, 44), rng.uniform(24, 34)
            got = self.site(lw, ld, 0.15, 0.6)
            if got:
                at, h, side = got
                play = g("misc_carousel", "misc_sandbox", "misc_seesaw", "misc_carousel_small", "misc_fountain_dry", "statue_general")
                for m in [play[i] for i in rng.permutation(len(play))[:3]]:
                    x, z = at(rng.uniform(-lw / 2 + 5, lw / 2 - 5), rng.uniform(5, ld - 5))
                    put(self.objs, m, x, z, h + rng.uniform(0, 360), self.tag)
                for _ in range(int(rng.integers(5, 10))):
                    x, z = at(rng.uniform(-lw / 2 + 2, lw / 2 - 2), rng.uniform(2, ld - 2))
                    if kit.shade:
                        self.objs.add(kit.one(kit.shade), x, z, rng.uniform(0, 360), scale=rng.uniform(0.8, 1.1), tag=self.tag, sink=0.2)
                for _ in range(int(rng.integers(3, 7))):
                    m = kit.one(kit.benches)
                    if m is not None:
                        x, z = at(rng.uniform(-lw / 2 + 2, lw / 2 - 2), rng.choice([1.5, ld - 1.5]))
                        put_along(self.objs, m, x, z, h, self.tag)
                if kit.wall is not None and rng.random() < 0.6:
                    low = (g("wall_wood3_4") or g("wall_vilvar1_6") or [kit.wall])[0]
                    fence(self.objs, low, at(-lw / 2, 0), at(-lw / 2, ld), self.tag)
                    fence(self.objs, low, at(lw / 2, 0), at(lw / 2, ld), self.tag)
                    fence(self.objs, low, at(-lw / 2, ld), at(lw / 2, ld), self.tag)
        if "allotments" in F:
            lw, ld = rng.uniform(26, 40), rng.uniform(22, 30)
            got = self.site(lw, ld, 0.6, 1.0)
            plots = g("garden_plot", "misc_greenhouse", "misc_polytunnel", "shed_w1", "shed_w4", "shed_m2", "misc_woodreserve", "misc_toilet_dry")
            if got and plots:
                at, h, side = got
                for a in np.arange(-lw / 2 + 4, lw / 2 - 3, 7.5):
                    for dep in np.arange(4, ld - 3, 7.5):
                        if rng.random() < 0.85:
                            x, z = at(a + rng.uniform(-1, 1), dep + rng.uniform(-1, 1))
                            put(self.objs, kit.one(plots), x, z, h + rng.choice([0, 90]) + rng.normal(0, 4), self.tag)
                wall = kit.one(kit.walls) if kit.walls else None
                for a0, b0 in (((-lw / 2, 0), (lw / 2, 0)), ((-lw / 2, 0), (-lw / 2, ld)), ((lw / 2, 0), (lw / 2, ld)), ((-lw / 2, ld), (lw / 2, ld))):
                    fence(self.objs, wall, at(*a0), at(*b0), self.tag, gap_at=lw / 2 if a0[1] == 0 and b0[1] == 0 else None, gap_w=3.0)
        if "checkpoint" in F and self.streets:
            path, _ = _resample(self.streets[0][0], 1.0)
            fr = np.sqrt(((path - (self.x, self.z)) ** 2).sum(1)) / self.reach
            cand = np.nonzero((fr > 0.85) & (fr < 0.98))[0]
            blocks = g("roadblock_cncblocks_long", "roadblock_cncblocks_short", "misc_concreteblock2_stripes", "misc_hedgehog_concrete")
            bags = g("misc_bagfence_3m", "misc_bagfence_corner", "roadblock_bags_long", "mil_guardshed", "roadblock_table", "misc_barrelempty")
            if len(cand) and blocks:
                j = int(cand[int(rng.integers(0, len(cand)))])
                j = int(np.clip(j, 3, len(path) - 4))
                h = math.degrees(math.atan2(path[j + 2, 0] - path[j - 2, 0], path[j + 2, 1] - path[j - 2, 1]))
                dx, dz, ax, az = _dirs(h)
                w = self.streets[0][1]
                for k, off in enumerate((-w / 4, w / 4)):  # staggered blocks: traffic has to weave through
                    put_along(self.objs, kit.one(blocks), path[j, 0] + ax * off + dx * (k * 9.0), path[j, 1] + az * off + dz * (k * 9.0), h + 90, self.tag)
                for sgn in (1, -1):
                    for _ in range(int(rng.integers(2, 5))):
                        self.prop(kit.one(bags), path[j, 0] + ax * sgn * (w / 2 + rng.uniform(2, 6)) + dx * rng.uniform(-4, 12),
                                  path[j, 1] + az * sgn * (w / 2 + rng.uniform(2, 6)) + dz * rng.uniform(-4, 12), h + rng.choice([0, 90]))

    def build(self):
        self.roadside_specials()
        self.church_and_square()
        self.features()
        self.plots()
        self.dress_streets()
        return self.placed


def build_town(objs, cat, occ, loc, pools, roads_laid, rng, style=None, style_walls=()):
    t = Town(objs, cat, occ, loc, pools, roads_laid, rng, style, style_walls)
    n = t.build()
    tpl = t.kit.template
    note = t.kit.theme + (f", modelled on a real {tpl['n']}-building settlement" if tpl else "")
    return n, note, t.has_church


# ---------------------------------------------------------------- dressing for other site types

def dress_site(objs, cat, occ, loc, rng, kind):
    """Working clutter for military, industrial and port sites so they do not look freshly unpacked."""
    g = lambda *s: [cat.by_stem[x] for x in s if x in cat.by_stem]
    x, z, r, tag = loc["x"], loc["z"], loc["radius"], loc["id"]
    if kind == "military":
        bits = g("misc_supplybox1", "misc_supplybox2", "misc_supplybox3", "misc_barrelempty", "misc_gunrack", "roadblock_table",
                 "roadblock_woodencrate", "misc_pallets1", "hbarrier_1m", "misc_bagfence_3m", "misc_bagfence_corner", "misc_tire_big")
        big = g("mil_camonet_side_nato", "mil_camonet_roof_nato", "wreck_ural_chassis_tk", "wreck_uaz_tk", "wreck_btr70_tk",
                "wreck_lr_tk", "misc_bagfence_round", "mil_fortified_nest_small", "misc_razorwire")
        once = g("misc_flagpole", "misc_antenna")
        n_bits, n_big, spread = int(rng.integers(26, 40)), int(rng.integers(5, 9)), 0.62
    elif kind == "port":
        bits = g("misc_pallets1", "misc_pallets2", "misc_pallets3", "misc_barrelempty", "misc_coil", "misc_boxwooden", "misc_tire_big", "misc_boardspack1")
        big = g("container_1a", "container_1b", "container_1c", "container_1d", "misc_gcontainer_big", "wreck_trailer_single_container",
                "misc_pipes", "misc_concretepanels")
        once = g("lamp_ind")
        n_bits, n_big, spread = int(rng.integers(26, 38)), int(rng.integers(10, 18)), 0.75
    elif kind == "airfield":
        bits = g("misc_supplybox1", "misc_supplybox2", "misc_barrelempty", "misc_pallets1", "misc_pallets2", "misc_tire_big", "misc_boxwooden",
                 "misc_concreteblock2_stripes", "misc_weldingtrolley_01")
        big = g("misc_gcontainer_big", "container_1a", "container_1c", "wreck_mtvr_fuel", "wreck_truck01_aban1_cistern", "wreck_uaz_tk",
                "mil_camonet_side_nato", "misc_concretepanels", "wreck_ka137")
        once = g("misc_antenna", "misc_flagpole", "lamp_ind", "lamp_ind", "misc_spotlight")
        n_bits, n_big, spread = int(rng.integers(18, 28)), int(rng.integers(6, 10)), 0.42
    else:
        bits = g("misc_pallets1", "misc_pallets2", "misc_pallets3", "misc_barrelempty", "misc_coil", "misc_tire_big", "misc_boardspack1",
                 "misc_boardspack2", "misc_cinderblocks", "misc_weldingtrolley_01", "garbage_container")
        big = g("misc_pipes", "misc_pipes_2", "misc_concretepanels", "misc_concretepipe", "misc_timbers1", "misc_timbers2", "misc_tirepile_group",
                "misc_gcontainer_big", "wreck_truck01_aban1_cistern", "wreck_trailer_single_container", "misc_scaffolding")
        once = g("lamp_ind", "lamp_ind")
        n_bits, n_big, spread = int(rng.integers(28, 42)), int(rng.integers(8, 14)), 0.75
    base = rng.uniform(0, 90)
    made = 0

    def drop(m, near=None, rad=None):
        nonlocal made
        if m is None:
            return None
        w, _, d = Catalog.size(m)
        for _ in range(10):
            if near is None:
                a, dist = rng.uniform(0, 2 * math.pi), r * spread * math.sqrt(rng.random())
                px, pz = x + math.sin(a) * dist, z + math.cos(a) * dist
            else:
                a, dist = rng.uniform(0, 2 * math.pi), rng.uniform(1.5, rad)
                px, pz = near[0] + math.sin(a) * dist, near[1] + math.cos(a) * dist
            rr = max(w, d) / 2
            if occ.taken(px, pz, rr + 0.4) or float(objs.ground(px, pz)) < 1.2:
                continue
            put(objs, m, px, pz, base + rng.choice([0, 90, 180, 270]) + rng.normal(0, 7.0), tag)
            occ.mark_disc(px, pz, rr + 0.3)
            made += 1
            return px, pz
        return None
    if kind in ("industrial", "port"):
        # an uneven perimeter fence, left open wherever a road or building is in the way (those become the gates)
        panel = (g("wall_indfnc_9") or g("wall_tincom_9") or g("wall_fen1_5") or [None])[0]
        k = int(rng.integers(6, 9))
        ring = [(x + math.sin(2 * math.pi * i / k + base) * r * rng.uniform(0.78, 0.97), z + math.cos(2 * math.pi * i / k + base) * r * rng.uniform(0.78, 0.97)) for i in range(k)]
        for a0, b0 in zip(ring, ring[1:] + ring[:1]):
            made += fence(objs, panel, a0, b0, tag, occ=occ)
    if kind in ("military", "airfield"):
        # vehicle park: a short line of vehicles parked side by side
        park = g("wreck_ural_chassis_tk", "wreck_uaz_tk", "wreck_lr_tk", "wreck_mtvr_water", "wreck_m113_tk", "wreck_bmp1_tk")
        if park:
            a, dist = rng.uniform(0, 2 * math.pi), r * spread * 0.6
            sx, sz = x + math.sin(a) * dist, z + math.cos(a) * dist
            dxp, dzp, axp, azp = _dirs(base)
            for i in range(int(rng.integers(3, 6))):
                m = park[int(rng.integers(0, len(park)))]
                qx, qz = sx + axp * i * 4.6, sz + azp * i * 4.6
                if not occ.taken(qx, qz, 3.0) and float(objs.ground(qx, qz)) > 1.2:
                    put_along(objs, m, qx, qz, base + rng.normal(0, 2.0), tag)
                    occ.mark_disc(qx, qz, 3.0)
                    made += 1
    anchors = []
    for _ in range(n_big):
        p = drop(big[int(rng.integers(0, len(big)))] if big else None)
        if p:
            anchors.append(p)
    for m in once:
        drop(m)
    for _ in range(n_bits):  # small things gather in groups beside the big ones, not evenly spread
        m = bits[int(rng.integers(0, len(bits)))] if bits else None
        if anchors and rng.random() < 0.75:
            drop(m, anchors[int(rng.integers(0, len(anchors)))], 7.0)
        else:
            drop(m)
    return made
