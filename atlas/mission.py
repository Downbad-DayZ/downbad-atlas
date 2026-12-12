"""A full server mission for a map Atlas built: loot economy, player spawns, vehicles and other events, infected and
animal territories, loot zones and weather.

The map-independent files (what loot exists, how much of it, what spawns on what) are Bohemia's own Chernarus
economy, taken from the DayZ Server installed on this PC or, failing that, downloaded from Bohemia's public
DayZ-Central-Economy repository. Atlas does not ship them. Everything that depends on the land is written fresh
from the map itself: where players, vehicles, crashes, infected and animals appear, and which loot zone each part
of the map is.
"""
import json
import math
import os
import re
import shutil
import struct

import numpy as np

from .noise import slope_deg, distance_cells

REPO_RAW = "https://raw.githubusercontent.com/BohemiaInteractive/DayZ-Central-Economy/master/dayzOffline.chernarusplus/"
# files that do not depend on the map and are used as they are
SHARED = ["init.c", "cfgeconomycore.xml", "cfgenvironment.xml", "cfgeventgroups.xml", "cfggameplay.json",
          "cfglimitsdefinition.xml", "cfglimitsdefinitionuser.xml", "cfgrandompresets.xml", "cfgspawnabletypes.xml",
          "cfgweather.xml", "cfgIgnoreList.xml", "mapclusterproto.xml", "mapgroupproto.xml",
          "db/economy.xml", "db/events.xml", "db/globals.xml", "db/messages.xml", "db/types.xml"]
OPTIONAL = {"cfgIgnoreList.xml", "cfglimitsdefinitionuser.xml", "cfggameplay.json", "mapclusterproto.xml"}
ENV = ["bear", "cattle", "domestic_animals", "fox", "hare", "hen", "pig", "red_deer", "roe_deer", "sheep_goat",
       "wild_boar", "wolf"]

USAGE = ["Military", "Police", "Medic", "Firefighter", "Industrial", "Farm", "Coast", "Town", "Village", "Hunting",
         "Office", "School", "Prison", "Lunapark", "SeasonalEvent", "ContaminatedArea", "Historical"]
# what each kind of lot is, for loot and infected.  (usage names, infected zone names in order of preference,
# infected per zone (min, max), lowest loot tier)
KIND = {
    "city": (("Town", "Police", "Medic", "Firefighter", "Office", "School"), ("InfectedCity", "InfectedCityTier1", "InfectedVillage"), (10, 16), 1),
    "town": (("Town", "Village", "Police", "Medic"), ("InfectedCity", "InfectedCityTier1", "InfectedVillage"), (7, 12), 1),
    "village": (("Village",), ("InfectedVillage", "InfectedVillageTier1"), (4, 8), 1),
    "farm": (("Farm",), ("InfectedVillage", "InfectedVillageTier1", "InfectedSolitude"), (2, 4), 1),
    "port": (("Industrial", "Coast"), ("InfectedIndustrial", "InfectedVillage"), (4, 8), 1),
    "industrial": (("Industrial",), ("InfectedIndustrial", "InfectedVillage"), (4, 8), 2),
    "airfield": (("Military", "Industrial"), ("InfectedArmy", "InfectedArmyHard"), (8, 14), 3),
    "military": (("Military",), ("InfectedArmy", "InfectedArmyHard"), (6, 12), 3),
    "military_fob": (("Military",), ("InfectedArmy",), (4, 8), 3),
    "military_base": (("Military",), ("InfectedArmy", "InfectedArmyHard"), (8, 14), 4),
    "roadside": (("Town", "Police"), ("InfectedSolitude", "InfectedVillage"), (1, 3), 1),
    "outpost": (("Military", "Hunting"), ("InfectedArmy", "InfectedSolitude"), (2, 4), 3),
    "landmark": (("Historical", "Hunting"), ("InfectedSolitude", "InfectedVillage"), (1, 3), 2),
    "castle": (("Historical", "Hunting"), ("InfectedSolitude", "InfectedVillage"), (2, 4), 2),
    "camp": (("Hunting",), ("InfectedSolitude", "InfectedVillage"), (1, 2), 2),
    "fuel": (("Industrial", "Town"), ("InfectedSolitude", "InfectedVillage"), (1, 3), 1),
}
VEHICLES = ["VehicleCivilianSedan", "VehicleHatchback02", "VehicleOffroadHatchback", "VehicleSedan02",
            "VehicleTruck01", "VehicleOffroad02"]


# ------------------------------------------------------------------ the shared files
def _server_templates():
    from .build import _steam_libraries
    out = []
    for lib in _steam_libraries():
        for name in ("DayZServer", "DayZ Server"):
            d = os.path.join(lib, "steamapps", "common", name, "mpmissions", "dayzOffline.chernarusplus")
            if os.path.isfile(os.path.join(d, "db", "types.xml")):
                out.append(d)
    return out


def find_template(settings, cache_dir, log=lambda m: None):
    """Folder holding Bohemia's Chernarus mission files. Looks in Settings, then the DayZ Server on this PC, then
    a copy downloaded earlier; downloads the files when none is found."""
    given = (settings.get("mission_template") or os.environ.get("ATLAS_MISSION_TEMPLATE") or "").strip().strip('"')
    for d in [given] + _server_templates():
        if d and os.path.isfile(os.path.join(d, "db", "types.xml")) and os.path.isfile(os.path.join(d, "mapgroupproto.xml")):
            return d
    d = os.path.join(cache_dir, "mission_template")
    need = [f for f in SHARED if f not in OPTIONAL] + ["env/zombie_territories.xml"]
    if all(os.path.isfile(os.path.join(d, *f.split("/"))) for f in need):
        return d
    import urllib.request
    log("Server mission: DayZ Server is not installed on this PC, so the standard economy files are being "
        "downloaded from Bohemia's public repository (about 3 MB, once).")
    for f in SHARED + ["env/zombie_territories.xml"] + [f"env/{e}_territories.xml" for e in ENV]:
        dest = os.path.join(d, *f.split("/"))
        if os.path.isfile(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            req = urllib.request.Request(REPO_RAW + f, headers={"User-Agent": "DownBadAtlas (map building tool)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            with open(dest + ".part", "wb") as fh:
                fh.write(data)
            os.replace(dest + ".part", dest)
        except Exception as e:
            if f in OPTIONAL or f.startswith("env/"):
                continue
            raise RuntimeError(f"The economy file {f} could not be downloaded ({e}). Install DayZ Server from Steam "
                               "(Library, Tools), or check the internet connection, then update the map again.")
    return d


# ------------------------------------------------------------------ reading the land
class Land:
    def __init__(self, h, size_m):
        self.h = np.asarray(h, dtype=np.float32)
        self.n = self.h.shape[0]
        self.size = float(size_m)
        self.cell = self.size / self.n
        self.land = self.h > 0.3
        self.slope = slope_deg(self.h, self.cell)
        self.to_sea = distance_cells(~self.land, 64) * self.cell     # metres from each land cell to water (capped)
        self.to_land = distance_cells(self.land, 64) * self.cell     # metres from each water cell to land (capped)
        # how far inland, uncapped, worked out on a coarser grid (only used to rank the interior into loot tiers)
        k = max(1, self.n // 512)
        coarse = distance_cells(~self.land[::k, ::k], 400).astype(np.float32) * self.cell * k
        self.inland = np.repeat(np.repeat(coarse, k, axis=0), k, axis=1)[:self.n, :self.n]
        if self.inland.shape != self.h.shape:
            self.inland = np.pad(self.inland, ((0, self.n - self.inland.shape[0]), (0, self.n - self.inland.shape[1])), mode="edge")

    def cell_of(self, x, z):
        gx = int(np.clip(round(x / self.cell), 0, self.n - 1))
        gy = int(np.clip(round(self.n - 1 - z / self.cell), 0, self.n - 1))
        return gy, gx

    def world(self, gy, gx):
        return float(gx * self.cell), float((self.n - 1 - gy) * self.cell)

    def height(self, x, z):
        gy, gx = self.cell_of(x, z)
        return float(self.h[gy, gx])


def _spread(cands, count, min_gap, rng, avoid=(), avoid_gap=0.0):
    """Pick up to `count` of the candidate (x, z) points, none closer than min_gap to another or avoid_gap to `avoid`."""
    if len(cands) == 0:
        return []
    order = rng.permutation(len(cands))
    out = []
    av = np.asarray(avoid, dtype=np.float64).reshape(-1, 2) if len(avoid) else np.zeros((0, 2))
    for i in order:
        p = cands[i]
        if len(av) and avoid_gap > 0 and float(np.min(np.hypot(av[:, 0] - p[0], av[:, 1] - p[1]))) < avoid_gap:
            continue
        if out and float(np.min(np.hypot(np.asarray(out)[:, 0] - p[0], np.asarray(out)[:, 1] - p[1]))) < min_gap:
            continue
        out.append((float(p[0]), float(p[1])))
        if len(out) >= count:
            break
    return out


def _points(land, mask, step=1):
    ys, xs = np.nonzero(mask[::step, ::step])
    return np.stack([xs * step * land.cell, (land.n - 1 - ys * step) * land.cell], axis=1) if len(ys) else np.zeros((0, 2))


def _sites(lots, locs):
    """One list of places from the island plan's lots and the user's own locations: (kind, x, z, radius, name)."""
    out = []
    for t in lots or []:
        out.append((str(t.get("type")), float(t["x"]), float(t["z"]), float(t.get("r") or 60.0), str(t.get("label") or t.get("id") or "")))
    for l in locs or []:
        if "x" in l and "z" in l:
            out.append((str(l.get("type")), float(l["x"]), float(l["z"]), float(l.get("radius") or l.get("radius_m") or 120.0), str(l.get("name") or "")))
    return out


# ------------------------------------------------------------------ the files that depend on the map
def area_flags(path, land, sites, high_bump=False):
    """areaflags.map: for every 3.75 m of a 4096 grid, what kind of place it is (usage) and how deep into the
    map it is (tier). Layout read from Bohemia's own files: six 32-bit numbers (grid width and height, world width
    and height, 32, 0), then one 32-bit usage value per cell, then one 8-bit tier value per cell, rows from the
    south edge northwards."""
    n = land.n
    usage = np.zeros((n, n), np.uint32)
    bit = {u: np.uint32(1 << i) for i, u in enumerate(USAGE)}
    coast = land.land & (land.to_sea < 160.0) & (land.h < 14.0)
    usage[coast] |= bit["Coast"]
    # tiers by how far inland a place is: the shore is tier 1, the deep interior tier 4
    tier = np.zeros((n, n), np.uint8)
    d = land.inland[land.land]
    if d.size:
        q = np.quantile(d, [0.38, 0.68, 0.9])
        t = 1 + (land.inland > q[0]).astype(np.uint8) + (land.inland > q[1]) + (land.inland > q[2])
        if high_bump:
            # a region plan's map: the high, remote ground is a step harder as well (mountains, ridges)
            top = max(float(np.percentile(land.h[land.land], 99)), 1.0)
            t = np.minimum(4, t + (land.h > top * 0.6).astype(np.uint8))
        tier[land.land] = (1 << (t[land.land] - 1)).astype(np.uint8)
    yy, xx = np.mgrid[0:n, 0:n]
    wx, wz = xx * land.cell, (n - 1 - yy) * land.cell
    near_site = np.zeros((n, n), bool)
    for kind, x, z, r, _ in sites:
        use, _, _, low = KIND.get(kind, (("Village",), (), (0, 0), 1))
        m = np.hypot(wx - x, wz - z) <= r * 1.25
        for u in use:
            usage[m] |= bit[u]
        near_site |= np.hypot(wx - x, wz - z) <= r + 350.0
        if low > 1:      # military and the like are never bottom-tier loot, wherever they stand
            cur = tier[m]
            floor_ = np.uint8(1 << (low - 1))
            tier[m] = np.where((cur < floor_) & (cur > 0), floor_, cur)
    usage[land.land & ~near_site] |= bit["Hunting"]
    G = 4096
    idx = (np.arange(G) * n // G).clip(0, n - 1)
    rows = (n - 1 - idx)                                   # file row 0 is the south edge
    with open(path, "wb") as f:
        f.write(struct.pack("<6I", G, G, int(round(land.size)), int(round(land.size)), 32, 0))
        f.write(np.ascontiguousarray(usage[rows][:, idx]).astype("<u4").tobytes())
        f.write(np.ascontiguousarray(tier[rows][:, idx]).astype(np.uint8).tobytes())
    return int((usage > 0).sum())


# ------------------------------------------------------------------ the project for Bohemia's economy editor
_CE_COLOR = {"valueFlg_Tier1": 2041768959, "valueFlg_Tier2": 3844369007, "valueFlg_Tier3": 2387816959,
             "valueFlg_Tier4": 4293240065, "valueFlg_Unique": 1727266560, "Coast": 4280051624, "Farm": 3244378930,
             "Firefighter": 2336410443, "Hunting": 2338992993, "Industrial": 2999919256, "Medic": 2605949096,
             "Military": 1220870144, "Office": 3429221818, "Police": 2018331981, "Prison": 4278190080,
             "School": 2015448659, "Town": 2026950694, "Village": 2612958014, "Lunapark": 2612940979,
             "ContaminatedArea": 1960902469, "Historical": 2035613696, "SeasonalEvent": 2030000000}


def _tga_mask(path, mask):
    """A black and white layer picture the way the economy editor saves them: 8-bit grey, packed in runs, top row
    first, white where the layer is painted."""
    m = np.ascontiguousarray(mask, dtype=bool)
    hgt, wid = m.shape
    flat = m.ravel()
    change = np.ones(flat.size, bool)
    change[1:] = flat[1:] != flat[:-1]
    change[::wid] = True                                   # a run never carries over to the next row
    starts = np.flatnonzero(change)
    lens = np.diff(np.append(starts, flat.size))
    vals = np.where(flat[starts], 255, 0).astype(np.uint8)
    full, rest = lens // 128, lens % 128
    per = full + (rest > 0)
    v = np.repeat(vals, per)
    head = np.full(v.size, 0xFF, np.uint8)
    last = np.cumsum(per) - 1
    has = rest > 0
    head[last[has]] = (0x80 | (rest[has] - 1)).astype(np.uint8)
    body = np.empty(v.size * 2, np.uint8)
    body[0::2], body[1::2] = head, v
    with open(path, "wb") as f:
        f.write(struct.pack("<BBBHHBHHHHBB", 0, 0, 11, 0, 0, 0, 0, 0, wid, hgt, 8, 0x20))
        f.write(body.tobytes())


def write_ce_project(out_dir, cls, mission_dir, size_m, picture=None, sea=None, log=lambda m: None):
    """A project for the Central Economy tool in DayZ Tools, made from the server mission just written, in the
    same layout as Bohemia's own ChernarusPlus project: <map>.xml, map.png, map\\<map>.map, a layers folder with
    one picture per loot tier and per kind of place, and territoryTypes with the infected and animal zones.
    Open <map>.xml in the tool; what it exports goes back into the mission folder."""
    import xml.etree.ElementTree as ET
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None          # the satellite picture is far larger than Pillow's default limit
    d = os.path.join(out_dir, "CETool", cls)
    for sub in ("layers", "map", "territoryTypes"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    src = os.path.join(mission_dir, "areaflags.map")
    with open(src, "rb") as f:
        gw, gh, ww, wh, bits, _ = struct.unpack("<6I", f.read(24))
        usage = np.frombuffer(f.read(gw * gh * 4), "<u4").reshape(gh, gw)[::-1]    # the file starts at the south edge
        tier = np.frombuffer(f.read(gw * gh), np.uint8).reshape(gh, gw)[::-1]
    shutil.copyfile(src, os.path.join(d, "map", cls + ".map"))
    layers = []                                            # (name, usage flag, tier flag, colour, shown)
    if sea is not None:
        idx = (np.arange(gw) * sea.shape[0] // gw).clip(0, sea.shape[0] - 1)
        _tga_mask(os.path.join(d, "layers", "water-sea.tga"), np.asarray(sea, bool)[idx][:, idx])
        layers.append(("water-sea", 0, 0, 2131585006, 0))
    for i, nm in enumerate(("Tier1", "Tier2", "Tier3", "Tier4", "Unique")):
        name = "valueFlg_" + nm
        _tga_mask(os.path.join(d, "layers", name + ".tga"), (tier & (1 << i)) > 0)
        layers.append((name, 0, 1 << i, _CE_COLOR[name], 1 if i < 4 else 0))
    for i, u in enumerate(USAGE):
        name = "usgFlg_Paint-" + ("Contamination" if u == "ContaminatedArea" else u)
        _tga_mask(os.path.join(d, "layers", name + ".tga"), (usage & np.uint32(1 << i)) > 0)
        layers.append((name, 1 << i, 0, _CE_COLOR.get(u, 2030000000), 0))
    # the background picture
    bg = os.path.join(d, "map.png")
    done = False
    if picture and os.path.isfile(picture):
        try:
            Image.open(picture).convert("RGB").resize((2048, 2048), Image.LANCZOS).save(bg)
            done = True
        except Exception:
            done = False
    if not done:
        land = (tier > 0) if sea is None else ~np.asarray(sea, bool)[idx][:, idx]
        rgb = np.where(land[..., None], np.array([96, 120, 80], np.uint8), np.array([52, 78, 104], np.uint8)).astype(np.uint8)
        Image.fromarray(rgb, "RGB").resize((2048, 2048), Image.BILINEAR).save(bg)
    # territories: the mission's own files, and the same zones inside the project file
    q = lambda t: str(t).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
    terr, zones_total = "", 0
    env = os.path.join(mission_dir, "env")
    for fn in sorted(os.listdir(env)) if os.path.isdir(env) else []:
        if not fn.lower().endswith("_territories.xml"):
            continue
        shutil.copyfile(os.path.join(env, fn), os.path.join(d, "territoryTypes", fn))
        try:
            root = ET.parse(os.path.join(env, fn)).getroot()
        except ET.ParseError:
            continue
        terr += f'        <territory-type name="{q(fn[:-4])}">\n'
        for k, t in enumerate(root.iter("territory")):
            terr += f'            <territory name="{k + 1:02d}" visible="0" color="{q(t.get("color") or 4294945280)}">\n'
            for z in t.iter("zone"):
                a = z.attrib
                terr += ('                <zone name="{}" smin="{}" smax="{}" dmin="{}" dmax="{}" x="{}" z="{}" r="{}" d="2"/>\n'
                         .format(*(q(a.get(key, "0")) for key in ("name", "smin", "smax", "dmin", "dmax", "x", "z", "r"))))
                zones_total += 1
            terr += "            </territory>\n"
        terr += "        </territory-type>\n"
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<!--DayZ CE tool project file-->\n<zg-config>\n    <!--GUI props-->\n'
           '    <selected row="0"/>\n    <global>\n        <background file="map.png" rgba="16777215"/>\n'
           f'        <layer size="{gw}"/>\n        <world size="{ww}"/>\n    </global>\n    <areas>\n        <usages>\n'
           + "".join(f'            <usage name="{u}"/>\n' for u in USAGE)
           + "        </usages>\n        <values>\n"
           + "".join(f'            <value name="{v}"/>\n' for v in ("Tier1", "Tier2", "Tier3", "Tier4", "Unique"))
           + '        </values>\n    </areas>\n    <brush color="4294967040" outline="0" outline_color="2" outline_width="1" size="250"/>\n'
           '    <!--Layers-->\n    <layers>\n'
           + "".join(f'        <layer usage_flags="{uf}" value_flags="{vf}" color="{c}" visible="{vis}" name="{nm}"/>\n'
                     for nm, uf, vf, c, vis in layers)
           + "    </layers>\n\n    <!--Territories-->\n    <territory-type-list>\n" + terr + "    </territory-type-list>\n</zg-config>\n")
    with open(os.path.join(d, cls + ".xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(xml)
    log(f"Economy editor project written to {d}: {len(layers)} layers and {zones_total} infected and animal zones. "
        f"Open {cls}.xml in the CE tool of DayZ Tools.")
    return d


def player_spawns(path, land, sites, rng):
    military = [(x, z) for k, x, z, r, _ in sites if k in ("military", "military_base", "military_fob", "airfield", "outpost")]
    shore = land.land & (land.h > 1.2) & (land.h < 14.0) & (land.slope < 11.0) & (land.to_sea < 260.0) & (land.to_sea > 12.0)
    cands = _points(land, shore, 2)
    if len(cands) < 12:      # no sea: start people round the edge of the map on walkable ground
        edge = land.land & (land.slope < 11.0)
        m = int(land.n * 0.12)
        edge[m:-m, m:-m] = False
        cands = _points(land, edge, 2)
    if len(cands) < 4:
        cands = _points(land, land.land & (land.slope < 14.0), 3)
    gap = max(350.0, land.size / 9.0)
    heads = _spread(cands, 14, gap, rng, military, 450.0) or _spread(cands, 14, gap / 2, rng)
    groups = []
    for i, (x, z) in enumerate(heads):
        near = cands[np.hypot(cands[:, 0] - x, cands[:, 1] - z) < 170.0]
        pts = [(x, z)] + _spread(near, 4, 35.0, rng, [(x, z)], 35.0)
        groups.append((f"Shore{i + 1:02d}", pts))
    if not groups:
        raise RuntimeError("No walkable ground was found for players to start on.")
    def block(tag, life, counter):
        g = "\n".join(f'            <group name="{nm}">\n' + "\n".join(f'                <pos x="{x:.1f}" z="{z:.1f}" />' for x, z in pts)
                      + "\n            </group>" for nm, pts in groups)
        return f"""    <{tag}>
        <spawn_params>
            <min_dist_infected>30</min_dist_infected>
            <max_dist_infected>70</max_dist_infected>
            <min_dist_player>65</min_dist_player>
            <max_dist_player>150</max_dist_player>
            <min_dist_static>0</min_dist_static>
            <max_dist_static>2</max_dist_static>
        </spawn_params>
        <generator_params>
            <grid_density>4</grid_density>
            <grid_width>200</grid_width>
            <grid_height>200</grid_height>
            <min_dist_static>0</min_dist_static>
            <max_dist_static>2</max_dist_static>
            <min_steepness>-45</min_steepness>
            <max_steepness>45</max_steepness>
        </generator_params>
        <group_params>
            <enablegroups>true</enablegroups>
            <groups_as_regular>true</groups_as_regular>
            <lifetime>{life}</lifetime>
            <counter>{counter}</counter>
        </group_params>
        <generator_posbubbles>
{g}
        </generator_posbubbles>
    </{tag}>"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n<playerspawnpoints>\n'
                + block("fresh", 120, 2) + "\n" + block("hop", 360, 1) + "\n" + block("travel", 360, 1) + "\n</playerspawnpoints>\n")
    return sum(len(p) for _, p in groups), len(groups)


def _road_spots(roads, every, side, rng):
    """Points beside the roads with the direction of travel: [(x, z, heading degrees)]."""
    out = []
    for item in roads or []:
        pts = item[1] if (isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str)) else item
        try:
            p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        except (ValueError, TypeError):
            continue
        if len(p) < 2:
            continue
        seg = np.hypot(*(p[1:] - p[:-1]).T)
        run = float(rng.uniform(0.2, 0.8) * every)
        for (a, b), L in zip(zip(p[:-1], p[1:]), seg):
            while L > 1e-6 and run <= L:
                t = run / L
                dx, dz = (b - a) / L
                s = side * (1 if rng.random() < 0.5 else -1)
                out.append((float(a[0] + (b[0] - a[0]) * t - dz * s), float(a[1] + (b[1] - a[1]) * t + dx * s),
                            float((math.degrees(math.atan2(dx, dz)) + (0 if rng.random() < 0.5 else 180)) % 360)))
                run += every
            run -= L
    return out


def event_spawns(path, land, sites, roads, events, rng):
    """cfgeventspawns.xml: where vehicles, boats, crashed helicopters and police wrecks may appear."""
    made = {}
    xy = [(x, z) for _, x, z, _, _ in sites]
    spots = [s for s in _road_spots(roads, 55.0, 5.5, rng) if land.height(s[0], s[1]) > 0.8 and land.slope[land.cell_of(s[0], s[1])] < 9.0]
    if len(spots) < 30:      # no road network to go by: park things at the edges of the places instead
        for _, x, z, r, _ in sites:
            for _k in range(4):
                a = rng.uniform(0, 2 * math.pi)
                px, pz = x + math.cos(a) * r * 0.8, z + math.sin(a) * r * 0.8
                if land.height(px, pz) > 0.8:
                    spots.append((px, pz, float(rng.uniform(0, 360))))
    sp = np.asarray([(s[0], s[1]) for s in spots]).reshape(-1, 2)
    hdg = {(round(s[0], 1), round(s[1], 1)): s[2] for s in spots}
    used = []
    for name in VEHICLES:
        if name not in events or not len(sp):
            continue
        pick = _spread(sp, 26, 110.0, rng, used, 30.0)
        used += pick
        made[name] = [(x, z, hdg.get((round(x, 1), round(z, 1)), 0.0)) for x, z in pick]
    if "StaticPoliceCar" in events and len(sp):
        towns = [(x, z) for k, x, z, _, _ in sites if k in ("city", "town", "village", "roadside")]
        near = sp[[bool(towns) and min(math.hypot(x - a, z - b) for a, b in towns) < 420.0 for x, z in sp]] if towns else sp
        made["StaticPoliceCar"] = [(x, z, hdg.get((round(x, 1), round(z, 1)), 0.0)) for x, z in _spread(near, 16, 180.0, rng, used, 25.0)]
    if "StaticHeliCrash" in events:
        open_ = land.land & (land.h > 3.0) & (land.slope < 7.0) & (land.to_sea > 120.0)
        cr = _spread(_points(land, open_, 2), 40, max(260.0, land.size / 22.0), rng, xy, 260.0)
        made["StaticHeliCrash"] = [(x, z, float(rng.uniform(0, 360))) for x, z in cr]
    if "VehicleBoat" in events:
        water = (~land.land) & (land.h < -1.6) & (land.to_land > 14.0) & (land.to_land < 60.0)
        made["VehicleBoat"] = [(x, z, float(rng.uniform(0, 360))) for x, z in _spread(_points(land, water, 2), 24, max(220.0, land.size / 30.0), rng)]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n<eventposdef>\n')
        for name, pts in made.items():
            f.write(f'\t<event name="{name}">\n' + "".join(f'\t\t<pos x="{x:.2f}" z="{z:.2f}" a="{a:.1f}" />\n' for x, z, a in pts) + "\t</event>\n")
        f.write("</eventposdef>\n")
    return {k: len(v) for k, v in made.items()}


def _zone_names(template, name):
    try:
        with open(os.path.join(template, "env", name + "_territories.xml"), encoding="utf-8", errors="ignore") as f:
            return list(dict.fromkeys(re.findall(r'zone name="([^"]+)"', f.read())))
    except OSError:
        return []


def _territory_file(path, territories):
    """territories: [[(zone, dmin, dmax, x, z, r), ...], ...]"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<territory-type>\n')
        for i, zones in enumerate(territories):
            color = 0xFF000000 | ((i * 2654435761) & 0xFFFFFF)
            f.write(f'    <territory color="{color}">\n')
            for nm, dmin, dmax, x, z, r in zones:
                f.write(f'        <zone name="{nm}" smin="0" smax="0" dmin="{dmin}" dmax="{dmax}" x="{x:.1f}" z="{z:.1f}" r="{r:.1f}"/>\n')
            f.write("    </territory>\n")
        f.write("</territory-type>\n")


def infected(path, sites, events):
    by = {}
    for kind, x, z, r, _ in sites:
        _, prefs, (lo, hi), _ = KIND.get(kind, ((), ("InfectedVillage", "InfectedSolitude"), (2, 4), 1))
        name = next((p for p in prefs if p in events), None)
        if not name:
            continue
        big = max(1, int(round(r / 110.0)))            # a large place gets several overlapping zones
        for i in range(big):
            a = 2 * math.pi * i / big
            off = 0.0 if big == 1 else r * 0.45
            by.setdefault(name, []).append((name, lo, hi, x + math.cos(a) * off, z + math.sin(a) * off, max(35.0, min(r * 0.7, 110.0))))
    _territory_file(path, list(by.values()))
    return sum(len(v) for v in by.values())


def animals(mission_dir, template, land, sites, rng):
    """One territory file per kind of animal. Wild herds live away from people, farm animals at the farms."""
    xy = [(x, z) for _, x, z, _, _ in sites]
    wild = land.land & (land.h > 2.0) & (land.slope < 22.0) & (land.to_sea > 60.0)
    wild_pts = _points(land, wild, 3)
    water_pts = _points(land, (~land.land) & (land.to_land < 25.0), 3)
    farms = [(x, z, r) for k, x, z, r, _ in sites if k in ("farm", "village")]
    km2 = float(land.land.sum()) * land.cell * land.cell / 1e6
    per100 = dict(red_deer=10, roe_deer=10, wild_boar=8, wolf=5, bear=3, fox=8, hare=12)
    made = {}
    os.makedirs(os.path.join(mission_dir, "env"), exist_ok=True)
    for name in ENV:
        names = _zone_names(template, name)
        graze = next((z_ for z_ in names if z_ in ("Graze", "HuntingGround")), names[0] if names else "Graze")
        rest = "Rest" if "Rest" in names else None
        water = "Water" if "Water" in names else None
        terr = []
        if name in per100:
            count = max(2, int(round(per100[name] * km2 / 100.0)))
            for hx, hz in _spread(wild_pts, count, max(300.0, land.size / 16.0), rng, xy, 280.0):
                near = wild_pts[np.hypot(wild_pts[:, 0] - hx, wild_pts[:, 1] - hz) < 420.0]
                zones = [(graze, 0, 0, x, z, float(rng.uniform(60, 110))) for x, z in [(hx, hz)] + _spread(near, 2, 150.0, rng, [(hx, hz)], 150.0)]
                if rest:
                    zones += [(rest, 0, 0, x, z, float(rng.uniform(40, 70))) for x, z in _spread(near, 1, 0.0, rng, [(hx, hz)], 120.0)]
                if water and len(water_pts):
                    j = int(np.argmin(np.hypot(water_pts[:, 0] - hx, water_pts[:, 1] - hz)))
                    if math.hypot(water_pts[j, 0] - hx, water_pts[j, 1] - hz) < 1500.0:
                        zones.append((water, 0, 0, float(water_pts[j, 0]), float(water_pts[j, 1]), 60.0))
                terr.append(zones)
        else:   # cattle, sheep and goats, pigs, hens, other farm animals
            share = dict(hen=0.8, cattle=0.5, sheep_goat=0.4, pig=0.35, domestic_animals=0.3).get(name, 0.3)
            for x, z, r in farms:
                if rng.random() > share:
                    continue
                a = rng.uniform(0, 2 * math.pi)
                gx_, gz_ = x + math.cos(a) * (r + 40.0), z + math.sin(a) * (r + 40.0)
                if land.height(gx_, gz_) < 1.0:
                    gx_, gz_ = x, z
                zones = [(graze, 0, 0, gx_, gz_, 55.0)]
                if rest:
                    zones.append((rest, 0, 0, x, z, 35.0))
                terr.append(zones)
        _territory_file(os.path.join(mission_dir, "env", name + "_territories.xml"), terr)
        made[name] = len(terr)
    return made


def add_pack_loot(mission_dir, buildings, log=lambda m: None):
    """Buildings from DownBad model packs bring their own loot places: they are added to the mission's
    mapgroupproto.xml, so the economy knows them. Returns the number of groups added."""
    from . import packs as _packs
    used = {str(b[0]).replace("/", "\\").split("\\")[0].lower() for b in buildings or []} & set(_packs.tops())
    path = os.path.join(mission_dir, "mapgroupproto.xml")
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except OSError:
        return 0
    have = {m.lower() for m in re.findall(r'<group name="([^"]+)"', text)}
    add = []
    for top in sorted(used):
        for block in re.findall(r"<group\b.*?</group>", _packs.loot(top), re.S):
            name = re.search(r'name="([^"]+)"', block)
            if name and name.group(1).lower() not in have:
                add.append("\t\t" + block.strip())
                have.add(name.group(1).lower())
    if not add or "</prototype>" not in text:
        return 0
    i = text.rindex("</prototype>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text[:i] + "\n".join(add) + "\n" + text[i:])
    log(f"Loot places added for {len(add)} DownBad pack buildings.")
    return len(add)


def building_groups(path, template, buildings):
    """mapgrouppos.xml: every building on the map that the economy knows how to put loot in."""
    proto = os.path.join(os.path.dirname(path), "mapgroupproto.xml")
    if not os.path.isfile(proto):
        proto = os.path.join(template, "mapgroupproto.xml")
    with open(proto, encoding="utf-8", errors="ignore") as f:
        known = {m.lower(): m for m in re.findall(r'<group name="([^"]+)"', f.read())}
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n<map>\n')
        for model, x, y, z, yaw in buildings or []:
            stem = os.path.splitext(str(model).replace("/", "\\").split("\\")[-1])[0].lower()
            cls = known.get("land_" + stem) or known.get(stem)
            if not cls:
                continue
            a = ((90.0 - yaw + 180.0) % 360.0) - 180.0
            f.write(f'    <group name="{cls}" pos="{x:.6f} {y:.6f} {z:.6f}" rpy="-0.000000 0.000000 {yaw:.6f}" a="{a:.6f}" />\n')
            n += 1
        f.write("</map>\n")
    return n


def _clear_weather(path):
    """Keeps fog off: the limits of the fog block are set to nothing."""
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        m = re.search(r"<fog>.*?</fog>", text, re.S)
        if not m:
            return False
        block = re.sub(r'<current\s+actual="[^"]*"', '<current actual="0.0"', m.group(0))
        block = re.sub(r'<limits\s+min="[^"]*"\s+max="[^"]*"', '<limits min="0.0" max="0.02"', block)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text[:m.start()] + block + text[m.end():])
        return True
    except OSError:
        return False


README = """SERVER MISSION FOR {name}
Written by DownBad Atlas {version}.

HOW TO USE IT
1. Copy this whole folder (dayzOffline.{cls}) into the mpmissions folder of your DayZ server.
2. In serverDZ.cfg set the mission:   template="dayzOffline.{cls}";
3. Start the server with the map mod loaded, for example:   -mod=@Atlas_{cls}
   (plus any other mods the map needs; the Play file Atlas made lists them).
4. If the mod is signed, copy the .bikey from the mod's Keys folder into the server's keys folder.

WHAT IS IN IT
- The loot economy (db folder, cfgspawnabletypes, cfgrandompresets and so on) is Bohemia's own Chernarus
  economy, unchanged. Tune it the same way as on any DayZ server.
- Written for this map by Atlas:
    cfgplayerspawnpoints.xml   {spawn_points} start points in {spawn_groups} groups along the shore
    cfgeventspawns.xml         {events}
    env\\zombie_territories.xml {zombie_zones} infected zones, one or more at every building lot
    env\\*_territories.xml      animal herds in the wild and farm animals at farms and villages
    areaflags.map              loot zones: what kind of place each part of the map is, and its tier
    mapgrouppos.xml            {buildings} buildings that loot can spawn in
    cfgweather.xml             the standard weather with fog switched off

IMPORTANT: LOOT NEEDS BUILDINGS
Loot spawns inside buildings listed in mapgrouppos.xml. Atlas can only list buildings that are part of the map
itself. Buildings your team adds with an editor and loads through the mission are not in that list until you
export them from the game:
  1. Start the server once with everything loaded.
  2. Run the economy's building export, for example from init.c or an admin tool's script console:
        GetCEApi().ExportProxyData(vector.Zero, 100000);
  3. The game writes a new mapgrouppos.xml into the mission's storage export folder. Copy it over the one here.
Bohemia's own guide to this step: https://community.bistudio.com/wiki/DayZ:Central_Economy_setup_for_custom_terrains
Atlas has not been able to test this export itself, so follow that guide if the result looks wrong.
Until then the map has vehicles, infected, animals and crash sites, but little or no loot in buildings.

Loot tiers run from the shore (tier 1) to the deep interior (tier 4); military lots are tier 3 or higher.
Contaminated areas, trains, military convoys and seasonal events are not set up. Add positions for them to
cfgeventspawns.xml and cfgEffectArea.json if you want them.

The economy files are (c) Bohemia Interactive a.s., used under the Arma and DayZ Public License Share Alike
(ADPL-SA): https://www.bohemia.net/community/licenses/arma-and-dayz-public-license-share-alike-adpl-sa
"""


def write_server_mission(out_dir, cls, name, version, h, size_m, lots, locs, roads, buildings, settings, cache_dir, log=lambda m: None,
                         region=False):
    """Writes Missions/dayzOffline.<cls>. Returns the folder."""
    template = find_template(settings, cache_dir, log)
    d = os.path.join(out_dir, "Missions", f"dayzOffline.{cls}")
    os.makedirs(os.path.join(d, "db"), exist_ok=True)
    kept = []
    for f in SHARED:
        src, dst = os.path.join(template, *f.split("/")), os.path.join(d, *f.split("/"))
        if not os.path.isfile(src):
            if f in OPTIONAL:
                continue
            raise RuntimeError(f"The mission template at {template} has no {f}.")
        # the loot tables are the server owner's to tune: once written they are never overwritten by an update
        if f.startswith("db/") or f in ("cfgspawnabletypes.xml", "cfgrandompresets.xml", "cfggameplay.json", "init.c", "cfgeventgroups.xml"):
            if os.path.isfile(dst):
                kept.append(f)
                continue
        shutil.copyfile(src, dst)
    with open(os.path.join(d, "db", "events.xml"), encoding="utf-8", errors="ignore") as f:
        events = set(re.findall(r'<event name="([^"]+)"', f.read()))
    land = Land(h, size_m)
    sites = _sites(lots, locs)
    rng = np.random.default_rng(sum(ord(c) * (i + 1) for i, c in enumerate(cls)) + 17)     # the same map gives the same mission
    n_spawn, n_groups = player_spawns(os.path.join(d, "cfgplayerspawnpoints.xml"), land, sites, rng)
    ev = event_spawns(os.path.join(d, "cfgeventspawns.xml"), land, sites, roads, events, rng)
    os.makedirs(os.path.join(d, "env"), exist_ok=True)
    n_zed = infected(os.path.join(d, "env", "zombie_territories.xml"), sites, events)
    herds = animals(d, template, land, sites, rng)
    area_flags(os.path.join(d, "areaflags.map"), land, sites, high_bump=region)
    add_pack_loot(d, buildings, log)
    n_build = building_groups(os.path.join(d, "mapgrouppos.xml"), template, buildings)
    for f in ("mapgroupcluster.xml", "mapgroupcluster01.xml", "mapgroupcluster02.xml", "mapgroupcluster03.xml", "mapgroupcluster04.xml", "mapgroupdirt.xml"):
        with open(os.path.join(d, f), "w", encoding="utf-8", newline="\n") as fh:
            fh.write('<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n<map>\n</map>\n')
    with open(os.path.join(d, "cfgEffectArea.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(Areas=[], SafePositions=[]), fh, indent=4)
    with open(os.path.join(d, "cfgundergroundtriggers.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(Triggers=[]), fh, indent=4)
    _clear_weather(os.path.join(d, "cfgweather.xml"))
    ev_text = ", ".join(f"{v} {k}" for k, v in ev.items()) or "none"
    with open(os.path.join(d, "README.txt"), "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write(README.format(name=name, cls=cls, version=version, spawn_points=n_spawn, spawn_groups=n_groups, events=ev_text,
                               zombie_zones=n_zed, buildings=n_build))
    log(f"Server mission written to {d}: {n_spawn} player start points, {sum(ev.values())} vehicle and event positions, "
        f"{n_zed} infected zones, {sum(herds.values())} animal territories, {n_build} loot buildings.")
    if kept:
        log("Server mission: your loot tables and init.c were left as they are (not overwritten).")
    try:
        sat = os.path.join((settings or {}).get("work_drive") or "P:\\", "DownBadAtlas", cls, "source", "satellite.png")
        write_ce_project(out_dir, cls, d, size_m, sat, ~land.land, log)
    except Exception as e:                # an extra for people who tune loot by hand: never stop a build over it
        log(f"Note: the economy editor project could not be written ({e}).")
    if n_build == 0:
        log("Server mission: no loot buildings yet. Buildings added with an editor must be exported from the game "
            "before loot spawns in them; the README in the mission folder says how.")
    return d
