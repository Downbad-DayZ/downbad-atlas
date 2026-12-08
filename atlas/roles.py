"""Roles for mod assets: what each model from a mod is used for when Atlas drafts a map.

Atlas guesses a role from the model's name and size. The guesses are written to
library\\mod_asset_roles.csv, which can be opened in Excel and corrected: change the word in the
"role" column and save. Rows already in the sheet are never overwritten by a later scan.

Roles Atlas places on its own:
  house, block, store, shed, farm, church, industrial, stack, container, harbour,
  barracks, tent, tower, barrier, milwall, hangar, tree, bush
Roles Atlas keeps in the library but leaves for people to place in the editor:
  landmark, rock, wall, prop
Role "skip" means never use (vehicles, proxies, markers, decals, half-finished models).
"""
import csv
import os
import re

AUTO_ROLES = ("house", "block", "store", "shed", "farm", "church", "industrial", "stack", "container", "harbour",
              "barracks", "tent", "tower", "barrier", "milwall", "hangar", "tree", "bush")
MANUAL_ROLES = ("landmark", "rock", "wall", "prop")
ALL_ROLES = AUTO_ROLES + MANUAL_ROLES + ("skip",)
POOL_OF = dict(house="houses", block="blocks", store="stores", shed="sheds", farm="farms", church="church",
               industrial="industrial", stack="stacks", container="containers", harbour="harbour",
               barracks="barracks", tent="tents", tower="towers", barrier="hbarrier", milwall="milwall",
               hangar="hangars")
SHEET = "mod_asset_roles.csv"

SKIP = re.compile(
    r"prox|_wip|unfinished|todo|_roof|rafters|_props?(_|$|\d)|_chairs|decal|_spawn$|mural|invisible|_nolc|no_collision|"
    r"debris|_door$|doors$|_glass|interior|windows|details|wheels|_lod|test|keycard|_cars_|blades?$|ropes|rigging|masts|"
    r"sailscage|walkway|_stairs|corridor|_ramp|awning$|_lights$|_base$|basefloor|_floor|concretebase|sucks|baguette|"
    r"chancla|dumb_?bell|^abcd$|_ski_|whispering|grass\d*$|bunkergrass|terrain|kabel|pipeprox|plate$|rahmen|"
    r"_(top|bottom|middle)$|_pt\d|stand\d|_curve|shoothouse_blocks|shelf|facade|^lb\d|^land_lb|^land_prop|^gp_base|universal_connector|tonnel|satellitle|bunkerpart|sewer|tunnel")
VEHICLE = re.compile(
    r"rzr|airplane|cessna|blackhawk|ch_53|mi_?2[468]|mi26|transport_heli|v22|chinnook|kamaz|maz_|ural|mtvr|abrams|t72|btr|bmp|"
    r"iskander|truck|trailer|datsun|tuktuk|atv|yam_|motorcycle|snowmobile|forklift|_bus$|mrap|hmmv|boat_\d|riverboat|"
    r"barge|pirate|fregata|warship|wagon|offroad|cart_\d|graffitiplane|semi_")

RULES = (  # (role, name pattern, shortest and longest allowed long side in metres)
    ("landmark", r"treehouse|lighthouse|shoothouse|abandonedhouse", 0, 9999),
    ("harbour", r"boathouse|boat_dock_1|pier_", 4, 60),
    ("industrial", r"industryhall|construct\d|parkinghouse|warehouse|factory", 6, 65),
    ("church", r"mosque|church|chapel|shrine", 5, 60),
    ("hangar", r"hang[ae]r|aircraftshelter|(^|_)atc|terminal", 8, 90),
    ("barracks", r"barrack", 6, 50),
    ("tent", r"tent(_|$)|medicaltent", 3, 30),
    ("tower", r"guardpost|watchtower|defense_tower|lookout_tower|pillbox|guardtower", 2, 25),
    ("barrier", r"hesco\d|hesco_triple|hbarrier", 3, 16),
    ("milwall", r"wallconcrete$|tx_barrier_4", 4, 16),
    ("store", r"shop|store|pharmacy|market|gas_?station", 4, 45),
    ("block", r"apartment|complex\d|aft_big|aft_block|aft_corner\d|aft_long|tenement", 10, 60),
    ("house", r"(^|_)h\d+(_[a-z])?$|house|adobe|_hut|cabin", 5, 30),
    ("shed", r"shed|shack|garage|igloo", 3, 30),
    ("farm", r"barn|farm", 6, 45),
    ("container", r"container(_|$)", 4, 14),
    ("stack", r"coolingtower|watertower|water_tank|fueltank|smokestack", 3, 45),
    ("landmark", r"oilrig|coaster|waterpark|slide_|castle|lighthouse|fort$|radar|dish|researchlab|satellite|prison|chalet|"
                 r"bunker|minaret|arch|crane|treehouse|helipad|platform|gazebo|bridge|mil_base|sphere|ski_lift|hq_|"
                 r"tisy|shoothouse|lazy_river|pool_", 0, 9999),
    ("wall", r"wall|fence|gate|barrier|wire|boom|guardrail", 0, 9999),
)


def stem_of(p):
    return p.split("\\")[-1][:-4]


def mod_of(p):
    """Top folder of the model path: this is the addon prefix the game loads it under."""
    return p.split("\\")[0].lower()


def guess(model):
    """Role for one library entry (a dict with p, cat, kind, min, max)."""
    p = model["p"]
    stem = stem_of(p)
    w = model["max"][0] - model["min"][0]
    d = model["max"][2] - model["min"][2]
    hgt = model["max"][1] - model["min"][1]
    long_side, short_side = max(w, d), min(w, d)
    if SKIP.search(stem) or VEHICLE.search(stem) or VEHICLE.search(p.split("\\")[-2] if "\\" in p else ""):
        return "skip"
    if model.get("cat") == "plant" or re.match(r"^(t|b|p)_|palm", stem):
        if re.match(r"^(t_|palm)", stem) and "boat" not in stem:
            return "tree" if 3.0 <= long_side <= 28.0 and hgt >= 3.5 else "skip"
        if stem.startswith("b_"):
            return "bush" if long_side <= 8 else "skip"
        return "prop"
    if re.search(r"(^|_)(rock|cliff|stone|hillside|monolith)", stem) or "\\rocks\\" in p or "\\maprocks\\" in p or "\\rock\\" in p:
        return "rock"
    for role, pat, lo, hi in RULES:
        if re.search(pat, stem):
            if role in AUTO_ROLES:
                if not (lo <= long_side <= hi) or short_side < (0.25 if role in ("barrier", "milwall") else 2.0) or hgt < 1.5:
                    continue
            return role
    if long_side >= 6 and short_side >= 4 and hgt >= 3:
        return "landmark"
    return "prop"


def load(lib_dir, library, log=lambda s: None):
    """Returns {model path: role} for every non-vanilla model, merging the editable sheet with fresh guesses."""
    mods = [m for m in library.get("models", []) if m.get("src") != "vanilla" and "min" in m]
    path = os.path.join(lib_dir, SHEET)
    saved = {}
    if os.path.isfile(path):
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    role = (row.get("role") or "").strip().lower()
                    if row.get("model") and role in ALL_ROLES:
                        saved[row["model"].strip().lower()] = role
        except (OSError, csv.Error) as e:
            log(f"WARNING: could not read {SHEET} ({e}); using automatic roles")
    roles = {m["p"]: saved.get(m["p"]) or guess(m) for m in mods}
    if set(roles) - set(saved) or not os.path.isfile(path):
        try:
            os.makedirs(lib_dir, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                wr = csv.writer(f)
                wr.writerow(["model", "mod", "role", "width_m", "depth_m", "height_m", "auto_placed"])
                for m in sorted(mods, key=lambda m: m["p"]):
                    r = roles[m["p"]]
                    wr.writerow([m["p"], m.get("src", ""), r] +
                                [f"{m['max'][i] - m['min'][i]:.1f}" for i in (0, 2, 1)] + ["yes" if r in AUTO_ROLES else "no"])
        except OSError as e:  # sheet open in Excel: keep going with what we have
            log(f"Note: could not update {SHEET} ({e}). Close it in Excel if it is open.")
    return roles


def summary(library, roles):
    """Per mod: how many models Atlas will place by itself, by role, and whether it can style a whole town."""
    out = {}
    for m in library.get("models", []):
        if m.get("src") == "vanilla" or m["p"] not in roles:
            continue
        src = m.get("src") or mod_of(m["p"]) or "other"
        s = out.setdefault(src, dict(name=src, prefix=mod_of(m["p"]), total=0, auto=0, by_role={}))
        r = roles[m["p"]]
        s["total"] += 1
        s["by_role"][r] = s["by_role"].get(r, 0) + 1
        if r in AUTO_ROLES:
            s["auto"] += 1
    for s in out.values():
        s["town_style"] = s["by_role"].get("house", 0) >= 4
    return sorted(out.values(), key=lambda s: (-s["auto"], s["name"].lower()))
