"""Your own ground textures. Drop texture sets (colour, normal and height images) into the Textures folder and
name them in Textures\\ground.json; Atlas turns them into game ground and uses them in place of the stock ones.

ground.json:
  {"set": "tropical",                      which ground set they belong to ("tropical", "chernarus" or "all")
   "use": {"grass": "folder\\\\textures\\\\3", "tall_grass": "folder\\\\textures\\\\2"}}
Each value is the start of the file names: Atlas looks for <start>_Albedo, <start>_normal and <start>_Displacement
(any of .png .jpg .tga; several common spellings are accepted).
Kinds of ground: beach, dirt, grass, tall_grass, forest, rock."""
import json
import os
import re
import shutil
import struct

import numpy as np
from PIL import Image
from . import appdirs as _dirs

Image.MAX_IMAGE_PIXELS = None
APP_DIR = _dirs.DATA_DIR
ROLES = ["beach", "dirt", "grass", "tall_grass", "forest", "rock"]   # position = ground layer number
# the stock ground each kind behaves like (footstep sound, digging, vehicle grip)
BASE = dict(beach="cp_gravel", dirt="cp_dirt", grass="cp_grass", tall_grass="cp_grass_tall",
            forest="cp_broadleaf_dense1", rock="cp_rock")
# plants that grow out of each kind of ground, picked from the stock game plants: green grasses, ferns and leafy
# undergrowth only, none of the pale or dried-out ones that give Chernarus its look
# Every plant here is green all year. DayZ's own ferns and saplings are autumn brown, so they are left out.
PLANTS = dict(
    grass=(("ElytrigiaGreen", 0.55), ("Lolium", 0.16), ("VacciniumGreen", 0.04)),
    # tall green grass is the bulk of the floor, in the open and under the trees alike
    tall_grass=(("ElytrigiaGreen", 0.44), ("DB_GrassTall", 0.32), ("ElytrigiaTall", 0.06), ("Lolium", 0.04),
                ("VacciniumGreen", 0.04)),
    forest=(("ElytrigiaGreen", 0.42), ("DB_GrassTall", 0.32), ("ElytrigiaTall", 0.04), ("VacciniumGreen", 0.08),
            ("Lolium", 0.04)),
    dirt=(("ElytrigiaDirt", 0.02), ("DirtGrass", 0.12)),
)
# The game's own ground plants: (name, model, smallest, largest size, keeps its own colour). They are written out
# again in the map's plant list, because a map that adds plants of its own has to carry the whole list.
STOCK = (
    ("Anthoxanthum", "dz\\plants\\clutter\\c_anthoxanthum.p3d", 0.35, 0.7, 0),
    ("Anthoxanthum_bended", "dz\\plants\\clutter\\c_anthoxanthum_bended.p3d", 0.35, 0.7, 0),
    ("Calamagrostis", "dz\\plants\\clutter\\c_calamagrostis.p3d", 0.8, 1.1, 1),
    ("Carduus", "dz\\plants\\clutter\\c_carduus.p3d", 0.6, 0.9, 0),
    ("Carduus_f", "dz\\plants\\clutter\\c_carduus_f.p3d", 0.6, 0.9, 1),
    ("Elytrigia", "dz\\plants\\clutter\\c_elytrigia.p3d", 0.7, 1.2, 0),
    ("ElytrigiaGreen", "dz\\plants\\clutter\\c_elytrigia_green.p3d", 0.7, 1.2, 0),
    ("ElytrigiaTall", "dz\\plants\\clutter\\c_elytrigiatall.p3d", 0.8, 1.3, 0),
    ("Hypericum", "dz\\plants\\clutter\\c_hypericum.p3d", 0.6, 0.9, 0),
    ("Hypericum_f", "dz\\plants\\clutter\\c_hypericum_f.p3d", 0.6, 0.9, 1),
    ("Lolium", "dz\\plants\\clutter\\c_lolium.p3d", 0.88, 1.1, 1),
    ("Taraxacum", "dz\\plants\\clutter\\c_taraxacum.p3d", 0.8, 0.9, 1),
    ("ConcreteGrass", "dz\\plants\\clutter\\c_concretegrass_bunch.p3d", 0.4, 1.2, 1),
    ("DirtGrass", "dz\\plants\\clutter\\c_dirtgrass_bunch.p3d", 0.4, 1.2, 0),
    ("ElytrigiaDirt", "dz\\plants\\clutter\\c_elytrigiadirt.p3d", 0.8, 1.3, 0),
    ("Cones", "dz\\plants\\clutter\\c_cones.p3d", 0.8, 0.9, 1),
    ("ElytrigiaForest", "dz\\plants\\clutter\\c_elytrigiaforest.p3d", 0.8, 1.3, 1),
    ("Leafs_spread", "dz\\plants\\clutter\\c_leafs_spread.p3d", 0.8, 0.9, 0),
    ("Broadleaf_Undergrowth", "dz\\plants\\clutter\\c_undergrowth.p3d", 0.3, 0.75, 1),
    ("Broadleaf_Undergrowth_Red", "dz\\plants\\clutter\\c_undergrowth_red.p3d", 0.3, 0.75, 1),
    ("c_Broadleaf_Sprouts", "dz\\plants\\clutter\\c_broadleaf_sprouts.p3d", 0.4, 0.8, 1),
    ("c_Broadleaf_Sprouts_Tall", "dz\\plants\\clutter\\c_broadleaf_sprouts_tall.p3d", 0.5, 1.0, 1),
    ("SmallPicea", "dz\\plants\\clutter\\c_pines.p3d", 0.5, 1.1, 1),
    ("Polypodiophyta", "dz\\plants\\clutter\\c_polypodiophyta.p3d", 0.5, 1.2, 1),
    ("Polypodiophyta_b", "dz\\plants\\clutter\\c_polypodiophyta_b.p3d", 0.5, 1.2, 1),
    ("Polypodiophyta_c", "dz\\plants\\clutter\\c_polypodiophyta_c.p3d", 0.5, 1.2, 1),
    ("PolypodiophytaTall", "dz\\plants\\clutter\\c_polypodiophyta_tall.p3d", 0.6, 1.0, 1),
    ("Vaccinium", "dz\\plants\\clutter\\c_vaccinium.p3d", 0.8, 1.6, 1),
    ("VacciniumGreen", "dz\\plants\\clutter\\c_vaccinium_green.p3d", 0.8, 1.2, 1),
    ("VacciniumRed", "dz\\plants\\clutter\\c_vaccinium_red.p3d", 0.8, 1.2, 1),
    ("VacciniumTall", "dz\\plants\\clutter\\c_vaccinium_tall.p3d", 0.5, 1.1, 1),
    ("Twigs", "dz\\plants\\clutter\\c_twigs.p3d", 0.8, 1.2, 1),
    ("Twigs_b", "dz\\plants\\clutter\\c_twigs_b.p3d", 0.8, 1.8, 1),
)
# Green jungle plants from the tropical tree mod, grown as ground plants: (name, model, smallest, largest size).
JUNGLE = (("DB_JungleFern", "trees_eden\\bushes\\b_ju_fern04.p3d", 0.35, 0.8),
          ("DB_Philodendron", "trees_eden\\plants\\p_philodendron03.p3d", 0.7, 1.35),
          ("DB_Paradise", "trees_eden\\plants\\p_bird_of_paradise.p3d", 0.7, 1.25))
# how much of each jungle plant grows on open ground and under thick trees
JUNGLE_MIX = dict(tall_grass=dict(DB_JungleFern=0.03, DB_Philodendron=0.05, DB_Paradise=0.02),
                  forest=dict(DB_JungleFern=0.07, DB_Philodendron=0.11, DB_Paradise=0.04))
EXTRA = {}   # jungle plants in use on this build: name -> (model path as the game will load it, smallest, largest)


def use_jungle(models, on, rename=lambda p: p):
    """Switch the jungle ground plants on when the tropical tree mod is in the library. Returns the model files
    that have to be copied into the map."""
    EXTRA.clear()
    if not on:
        return []
    have = {str(m.get("p", "")).lower() for m in models or ()}
    need = []
    for name, path, lo, hi in JUNGLE:
        if path in have:
            EXTRA[name] = (rename(path), lo, hi)
            need.append(path)
    return need


def plants_for(role):
    base = PLANTS.get(role)
    if base and not EXTRA:   # the map carries no plant list of its own: the game's tall grass stands in
        base = tuple(("ElytrigiaTall" if n == "DB_GrassTall" else n, p) for n, p in base)
    add = [(n, p) for n, p in JUNGLE_MIX.get(role, {}).items() if n in EXTRA]
    if not base or not add:
        return base
    room = 0.97 - sum(p for _, p in add)        # the jungle plants take their share, the grasses fill the rest
    k = min(1.0, room / sum(p for _, p in base))
    return tuple(add) + tuple((n, round(p * k, 3)) for n, p in base)


def clutter_config():
    """The whole ground plant list of this map: the game's own plants plus the jungle plants (goes inside the
    map's own class). Every plant is spelled out in full so nothing depends on what the map inherits."""
    if not EXTRA:
        return ""
    def row(n, m, lo, hi, own, wind):
        return (f"\t\t\tclass {n}\r\n\t\t\t{{\r\n\t\t\t\tmodel=\"{m}\";\r\n\t\t\t\taffectedByWind={wind};\r\n"
                f"\t\t\t\tswLighting=1;\r\n\t\t\t\tscaleMin={lo};\r\n\t\t\t\tscaleMax={hi};\r\n"
                f"\t\t\t\tnoSatColor={own};\r\n\t\t\t}};\r\n")
    rows = "".join(row(n, m, lo, hi, own, 0.3) for n, m, lo, hi, own in STOCK)
    # tall grass without the brown seed stalks: the game's green grass grown bigger. It takes its colour from the
    # ground colour of the map, like the short green grass does.
    rows += row("DB_GrassTall", "dz\\plants\\clutter\\c_elytrigia_green.p3d", 1.25, 1.9, 0, 0.3)
    rows += "".join(row(n, m, lo, hi, 1, 0.2) for n, (m, lo, hi) in EXTRA.items())
    return "\t\tclass Clutter\r\n\t\t{\r\n" + rows + "\t\t};\r\n"


# how bright each kind of ground is painted on the satellite picture (what you see from far off)
FAR_LIGHT = dict(forest=60.0, tall_grass=70.0, grass=84.0)
# Jungle floor colour from far away. The grass takes its colour from this, so it has to be a clear green: with
# the olive of the clover texture itself the grass came out brown.
FAR_COLOR = dict(forest=(44.0, 80.0, 34.0), tall_grass=(54.0, 94.0, 38.0))
NAMES = {}   # game name of each custom ground in use -> info; filled by active()
EXT = (".png", ".jpg", ".jpeg", ".tga")


def _find(start, words):
    for w in words:
        for e in EXT:
            for sep in ("_", "-", ""):
                for cand in (start + sep + w + e, start + sep + w.lower() + e, start + sep + w.upper() + e):
                    if os.path.isfile(cand):
                        return cand
    return None


def _root():
    for nm in ("Textures", "textures"):
        d = os.path.join(APP_DIR, nm)
        if os.path.isdir(d):
            return d
    return None


def active(ground_set, log=None):
    """{layer number: info} for the custom ground textures that apply to this ground set. Quick: the heavy
    image work is done once and kept in the cache folder."""
    NAMES.clear()
    root = _root()
    cfg = os.path.join(root, "ground.json") if root else None
    if not cfg or not os.path.isfile(cfg):
        return {}
    try:
        with open(cfg, encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception as e:
        if log:
            log(f"WARNING: Textures\\ground.json could not be read ({e}); using stock ground.")
        return {}
    if data.get("set", "all") not in ("all", ground_set):
        return {}
    out = {}
    for role, start in (data.get("use") or {}).items():
        if role not in ROLES:
            continue
        start = os.path.join(root, str(start).replace("\\", os.sep).replace("/", os.sep))
        alb = _find(start, ("Albedo", "BaseColor", "Base_Color", "Color", "Diffuse", "col"))
        nrm = _find(start, ("normal", "Normal", "NormalDX", "NormalGL", "nor"))
        hgt = _find(start, ("Displacement", "Height", "disp", "height"))
        if not alb or not nrm:
            if log:
                log(f"WARNING: custom {role} ground: no colour or normal image found at {start}_...; using stock ground.")
            continue
        try:
            info = _prepare(role, alb, nrm, hgt)
        except Exception as e:
            if log:
                log(f"WARNING: custom {role} ground could not be prepared ({e}); using stock ground.")
            continue
        out[ROLES.index(role)] = info
        NAMES[info["name"]] = info
    return out


def _prepare(role, alb, nrm, hgt):
    name = "atl_" + role.replace("_", "")
    cache = os.path.join(APP_DIR, "cache", "ground")
    os.makedirs(cache, exist_ok=True)
    stamp = [alb, os.path.getmtime(alb), nrm, os.path.getmtime(nrm), hgt, os.path.getmtime(hgt) if hgt else 0, role, 5]
    meta_p = os.path.join(cache, name + ".json")
    ca_p, nopx_p = os.path.join(cache, name + "_ca.png"), os.path.join(cache, name + "_nopx.png")
    if os.path.isfile(meta_p) and os.path.isfile(ca_p) and os.path.isfile(nopx_p):
        with open(meta_p) as f:
            meta = json.load(f)
        if meta.get("stamp") == stamp:
            return dict(name=name, role=role, ca=ca_p, nopx=nopx_p, color=tuple(FAR_COLOR.get(role) or meta["color"]))
    S = 2048
    a = np.asarray(Image.open(alb).convert("RGB").resize((S, S), Image.LANCZOS), dtype=np.float32)
    mean = a.reshape(-1, 3).mean(0)
    lum = float(mean.mean())
    # The game's own ground textures are dark (about a quarter grey): the engine brightens them and blends them
    # with the satellite colour. A photo-bright texture would glow, so this one is brought down to the same level.
    ca = np.clip(a * (58.0 / max(lum, 1.0)), 0, 255).astype(np.uint8)
    alpha = np.full((S, S, 1), 3, np.uint8)    # stock grass keeps this near zero (a matte surface)
    Image.fromarray(np.dstack([ca, alpha]), "RGBA").save(ca_p, compress_level=3)
    n = np.asarray(Image.open(nrm).convert("RGB").resize((S, S), Image.LANCZOS), dtype=np.uint8)
    if hgt:
        d = Image.open(hgt)
        d = np.asarray(d, dtype=np.float32) if d.mode.startswith("I") or d.mode == "F" else np.asarray(d.convert("L"), dtype=np.float32)
        if d.ndim == 3:
            d = d[..., 0]
        d = np.asarray(Image.fromarray(d).resize((S, S), Image.BILINEAR), dtype=np.float32)
        d = (d - d.mean()) / max(float(d.std()), 1e-6)
        h8 = np.clip(136 + d * 13, 92, 180).astype(np.uint8)   # same range the stock height maps sit in
    else:
        h8 = np.full((S, S), 136, np.uint8)
    Image.fromarray(np.dstack([n, h8[..., None]]), "RGBA").save(nopx_p, compress_level=3)
    color = [float(round(c)) for c in mean * (FAR_LIGHT.get(role, 84.0) / max(lum, 1.0))]   # its colour from far away
    with open(meta_p, "w") as f:
        json.dump(dict(stamp=stamp, color=color), f)
    return dict(name=name, role=role, ca=ca_p, nopx=nopx_p, color=tuple(FAR_COLOR.get(role) or color))


def base_path(name, prefix):
    return f"{prefix}\\data\\ground\\{name}"


def write_files(d_data, prefix, used, log):
    """Copies the prepared textures into the map's data folder and writes a material for each."""
    d = os.path.join(d_data, "ground")
    os.makedirs(d, exist_ok=True)
    for name in used:
        info = NAMES[name]
        shutil.copyfile(info["ca"], os.path.join(d, name + "_ca.png"))
        shutil.copyfile(info["nopx"], os.path.join(d, name + "_nopx.png"))
        b = base_path(name, prefix).lower()
        stage = ('class Stage{n}\r\n{{\r\n\ttexture="{t}";\r\n\tuvSource="tex";\r\n\tclass uvTransform\r\n\t{{\r\n'
                 '\t\taside[]={{10,0,0}};\r\n\t\tup[]={{0,10,0}};\r\n\t\tdir[]={{0,0,10}};\r\n\t\tpos[]={{0,0,0}};\r\n\t}};\r\n}};\r\n')
        with open(os.path.join(d, name + ".rvmat"), "w", newline="") as f:
            f.write("ambient[]={0.9,0.9,0.9,1};\r\ndiffuse[]={0.9,0.9,0.9,1};\r\nforcedDiffuse[]={0.02,0.02,0.02,1};\r\n"
                    "specular[]={1,1,1,1};\r\nspecularPower=10;\r\nemmisive[]={0,0,0,0};\r\nparallaxScale=0.35;\r\n"
                    "terrainIndirectLocalShadowBias=0;\r\nPixelShaderID=\"NormalMapDiffuse\";\r\nVertexShaderID=\"VSTerrain\";\r\n"
                    + stage.format(n=1, t=b + "_nopx.paa") + stage.format(n=2, t=b + "_ca.paa"))
        log(f"Custom ground '{info['role']}' written as {name}")


def config(used):
    """Config text that tells the game how each custom ground sounds and which plants grow on it."""
    if not used:
        return ""
    chars, surfs = "", ""
    for name in used:
        role = NAMES[name]["role"]
        plants = plants_for(role)
        char = "Empty"
        if plants:
            char = name + "_plants"
            chars += (f"\tclass {char}\r\n\t{{\r\n\t\tprobability[]={{{','.join(str(p) for _, p in plants)}}};\r\n"
                      f"\t\tnames[]={{{','.join(chr(34) + n + chr(34) for n, _ in plants)}}};\r\n\t}};\r\n")
        extra = '\t\tsoundEnviron="sand";\r\n\t\timpact="Hit_Sand";\r\n\t\tfootDamage=0.058;\r\n\t\taudibility=0.4;\r\n' if role == "beach" else ""
        surfs += (f"\tclass {name}: {BASE[role]}\r\n\t{{\r\n\t\tfiles=\"{name}_*\";\r\n\t\tcharacter=\"{char}\";\r\n{extra}\t}};\r\n")
    bases = "".join(f"\tclass {b};\r\n" for b in sorted({BASE[NAMES[n]["role"]] for n in used}))
    out = ""
    if chars:
        out += "class CfgSurfaceCharacters\r\n{\r\n" + chars + "};\r\n"
    return out + "class CfgSurfaces\r\n{\r\n" + bases + surfs + "};\r\n"


# ---------------------------------------------------------------------------------------------------------------
# Ground painted by hand in DownBad Architect (F7). Architect saves round dabs to ground_<map>.json; a build
# reads every such file it can find and paints the real ground there.

PAINT_DIR = os.path.join(APP_DIR, "Paint")
PAINT_KINDS = ("cement", "sand", "dirt", "rock", "jungle", "flat", "highway", "trees", "clumps", "clear", "rocks", "bigrocks")


def paint_files(cls):
    """Every paint file for this map: the ones dropped into the Paint folder (from the team) and the one this
    PC's own Architect wrote."""
    os.makedirs(PAINT_DIR, exist_ok=True)
    want = "ground_" + cls.lower()
    found = []
    home = os.path.expanduser("~")
    places = [PAINT_DIR, os.path.join(PAINT_DIR, cls)]
    for docs in (os.path.join(home, "Documents"), os.path.join(home, "OneDrive", "Documents")):
        places.append(os.path.join(docs, "DayZ", "Architect", "exports"))
    for d in places:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for n in names:
            low = n.lower()
            if low.endswith(".json") and (low.startswith(want) or os.path.basename(d).lower() == cls.lower()):
                found.append(os.path.join(d, n))
    return found


def load_paint(cls, log=lambda m: None):
    """All painted dabs for this map as (kind, x, z, radius, stroke), in the order they were painted. The stroke
    number is unique across files, so two people's strokes never run together."""
    dabs = []
    for fi, path in enumerate(paint_files(cls)):
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
            got = 0
            for d in data.get("Dabs") or []:
                kind = str(d.get("T", "")).lower()
                r = float(d.get("R", 0))
                if kind in PAINT_KINDS and 0.5 <= r <= 500:
                    dabs.append((kind, float(d["X"]), float(d["Z"]), r, fi * 1000000 + int(d.get("S", 0))))
                    got += 1
            log(f"Painted ground: {got} brush marks from {path}")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
            log(f"Note: the paint file {path} could not be read ({e}). It was skipped.")
    return dabs


def mark_baked(cls, log=lambda m: None):
    """After a finished build: every brush mark in this map's paint files is flagged as being in the map (B = 1).
    Architect hides flagged marks, so F7 opens clean and only shows what has been painted since."""
    done = 0
    for path in paint_files(cls):
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
            marks = data.get("Dabs") or []
            new = [d for d in marks if isinstance(d, dict) and not d.get("B")]
            if not new:
                continue
            for d in new:
                d["B"] = 1
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, path)
            done += len(new)
        except (OSError, ValueError, TypeError, AttributeError) as e:
            log(f"Note: could not mark the paint in {path} as built in ({e}).")
    if done:
        log(f"{done:,} brush marks are now part of the map. Architect hides them (press H in F7 to see or erase them).")
    return done


_STEPS = {}   # game folder -> (tables, addon names): read once per run


def _game_step_tables(game):
    """The game's own footstep tables: {table name: {ground name in lower case: (entry name, [sounds])}} and the
    names of the game addons that hold them. Read from the game's packed settings, so it always matches the
    installed game version."""
    if game in _STEPS:
        return _STEPS[game]
    from . import rap, unpack
    tables, addons = {}, set()
    folder = os.path.join(game or "", "Addons")
    for pbo in (unpack.find_pbos(folder) if os.path.isdir(folder) else []):
        try:
            with open(pbo, "rb") as f:
                props, entries, data_at = unpack.read_header(f)
        except (OSError, struct.error):
            continue
        pos = data_at
        for name, packing, orig, size in entries:
            here = pos
            pos += size
            if not size or name.replace("/", "\\").lower().split("\\")[-1] != "config.bin":
                continue
            try:
                data = unpack._read_entry((pbo, here, size, packing, orig))
                if b"CfgStepSoundTables" not in data:
                    continue
                root = rap.read(data)
            except Exception:
                continue
            st = rap.find(rap.find(root, "CfgSoundTables") or rap.Cls(), "CfgStepSoundTables")
            if st is None:
                continue
            found = False
            for tname, table in st.items():
                if not isinstance(table, rap.Cls):
                    continue
                for ename, e in table.items():
                    if not isinstance(e, rap.Cls):
                        continue
                    surf = next((v for k, v in e.items() if k.lower() == "surface" and isinstance(v, str)), None)
                    sets = next((v for k, v in e.items() if k.lower() == "soundsets" and isinstance(v, list)), None)
                    if surf and sets and all(isinstance(x, str) for x in sets):
                        tables.setdefault(tname, {}).setdefault(surf.lower(), (ename, sets))
                        found = True
            if found:
                for k, v in (rap.find(root, "CfgPatches") or {}).items():
                    if isinstance(v, rap.Cls) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                        addons.add(k)
    _STEPS[game] = (tables, sorted(addons))
    return _STEPS[game]


def step_sounds(used, game, log=print):
    """Footsteps for the custom grounds. The game picks the sound of a step by the name of the ground, from tables
    that list every ground one by one, for people, infected and animals, for each way of moving and kind of shoe.
    A ground of your own is in none of them, so walking on it is silent. This gives each custom ground the same
    entry, in every table, as the stock ground it behaves like. Returns (settings text, game addons it needs)."""
    if not used:
        return "", []
    try:
        tables, addons = _game_step_tables(game)
    except Exception as e:
        tables, addons = {}, []
        log(f"Note: the game's footstep tables could not be read ({e}).")
    if not tables:
        log("WARNING: the game's footstep tables were not found, so custom ground will be silent to walk on. "
            "Check the game folder in Settings.")
        return "", []
    ident = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    out, done, short = [], 0, set()
    for tname in sorted(tables):
        if not ident.fullmatch(tname):
            continue
        rows = ""
        for name in used:
            base = BASE[NAMES[name]["role"]].lower()
            got = tables[tname].get(base)
            if got is None:
                short.add(base)
                continue
            ename, sets = got
            entry = (ename if ident.fullmatch(ename) else "step") + "_" + name
            rows += (f"\t\t\tclass {entry}\r\n\t\t\t{{\r\n\t\t\t\tsurface = \"{name}\";\r\n"
                     f"\t\t\t\tsoundSets[] = {{{', '.join(chr(34) + x + chr(34) for x in sets)}}};\r\n\t\t\t}};\r\n")
        if rows:
            done += 1
            out.append(f"\t\tclass {tname}\r\n\t\t{{\r\n{rows}\t\t}};\r\n")
    if not out:
        log("WARNING: none of the game's footstep tables list the stock grounds, so custom ground will be silent.")
        return "", []
    log(f"Ground sounds: footsteps for {len(used)} custom ground{'s' if len(used) != 1 else ''} added to {done} of the "
        "game's step tables (people, infected and animals).")
    return ("class CfgSoundTables\r\n{\r\n\tclass CfgStepSoundTables\r\n\t{\r\n" + "".join(out) + "\t};\r\n};\r\n", addons)


def pack_step_sounds(mod_dir, cls, world_addon, steps, log=print):
    """Puts the footstep entries in <map>_x_steps.pbo, a plain settings pack that loads after the game's sounds
    and after the map. Removes a pack left by an earlier build when there is nothing to put in it."""
    from . import unpack
    dest = os.path.join(mod_dir, "Addons", f"{cls}_x_steps.pbo")
    text, addons = steps or ("", [])
    if not text:
        if os.path.isfile(dest):
            os.remove(dest)
        return False
    need = sorted(set(addons) | ({world_addon} if world_addon else set()))
    cfg = ("// Written by DownBad Atlas: footstep sounds for this map's own ground textures. Rewritten on every build.\r\n"
           "class CfgPatches\r\n{\r\n\tclass dba_" + cls + "_steps\r\n\t{\r\n\t\tunits[] = {};\r\n\t\tweapons[] = {};\r\n"
           "\t\trequiredVersion = 0.1;\r\n\t\trequiredAddons[] = {" + ", ".join(f'"{a}"' for a in need) + "};\r\n\t};\r\n};\r\n\r\n" + text)
    unpack._write_pbo(dest, f"dba_{cls}_steps", {"config.cpp": (None, 0, 0, 0, 0)}, {"config.cpp": cfg.encode("latin-1", "replace")})
    return True
