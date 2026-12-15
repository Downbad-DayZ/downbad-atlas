"""Writes a DayZ terrain project (world file, layer tiles, configs, mission) in the layout DayZ Tools expects.

The layout mirrors Bohemia's own Test_Terrain sample: 1 m/pixel satellite image cut into 512 px tiles with a
16 px border, 40 m material cells, one .rvmat per tile.
"""
import json
import math
import os
import re
import numpy as np
from PIL import Image
from .surface import LAYERS, FALLBACK, GRASS, render
from .wrp import write_wrp
from .locations import TYPES

TILE = 512
PITCH = 480      # tile size minus the shared border
BORDER = 16
TEX_CELL = 40.0  # metres per material cell (12 cells per tile)
SLOT_COLORS = [(0, 0, 0, 255), (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)]
ROOT = "DownBadAtlas"
HERE = os.path.dirname(os.path.abspath(__file__))


def class_name(name):
    c = re.sub(r"[^a-z0-9]", "", name.lower())
    if not c or not c[0].isalpha():
        c = "map" + c
    return c[:24]


def _num(v):
    s = f"{v:.10f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def _rvmat(prefix, tx, ty, slots, size_m):
    px = BORDER / TILE - (PITCH / TILE) * tx
    py = (size_m + BORDER) / TILE - (PITCH / TILE) * ty
    a = _num(1.0 / TILE)
    tag = f"{tx:03d}_{ty:03d}"
    L = []
    L += ["ambient[]={0.89999998,0.89999998,0.89999998,1};", "diffuse[]={0.89999998,0.89999998,0.89999998,1};",
          "forcedDiffuse[]={0.02,0.02,0.02,1};", "emmisive[]={0,0,0,0};", "specular[]={0,0,0,0};", "specularPower=0;"]
    L += ["class Stage0", "{", f'\ttexture="{prefix}\\data\\layers\\s_{tag}_lco.png";', "\ttexGen=3;", "};"]
    L += ["class Stage1", "{", f'\ttexture="{prefix}\\data\\layers\\m_{tag}_lca.png";', "\ttexGen=4;", "};"]
    for g in (3, 4):
        L += [f"class TexGen{g}", "{", '\tuvSource="worldPos";', "\tclass uvTransform", "\t{",
              f"\t\taside[]={{{a},0,0}};", f"\t\tup[]={{0,0,{a}}};", f"\t\tdir[]={{0,-{a},0}};",
              f"\t\tpos[]={{{_num(px)},{_num(py)},0}};", "\t};", "};"]
    for g, k in ((0, 1), (1, 10), (2, 10)):
        L += [f"class TexGen{g}", "{", '\tuvSource="tex";', "\tclass uvTransform", "\t{",
              f"\t\taside[]={{{k},0,0}};", f"\t\tup[]={{0,{k},0}};", f"\t\tdir[]={{0,0,{k}}};", "\t\tpos[]={0,0,0};", "\t};", "};"]
    L += ['PixelShaderID="TerrainSNX";', 'VertexShaderID="Terrain";']
    L += ["class Stage2", "{", '\ttexture="#(rgb,1,1,1)color(0.5,0.5,0.5,1,cdt)";', "\ttexGen=0;", "};"]
    st = 3
    for layer in slots:
        base = layer_base(LAYERS[layer], prefix)
        L += [f"class Stage{st}", "{", f'\ttexture="{base}_nopx.paa";', "\ttexGen=1;", "};"]
        L += [f"class Stage{st + 1}", "{", f'\ttexture="{base}_ca.paa";', "\ttexGen=2;", "};"]
        st += 2
    L += ["class Stage14", "{", f'\ttexture="{prefix}\\data\\layers\\n_{tag}_nohq.png";', "\ttexGen=3;", "};"]
    return "\r\n".join(L) + "\r\n"


def _crop(a, tx, ty):
    S = a.shape[0]
    xs = np.clip(np.arange(tx * PITCH - BORDER, tx * PITCH - BORDER + TILE), 0, S - 1)
    ys = np.clip(np.arange(ty * PITCH - BORDER, ty * PITCH - BORDER + TILE), 0, S - 1)
    return a[np.ix_(ys, xs)]


LAYER_DIR = {}   # ground texture name -> the game folder it was found in, when that is not the usual one


def layer_dir(name):
    """Game folder a ground texture lives in: Livonia's (en_) are in surfaces_bliss, Chernarus's in surfaces."""
    return LAYER_DIR.get(name) or ("surfaces_bliss" if name.startswith("en_") else
                                   "surfaces_takistan" if name.startswith("nasdara_") else "surfaces")


def layer_base(name, prefix, upper=False):
    """Path of a ground texture without its ending: your own textures sit in the map's data, stock ones in the game's."""
    from . import ground
    if name in ground.NAMES:
        return ground.base_path(name, prefix)
    return f"{'DZ' if upper else 'dz'}\\{layer_dir(name)}\\data\\terrain\\{name}"


def check_layers(work_drive, log):
    """Confirms the vanilla ground textures exist on the work drive. Returns the set of usable layer indexes."""
    base = os.path.join(work_drive, "DZ", "surfaces", "data", "terrain")
    usable = set()
    if not os.path.isdir(base):
        log(f"WARNING: {base} not found, so ground textures could not be checked.")
        return set(range(len(LAYERS)))
    listing = {}
    for dname in ("surfaces", "surfaces_bliss", "surfaces_takistan", "surfaces_sakhal"):
        dd = os.path.join(work_drive, "DZ", dname, "data", "terrain")
        listing[dname] = {f.lower() for f in os.listdir(dd)} if os.path.isdir(dd) else set()
    LAYER_DIR.clear()
    from . import surface as _surface
    snow_at = [b for b, nm in enumerate(_surface.SETS) if nm == "snow"] or ([0] if _surface.GROUND.get("name") == "snow" else [])
    if snow_at:
        if not _surface.GROUNDS["snow"].get("resolved"):
            _surface.resolve_snow(listing["surfaces_sakhal"], log)
        for b in snow_at:              # the snow set's real Sakhal names, for this check and the rest of the build
            for k, nm in enumerate(_surface.GROUNDS["snow"]["layers"]):
                if 7 * b + k < len(LAYERS):
                    LAYERS[7 * b + k] = nm
    desert_at = [b for b, nm in enumerate(_surface.SETS) if nm == "desert"] or ([0] if _surface.GROUND.get("name") == "desert" else [])
    if desert_at:
        if not _surface.GROUNDS["desert"].get("resolved"):
            _surface.resolve_desert(listing["surfaces_takistan"], log)
        for b in desert_at:            # the desert set's real Nasdara names
            for k, nm in enumerate(_surface.GROUNDS["desert"]["layers"]):
                if 7 * b + k < len(LAYERS):
                    LAYERS[7 * b + k] = nm
    from . import ground as _ground
    for i, name in enumerate(LAYERS):
        if name in _ground.NAMES:   # your own texture: its files travel with the map
            usable.add(i)
            continue
        need = [f"{name}.rvmat", f"{name}_ca.paa", f"{name}_nopx.paa"]
        first = layer_dir(name)
        if any(f not in listing[first] for f in need):
            for other in listing:
                if all(f in listing[other] for f in need):
                    LAYER_DIR[name] = other
                    break
        have = listing[layer_dir(name)]
        missing = [f for f in need if f not in have]
        if missing:
            log(f"WARNING: ground texture '{name}' is missing files ({', '.join(missing)}); swapping it for another.")
        else:
            usable.add(i)
    if 0 not in usable and LAYERS[0] != "cp_gravel":
        log(f"WARNING: '{LAYERS[0]}' was not found on the work drive, so beaches fall back to the stock gravel texture.")
        LAYERS[0] = "cp_gravel"
        if all(f in listing["surfaces"] for f in ("cp_gravel.rvmat", "cp_gravel_ca.paa", "cp_gravel_nopx.paa")):
            usable.add(0)
    if 0 not in usable:
        raise RuntimeError("The base ground texture cp_gravel is missing from P:\\DZ\\surfaces\\data\\terrain. "
                           "Run Extract Game Data in DayZ Tools again.")
    return usable


def export_project(h, spec, locs, roads, work_drive, log=print, progress=lambda f: None, usable_layers=None, navmesh=None,
                   library=None, locations_dir=None, regenerate=False, mods=None, brand=False, game=None):
    """Writes <work_drive>\\DownBadAtlas\\<class>\\{world,data,source}. Returns a dict of paths and facts."""
    size_m = int(spec["size_m"])
    n = h.shape[0]
    cls_name = class_name(spec["name"])
    prefix = f"{ROOT}\\{cls_name}"
    import time as _time
    spec["_build_stamp"] = int(_time.time()) % 2000000000      # this build's own number, readable from inside the game
    root = os.path.join(work_drive, ROOT, cls_name)
    d_world, d_data, d_src = (os.path.join(root, x) for x in ("world", "data", "source"))
    d_layers = os.path.join(d_data, "layers")
    for d in (d_world, d_layers, d_src):
        os.makedirs(d, exist_ok=True)
    for f in os.listdir(d_layers):  # stale tiles from an earlier, different build
        os.remove(os.path.join(d_layers, f))

    log("Painting ground textures and satellite image at 1 m per pixel...")
    sat, cls, forest = render(h, spec, locs, roads, size_m, log=log, want_classes=True)
    progress(0.35)
    # the ground textures laid in the tiles: on a map with several biomes, kind k of biome b is layer 7 * b + k.
    # cls itself stays the kind of ground (0..6), which is what the planting needs.
    from . import surface as _surf
    mat = cls if _surf.LAST_BIO is None else (cls.astype(np.uint8) + 7 * _surf.LAST_BIO).astype(np.uint8)
    if usable_layers is not None and len(usable_layers) < len(LAYERS):
        for i in range(len(LAYERS)):
            if i not in usable_layers:
                rep = next((r for r in FALLBACK[i] if r in usable_layers), 0)
                mat[mat == i] = rep

    nt = int(math.ceil(size_m / PITCH))
    tex_cell = 30.0 if size_m == 15360 else TEX_CELL  # keeps the ground-texture grid a power of two (512 across)
    per_tile = int(round(PITCH / tex_cell))
    tcells = int(round(size_m / tex_cell))
    if tcells & (tcells - 1) or n & (n - 1):
        raise ValueError(f"This map size cannot be loaded by the game: grids of {n} and {tcells} are not powers of two.")
    mat_grid = np.zeros((tcells, tcells), dtype=np.uint16)
    materials = [""]
    import io
    from concurrent.futures import ThreadPoolExecutor
    buf = io.BytesIO()
    Image.new("RGBA", (TILE, TILE), (128, 128, 255, 255)).save(buf, "PNG", compress_level=1)
    flat_bytes = buf.getvalue()  # every tile's flat normal map is the same file: encode it once
    swapped = 0

    def tile(t):
        ty, tx = t
        c = _crop(mat, tx, ty)
        counts = np.bincount(c.ravel(), minlength=len(LAYERS))
        # the four commonest grounds of this tile, whatever they are. (It used to keep layer 0 - beach sand on the
        # tropical set - in every tile whether it had any or not, so in a town tile of grass, tall grass and jungle
        # floor every painted soil or concrete mark lost its slot and came out as sand.)
        present = [int(i) for i in np.argsort(-counts, kind="stable") if counts[i] > 0]
        keep = sorted(present[:4]) or [0]
        for extra in present[4:]:
            rep = next((r for r in FALLBACK[extra] if r in keep), keep[0])
            c = np.where(c == extra, rep, c)
        lut = np.zeros((len(LAYERS), 4), dtype=np.uint8)
        for slot, layer in enumerate(keep):
            lut[layer] = SLOT_COLORS[slot]
        tag = f"{tx:03d}_{ty:03d}"
        Image.fromarray(lut[c], "RGBA").save(os.path.join(d_layers, f"m_{tag}_lca.png"), compress_level=1)
        s = np.dstack([_crop(sat, tx, ty), np.full((TILE, TILE), 255, np.uint8)])
        Image.fromarray(s, "RGBA").save(os.path.join(d_layers, f"s_{tag}_lco.png"), compress_level=1)
        with open(os.path.join(d_layers, f"n_{tag}_nohq.png"), "wb") as f:
            f.write(flat_bytes)
        rv = f"p_{tx:03d}-{ty:03d}_" + "_".join(f"l{l:02d}" for l in keep) + ".rvmat"
        with open(os.path.join(d_layers, rv), "w", newline="") as f:
            f.write(_rvmat(prefix, tx, ty, keep, size_m))
        return rv, len(present) > 4

    # tiles are independent, so several are written at once (image packing does not hold Python up)
    with ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2)))) as ex:
        for ty in range(nt):
            for tx, (rv, sw) in enumerate(ex.map(tile, [(ty, tx) for tx in range(nt)])):
                swapped += int(sw)
                materials.append(f"{prefix}\\data\\layers\\{rv}")
                idx = len(materials) - 1
                mat_grid[ty * per_tile:(ty + 1) * per_tile, tx * per_tile:(tx + 1) * per_tile] = idx
            progress(0.35 + 0.45 * (ty + 1) / nt)
    log(f"Wrote {nt * nt} layer tiles" + (f" ({swapped} had more than 4 ground textures and were simplified to 4)" if swapped else ""))

    world_objects = []
    object_report = None
    server_objects = []
    if library and library.get("models"):
        from . import edits as _edits
        def _ground_at(x, z, _h=h, _n=h.shape[0], _c=spec["size_m"] / h.shape[0]):
            fc, fr = min(_n - 1.001, max(0.0, x / _c)), min(_n - 1.001, max(0.0, (_n - 1) - z / _c))
            c0, r0 = int(fc), int(fr)
            u, v = fc - c0, fr - r0
            return (_h[r0, c0] * (1 - u) + _h[r0, c0 + 1] * u) * (1 - v) + (_h[r0 + 1, c0] * (1 - u) + _h[r0 + 1, c0 + 1] * u) * v
        def _slope_at(x, z, other=False, _h=h, _n=h.shape[0], _c=spec["size_m"] / h.shape[0]):
            """East and north slope of the land triangle over this point. The game splits each square of land into
            two triangles along the south-east to north-west diagonal and takes the land as flat on each."""
            fc, fn = min(_n - 1.001, max(0.0, x / _c)), min(_n - 1.001, max(0.0, z / _c))
            c0, k = int(fc), int(fn)
            u, v = fc - c0, fn - k
            rs = (_n - 1) - k                       # row of the square's south edge (row 0 is north)
            sw, se, nw, ne = _h[rs, c0], _h[rs, c0 + 1], _h[rs - 1, c0], _h[rs - 1, c0 + 1]
            if other:                                # the square split along the other diagonal (south-west to north-east)
                if u >= v:
                    return float(se - sw) / _c, float(ne - se) / _c
                return float(ne - nw) / _c, float(nw - sw) / _c
            if u <= 1.0 - v:
                return float(se - sw) / _c, float(nw - sw) / _c
            return float(ne - nw) / _c, float(ne - se) / _c
        ed = _edits.load(cls_name, library, log, game, ground=_ground_at, work_drive=work_drive, slope=_slope_at,
                         follow=spec.get("edits_follow_slope") is True,
                         counter=spec.get("edits_counter_slope") is True, record=0 if spec.get("_preview") else spec["_build_stamp"])  # towns and bases built by hand in Architect (.dze files)
        spec["_edit_clear"], spec["_edit_deleted"] = ed["clear"], ed["deleted"]
        if ed["pavement"] and spec.get("edits_fit_land") is True:
            _edits.fit_land(h, spec["size_m"], ed["pavement"], log)
        world_objects, object_report = _populate(h, spec, locs, roads, forest, cls, library, locations_dir, regenerate, log, mods)
        edit_objs, gone = _edits.without_plants_under(ed["objects"], ed.get("studio_clear"))
        if gone:
            log(f"Studio: {gone:,} trees and bushes from the edit files stood where you placed buildings by hand; they are left out.")
        world_objects = list(world_objects) + edit_objs
        given = spec.get("_given_objects") or []
        if given:        # objects designed outside Atlas: placed exactly as given, height included
            world_objects += [(_edits.matrix((float(o["x"]), float(o["y"]), float(o["z"])),
                                             (float(o.get("yaw") or 0), float(o.get("pitch") or 0), float(o.get("roll") or 0)),
                                             float(o.get("scale") or 1.0)), str(o["model"]).lower().replace("/", "\\").lstrip("\\"))
                              for o in given]
            log(f"Given objects: {len(given):,} placed exactly as designed.")
        spec["_edit_clear"], spec["_edit_deleted"] = [], []
        server_objects = ed["server"]
    else:
        log("No asset library yet (press Scan assets): building bare land without objects.")
    wrp_path = os.path.join(d_world, f"{cls_name}.wrp")
    # Mod models placed on the map are copied into the map's own mod under DownBad folder names, so the map file
    # points at those names. The original paths are kept in the project so the copy step can find the files.
    from . import packs as _packs
    ours = set(_packs.tops())   # ready-made DownBad packs: already ours, written into the mod as they are
    plain_objects = list(world_objects)          # before any renaming, for the picture of the built map
    if spec.get("land_only") and not spec.get("_preview"):
        try:      # every object as Terrain Builder import files (for the "Get files" pack), with the original paths
            from . import tbexport as _tb
            _tb.write(d_src, h, size_m, plain_objects, library, log)
        except Exception as e:  # never stops a build
            log(f"WARNING: the Terrain Builder object files could not be written ({e}).")
    used_packs = {str(nm).split("\\")[0].lower() for _, nm in world_objects} & ours
    # packs marked "always" go into every map, used or not, so their buildings can be placed in Architect
    used_packs = sorted(used_packs | {t for t in ours if _packs.info(t).get("always")})
    original_models = sorted({str(nm).lower() for _, nm in world_objects if str(nm).split("\\")[0].lower() not in ({"dz"} | ours)})
    _b = lambda nm: nm
    if brand:
        from .unpack import brand_top
        def _b(nm):
            top, sep, rest = str(nm).partition("\\")
            return nm if top.lower() == "dz" or top.lower() in ours or not sep else brand_top(top) + sep + rest
        world_objects = [(m, _b(nm)) for m, nm in world_objects]
    # green jungle plants grown as ground plants on the jungle floor: their models travel with the map too
    from . import ground as _ground
    from . import surface as _surface
    plants = _ground.use_jungle((library or {}).get("models"), _surface.jungle_floor(spec), _b)
    if plants:
        original_models = sorted(set(original_models) | set(plants))
        log(f"Jungle ground plants: {', '.join(_ground.EXTRA)}")
    write_wrp(wrp_path, h, size_m, tex_cell, mat_grid, materials, world_objects)
    log(f"Wrote world file ({os.path.getsize(wrp_path) // 1024:,} KB, {len(world_objects):,} objects)")

    # support textures
    rng = np.random.default_rng(5)
    mid = (128 + rng.normal(0, 7, (1024, 1024))).clip(90, 170).astype(np.uint8)
    Image.fromarray(np.dstack([mid, mid, mid, np.full_like(mid, 255)]), "RGBA").save(os.path.join(d_data, f"{cls_name}_middlesat_mco.tga"))
    out = np.zeros((1024, 1024, 4), np.uint8); out[...] = (120, 126, 112, 255)
    if int((spec.get("terrain") or {}).get("gen", 1) or 1) >= 2:
        # Beyond the map edge the game keeps drawing ground. It is coloured like the land along this map's
        # own border (so the join cannot be seen from a distance) and textured with this map's grass, and
        # terrain synth is switched on so it rolls on as hills, the way Bitterroot and PNW do it.
        b = max(8, sat.shape[0] // 40)
        rim = np.concatenate([sat[:b].reshape(-1, 3), sat[-b:].reshape(-1, 3), sat[:, :b].reshape(-1, 3), sat[:, -b:].reshape(-1, 3)])
        lum = rim.astype(np.float32).mean(1)
        green = rim[(rim[:, 1].astype(int) >= rim[:, 2].astype(int)) & (lum > 25)]
        col = np.median(green if len(green) > 100 else sat[::7, ::7].reshape(-1, 3), axis=0).astype(np.uint8)
        out[..., :3] = col
        edge_biome = 0
        if _surf.LAST_BIO is not None:
            lb = _surf.LAST_BIO
            rim_b = np.concatenate([lb[:b].ravel(), lb[-b:].ravel(), lb[:, :b].ravel(), lb[:, -b:].ravel()])
            edge_biome = int(np.bincount(rim_b).argmax())
        spec["_outside"] = dict(layer=LAYERS[7 * edge_biome + GRASS], color=[int(c) for c in col])
    Image.fromarray(out, "RGBA").save(os.path.join(d_data, f"{cls_name}_outsidesat_co.tga"))
    gn = np.zeros((512, 512, 4), np.uint8); gn[...] = (127, 127, 0, 255)
    Image.fromarray(gn, "RGBA").save(os.path.join(d_data, f"{cls_name}_global_nohq.tga"))
    with open(os.path.join(d_data, "textures.lst"), "w", newline="") as f:
        f.write("\r\n".join(f"{prefix}\\data\\{cls_name}_{x}" for x in ("global_nohq.tga", "middlesat_mco.tga", "outsidesat_co.tga")) + "\r\n")
    with open(os.path.join(d_data, "config.cpp"), "w", newline="") as f:
        f.write(f"class CfgPatches\r\n{{\r\n\tclass dba_{cls_name}_data\r\n\t{{\r\n\t\tunits[] = {{}};\r\n\t\tweapons[] = {{}};\r\n"
                f"\t\trequiredVersion = 0.1;\r\n\t\trequiredAddons[] = {{}};\r\n\t}};\r\n}};\r\n")

    _write_world_config(d_world, cls_name, prefix, spec, locs, h, navmesh, game=game, log=log)

    # source: everything needed to regenerate, edit later, or open in Terrain Builder
    sat_im = Image.fromarray(sat)
    sat_im.save(os.path.join(d_src, "satellite.png"), compress_level=3)
    # the same picture, small enough to be one texture: Architect shows it as its map (M)
    # and once more with every building, wall, wreck and road piece drawn on it, for the painter and for
    # Architect's map (M). The ground itself keeps the clean picture.
    built = _built_picture(sat_im.convert("RGB"), plain_objects, library, size_m, log)
    lots = (spec.get("_wild") or {}).get("sites") or spec.get("_lots") or []    # building lots, or the generator's building spots
    _mark_lots(built, lots, size_m, 7, True)          # a small red X on every building lot, with its number
    built.save(os.path.join(d_src, "satellite_built.png"), compress_level=3)
    small = built.resize((4096, 4096), Image.BOX)
    _mark_lots(small, lots, size_m, 4, False)
    small.save(os.path.join(d_data, f"{cls_name}_satmap_co.png"), compress_level=3)
    del sat_im, built, small
    legend = [(127, 127, 127), (150, 110, 60), (172, 211, 115), (255, 240, 76), (0, 255, 255), (0, 0, 0), (255, 0, 255)]
    Image.fromarray(np.array(legend, np.uint8)[cls % 7]).save(os.path.join(d_src, "mask.png"), compress_level=3)
    Image.fromarray(forest).save(os.path.join(d_src, "forest_zones.png"), compress_level=3)
    if _COVER is not None:
        Image.fromarray(_COVER).save(os.path.join(d_src, "cover.png"), compress_level=3)
    if _STUDIO is not None:
        with open(os.path.join(d_src, "studio_objects.bin"), "wb") as f_:
            f_.write(_STUDIO)
    cell = size_m / n
    with open(os.path.join(d_src, "heightmap.asc"), "w") as f:
        f.write(f"ncols         {n}\nnrows         {n}\nxllcorner     200000.000000\nyllcorner     0.000000\n"
                f"cellsize      {cell:.6f}\nNODATA_value  -9999\n")
        np.savetxt(f, h, fmt="%.2f")
    with open(os.path.join(d_src, "layers.cfg"), "w", newline="") as f:
        f.write("class Layers\r\n{\r\n" + "".join(
            f"\tclass {nm}\r\n\t{{\r\n\t\tmaterial = \"{layer_base(nm, prefix, True)}.rvmat\";\r\n\t}};\r\n" for nm in LAYERS)
            + "};\r\nclass Legend\r\n{\r\n\tpicture = \"\";\r\n\tclass Colors\r\n\t{\r\n" + "".join(
            f"\t\t{nm}[]={{{{{c[0]},{c[1]},{c[2]}}}}};\r\n" for nm, c in zip(LAYERS, legend)) + "\t};\r\n};\r\n")
    from . import ground as _ground
    _ground.write_files(d_data, prefix, [nm for nm in LAYERS if nm in _ground.NAMES], log)
    clean = [{k: v for k, v in l.items() if not k.startswith("_")} for l in locs]
    # grids worked out again from the land on every build are not saved
    saved = {k: v for k, v in spec.items() if k not in ("_biomes", "_region", "_wetmask", "_given_objects", "_clear")}
    project = dict(format=1, spec=saved, class_name=cls_name, prefix=prefix, locations=clean, roads=roads)
    with open(os.path.join(d_src, "project.json"), "w") as f:
        json.dump(project, f, indent=1)
    progress(0.9)
    return dict(root=root, world=d_world, data=d_data, source=d_src, class_name=cls_name, prefix=prefix,
                wrp=wrp_path, tiles=nt * nt, objects=len(world_objects), object_report=object_report,
                addons=sorted({m.split("\\")[0] for m in original_models}), packs=used_packs,
                server_objects=server_objects, buildings=_buildings(plain_objects),
                models=original_models, brand=bool(brand))


def _buildings(objects):
    """Everything on the map that is not a plant or a rock, as (model, x, y, z, yaw degrees): the server mission
    lists the ones the loot economy knows."""
    import math as _m
    out = []
    for m, nm in objects:
        low = str(nm).lower()
        if any(k in low for k in ("\\plants", "\\tree", "\\bush", "\\rocks", "\\clutter", "trees_", "\\roads")):
            continue
        try:
            out.append((str(nm), float(m[9]), float(m[10]), float(m[11]), _m.degrees(_m.atan2(float(m[6]), float(m[8])))))
        except (TypeError, IndexError, ValueError):
            pass
    return out


def _mark_lots(im, lots, size_m, half, label):
    """Red X marks where the island plan left building ground."""
    if not lots:
        return
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    px = im.size[0] / float(size_m)
    for s in lots:
        x, y = s["x"] * px, (size_m - s["z"]) * px
        for w, col in ((5, (40, 0, 0)), (3, (255, 225, 40) if s.get("big") else (255, 30, 30))):   # yellow: the bigger places
            d.line([(x - half, y - half), (x + half, y + half)], fill=col, width=w if half > 4 else w - 2)
            d.line([(x - half, y + half), (x + half, y - half)], fill=col, width=w if half > 4 else w - 2)
        if label:
            try:
                d.text((x + half + 3, y - 5), s["id"][1:], fill=(255, 235, 235), stroke_width=1, stroke_fill=(40, 0, 0))
            except TypeError:
                d.text((x + half + 3, y - 5), s["id"][1:], fill=(255, 235, 235))


_BUILT_COLORS = dict(road=((58, 58, 62), None), wall=((120, 116, 108), None), wreck=((122, 78, 52), (60, 40, 30)),
                     rail=((84, 74, 66), None), ruin=((150, 142, 128), (70, 66, 60)),
                     military=((128, 138, 108), (52, 58, 44)), industrial=((158, 162, 168), (62, 64, 70)),
                     residential=((186, 150, 128), (84, 62, 52)))
_BUILT_SKIP = {"plant", "rock", "furniture", "underground"}


def _built_picture(im, objects, library, size_m, log=lambda m: None):
    """The satellite picture with what stands on the map drawn in from above: each model as its own outline,
    turned the way it stands. Roads first, buildings last, so roofs sit on top."""
    try:
        from PIL import ImageDraw
        box = {}
        for m in (library or {}).get("models") or []:
            try:
                box[str(m["p"]).lower()] = (m.get("cat") or "other", m["min"], m["max"])
            except Exception:
                pass
        px = im.size[0] / float(size_m)
        order = {"road": 0, "rail": 1, "wall": 2, "wreck": 3}
        todo = []
        for mat, name in objects:
            b = box.get(str(name).lower())
            nm = str(name).lower()
            if not b or b[0] in _BUILT_SKIP or nm in _GREEN:
                continue
            if b[0] == "other" and any(k in nm for k in _GREEN_WORDS):
                continue
            cat, lo, hi = b
            w, l = hi[0] - lo[0], hi[2] - lo[2]
            if cat != "road" and (w * l < 2.5 or max(w, l) < 2.0 or hi[1] - lo[1] < 0.4):
                continue                                   # signs, lamps, clutter: too small to read from the air
            pts = []
            for cx, cz in ((lo[0], lo[2]), (hi[0], lo[2]), (hi[0], hi[2]), (lo[0], hi[2])):
                x = mat[9] + mat[0] * cx + mat[6] * cz
                z = mat[11] + mat[2] * cx + mat[8] * cz
                pts.append((x * px, (size_m - z) * px))
            todo.append((order.get(cat, 4), cat, pts))
        todo.sort(key=lambda t: t[0])
        d = ImageDraw.Draw(im)
        for _, cat, pts in todo:
            fill, edge = _BUILT_COLORS.get(cat, ((170, 166, 158), (72, 70, 66)))
            d.polygon(pts, fill=fill, outline=edge)
        log(f"Map picture: {len(todo):,} buildings, walls, wrecks and road pieces drawn on it.")
    except Exception as e:      # never worth failing a build over
        log(f"Map picture: could not draw the buildings ({e}).")
    return im


_COVER = None
_STUDIO = None


def _studio_objects(objs, cat, size_m):
    """Every tree, bush and rock as six bytes (where it stands, how tall, what kind) for the 3D Studio to draw."""
    try:
        m = np.asarray(objs.mats, dtype=np.float32)
        tags = np.asarray(objs.tags)
        names = np.asarray([str(n).lower() for n in objs.names])
        keep = np.isin(tags, ("tree", "bush", "rock"))
        m, tags, names = m[keep], tags[keep], names[keep]
        tall = {}
        for nm in set(names.tolist()):
            mdl = cat.by_path.get(nm)
            tall[nm] = float(cat.size(mdl)[1]) if mdl else 8.0
        scale = np.sqrt((m[:, 3:6] ** 2).sum(1))
        hgt = np.array([tall[nm] for nm in names.tolist()], np.float32) * scale
        palm = np.array([("palm" in nm or "cocos" in nm or "banana" in nm) for nm in names.tolist()])
        kind = np.where(tags == "rock", 3, np.where(tags == "bush", 2, np.where(palm, 1, 0))).astype(np.uint8)
        rec = np.zeros(len(m), dtype=[("x", "<u2"), ("z", "<u2"), ("h", "u1"), ("k", "u1")])
        rec["x"] = np.clip(m[:, 9] / size_m * 65535.0, 0, 65535).astype(np.uint16)
        rec["z"] = np.clip(m[:, 11] / size_m * 65535.0, 0, 65535).astype(np.uint16)
        rec["h"] = np.clip(hgt * 2.0, 1, 255).astype(np.uint8)
        rec["k"] = kind
        return b"ATL1" + np.uint32(len(rec)).tobytes() + rec.tobytes()
    except Exception:
        return None
_GREEN = set()
_GREEN_WORDS = ("tree", "palm", "bush", "fern", "plant", "clutter", "grass", "rock", "stone", "boulder", "bamboo",
                "jungle", "leaf", "flower", "shrub", "vine", "log_", "stump", "driftwood", "banana", "cocon")


def _cover_picture(objs, size_m, cell=3.0):
    """Where the trees, bushes and rocks actually stand, as a small picture for the map painter: one dot per
    3 m square. Red = rocks, green = trees, blue = bushes."""
    try:
        n = int(round(size_m / cell))
        pic = np.zeros((n, n, 3), dtype=np.uint8)
        m = np.asarray(objs.mats, dtype=np.float32)
        tags = np.asarray(objs.tags)
        if not len(m):
            return pic
        px = np.clip((m[:, 9] / cell).astype(int), 0, n - 1)
        py = np.clip(((size_m - m[:, 11]) / cell).astype(int), 0, n - 1)
        for ch, tag in ((2, "bush"), (1, "tree"), (0, "rock")):
            k = tags == tag
            pic[py[k], px[k], ch] = 255
        return pic
    except Exception:      # never worth failing a build over
        return None


def _populate(h, spec, locs, roads, forest, cls, library, locations_dir, regenerate, log, mods):
    """Generates all objects, writes one editor file per location, and swaps in any edited files."""
    from . import populate, handoff
    objs = populate.populate(h, spec, locs, roads, forest, cls, library, log, mods=mods)
    cat = populate.Catalog(library)
    tags = objs.tags
    global _COVER
    _COVER = _cover_picture(objs, spec["size_m"])
    global _STUDIO
    _STUDIO = _studio_objects(objs, cat, spec["size_m"])
    global _GREEN
    _GREEN = {str(n).lower() for n, t in zip(objs.names, tags) if t in ("tree", "bush", "rock")}
    by_loc = {}
    for i, t in enumerate(tags):
        by_loc.setdefault(t, []).append(i)
    # everything made goes into the world, except each location's own objects, which are added below (they can
    # be swapped for the location's edited file). This used to be a fixed list from before water, railways,
    # story props and scatter existed, so those were made and counted but never reached the world.
    loc_ids = {str(l["id"]) for l in locs}
    keep = [i for i, t in enumerate(tags) if str(t) not in loc_ids]
    out = [(objs.mats[i], objs.names[i]) for i in keep]
    report = dict(edited=[], drafted=[], unknown={})
    index_path = os.path.join(locations_dir, "index.json") if locations_dir else None
    index = {}
    if index_path and os.path.isfile(index_path):
        try:
            index = json.load(open(index_path))
        except (OSError, ValueError):
            index = {}
    for loc in locs:
        idxs = by_loc.get(loc["id"], [])
        mats = [objs.mats[i] for i in idxs]
        names = [objs.names[i] for i in idxs]
        if locations_dir:
            path = handoff.file_for(locations_dir, loc)
            stamp = dict(seed=int(spec.get("seed", 1)), x=loc["x"], z=loc["z"], type=loc["type"], size=loc["size"])
            same = index.get(loc["id"], {}).get("stamp") == stamp and index.get(loc["id"], {}).get("file") == os.path.basename(path)
            if os.path.isfile(path) and same and not regenerate:
                try:
                    mats, names, unknown = handoff.read_location(path, cat)
                    report["edited"].append(loc["name"])
                    if unknown:
                        report["unknown"][loc["name"]] = sorted(set(unknown))[:12]
                except (OSError, ValueError) as e:
                    log(f"WARNING: could not read {os.path.basename(path)} ({e}); using a fresh draft for {loc['name']}")
                    handoff.write_location(path, mats, names)
            else:
                handoff.write_location(path, mats, names)
                report["drafted"].append(loc["name"])
            index[loc["id"]] = dict(stamp=stamp, file=os.path.basename(path), name=loc["name"])
        out += list(zip(mats, names))
    if index_path:
        os.makedirs(locations_dir, exist_ok=True)
        with open(index_path, "w") as f:
            json.dump(index, f, indent=1)
    if report["edited"]:
        log("Using the location files already in the project for: " + ", ".join(report["edited"]))
    if report["drafted"]:
        log("Wrote new draft location files for: " + ", ".join(report["drafted"]))
    for name, items in report["unknown"].items():
        log(f"WARNING: {name} has objects that are not in the asset library and were left out: {', '.join(items)}")
    return out, report


def _write_world_config(d_world, cls_name, prefix, spec, locs, h, navmesh=None, game=None, log=print):
    size_m = int(spec["size_m"])
    n = h.shape[0]
    half = size_m / 2
    nav = open(os.path.join(HERE, "templates", "cfgNavmesh.hpp")).read()
    seed = spawn_point(locs, h, size_m)       # on dry, walkable land: pathing islands not joined to this point are dropped
    nav = nav.replace("{NAVMESH}", navmesh or f"{prefix}\\navmesh\\{cls_name}.nm").replace("{SEED}", f"{seed[0]:.0f}, 0, {seed[2]:.0f}")
    with open(os.path.join(d_world, "cfgNavmesh.hpp"), "w", newline="") as f:
        f.write(nav)

    names = []
    for l in locs:
        safe = re.sub(r"[^A-Za-z0-9]", "", l["name"]) or l["id"]
        label = l["name"].replace('"', "'")
        names.append(f"class {TYPES[l['type']]['map_type']}_{l['id']}_{safe}\r\n{{\r\n\tname = \"{label}\";\r\n"
                     f"\tposition[] = {{{l['x']:.2f}, {l['z']:.2f}}};\r\n\ttype = \"{TYPES[l['type']]['map_type']}\";\r\n}};\r\n")
    with open(os.path.join(d_world, "cfgNames.hpp"), "w", newline="") as f:
        f.write("".join(names))

    spawn = spawn_point(locs, h, size_m)
    air = next((l for l in locs if l["type"] == "airfield" and "strip" in l), None)
    if air:
        a = math.radians(air["angle"])
        ca, sa = math.cos(a), math.sin(a)
        L = air["strip"]["length"] / 2
        ex, ez = air["x"] + L * ca, air["z"] + L * sa
        wx, wz = air["x"] - L * ca, air["z"] - L * sa
        ils = (f"\t\tilsPosition[] = {{{wx:.1f}, {wz:.1f}}};\r\n\t\tilsDirection[] = {{{-ca:.4f}, 0.08, {-sa:.4f}}};\r\n"
               f"\t\tilsTaxiOff[] = {{{air['x']:.1f}, {air['z']:.1f}, {ex:.1f}, {ez:.1f}}};\r\n"
               f"\t\tilsTaxiIn[] = {{{ex:.1f}, {ez:.1f}, {air['x']:.1f}, {air['z']:.1f}}};\r\n")
    else:
        ils = (f"\t\tilsPosition[] = {{{half:.1f}, {half:.1f}}};\r\n\t\tilsDirection[] = {{-1.0, 0.08, 0.0}};\r\n"
               f"\t\tilsTaxiOff[] = {{{half:.1f}, {half:.1f}, {half + 100:.1f}, {half:.1f}}};\r\n"
               f"\t\tilsTaxiIn[] = {{{half + 100:.1f}, {half:.1f}, {half:.1f}, {half:.1f}}};\r\n")
    used = "".join(f"\t\t\tmaterial{i + 1} = \"{layer_base(nm, prefix, True)}.rvmat\";\r\n" for i, nm in enumerate(LAYERS))
    title = spec["name"].replace('"', "'")
    from . import ground as _ground
    own_grounds = [nm for nm in LAYERS if nm in _ground.NAMES]
    custom_ground = _ground.config(own_grounds)
    # footsteps go in a small pack of their own (see pipeline): this file passes through Bohemia's Binarize, which
    # stops when it is asked to load game sound addons that are not unpacked on the work drive
    spec["_step_sounds"] = _ground.step_sounds(own_grounds, game, log)
    needs = '"DZ_Data", "DZ_Surfaces", "DZ_Surfaces_Bliss", "DZ_Worlds_Chernarusplus_World"'
    clutter = _ground.clutter_config()
    clutter_decl = ""
    _out = spec.get("_outside")
    outside_synth = "true" if _out else "false"
    outside_base = layer_base(_out["layer"], prefix, upper=True) if _out else "DZ\\surfaces\\data\\terrain\\cp_gravel"
    cfg = f"""// Generated by DownBad Atlas. Edit the map in the app, not here: this file is rewritten on every build.
// The world inherits from ChernarusPlus, as working community terrains do, so it picks up every setting
// the current game version expects (sky, lighting, weather, sound, clutter). Only map-specific values are set here.
class CfgPatches
{{
	class dba_{cls_name}_world
	{{
		units[] = {{}};
		weapons[] = {{}};
		requiredVersion = 0.1;
		requiredAddons[] = {{{needs}}};
	}};
}};

{custom_ground}class CfgWorlds
{{
	class DefaultLighting;
	class CAWorld;
	class ChernarusPlus: CAWorld
	{{
		class Grid;
{clutter_decl}	}};
	class {cls_name}: ChernarusPlus
	{{
{clutter}		worldId = 2;
		cutscenes[] = {{}};
		description = "{title}";
		icon = "";
		worldName = "{prefix}\\world\\{cls_name}.wrp";
		arcSatMap = "{prefix}\\data\\{cls_name}_satmap_co.paa";
		pictureMap = "";
		pictureShot = "";
		oceanMaterial = "{{11D1156E1D9DADF0}}Graphics/Materials/water/oceanold_samplemap.emat";
		oceanNiceMaterial = "{{11D1156E1D9DADF0}}Graphics/Materials/water/oceanold_samplemap.emat";
		oceanStormMaterial = "{{11D1156E1D9DADF0}}Graphics/Materials/water/oceanold_samplemap.emat";
		atlasBuild = {int(spec.get("_build_stamp") or 0)};

		class Navmesh
		{{
			#include "cfgNavmesh.hpp"
		}};

		longitude = 30.0;
		latitude = -45.0;
		startTime = "12:00";
		startDate = "11/6/2024";
		centerPosition[] = {{{half:.1f}, {half:.1f}, 300.0}};
		seagullPos[] = {{{half:.1f}, 150.0, {half:.1f}}};

		class UsedTerrainMaterials
		{{
{used}		}};

		midDetailTexture = "{prefix}\\data\\{cls_name}_middlesat_mco.paa";
		terrainNormalTexture = "{prefix}\\data\\{cls_name}_global_nohq.paa";

		class OutsideTerrain
		{{
			satellite = "{prefix}\\data\\{cls_name}_outsidesat_co.paa";
			enableTerrainSynth = {outside_synth};
			class Layers
			{{
				class Layer0
				{{
					nopx = "{outside_base}_nopx.paa";
					texture = "{outside_base}_ca.paa";
				}};
			}};
		}};

		class Names
		{{
			#include "cfgNames.hpp"
		}};

{ils}		drawTaxiway = false;
		class SecondaryAirports {{}};
		class AISpawnerParams {{}};
		class ReplaceObjects {{}};

		class Grid: Grid
		{{
			offsetX = 0.0;
			offsetY = 0.0;
			class Zoom1
			{{
				zoomMax = 0.15;
				format = "XY";
				formatX = "000";
				formatY = "000";
				stepX = 100.0;
				stepY = 100.0;
			}};
			class Zoom2
			{{
				zoomMax = 0.85;
				format = "XY";
				formatX = "00";
				formatY = "00";
				stepX = 1000.0;
				stepY = 1000.0;
			}};
			class Zoom3
			{{
				zoomMax = 1e+030;
				format = "XY";
				formatX = "0";
				formatY = "0";
				stepX = 10000.0;
				stepY = 10000.0;
			}};
		}};

		class Sounds
		{{
			sounds[] = {{}};
		}};
		class Ambient {{}};
	}};
}};

class CfgWorldList
{{
	class {cls_name} {{}};
}};
"""
    with open(os.path.join(d_world, "config.cpp"), "w", newline="") as f:
        f.write(cfg.replace("\r\n", "\n").replace("\n", "\r\n"))


def spawn_point(locs, h, size_m):
    """(x, y, z) on land: the first settlement if there is one, else the first location, else the highest ground."""
    n = h.shape[0]
    cell = size_m / n
    pick = next((l for l in locs if l["type"] in ("city", "town", "village")), locs[0] if locs else None)
    if pick:
        return (pick["x"] + 6.0, pick["height"], pick["z"] + 6.0)
    gy, gx = np.unravel_index(int(np.argmax(h)), h.shape)
    return (gx * cell, float(h[gy, gx]), (n - 1 - gy) * cell)


def write_mission(out_dir, cls_name, spawn, locs=()):
    d = os.path.join(out_dir, "Missions", f"atlas.{cls_name}")
    os.makedirs(d, exist_ok=True)
    spots = "\n".join(f'\t\tm_Spots.Insert("{l["x"]:.1f} 0 {l["z"]:.1f}");  // {l["name"]}' for l in locs)
    init = f"""// Test mission written by DownBad Atlas: drops you on the map so you can look around.
// Hold E (lean right) to fly where you are looking. Hold Q (lean left) to fly fast.
// Press C (crouch) to jump to the next location. You cannot be hurt.
// The player is created once the mission has started. Creating it inside main() crashes the game.

void main()
{{
}}

class AtlasTestMission : MissionGameplay
{{
	ref array<vector> m_Spots;
	int m_Spot = -1;
	float m_SkyTimer;

	// One weather value, held: the limits stop the game's own weather from drifting it back.
	void AtlasHold(WeatherPhenomenon ph, float v)
	{{
		if (!ph)
			return;
		ph.SetLimits(v, v);
		ph.SetForecastChangeLimits(0, 0);
		ph.Set(v, 0, 86400);
	}}

	// Clear sky with no fog and no ground haze, so the land can be judged from far away.
	void AtlasClearSky()
	{{
		Weather w = GetGame().GetWeather();
		if (!w)
			return;
		w.MissionWeather(true);
		AtlasHold(w.GetOvercast(), 0.1);
		AtlasHold(w.GetRain(), 0);
		AtlasHold(w.GetFog(), 0);
		AtlasHold(w.GetSnowfall(), 0);
		w.SetDynVolFogDistanceDensity(0, 0);
		w.SetDynVolFogHeightDensity(0, 0);
		w.SetDynVolFogHeightBias(0, 0);
		w.SetStorm(0, 1.0, 3600);
	}}

	override void OnUpdate(float timeslice)
	{{
		super.OnUpdate(timeslice);

		m_SkyTimer += timeslice;
		if (m_SkyTimer > 5.0)
		{{
			m_SkyTimer = 0;
			AtlasClearSky();
		}}

		PlayerBase player = PlayerBase.Cast(GetGame().GetPlayer());
		if (!player || !m_Spots)
			return;

		float speed = 0;
		if (GetUApi().GetInputByName("UALeanRight").LocalValue() > 0)
			speed = 45;
		if (GetUApi().GetInputByName("UALeanLeft").LocalValue() > 0)
			speed = 350;
		if (speed > 0)
		{{
			vector dir = GetGame().GetCurrentCameraDirection();
			vector p = player.GetPosition();
			p = p + (dir * (speed * timeslice));
			float ground = GetGame().SurfaceY(p[0], p[2]) + 0.3;
			if (p[1] < ground)
				p[1] = ground;
			player.SetPosition(p);
		}}

		if (m_Spots.Count() > 0 && GetUApi().GetInputByName("UAStance").LocalPress())
		{{
			m_Spot = m_Spot + 1;
			if (m_Spot >= m_Spots.Count())
				m_Spot = 0;
			vector t = m_Spots.Get(m_Spot);
			t[1] = GetGame().SurfaceY(t[0], t[2]) + 60;
			player.SetPosition(t);
		}}
	}}

	override void OnMissionStart()
	{{
		super.OnMissionStart();

		m_Spots = new array<vector>;
{spots}

		GetGame().GetWorld().SetDate(2024, 6, 11, 12, 0);
		AtlasClearSky();

		vector pos = "{spawn[0]:.1f} 0 {spawn[2]:.1f}";
		pos[1] = GetGame().SurfaceY(pos[0], pos[2]);

		Entity ent = GetGame().CreatePlayer(null, "SurvivorM_Mirek", pos, 0, "NONE");
		PlayerBase player = PlayerBase.Cast(ent);
		if (!player)
		{{
			Print("[Atlas] ERROR: could not create player");
			return;
		}}
		GetGame().SelectPlayer(null, player);
		player.SetAllowDamage(false);
		player.GetInventory().CreateInInventory("TShirt_Green");
		player.GetInventory().CreateInInventory("Jeans_Blue");
		player.GetInventory().CreateInInventory("AthleticShoes_Blue");
	}}
}}

Mission CreateCustomMission(string path)
{{
	return new AtlasTestMission();
}}
"""
    with open(os.path.join(d, "init.c"), "w", newline="") as f:
        f.write(init.replace("\n", "\r\n"))
    return d
