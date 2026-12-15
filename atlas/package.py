"""Get files: everything a built map is made of, gathered into one folder (and a zip of it) with a README that
explains how to play it, run it on a server, publish it to the Steam Workshop and open it in Terrain Builder."""
import json
import os
import re
import shutil
import time
import zipfile

from PIL import Image

from . import export


def _safe(name):
    s = re.sub(r"[^A-Za-z0-9 _.-]", "", str(name)).strip() or "Map"
    return s[:60]


def _copy(src, dst, log, label):
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
        return True
    if os.path.isfile(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return True
    log(f"  (skipped {label}: not found at {src})")
    return False


def make(name, code, settings, paths, job):
    log = job.log
    cls = export.class_name(name)
    out_dir = settings.get("output_dir") or paths.get("output_dir")
    work = paths["work_drive"]
    src = os.path.join(work, export.ROOT, cls, "source")
    mod = os.path.join(out_dir, "@Atlas_" + cls)
    if not os.path.isdir(mod):
        raise RuntimeError(f"'{name}' has not been built yet. Press BUILD MAP first, then Get files.")
    dest = os.path.join(out_dir, f"{_safe(name)} - All files")
    if os.path.isdir(dest):
        shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    info = {}
    try:
        info = dict(json.load(open(os.path.join(src, "project.json"))).get("spec") or {})
    except (OSError, ValueError, AttributeError):
        pass
    from .pipeline import VERSION
    info["version"] = VERSION
    size_m = int(info.get("size_m") or 0)
    grid = int(info.get("grid") or 0)
    steps = [
        ("the mod", mod, os.path.join(dest, "1 - Mod", "@Atlas_" + cls)),
        ("the server mission", os.path.join(out_dir, "Missions", f"dayzOffline.{cls}"), os.path.join(dest, "2 - Server", "mpmissions", f"dayzOffline.{cls}")),
        ("the server key", os.path.join(mod, "Keys"), os.path.join(dest, "2 - Server", "keys")),
        ("the heightmap", os.path.join(src, "heightmap.asc"), os.path.join(dest, "3 - Terrain Builder", "heightmap.asc")),
        ("the satellite image", os.path.join(src, "satellite.png"), os.path.join(dest, "3 - Terrain Builder", "satellite.png")),
        ("the ground mask", os.path.join(src, "mask.png"), os.path.join(dest, "3 - Terrain Builder", "mask.png")),
        ("the ground layer list", os.path.join(src, "layers.cfg"), os.path.join(dest, "3 - Terrain Builder", "layers.cfg")),
        ("the object files", os.path.join(src, "terrain_builder"), os.path.join(dest, "3 - Terrain Builder", "objects")),
        ("the Economy editor project", os.path.join(out_dir, "CETool", cls), os.path.join(dest, "4 - Economy editor (CE tool)")),
        ("the AI pathing kit", os.path.join(out_dir, f"Make-navmesh-{cls}.bat"), os.path.join(dest, "5 - AI pathing", f"Make-navmesh-{cls}.bat")),
        ("the building lots list", os.path.join(out_dir, f"{cls}-building-lots.txt"), os.path.join(dest, "Building lots.txt")),
        ("the building lots data", os.path.join(out_dir, f"{cls}-building-lots.json"), os.path.join(dest, "Building lots.json")),
        ("the map picture", os.path.join(out_dir, "CETool", cls, "map.png"), os.path.join(dest, "6 - Pictures", "map.png")),
        ("the satellite with roads", os.path.join(src, "satellite_built.png"), os.path.join(dest, "6 - Pictures", "satellite with roads.png")),
        # the map's whole working folder from the P: drive (world, ground materials and textures, sources), laid
        # out so it can be copied straight onto P: and every path inside it is right
        ("the work drive folder", os.path.join(work, export.ROOT, cls), os.path.join(dest, "7 - Work drive (P)", export.ROOT, cls)),
    ]
    for i, (label, a, b) in enumerate(steps):
        job.progress = 0.05 + 0.6 * i / len(steps)
        log(f"Copying {label}...")
        _copy(a, b, log, label)
    # a Steam Workshop preview picture (512 x 512) and a bigger one, from the map picture
    pic = os.path.join(dest, "6 - Pictures", "map.png")
    if os.path.isfile(pic):
        try:
            im = Image.open(pic).convert("RGB")
            im.resize((512, 512), Image.LANCZOS).save(os.path.join(dest, "6 - Pictures", "Workshop preview 512.jpg"), quality=88)
            im.resize((1024, 1024), Image.LANCZOS).save(os.path.join(dest, "6 - Pictures", "Workshop picture 1024.jpg"), quality=88)
        except Exception as e:
            log(f"  (the Workshop pictures could not be made: {e})")
    if code:
        with open(os.path.join(dest, "Map code.txt"), "w") as f:
            f.write(f"{code}\n\nPaste this into DownBad Atlas (Use a code...) to get these exact settings back.\n")
    sat = os.path.join(dest, "3 - Terrain Builder", "satellite.png")
    sat_px = 0
    if os.path.isfile(sat):
        try:
            sat_px = Image.open(sat).size[0]
        except Exception:
            pass
    with open(os.path.join(dest, "README.txt"), "w", newline="\r\n") as f:
        f.write(readme(name, cls, size_m, grid, sat_px, info))
    log("Wrote README.txt")
    # the zip, next to the folder
    job.progress = 0.7
    zpath = dest + ".zip"
    log("Packing everything into a zip (big maps take a minute)...")
    files = [os.path.join(r, fn) for r, _, fs in os.walk(dest) for fn in fs]
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for k, p in enumerate(files):
            ext = os.path.splitext(p)[1].lower()
            z.write(p, os.path.relpath(p, os.path.dirname(dest)),
                    compress_type=zipfile.ZIP_STORED if ext in (".png", ".jpg", ".pbo", ".paa") else zipfile.ZIP_DEFLATED)
            job.progress = 0.7 + 0.29 * (k + 1) / max(1, len(files))
    mb = os.path.getsize(zpath) / 1e6
    log(f"Done. Folder: {dest}")
    log(f"Zip: {zpath} ({mb:,.0f} MB)")
    if hasattr(os, "startfile"):
        try:
            os.startfile(dest)  # noqa: the app's own output folder
        except OSError:
            pass
    return dict(folder=dest, zip=zpath)


def readme(name, cls, size_m, grid, sat_px, info):
    km = size_m / 1000.0 if size_m else 0
    cell = (size_m / grid) if size_m and grid else 0
    mpp = (size_m / sat_px) if size_m and sat_px else 1.0
    return f"""DOWNBAD ATLAS - {name}
{'=' * (16 + len(name))}
Made with DownBad Atlas {info.get('version') or ''} on {time.strftime('%Y-%m-%d')}.
Map class name: {cls}    Size: {size_m} x {size_m} m ({km:.1f} km)    Heights: {grid} x {grid} at {cell:g} m
Mod folder: @Atlas_{cls}    Server mission: dayzOffline.{cls}

WHAT IS IN THIS FOLDER
----------------------
1 - Mod                     The finished map as a DayZ mod (@Atlas_{cls}). This is what players need.
2 - Server                  The server mission (mpmissions\\dayzOffline.{cls}) and the server key (keys).
3 - Terrain Builder         Everything to open and edit the map in Terrain Builder: heightmap, satellite image,
                            ground mask, ground layer list, and every object (objects folder).
4 - Economy editor          A project for the CE tool in DayZ Tools (loot, infected and animal zones).
5 - AI pathing              Makes the map's own AI pathing file (navmesh) so infected and animals move properly.
6 - Pictures                The in-game map picture, the satellite with roads, and Workshop preview pictures.
7 - Work drive (P)          The map's whole working folder for the P: drive: world config, ground materials and
                            textures, and sources. Copy the DownBadAtlas folder inside it onto P:\\ (section D).
Building lots.txt / .json   Every flat building spot: number, position (X / Z), size and height.
Map code.txt                Paste into DownBad Atlas to get these exact settings back.


A. PLAY IT YOURSELF
-------------------
1. Copy the folder "1 - Mod\\@Atlas_{cls}" into your DayZ game folder
   (usually C:\\Program Files (x86)\\Steam\\steamapps\\common\\DayZ).
2. Easiest: in DownBad Atlas, press Play. Or use the DayZ launcher: Mods > Add local mod > pick the
   @Atlas_{cls} folder, then start an offline game on the mission dayzOffline.{cls}.


B. RUN IT ON A SERVER
---------------------
1. Copy "1 - Mod\\@Atlas_{cls}" into the server's root folder (next to DayZServer_x64.exe).
2. Copy "2 - Server\\keys\\*.bikey" into the server's "keys" folder (the server checks the mod's signature with it).
3. Copy "2 - Server\\mpmissions\\dayzOffline.{cls}" into the server's "mpmissions" folder.
4. In serverDZ.cfg, inside class Missions > class DayZ, set:   template = "dayzOffline.{cls}";
5. Start the server with the mod on its command line:   -mod=@Atlas_{cls}
   (with other mods too:  -mod=@CF;@Atlas_{cls}  - separate them with semicolons).
6. Players need the same mod. Once it is on the Workshop (section C), they subscribe and the launcher loads it.
Loot: the mission starts with no loot buildings. Buildings you add later with an editor have to be exported
from the game before loot spawns in them (the README inside the mission folder explains it).


C. PUBLISH IT ON THE STEAM WORKSHOP
-----------------------------------
You need DayZ Tools (free on Steam, under Library > Tools).
1. Open DayZ Tools and start "Publisher".
2. Choose to publish a new item.
3. Content folder: pick "1 - Mod\\@Atlas_{cls}" (the folder itself, with Addons, Keys and mod.cpp inside).
4. Preview picture: "6 - Pictures\\Workshop preview 512.jpg".
5. Fill in the title, a description, tags (for example: Map, Terrain) and who can see it
   (start with Private or Friends only to test, then change it to Public).
6. Press Publish and wait for the upload. Steam opens the new Workshop page when it is done.
7. To update it later: rebuild the map in Atlas, then in Publisher pick the same item and publish again
   with the new @Atlas_{cls} folder. The Workshop ID stays the same, so servers and players get the update.
Before you publish: if you turned on "Add trees and rocks from mods", the map uses models from those mods.
Only publish if you have the authors' permission to use their assets, and credit them on the Workshop page.
A map made with vanilla DayZ assets only needs no permission.


D. OPEN IT IN TERRAIN BUILDER
-----------------------------
Terrain Builder comes with DayZ Tools. Mount the P: drive first (DayZ Tools > Tools > Mount the Work Drive).
The game's own models must be on P: too (DayZ Tools > Extract Game Data, done once), and so must any mod whose
trees or rocks the map uses.
1. Copy the "DownBadAtlas" folder from "7 - Work drive (P)" onto P:\\ (merge it if P:\\DownBadAtlas is already
   there). The map is then at P:\\DownBadAtlas\\{cls}, with its world config in "world", its ground materials and
   textures in "data", and its sources in "source". The ground layer list points at those materials, so the
   folder has to sit exactly there. Everything in "3 - Terrain Builder" is in that source folder too (the object
   files and libraries in source\\terrain_builder), so the steps below use the copy on P:.
2. Start Terrain Builder and make a new project (File > New), saving it in P:\\DownBadAtlas\\{cls}\\source\\.
3. Set the map frame (the project's terrain settings) to match this map:
     Location:   Easting 200000, Northing 0
     Terrain grid:   {grid} x {grid}, cell size {cell:g} m   (= {size_m} m across)
     Satellite / surface mask:   {sat_px} x {sat_px} pixels, {mpp:g} m per pixel
   Terrain Builder asks for these when you make the project, or under the map frame's properties.
4. Heights: import "heightmap.asc" (File > Import > Terrain). It is already set to start at Easting 200000.
5. Ground: import "satellite.png" as the satellite image and "mask.png" as the surface mask, and point the
   project's layers setting at "layers.cfg" (all three in P:\\DownBadAtlas\\{cls}\\source). The ground materials
   it lists are in P:\\DownBadAtlas\\{cls}\\data.
6. Object templates: in the Template Library window, load the libraries in source\\terrain_builder (atlas_trees.tml,
   atlas_bushes.tml, atlas_rocks.tml, atlas_roads.tml, atlas_water.tml...). They list every model the map uses.
   If a library will not load in your version of Terrain Builder, make the libraries yourself from the same
   models: the object files only need template names that match the model file names (t_piceaabies_2fb_summer
   for t_piceaabies_2fb_summer.p3d, and so on).
7. Objects: File > Import > Objects, once for each "objects_*.txt" file in source\\terrain_builder. Each line is
     "template name";X;Y;yaw;pitch;roll;scale;relative height;
   (X already includes the 200000 easting.) Import the trees last: they are by far the biggest file.
8. From here it is a normal Terrain Builder project: edit, then export the world (.wrp) into
   P:\\DownBadAtlas\\{cls}\\world (replacing {cls}.wrp) and pack the world and data folders with Addon Builder
   as you would any terrain (prefixes DownBadAtlas\\{cls}\\world and DownBadAtlas\\{cls}\\data). To keep using Atlas for this map instead, change things in Atlas
   and rebuild there: Atlas does not read Terrain Builder projects back.


E. AI PATHING
-------------
Until the map has its own pathing file, infected and animals use a stand-in and do not move properly.
Double-click "5 - AI pathing\\Make-navmesh-{cls}.bat" and follow the steps it shows, then rebuild in Atlas.


F. LOOT, INFECTED AND ANIMALS
-----------------------------
Open "4 - Economy editor (CE tool)\\{cls}.xml" in the CE tool of DayZ Tools to change loot and spawn zones.


Made with DownBad Atlas - DownBad DayZ.
"""
