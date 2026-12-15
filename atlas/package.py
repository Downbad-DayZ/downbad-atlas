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
    tex = 30.0 if size_m == 15360 else export.TEX_CELL
    cell = (size_m / grid) if size_m and grid else 0
    mpp = (size_m / sat_px) if size_m and sat_px else 1.0
    vals = {"NAME": name, "CLS": cls, "SIZE": str(size_m), "KM": f"{km:.1f}", "GRID": str(grid), "CELL": f"{cell:g}",
            "SATPX": str(sat_px), "MPP": f"{mpp:g}", "TEX": f"{tex:g}", "VER": str(info.get("version") or ""),
            "DATE": time.strftime("%Y-%m-%d"), "LINE": "=" * (16 + len(name))}
    t = README
    for k, v in vals.items():
        t = t.replace("<<" + k + ">>", v)
    return t


README = r"""DOWNBAD ATLAS - <<NAME>>
<<LINE>>
Made with DownBad Atlas <<VER>> on <<DATE>>.

THIS MAP AT A GLANCE (you will need these numbers below)
    Map name ............................ <<NAME>>
    Class name (the map's short name) ... <<CLS>>
    Size ................................ <<SIZE>> x <<SIZE>> metres (<<KM>> km across)
    Height grid ......................... <<GRID>> x <<GRID>> points, one every <<CELL>> m
    Satellite image ..................... <<SATPX>> x <<SATPX>> pixels, <<MPP>> m per pixel
    Mod folder .......................... @Atlas_<<CLS>>
    Server mission folder ............... dayzOffline.<<CLS>>

Read only the part you need:
    A. Play it yourself
    B. Put it on a server
    C. Publish it on the Steam Workshop
    D. Open and edit it in Terrain Builder
    E. Make the AI pathing file (so zombies and animals walk properly)
    F. Change loot, zombies and animals
    G. Something went wrong


WORDS USED IN THIS FILE
-----------------------
Mod .............. A folder whose name starts with @. DayZ loads maps and add-ons from mod folders.
PBO .............. The packed files inside a mod's "Addons" folder. You never need to open them.
Key (.bikey) ..... A small file that lets a server check the mod is the real one.
Mission .......... The server's game rules for a map (loot, spawns, weather). A folder in "mpmissions".
DayZ Tools ....... Free tools from the makers of DayZ. In Steam: Library > the drop-down at the top left
                   > tick "Tools" > find "DayZ Tools" > Install. Start it with Play; a small launcher
                   window opens with buttons for each tool (Terrain Builder, Addon Builder, Publisher...).
Work drive (P:) .. A pretend drive called P: that DayZ Tools uses as its workshop. It must be "mounted"
                   (switched on) before Terrain Builder or Addon Builder will work. See D, step 0.


WHAT IS IN THIS FOLDER
----------------------
1 - Mod                     The finished map as a DayZ mod (@Atlas_<<CLS>>). This is what players need.
2 - Server                  The server's mission folder and the key.
3 - Terrain Builder         The heightmap, satellite image, ground mask, ground layer list and every object,
                            for editing the map in Terrain Builder. (Also inside folder 7, see section D.)
4 - Economy editor (CE tool)  A project for the CE tool in DayZ Tools: loot, zombie and animal zones.
5 - AI pathing              A helper that makes the map's own AI pathing file.
6 - Pictures                The in-game map, the satellite image with roads, and Workshop preview pictures.
7 - Work drive (P)          The map's complete working folder for the P: drive. Needed for Terrain Builder.
Building lots.txt / .json   Every flat building spot: its number, position (X / Z), size and height.
Map code.txt                A code you can paste into DownBad Atlas ("Use a code...") to get these exact
                            settings back.


=====================================================================================================
A. PLAY IT YOURSELF
=====================================================================================================
Easiest way: in DownBad Atlas, press Play. That is all.

Without Atlas:
1. Find your DayZ game folder. In Steam: right-click DayZ > Manage > Browse local files. A folder opens;
   it is usually  C:\Program Files (x86)\Steam\steamapps\common\DayZ
2. Copy the folder  1 - Mod\@Atlas_<<CLS>>  into that DayZ folder (next to DayZ_x64.exe).
3. Start the DayZ Launcher (Steam > DayZ > Play). Go to the MODS tab, choose "Add local mod" (or the
   button with a folder and a plus), and pick the @Atlas_<<CLS>> folder you just copied. Tick it so it loads.
4. To walk around alone you need a local server or Atlas's Play button. To play with others, see B.


=====================================================================================================
B. PUT IT ON A SERVER
=====================================================================================================
You need: a DayZ server (your own PC with "DayZ Server" from Steam Tools, or a rented server with file access).
In the server's main folder (where DayZServer_x64.exe is) you will see folders like "keys", "mpmissions"
and a file called serverDZ.cfg.

1. MOD: copy  1 - Mod\@Atlas_<<CLS>>  into the server's main folder.
2. KEY: open  2 - Server\keys  and copy the .bikey file into the server's "keys" folder.
   (Without it the server kicks players with a "signature" error.)
3. MISSION: copy  2 - Server\mpmissions\dayzOffline.<<CLS>>  into the server's "mpmissions" folder.
4. SETTINGS: open serverDZ.cfg in Notepad. Near the bottom find:
       class Missions
       {
           class DayZ
           {
               template = "dayzOffline.chernarusplus";
           };
       };
   Change the template line to:   template = "dayzOffline.<<CLS>>";   and save.
5. START: the server must load the mod. Add this to its start line (start .bat file, or the "command line"
   / "mods" box of your server host):
       -mod=@Atlas_<<CLS>>
   With other mods too, list them all, separated by semicolons:   -mod=@CF;@Atlas_<<CLS>>
6. Start the server. Players need the same mod: once it is on the Workshop (section C), they subscribe to it
   and the DayZ Launcher loads it when they join.
Note: the mission starts with no loot buildings. Buildings you add later with an editor must be exported from
the game before loot spawns in them; the README inside the mission folder explains how.


=====================================================================================================
C. PUBLISH IT ON THE STEAM WORKSHOP
=====================================================================================================
You need DayZ Tools installed (see "WORDS USED IN THIS FILE").
Before you publish: if you turned on "Add trees and rocks from mods" in Atlas, this map uses models from those
mods. Only publish if their authors allow it, and credit them on the Workshop page. A map built with vanilla
DayZ assets only needs no permission.

1. Start DayZ Tools from Steam. In the launcher window click "Publisher". The Publisher window opens.
2. Choose to create / publish a NEW item (not update).
3. Fill in:
     Title ............ what players will see, e.g.  <<NAME>>
     Content folder ... click Browse and pick the folder  1 - Mod\@Atlas_<<CLS>>  (the @ folder itself, the
                        one that has Addons, Keys and mod.cpp inside - not the Addons folder).
     Preview image .... 6 - Pictures\Workshop preview 512.jpg
     Description ...... a few lines about the map (size: <<KM>> km; what is on it; credits).
     Tags ............. tick "Map" / "Terrain" if offered.
     Visibility ....... start with Private or Friends Only to test it, change to Public when happy.
4. Click Publish. Wait: big maps take a while. When it is done, Steam opens the new Workshop page. Copy its
   address: that is what you share.
5. TEST IT: subscribe to it yourself in Steam, start the DayZ Launcher, and check the mod shows in the MODS tab.
6. UPDATING LATER: rebuild the map in Atlas (same name), open Publisher, pick your existing item from its list,
   point it at the new @Atlas_<<CLS>> folder and publish again. The Workshop address stays the same, so players
   and servers get the update automatically.


=====================================================================================================
D. OPEN AND EDIT IT IN TERRAIN BUILDER
=====================================================================================================
Terrain Builder is part of DayZ Tools. It is old and a bit fussy: follow the steps in order, and save
(Ctrl+S) after every step - it can crash. If a menu name is slightly different in your version, look for the
nearest match: the values in this file are what matter.

STEP 0 - GET THE WORK DRIVE READY (once per PC)
   a. Start DayZ Tools from Steam. In the launcher window, find the setting for the Work Drive (in the
      settings / gear menu, or the Tools menu at the top) and mount it. Open "This PC" in Windows: a drive
      called P: should now be listed. It must be P:, not another letter.
   b. The game's own models must be on P: so Terrain Builder can show trees, rocks and roads. In the DayZ
      Tools launcher, run "Extract Game Data" (same menus as above). It takes a while, once.
      Check: P:\DZ exists and has folders like "plants" and "rocks" in it.
   c. If the map uses trees or rocks from mods ("Add trees and rocks from mods" was on in Atlas), those mods
      must be unpacked on P: as well. On the PC that made the map they already are.

STEP 1 - COPY THE MAP'S FOLDER ONTO P:
   a. Open the folder  7 - Work drive (P)  in this pack. Inside is a folder called DownBadAtlas.
   b. Copy that DownBadAtlas folder straight onto P:\  (if P:\DownBadAtlas already exists, let Windows merge
      the folders).
   c. Check: the folder  P:\DownBadAtlas\<<CLS>>\source  exists and has heightmap.asc, satellite.png,
      mask.png, layers.cfg and a folder terrain_builder in it. Everything below uses these files.
   It must be exactly this path: the ground layer list points at P:\DownBadAtlas\<<CLS>>\data.

STEP 2 - MAKE A NEW PROJECT
   a. In the DayZ Tools launcher, click "Terrain Builder".
   b. Top menu: File > New. Nothing visible happens: a new project is empty. That is normal.
   c. Top menu: File > Save As. Go to P:\DownBadAtlas\<<CLS>>\source  and save it as  <<CLS>>

STEP 3 - ADD THE MAPFRAME (the map's size and position; this is the important one)
   a. Top menu: Mapframes > Add Mapframe.
   b. A box about "UTM" may appear: just click OK.
   c. A window called "Mapframe properties" opens. It has three tabs at the top: Location, Samplers, Processing.
      Fill them in exactly like this:

      LOCATION tab
        Name ...................... <<CLS>>
        Output root folder ........ P:\DownBadAtlas\<<CLS>>\data
                                    (Terrain Builder adds the "layers" folder inside it by itself)
        Easting ................... 200000
        Northing .................. 0

      SAMPLERS tab
        Terrain sampler
          Grid size ............... <<GRID>> x <<GRID>>
          Cell size (m) ........... <<CELL>>
          Terrain size (m) ........ shows <<SIZE>> by itself once the two above are right
        Satellite/Surface (mask) source images
          Size (px) ............... <<SATPX>> x <<SATPX>>
          Resolution (m/px) ....... <<MPP>>
        Satellite/Surface (mask) tiles
          Size (px) ............... 512 x 512
          Desired overlap (px) .... 32   (16 also works)
        Texture layer
          Size (m) ................ <<TEX>> x <<TEX>>   (or the nearest the list offers)
        Normal: a red note "Terrain size is not evenly divisible by tile size. Edge tiles may be only partially
        covered" may show in the middle. It is harmless: the edge tiles run past the map, and the game build
        Atlas made uses the same tiles.

      PROCESSING tab - three file boxes, each with a small "..." button to pick the file. Pick EXACTLY these
      (a wrong file in a box gives errors like "Debugger info - '...strange characters...' is not a value"):
        Satellite image ........... P:\DownBadAtlas\<<CLS>>\source\satellite.png
        Surface mask .............. P:\DownBadAtlas\<<CLS>>\source\mask.png
        Layers config ............. P:\DownBadAtlas\<<CLS>>\source\layers.cfg
        (Leave the buttons on this tab alone for now. The yellow warning triangle goes away once the boxes
        are filled in.)

   d. Click OK. Save (Ctrl+S).
   Can't see the Mapframes panel later? Top menu: Window > Mapframe View.

STEP 4 - THE HEIGHTS (the shape of the land)
   a. Top menu: File > Import > Terrains.
   b. Pick  P:\DownBadAtlas\<<CLS>>\source\heightmap.asc  and confirm. (It already knows it starts at
      Easting 200000, Northing 0.)
   c. Now turn it into the terrain: in the Mapframes panel, right-click your mapframe (<<CLS>>) >
      Properties > Processing tab > click "Rebuild terrain" > Yes. Click OK. Save.
   Check: the main view shows the land's shape (shaded hills).

STEP 5 - THE SATELLITE IMAGE AND GROUND MASK (the colours and ground textures)
   a. Top menu: File > Import > Images. Pick  P:\DownBadAtlas\<<CLS>>\source\satellite.png
   b. If it asks for position and size, use: left edge (Easting) 200000, resolution <<MPP>> m per pixel, and
      the top edge at <<SIZE>> (Northing) - or the bottom edge at 0 if it asks for the bottom.
   c. Do the same for  mask.png  (same folder, same numbers).
   d. Make sure the mapframe's Processing tab still points at satellite.png and mask.png (step 3c). OK. Save.
   Check: the satellite picture lines up with the hills (lakes in the hollows, beaches by the sea).
   (Importing the images is only so you can SEE them in Terrain Builder. The game's ground comes from the
   files picked on the Processing tab.)

STEP 6 - THE OBJECT TEMPLATES (tells Terrain Builder which 3D model each object is)
   a. Find the panel that lists template libraries (if hidden: top menu Window, and look for "Templates" or
      "Template Library").
   b. Right-click inside it and choose the option to load / add an existing library.
   c. Load each .tml file in  P:\DownBadAtlas\<<CLS>>\source\terrain_builder :
      atlas_trees.tml, atlas_bushes.tml, atlas_rocks.tml, atlas_roads.tml, atlas_water.tml (whichever are there).
   d. Save.
   If a library refuses to load: make a library yourself in that same panel and add the models it needs
   (the .p3d files under P:\DZ...). The names just have to match the model file names: the template for
   t_piceaabies_2fb_summer.p3d must be called t_piceaabies_2fb_summer.

STEP 7 - THE OBJECTS (trees, bushes, rocks, roads, water)
   Do this once for each objects_*.txt file in  P:\DownBadAtlas\<<CLS>>\source\terrain_builder
   (rocks, roads, water and bushes first, trees LAST - trees is by far the biggest file and takes longest):
   a. Open the Layers Manager (if hidden: top menu Window > Layers Manager).
   b. Under Objects, right-click > Add New Layer. Name it after the file (rocks, roads, water...). Click the
      new layer so it is selected.
   c. Top menu: File > Import > Objects. Pick the matching objects_*.txt file.
   d. If the import box has options, leave them as they are. Confirm. Wait. Save.
   Check: green/grey markers appear on the map where trees and rocks are.
   (Each line in these files is:  "template name";X;Y;yaw;pitch;roll;scale;relative height;  with the 200000
   easting already added to X.)

STEP 8 - SEE IT IN 3D (optional)
   Terrain Builder can show the map in the game engine ("Buldozer", the clapperboard button on the toolbar).
   It needs the DayZ game set in Tools > Preferences > Buldozer first; see Bohemia's wiki page
   "DayZ:Buldozer for Terrain Builder".

STEP 9 - PUT YOUR CHANGES IN THE GAME
   a. ONLY if you changed the satellite image or the mask: in the mapframe's Properties > Processing tab,
      check the three file boxes (step 3c) are filled in, then click "Generate layers". It remakes the ground
      tiles in P:\DownBadAtlas\<<CLS>>\data\layers (Atlas already made them, so skip this if you did not
      change those images).
   b. Top menu: File > Export > World. Save it as  P:\DownBadAtlas\<<CLS>>\world\<<CLS>>.wrp
      (yes, replace the one Atlas made).
   c. Pack it with Addon Builder (DayZ Tools launcher > Addon Builder): pack the folder
      P:\DownBadAtlas\<<CLS>>\world  with prefix  DownBadAtlas\<<CLS>>\world,  and the folder
      P:\DownBadAtlas\<<CLS>>\data   with prefix  DownBadAtlas\<<CLS>>\data,  into the Addons folder of
      @Atlas_<<CLS>>. Sign them with your key if the mod is used on a server.
   Note: Atlas does not read Terrain Builder projects back. If you rebuild the map in Atlas, it starts again
   from Atlas's settings. Choose one: keep editing in Atlas, OR move to Terrain Builder for good.


=====================================================================================================
E. AI PATHING (so zombies and animals walk properly)
=====================================================================================================
Until the map has its own pathing file, zombies and animals use a stand-in and get stuck or walk oddly.
1. Double-click  5 - AI pathing\Make-navmesh-<<CLS>>.bat
2. A window opens with four numbered steps. Follow them in order (it starts DayZ Tools for you).
3. When it says it is done, rebuild the map in DownBad Atlas so the new pathing file goes into the mod.


=====================================================================================================
F. LOOT, ZOMBIES AND ANIMALS
=====================================================================================================
1. Start DayZ Tools, click the CE tool (Central Economy / "DayZ Editor of economy").
2. Open the project file  4 - Economy editor (CE tool)\<<CLS>>.xml
3. Change loot, zombie and animal zones, save, and copy the changed files into the server's mission folder
   (mpmissions\dayzOffline.<<CLS>>).


=====================================================================================================
G. SOMETHING WENT WRONG
=====================================================================================================
"Signature" / "kicked" when joining a server .... The server is missing the key: section B, step 2.
The map does not show in the DayZ Launcher ....... You picked the Addons folder instead of @Atlas_<<CLS>>, or
                                                  the mod is not ticked in the MODS tab.
Terrain Builder: "File > New" shows no options .. Normal. The settings are on the mapframe: D, step 3.
Terrain Builder: "Can't load image from file 'p:\'" / "Unable to open the image file" when generating layers
                                                  The Satellite image / Surface mask boxes on the mapframe's
                                                  Processing tab are empty: D, step 3c. (Generate layers is
                                                  only needed if you changed those images: D, step 9a.)
Terrain Builder: "Debugger info - '(strange characters)' is not a value" / "No entry ..."
                                                  A wrong file is in one of the Processing tab boxes, usually an
                                                  image in the Layers config box. It must be layers.cfg: D, 3c.
Terrain Builder: terrain stays flat ............. You imported the heightmap but did not "Rebuild terrain":
                                                  D, step 4c.
Terrain Builder: satellite in the wrong place .... Check Easting 200000 / Northing 0 on the mapframe's
                                                  Location tab, and the numbers in D, step 5b.
Terrain Builder: objects missing or red ......... Their templates are not loaded: D, step 6. And check
                                                  P:\DZ has the game data: D, step 0b.
Terrain Builder: models grey or missing in 3D .... The mod those models come from is not on P:: D, step 0c.
Terrain Builder crashed .......................... Start it again, File > Open your project in
                                                  P:\DownBadAtlas\<<CLS>>\source, and carry on from the last
                                                  step you saved.
Anything else .................................... Ask in the DownBad DayZ Discord, with a screenshot.


Made with DownBad Atlas - DownBad DayZ.
"""
