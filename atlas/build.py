"""Runs DayZ Tools on the exported project and assembles a loadable mod. Windows only."""
import os
import re
import shutil
import struct
import subprocess
import sys

STEAM_DEFAULT = r"C:\Program Files (x86)\Steam"


def _steam_libraries():
    roots = []
    try:
        import winreg
        for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam"),
                          (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Valve\Steam")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    for val in ("InstallPath", "SteamPath"):
                        try:
                            roots.append(os.path.normpath(winreg.QueryValueEx(k, val)[0]))
                        except OSError:
                            pass
            except OSError:
                pass
    except ImportError:
        pass
    roots.append(STEAM_DEFAULT)
    libs = []
    for r in roots:
        if r and r not in libs and os.path.isdir(r):
            libs.append(r)
            vdf = os.path.join(r, "steamapps", "libraryfolders.vdf")
            if os.path.isfile(vdf):
                for m in re.finditer(r'"path"\s+"([^"]+)"', open(vdf, encoding="utf-8", errors="ignore").read()):
                    p = os.path.normpath(m.group(1).replace("\\\\", "\\"))
                    if p not in libs and os.path.isdir(p):
                        libs.append(p)
    return libs


def find_paths(settings):
    """Returns dict(tools, game, work_drive) using saved settings first, then Steam's own records."""
    out = dict(tools=settings.get("tools_dir", ""), game=settings.get("game_dir", ""),
               work_drive=settings.get("work_drive", "P:\\"))
    for lib in _steam_libraries():
        common = os.path.join(lib, "steamapps", "common")
        t, g = os.path.join(common, "DayZ Tools"), os.path.join(common, "DayZ")
        if not out["tools"] and os.path.isfile(os.path.join(t, "Bin", "AddonBuilder", "AddonBuilder.exe")):
            out["tools"] = t
        if not out["game"] and os.path.isfile(os.path.join(g, "DayZ_x64.exe")):
            out["game"] = g
    return out


def check_setup(settings):
    """List of (ok, text) lines for the app's status panel."""
    p = find_paths(settings)
    wd = p["work_drive"]
    has_wd = os.path.isdir(wd)
    lacking = missing_game_data(wd) if has_wd else ["DZ"]
    has_dz = not lacking
    rows = [
        (bool(p["game"]), f"DayZ: {p['game']}" if p["game"] else
         "DayZ was not found. Install DayZ from Steam, or paste its folder into Settings (DayZ game folder)."),
        (bool(p["tools"]), f"DayZ Tools: {p['tools']}" if p["tools"] else
         "DayZ Tools was not found. In Steam, open Library, switch the filter to Tools, and install DayZ Tools (free). "
         "Or paste its folder into Settings."),
        (has_wd, f"Work drive {wd}" if has_wd else
         f"Work drive {wd} is not mounted. Open DayZ Tools and choose Tools > Mount the work drive (P:). "
         "If it is mounted and Atlas still cannot see it, close Atlas and start it again."),
        (has_dz, "Game data extracted on the work drive (DZ folder)" if has_dz else
         ("Game data is not on the work drive yet." if lacking == ["DZ"] or "DZ\\surfaces" in lacking else
          "Game data on the work drive is incomplete (missing: " + ", ".join(lacking) + "). The extract was probably "
          "stopped before it finished.") +
         " In DayZ Tools choose Tools > Extract Game Data and let it finish (a one-time step that takes a while)."),
    ]
    if sys.platform == "win32":
        st = steam_running()
        if st is False:
            rows.append((False, "Steam is not running. Bohemia's tools only work while Steam is open and signed in: "
                                "start Steam, then try again."))
        for label, folder in (("the work drive", wd if has_wd else ""), ("Atlas's output folder", output_dir(settings))):
            try:
                free = shutil.disk_usage(folder).free / 1073741824 if folder and os.path.isdir(folder) else None
            except OSError:
                free = None
            if free is not None and free < 8:
                rows.append((False, f"Only {free:.0f} GB is free on {label} ({folder}). A build needs about 8 GB of "
                                    "working room; free some space, then try again."))
    return rows, p


GAME_DATA = ("DZ\\surfaces", "DZ\\data", "DZ\\plants", "DZ\\rocks", "DZ\\structures", "DZ\\worlds\\chernarusplus")


def missing_game_data(work_drive):
    """The parts of the extracted game data a build cannot do without that are not on the work drive (or are empty)."""
    out = []
    for rel in GAME_DATA:
        full = os.path.join(work_drive, rel)
        try:
            ok = os.path.isdir(full) and any(True for _ in os.scandir(full))
        except OSError:
            ok = False
        if not ok:
            out.append(rel)
    return out


def output_dir(settings):
    from . import appdirs as _dirs
    return settings.get("output_dir") or os.path.join(_dirs.DATA_DIR, "output")


def _tasks(*names):
    """Process ids of running programs with these file names (Windows), or None when that cannot be found out."""
    if sys.platform != "win32":
        return None
    found = []
    try:
        for name in names:
            out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/NH", "/FO", "CSV"], capture_output=True,
                                 text=True, timeout=20, creationflags=0x08000000).stdout
            for line in out.splitlines():
                cells = [c.strip('"') for c in line.split('","')]
                if len(cells) > 1 and cells[0].strip('"').lower() == name.lower() and cells[1].isdigit():
                    found.append((name, int(cells[1])))
    except Exception:
        return None
    return found


_STEAM = [0.0, None]


def steam_running():
    import time
    if time.time() - _STEAM[0] > 20:           # the status panel asks every few seconds
        t = _tasks("steam.exe")
        _STEAM[:] = [time.time(), None if t is None else bool(t)]
    return _STEAM[1]


def stop_stale_tools(log):
    """Bohemia's packer sometimes stays behind after a build that was closed or went wrong, and while it does every
    later build stops the moment it starts. Atlas runs one build at a time, so any that is still there when a new
    pack begins is left over: it is closed. Returns how many were closed."""
    left = _tasks("binarize.exe", "binarize_x64.exe", "AddonBuilder.exe", "FileBank.exe") or []
    for name, pid in left:
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=20, creationflags=0x08000000)
        except Exception:
            pass
    if left:
        log(f"Closed {len(left)} of Bohemia's packing tools left running by an earlier build ("
            + ", ".join(sorted({n for n, _ in left})) + "); a leftover one stops every new build at once.")
    return len(left)


def setup_steps(settings, scanned):
    """The getting-started checklist: each thing Atlas needs, whether it is there, and how to get it."""
    p = find_paths(settings)
    wd = p["work_drive"]
    has_wd = os.path.isdir(wd)
    has_dz = has_wd and not missing_game_data(wd)
    return [
        dict(key="game", ok=bool(p["game"]), title="DayZ is installed",
             found=p["game"] or "",
             how="Install DayZ from Steam. If it is installed somewhere Atlas did not look, open Settings and paste the "
                 "folder that holds DayZ_x64.exe into \"DayZ game folder\"."),
        dict(key="tools", ok=bool(p["tools"]), title="DayZ Tools is installed",
             found=p["tools"] or "",
             how="DayZ Tools is free. In Steam open Library, change the filter above the game list from Games to Tools, "
                 "find DayZ Tools and install it. Start it once so it finishes setting itself up."),
        dict(key="drive", ok=has_wd, title=f"The work drive ({wd}) is mounted",
             found=wd if has_wd else "",
             how="Open DayZ Tools. In its menu choose Tools, then Mount the work drive (older versions: Settings, then "
                 "tick the option to mount P: on start). A new drive P: appears in This PC. It has to be mounted "
                 "again each time Windows restarts, so tick the option to mount it automatically. If P: is "
                 "mounted and this line is still red, close Atlas and start it again."),
        dict(key="data", ok=has_dz, title="Game data is extracted to the work drive",
             found=os.path.join(wd, "DZ") if has_dz else "",
             how="In DayZ Tools choose Tools, then Extract Game Data. It copies the game's models and textures to "
                 "P:\\DZ so maps can be packed. This is a one-time step, needs about 20 GB free and can take "
                 "half an hour or more. Wait until it says it is finished."),
        dict(key="library", ok=True, title="Atlas has scanned the game's trees, rocks and buildings" if scanned else
             "Atlas scans the game's trees, rocks and buildings on your first build",
             found="" if scanned else "Nothing to do here.",
             how="Nothing to do: Atlas does this by itself at the start of your first build (about a minute). You can "
                 "also press Scan assets on the Assets tab, for example after adding mods."),
    ] + ([dict(key="steam", ok=False, title="Steam is running", found="",
               how="Bohemia's tools only work while Steam is open and signed in. Start Steam, then press Check again.")]
         if sys.platform == "win32" and steam_running() is False else [])


def find_vanilla_navmesh(work_drive, log=lambda t: None):
    """Config path of a stock navmesh file. Used as a stand-in until the map has its own: the game
    crashes when a character spawns on a world whose navmesh file cannot be loaded."""
    base = os.path.join(work_drive, "DZ", "worlds")
    for world in ("chernarusplus", "enoch", "sakhal", "nasdara"):
        d = os.path.join(base, world, "navmesh")
        if os.path.isdir(d):
            files = sorted(f for f in os.listdir(d) if f.lower().endswith(".nm"))
            if files:
                return f"DZ\\worlds\\{world}\\navmesh\\{files[0]}".replace("\\\\", "\\")
    log("WARNING: no stock navmesh found under " + base)
    return None


def own_navmesh(data_dir, cls):
    """This map's own AI pathing file, if the user has made one: <data folder>\\navmesh\\<map>.nm"""
    p = os.path.join(data_dir, "navmesh", cls + ".nm")
    return p if os.path.isfile(p) and os.path.getsize(p) > 4096 else None


def pack_navmesh(nm_path, mod_dir, prefix, cls, log):
    """Put the map's own pathing file into the mod as a small file bank of its own (or take a stale one out)."""
    dest = os.path.join(mod_dir, "Addons", f"{cls}_navmesh.pbo")
    if not nm_path:
        folder = os.path.dirname(dest)
        for f in (os.listdir(folder) if os.path.isdir(folder) else ()):
            if f.lower().startswith(os.path.basename(dest).lower()):      # the file bank and its signature
                os.remove(os.path.join(folder, f))
        return None
    with open(nm_path, "rb") as f:
        blob = f.read()
    write_pbo(dest, [(b"prefix", f"{prefix}\\navmesh".encode("ascii"))],
              [(f"{cls}.nm".encode("ascii"), 0, len(blob), 0, int(os.path.getmtime(nm_path)), blob)])
    log(f"AI pathing: this map's own file is in the mod ({len(blob) / 1e6:.1f} MB).")
    return dest


def write_navmesh_helper(out_dir, mod_dir, paths, cls, spawn, extra_mods=(), data_dir=""):
    """Everything Bohemia's pathing generator needs, ready to run: an empty mission on this map, a server
    settings file, and one file to double-click that starts the game as the generator's data server and opens
    the generator. Follows https://community.bistudio.com/wiki/DayZ:Generating_navigation_mesh"""
    d = os.path.join(out_dir, f"Navmesh-{cls}")
    md = os.path.join(d, f"empty.{cls}")
    os.makedirs(md, exist_ok=True)
    with open(os.path.join(md, "init.c"), "w", newline="") as f:
        f.write("void main()\r\n{\r\n}\r\n\r\n"
                "class CustomMission: MissionServer\r\n{\r\n"
                "\toverride PlayerBase CreateCharacter(PlayerIdentity identity, vector pos, ParamsReadContext ctx, string characterName)\r\n\t{\r\n"
                "\t\tEntity playerEnt;\r\n"
                f"\t\tplayerEnt = GetGame().CreatePlayer(identity, characterName, Vector({spawn[0]:.0f}, 0, {spawn[2]:.0f}), 0, \"NONE\");\r\n"
                "\t\tClass.CastTo(m_player, playerEnt);\r\n"
                "\t\tGetGame().SelectPlayer(identity, m_player);\r\n"
                "\t\treturn m_player;\r\n\t}\r\n\r\n"
                "\toverride void StartingEquipSetup(PlayerBase player, bool clothesChosen)\r\n\t{\r\n"
                "\t\tplayer.RemoveAllItems();\r\n\t}\r\n};\r\n\r\n"
                "Mission CreateCustomMission(string path)\r\n{\r\n\treturn new CustomMission();\r\n}\r\n")
    cfg = os.path.join(d, "ServerDZNV.cfg")
    with open(cfg, "w", newline="") as f:
        f.write('hostname = "Atlas navmesh";\r\npassword = "";\r\npasswordAdmin = "";\r\nmaxPlayers = 2;\r\n'
                'verifySignatures = 0;\r\nforceSameBuild = 0;\r\ndisableVoN = 1;\r\ninstanceId = 97;\r\n'
                'storageAutoFix = 1;\r\n\r\nclass Missions\r\n{\r\n\tclass DayZ\r\n\t{\r\n'
                f'\t\ttemplate = "empty.{cls}";\r\n\t}};\r\n}};\r\n')
    save_to = os.path.join(data_dir or out_dir, "navmesh", f"{cls}.nm")
    os.makedirs(os.path.dirname(save_to), exist_ok=True)
    mods = ";".join([mod_dir] + [m for m in extra_mods if m])
    diag = os.path.join(paths.get("game") or "", "DayZDiag_x64.exe")
    # the generator is NavMeshGenerator_x64.exe in current DayZ Tools (older ones called it NavMeshGenerator.exe)
    gen = find_tool(paths.get("tools") or "", "NavMeshGenerator_x64.exe") or find_tool(paths.get("tools") or "", "NavMeshGenerator.exe")
    bat = os.path.join(out_dir, f"Make-navmesh-{cls}.bat")
    with open(bat, "w", newline="") as f:
        f.write("@echo off\r\n"
                f"echo Making the AI pathing file for {cls}.\r\n"
                "echo 1. A game window opens as the data server. Leave it open.\r\n"
                "echo 2. The NavMesh Generator opens. Menu Generation, Connect Data Server. Then Generation, Start generation.\r\n"
                "echo 3. When it reaches 100 percent: File, Save NavMesh, and save it as:\r\n"
                f"echo      {save_to}\r\n"
                "echo 4. Close both windows, then press Update on the map in Atlas.\r\n"
                "echo.\r\n"
                f'cd /d "{paths.get("game") or ""}"\r\n'
                f'start "" "{diag}" -server "-mod={mods}" -startNavmeshDataServer -port=2302 "-config={cfg}" "-mission={md}" '
                f'"-profiles={os.path.join(d, "profile")}"\r\n'
                "timeout /t 25 >nul\r\n"
                + (f'start "" "{gen}"\r\n' if gen else
                   "echo The NavMesh Generator was not found in DayZ Tools. Open it from the DayZ Tools launcher.\r\n")
                + "pause\r\n")
    return bat, save_to


def list_pbo(path):
    """Names inside a PBO, for checking what the packer produced."""
    names = []
    with open(path, "rb") as f:
        data = f.read(4 * 1024 * 1024)
    o = 0

    def cstr():
        nonlocal o
        e = data.index(b"\0", o)
        s = data[o:e].decode("latin-1"); o = e + 1
        return s
    try:
        while o < len(data):
            name = cstr()
            packing, orig, res, ts, size = struct.unpack_from("<5I", data, o); o += 20
            if name == "" and packing == 0x56657273:  # "Vers" header: key/value strings follow
                while cstr() != "":
                    cstr()
                continue
            if name == "":
                break
            names.append(name)
    except (ValueError, struct.error):
        pass
    return names


def read_pbo(path):
    """Returns (properties list, [(name, packing, orig, res, ts, bytes)]) for an uncompressed-or-not PBO."""
    import hashlib  # noqa: F401  (used by write_pbo; imported here so both live together)
    data = open(path, "rb").read()
    o = 0

    def cstr():
        nonlocal o
        e = data.index(b"\0", o)
        s = data[o:e]; o = e + 1
        return s
    props, heads = [], []
    while True:
        name = cstr()
        packing, orig, res, ts, size = struct.unpack_from("<5I", data, o); o += 20
        if name == b"" and packing == 0x56657273 and not heads:
            while True:
                k = cstr()
                if k == b"":
                    break
                props.append((k, cstr()))
            continue
        if name == b"":
            break
        heads.append((name, packing, orig, res, ts, size))
    entries = []
    for name, packing, orig, res, ts, size in heads:
        entries.append((name, packing, orig, res, ts, data[o:o + size])); o += size
    return props, entries


def write_pbo(path, props, entries):
    import hashlib
    out = bytearray()
    out += b"\0" + struct.pack("<5I", 0x56657273, 0, 0, 0, 0)
    for k, v in props:
        out += k + b"\0" + v + b"\0"
    out += b"\0"
    for name, packing, orig, res, ts, blob in entries:
        out += name + b"\0" + struct.pack("<5I", packing, orig, res, ts, len(blob))
    out += b"\0" + struct.pack("<5I", 0, 0, 0, 0, 0)
    for e in entries:
        out += e[5]
    digest = hashlib.sha1(bytes(out)).digest()
    with open(path, "wb") as f:
        f.write(out); f.write(b"\0" + digest)


def add_layer_materials(pbo_path, layers_dir, log):
    """Addon Builder leaves the per-tile .rvmat files out of the PBO. Without them the game has no ground
    material for any cell and crashes when a character touches the terrain, so they are added here,
    pointing at the converted .paa textures."""
    props, entries = read_pbo(pbo_path)
    keep = [e for e in entries if not e[0].lower().endswith(b".rvmat")]
    added = 0
    for f in sorted(os.listdir(layers_dir)):
        if f.lower().endswith(".rvmat"):
            text = open(os.path.join(layers_dir, f), "r", newline="").read()
            text = text.replace('_lco.png"', '_lco.paa"').replace('_lca.png"', '_lca.paa"').replace('_nohq.png"', '_nohq.paa"')
            blob = text.encode("ascii")
            keep.append((("layers\\" + f).encode("ascii"), 0, 0, 0, 0, blob))
            added += 1
    write_pbo(pbo_path, props, keep)
    log(f"Added {added} ground material files to the data PBO")
    return added


def _why_no_pbo(paths, temp, src, log):
    """Addon Builder says next to nothing when Bohemia's Binarize stops. This writes what Atlas can find out into
    the build log: whether the things Binarize needs are there, and the end of any log the tools wrote themselves."""
    import time
    log("---- Why it may have stopped: checks by Atlas ----")
    wd = paths.get("work_drive") or "P:\\"
    for rel, what in (("DZ\\worlds\\chernarusplus\\world", "the stock world this map builds on"),
                      ("DZ\\surfaces", "the stock ground"), ("DZ\\data", "the game's core data"),
                      ("bin", "the game's core settings (bin)")):
        full = os.path.join(wd, rel)
        n = len(os.listdir(full)) if os.path.isdir(full) else -1
        log(f"  {'ok     ' if n > 0 else 'MISSING'} {full}  ({what})" + ("" if n > 0 else
            ": in DayZ Tools choose Tools > Extract Game Data and let it finish"))
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq steam.exe", "/NH"], capture_output=True, text=True,
                             timeout=15, creationflags=0x08000000 if sys.platform == "win32" else 0).stdout
        log("  " + ("ok      Steam is running" if "steam.exe" in out.lower() else
                    "MISSING Steam is not running: Bohemia's tools need Steam open and signed in"))
    except Exception:
        pass
    try:
        free = shutil.disk_usage(temp).free / 1073741824
        log(f"  {'ok     ' if free > 6 else 'LOW    '} {free:.0f} GB free where the tools work ({temp})")
    except OSError:
        pass
    wrp = [f for f in os.listdir(src) if f.lower().endswith(".wrp")] if os.path.isdir(src) else []
    for f in wrp:
        log(f"  world file {f}: {os.path.getsize(os.path.join(src, f)) / 1048576:.0f} MB")
    # logs the tools wrote in the last few minutes
    local = os.environ.get("LOCALAPPDATA") or ""
    places = [temp, os.path.join(paths.get("tools") or "", "Bin", "Binarize"), os.path.join(paths.get("tools") or "", "Bin", "Logs"),
              os.path.join(local, "DayZ"), os.path.join(local, "DayZ Tools"), os.path.join(local, "Binarize"),
              os.environ.get("TEMP") or ""]
    now, found = time.time(), []
    for place in places:
        if not place or not os.path.isdir(place):
            continue
        depth0 = place.rstrip("\\/").count(os.sep)
        for root, dirs, files in os.walk(place):
            if root.count(os.sep) - depth0 >= 3:
                dirs[:] = []
            for fn in files:
                own = place == temp or place.startswith(paths.get("tools") or "\x00")
                if fn.lower().endswith((".log", ".rpt", ".mdmp")) and (own or "binar" in fn.lower()):   # nothing unrelated
                    full = os.path.join(root, fn)
                    try:
                        if now - os.path.getmtime(full) < 300:
                            found.append(full)
                    except OSError:
                        pass
    for full in sorted(set(found))[:6]:
        if full.lower().endswith(".mdmp"):
            log(f"  crash file written by the tool: {full}")
            continue
        try:
            with open(full, "rb") as f:
                f.seek(max(0, os.path.getsize(full) - 6000))
                tail = f.read().decode("utf-8", "replace").replace("\x00", "").splitlines()[-30:]
        except OSError:
            continue
        log(f"  ---- end of {full} ----")
        for line in tail:
            if line.strip():
                log("    " + line.rstrip()[:1500])
    if not found:
        log("  The tools wrote no log of their own in the last few minutes.")
    try:
        _probe_binarize(paths, temp, src, log)
    except Exception as e:
        log(f"  (Binarize could not be tried directly: {e})")
    log("---- end of checks ----")


def _probe_binarize(paths, temp, src, log):
    """Runs Bohemia's Binarize directly, a few different ways, to find which part of the way Addon Builder starts it
    makes it stop. Each try is given 25 seconds: one that is still working then has got past the start."""
    import time
    tools = paths.get("tools") or ""
    exe = os.path.join(tools, "bin", "Binarize", "binarize.exe")
    if not os.path.isfile(exe):
        log(f"  Binarize was not found at {exe}")
        return
    wd = (paths.get("work_drive") or "P:\\").rstrip("\\/")
    try:
        from . import appdirs as _dirs
        log(f"  Atlas is running {'as administrator' if _dirs.is_admin() else 'as a normal user'}.")
    except Exception:
        pass
    own_list = os.path.join(src, "exclude.lst")
    stock_list = os.path.join(tools, "bin", "PboUtils", "exclude.lst")
    for label, f in (("the exclude list in the map folder", own_list), ("DayZ Tools' own exclude list", stock_list)):
        log(f"  {label}: {f} " + (f"({os.path.getsize(f)} bytes)" if os.path.isfile(f) else "IS NOT THERE"))
    try:
        log("  in the map's world folder: " + ", ".join(sorted(os.listdir(src))[:20]))
    except OSError:
        pass
    out_dir = os.path.join(temp, "_atlas_probe")
    common = ["-targetBonesInterval=56", "-maxProcesses=4", "-always", f"-addon={wd}", f"-textures={temp}",
              f"-binpath={os.path.join(tools, 'bin', 'Binarize')}"]
    tries = [("the way Addon Builder starts it", ["-noLogs", "-silent", f"-exclude={own_list}"]),
             ("with DayZ Tools' own exclude list", ["-noLogs", "-silent", f"-exclude={stock_list}"]),
             ("with no exclude list", ["-noLogs", "-silent"]),
             ("with its logs on", ["-silent", f"-exclude={own_list}"]),
             ("with its messages on (a window may open; note what it says)", [f"-exclude={own_list}"])]
    flags = 0x08000000 if sys.platform == "win32" else 0
    for label, extra in tries:
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir, exist_ok=True)
        cmd = [exe] + extra[:-1 if extra and extra[-1].startswith("-exclude") else len(extra)] + common
        if extra and extra[-1].startswith("-exclude"):
            cmd.append(extra[-1])
        cmd += [src, out_dir]
        t0 = time.time()
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=wd + os.sep,
                                 text=True, errors="replace", creationflags=flags if "messages on" not in label else 0)
        except OSError as e:
            log(f"  try: {label}: could not start ({e})")
            continue
        try:
            text, _ = p.communicate(timeout=25)
            took = time.time() - t0
            lines = [l.rstrip() for l in (text or "").splitlines() if l.strip() and "binarize.exe" not in l.lower()]
            log(f"  try: {label}: stopped after {took:.1f} s with code {p.returncode}"
                + (" (it finished)" if p.returncode == 0 else ""))
            for l in lines[-12:]:
                log("      " + l[:400])
        except subprocess.TimeoutExpired:
            try:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, timeout=20, creationflags=flags)
            except Exception:
                p.kill()
            try:
                text, _ = p.communicate(timeout=10)
            except Exception:
                text = ""
            lines = [l.rstrip() for l in (text or "").splitlines() if l.strip() and "binarize.exe" not in l.lower()]
            log(f"  try: {label}: still working after 25 s, so it got past the start (stopped by Atlas)")
            for l in lines[:6]:
                log("      " + l[:400])
    shutil.rmtree(out_dir, ignore_errors=True)
    # logs Binarize wrote during these tries
    now, seen = time.time(), []
    for place in (os.path.join(tools, "bin", "Binarize"), wd + "\\", os.environ.get("TEMP") or "", temp):
        if not place or not os.path.isdir(place):
            continue
        try:
            for fn in os.listdir(place):
                full = os.path.join(place, fn)
                if os.path.isfile(full) and fn.lower().endswith((".log", ".rpt", ".txt")) and now - os.path.getmtime(full) < 240 \
                        and ("bin" in fn.lower() or place != (os.environ.get("TEMP") or "")):
                    seen.append(full)
        except OSError:
            pass
    for full in seen[:5]:
        try:
            with open(full, "rb") as f:
                f.seek(max(0, os.path.getsize(full) - 4000))
                tail = f.read().decode("utf-8", "replace").replace("\x00", "").splitlines()[-25:]
        except OSError:
            continue
        log(f"  ---- end of {full} ----")
        for line in tail:
            if line.strip():
                log("      " + line.rstrip()[:400])


def _run(cmd, log, cwd=None):
    log("> " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    try:
        flags = 0x08000000 if sys.platform == "win32" else 0   # CREATE_NO_WINDOW: no black window per tool run
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd,
                             text=True, errors="replace", creationflags=flags)
    except OSError as e:
        log(f"Could not start: {e}")
        return 1, ""
    lines = []
    for line in p.stdout:
        line = line.rstrip()
        if line:
            lines.append(line)
            log("  " + line)
    p.wait()
    return p.returncode, "\n".join(lines)


_TOOLS = {}


def find_tool(tools_dir, exe):
    """Full path of one of DayZ Tools' programs (they have moved between versions, so the Bin folder is searched)."""
    key = (tools_dir, exe.lower())
    if key not in _TOOLS:
        hit = ""
        for dp, _, files in os.walk(os.path.join(tools_dir or "", "Bin")):
            for f in files:
                if f.lower() == exe.lower():
                    hit = os.path.join(dp, f)
                    break
            if hit:
                break
        _TOOLS[key] = hit
    return _TOOLS[key]


def _file_hash(path):
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fast_pack_data(project, paths, dest, cache_dir, log, progress=lambda f: None):
    """Packs the map's ground textures without converting what has not changed.

    DayZ Tools' packer converts every ground picture on every build, which is most of the time a build takes.
    Here each picture is converted once (several at a time), the result is kept, and on later builds only pictures
    whose content changed are converted again. The file is then written directly. Returns True when it worked;
    False means the caller should use the standard packer instead."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    conv = find_tool(paths.get("tools"), "ImageToPAA.exe")
    if not conv:
        log("Fast packing: ImageToPAA was not found in DayZ Tools, so the standard packer is used.")
        return False
    src = project["data"]
    os.makedirs(cache_dir, exist_ok=True)
    man_path = os.path.join(cache_dir, "converted.json")
    try:
        with open(man_path) as f:
            man = json.load(f)
    except (OSError, ValueError):
        man = {}
    pics, others = [], []
    for dp, _, files in os.walk(src):
        for fn in sorted(files):
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, src).replace("/", "\\")
            low = fn.lower()
            if low.endswith((".png", ".tga")):
                pics.append((rel, full))
            elif not low.endswith((".lst", ".paa.part")):
                others.append((rel, full))
    todo, keep = [], {}
    for rel, full in pics:
        h = _file_hash(full)
        out = os.path.join(cache_dir, rel.rsplit(".", 1)[0].replace("\\", "__") + ".paa")
        keep[rel] = (h, out)
        if man.get(rel) != h or not os.path.isfile(out) or os.path.getsize(out) == 0:
            todo.append((rel, full, out))
    log(f"Fast packing: {len(pics):,} ground pictures, {len(todo):,} changed since the last build"
        + ("." if todo else ": nothing to convert."))
    flags = 0x08000000 if sys.platform == "win32" else 0
    done = [0]

    def one(item):
        rel, full, out = item
        try:
            if os.path.isfile(out):
                os.remove(out)
            r = subprocess.run([conv, full, out], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               creationflags=flags, timeout=600)
            ok = os.path.isfile(out) and os.path.getsize(out) > 0
            err = "" if ok else (r.stdout or b"").decode("latin-1", "replace")[-200:].strip()
        except (OSError, subprocess.SubprocessError) as e:
            ok, err = False, str(e)
        done[0] += 1
        if done[0] % 25 == 0:
            progress(done[0] / max(1, len(todo)))
        return rel, ok, err
    if todo:
        with ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 4) - 1))) as ex:
            results = list(ex.map(one, todo))
        bad = [(rel, err) for rel, ok, err in results if not ok]
        for rel, ok, _ in results:
            if ok:
                man[rel] = keep[rel][0]
        with open(man_path, "w") as f:
            json.dump(man, f)
        if bad:
            log(f"Fast packing: {len(bad)} pictures could not be converted (first: {bad[0][0]}: {bad[0][1] or 'no output'}). "
                "The standard packer is used instead.")
            return False
    entries = []
    for rel, full in others:
        with open(full, "rb") as f:
            blob = f.read()
        if rel.lower().endswith((".rvmat", ".cpp", ".hpp", ".cfg")):
            text = blob.decode("latin-1")
            text = re.sub(r'\.(png|tga)"', '.paa"', text, flags=re.I)
            blob = text.encode("latin-1")
        entries.append((rel.lower().encode("latin-1"), 0, 0, 0, 0, blob))
    for rel, (h, out) in keep.items():
        with open(out, "rb") as f:
            entries.append(((rel.rsplit(".", 1)[0] + ".paa").lower().encode("latin-1"), 0, 0, 0, 0, f.read()))
    entries.sort(key=lambda e: e[0])
    prefix = f"{project['prefix']}\\data".encode("latin-1")
    write_pbo(dest + ".part", [(b"prefix", prefix)], entries)
    os.replace(dest + ".part", dest)
    log(f"Fast packing: wrote the data file with {len(entries):,} files.")
    return True


def sign_mod(mod_dir, paths, key_dir, author, log):
    """Signs every file of the mod with this PC's own key, so servers that check signatures accept it. The key
    pair is made once and kept in the Atlas data folder; the public half is copied into the mod's Keys folder."""
    create, sign = find_tool(paths.get("tools"), "DSCreateKey.exe"), find_tool(paths.get("tools"), "DSSignFile.exe")
    if not (create and sign):
        log("Signing: DSCreateKey and DSSignFile were not found in DayZ Tools, so the mod is not signed.")
        return None
    name = re.sub(r"[^A-Za-z0-9_]", "", str(author or "").replace(" ", "_"))[:32] or "AtlasMaps"
    os.makedirs(key_dir, exist_ok=True)
    private, public = os.path.join(key_dir, name + ".biprivatekey"), os.path.join(key_dir, name + ".bikey")
    if not (os.path.isfile(private) and os.path.isfile(public)):
        code, _ = _run([create, name], lambda m: None, cwd=key_dir)
        if not (os.path.isfile(private) and os.path.isfile(public)):
            log(f"Signing: the key could not be created (DSCreateKey returned {code}), so the mod is not signed.")
            return None
        log(f"Signing: made a new key called {name}. It is kept in {key_dir}. Back that folder up and never share the "
            ".biprivatekey file: whoever has it can sign mods as you.")
    addons = os.path.join(mod_dir, "Addons")
    n = 0
    for f in sorted(os.listdir(addons)):
        if f.lower().endswith(".bisign"):
            os.remove(os.path.join(addons, f))
    for f in sorted(os.listdir(addons)):
        if f.lower().endswith(".pbo"):
            _run([sign, private, os.path.join(addons, f)], lambda m: None, cwd=addons)
            if any(g.lower().startswith(f.lower() + ".") and g.lower().endswith(".bisign") for g in os.listdir(addons)):
                n += 1
            else:
                log(f"Signing: {f} could not be signed.")
    keys = os.path.join(mod_dir, "Keys")
    os.makedirs(keys, exist_ok=True)
    shutil.copyfile(public, os.path.join(keys, name + ".bikey"))
    log(f"Signing: {n} files signed with the key {name}. Servers need {name}.bikey (in the mod's Keys folder) in their keys folder.")
    return name


def pack(project, paths, out_dir, mod_name, log, author="", fast_cache=None, progress=lambda f: None):
    """Packs world and data with Addon Builder (binarize on). Returns the mod folder."""
    if sys.platform != "win32":
        raise RuntimeError("Packing needs Windows with DayZ Tools installed.")
    ab = os.path.join(paths["tools"], "Bin", "AddonBuilder", "AddonBuilder.exe")
    if not os.path.isfile(ab):
        raise RuntimeError(f"Addon Builder was not found at {ab}")
    mod = os.path.join(out_dir, "@" + mod_name)
    addons = os.path.join(mod, "Addons")
    os.makedirs(addons, exist_ok=True)
    temp = os.path.join(out_dir, "_temp")
    os.makedirs(temp, exist_ok=True)
    cls, prefix = project["class_name"], project["prefix"]
    results = {}
    for part in ("data", "world"):
        src = project[part]
        if part == "data" and fast_cache:
            dest = os.path.join(addons, f"{cls}_{part}.pbo")
            try:
                fast = fast_pack_data(project, paths, dest, fast_cache, log, progress)
            except Exception as e:
                log(f"Fast packing stopped ({e}). The standard packer is used instead.")
                fast = False
            if fast:
                names = [x.lower() for x in list_pbo(dest)]
                results[part] = names
                paa = sum(1 for x in names if x.endswith(".paa"))
                rv = sum(1 for x in names if x.endswith(".rvmat"))
                log(f"data: {os.path.getsize(dest) / 1048576:.1f} MB, {len(names)} files ({paa} textures, {rv} ground materials)")
                if rv == 0 or paa == 0:
                    raise RuntimeError("The data file came out without textures or ground materials; the map would crash on load.")
                continue
        staging = os.path.join(out_dir, "_packed", part)
        shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging, exist_ok=True)
        base = [ab, src, staging, "-clear", f"-prefix={prefix}\\{part}", f"-project={paths['work_drive']}", f"-temp={temp}"]
        stop_stale_tools(log)
        log(f"Packing {part} (this is the slow step; the tool converts every texture)...")
        code, text = _run(base + ["-binarizeAllTextures"], log)
        pbos = [f for f in os.listdir(staging) if f.lower().endswith(".pbo")]
        if not pbos:
            log("No PBO produced; trying again without the texture switch...")
            code, text = _run(base, log)
            pbos = [f for f in os.listdir(staging) if f.lower().endswith(".pbo")]
        if not pbos:
            try:
                _why_no_pbo(paths, temp, src, log)
            except Exception as e:
                log(f"(The extra checks could not run: {e})")
            raise RuntimeError(f"Addon Builder did not produce a PBO for '{part}'. The lines above show what it reported.")
        dest = os.path.join(addons, f"{cls}_{part}.pbo")
        shutil.copyfile(os.path.join(staging, pbos[0]), dest)
        if part == "data":
            add_layer_materials(dest, os.path.join(src, "layers"), log)
        names = [x.lower() for x in list_pbo(dest)]
        results[part] = names
        size = os.path.getsize(dest)
        log(f"{part}: {size / 1048576:.1f} MB, {len(names)} files")
        if part == "world":
            if not any(x.endswith(".wrp") for x in names):
                raise RuntimeError("The packed world PBO has no .wrp inside. Binarize rejected the world file; see the lines above.")
            if not any(x.endswith("config.bin") or x.endswith("config.cpp") for x in names):
                log("WARNING: no config in the world PBO.")
        else:
            png = sum(1 for x in names if x.endswith(".png"))
            paa = sum(1 for x in names if x.endswith(".paa"))
            log(f"data textures: {paa} converted (.paa), {png} left as .png")
            rv = sum(1 for x in names if x.endswith(".rvmat"))
            if rv == 0:
                raise RuntimeError("The data PBO has no ground material (.rvmat) files; the map would crash on load.")
            if paa == 0:
                log("WARNING: no textures were converted. The ground will likely show as white or black in game.")
    with open(os.path.join(mod, "mod.cpp"), "w", newline="") as f:
        who = re.sub(r'["\\\r\n;]', "", str(author or "")).strip()[:60] or "Unknown"
        f.write(f'name = "{mod_name}";\r\nauthor = "{who}";\r\noverview = "Map built with DownBad Atlas.";\r\n')
    return mod, results


def write_launcher(out_dir, mod_dir, mission_dir, paths, cls, extra_mods=()):
    """extra_mods: folders of the mods whose models are placed on the map; the game must load them too."""
    bat = os.path.join(out_dir, f"Play-{cls}.bat")
    exe = os.path.join(paths["game"], "DayZ_x64.exe")
    mods = ";".join([mod_dir] + [m for m in extra_mods if m])
    with open(bat, "w", newline="") as f:
        f.write("@echo off\r\n"
                f'cd /d "{paths["game"]}"\r\n'
                f'start "" "{exe}" "-mod={mods}" "-mission={mission_dir}" "-profiles={os.path.join(out_dir, "profile")}" -nosplash -noPause -noBenchmark -doLogs -scriptDebug=true\r\n')
    return bat
