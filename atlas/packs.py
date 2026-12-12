"""Ready-made DownBad model packs that travel inside a map's own mod.

A pack is a folder under atlas/packs/<top>/ holding models, textures and materials exactly as they sit inside the
game (the folder name is the first part of every path), plus pack.json listing the models and their sizes.
"dbdead" holds the dead coconut palms: the Eden coconut palms with dry brown fronds, used fallen and standing.

A pack whose pack.json says "binarize": true holds editable models (with model.cfg for doors and other moving
parts) and a config.cpp. On Windows it is packed with Bohemia's Addon Builder, binarize on, the same way the map
itself is, so its doors open in game. Its loot.xml (loot places in the format of mapgroupproto.xml) is added to the
map's server mission."""
import json
import os

from . import appdirs as _dirs

PACK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packs")
PACK_DIRS = [os.path.join(_dirs.DATA_DIR, "packs"), PACK_DIR]   # the user's own packs win over built-in ones


def _root(top):
    for d in PACK_DIRS:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:                       # folder names may have any case (DB_Tropical for db_tropical)
            if n.lower() == str(top).lower() and os.path.isfile(os.path.join(d, n, "pack.json")):
                return os.path.join(d, n)
    return os.path.join(PACK_DIR, top)


def tops():
    out = set()
    for d in PACK_DIRS:
        try:
            out |= {n.lower() for n in os.listdir(d) if os.path.isfile(os.path.join(d, n, "pack.json"))}
        except OSError:
            pass
    return sorted(out)


def models(top):
    """The models of a pack as library-style entries (p, min, max). Empty when the pack is not installed."""
    try:
        with open(os.path.join(_root(top), "pack.json")) as f:
            return list(json.load(f).get("models") or [])
    except (OSError, ValueError):
        return []


SKIP = ("pack.json", "loot.xml")


def info(top):
    try:
        with open(os.path.join(_root(top), "pack.json")) as f:
            return json.load(f) or {}
    except (OSError, ValueError):
        return {}


def loot(top):
    """The pack's loot places (mapgroupproto.xml groups), or ''."""
    try:
        with open(os.path.join(_root(top), "loot.xml"), encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


def _binarized(top, root, addons_dir, cls, paths, log):
    """Packs the pack with Addon Builder (binarize on) from the work drive. Returns the file count, or None."""
    import shutil
    from . import build
    tools, drive = (paths or {}).get("tools"), (paths or {}).get("work_drive")
    if not tools or not drive:
        return None
    ab = os.path.join(tools, "Bin", "AddonBuilder", "AddonBuilder.exe")
    if not os.path.isfile(ab):
        return None
    folder = os.path.basename(root)
    src = os.path.join(drive + os.sep if len(drive) == 2 else drive, folder)
    shutil.rmtree(src, ignore_errors=True)
    shutil.copytree(root, src, ignore=shutil.ignore_patterns(*SKIP))
    out = os.path.join(os.path.dirname(addons_dir), "..", "_packed", "pack_" + top)
    out = os.path.normpath(out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)
    temp = os.path.normpath(os.path.join(os.path.dirname(addons_dir), "..", "_temp"))
    os.makedirs(temp, exist_ok=True)
    build.stop_stale_tools(log)
    log(f"Packing the DownBad model pack '{folder}' with Binarize (so its doors and moving parts work)...")
    build._run([ab, src, out, "-clear", f"-prefix={folder}", f"-project={drive}", f"-temp={temp}"], log)
    pbos = [f for f in os.listdir(out) if f.lower().endswith(".pbo")]
    if not pbos:
        log(f"WARNING: Addon Builder made no PBO for the pack '{folder}'. It is added unbinarized instead: "
            "it shows in game, but its doors do not move.")
        return None
    shutil.copyfile(os.path.join(out, pbos[0]), os.path.join(addons_dir, f"{cls}_x_{top}.pbo"))
    return len(build.list_pbo(os.path.join(addons_dir, f"{cls}_x_{top}.pbo")))


def write(top, addons_dir, cls, log=lambda m: None, paths=None):
    """Write one pack into the map's mod as <cls>_x_<top>.pbo. Returns the number of files."""
    from .unpack import _write_pbo
    root = _root(top)
    if info(top).get("binarize"):
        try:
            n = _binarized(top, root, addons_dir, cls, paths, log)
        except Exception as e:
            log(f"WARNING: binarizing the pack '{top}' failed ({e}); it is added unbinarized.")
            n = None
        if n:
            return n
    blobs = {}
    for folder, _, names in os.walk(root):
        for n in names:
            if n in SKIP:
                continue
            full = os.path.join(folder, n)
            with open(full, "rb") as f:
                blobs[os.path.relpath(full, root).replace("/", "\\").lower()] = f.read()
    if not blobs:
        return 0
    _write_pbo(os.path.join(addons_dir, f"{cls}_x_{top}.pbo"), top, {n: (None, 0, 0, 0, 0) for n in blobs}, blobs)
    return len(blobs)
