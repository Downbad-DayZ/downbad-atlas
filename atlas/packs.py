"""Ready-made DownBad model packs that travel inside a map's own mod.

A pack is a folder under atlas/packs/<top>/ holding models, textures and materials exactly as they sit inside the
game (the folder name is the first part of every path), plus pack.json listing the models and their sizes.
"dbdead" holds the dead coconut palms: the Eden coconut palms with dry brown fronds, used fallen and standing."""
import json
import os

from . import appdirs as _dirs

PACK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packs")
PACK_DIRS = [os.path.join(_dirs.DATA_DIR, "packs"), PACK_DIR]   # the user's own packs win over built-in ones


def _root(top):
    for d in PACK_DIRS:
        if os.path.isfile(os.path.join(d, top, "pack.json")):
            return os.path.join(d, top)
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


def write(top, addons_dir, cls, log=lambda m: None):
    """Write one pack into the map's mod as <cls>_x_<top>.pbo. Returns the number of files."""
    from .unpack import _write_pbo
    root = _root(top)
    blobs = {}
    for folder, _, names in os.walk(root):
        for n in names:
            if n == "pack.json":
                continue
            full = os.path.join(folder, n)
            with open(full, "rb") as f:
                blobs[os.path.relpath(full, root).replace("/", "\\").lower()] = f.read()
    if not blobs:
        return 0
    _write_pbo(os.path.join(addons_dir, f"{cls}_x_{top}.pbo"), top, {n: (None, 0, 0, 0, 0) for n in blobs}, blobs)
    return len(blobs)
