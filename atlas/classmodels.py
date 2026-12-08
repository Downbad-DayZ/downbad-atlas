"""Which model file belongs to which class name.

An edit made in the editor names many objects by class (Land_Wreck_Lada_Green) rather than by model file. To put
such an object into the map itself Atlas needs the model, and that is written in the game's and the mods' own
settings files. This reads those files (the packed "config.bin" form and plain config.cpp) and keeps the answer in
library/class_models.json so the slow part runs once."""
import json
import os
import re
import struct

from . import unpack
from . import appdirs as _dirs

CACHE = os.path.join(_dirs.DATA_DIR, "library", "class_models.json")
BUILDING = ("house", "housenodestruct", "static", "building", "nonstrategic", "strategic", "wreck", "rock", "plant")


def _rap_classes(data, top="CfgVehicles"):
    """{class: (parent, model or '')} for the classes directly under `top` in a packed settings file."""
    if data[:4] != b"\x00raP":
        return {}
    n = len(data)

    def cstr(p):
        e = data.index(b"\x00", p)
        return data[p:e].decode("latin-1"), e + 1

    def cint(p):
        v = shift = 0
        while True:
            b = data[p]
            p += 1
            v |= (b & 0x7F) << shift
            if not b & 0x80:
                return v, p
            shift += 7

    def skip_array(p):
        cnt, p = cint(p)
        for _ in range(cnt):
            t = data[p]
            p += 1
            if t == 0:
                _, p = cstr(p)
            elif t in (1, 2):
                p += 4
            elif t == 3:
                p = skip_array(p)
            else:
                raise ValueError("unknown array element")
        return p

    def body(off, want_values=False):
        """Entries of the class whose body starts at off: (parent, {child: offset}, {name: string value})."""
        parent, p = cstr(off)
        cnt, p = cint(p)
        kids, vals = {}, {}
        for _ in range(cnt):
            t = data[p]
            p += 1
            if t == 0:
                name, p = cstr(p)
                kids[name] = struct.unpack_from("<I", data, p)[0]
                p += 4
            elif t == 1:
                sub = data[p]
                p += 1
                name, p = cstr(p)
                if sub == 0:
                    v, p = cstr(p)
                    if want_values:
                        vals[name.lower()] = v
                else:
                    p += 4
            elif t == 2:
                _, p = cstr(p)
                p = skip_array(p)
            elif t in (3, 4):
                _, p = cstr(p)
            elif t == 5:
                p += 4
                _, p = cstr(p)
                p = skip_array(p)
            else:
                raise ValueError("unknown entry")
        return parent, kids, vals
    out = {}
    try:
        _, root, _ = body(16)
        for name, off in root.items():
            if name.lower() != top.lower() or off >= n:
                continue
            _, classes, _ = body(off)
            for cname, coff in classes.items():
                if coff < n:
                    parent, _, vals = body(coff, True)
                    out[cname] = (parent, vals.get("model", ""))
    except (ValueError, IndexError, struct.error):
        pass
    return out


def _text_classes(text):
    """The same from a plain config.cpp, roughly: good enough for 'class X: Y { ... model = "..."; }'."""
    out = {}
    m = re.search(r"class\s+CfgVehicles\b", text)
    if not m:
        return out
    for c in re.finditer(r"class\s+(\w+)\s*:\s*(\w+)\s*\{", text[m.end():]):
        rest = text[m.end() + c.end():]
        stop = re.search(r"\bclass\s+\w+", rest)
        chunk = rest[:stop.start()] if stop else rest[:4000]
        mm = re.search(r'\bmodel\s*=\s*"([^"]*)"', chunk)
        out[c.group(1)] = (c.group(2), mm.group(1) if mm else "")
    return out


def scan(game, log=lambda m: None):
    """Reads every settings file of the game and the installed mods. Returns {class lower: [parent lower, model]}."""
    roots = [os.path.join(game, "Addons"), os.path.join(game, "dta")] + [m["path"] for m in unpack.installed_mods(game)]
    pbos = []
    for r in roots:
        pbos += unpack.find_pbos(r)
    stamp = [len(pbos), int(sum(os.path.getmtime(p) for p in pbos if os.path.isfile(p)))]
    try:
        with open(CACHE) as f:
            saved = json.load(f)
        if saved.get("stamp") == stamp:
            return saved["classes"]
    except (OSError, ValueError, KeyError):
        pass
    log(f"Reading the class list of the game and {len(roots) - 2} mods ({len(pbos)} packed files; only needed when they change)...")
    classes = {}
    for pbo in pbos:
        try:
            with open(pbo, "rb") as f:
                props, entries, pos = unpack.read_header(f)
        except (OSError, struct.error, ValueError):
            continue
        for name, packing, orig, size in entries:
            low = name.lower()
            if low.endswith("config.bin") or low.endswith("config.cpp"):
                try:
                    data = unpack._read_entry((pbo, pos, size, packing, orig))
                    got = _rap_classes(data) if low.endswith(".bin") else _text_classes(data.decode("latin-1", "replace"))
                except Exception:
                    got = {}
                for c, (parent, model) in got.items():
                    cur = classes.get(c.lower())
                    if cur is None or (model and not cur[1]):
                        classes[c.lower()] = [parent.lower(), model.replace("/", "\\").strip("\\").lower()]
            pos += size
    try:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w") as f:
            json.dump(dict(stamp=stamp, classes=classes), f)
    except OSError:
        pass
    log(f"Class list: {len(classes):,} classes known.")
    return classes


def model_of(classes, name):
    """(model file, True if this is a building or prop that can be part of the map) for a class name."""
    low = name.lower()
    model, chain, cur = "", [], low
    for _ in range(16):
        ent = classes.get(cur)
        if not ent:
            break
        chain.append(cur)
        if not model and ent[1]:
            model = ent[1]
        cur = ent[0]
        if not cur:
            break
    chain.append(cur or "")
    if model and not model.endswith(".p3d"):
        model += ".p3d"
    fixed = low.startswith(("land_", "staticobj_", "bldr_")) or any(
        c in BUILDING or c.startswith(("house", "wreck", "static")) for c in chain)
    return model, bool(model) and fixed
