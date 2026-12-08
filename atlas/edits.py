"""Hand-built edits (towns, bases, roads) made in DownBad Architect and saved as .dze files.

Drop the .dze into the Edits folder. On the next build every object in it becomes part of the map itself, exactly
where it was placed, and the map's own trees keep clear of it. The few things that cannot be map objects (items
with behaviour of their own, or classes whose model Atlas cannot find) go into a server spawn file instead."""
import json
import math
import os
import struct

import numpy as np
from . import appdirs as _dirs

EDITS_DIR = os.path.join(_dirs.DATA_DIR, "Edits")
NO_CLEAR = ("\\clutter\\", "decal", "\\roads\\parts\\", "garbage_ground", "l_plane")   # flat or tiny: trees unaffected


def read_dze(path):
    """The binary "EditorBinned" file (version 8, as Architect writes it)."""
    with open(path, "rb") as f:
        d = f.read()
    p = 0

    def i():
        nonlocal p
        v = struct.unpack_from("<i", d, p)[0]
        p += 4
        return v

    def fl():
        nonlocal p
        v = struct.unpack_from("<f", d, p)[0]
        p += 4
        return v

    def s():
        nonlocal p
        n = i()
        if n < 0 or n > 4096:
            raise ValueError("not an editor file this version can read")
        v = d[p:p + n].decode("utf-8", "replace")
        p += n
        return v

    def fa():
        return [fl() for _ in range(i())]
    if s() != "EditorBinned":
        raise ValueError("not an editor (.dze) file")
    i()
    world = s()
    fa()
    s()
    for _ in range(i()):
        s()
    i(); i()
    objs = []
    for _ in range(i()):
        t = s(); s()
        pos = fa(); ori = fa(); sc = fl()
        for _ in range(6):
            i()
        s(); i()
        objs.append((t, pos, ori, sc))
    dels = []
    for _ in range(i()):
        t = s(); pos = fa(); i(); s()
        dels.append((t, pos))
    return dict(world=world, objects=objs, deleted=dels)


def files(cls):
    os.makedirs(EDITS_DIR, exist_ok=True)
    out = []
    for d in (EDITS_DIR, os.path.join(EDITS_DIR, cls)):
        try:
            out += [os.path.join(d, n) for n in sorted(os.listdir(d)) if n.lower().endswith(".dze")]
        except OSError:
            pass
    return out


def matrix(pos, ori, scale):
    """Editor position + yaw/pitch/roll (degrees) + scale as the 12 numbers the map file wants. The roll
    direction was checked against this map's own slope-aligned pieces."""
    y, pt, r = (math.radians(float(v)) for v in ori)
    fwd = np.array([math.sin(y) * math.cos(pt), math.sin(pt), math.cos(y) * math.cos(pt)])
    side0 = np.array([math.cos(y), 0.0, -math.sin(y)])
    up0 = np.cross(fwd, side0)
    side = side0 * math.cos(r) - up0 * math.sin(r)
    up = up0 * math.cos(r) + side0 * math.sin(r)
    sc = float(scale) if scale and scale > 0 else 1.0
    return tuple(float(v) for v in np.concatenate([side * sc, up * sc, fwd * sc, np.asarray(pos, dtype=np.float64)]))


def placed_file(cls):
    return os.path.join(EDITS_DIR, cls, "studio.json")


def placed(cls):
    """Objects placed by hand in the 3D Studio."""
    import json
    try:
        with open(placed_file(cls), encoding="utf-8") as f:
            return [i for i in json.load(f) if isinstance(i, dict) and i.get("p")]
    except (OSError, ValueError):
        return []


def save_placed(cls, items):
    import json
    os.makedirs(os.path.dirname(placed_file(cls)), exist_ok=True)
    keep = [dict(p=str(i["p"]).lower(), x=round(float(i["x"]), 2), z=round(float(i["z"]), 2), off=round(float(i.get("off") or 0), 2),
                 yaw=round(float(i.get("yaw") or 0), 1), s=round(float(i.get("s") or 1), 3)) for i in (items or []) if i.get("p")]
    with open(placed_file(cls), "w", encoding="utf-8") as f:
        json.dump(keep, f)
    return len(keep)


def load(cls, library, log=lambda m: None, game=None, ground=None):
    """Everything from the edit files of this map: objects for the map file, discs the forest must keep out of,
    trees the editor removed, and the leftovers for the server."""
    out = dict(objects=[], clear=[], deleted=[], server=[], files=0)
    models = (library or {}).get("models") or []
    by_stem, size = {}, {}
    for m in models:
        p = str(m.get("p", "")).lower()
        by_stem.setdefault(p.split("\\")[-1][:-4], p)
        try:
            size[p] = max(m["max"][0] - m["min"][0], m["max"][2] - m["min"][2])
        except (KeyError, TypeError, IndexError):
            pass
    classes = None
    for path in files(cls):
        try:
            data = read_dze(path)
        except (OSError, ValueError, struct.error) as e:
            log(f"Note: the edit file {os.path.basename(path)} could not be read ({e}). It was skipped.")
            continue
        if data["world"] and data["world"].lower() != cls.lower():
            log(f"Note: {os.path.basename(path)} was made on the map '{data['world']}', not this one. It was skipped.")
            continue
        out["files"] += 1
        baked = 0
        left = {}
        for t, pos, ori, sc in data["objects"]:
            if len(pos) != 3 or len(ori) != 3:
                continue
            low = t.lower()
            model = None
            if low.endswith(".p3d"):
                model = low
            else:
                for pre in ("land_", "staticobj_", "bldr_"):
                    if low.startswith(pre) and low[len(pre):] in by_stem:
                        model = by_stem[low[len(pre):]]
                        break
            if model is None and game and os.path.isdir(game):
                # not a name Atlas can match to a model by itself: ask the game's and the mods' own class lists
                if classes is None:
                    from . import classmodels
                    try:
                        classes = classmodels.scan(game, log)
                    except Exception as e:      # the lookup is a help, never a reason to fail a build
                        log(f"Note: the class list could not be read ({e}).")
                        classes = {}
                from . import classmodels
                found, fixed = classmodels.model_of(classes, t)
                if fixed:
                    model = found
            if model is None:
                left[t] = left.get(t, 0) + 1
                out["server"].append(dict(name=t, pos=[round(float(v), 3) for v in pos],
                                          ypr=[round(float(v), 3) for v in ori], scale=round(float(sc or 1.0), 3),
                                          enableCEPersistency=0))
                continue
            out["objects"].append((matrix(pos, ori, sc), model))
            baked += 1
            if not any(k in model for k in NO_CLEAR):
                r = float(np.clip(0.5 * size.get(model, 5.0) * (sc or 1.0) * 0.9, 1.5, 30.0))
                out["clear"].append((float(pos[0]), float(pos[2]), r))
        for t, pos in data["deleted"]:
            if len(pos) == 3:
                out["deleted"].append((float(pos[0]), float(pos[2])))
        log(f"Edits: {baked:,} objects from {os.path.basename(path)} are built into the map"
            + (f", {len(data['deleted'])} trees it removed are left out" if data["deleted"] else "") + ".")
    low_y = {str(m.get("p", "")).lower(): float(m["min"][1]) for m in models if m.get("min")}
    mine = 0
    for i in placed(cls):       # objects placed in the 3D Studio stand on the land as it is in this build
        model = str(i["p"]).lower()
        if model not in low_y:
            continue
        sc = float(i.get("s") or 1.0)
        gy = float(ground(i["x"], i["z"])) if ground else 0.0
        pos = (float(i["x"]), gy - low_y[model] * sc + float(i.get("off") or 0.0), float(i["z"]))
        out["objects"].append((matrix(pos, (float(i.get("yaw") or 0.0), 0.0, 0.0), sc), model))
        mine += 1
        if not any(k in model for k in NO_CLEAR):
            out["clear"].append((pos[0], pos[2], float(np.clip(0.5 * size.get(model, 5.0) * sc * 0.9, 1.5, 30.0))))
    if mine:
        out["files"] += 1
        log(f"Studio: {mine:,} objects you placed are built into the map.")
    if out["server"]:
        names = {}
        for o in out["server"]:
            names[o["name"]] = names.get(o["name"], 0) + 1
        top = ", ".join(f"{n} x{c}" for n, c in sorted(names.items(), key=lambda kv: -kv[1])[:12])
        log(f"Edits: {len(out['server']):,} objects cannot be part of the map itself (things with behaviour of their own, "
            f"or classes with no model to be found). They are saved as a server spawn file: {top}"
            + (" ..." if len(names) > 12 else ""))
    return out
