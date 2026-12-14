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
PLANT_DIRS = ("\\plants", "\\trees\\", "\\tree\\", "\\bushes\\", "\\bush\\", "\\palms\\")
PLANT_CLEAR = 1.5       # a tree, bush or palm in an edit only keeps the forest off its own trunk


def is_plant(model):
    """A tree, bush or palm: the map's forest grows right up to it, as it would round any other tree."""
    m = model.lower().replace("/", "\\")
    if any(k in m for k in PLANT_DIRS):
        return True
    stem = m.rsplit("\\", 1)[-1]
    return stem[:2] in ("t_", "b_") and stem.endswith(".p3d")


def clear_discs(model, pos, yaw, sc, size, reach=None, box=None):
    """Discs (x, z, r) the map's forest keeps out of for one edit object. A building with known bounds gets its
    footprint rectangle (grown by a metre) covered with discs, wherever its centre point sits: big halls whose
    model starts far to one side of its centre point, and anything longer than 60 m, are covered end to end."""
    if is_plant(model) or not box or model not in box:
        return [(float(pos[0]), float(pos[2]), clear_radius(model, size, sc, reach))]
    (x0, z0), (x1, z1) = box[model]
    s_ = float(sc or 1.0)
    x0, x1, z0, z1 = x0 * s_ - 1.0, x1 * s_ + 1.0, z0 * s_ - 1.0, z1 * s_ + 1.0
    t = math.radians(float(yaw or 0.0))
    ca, sa = math.cos(t), math.sin(t)
    w, d = x1 - x0, z1 - z0
    nu, nw = max(1, int(math.ceil(w / 12.0))), max(1, int(math.ceil(d / 12.0)))
    cu, cw = w / nu, d / nw
    r = 0.5 * math.hypot(cu, cw) + 0.25
    out = []
    for a in range(nu):
        for b in range(nw):
            u = x0 + (a + 0.5) * cu
            v = z0 + (b + 0.5) * cw
            out.append((float(pos[0] + u * ca + v * sa), float(pos[2] - u * sa + v * ca), float(r)))
    return out


def without_plants_under(objects, discs):
    """Trees and bushes from the edit files that stand where a building was placed by hand in the Studio are left
    out, so a temple or hut put down in the jungle has no tree growing through it. Returns the objects kept and
    how many plants were left out."""
    if not discs or not objects:
        return list(objects), 0
    d = np.asarray(discs, np.float64)
    keep, gone = [], 0
    for m12, model in objects:
        if is_plant(model):
            dx = d[:, 0] - m12[9]; dz = d[:, 1] - m12[11]
            if np.any(dx * dx + dz * dz < d[:, 2] * d[:, 2]):
                gone += 1
                continue
        keep.append((m12, model))
    return keep, gone


def clear_radius(model, size, sc, reach=None):
    """How far the map's forest keeps off an edit object. A building's circle reaches its farthest corner plus
    a metre, so no tree grows through a corner of a long house; a tree only keeps the forest off its trunk."""
    if is_plant(model):
        return PLANT_CLEAR
    if reach and model in reach:
        return float(np.clip(reach[model] * (sc or 1.0) + 1.0, 1.5, 30.0))
    return float(np.clip(0.5 * size.get(model, 5.0) * (sc or 1.0) * 0.9, 1.5, 30.0))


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


HUGS_GROUND = ("\\roads\\sidewalks\\", "\\roads\\panels\\", "garbage_ground")   # used when a model's own setting cannot be read
_PLACEMENT = {}
PAVEMENT = ("\\roads\\", "sidewalk", "pavement", "asf", "panel", "concrete", "tiles", "kerb")   # streets and squares, not litter
FLAT_PIECE = 0.6      # metres tall at most: what counts as pavement
ON_LAND = 0.5         # metres from the land at most for a piece to count as lying on it


def placement_of(model, work_drive):
    """How the game stands a model on the land, from the model's own "placement" setting ('slope', 'slopelandcontact',
    'vertical' ...). '' when it has none or the file cannot be read. Pieces set to follow the slope (pavement and
    the like) are laid along the land by the game when an editor spawns them, but not when they are part of the
    map: there the map file has to hold the tilt itself."""
    import re
    key = str(model).lower()
    if key not in _PLACEMENT:
        val = None
        try:
            with open(os.path.join(work_drive or "P:\\", *key.split("\\")), "rb") as f:
                d = f.read()
            m = re.search(rb"\x00placement\x00([A-Za-z]{3,24})\x00", d)
            val = m.group(1).decode("ascii").lower() if m else ""
        except OSError:
            val = None
        _PLACEMENT[key] = val
    return _PLACEMENT[key]


def follows_slope(model, work_drive):
    p = placement_of(model, work_drive)
    if p is None:          # file not readable: go by the kind of piece
        return any(k in str(model).lower() for k in HUGS_GROUND)
    return p.startswith("slope")


def on_slope(pos, yaw_deg, scale, ground, lift=0.0, reach=2.5):
    """The 12 numbers for a piece lying on the land at this spot: turned to its heading, tilted to the slope there."""
    x, z = float(pos[0]), float(pos[2])
    gx = (ground(x + reach, z) - ground(x - reach, z)) / (2 * reach)
    gz = (ground(x, z + reach) - ground(x, z - reach)) / (2 * reach)
    up = np.array([-gx, 1.0, -gz]); up /= np.linalg.norm(up)
    y = math.radians(float(yaw_deg))
    f0 = np.array([math.sin(y), 0.0, math.cos(y)])
    fwd = f0 - up * float(f0 @ up); fwd /= np.linalg.norm(fwd)
    side = np.cross(up, fwd)
    sc = float(scale) if scale and scale > 0 else 1.0
    p = np.array([x, float(ground(x, z)) + lift, z])
    return tuple(float(v) for v in np.concatenate([side * sc, up * sc, fwd * sc, p]))


def read_arc(path, objects, log=lambda m: None):
    """The .arc file Architect saves next to a .dze: one line per object, in the same order, with what only the
    running game knows - its exact transform ("x": side, up, forward, position), the model it is drawn with ("m"),
    the height of the land under it when saved ("g") and the land's own up direction there ("n"). Returns a list
    lined up with `objects`, or None when there is no such file or it was saved at a different time than the .dze."""
    import json
    if not os.path.isfile(path):
        return None
    rows = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = json.loads(f.readline() or "{}")
            if not isinstance(head, dict) or not head.get("arc"):
                raise ValueError("not an .arc file")
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except (OSError, ValueError) as e:
        log(f"Note: {os.path.basename(path)} could not be read ({e}). The .dze is used on its own.")
        return None
    name = os.path.basename(path)
    if len(rows) != len(objects):
        log(f"Note: {name} lists {len(rows):,} objects but its .dze has {len(objects):,}. They were saved at different "
            "times, so the .arc is ignored. Save the build again in Architect to get a matching pair.")
        return None
    for r, (_t, pos, _ori, _sc) in zip(rows, objects):
        x = r.get("x") or []
        if len(x) != 12 or len(pos) != 3 or not all(math.isfinite(float(v)) for v in x) \
                or max(abs(float(x[9 + i]) - float(pos[i])) for i in range(3)) > 0.05:
            log(f"Note: {name} does not line up with its .dze (an object is in a different place). The .arc is ignored. "
                "Save the build again in Architect to get a matching pair.")
            return None
    # the transforms must use the directions Atlas expects (side, up, forward): check on objects standing level
    off = []
    for r, (_t, pos, ori, sc) in zip(rows, objects):
        if len(ori) == 3 and abs(float(ori[1])) < 0.01 and abs(float(ori[2])) < 0.01 and abs(float(sc or 1.0) - 1.0) < 1e-4:
            want = matrix(pos, ori, 1.0)
            off.append(max(abs(float(r["x"][i]) - want[i]) for i in range(9)))
            if len(off) >= 400:
                break
    if off and float(np.median(off)) > 0.02:
        log(f"Note: the transforms in {name} are not laid out the way Atlas expects, so positions and rotations are "
            "taken from the .dze as before. (Its land readings are still used.)")
        for r in rows:
            r["_plain"] = True
    return rows


def counter_slope(mat, ground, reach=2.5, slope=None):
    """The same placement, turned back by the slope of the land under it.

    Models whose own "placement" setting says slope (pavement, kerbs, many walls and fences) are leaned to the
    land under them when they are part of a map - that is how fences follow hills. An editor does not do that,
    so a level street laid over sloping ground looks smooth in the editor and comes out as a row of small ramps
    in the built map. Turning each piece the opposite way first cancels the lean, so the piece ends up exactly as
    the editor file has it. Returns (matrix, slope in degrees)."""
    x, z = float(mat[9]), float(mat[11])
    if slope:                       # the slope of the one land triangle the piece's centre is over, as the game takes it
        gx, gz = slope(x, z)
    else:
        gx = (ground(x + reach, z) - ground(x - reach, z)) / (2 * reach)
        gz = (ground(x, z + reach) - ground(x, z - reach)) / (2 * reach)
    n = np.array([-gx, 1.0, -gz]); n /= np.linalg.norm(n)
    deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n[1])))))
    if deg < 0.15 or deg > 30.0:        # level, or a cliff face where leaning makes no sense: leave as saved
        return mat, 0.0
    axis = np.cross([0.0, 1.0, 0.0], n); sn = float(np.linalg.norm(axis)); axis /= sn
    ang = -math.asin(min(1.0, sn))                      # the opposite turn
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    Q = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
    v = np.asarray(mat[:9], dtype=np.float64).reshape(3, 3)
    out = (Q @ v.T).T
    return tuple(float(a) for a in out.reshape(9)) + tuple(float(a) for a in mat[9:12]), deg


def _arc_head(path):
    import json
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = json.loads(f.readline() or "{}")
        return head if isinstance(head, dict) else {}
    except (OSError, ValueError):
        return {}


def _rot(m12):
    """A placement's three direction vectors as the columns of a 3x3 matrix."""
    return np.asarray(m12[:9], dtype=np.float64).reshape(3, 3).T


def learn_lean(path, n_objects, arc, log, arc_head=None):
    """What the game really did to each built-in object, measured in the game itself.

    Architect 2.5 saves, for every object standing over sloping land, the transform of its twin that is already part
    of the map ("b"). Atlas kept what it wrote into the map for that object (<name>.built.npy). The difference between
    the two is exactly the lean (and the small change of height) the game gave that piece at that spot, whatever rule
    it uses. It is kept in <name>.lean.npz and undone on every later build. Returns {object number: (lean 3x3, dy)}."""
    built_p, lean_p = path[:-4] + ".built.npy", path[:-4] + ".lean.npz"
    lean = {}
    try:
        z = np.load(lean_p)
        if int(z["n"]) == n_objects:
            lean = {int(i): (L.reshape(3, 3), float(d)) for i, L, d in zip(z["idx"], z["lean"], z["dy"])}
    except (OSError, ValueError, KeyError):
        pass
    # a measurement counts only when it was taken on the very build Atlas remembers writing (the build's own number,
    # which Architect reads from inside the game), and only once
    measured_on = int((arc_head or {}).get("build") or 0)
    try:
        with open(path[:-4] + ".built.txt") as f:
            built_no, used_no = (int(v) for v in (f.read().split() + ["0", "0"])[:2])
    except (OSError, ValueError):
        built_no, used_no = 0, 0
    if not arc or not measured_on or measured_on != built_no or measured_on == used_no:
        if arc and measured_on and built_no and measured_on not in (built_no, used_no) and any(r.get("b") for r in arc):
            log(f"Note: the measurements in {os.path.basename(path)[:-4]}.arc were taken on an older build of this map, so "
                "they are not used. To measure this build: start it, open the edit in Architect and press Save.")
        return lean
    try:
        prev = np.load(built_p)
    except (OSError, ValueError):
        return lean
    if prev.shape != (n_objects, 12):
        return lean
    try:
        with open(path[:-4] + ".built.txt", "w") as f:
            f.write(f"{built_no} {measured_on}")
    except OSError:
        pass
    got, odd, tilt, rise = 0, 0, [], []
    for i, r in enumerate(arc):
        b = r.get("b") or []
        if len(b) != 12 or not np.isfinite(prev[i]).all():
            continue
        s = prev[i].astype(np.float64)
        if abs(b[9] - s[9]) > 0.5 or abs(b[11] - s[11]) > 0.5 or abs(b[10] - s[10]) > 1.5:
            continue                   # not the same object
        try:
            L = _rot(b) @ np.linalg.inv(_rot(s))
        except np.linalg.LinAlgError:
            continue
        # What the game does turns out to be a slant, not a turn: the piece keeps its footprint and its uprights
        # stay upright, but it is slanted up or down along the land (how fences follow a hill), and its height is
        # set again from the land under it. L holds the slant, dy the change of height.
        dev = float(np.abs(L - np.eye(3)).max())
        dy = float(b[10] - s[10])
        if dev > 1.2 or abs(float(np.linalg.det(L)) - 1.0) > 0.05:
            continue
        got += 1
        if dev < 0.0005:
            lean.pop(i, None)          # the game left this one as written (a height difference alone means the
            continue                   # wrong copy was matched, e.g. the same piece stacked twice: not used)
        if abs(dy) > 1.0:
            odd += 1
            lean.pop(i, None)
            continue
        lean[i] = (L, dy)
        want = r["x"]
        tilt.append(dev)
        rise.append(abs(float(b[10] - want[10])))
    if got:
        idx = sorted(lean)
        try:
            np.savez(lean_p, n=n_objects, idx=np.asarray(idx, np.int64),
                     lean=np.asarray([lean[i][0].reshape(9) for i in idx], np.float64).reshape(len(idx), 9),
                     dy=np.asarray([lean[i][1] for i in idx], np.float64))
        except OSError:
            pass
        log(f"Edits: {os.path.basename(path)[:-4]}: {got:,} built-in objects over sloping land were measured in the game. "
            f"The game slants {len(lean):,} of them along the land and resets their height; that is now undone piece by piece, "
            "so they come out as they stand in the editor."
            + (f" {odd:,} gave readings that make no sense and are built in as saved." if odd else ""))
    return lean


def _calibrate(ready, ground, slope, log, name):
    """Check Atlas's reading of the land's slope against the game's own, object by object, and use whichever way
    of reading it matches the game best. Also says where the land is no longer what the build was made on."""
    if not ground:
        return slope
    ways = {"average": None}
    if slope:
        ways["triangle"] = slope
        ways["other triangle"] = lambda x, z: slope(x, z, True)
    err = {k: [] for k in ways}
    moved = []
    for _model, pos, _ori, _sc, _id, _exact, a in ready:
        if not a or len(a.get("n") or []) != 3 or a.get("g") is None:
            continue
        x, z = float(a["x"][9]), float(a["x"][11])
        diff = float(ground(x, z)) - float(a["g"])
        if abs(diff) > 0.3:
            moved.append((abs(diff), diff, x, z))
            continue
        if abs(diff) > 0.03:
            continue
        n = np.asarray(a["n"], dtype=np.float64)
        if n[1] <= 0.2 or n[1] > 0.99996:            # level land tells nothing about how the slope is read
            continue
        n /= np.linalg.norm(n)
        for k, fn in ways.items():
            if fn:
                gx, gz = fn(x, z)
            else:
                gx = (ground(x + 2.5, z) - ground(x - 2.5, z)) / 5.0
                gz = (ground(x, z + 2.5) - ground(x, z - 2.5)) / 5.0
            m = np.array([-gx, 1.0, -gz]); m /= np.linalg.norm(m)
            err[k].append(math.degrees(math.acos(max(-1.0, min(1.0, float(m @ n))))))
    if moved:
        moved.sort(reverse=True)
        log(f"Edits: at {len(moved):,} objects in {name} the land is now more than 30 cm higher or lower than when the build "
            f"was saved (most: {moved[0][1]:+.1f} m at position {moved[0][2]:.0f} / {moved[0][3]:.0f}). Objects are kept at their "
            "saved height; look at those spots in the 3D Studio.")
    best = slope
    if err["average"]:
        score = {k: float(np.median(v)) for k, v in err.items() if v}
        pick = min(score, key=score.get)
        best = None if pick == "average" else ways[pick]
        log(f"Edits: the land's slope was checked against the game's own reading at {len(err['average']):,} objects. "
            + ", ".join(f"{k}: off by {v:.2f} degrees" for k, v in sorted(score.items(), key=lambda kv: kv[1]))
            + f". Using '{pick}'.")
    return best


def fit_land(h, size_m, pavement, log=lambda m: None, most=1.5, sea=0.3):
    """Lower the land, in place, wherever it covers level pavement baked from an editor file. Builders lay streets
    on the land as it was when they built; if the land has since risen under a street, or the street runs past the
    edge of its flat lot, the land pokes through the pavement and hides parts of it. The pavement is the hours of
    work, so the land gives way: each land point under or beside a covered piece is set just below the piece's top.
    Never by more than `most` metres (a piece deeper than that is left alone and counted), and never down into
    the sea. Returns (land points lowered, pieces uncovered, pieces left too deep)."""
    n = h.shape[0]
    c = size_m / n
    want = np.full(h.shape, np.inf, np.float32)
    hit = deep = 0
    where = []
    for x, z, tp, half in pavement:
        reach = half + c
        c0, c1 = int(max(0, np.floor((x - reach) / c))), int(min(n - 1, np.ceil((x + reach) / c)))
        r0, r1 = int(max(0, np.floor((n - 1) - (z + reach) / c))), int(min(n - 1, np.ceil((n - 1) - (z - reach) / c)))
        if c1 < c0 or r1 < r0 or tp - 0.03 < sea:
            continue
        over = h[r0:r1 + 1, c0:c1 + 1] - tp
        if float(over.max()) <= -0.01:
            continue                                   # the land is already under this piece everywhere
        if float(over.max()) > most:
            where.append((x, z))
            deep += 1                                  # buried on purpose, or far out of place: not for Atlas to dig out
            continue
        hit += 1
        blk = want[r0:r1 + 1, c0:c1 + 1]
        np.minimum(blk, tp - 0.03, out=blk)
    low = want < h
    moved = int(low.sum())
    if moved:
        drop = float((h[low] - want[low]).max())
        h[low] = want[low]
        log(f"Edits: the land was lowered at {moved:,} points (by up to {drop:.2f} m) so it no longer covers {hit:,} "
            "pieces of baked pavement.")
    if deep:
        log(f"Edits: {deep:,} pieces of pavement lie more than {most} m under the land and were left as they are. "
            "Look at them in the 3D Studio and raise or remove them there. The first few are at position "
            + ", ".join(f"{x:.0f} / {z:.0f}" for x, z in where[:5]) + ".")
    return moved, hit, deep


def overrides_file(cls):
    return os.path.join(EDITS_DIR, cls, "studio_changes.json")


def overrides(cls):
    """Small fixes made in the 3D Studio to objects that came from editor files: {"file.dze#index": change}, where a
    change is {"del": 1} or {"pos": [x, y, z], "yaw": degrees}. The editor files themselves are never altered."""
    import json
    try:
        with open(overrides_file(cls), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_overrides(cls, changes):
    import json
    keep = {}
    for k, c in (changes or {}).items():
        if not isinstance(c, dict) or "#" not in str(k):
            continue
        if c.get("del"):
            keep[str(k)] = dict({"del": 1})
        elif isinstance(c.get("pos"), list) and len(c["pos"]) == 3:
            keep[str(k)] = dict(pos=[round(float(v), 3) for v in c["pos"]], yaw=round(float(c.get("yaw") or 0.0), 3))
    os.makedirs(os.path.dirname(overrides_file(cls)), exist_ok=True)
    with open(overrides_file(cls), "w", encoding="utf-8") as f:
        json.dump(keep, f)
    return len(keep)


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


def load(cls, library, log=lambda m: None, game=None, ground=None, work_drive=None, follow=True, counter=False, slope=None,
         record=False):
    """Everything from the edit files of this map: objects for the map file, discs the forest must keep out of,
    trees the editor removed, and the leftovers for the server."""
    out = dict(objects=[], clear=[], deleted=[], server=[], files=0, ids=[], yaws=[], pavement=[], studio_clear=[])
    changes = overrides(cls)
    changed = removed = 0
    models = list((library or {}).get("models") or [])
    # DownBad's own packs (DB_Tropical houses...) travel inside the map, not in the game's library: their
    # pack.json has the sizes, so the forest keeps clear of a whole house, not a 5 m guess
    try:
        from . import packs as _packs
        have = {str(m.get("p", "")).lower() for m in models}
        for _top in _packs.tops():
            for m in _packs.models(_top):
                if str(m.get("p", "")).lower() not in have:
                    models.append(m)
    except Exception as e:      # sizes are a help, never a reason to fail a build
        log(f"Note: pack sizes could not be read ({e}).")
    by_stem, size, tall, top, reach, box = {}, {}, {}, {}, {}, {}
    for m in models:
        p = str(m.get("p", "")).lower()
        by_stem.setdefault(p.split("\\")[-1][:-4], p)
        try:
            size[p] = max(m["max"][0] - m["min"][0], m["max"][2] - m["min"][2])
            box[p] = ((float(m["min"][0]), float(m["min"][2])), (float(m["max"][0]), float(m["max"][2])))
            reach[p] = float(np.hypot(max(abs(m["min"][0]), abs(m["max"][0])), max(abs(m["min"][2]), abs(m["max"][2]))))
            tall[p] = m["max"][1] - m["min"][1]
            top[p] = m["max"][1]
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
        arc = read_arc(path[:-4] + ".arc", data["objects"], log)
        baked = 0
        left = {}
        # pieces that follow the slope: how far above the land each model's own origin sits, measured on the
        # pieces that already lie on level ground in this file
        lift, laid, kept, ready = {}, 0, 0, []
        countered, steepest, named = 0, 0.0, 0
        base = os.path.basename(path)
        for n_obj, (t, pos, ori, sc) in enumerate(data["objects"]):
            if len(pos) != 3 or len(ori) != 3:
                continue
            ch = changes.get(f"{base}#{n_obj}")
            exact = False
            if ch:
                if ch.get("del"):
                    removed += 1
                    continue
                pos, ori, exact = list(ch["pos"]), [float(ch.get("yaw") or 0.0), ori[1], ori[2]], True
                changed += 1
            low = t.lower()
            model = None
            a = arc[n_obj] if arc and not ch else None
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
            if model is None and a:
                # the game itself told Architect which model this object is drawn with
                m = str(a.get("m") or "").lower().replace("/", "\\").lstrip("\\")
                if m.endswith(".p3d") and "\\" in m:
                    model = m
                elif m[:-4] in by_stem or m in by_stem:
                    model = by_stem.get(m[:-4]) or by_stem.get(m)
                named += model is not None
            if model is None:
                left[t] = left.get(t, 0) + 1
                out["server"].append(dict(name=t, pos=[round(float(v), 3) for v in pos],
                                          ypr=[round(float(v), 3) for v in ori], scale=round(float(sc or 1.0), 3),
                                          enableCEPersistency=0))
                continue
            ready.append((model, pos, ori, sc, f"{base}#{n_obj}", exact, a))
            baked += 1
            if not any(k in model for k in NO_CLEAR):
                out["clear"].extend(clear_discs(model, pos, ori[0], sc, size, reach, box))
        if ground and follow:
            seen = {}
            for model, pos, ori, sc, _id, exact, _a in ready:
                # only flat pieces (pavement, panels): a wall or a building is never leaned over
                if tall.get(model, 0.0 if any(k in model for k in HUGS_GROUND) else 9.0) <= FLAT_PIECE and follows_slope(model, work_drive):
                    seen.setdefault(model, [])
                    if not exact:
                        seen[model].append(float(pos[1]) - float(ground(float(pos[0]), float(pos[2]))))
            lift = {m: float(np.median([d for d in v if abs(d) < 0.6] or [0.0])) for m, v in seen.items()}
        use_slope = _calibrate(ready, ground, slope, log, base) if arc else slope
        lean = learn_lean(path, len(data["objects"]), arc, log, _arc_head(path[:-4] + ".arc")) if record else {}
        wrote = np.full((len(data["objects"]), 12), np.nan, np.float32) if record else None
        measured = 0
        for model, pos, ori, sc, oid, exact, a in ready:
            saved = tuple(float(v) for v in a["x"]) if a and not a.get("_plain") else None     # the game's own transform, when Architect saved it
            num = int(oid.rsplit("#", 1)[1])
            if num in lean and not exact:
                # measured in the game: undo exactly the lean and the change of height this piece gets at this spot
                L, dy = lean[num]
                base_m = saved or matrix(pos, ori, sc)
                R = np.linalg.inv(L) @ _rot(base_m)
                m12 = tuple(float(v) for v in R.T.reshape(9)) + (base_m[9], base_m[10] - dy, base_m[11])
                out["objects"].append((m12, model))
                wrote[num] = m12
                measured += 1
                out["ids"].append(oid)
                out["yaws"].append(float(ori[0]))
                continue
            above = float(pos[1]) - float(ground(float(pos[0]), float(pos[2]))) if model in lift else 0.0
            level = abs(float(ori[1])) < 0.5 and abs(float(ori[2])) < 0.5
            # Laid along the slope only when the builder left it lying level on the land. A piece set on a platform,
            # a pier or a raised floor, or one the builder tilted by hand, is baked exactly as saved.
            if model in lift and level and abs(above - lift[model]) <= ON_LAND:
                out["objects"].append((on_slope(pos, ori[0], sc, ground, above if exact else lift[model]), model))
                laid += 1
            elif counter and ground and follows_slope(model, work_drive):
                m12, deg = counter_slope(saved or matrix(pos, ori, sc), ground, slope=use_slope)
                out["objects"].append((m12, model))
                countered += deg >= 0.15
                steepest = max(steepest, deg)
                out["ids"].append(oid)
                out["yaws"].append(float(ori[0]))
                continue
            else:
                kept += model in lift
                out["objects"].append((saved or matrix(pos, ori, sc), model))
                if level and model in top and tall.get(model, 9.0) <= FLAT_PIECE and any(k in model for k in PAVEMENT):
                    # level pavement, kept exactly as saved: the land must not cover it (see fit_land)
                    out["pavement"].append((float(pos[0]), float(pos[2]), float(pos[1]) + top[model] * (sc or 1.0),
                                            0.5 * size.get(model, 5.0) * (sc or 1.0)))
            out["ids"].append(oid)
            out["yaws"].append(float(ori[0]))
        if record:
            start = len(out["objects"]) - sum(1 for r_ in ready if True)
            for (m12, _mdl), oid_ in zip(out["objects"][start:], out["ids"][start:]):
                wrote[int(oid_.rsplit("#", 1)[1])] = m12
            try:
                np.save(path[:-4] + ".built.npy", wrote)       # what went into the map, to compare with the game later
                used = 0
                try:
                    with open(path[:-4] + ".built.txt") as f:
                        used = int((f.read().split() + ["0", "0"])[1])
                except (OSError, ValueError):
                    pass
                with open(path[:-4] + ".built.txt", "w") as f:
                    f.write(f"{int(record)} {used}")
            except OSError:
                pass
            if measured:
                log(f"Edits: {measured:,} pieces are built in using their measurement from the game.")
        for t, pos in data["deleted"]:
            if len(pos) == 3:
                out["deleted"].append((float(pos[0]), float(pos[2])))
        if laid:
            log(f"Edits: {laid:,} pieces of pavement lying on the land ({len(lift)} kinds) are laid along its slope, "
                "the way the editor shows them.")
        if kept:
            log(f"Edits: {kept:,} pieces of pavement sit on platforms, piers or raised floors, or were tilted by hand. "
                "Those are built in exactly as saved.")
        if arc:
            log(f"Edits: {os.path.basename(path)[:-4]}.arc found. Every object is built in with the game's own position and "
                "rotation from Architect." + (f" {named:,} objects Atlas could not name were matched through it." if named else ""))
        if countered:
            log(f"Edits: {countered:,} pieces that the game leans to the land (pavement, kerbs, some walls) lie over "
                f"sloping ground (up to {steepest:.1f} degrees). They are turned back by that slope so they come out as "
                "the editor file has them.")
        log(f"Edits: {baked:,} objects from {os.path.basename(path)} are built into the map"
            + (f", {len(data['deleted'])} trees it removed are left out" if data["deleted"] else "") + ".")
    if changed or removed:
        log(f"Studio: {changed:,} editor objects moved and {removed:,} removed by hand are applied.")
    out["edit_count"] = len(out["objects"])      # objects after this point are the Studio's own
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
            discs = clear_discs(model, pos, float(i.get("yaw") or 0.0), sc, size, reach, box)
            out["clear"].extend(discs)
            if not is_plant(model):
                out["studio_clear"].extend(discs)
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
