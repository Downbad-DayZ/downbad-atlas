"""Learns whole locations from finished maps. Reads a packed world file (.wrp, "OPRW"), pulls out every
placed object, groups the objects into settlements and sites, and saves each one as a reusable location:
every building, road piece, fence and prop with its exact position and rotation relative to the centre.

The packed format is not documented for DayZ, so this does not rely on its section layout. It finds the list
of model names and the table of placed objects by what they look like: a run of ".p3d" names, and a long
run of fixed-size records that each hold a valid rotation matrix and a position inside the map."""
import json
import math
import os
import re
import struct
import numpy as np
from . import assets


def _models(buf):
    """Longest back-to-back run of zero-terminated .p3d paths: the world's model list."""
    best, run, last_end = [], [], -1
    for m in re.finditer(rb"([\x20-\x7e]{3,200}?\.p3d)\x00", buf):
        if m.start() == last_end:
            run.append(m.group(1))
        else:
            if len(run) > len(best):
                best = run
            run = [m.group(1)]
        last_end = m.end()
    if len(run) > len(best):
        best = run
    return [b.decode("latin-1").lower().replace("/", "\\").lstrip("\\") for b in best]


def _valid_at(f):
    """For a float32 array, True at index i when f[i:i+12] looks like aside, up, dir, position of a placed object."""
    n = len(f) - 11
    if n <= 0:
        return np.zeros(0, bool)
    c = [f[k:k + n] for k in range(12)]
    with np.errstate(all="ignore"):
        la = c[0] * c[0] + c[1] * c[1] + c[2] * c[2]
        lu = c[3] * c[3] + c[4] * c[4] + c[5] * c[5]
        ld = c[6] * c[6] + c[7] * c[7] + c[8] * c[8]
        dot = np.abs(c[0] * c[6] + c[1] * c[7] + c[2] * c[8])
        ok = (la > 0.04) & (la < 30) & (np.abs(la - ld) < 0.08 * la) & (np.abs(la - lu) < 0.08 * la) & (dot < 0.05 * la)
        ok &= (c[4] > 0) & (c[4] * c[4] > 0.4 * lu)
        ok &= (c[9] > -50) & (c[9] < 41000) & (c[11] > -50) & (c[11] < 41000) & (c[10] > -300) & (c[10] < 3500)
    return np.nan_to_num(ok, nan=False).astype(bool)


PLACES_FORMAT = 5     # 5: model numbers read from the right place (see read_world)

_LAND = {}      # world file -> (heights, metres per cell), filled by read_world


def read_heights(buf):
    """The land of a packed world file: (heights with row 0 at the SOUTH edge, metres per cell), or None when
    this file's layout is not one Atlas can follow. Checked on a map Atlas built: the heights read back match the
    running game's own ground to under a centimetre at 52,000 points."""
    try:
        from .odol import lzo_decompress
        # the land's sizes sit a few bytes into the file, at a spot that moves between versions: find them by fit
        p = None
        for q in range(8, 33):
            lx, ly, mx, my = struct.unpack_from("<4I", buf, q)
            layer_cell, = struct.unpack_from("<f", buf, q + 16)
            if 64 <= mx <= 8192 and mx == my and lx == ly and 0 < lx <= mx and mx % lx == 0 and 1.0 <= layer_cell <= 400.0:
                p = q + 20
                break
        if p is None:
            return None

        def node(q, depth=0):
            mask, = struct.unpack_from("<H", buf, q)
            q += 2
            for b_ in range(16):
                q = node(q, depth + 1) if mask & (1 << b_) else q + 4
            return q

        def quad(q):
            return node(q + 1) if buf[q] else q + 5
        p = quad(quad(p))
        peaks, = struct.unpack_from("<I", buf, p)
        if peaks > 5_000_000:
            return None
        p = quad(p + 4 + 12 * peaks)
        want = mx * my * 4
        tries = []
        size, = struct.unpack_from("<I", buf, p)
        if 0 < size <= mx * my * 16:                     # newer files: a sized block first, then the heights
            try:
                _, q = lzo_decompress(buf, p + 4, size)
                tries.append(q)
            except Exception:
                pass
        q = p                                             # older files: one or more blocks of one byte per
        for _ in range(3):                                # cell come first, then the heights
            try:
                _, q = lzo_decompress(buf, q, mx * my)
                tries.append(q)
            except Exception:
                break
        tries.append(p)
        for q in tries:
            try:
                raw, _ = lzo_decompress(buf, q, want)
            except Exception:
                continue
            h = np.frombuffer(raw, "<f4").reshape(my, mx)
            if np.isfinite(h).all() and -2000 < float(h.min()) and float(h.max()) < 9000 and float(h.max()) - float(h.min()) > 1:
                return h, float(lx * layer_cell) / mx
        return None
    except Exception:
        return None


def ground_at(heights, cell, x, z):
    """The land's height at points (x, z), read the way the game draws it (each square split into two triangles)."""
    n = heights.shape[0]
    u = np.clip(np.asarray(x, np.float64) / cell, 0, n - 1.001)
    v = np.clip(np.asarray(z, np.float64) / cell, 0, n - 1.001)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b_ = u - i, v - j
    h00, h10, h01, h11 = heights[j, i], heights[j, i + 1], heights[j + 1, i], heights[j + 1, i + 1]
    lower = h00 + (h10 - h00) * a + (h01 - h00) * b_
    upper = h11 + (h01 - h11) * (1 - a) + (h10 - h11) * (1 - b_)
    return np.where(a + b_ <= 1.0, lower, upper)


def read_world(path, log=print, progress=lambda f: None):
    """Returns (model paths, object array with columns model index, x, y, z, yaw degrees, scale) or raises RuntimeError."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        buf = fh.read()
    if buf[:4] not in (b"OPRW", b"8WVR"):
        raise RuntimeError("This is not a DayZ world file.")
    if buf[:4] == b"8WVR":
        raise RuntimeError("This is an editable (unpacked) world file; Atlas only learns from packed game worlds.")
    models = _models(buf)
    if len(models) < 20:
        raise RuntimeError("Could not find the model list in this world file.")
    log(f"{os.path.basename(path)}: {size // (1024 * 1024)} MB, {len(models):,} different models")
    hits = []
    step = 16 * 1024 * 1024
    for al in range(4):
        for start in range(al, size - 64, step):
            end = min(size, start + step + 64)
            usable = (end - start) // 4 * 4
            f = np.frombuffer(buf, dtype="<f4", count=usable // 4, offset=start)
            ok = _valid_at(f)
            idx = np.nonzero(ok)[0]
            if len(idx):
                hits.append(start + idx.astype(np.int64) * 4)
            progress(0.6 * (al + (start - al) / max(size, 1)) / 4)
    if not hits:
        raise RuntimeError("No placed objects were found in this world file.")
    pos = np.unique(np.concatenate(hits))
    d = np.diff(pos)
    vals, counts = np.unique(d[(d >= 52) & (d <= 96)], return_counts=True)
    if len(vals) == 0:
        raise RuntimeError("Could not work out the object record size.")
    stride = int(vals[np.argmax(counts)])
    chained = np.zeros(len(pos), bool)
    same = d == stride
    chained[:-1] |= same
    chained[1:] |= same
    pos = pos[chained]
    best = None
    for off in (-4, -8, 48, 52, 56):  # where the model number sits relative to the matrix
        p = pos + off
        p = p[(p >= 0) & (p + 4 <= size)]
        ids = np.frombuffer(buf, dtype=np.uint8).reshape(-1)[(p[:, None] + np.arange(4)[None, :]).ravel()].reshape(-1, 4)
        ids = ids.view("<i4").ravel()
        share = float(((ids >= 0) & (ids < len(models))).mean())
        spread = len(np.unique(ids[(ids >= 0) & (ids < len(models))][:200000]))
        score = share + min(spread / max(len(models), 1), 1.0)
        if best is None or score > best[0]:
            best = (score, off, share)
    _, off, share = best
    # The model number sits just before the matrix (-4). Four bytes after the end of the matrix (+56) holds the
    # NEXT object's model number, which reads just as cleanly and used to be picked instead: every object then got
    # the model of the one stored after it (a house turned into a ruin, a straight road into a bend). The places
    # learned that way were wrong for 30 to 50 percent of their pieces. The offset nearest the matrix wins.
    for pref in (-4, -8, 48, 52):
        p = pos + pref
        p = p[(p >= 0) & (p + 4 <= size)]
        ids = np.frombuffer(buf, dtype=np.uint8).reshape(-1)[(p[:, None] + np.arange(4)[None, :]).ravel()].reshape(-1, 4)
        ids = ids.view("<i4").ravel()
        if len(ids) and float(((ids >= 0) & (ids < len(models))).mean()) >= 0.95:
            off, share = pref, float(((ids >= 0) & (ids < len(models))).mean())
            break
    if share < 0.9:
        raise RuntimeError(f"Object records were found but their model numbers could not be read (best match {share:.0%}).")
    raw = np.frombuffer(buf, dtype=np.uint8)
    mats = raw[(pos[:, None] + np.arange(48)[None, :]).ravel()].reshape(-1, 48).view("<f4")
    ids = raw[((pos + off)[:, None] + np.arange(4)[None, :]).ravel()].reshape(-1, 4).view("<i4").ravel()
    good = (ids >= 0) & (ids < len(models))
    mats, ids = mats[good], ids[good]
    yaw = np.degrees(np.arctan2(mats[:, 6], mats[:, 8]))
    scale = np.sqrt(mats[:, 0] ** 2 + mats[:, 1] ** 2 + mats[:, 2] ** 2)
    # how each object leans: pitch (nose up) and roll, the same way the editor counts them
    sc_ = np.maximum(scale, 1e-6)
    fwd = mats[:, 6:9] / np.maximum(np.linalg.norm(mats[:, 6:9], axis=1), 1e-6)[:, None]
    side = mats[:, 0:3] / sc_[:, None]
    pitch = np.degrees(np.arcsin(np.clip(fwd[:, 1], -1, 1)))
    yr = np.arctan2(fwd[:, 0], fwd[:, 2])
    side0 = np.stack([np.cos(yr), np.zeros_like(yr), -np.sin(yr)], axis=1)
    up0 = np.cross(fwd, side0)
    roll = np.degrees(np.arctan2(-(side * up0).sum(1), (side * side0).sum(1)))
    objs = np.stack([ids.astype(np.float64), mats[:, 9], mats[:, 10], mats[:, 11], yaw, scale, pitch, roll], axis=1)
    log(f"Read {len(objs):,} placed objects (record size {stride} bytes).")
    land = read_heights(buf)
    if land is not None:
        _LAND[os.path.abspath(path)] = land
        log(f"Read the land itself: {land[0].shape[0]} x {land[0].shape[1]} heights, one every {land[1]:.2f} m. Every object is "
            "kept at its true height above that land.")
    else:
        _LAND.pop(os.path.abspath(path), None)
        log("The land could not be read from this file, so each place's ground is worked out from the objects on it "
            "(less exact).")
        log("  (For the Atlas maker, the start of this file: " + bytes(buf[:64]).hex() + ")")
    progress(0.7)
    return models, objs


NATURAL = re.compile(r"\\(plants|plants_bliss|plants_sakhal|rocks|rocks_bliss|rocks_sakhal)\\|\\t_|\\b_|clutter")


def find_places(models, objs, library, map_name, log=print, land=None):
    """Groups the objects into places. Each place keeps its buildings, roads, fences and props, its own
    trees and rocks, the shape of the ground it stands on, and the points where its roads leave it."""
    size = {m["p"]: (m["max"][0] - m["min"][0], m["max"][2] - m["min"][2]) for m in library.get("models", []) if "min" in m}
    cy_of = {m["p"]: (m["max"][1] + m["min"][1]) / 2 for m in library.get("models", []) if "min" in m}
    cat = {m["p"]: m.get("cat", "other") for m in library.get("models", [])}
    mi_all = objs[:, 0].astype(int)
    is_nat = np.array([bool(NATURAL.search("\\" + p)) for p in models])
    def role(p):
        """What a model counts as when deciding what kind of place this is. Only real buildings count."""
        if p not in size or max(size[p]) < 6:
            return ""
        if re.search(r"\\residential\\(houses|houseblocks|tenements|stores|offices|police|medical|schools|firedep)\\|\\specific\\(churches|hotel)\\", p):
            return "home"
        if re.search(r"\\military\\(houses|tents|airfield|tisy)\\|\\military\\improvised\\mil_tent|barrack|guardhouse", p):
            return "mil"
        if re.search(r"\\industrial\\(houses|sheds|garages|cementworks|coalplant|mines|sawmills|smokestacks|tanks|construction|quarry)\\", p):
            return "ind"
        if re.search(r"\\industrial\\farms\\", p):
            return "farm"
        if re.search(r"\\industrial\\harbour\\", p) or "\\castles\\" in p:
            return "other"
        return ""
    roles = [role(p) for p in models]
    big = np.array([r != "" for r in roles])
    cy = np.array([cy_of.get(p, np.nan) for p in models])
    if land is not None:
        ground_all = ground_at(land[0], land[1], objs[:, 1], objs[:, 3])      # the map's own land under every object
    else:
        ground_all = objs[:, 2] - cy[mi_all] * objs[:, 5]  # the ground height under every object whose model we know
    nat_mask = is_nat[mi_all]
    O, mi, G = objs[~nat_mask], mi_all[~nat_mask], ground_all[~nat_mask]
    NO, nmi, NG = objs[nat_mask], mi_all[nat_mask], ground_all[nat_mask]
    B = np.nonzero(big[mi])[0]
    if len(B) < 6:
        return []
    Q = O[B][:, [1, 3]]
    link = 90.0
    cell = {}
    for a_, (x, z) in enumerate(Q):
        cell.setdefault((int(x // link), int(z // link)), []).append(a_)
    lab = -np.ones(len(B), int)
    k = 0
    for a_ in range(len(B)):
        if lab[a_] >= 0:
            continue
        lab[a_] = k
        st = [a_]
        while st:
            b_ = st.pop()
            cx, cz = int(Q[b_, 0] // link), int(Q[b_, 1] // link)
            for ex in (-1, 0, 1):
                for ez in (-1, 0, 1):
                    for o in cell.get((cx + ex, cz + ez), ()):
                        if lab[o] < 0 and math.hypot(Q[o, 0] - Q[b_, 0], Q[o, 1] - Q[b_, 1]) < link:
                            lab[o] = k
                            st.append(o)
        k += 1

    def gridded(A):
        gx, gz = (A[:, 1] // 200).astype(np.int64), (A[:, 3] // 200).astype(np.int64)
        order = np.lexsort((gz, gx))
        keys = gx[order] * 100000 + gz[order]
        uniq, start = np.unique(keys, return_index=True)
        return order, {int(u): (int(s0), int(e0)) for u, s0, e0 in zip(uniq, start, list(start[1:]) + [len(order)])}

    def within(A, order, table, cen, rad):
        got = []
        for gx in range(int((cen[0] - rad) // 200), int((cen[0] + rad) // 200) + 1):
            for gz in range(int((cen[1] - rad) // 200), int((cen[1] + rad) // 200) + 1):
                se = table.get(gx * 100000 + gz)
                if se:
                    got.append(order[se[0]:se[1]])
        if not got:
            return np.zeros(0, dtype=int)
        idx = np.concatenate(got)
        return idx[np.hypot(A[idx, 1] - cen[0], A[idx, 3] - cen[1]) <= rad]
    o_order, o_tab = gridded(O)
    n_order, n_tab = gridded(NO) if len(NO) else (np.zeros(0, int), {})
    out = []
    for c in range(k):
        mem = np.nonzero(lab == c)[0]
        if len(mem) < 5:
            continue
        cen = Q[mem].mean(0)
        rad = float(np.percentile(np.hypot(*(Q[mem] - cen).T), 92)) + 35.0
        if rad > 700:
            continue
        near = within(O, o_order, o_tab, cen, rad)
        if len(near) < 12:
            continue
        names = [models[j] for j in mi[near]]
        rc = {}
        for j in mi[near]:
            if roles[j]:
                rc[roles[j]] = rc.get(roles[j], 0) + 1
        home, mil, ind, farm = rc.get("home", 0), rc.get("mil", 0), rc.get("ind", 0), rc.get("farm", 0)
        nb = home + mil + ind + farm
        if any("runway" in p for p in names):
            kind = "airfield"
        elif mil >= 3 and mil >= 0.4 * max(nb, 1):
            kind = "military_base" if mil >= 10 else "military_fob"
        elif home >= 5:
            kind = "city" if home >= 60 else "town" if home >= 22 else "village"   # a harbour town is still a town
        elif any("\\harbour\\" in p and ("pier" in p or "crane" in p) for p in names):
            kind = "port"
        elif ind >= 3:
            kind = "industrial"
        elif any("\\castles\\" in p for p in names):
            kind = "castle"
        elif sum(1 for p in names if "\\camps\\" in p or "tent" in p.split("\\")[-1]) >= 2:
            kind = "camp"
        else:
            continue  # a lone farm or a few sheds: not a place anyone would ask for
        nb = home if kind in ("city", "town", "village") else max(nb, 1)
        # the ground this place stands on, read back from the heights of everything placed on it
        wide = rad + 130.0
        gn = within(NO, n_order, n_tab, cen, wide) if len(NO) else np.zeros(0, dtype=int)
        go = within(O, o_order, o_tab, cen, wide)
        px = np.concatenate([O[go, 1], NO[gn, 1]]) - cen[0]
        pz = np.concatenate([O[go, 3], NO[gn, 3]]) - cen[1]
        pg = np.concatenate([G[go], NG[gn]])
        ok = np.isfinite(pg)
        px, pz, pg = px[ok], pz[ok], pg[ok]
        gb = G[B[mem]]
        gb = gb[np.isfinite(gb)]
        if len(pg) < 30 or len(gb) == 0:
            continue
        g0 = float(np.median(gb))
        step = 8.0
        half = int(math.ceil(wide / step))
        ci = np.clip(((px + wide) // step).astype(int), 0, 2 * half - 1)
        cj = np.clip(((pz + wide) // step).astype(int), 0, 2 * half - 1)
        flat = ci * (2 * half) + cj
        o2 = np.argsort(flat)
        fu, fs = np.unique(flat[o2], return_index=True)
        ground = []
        if land is not None:
            # the true land, read at the middle of every square of this place's own grid
            ii, jj = np.meshgrid(np.arange(2 * half), np.arange(2 * half), indexing="ij")
            gv = ground_at(land[0], land[1], cen[0] - wide + (ii + 0.5) * step, cen[1] - wide + (jj + 0.5) * step) - g0
            for a_i, a_j, a_v in zip(ii.ravel().tolist(), jj.ravel().tolist(), np.round(gv.ravel(), 2).tolist()):
                ground += [a_i, a_j, a_v]
        else:
            for u, s0, e0 in zip(fu, fs, list(fs[1:]) + [len(o2)]):
                ground += [int(u // (2 * half)), int(u % (2 * half)), round(float(np.median(pg[o2[s0:e0]])) - g0, 1)]
        used = sorted(set(names) | {models[j] for j in nmi[gn[np.hypot(NO[gn, 1] - cen[0], NO[gn, 3] - cen[1]) <= rad + 25]]} if len(gn) else set(names))
        ix = {p: i for i, p in enumerate(used)}
        rows = [[ix[models[mi[i]]], round(float(O[i, 1] - cen[0]), 2), round(float(O[i, 3] - cen[1]), 2), round(float(O[i, 4]), 1),
                 round(float(O[i, 5]), 3), round(float(G[i] - g0), 2) if np.isfinite(G[i]) else 0.0]
                + ([round(float(O[i, 6]), 2), round(float(O[i, 7]), 2), round(float(O[i, 2] - G[i]), 3)] if land is not None else
                   [round(float(O[i, 6]), 1), round(float(O[i, 7]), 1)] if max(abs(float(O[i, 6])), abs(float(O[i, 7]))) >= 0.5 else [])
                for i in near]
        nature = []
        if len(gn):
            inn = gn[np.hypot(NO[gn, 1] - cen[0], NO[gn, 3] - cen[1]) <= rad + 25]
            nature = [[ix[models[nmi[i]]], round(float(NO[i, 1] - cen[0]), 1), round(float(NO[i, 3] - cen[1]), 1), int(NO[i, 4]) % 360,
                       round(float(NO[i, 5]), 2)] for i in inn]
        exits, seen = [], {}
        for i in near:
            if "\\roads\\" in models[mi[i]]:
                dx, dz = float(O[i, 1] - cen[0]), float(O[i, 3] - cen[1])
                d = math.hypot(dx, dz)
                if d > 0.72 * rad:
                    key = int((math.degrees(math.atan2(dx, dz)) % 360) // 30)
                    if key not in seen or d > seen[key][0]:
                        seen[key] = (d, round(dx, 1), round(dz, 1))
        exits = [[v[1], v[2]] for v in seen.values()]
        out.append(dict(map=map_name, kind=kind, buildings=int(nb), radius=round(rad), x=round(float(cen[0])), z=round(float(cen[1])),
                        roads=int(sum(1 for p in names if "\\roads\\" in p)), models=used, objects=rows, nature=nature,
                        ground=ground, ground_step=step, ground_half=half, g0=round(g0, 1), coastal=bool(np.min(pg) < 2.5), exits=exits))
    return out


def find_worlds(work_drive):
    """Packed world files on the work drive, skipping maps Atlas made itself."""
    found = []
    for base in (os.path.join(work_drive, "DZ", "worlds"), os.path.join(work_drive, "dz", "worlds")):
        if os.path.isdir(base):
            for dp, _, files in os.walk(base):
                for fn in files:
                    if fn.lower().endswith(".wrp"):
                        found.append(os.path.join(dp, fn))
            break
    return sorted(set(found))


def harvest(paths, lib_dir, library, log=print, progress=lambda f: None):
    """Learns places from each world file and saves them to library\\real_places.json. Returns a summary dict."""
    out_path = os.path.join(lib_dir, "real_places.json")
    places = []
    if os.path.isfile(out_path):
        try:
            old = json.load(open(out_path))
            # places learned before format 5 have many wrong models: none of them are kept
            places = old["places"] if int(old.get("format") or 0) >= PLACES_FORMAT else []
        except (OSError, ValueError, KeyError, TypeError):
            places = []
    report = []
    scatter_path = os.path.join(lib_dir, "scatter.json")
    scatter_maps = {}
    try:
        old_s = json.load(open(scatter_path))
        if int(old_s.get("format") or 0) >= PLACES_FORMAT:
            scatter_maps = old_s.get("maps") or {}
    except (OSError, ValueError, TypeError):
        pass
    for n, path in enumerate(paths):
        name = os.path.splitext(os.path.basename(path))[0].lower()
        try:
            models, objs = read_world(path, log, lambda f: progress((n + f) / len(paths)))
            got = find_places(models, objs, library, name, log, land=_LAND.get(os.path.abspath(path)))
            try:
                sc, km2 = find_scatter(models, objs, library, name, got, land=_LAND.get(os.path.abspath(path)), log=log)
                scatter_maps[name] = dict(km2=km2, groups=sc)
            except Exception as e:       # the little things are a bonus: never let them stop places being learned
                log(f"{name}: the little things between places could not be learned ({e})")
        except (RuntimeError, OSError, MemoryError) as e:
            log(f"{os.path.basename(path)}: skipped ({e})")
            report.append(f"{name}: FAILED {e}")
            continue
        places = [p for p in places if p["map"] != name] + got
        kinds = {}
        for p in got:
            kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
        line = f"{name}: {len(objs):,} objects, {len(got)} places learned (" + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) + ")"
        log(line)
        report.append(line)
        top = np.bincount(objs[:, 0].astype(int), minlength=len(models))
        report.append("  most used models: " + "; ".join(f"{models[i]} x{top[i]}" for i in np.argsort(-top)[:12]))
        report.append(f"  x range {objs[:, 1].min():.0f}..{objs[:, 1].max():.0f}, z range {objs[:, 3].min():.0f}..{objs[:, 3].max():.0f}")
    os.makedirs(lib_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(format=PLACES_FORMAT, places=places), f, separators=(",", ":"))
    with open(scatter_path, "w") as f:
        json.dump(dict(format=PLACES_FORMAT, maps=scatter_maps), f, separators=(",", ":"))
    with open(os.path.join(lib_dir, "real_places_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
        for p in sorted(places, key=lambda p: (p["map"], -p["buildings"])):
            f.write(f"{p['map']:18s} {p['kind']:14s} buildings {p['buildings']:4d}  objects {len(p['objects']):6d}  road pieces {p['roads']:5d}  radius {p['radius']:4d} m  at {p['x']}, {p['z']}\n")
    return dict(places=len(places), report=report)


def read_edit(path, library):
    """Reads an editor file: a DayZ Editor .dze saved as text, or an Object Spawner .json (what Architect saves).
    Returns (model paths, object array) in the same form as read_world."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError):
        raise RuntimeError("This file is not saved as text. In DayZ Editor, save it again with binary saving turned off, or export it as an Object Spawner .json.")
    items = data.get("EditorObjects") or data.get("Objects") or data.get("objects") or []
    by_path = {m["p"]: m for m in library.get("models", []) if "min" in m}
    by_stem = {}
    for m in by_path.values():
        by_stem.setdefault(m["p"].split("\\")[-1][:-4], m)
    models, index, rows, unknown = [], {}, [], {}
    for it in items:
        name = str(it.get("Type") or it.get("name") or it.get("Name") or "").strip()
        pos = it.get("Position") or it.get("pos")
        rot = it.get("Orientation") or it.get("ypr") or [0, 0, 0]
        if not name or not pos or len(pos) < 3:
            continue
        key = name.lower().replace("/", "\\")
        m = by_path.get(key) or by_stem.get(key[5:] if key.startswith("land_") else key) or by_stem.get(key.replace("staticobj_", ""))
        if m is None:
            unknown[name] = unknown.get(name, 0) + 1
            continue
        yaw = float(rot[0])
        scale = float(it.get("Scale") or it.get("scale") or 1.0)
        # editor files give the model's own origin; the library works from the middle of its footprint
        cx, cz = (m["max"][0] + m["min"][0]) / 2, (m["max"][2] + m["min"][2]) / 2
        t = math.radians(yaw)
        x = float(pos[0]) + (math.cos(t) * cx + math.sin(t) * cz) * scale
        z = float(pos[2]) + (-math.sin(t) * cx + math.cos(t) * cz) * scale
        if m["p"] not in index:
            index[m["p"]] = len(models)
            models.append(m["p"])
        rows.append([index[m["p"]], x, float(pos[1]), z, yaw, scale])
    if not rows:
        raise RuntimeError("No objects in this file match the asset library" + (f" (for example {list(unknown)[0]})." if unknown else "."))
    return models, np.array(rows, dtype=np.float64), unknown


def import_edit(path, lib_dir, library, log=print):
    """Adds the edit in an editor file to the real places library. A file holding one build becomes one place."""
    models, objs, unknown = read_edit(path, library)
    name = "edit:" + os.path.splitext(os.path.basename(path))[0].lower()
    got = find_places(models, objs, library, name, log)
    if not got:  # a small build with few large buildings: keep it whole
        cen = np.median(objs[:, [1, 3]], axis=0)
        rad = float(np.percentile(np.hypot(objs[:, 1] - cen[0], objs[:, 3] - cen[1]), 96)) + 10.0
        mil = sum(1 for i in objs[:, 0].astype(int) if "\\military\\" in models[i] or "mil_" in models[i])
        kind = "military_fob" if mil >= 0.2 * len(objs) else "poi"
        rows = [[int(o[0]), round(float(o[1] - cen[0]), 2), round(float(o[3] - cen[1]), 2), round(float(o[4]), 1), round(float(o[5]), 3), round(float(o[2]), 2)] for o in objs]
        got = [dict(map=name, kind=kind, buildings=0, radius=round(rad), x=round(float(cen[0])), z=round(float(cen[1])),
                    roads=99, models=models, objects=rows)]
    for g in got:
        g["roads"] = max(g["roads"], 4)  # hand-made edits are always eligible, even without road pieces
    out_path = os.path.join(lib_dir, "real_places.json")
    places = []
    if os.path.isfile(out_path):
        try:
            old = json.load(open(out_path))
            # places learned before format 5 have many wrong models: none of them are kept
            places = old["places"] if int(old.get("format") or 0) >= PLACES_FORMAT else []
        except (OSError, ValueError, KeyError, TypeError):
            places = []
    places = [p for p in places if p["map"] != name] + got
    os.makedirs(lib_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dict(format=PLACES_FORMAT, places=places), f, separators=(",", ":"))
    log(f"{os.path.basename(path)}: {len(objs):,} objects read, saved as " + ", ".join(f"{g['kind']} ({len(g['objects'])} objects)" for g in got))
    if unknown:
        top = sorted(unknown.items(), key=lambda kv: -kv[1])[:8]
        log(f"  {sum(unknown.values())} objects were left out because their models are not in the asset library: " + ", ".join(f"{k} x{v}" for k, v in top))
    return dict(places=len(places))


# ---------------------------------------------------------------- the little things between places

_SCATTER_SKIP = re.compile(r"\\roads\\|\\rail|\\power\\|\\lamps?\\|streetlamp|\\signs?\\|terrain_occluder|spawnpoint|"
                           r"forestpatch|activsurface|\\proxy\\|\\water\\|\\decals?\\", re.I)
_TREE = re.compile(r"\\(plants|plants_bliss|plants_sakhal)\\(tree|t_)|\\t_", re.I)


def find_scatter(models, objs, library, map_name, places, land=None, cap=1500, log=print):
    """The small things out in the country between the places: a lone house, a shed by a track, a deer stand at the
    edge of a field, a tent in the woods, a wreck by the road. Each is kept as a small group (the thing itself and
    the fences, junk and props right around it, up to 45 m across) together with where it stood: by a road, in the
    forest, at a forest's edge or out in the open, and which way the road was. Returns (groups, land km2)."""
    from scipy.spatial import cKDTree
    size = {m["p"]: (m["max"][0] - m["min"][0], m["max"][2] - m["min"][2]) for m in library.get("models", []) if "min" in m}
    mi_all = objs[:, 0].astype(int)
    paths = models
    nat = np.array([bool(NATURAL.search("\\" + p)) for p in paths])
    skip = np.array([bool(_SCATTER_SKIP.search("\\" + p)) for p in paths])
    road = np.array(["\\roads\\parts\\" in p.lower() for p in paths])
    tree = np.array([bool(_TREE.search("\\" + p)) for p in paths])
    XZ = objs[:, [1, 3]]
    road_xz = XZ[road[mi_all]]
    tree_xz = XZ[tree[mi_all]]
    rt = cKDTree(road_xz) if len(road_xz) else None
    tt = cKDTree(tree_xz) if len(tree_xz) else None
    cand = (~nat[mi_all]) & (~skip[mi_all])
    # nothing inside the places already learned
    if places:
        pc = np.array([(p["x"], p["z"], p["radius"] * 1.1) for p in places])
        if len(pc):
            near, _ = cKDTree(pc[:, :2]).query(XZ, k=1)
            idx = cKDTree(pc[:, :2]).query(XZ, k=1)[1]
            cand &= near > pc[idx, 2]
    if land is not None:
        g_all = ground_at(land[0], land[1], objs[:, 1], objs[:, 3])
    else:
        g_all = np.zeros(len(objs))
    C = np.nonzero(cand)[0]
    if not len(C):
        return [], 0.0
    foot = np.array([max(size.get(paths[mi_all[i]], (0, 0))) for i in C])
    anchors = C[foot >= 2.5]
    if not len(anchors):
        return [], 0.0
    ct = cKDTree(XZ[C])
    at = cKDTree(XZ[anchors])
    seen = np.zeros(len(anchors), bool)
    groups = []
    for a in range(len(anchors)):
        if seen[a]:
            continue
        # anchors within 20 m of each other belong together
        grp, st = [a], [a]
        seen[a] = True
        while st:
            b = st.pop()
            for o in at.query_ball_point(XZ[anchors[b]], 20.0):
                if not seen[o]:
                    seen[o] = True
                    grp.append(o)
                    st.append(o)
        cen = XZ[anchors[grp]].mean(0)
        mem = set()
        for g in grp:
            mem.update(C[ct.query_ball_point(XZ[anchors[g]], 12.0)])
        mem = sorted(mem)
        if len(mem) > 40:
            continue
        rr = float(np.max(np.hypot(*(XZ[mem] - cen).T))) + 3.0
        if rr > 45.0:
            continue
        g0 = float(ground_at(land[0], land[1], cen[0], cen[1])) if land is not None else float(np.min(objs[mem, 2]))
        rows, mlist, mix = [], [], {}
        for i in mem:
            p = paths[mi_all[i]]
            if p not in mix:
                mix[p] = len(mlist)
                mlist.append(p)
            rows.append([mix[p], round(float(objs[i, 1] - cen[0]), 2), round(float(objs[i, 3] - cen[1]), 2), round(float(objs[i, 4]), 1),
                         round(float(objs[i, 5]), 3), round(float(objs[i, 2] - g_all[i]), 3), round(float(objs[i, 6]), 1), round(float(objs[i, 7]), 1)])
        dr, ri = (rt.query(cen) if rt is not None else (1e9, 0))
        n30 = len(tt.query_ball_point(cen, 30.0)) if tt is not None else 0
        n60 = len(tt.query_ball_point(cen, 60.0)) if tt is not None else 0
        ctx = "road" if dr < rr + 18.0 else "forest" if n30 >= 25 else "edge" if n60 >= 25 else "open"
        bearing = math.degrees(math.atan2(road_xz[ri][0] - cen[0], road_xz[ri][1] - cen[1])) if rt is not None else 0.0
        groups.append(dict(models=mlist, rows=rows, ctx=ctx, r=round(rr, 1), road=round(bearing, 1), map=map_name))
    km2 = 0.0
    if land is not None:
        km2 = float((land[0] > 0.5).sum()) * land[1] ** 2 / 1e6
    total = len(groups)
    if total > cap:
        rng = np.random.default_rng(len(groups))
        keep = rng.choice(total, cap, replace=False)
        groups = [groups[i] for i in sorted(keep)]
    for g in groups:
        g["weight"] = total / max(len(groups), 1)
    from collections import Counter
    log(f"{map_name}: {total} little things out between the places (" + ", ".join(f"{v} {k}" for k, v in Counter(g['ctx'] for g in groups).items()) + ")")
    return groups, km2
