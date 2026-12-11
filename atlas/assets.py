"""Asset library: finds every placeable model on the work drive and records its size and category.

Sizes come from the model files themselves. Editable models (MLOD) are measured from their points.
Packed game models (ODOL) keep their bounding box in the file header; where exactly depends on the game
version, so the reader calibrates itself against a list of models whose true sizes are known."""
import json
import math
import os
import struct
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {"proxy", "proxies", "data", "anims", "characters", "weapons", "gear", "vehicles", "ui", "sounds",
             "animals", "ai", "modulesdayz", "server", "worlds", "surfaces", "water", "clutter"}
LIBRARY_FORMAT = 3     # 2: the game's car and truck wrecks (structures\\wrecks\\vehicles); 3: its ponds and streams (DZ\\water)
VANILLA_TOPS = ("structures", "structures_bliss", "structures_sakhal", "structures_takistan",
                "plants", "plants_bliss", "plants_sakhal", "plants_takistan",
                "rocks", "rocks_bliss", "rocks_sakhal", "rocks_takistan",
                "water", "water_bliss", "water_sakhal")       # pond squares and stream pieces for lakes and streams


def categorise(rel):
    """rel is a lowercase path like dz\\structures\\residential\\houses\\house_1w01.p3d -> (category, kind)."""
    parts = rel.split("\\")
    name = parts[-1][:-4]
    joined = "\\".join(parts[:-1])
    if "plants" in joined or name[:2] in ("t_", "b_"):
        if name.startswith("t_") or "\\tree" in joined:
            return "plant", "tree"
        if name.startswith("b_") or "\\bush" in joined:
            return "plant", "bush"
        return "plant", "other"
    if "rocks" in joined or name.startswith("rock") or name.startswith("stone"):
        return "rock", "rock"
    if joined.startswith("dz\\water"):
        return "water", parts[-2]
    if "\\roads\\parts" in joined:
        return "road", "part"
    if "\\roads" in joined:
        return "road", "other"
    for key, cat in (("residential", "residential"), ("industrial", "industrial"), ("military", "military"),
                     ("walls", "wall"), ("wrecks", "wreck"), ("signs", "sign"), ("specific", "specific"),
                     ("ruins", "ruin"), ("rail", "rail"), ("furniture", "furniture"), ("underground", "underground")):
        if "\\" + key in joined:
            return cat, parts[-2]
    for key, cat in (("house", "residential"), ("barn", "industrial"), ("shed", "industrial"), ("garage", "industrial"),
                     ("mil_", "military"), ("tent", "military"), ("bunker", "military"), ("barrack", "military"),
                     ("wall", "wall"), ("fence", "wall"), ("wreck", "wreck"), ("sign", "sign")):
        if key in name:
            return cat, parts[-2] if len(parts) > 1 else ""
    return "other", parts[-2] if len(parts) > 1 else ""


def _mlod_bbox(path):
    with open(path, "rb") as f:
        d = f.read()
    if d[12:16] != b"P3DM":
        return None
    npoints, = struct.unpack_from("<I", d, 24)
    if npoints == 0 or 40 + 16 * npoints > len(d):
        return None
    import numpy as np
    pts = np.frombuffer(d, dtype="<f4", count=npoints * 4, offset=40).reshape(npoints, 4)[:, :3]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return None
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    return [float(v) for v in mn], [float(v) for v in mx]


def _floats(d, k, n):
    if k < 0 or k + 4 * n > len(d):
        return None
    v = struct.unpack_from(f"<{n}f", d, k)
    return v if all(math.isfinite(x) for x in v) else None


def _close(a, b, tol=0.02):
    return all(abs(x - y) <= tol + 0.002 * abs(y) for x, y in zip(a, b))


def calibrate(samples, report):
    """samples: list of (header bytes, known [min3, max3, center3]). Returns a rule dict or None."""
    hits = []
    for d, kn in samples:
        mn, mx, c = kn[0:3], kn[3:6], kn[6:9]
        centred = [a - b for a, b in zip(mn, c)] + [a - b for a, b in zip(mx, c)]
        found = None
        for k in range(8, min(len(d) - 24, 3000)):
            v = _floats(d, k, 6)
            if v is None:
                continue
            if _close(v, centred):
                found = (k, "centred"); break
            if _close(v, mn + mx):
                found = (k, "raw"); break
        if not found:
            continue
        kc = None
        for k in range(8, min(len(d) - 12, 3000)):
            v = _floats(d, k, 3)
            if v is not None and _close(v, c, 0.01) and (abs(c[0]) + abs(c[1]) + abs(c[2])) > 0.05:
                if kc is None or abs(k - found[0]) < abs(kc - found[0]):
                    kc = k
        hits.append((d, found[0], found[1], kc))
    report.append(f"calibration: bounding box located in {len(hits)} of {len(samples)} known models")
    if len(hits) < 5:
        return None
    kinds = [h[2] for h in hits]
    kind = max(set(kinds), key=kinds.count)
    hits = [h for h in hits if h[2] == kind]
    best = None
    for p in list(range(8, 80, 4)) + [-1]:
        consts = {}
        for d, k, _, _ in hits:
            if p == -1:
                c0 = k
            else:
                n, = struct.unpack_from("<I", d, p)
                if not 1 <= n <= 64:
                    continue
                c0 = k - 4 * n
            consts[c0] = consts.get(c0, 0) + 1
        if consts:
            c0, cnt = max(consts.items(), key=lambda kv: kv[1])
            if best is None or cnt > best[2]:
                best = (p, c0, cnt)
    if best is None or best[2] < 0.7 * len(hits):
        report.append(f"calibration: no consistent layout found (best {best})")
        return None
    dcs = {}
    for d, k, _, kc in hits:
        if kc is not None:
            dcs[kc - k] = dcs.get(kc - k, 0) + 1
    dc = max(dcs.items(), key=lambda kv: kv[1])[0] if dcs else None
    rule = dict(kind=kind, lods_at=best[0], const=best[1], centre_delta=dc, agree=best[2], of=len(hits))
    report.append(f"calibration rule: {rule}")
    return rule


def _odol_bbox(d, rule):
    if rule["lods_at"] == -1:
        k = rule["const"]
    else:
        n, = struct.unpack_from("<I", d, rule["lods_at"])
        if not 1 <= n <= 64:
            return None
        k = rule["const"] + 4 * n
    v = _floats(d, k, 6)
    if v is None:
        return None
    mn, mx = list(v[:3]), list(v[3:])
    if rule["kind"] == "centred":
        c = _floats(d, k + rule["centre_delta"], 3) if rule.get("centre_delta") is not None else (0.0, 0.0, 0.0)
        if c is None:
            return None
        mn = [a + b for a, b in zip(mn, c)]
        mx = [a + b for a, b in zip(mx, c)]
    sizes = [b - a for a, b in zip(mn, mx)]
    if min(sizes) < -1e-4 or sum(1 for v in sizes if v > 0.01) < 2 or max(abs(x) for x in mn + mx) > 3000:
        return None
    return mn, mx


def find_models(work_drive, extra_folders=()):
    """Yields (absolute path, lowercase path relative to the work drive, source name)."""
    roots = []
    dz = os.path.join(work_drive, "DZ")
    for top in VANILLA_TOPS:
        p = os.path.join(dz, top)
        if os.path.isdir(p):
            roots.append((p, "vanilla"))
    for f in extra_folders:
        if f and os.path.isdir(f):
            roots.append((f, os.path.basename(f.rstrip("\\/")) or f))
    wd = os.path.abspath(work_drive)
    for root, source in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            # "vehicles" is skipped (drivable cars are not map objects) except under "wrecks", where the game
            # keeps its burnt-out cars and trucks: those are scenery real maps use by the thousand
            under_wrecks = os.path.basename(dirpath).lower() == "wrecks"
            dirnames[:] = [x for x in dirnames if x.lower() not in SKIP_DIRS or (under_wrecks and x.lower() == "vehicles")]
            for fn in filenames:
                if fn.lower().endswith(".p3d"):
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, wd).replace("/", "\\").lower()
                    yield full, rel, source


def scan(work_drive, extra_folders=(), log=print, progress=lambda f: None, out_dir=None):
    t0 = time.time()
    report = []
    known = json.load(open(os.path.join(HERE, "data", "known_bbox.json")))
    files = list(find_models(work_drive, extra_folders))
    log(f"Asset scan: {len(files)} model files found")
    heads = {}
    samples = []
    odol = mlod = 0
    for i, (full, rel, source) in enumerate(files):
        try:
            with open(full, "rb") as f:
                d = f.read(4096)
        except OSError:
            continue
        heads[rel] = d
        if d[:4] == b"ODOL":
            odol += 1
            if rel in known:
                samples.append((d, known[rel]))
        elif d[:4] == b"MLOD":
            mlod += 1
        if i % 500 == 0:
            progress(0.4 * i / max(len(files), 1))
    report.append(f"files: {len(files)}  packed (ODOL): {odol}  editable (MLOD): {mlod}  known-size samples present: {len(samples)}")
    versions = {}
    for d in heads.values():
        if d[:4] == b"ODOL":
            v, = struct.unpack_from("<I", d, 4)
            versions[v] = versions.get(v, 0) + 1
    report.append(f"ODOL versions: {versions}")
    rule = calibrate(samples, report) if samples else None
    models, failed = [], 0
    for i, (full, rel, source) in enumerate(files):
        d = heads.get(rel)
        if d is None:
            continue
        bb = None
        try:
            if d[:4] == b"MLOD":
                bb = _mlod_bbox(full)
            elif d[:4] == b"ODOL" and rule:
                bb = _odol_bbox(d, rule)
        except (struct.error, ValueError, OSError):
            bb = None
        cat, kind = categorise(rel)
        entry = dict(p=rel, cat=cat, kind=kind, src=source)
        if bb:
            mn, mx = bb
            entry["min"] = [round(v, 3) for v in mn]
            entry["max"] = [round(v, 3) for v in mx]
        else:
            failed += 1
        models.append(entry)
        if i % 500 == 0:
            progress(0.4 + 0.6 * i / max(len(files), 1))
    cats = {}
    for m in models:
        cats[m["cat"]] = cats.get(m["cat"], 0) + 1
    report.append(f"categories: {cats}")
    report.append(f"models without a measured size: {failed}")
    # a few raw headers so the layout can be worked out by hand if calibration failed
    shown = 0
    for rel, d in heads.items():
        if d[:4] == b"ODOL" and rel in known and shown < 4:
            report.append(f"--- {rel}  known min/max/centre {known[rel]}")
            report.append(d[:640].hex())
            shown += 1
    lib = dict(format=LIBRARY_FORMAT, scanned=time.strftime("%Y-%m-%d %H:%M"), work_drive=work_drive, rule=rule,
               counts=cats, unsized=failed, models=models)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "asset_library.json"), "w") as f:
            json.dump(lib, f)
        with open(os.path.join(out_dir, "asset_scan_report.txt"), "w") as f:
            f.write("\n".join(report))
    log(f"Asset scan finished in {time.time() - t0:.0f} s: {len(models)} models, {len(models) - failed} with measured sizes"
        + ("" if rule else " (size calibration did not succeed; see asset_scan_report.txt)"))
    progress(1.0)
    return lib


def load(app_dir):
    """The asset library, or None when there is none. One made by an older Atlas that missed models is marked
    _stale: it is still used for the screens, and the next build scans again (about a minute)."""
    p = os.path.join(app_dir, "library", "asset_library.json")
    if os.path.isfile(p):
        try:
            lib = json.load(open(p))
        except (OSError, ValueError):
            return None
        lib["_stale"] = int(lib.get("format") or 1) < LIBRARY_FORMAT    # usable, but the next build scans again
        return lib
    return None
