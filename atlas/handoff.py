"""Per-location editor files. Each location's draft objects are written as a vanilla Object Spawner JSON
(which DownBad Architect opens). On later builds, a file that is still in the project folder is used
instead of regenerating that location, so edits made by the team are what gets baked into the map."""
import json
import math
import os
import re


def safe(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "location"


def file_for(folder, loc):
    return os.path.join(folder, f"{loc['id']}_{safe(loc['name'])}.json")


def yaw_of(mat):
    return math.degrees(math.atan2(mat[6], mat[8])) % 360.0


def write_location(path, mats, names):
    objs = []
    for m, n in zip(mats, names):
        scale = math.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2)
        objs.append(dict(name=n, pos=[round(float(m[9]), 3), round(float(m[10]), 3), round(float(m[11]), 3)],
                         ypr=[round(yaw_of(m), 3), 0.0, 0.0], scale=round(float(scale), 4)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(Objects=objs), f, indent=1)


def _matrix(pos, ypr, scale):
    y, p, r = (math.radians(float(v)) for v in (list(ypr) + [0, 0, 0])[:3])
    cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    d = (sy * cp, sp, cy * cp)                       # forward
    a0 = (cy, 0.0, -sy)                              # right, before roll
    u0 = (d[1] * a0[2] - d[2] * a0[1], d[2] * a0[0] - d[0] * a0[2], d[0] * a0[1] - d[1] * a0[0])
    u0 = tuple(-v for v in u0) if u0[1] < 0 else u0
    a = tuple(a0[i] * cr + u0[i] * sr for i in range(3))
    u = tuple(u0[i] * cr - a0[i] * sr for i in range(3))
    s = float(scale or 1.0)
    return (a[0] * s, a[1] * s, a[2] * s, u[0] * s, u[1] * s, u[2] * s, d[0] * s, d[1] * s, d[2] * s,
            float(pos[0]), float(pos[1]), float(pos[2]))


def read_location(path, catalog):
    """Returns (mats, names, unknown names). Accepts model paths or class names (Land_<model>)."""
    data = json.load(open(path))
    items = data.get("Objects") or data.get("objects") or []
    mats, names, unknown = [], [], []
    for o in items:
        name = str(o.get("name") or o.get("type") or "")
        pos = o.get("pos") or o.get("position")
        if not name or not pos:
            continue
        key = name.replace("/", "\\").lower()
        model = None
        if key.endswith(".p3d"):
            model = key.lstrip("\\")
        else:
            stem = key[5:] if key.startswith("land_") else key
            m = catalog.by_stem.get(stem)
            model = m["p"] if m else None
        if not model:
            unknown.append(name)
            continue
        mats.append(_matrix(pos, o.get("ypr") or o.get("orientation") or [0, 0, 0], o.get("scale", 1.0)))
        names.append(model)
    return mats, names, unknown
