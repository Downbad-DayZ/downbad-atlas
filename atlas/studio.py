"""Atlas Studio: the 3D editor's side of things. It hands the browser the land of the last build (plus any
sculpting not yet built in), a picture to drape over it, and stores what is sculpted as a layer of height changes
that the next update adds to the land before everything else is planned."""
import os
import struct
import numpy as np
from . import painter
from . import appdirs as _dirs

APP = _dirs.DATA_DIR
DIR = os.path.join(APP, "Terrain")


def _files(cls):
    cls = painter._cls(cls)
    return os.path.join(DIR, cls + "_sculpt.npy"), os.path.join(DIR, cls + "_applied.npy")


def _layer(path, n):
    try:
        d = np.load(path)
        if d.shape == (n, n):
            return d.astype(np.float32)
    except (OSError, ValueError):
        pass
    return np.zeros((n, n), np.float32)


def built_heights(settings, cls):
    """The land as the last build left it, read once from the build's height file and kept as a fast copy."""
    src = painter._src(settings, painter._cls(cls))
    asc = os.path.join(src, "heightmap.asc")
    fast = os.path.join(src, "studio_heights.npy")
    if not os.path.isfile(asc):
        raise OSError("This map has not been built yet. Update it once, then open the Studio.")
    if not (os.path.isfile(fast) and os.path.getmtime(fast) >= os.path.getmtime(asc)):
        with open(asc) as f:
            head = [f.readline().split() for _ in range(6)]
            h = np.loadtxt(f, dtype=np.float32)
        np.save(fast, h)
        with open(os.path.join(src, "studio_cell.txt"), "w") as f:
            f.write(head[4][1])
    h = np.load(fast)
    with open(os.path.join(src, "studio_cell.txt")) as f:
        cell = float(f.read().strip())
    return h, cell


def shown(settings, cls):
    """What the Studio shows: the built land plus sculpting saved since that build."""
    h, cell = built_heights(settings, cls)
    saved, applied = _files(cls)
    n = h.shape[0]
    return h + (_layer(saved, n) - _layer(applied, n)), cell


def heights_bytes(settings, cls):
    """The land to show, followed by the sculpting it contains, so the Studio can also put land back as it was."""
    h, cell = shown(settings, cls)
    n = h.shape[0]
    return struct.pack("<iff", n, cell, n * cell) + h.astype("<f4").tobytes() + _layer(_files(cls)[0], n).astype("<f4").tobytes()


def save(settings, cls, body):
    """The browser sends only what was changed since it loaded the land (a layer of differences), and that is
    added to the saved layer. Nothing is compared with the land on disk, so a rebuild that happened while the
    Studio was open can never leak into the sculpting."""
    h, cell = built_heights(settings, cls)
    n = h.shape[0]
    if len(body) != n * n * 4:
        raise ValueError("The Studio sent land of the wrong size. Reload the Studio and try again.")
    change = np.frombuffer(body, "<f4").reshape(n, n)
    saved, _ = _files(cls)
    os.makedirs(DIR, exist_ok=True)
    layer = _layer(saved, n) + change
    layer[np.abs(layer) < 0.005] = 0.0
    np.save(saved, layer.astype(np.float32))
    return dict(ok=True, changed_cells=int((layer != 0).sum()), highest=float(layer.max()), lowest=float(layer.min()))


def clear(cls):
    """Start the sculpting again from nothing. The old layer and shapes are kept in Terrain\\backup, not deleted."""
    import shutil, time
    saved, _ = _files(cls)
    keep = os.path.join(DIR, "backup")
    os.makedirs(keep, exist_ok=True)
    tag = time.strftime("%Y%m%d_%H%M%S")
    for f in (saved, os.path.join(DIR, painter._cls(cls) + "_shapes.json")):
        if os.path.isfile(f):
            shutil.move(f, os.path.join(keep, tag + "_" + os.path.basename(f)))
    return state(cls)


def picture_bytes(settings, cls):
    """The map picture, shrunk to drape over the 3D land."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    src = painter._picture(settings, painter._cls(cls))
    small = os.path.join(os.path.dirname(src), "studio_picture.jpg")
    if not (os.path.isfile(small) and os.path.getmtime(small) >= os.path.getmtime(src)):
        Image.open(src).convert("RGB").resize((4096, 4096), Image.BOX).save(small, quality=88)
    with open(small, "rb") as f:
        return f.read()


def apply_to(h, cls, log=lambda m: None):
    """Build time: add the sculpted layer to freshly made land. Returns True when something was added."""
    saved, _ = _files(cls)
    if not os.path.isfile(saved):
        return False
    d = _layer(saved, h.shape[0])
    if not d.any():
        return False
    h += d
    log(f"Studio: your sculpting is built into the land ({int((d != 0).sum()):,} points changed, up to "
        f"{float(d.max()):+.0f} m and {float(d.min()):+.0f} m).")
    return True


def mark_applied(cls):
    """After a good build: remember which sculpting the built land already contains."""
    import shutil
    saved, applied = _files(cls)
    if os.path.isfile(saved):
        shutil.copyfile(saved, applied)
    elif os.path.isfile(applied):
        os.remove(applied)          # nothing is sculpted any more, so the built land contains none
    # also remember the shapes and placed objects the built map contains, so Atlas can tell what is still waiting
    from . import edits as _edits
    for src in (os.path.join(DIR, painter._cls(cls) + "_shapes.json"), _edits.placed_file(painter._cls(cls)),
                _edits.overrides_file(painter._cls(cls))):
        dst = src[:-5] + "_built.json"
        try:
            if os.path.isfile(src):
                shutil.copyfile(src, dst)
            elif os.path.isfile(dst):
                os.remove(dst)
        except OSError:
            pass


# ---- shapes drawn in the Studio (lakes, rivers, mountains, airfields) and the lock on roads and lots
def _proj(cls, name):
    return os.path.join(APP, "projects", painter._cls(cls), name)


def layer_for(cls, n):
    """The saved sculpting as an array, or None when there is none."""
    saved, _ = _files(cls)
    if not os.path.isfile(saved):
        return None
    d = _layer(saved, n)
    return d if d.any() else None


def shapes(cls):
    import json
    try:
        with open(os.path.join(DIR, painter._cls(cls) + "_shapes.json"), encoding="utf-8") as f:
            out = json.load(f)
        return [u for u in out if isinstance(u, dict) and u.get("type") and len(u.get("pts") or []) >= 2]
    except (OSError, ValueError):
        return []


def save_shapes(cls, items):
    import json
    os.makedirs(DIR, exist_ok=True)
    keep = [dict(type=str(u.get("type")), pts=[[float(p[0]), float(p[1])] for p in u.get("pts") or []],
                 width=float(u.get("width") or 0), height=float(u.get("height") or 0)) for u in (items or [])]
    with open(os.path.join(DIR, painter._cls(cls) + "_shapes.json"), "w", encoding="utf-8") as f:
        json.dump(keep, f)
    return state(cls)


def lock(cls):
    """The kept plan (lots and roads), or None when the plan is free to change."""
    import json
    try:
        with open(_proj(cls, "plan_lock.json"), encoding="utf-8") as f:
            p = json.load(f)
        return p if p.get("sites") and p.get("roads") else None
    except (OSError, ValueError):
        return None


def remember_plan(cls, sites, roads):
    import json
    os.makedirs(os.path.dirname(_proj(cls, "x")), exist_ok=True)
    with open(_proj(cls, "plan_last.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sites=sites, roads=roads), f)


def set_lock(cls, on):
    import shutil
    if on:
        if not os.path.isfile(_proj(cls, "plan_last.json")):
            raise OSError("There is no plan to lock yet. Update the map once, then lock.")
        shutil.copyfile(_proj(cls, "plan_last.json"), _proj(cls, "plan_lock.json"))
    elif os.path.isfile(_proj(cls, "plan_lock.json")):
        os.remove(_proj(cls, "plan_lock.json"))
    return state(cls)


def state(cls):
    return dict(shapes=shapes(cls), locked=lock(cls) is not None, can_lock=os.path.isfile(_proj(cls, "plan_last.json")))


def stamp(settings, cls):
    """Changes whenever the map is rebuilt, so an open Studio can tell its picture of the land is out of date."""
    try:
        return os.path.getmtime(os.path.join(painter._src(settings, painter._cls(cls)), "heightmap.asc"))
    except OSError:
        return 0


def objects_bytes(settings, cls):
    """The trees, bushes and rocks of the last build, or nothing if that build was made before the Studio drew them."""
    try:
        with open(os.path.join(painter._src(settings, painter._cls(cls)), "studio_objects.bin"), "rb") as f:
            return f.read()
    except OSError:
        return b""


def plan_last(cls):
    """The roads and lots of the last build."""
    import json
    try:
        with open(_proj(cls, "plan_last.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return dict(sites=[], roads=[])


# ---- everything the map's editor files put on the map, exactly as the next build will place it
def baked(settings, cls, library):
    """Binary for the Studio: a small text header (model paths, ids), then 12 numbers per object, then the model
    number of each object. The positions are the very ones the build writes into the map."""
    import json
    from . import edits as _edits
    cls = painter._cls(cls)
    h, cell = shown(settings, cls)
    n = h.shape[0]

    def ground(x, z):
        fc, fr = min(n - 1.001, max(0.0, x / cell)), min(n - 1.001, max(0.0, (n - 1) - z / cell))
        c0, r0 = int(fc), int(fr)
        u, v = fc - c0, fr - r0
        return float((h[r0, c0] * (1 - u) + h[r0, c0 + 1] * u) * (1 - v) + (h[r0 + 1, c0] * (1 - u) + h[r0 + 1, c0 + 1] * u) * v)
    from . import build as _build
    paths = _build.find_paths(settings)
    ed = _edits.load(cls, library or dict(models=[]), lambda m: None, paths.get("game"), ground=ground,
                     work_drive=settings.get("work_drive") or "P:\\",
                     follow=settings.get("edits_follow_slope", True) is not False)
    count = int(ed.get("edit_count", len(ed["objects"])))
    objs = ed["objects"][:count]
    names, index = [], {}
    which = np.zeros(len(objs), "<u4")
    mats = np.zeros((len(objs), 12), "<f4")
    for i, (m, model) in enumerate(objs):
        k = index.get(model)
        if k is None:
            k = index[model] = len(names)
            names.append(model)
        which[i] = k
        mats[i] = m
    head = json.dumps(dict(models=names, ids=ed["ids"][:count], yaws=[round(y, 2) for y in ed["yaws"][:count]],
                           left_out=len(ed["server"]))).encode()
    return struct.pack("<2I", len(head), len(objs)) + head + mats.tobytes() + which.tobytes()
