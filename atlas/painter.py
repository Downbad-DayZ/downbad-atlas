"""The map painter in the Atlas window: the map's own picture cut into zoomable tiles, and the paint file the
painter saves. The paint file has the same form as the one DownBad Architect writes, so a build treats both alike."""
import json
import os
import re
import threading

from . import ground

TILE = 512
_lock = threading.Lock()
_state = {}     # cls -> dict(running, done, error, progress)


def _cls(cls):
    cls = str(cls or "")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,60}", cls):
        raise ValueError("That is not a map name Atlas made.")
    return cls


def _src(settings, cls):
    return os.path.join(settings.get("work_drive") or "P:\\", "DownBadAtlas", cls, "source")


def _picture(settings, cls):
    """The map picture the painter shows: the one with buildings drawn in when the build made one."""
    built = os.path.join(_src(settings, cls), "satellite_built.png")
    return built if os.path.isfile(built) else os.path.join(_src(settings, cls), "satellite.png")


def tile_dir(settings, cls):
    return os.path.join(_src(settings, cls), "tiles")


FORMAT = 2   # raised when the tile set gains something, so older sets are made again


def tiles_info(settings, cls):
    """The tile set of this map if it is ready and matches the current satellite picture, else None."""
    cls = _cls(cls)
    sat = _picture(settings, cls)
    try:
        with open(os.path.join(tile_dir(settings, cls), "tiles.json")) as f:
            info = json.load(f)
        if abs(info.get("stamp", 0) - os.path.getmtime(sat)) < 1.0 and info.get("format") == FORMAT:
            return info
    except (OSError, ValueError):
        pass
    return None


def _cover_image(src_dir, top):
    """The see-through layer that shows what stands on the land: trees bright green, bushes olive, rocks
    white. From the last build's record of every object; for a map built before that record existed, the forest
    areas stand in. Returns (RGBA picture at full size, True if exact)."""
    import numpy as np
    from PIL import Image
    exact = os.path.join(src_dir, "cover.png")
    if os.path.isfile(exact):
        a = np.asarray(Image.open(exact).convert("RGB"))
        out = np.zeros(a.shape[:2] + (4,), dtype=np.uint8)
        bush, tree, rock = a[..., 2] > 0, a[..., 1] > 0, a[..., 0] > 0
        out[bush] = (165, 175, 70, 150)
        out[tree] = (40, 235, 95, 225)
        out[rock] = (235, 232, 225, 255)
        return Image.fromarray(out, "RGBA").resize((top, top), Image.NEAREST), True
    zones = os.path.join(src_dir, "forest_zones.png")
    if os.path.isfile(zones):
        z = np.asarray(Image.open(zones).convert("L").resize((top // 4, top // 4), Image.NEAREST))
        out = np.zeros(z.shape + (4,), dtype=np.uint8)
        out[z > 0] = (40, 235, 95, 110)
        return Image.fromarray(out, "RGBA").resize((top, top), Image.NEAREST), False
    return None, False


def _make_tiles(settings, cls):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    st = _state[cls]
    try:
        src = _picture(settings, cls)
        if not os.path.isfile(src):
            raise ValueError("This map has no picture yet. Update it once first.")
        out = tile_dir(settings, cls)
        os.makedirs(out, exist_ok=True)
        im = Image.open(src).convert("RGB")
        top = im.size[0]
        sizes = [top]
        while sizes[-1] > 1100:
            sizes.append((sizes[-1] + 1) // 2)
        sizes = sizes[::-1]                       # level 0 is the smallest picture
        total = sum(((s + TILE - 1) // TILE) ** 2 for s in sizes)
        made = 0
        for z in range(len(sizes) - 1, -1, -1):  # largest first, each smaller one made from the one before
            s = sizes[z]
            if im.size[0] != s:
                im = im.resize((s, s), Image.BOX)
            d = os.path.join(out, str(z))
            os.makedirs(d, exist_ok=True)
            n = (s + TILE - 1) // TILE
            for ty in range(n):
                for tx in range(n):
                    im.crop((tx * TILE, ty * TILE, min(s, (tx + 1) * TILE), min(s, (ty + 1) * TILE))).save(
                        os.path.join(d, f"{tx}_{ty}.jpg"), quality=86)
                    made += 1
                st["progress"] = 0.6 * made / total
        del im
        cover, exact = _cover_image(_src(settings, cls), top)
        made = 0
        if cover is not None:
            for z in range(len(sizes) - 1, -1, -1):
                s = sizes[z]
                if cover.size[0] != s:
                    cover = cover.resize((s, s), Image.BOX)
                d = os.path.join(out, "c" + str(z))
                os.makedirs(d, exist_ok=True)
                n = (s + TILE - 1) // TILE
                for ty in range(n):
                    for tx in range(n):
                        cover.crop((tx * TILE, ty * TILE, min(s, (tx + 1) * TILE), min(s, (ty + 1) * TILE))).save(
                            os.path.join(d, f"{tx}_{ty}.png"), compress_level=1)
                        made += 1
                    st["progress"] = 0.6 + 0.4 * made / total
        info = dict(stamp=os.path.getmtime(src), sizes=sizes, tile=TILE, format=FORMAT, cover=cover is not None, cover_exact=exact)
        with open(os.path.join(out, "tiles.json"), "w") as f:
            json.dump(info, f)
        st["done"] = True
    except Exception as e:      # shown in the painter
        st["error"] = str(e)
    finally:
        st["running"] = False


def prepare(settings, cls):
    """Starts cutting the tiles if they are missing or stale. Returns (info or None, state)."""
    cls = _cls(cls)
    info = tiles_info(settings, cls)
    if info:
        return info, dict(running=False, progress=1.0, error=None)
    with _lock:
        st = _state.get(cls)
        if not st or not st["running"]:
            st = _state[cls] = dict(running=True, done=False, error=None, progress=0.0)
            threading.Thread(target=_make_tiles, args=(settings, cls), daemon=True).start()
    return None, dict(running=st["running"], progress=st["progress"], error=st["error"])


def tile_bytes(settings, cls, z, x, y, cover=False):
    name = ("c" + str(int(z)), f"{int(x)}_{int(y)}.png") if cover else (str(int(z)), f"{int(x)}_{int(y)}.jpg")
    with open(os.path.join(tile_dir(settings, _cls(cls)), *name), "rb") as f:
        return f.read()


def own_file(cls):
    return os.path.join(ground.PAINT_DIR, f"ground_{_cls(cls).lower()}_atlas.json")


def load(settings, cls):
    """Everything the painter shows: the map size, its own marks (editable) and the marks from other paint files
    such as Architect's (shown, not editable here)."""
    cls = _cls(cls)
    size_m = 0
    try:
        with open(os.path.join(_src(settings, cls), "project.json")) as f:
            pj = json.load(f)
        size_m = int((pj.get("spec") or pj).get("size_m") or pj.get("size_m") or 0)
    except (OSError, ValueError):
        pass
    mine, others = [], []
    own = os.path.normcase(os.path.abspath(own_file(cls)))
    for path in ground.paint_files(cls):
        try:
            with open(path, encoding="utf-8-sig") as f:
                marks = json.load(f).get("Dabs") or []
        except (OSError, ValueError, AttributeError):
            continue
        dest = mine if os.path.normcase(os.path.abspath(path)) == own else others
        for d in marks:
            try:
                kind = str(d.get("T", "")).lower()
                if kind in ground.PAINT_KINDS:
                    dest.append([kind, round(float(d["X"]), 1), round(float(d["Z"]), 1), round(float(d["R"]), 1),
                                 int(d.get("S", 0)), 1 if d.get("B") else 0])
            except (KeyError, TypeError, ValueError):
                pass
    return dict(cls=cls, size_m=size_m, mine=mine, others=others, kinds=list(ground.PAINT_KINDS))


def save(cls, marks):
    """Writes the painter's own marks. marks: [[kind, x, z, r, stroke, built], ...]"""
    cls = _cls(cls)
    out = []
    for m in marks or []:
        kind = str(m[0]).lower()
        r = float(m[3])
        if kind in ground.PAINT_KINDS and 0.5 <= r <= 500:
            d = dict(T=kind, X=round(float(m[1]), 2), Z=round(float(m[2]), 2), R=round(r, 2), S=int(m[4]))
            if len(m) > 5 and m[5]:
                d["B"] = 1
            out.append(d)
    if len(out) > 400000:
        raise ValueError("That is more paint than one map can take. Use a bigger brush for large areas.")
    os.makedirs(ground.PAINT_DIR, exist_ok=True)
    path = own_file(cls)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(MapName=cls, Dabs=out), f)
    os.replace(tmp, path)
    return len(out)
