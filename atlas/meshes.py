"""True shapes for the 3D Studio: editable model files (MLOD, the format Object Builder saves) and packed ones
(ODOL: the game's own data and most mods, read for display only by odol.py)."""
import os
import struct

import numpy as np

MAX_FACES = 40000


def _asciiz(d, o):
    e = d.index(b"\0", o)
    return e + 1


def _lods(d):
    """[(resolution, points Nx3 float32, faces [(i, j, k[, l])...])] of an MLOD file."""
    if d[:4] != b"MLOD":
        return []
    n_lods, = struct.unpack_from("<I", d, 8)
    o = 12
    out = []
    for _ in range(min(n_lods, 64)):
        if d[o:o + 4] != b"P3DM":
            break
        head, ver, n_pts, n_norm, n_faces, _flags = struct.unpack_from("<6I", d, o + 4)
        o += 28
        pts = np.frombuffer(d, dtype="<f4", count=n_pts * 4, offset=o).reshape(n_pts, 4)[:, :3].copy()
        o += n_pts * 16 + n_norm * 12
        faces = []
        for _f in range(n_faces):
            cnt, = struct.unpack_from("<I", d, o)
            v = struct.unpack_from("<4I", d, o + 4)[0], struct.unpack_from("<I", d, o + 20)[0], struct.unpack_from("<I", d, o + 36)[0], struct.unpack_from("<I", d, o + 52)[0]
            o += 4 + 64 + 4
            o = _asciiz(d, o)
            o = _asciiz(d, o)
            faces.append(v[:cnt] if cnt in (3, 4) and all(i < n_pts for i in v[:cnt]) else None)
        if d[o:o + 4] != b"TAGG":
            break
        o += 4
        while True:
            o += 1                                   # "active" byte
            s = o
            o = _asciiz(d, o)
            name = d[s:o - 1]
            size, = struct.unpack_from("<I", d, o)
            if name.lower().startswith(b"proxy:") and size == n_pts + n_faces:
                for fi in np.flatnonzero(np.frombuffer(d, np.uint8, n_faces, o + 4 + n_pts)):
                    faces[int(fi)] = None            # a proxy's marker triangle is not part of the visible shape
            o += 4 + size
            if name == b"#EndOfFile#":
                break
        faces = [f for f in faces if f is not None]
        res, = struct.unpack_from("<f", d, o)
        o += 4
        out.append((float(res), pts, faces))
    return out


def model_mesh(path):
    """(points Nx3 float32, triangles Mx3 uint32) for an editable model, or None when the file is packed or unreadable.
    Uses the simplest visual level of detail that still has a real shape, so large scenes stay smooth."""
    try:
        with open(path, "rb") as f:
            d = f.read()
        lods = _lods(d)
    except (OSError, ValueError, struct.error, IndexError):
        return None
    visual = [l for l in lods if l[0] < 900.0 and len(l[2]) >= 6]
    pick = None
    if visual:
        ok = [l for l in visual if len(l[2]) <= MAX_FACES] or visual
        small = [l for l in ok if len(l[2]) <= 6000]
        pick = max(small, key=lambda l: len(l[2])) if small else min(ok, key=lambda l: len(l[2]))
    else:
        geo = [l for l in lods if len(l[2]) >= 4]
        pick = min(geo, key=lambda l: abs(l[0] - 1e13)) if geo else None
    if not pick:
        return None
    _, pts, faces = pick
    tris = []
    for f in faces[:MAX_FACES]:
        tris.append((f[0], f[1], f[2]))
        if len(f) == 4:
            tris.append((f[0], f[2], f[3]))
    if not tris or not np.isfinite(pts).all():
        return None
    return pts.astype("<f4"), np.asarray(tris, dtype="<u4")


_COLOURS = {}


def _tex_colour(roots, tex):
    """Average colour of a texture, looked up on the work drive. None when it cannot be found."""
    from . import odol
    key = str(tex or "").lower().lstrip("\\")
    if not key or key.startswith("#"):
        return None
    if key not in _COLOURS:
        c = None
        for root in roots:
            c = odol.paa_average(os.path.join(root, *key.split("\\")))
            if c:
                break
        _COLOURS[key] = c
    return _COLOURS[key]


def shape(roots, rel, max_faces=1400):
    """(points, triangles, colour per triangle or None, kind) for a model path, or None."""
    from . import odol
    rel = str(rel or "").replace("/", "\\").lstrip("\\")
    if ".." in rel or not rel.lower().endswith(".p3d"):
        return None
    for root in roots:
        path = os.path.join(root, *rel.split("\\"))
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as f:
                d = f.read()
        except OSError:
            return None
        if d[:4] == b"ODOL":
            try:
                pts, tris, ft, textures, _v = odol.read_shape(d, max_faces)
            except Exception:
                return None
            cols = np.full((len(tris), 3), 150, np.uint8)
            for ti, name in enumerate(textures):
                c = _tex_colour(roots, name)
                if c:
                    cols[ft == ti] = c
            return pts.astype("<f4"), tris.astype("<u4"), cols, "packed"
        m = model_mesh(path)
        if m is None:
            return None
        return m[0], m[1], None, "source"
    return None


def mesh_bytes(roots, rel, cache_dir=None):
    """What the Studio downloads: point count, triangle count, the points, the triangles, then (for packed models)
    one colour per triangle. None when there is no true shape. Kept on disk so each model is read once."""
    import hashlib
    cache = None
    if cache_dir:
        stamp = ""
        for root in roots:
            p = os.path.join(root, *str(rel or "").replace("/", "\\").lstrip("\\").split("\\"))
            if os.path.isfile(p):
                stamp = f"{os.path.getmtime(p):.0f}:{os.path.getsize(p)}"
                break
        if not stamp:
            return None
        cache = os.path.join(cache_dir, hashlib.sha1(f"4|{str(rel).lower()}|{stamp}".encode()).hexdigest() + ".bin")
        try:
            with open(cache, "rb") as f:
                got = f.read()
            return got or None
        except OSError:
            pass
    got = shape(roots, rel)
    out = b""
    if got:
        pts, tris, cols, _ = got
        out = struct.pack("<2I", len(pts), len(tris)) + pts.tobytes() + tris.tobytes() + (cols.tobytes() if cols is not None else b"")
    if cache:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            with open(cache + ".part", "wb") as f:
                f.write(out)
            os.replace(cache + ".part", cache)
        except OSError:
            pass
    return out or None
