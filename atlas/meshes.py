"""True shapes for the 3D Studio, read from editable model files (MLOD, the format Object Builder saves).

Packed game models (ODOL: everything in the game's own data and most downloaded mods) are deliberately not
decoded: Bohemia does not allow them to be unpacked, so those stay as boxes of the model's true size."""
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
            if cnt in (3, 4) and all(i < n_pts for i in v[:cnt]):
                faces.append(v[:cnt])
        if d[o:o + 4] != b"TAGG":
            break
        o += 4
        while True:
            o += 1                                   # "active" byte
            s = o
            o = _asciiz(d, o)
            name = d[s:o - 1]
            size, = struct.unpack_from("<I", d, o)
            o += 4 + size
            if name == b"#EndOfFile#":
                break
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


def mesh_bytes(roots, rel):
    """What the Studio downloads: two counts, the points, then the triangles. None when there is no true shape."""
    rel = str(rel or "").replace("/", "\\").lstrip("\\")
    if ".." in rel or not rel.lower().endswith(".p3d"):
        return None
    for root in roots:
        path = os.path.join(root, *rel.split("\\"))
        if os.path.isfile(path):
            m = model_mesh(path)
            if m is None:
                return None
            pts, tris = m
            return struct.pack("<2I", len(pts), len(tris)) + pts.tobytes() + tris.tobytes()
    return None
