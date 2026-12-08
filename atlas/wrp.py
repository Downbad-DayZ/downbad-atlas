"""Writer/reader for the editable world file format (8WVR) that Terrain Builder exports and Binarize consumes."""
import struct
import numpy as np


NAN12 = bytes.fromhex("887fc87f") * 12  # the file ends with one empty record whose matrix is all NaN


def write_wrp(path, heights_north_up, size_m, tex_cell_m, material_grid_north_up, materials, objects=(), end_id=None):
    """heights: [n,n] float metres, row 0 = north. material_grid: [t,t] ints indexing `materials`
    (index 0 must be the empty material). objects: iterable of (matrix12, model_path)."""
    n = heights_north_up.shape[0]
    t = material_grid_north_up.shape[0]
    assert heights_north_up.shape == (n, n) and material_grid_north_up.shape == (t, t)
    assert abs(t * tex_cell_m - size_m) < 1e-6, "texture grid does not cover the map"
    assert materials and materials[0] == "", "material 0 must be empty"
    with open(path, "wb") as f:
        f.write(b"8WVR")
        f.write(struct.pack("<4I", t, t, n, n))
        f.write(struct.pack("<f", float(tex_cell_m)))
        f.write(np.ascontiguousarray(heights_north_up[::-1], dtype="<f4").tobytes())  # file rows run south to north
        f.write(np.ascontiguousarray(material_grid_north_up[::-1], dtype="<u2").tobytes())
        f.write(struct.pack("<I", len(materials)))
        for m in materials:
            if m:
                b = m.encode("ascii")
                f.write(struct.pack("<I", len(b))); f.write(b)
            f.write(struct.pack("<I", 0))
        count = 0
        for i, (mat, model) in enumerate(objects):
            f.write(struct.pack("<12f", *mat))
            b = model.encode("ascii")
            f.write(struct.pack("<2I", i, len(b))); f.write(b)
            count += 1
        f.write(NAN12)
        f.write(struct.pack("<2I", count if end_id is None else end_id, 0))


def read_wrp(path):
    d = open(path, "rb").read()
    assert d[:4] == b"8WVR", "not an 8WVR world file"
    t, t2, n, n2 = struct.unpack_from("<4I", d, 4)
    cell, = struct.unpack_from("<f", d, 20)
    o = 24
    h = np.frombuffer(d, "<f4", n * n2, o).reshape(n2, n)[::-1].copy(); o += 4 * n * n2
    mg = np.frombuffer(d, "<u2", t * t2, o).reshape(t2, t)[::-1].copy(); o += 2 * t * t2
    cnt, = struct.unpack_from("<I", d, o); o += 4
    mats = []
    for _ in range(cnt):
        parts = []
        while True:
            l, = struct.unpack_from("<I", d, o); o += 4
            if l == 0:
                break
            parts.append(d[o:o + l].decode("ascii")); o += l
        mats.append("".join(parts))
    objs = []
    end_id = None
    while o < len(d):
        raw = d[o:o + 48]
        m = struct.unpack_from("<12f", d, o); o += 48
        oid, l = struct.unpack_from("<2I", d, o); o += 8
        if l == 0 and raw == NAN12:
            end_id = oid
            break
        objs.append((m, d[o:o + l].decode("ascii"))); o += l
    return dict(end_id=end_id, tex=t, grid=n, tex_cell=cell, heights=h, material_grid=mg, materials=mats, objects=objs)
