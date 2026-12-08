"""Display-only reader for packed (binarized, "ODOL") models, so the 3D Studio can draw the game's own buildings and
packed mods in their true shape.

It reads one level of detail: the points, the faces and which texture each face uses. Nothing here can write a
model, and nothing it reads is saved as an editable model.

The layout follows the MIT-licensed reader in P3D Forge by Yehor Niefodov (github.com/MoriNoAkuma/P3DForge,
src/P3DForge.Core/IO/Odol.cs), which in turn credits community documentation and github.com/jetelain/bis-file-formats.
DayZ's own files are version 54; DayZ Tools write 53, 55 and 56.
"""
import struct

import numpy as np

MIN_VERSION, MAX_VERSION = 44, 73


class BadModel(ValueError):
    pass


def lzo_decompress(src, ip, out_len):
    """LZO1X. Returns (bytes of exactly out_len, position just past the stream)."""
    end = len(src)
    dst = bytearray(out_len)
    op = 0
    state = 0
    if end - ip < 3:
        raise BadModel("compressed block too short")
    if src[ip] > 17:
        count = src[ip] - 17
        ip += 1
        dst[op:op + count] = src[ip:ip + count]
        ip += count
        op += count
        state = count if count < 4 else 4
    while True:
        if ip >= end:
            raise BadModel("compressed block is cut off")
        t = src[ip]
        ip += 1
        if t < 16:
            if state == 0:
                count = t
                if count == 0:
                    while ip < end and src[ip] == 0:
                        count += 255
                        ip += 1
                    if ip >= end:
                        raise BadModel("compressed block is cut off")
                    count += 15 + src[ip]
                    ip += 1
                count += 3
                if ip + count > end or op + count > out_len:
                    raise BadModel("compressed block does not fit")
                dst[op:op + count] = src[ip:ip + count]
                ip += count
                op += count
                state = 4
                continue
            if state == 4:
                match = op - 0x801 - (t >> 2) - (src[ip] << 2)
                length = 3
            else:
                match = op - 1 - (t >> 2) - (src[ip] << 2)
                length = 2
            ip += 1
            nxt = t & 3
        elif t >= 64:
            match = op - 1 - ((t >> 2) & 7) - (src[ip] << 3)
            ip += 1
            length = (t >> 5) + 1
            nxt = t & 3
        else:
            m3 = t >= 32
            length = (t & 31) if m3 else (t & 7)
            if length == 0:
                while ip < end and src[ip] == 0:
                    length += 255
                    ip += 1
                if ip >= end:
                    raise BadModel("compressed block is cut off")
                length += (31 if m3 else 7) + src[ip]
                ip += 1
            length += 2
            word = src[ip] | (src[ip + 1] << 8)
            ip += 2
            nxt = word & 3
            if m3:
                match = op - 1 - (word >> 2)
            else:
                distance = ((t & 8) << 11) + (word >> 2)
                if distance == 0:
                    if op != out_len:
                        raise BadModel(f"compressed block gave {op} of {out_len} bytes")
                    return bytes(dst), ip
                match = op - distance - 0x4000
        if match < 0 or op + length > out_len:
            raise BadModel("compressed block points outside itself")
        if op - match >= length:
            dst[op:op + length] = dst[match:match + length]
        else:
            for i in range(length):       # an overlapping match repeats the pattern
                dst[op + i] = dst[match + i]
        op += length
        if nxt:
            if op + nxt > out_len:
                raise BadModel("compressed block does not fit")
            dst[op:op + nxt] = src[ip:ip + nxt]
            ip += nxt
            op += nxt
        state = nxt


class _R:
    def __init__(self, data, pos, version):
        self.d, self.p, self.v = data, pos, version

    def need(self, n):
        if n < 0 or self.p + n > len(self.d):
            raise BadModel(f"unexpected end of the model file at byte {self.p}")

    def skip(self, n):
        self.need(n)
        self.p += n

    def u8(self):
        self.need(1)
        self.p += 1
        return self.d[self.p - 1]

    def i16(self):
        self.need(2)
        self.p += 2
        return struct.unpack_from("<h", self.d, self.p - 2)[0]

    def u16(self):
        self.need(2)
        self.p += 2
        return struct.unpack_from("<H", self.d, self.p - 2)[0]

    def i32(self):
        self.need(4)
        self.p += 4
        return struct.unpack_from("<i", self.d, self.p - 4)[0]

    def u32(self):
        self.need(4)
        self.p += 4
        return struct.unpack_from("<I", self.d, self.p - 4)[0]

    def f32(self):
        self.need(4)
        self.p += 4
        return struct.unpack_from("<f", self.d, self.p - 4)[0]

    def z(self):
        e = self.d.find(b"\0", self.p)
        if e < 0:
            raise BadModel(f"unterminated text at byte {self.p}")
        s = self.d[self.p:e].decode("latin-1")
        self.p = e + 1
        return s

    def raw(self, n):
        self.need(n)
        self.p += n
        return self.d[self.p - n:self.p]

    def compressed(self, size, keep=True):
        if size < 0 or size > (512 << 20):
            raise BadModel(f"bad block size {size} at byte {self.p}")
        packed = (self.u8() != 0) if self.v >= 64 else size >= 1024
        if not packed:
            return self.raw(size)
        out, self.p = lzo_decompress(self.d, self.p, size)
        return out

    def carray(self, element):
        n = self.i32()
        if n < 0 or n * element > (512 << 20):
            raise BadModel(f"bad list length {n} at byte {self.p}")
        return self.compressed(n * element), n

    def condensed(self, element):
        n = self.i32()
        if n < 0:
            raise BadModel(f"bad list length {n} at byte {self.p}")
        if self.u8():
            return self.raw(element), n
        return self.compressed(n * element), n


def _dayz(v):
    return 53 <= v <= 56


def _model_info(r, v, lods):
    dayz = _dayz(v)
    r.skip(24)
    r.skip(12 + 4 + 4 + 4)
    r.skip(24)
    if v >= 70:
        r.skip(4)
    if v >= 71:
        r.skip(4)
    if v >= 52:
        r.skip(24)
    center = (r.f32(), r.f32(), r.f32())
    r.skip(12 + 12 + 36)
    r.skip(4)
    if v >= 73 or dayz:
        r.skip(1)
    if v >= 42:
        r.skip(16)
    if v >= 43:
        r.skip(8)
    if v >= 33:
        r.skip(1)
    if v >= 37:
        r.skip(5)
    if v >= 48:
        r.skip(4)
    if dayz and v >= 56:
        r.skip(4)
    if dayz:
        r.skip(4)
    r.skip(1)
    if r.z():
        if v >= 23:
            r.skip(1)
        for _ in range(r.i32()):
            r.z()
            r.z()
        if v > 40:
            r.z()
    r.skip(1)
    r.carray(4)
    r.skip(16)
    if v >= 72:
        r.skip(4)
    r.skip(12 + (1 if v >= 53 else 0) + (1 if v >= 54 else 0) - (1 if dayz else 0) + 4)
    if v >= 38:
        r.skip(1)
    r.z()
    r.z()
    r.skip(1)
    if v >= 31:
        r.skip(4)
    if dayz and v >= 55:
        r.skip(1)
    if v >= 57:
        r.skip(12 * lods)
    return center


def _skip_animations(r, v):
    classes = r.i32()
    types = []
    for _ in range(classes):
        t = r.u32()
        types.append(t)
        r.z()
        r.z()
        r.skip(16)
        if v >= 56 and not _dayz(v):
            r.skip(8)
        r.skip(4)
        if t <= 7:
            r.skip(8)
        elif t == 8:
            r.skip(32)
        elif t == 9:
            r.skip(8 if (v >= 55 and not _dayz(v)) else 4)
        else:
            raise BadModel(f"unknown animation type {t}")
    lods = r.i32()
    for _ in range(lods):
        for _b in range(r.i32()):
            r.skip(4 * r.i32())
    for _ in range(lods):
        for k in range(classes):
            if r.i32() != -1 and types[k] not in (8, 9):
                r.skip(24)


def _plausible(r, mv, extra):
    try:
        r.skip(extra)
        ps, vs = r.u32(), r.u32()
        r.skip(8)
        if ps > 4096 or vs > 4096:
            return False
        if mv == 3:
            r.skip(1)
        if mv >= 6:
            s = r.z()
            if len(s) > 260 or any(ord(c) < 32 or ord(c) > 126 for c in s):
                return False
        if mv >= 4:
            r.skip(8)
        stages = r.i32() if mv > 6 else 0
        gens = r.i32() if mv > 8 else stages
        if not (0 <= stages <= 64 and 0 <= gens <= 64):
            return False
        if mv >= 8 and stages > 0:
            if mv >= 5 and r.u32() > 64:
                return False
            t = r.z()
            return len(t) <= 260 and all(32 <= ord(c) <= 126 for c in t)
        return True
    except BadModel:
        return False


def _material(r):
    name = r.z()
    mv = r.u32()
    r.skip(6 * 16 + 4)
    known = 104 if mv >= 20 else 56 if mv == 16 else 0 if mv < 12 else -1
    extra = None
    if known >= 0 and _plausible(_R(r.d, r.p, r.v), mv, known):
        extra = known
    else:
        for e in range(0, 257, 4):
            if _plausible(_R(r.d, r.p, r.v), mv, e):
                extra = e
                break
    if extra is None:
        extra = max(known, 0)
    r.skip(extra + 16)
    if mv == 3:
        r.skip(1)
    if mv >= 6:
        r.z()
    if mv >= 4:
        r.skip(8)
    stages = r.i32() if mv > 6 else 0
    gens = r.i32() if mv > 8 else stages

    def stage():
        if mv >= 5:
            r.skip(4)
        r.z()
        if mv >= 8:
            r.skip(4)
        if mv >= 11:
            r.skip(1)
    if mv < 8:
        for _ in range(stages):
            r.skip(4 + 48)
            stage()
    else:
        for _ in range(stages):
            stage()
        r.skip(gens * (4 + 48))
    if mv >= 10:
        stage()
    return name


def _uv_set(r, v):
    if v >= 45:
        r.skip(16)
    n = r.i32()
    stride = 4 if v >= 45 else 8
    if r.u8():
        r.skip(stride)
    else:
        r.compressed(n * stride)


def _lod(r, v):
    """One level of detail: (points Nx3 float32 as stored, triangles Mx3 uint32, texture index per triangle, textures)."""
    proxy_sections = set()
    for _ in range(r.i32()):                 # proxies (doors, furniture and so on): not drawn
        r.z()
        r.skip(48 + 4 + 8)
        if v >= 40:
            proxy_sections.add(r.i32())      # the marker triangle of a proxy sits in its own section
    r.skip(4 * r.i32())
    for _ in range(r.i32()):
        r.skip(4 * r.i32())
    if v >= 50:
        r.skip(4)
    else:
        r.condensed(4)
    if v >= 51:
        r.skip(4)
    r.skip(8 + 36 + 4)
    textures = [r.z() for _ in range(r.i32())]
    for _ in range(r.i32()):
        _material(r)
    isz = 4 if v >= 69 else 2
    r.carray(isz)
    r.carray(isz)
    faces = r.i32()
    if faces < 0 or faces > 4_000_000:
        raise BadModel(f"bad face count {faces}")
    r.skip(6)
    d, p = r.d, r.p
    tris, offs, o = [], [], 0
    fmt3, fmt4 = ("<3I", "<4I") if isz == 4 else ("<3H", "<4H")
    for _ in range(faces):
        if p >= len(d):
            raise BadModel("faces run past the end of the file")
        k = d[p]
        p += 1
        offs.append(o)
        if k == 3:
            a, b, c = struct.unpack_from(fmt3, d, p)
            p += 3 * isz
            tris.append((a, b, c, len(offs) - 1))
            o += 8 if isz == 2 else 16
        elif k == 4:
            a, b, c, e = struct.unpack_from(fmt4, d, p)
            p += 4 * isz
            tris.append((a, b, c, len(offs) - 1))
            tris.append((a, c, e, len(offs) - 1))
            o += (8 if isz == 2 else 16) + isz
        else:
            raise BadModel(f"a face has {k} corners")
    r.p = p
    sections = []
    for _ in range(r.i32()):
        lower, upper = r.i32(), r.i32()
        r.skip(12)
        tex = r.i16()
        r.skip(4)
        if r.i32() == -1:
            r.z()
        if v >= 36:
            r.skip(4 * r.i32())
            if v >= 67 and r.i32() >= 1:
                r.skip(44)
        else:
            r.skip(4)
        sections.append((lower, upper, tex))
    for _ in range(r.i32()):                 # named selections
        r.z()
        r.carray(isz)
        r.skip(5)
        r.carray(4)
        r.carray(isz)
        r.compressed(r.i32())
    for _ in range(r.i32()):                 # named properties
        r.z()
        r.z()
    for _ in range(r.i32()):                 # animation frames
        r.skip(4)
        r.skip(12 * r.i32())
    r.skip(13)
    r.skip(4)
    if v >= 50:
        r.condensed(4)
    _uv_set(r, v)
    for _ in range(max(0, r.i32() - 1)):
        _uv_set(r, v)
    raw, n = r.carray(12)
    pts = np.frombuffer(raw, dtype="<f4", count=n * 3).reshape(n, 3).copy()
    face_tex = np.full(len(offs), -1, np.int32)
    marker = np.zeros(len(offs), bool)
    offs_a = np.asarray(offs, np.int64)
    for i, (lower, upper, tex) in enumerate(sections):
        inside = (offs_a >= lower) & (offs_a < upper)
        face_tex[inside] = tex
        if i in proxy_sections:
            marker[inside] = True            # a proxy's marker triangle is not part of the visible shape
    if tris:
        t = np.asarray(tris, np.int64)
        if int(t[:, :3].max()) >= n:
            raise BadModel("a face uses a point that does not exist")
        t = t[~marker[t[:, 3]]]
        return pts, t[:, :3].astype("<u4"), face_tex[t[:, 3]], textures
    return pts, np.zeros((0, 3), "<u4"), np.zeros(0, np.int32), textures


def header(data):
    """(version, [resolutions], reader placed after the header, lod start addresses)."""
    if data[:4] != b"ODOL":
        raise BadModel("not a packed model")
    v = struct.unpack_from("<i", data, 4)[0]
    if not MIN_VERSION <= v <= MAX_VERSION:
        raise BadModel(f"packed model version {v} is not supported")
    r = _R(data, 8, v)
    if v >= 59:
        r.u32()
    if v >= 58:
        r.z()
    n = r.i32()
    if not 0 < n <= 64:
        raise BadModel(f"bad level-of-detail count {n}")
    res = [r.f32() for _ in range(n)]
    _model_info(r, v, n)
    if r.u8():
        _skip_animations(r, v)
    starts = [r.u32() for _ in range(n)]
    return v, res, starts


def as_building(data):
    """A model the game should treat as a building when it is part of a map, or None when it already is one (or
    cannot be read). A model says near its start what kind of thing it is. Left empty, the game draws it on a map
    as a plain shape and leaves out the models attached to it; "house" makes it put them together, as it does
    when the object is placed by hand. The word is slipped in and the addresses that follow are moved along."""
    try:
        v = struct.unpack_from("<i", data, 4)[0]
        if data[:4] != b"ODOL" or not MIN_VERSION <= v <= MAX_VERSION:
            return None
        r = _R(data, 8, v)
        if v >= 59:
            r.u32()
        if v >= 58:
            r.z()
        n = r.i32()
        if not 0 < n <= 64:
            return None
        r.skip(4 * n)
        seen, plain = [], r.z

        def z():
            at = r.p
            s = plain()
            seen.append((at, s))
            return s
        r.z = z
        _model_info(r, v, n)
        r.z = plain
        if len(seen) < 2:
            return None
        at, kind = seen[-2]                   # the kind of thing, then how it breaks
        if kind != "" or data[at] != 0:
            return None
        if r.u8():
            _skip_animations(r, v)
        table = r.p
        addr = list(struct.unpack_from(f"<{2 * n}I", data, table))
        if any(a > len(data) or a <= table for a in addr) or max(addr) != len(data):
            return None
        word = b"house"
        out = bytearray(data[:at] + word + data[at:])
        struct.pack_into(f"<{2 * n}I", out, table + len(word), *[a + len(word) for a in addr])
        return bytes(out)
    except (BadModel, struct.error, IndexError, ValueError):
        return None


def read_shape(data, max_faces=2500):
    """The shape to draw: the most detailed visual level that stays under max_faces triangles (so a town of
    thousands of objects stays smooth), else the simplest one. Returns (points, triangles, texture index per
    triangle, texture names, version). Raises BadModel when the file cannot be read."""
    v, res, starts = header(data)
    visual = [i for i, x in enumerate(res) if x < 900.0]
    order = sorted(visual, key=lambda i: -res[i]) if visual else list(range(len(res)))   # simplest first
    best, err = None, None
    for i in order:
        if starts[i] >= len(data):
            continue
        try:
            got = _lod(_R(data, starts[i], v), v)
        except (BadModel, struct.error, IndexError, ValueError) as e:
            err = e
            continue
        if len(got[1]) == 0:
            continue
        if best is None or len(got[1]) <= max_faces:
            best = got
        if len(got[1]) > max_faces or not visual:
            break
    if best is None:
        raise BadModel(str(err) if err else "no drawable level of detail")
    return best + (v,)


def paa_average(path):
    """A texture's average colour (r, g, b) from its header, or None."""
    try:
        with open(path, "rb") as f:
            d = f.read(256)
    except OSError:
        return None
    i = d.find(b"GGATCGVA")
    if i < 0 or i + 16 > len(d):
        return None
    b, g, r_, _a = d[i + 12], d[i + 13], d[i + 14], d[i + 15]
    return int(r_), int(g), int(b)
