"""Reads a mod's compiled settings file (config.bin) and writes classes back out as plain text.

Mods describe each placeable object in a settings class: which model it uses, its doors, its moving parts and the
pose those parts rest in. When Atlas carries a mod's models inside the map's own mod, those classes have to come
along too, or a model with moving parts shows up in pieces. This module reads the compiled form and can write a
class, with everything it inherits inside the same file folded in, as text the game reads directly."""
import struct


import re

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class BadConfig(Exception):
    pass


class Cls(dict):
    """One settings class: name -> value, in file order. Values are str, int, float, list, or another Cls."""
    def __init__(self, parent=""):
        super().__init__()
        self.parent = parent
        self.externs = []      # classes only named here ("class X;"): they live in the game or another mod
        self.deleted = []


def _z(d, o):
    e = d.index(b"\0", o)
    return d[o:e].decode("latin-1"), e + 1


def _cint(d, o):
    v, shift = 0, 0
    while True:
        b = d[o]
        o += 1
        v |= (b & 0x7F) << shift
        if b < 0x80:
            return v, o
        shift += 7


def _value(d, o, kind):
    if kind in (0, 4):                      # text, or a name standing for a value
        return _z(d, o)
    if kind == 1:
        return struct.unpack_from("<f", d, o)[0], o + 4
    if kind == 2:
        return struct.unpack_from("<i", d, o)[0], o + 4
    if kind == 6:
        return struct.unpack_from("<q", d, o)[0], o + 8
    raise BadConfig(f"unknown value kind {kind}")


def _array(d, o):
    n, o = _cint(d, o)
    out = []
    for _ in range(n):
        kind = d[o]
        o += 1
        if kind == 3:
            v, o = _array(d, o)
        else:
            v, o = _value(d, o, kind)
        out.append(v)
    return out, o


def _body(d, o, depth=0):
    if depth > 40:
        raise BadConfig("classes nested too deep")
    parent, o = _z(d, o)
    n, o = _cint(d, o)
    c = Cls(parent)
    for _ in range(n):
        t = d[o]
        o += 1
        if t == 0:
            name, o = _z(d, o)
            at, = struct.unpack_from("<I", d, o)
            o += 4
            c[name] = _body(d, at, depth + 1)
        elif t == 1:
            kind = d[o]
            name, o = _z(d, o + 1)
            c[name], o = _value(d, o, kind)
        elif t == 2:
            name, o = _z(d, o)
            c[name], o = _array(d, o)
        elif t == 3:
            name, o = _z(d, o)
            c.externs.append(name)
        elif t == 4:
            name, o = _z(d, o)
            c.deleted.append(name)
        elif t == 5:
            name, o = _z(d, o + 4)
            c[name], o = _array(d, o)
        else:
            raise BadConfig(f"unknown entry kind {t}")
    return c


def read(data):
    """The whole file as nested classes. Raises BadConfig when it is not a compiled settings file."""
    if data[:4] != b"\0raP":
        raise BadConfig("not a compiled settings file")
    try:
        return _body(data, 16)
    except (IndexError, ValueError, struct.error) as e:
        raise BadConfig(str(e) or "cut short")


def find(c, name):
    """A direct child class by name, ignoring upper and lower case."""
    low = name.lower()
    for k, v in c.items():
        if isinstance(v, Cls) and k.lower() == low:
            return v
    return None


def flatten(scope, name, seen=()):
    """The class `name` inside `scope` with everything it inherits from other classes in the same scope folded
    in. Returns (class, name of the first parent that is not defined here) - that parent lives in the game."""
    c = find(scope, name)
    if c is None:
        return None, name
    out = Cls("")
    base = ""
    if c.parent and c.parent.lower() not in {s.lower() for s in seen} and c.parent.lower() != name.lower():
        up, base = flatten(scope, c.parent, seen + (name,))
        if up is not None:
            for k, v in up.items():
                out[k] = v
    else:
        base = c.parent
    for k, v in c.items():
        key = next((x for x in out if x.lower() == k.lower()), None)
        if isinstance(v, Cls) and key is not None and isinstance(out[key], Cls):
            out[key] = _merge(out[key], v)
        else:
            if key is not None:
                del out[key]
            out[k] = v
    return out, base


def _merge(a, b):
    """Class b laid over class a (b wins), going into classes both have."""
    out = Cls("")
    for k, v in a.items():
        out[k] = v
    for k, v in b.items():
        key = next((x for x in out if x.lower() == k.lower()), None)
        if isinstance(v, Cls) and key is not None and isinstance(out[key], Cls):
            out[key] = _merge(out[key], v)
        else:
            if key is not None:
                del out[key]
            out[k] = v
    return out


def _lit(v):
    if isinstance(v, str):
        return '"' + v.replace('"', '""').replace("\r", " ").replace("\n", " ") + '"'
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return "0"
        s = f"{v:.6f}".rstrip("0").rstrip(".")
        return s if s not in ("", "-") else "0"
    if isinstance(v, list):
        return "{" + ", ".join(_lit(x) for x in v) + "}"
    return str(int(v))


def text(name, c, parent="", indent=1):
    """The class as settings text. Classes inside it that inherit from something are written without the parent,
    since everything inherited inside the file has already been folded in."""
    pad = "\t" * indent
    lines = [f"{pad}class {name}{': ' + parent if parent else ''}", pad + "{"]
    for k, v in c.items():
        if not _NAME.fullmatch(k):
            continue                         # not something a settings file can hold: leave it out
        if isinstance(v, Cls):
            lines.append(text(k, v, "", indent + 1))
        elif isinstance(v, list):
            lines.append(f"{pad}\t{k}[] = {_lit(v)};")
        else:
            lines.append(f"{pad}\t{k} = {_lit(v)};")
    lines.append(pad + "};")
    return "\n".join(lines)
