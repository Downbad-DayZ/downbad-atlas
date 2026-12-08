"""Unpacks a mod's PBO files onto the work drive so the asset scanner and the map build can read its models.

Only for mods you own or have the right to unpack. Existing files are never overwritten, so source
copies already on the work drive are safe. Game data (P:\\DZ) is never touched."""
import os
import struct

CPRS = 0x43707273
MODEL_EXT = (".p3d", ".rvmat", ".bin", ".cpp", ".cfg", ".hpp", ".paa")
LIGHT_EXT = (".p3d", ".rvmat", ".bin", ".cpp", ".cfg", ".hpp")


def lzss(data, out_len):
    """Bohemia's LZSS. Returns bytes, or None if the stream or its checksum is bad."""
    out = bytearray()
    i, n = 0, len(data)
    try:
        while len(out) < out_len:
            flags = data[i]; i += 1
            for bit in range(8):
                if len(out) >= out_len:
                    break
                if flags & (1 << bit):
                    out.append(data[i]); i += 1
                else:
                    b1, b2 = data[i], data[i + 1]; i += 2
                    rpos = len(out) - (b1 | ((b2 & 0xF0) << 4))
                    rlen = (b2 & 0x0F) + 3
                    for k in range(rlen):
                        if len(out) >= out_len:
                            break
                        p = rpos + k
                        out.append(out[p] if p >= 0 else 0x20)
        if i + 4 <= n:
            want, = struct.unpack_from("<I", data, i)
            if (sum(out) & 0xFFFFFFFF) != want:
                return None
    except IndexError:
        return None
    return bytes(out)


def read_header(f):
    def cstr():
        b = bytearray()
        while True:
            c = f.read(1)
            if not c or c == b"\0":
                return bytes(b)
            b += c
    props, entries = {}, []
    while True:
        name = cstr()
        raw = f.read(20)
        if len(raw) < 20:
            break
        packing, orig, res, ts, size = struct.unpack("<5I", raw)
        if name == b"" and packing == 0x56657273 and not entries:
            while True:
                k = cstr()
                if k == b"":
                    break
                props[k.decode("latin-1").lower()] = cstr().decode("latin-1")
            continue
        if name == b"":
            break
        entries.append((name.decode("latin-1"), packing, orig, size))
    return props, entries, f.tell()


def find_pbos(path):
    path = path.strip().strip('"')
    if os.path.isfile(path) and path.lower().endswith(".pbo"):
        return [path]
    found = []
    if os.path.isdir(path):
        for dirpath, _, files in os.walk(path):
            for fn in files:
                if fn.lower().endswith(".pbo"):
                    found.append(os.path.join(dirpath, fn))
    return sorted(found)


def unpack(path, work_drive, everything=False, log=print, progress=lambda f: None):
    """Returns dict(folders=[top-level folders created or used], written, skipped, failed)."""
    pbos = find_pbos(path)
    if not pbos:
        raise RuntimeError(f"No .pbo files found at {path}")
    wd = os.path.abspath(work_drive)
    exts = MODEL_EXT if everything else LIGHT_EXT
    tops, written, skipped, failed, models = set(), 0, 0, 0, 0
    for n, pbo in enumerate(pbos):
        try:
            with open(pbo, "rb") as f:
                props, entries, data_start = read_header(f)
                prefix = (props.get("prefix") or os.path.splitext(os.path.basename(pbo))[0]).strip("\\/")
                parts = [p for p in prefix.replace("/", "\\").split("\\") if p]
                if not parts or any(p in ("..", ".") or ":" in p for p in parts):
                    log(f"Skipped {os.path.basename(pbo)}: unusable prefix '{prefix}'")
                    continue
                if parts[0].lower() in ("dz", "core", "bin", "gui", "scripts", "graphics", "system", "languagecore"):
                    log(f"Skipped {os.path.basename(pbo)}: it would unpack into game data ({parts[0]})")
                    continue
                offset = data_start
                got = 0
                for name, packing, orig, size in entries:
                    here = offset
                    offset += size
                    low = name.lower()
                    if not everything and not low.endswith(exts):
                        continue
                    rel = [p for p in name.replace("/", "\\").split("\\") if p]
                    if not rel or any(p in ("..", ".") or ":" in p for p in rel):
                        continue
                    dest = os.path.join(wd, *parts, *rel)
                    if os.path.commonpath([wd, os.path.abspath(dest)]) != wd:
                        continue
                    if os.path.exists(dest):
                        skipped += 1
                        continue
                    f.seek(here)
                    blob = f.read(size)
                    if packing == CPRS and orig and orig != size:
                        blob = lzss(blob, orig)
                        if blob is None:
                            failed += 1
                            continue
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest, "wb") as o:
                        o.write(blob)
                    written += 1; got += 1
                    if low.endswith(".p3d"):
                        models += 1
                tops.add(os.path.join(wd, parts[0]))
                log(f"{os.path.basename(pbo)} -> {prefix}  ({got} files)")
        except (OSError, struct.error) as e:
            log(f"Could not read {os.path.basename(pbo)}: {e}")
            failed += 1
        progress((n + 1) / len(pbos))
    log(f"Unpacked {written} files ({models} models) from {len(pbos)} PBO(s); {skipped} already existed and were left alone"
        + (f"; {failed} could not be read" if failed else ""))
    return dict(folders=sorted(tops), written=written, skipped=skipped, failed=failed, models=models)


def installed_mods(game):
    """Mods in the game's !Workshop folder and in Steam's own workshop download folder
    (new subscriptions land there first; !Workshop only updates when the DayZ Launcher runs)."""
    import re
    out, seen = [], set()

    def add(name, full):
        try:
            real = os.path.normcase(os.path.realpath(full))
            if real in seen or not os.path.isdir(full):
                return
            n = len(find_pbos(full))
        except OSError:
            return
        if n:
            seen.add(real)
            out.append(dict(name=name, path=full, pbos=n))

    ws = os.path.join(game, "!Workshop")
    if os.path.isdir(ws):
        for name in sorted(os.listdir(ws), key=str.lower):
            if name.startswith("@"):
                add(name, os.path.join(ws, name))
    content = os.path.normpath(os.path.join(game, "..", "..", "workshop", "content", "221100"))
    if os.path.isdir(content):
        for wid in sorted(os.listdir(content)):
            full = os.path.join(content, wid)
            label = wid
            try:
                with open(os.path.join(full, "meta.cpp"), encoding="utf-8", errors="ignore") as f:
                    m = re.search(r'name\s*=\s*"([^"]*)"', f.read())
                if m and m.group(1).strip():
                    label = "@" + m.group(1).strip()
            except OSError:
                pass
            add(f"{label}  (new download, {wid})" if label != wid else f"Workshop item {wid}", full)
    return out


def mods_providing(addons, game):
    """Which installed mods contain the given addon prefixes (top folder names, lowercase).
    Returns ({prefix: mod dict}, [prefixes nobody provides])."""
    want = {a.lower() for a in addons}
    found = {}
    for mod in installed_mods(game):
        if not (want - set(found)):
            break
        for pbo in find_pbos(mod["path"]):
            try:
                with open(pbo, "rb") as f:
                    props, _, _ = read_header(f)
            except (OSError, struct.error):
                continue
            prefix = (props.get("prefix") or os.path.splitext(os.path.basename(pbo))[0]).strip("\\/")
            top = prefix.replace("/", "\\").split("\\")[0].lower()
            if top in want and top not in found:
                found[top] = mod
    return found, sorted(want - set(found))


def extract_worlds(path, out_dir, log=print):
    """Pulls packed world files (.wrp) out of a mod folder or a single .pbo. Returns the paths written."""
    out = []
    for pbo in find_pbos(path):
        try:
            with open(pbo, "rb") as f:
                props, entries, data_at = read_header(f)
                pos = data_at
                for name, packing, orig, size in entries:
                    if name.lower().endswith(".wrp") and size > 1024:
                        f.seek(pos)
                        raw = f.read(size)
                        if packing == 0x43707273 and orig and orig != size:
                            raw = lzss(raw, orig)
                        os.makedirs(out_dir, exist_ok=True)
                        target = os.path.join(out_dir, os.path.basename(name.replace("\\", "/")))
                        with open(target, "wb") as o:
                            o.write(raw)
                        out.append(target)
                        log(f"Found world file {os.path.basename(target)} in {os.path.basename(pbo)}")
                    pos += size
        except (OSError, struct.error, ValueError, IndexError) as e:
            log(f"Skipped {os.path.basename(pbo)}: {e}")
    return out


def bundle_files(mod_path, folders, out_pbo, out_prefix, log=print):
    """Copies the files under the given game folders (for example jungle\\trees\\data) out of a mod's packed
    files into one new packed file of our own, so the map can ship them itself. Returns how many were copied."""
    import hashlib
    import time
    want = [f.lower().replace("/", "\\").strip("\\") + "\\" for f in folders]
    root = out_prefix.lower().strip("\\") + "\\"
    items = {}   # path inside the new file -> (source pbo, offset, stored size, packing, real size)
    for pbo in find_pbos(mod_path):
        try:
            with open(pbo, "rb") as f:
                props, entries, data_at = read_header(f)
        except (OSError, struct.error):
            continue
        prefix = (props.get("prefix") or os.path.splitext(os.path.basename(pbo))[0]).replace("/", "\\").strip("\\")
        pos = data_at
        for name, packing, orig, size in entries:
            full = (prefix + "\\" + name.replace("/", "\\")).lower()
            if size and full.startswith(root) and any(full.startswith(w) for w in want):
                items.setdefault(full[len(root):], (pbo, pos, size, packing, orig))
            pos += size
    if not items:
        return 0
    return _write_pbo(out_pbo, out_prefix, items)


def _read_entry(src):
    pbo, pos, size, packing, orig = src
    with open(pbo, "rb") as f:
        f.seek(pos)
        raw = f.read(size)
    return lzss(raw, orig) if packing == 0x43707273 and orig and orig != size else raw


def _write_pbo(out_pbo, out_prefix, items, blobs=None):
    """items: {path inside the file: (source pbo, offset, stored size, packing, real size)}."""
    import hashlib
    import time
    names = sorted(items)
    blobs = dict(blobs or {})
    for n in names:   # compressed entries are unpacked now, so their real size is known for the header
        pbo, pos, size, packing, orig = items[n]
        if n not in blobs and packing == 0x43707273 and orig and orig != size:
            blobs[n] = _read_entry(items[n])
    sha = hashlib.sha1()
    os.makedirs(os.path.dirname(out_pbo), exist_ok=True)
    tmp = out_pbo + ".part"
    with open(tmp, "wb") as out:
        def put(b):
            out.write(b)
            sha.update(b)
        put(b"\0" + struct.pack("<5I", 0x56657273, 0, 0, 0, 0) + b"prefix\0" + out_prefix.strip("\\").encode("latin-1") + b"\0\0")
        now = int(time.time())
        for n in names:
            size = len(blobs[n]) if n in blobs else items[n][2]
            put(n.encode("latin-1") + b"\0" + struct.pack("<5I", 0, size, 0, now, size))
        put(b"\0" + struct.pack("<5I", 0, 0, 0, 0, 0))
        for n in names:
            if n in blobs:
                put(blobs[n])
                continue
            pbo, pos, size, _, _ = items[n]
            with open(pbo, "rb") as f:
                f.seek(pos)
                left = size
                while left > 0:
                    chunk = f.read(min(left, 1 << 22))
                    if not chunk:
                        break
                    put(chunk)
                    left -= len(chunk)
        out.write(b"\0" + sha.digest())
    os.replace(tmp, out_pbo)
    return len(names)


def brand_top(top):
    """A DownBad folder name of exactly the same length as the original top folder. The same length matters:
    the names sit inside compiled model files, where a longer or shorter name would corrupt the file."""
    import zlib
    top = top.lower()
    n, h = len(top), zlib.crc32(top.encode())

    def b36(v, k):
        out = ""
        for _ in range(k):
            out = "0123456789abcdefghijklmnopqrstuvwxyz"[v % 36] + out
            v //= 36
        return out
    if n >= 9:
        new = "downbad_" + b36(h, n - 8)
    elif n >= 4:
        new = "db" + b36(h, n - 2)
    elif n >= 2:
        new = "d" + b36(h, n - 1)
    else:
        return top
    return "d0"[:n] if new == "dz" else new


def bundle_models(models, game, addons_dir, cls, log=print, brand=False):
    """Makes the map carry its own copies of the mod models placed on it. Starting from those models, follows
    every texture, material and attached model they name, finds each file in the installed mods and packs them
    all into the map's own mod (one packed file per top folder). Game files (dz\\...) are left alone.
    Returns (number of files copied, [files that could not be found], [top folders now carried by the map])."""
    import re
    by_top, loaded, index = {}, set(), {}
    for mod in installed_mods(game):
        for pbo in find_pbos(mod["path"]):
            if os.path.normcase(os.path.abspath(pbo)).startswith(os.path.normcase(os.path.abspath(addons_dir))):
                continue
            try:
                with open(pbo, "rb") as f:
                    props, entries, data_at = read_header(f)
            except (OSError, struct.error):
                continue
            prefix = (props.get("prefix") or os.path.splitext(os.path.basename(pbo))[0]).replace("/", "\\").strip("\\").lower()
            by_top.setdefault(prefix.split("\\")[0], []).append((pbo, prefix, entries, data_at))

    def load(top):
        if top in loaded:
            return
        loaded.add(top)
        for pbo, prefix, entries, data_at in by_top.get(top, ()):
            pos = data_at
            for name, packing, orig, size in entries:
                if size:
                    index.setdefault(prefix + "\\" + name.replace("/", "\\").lower(), (pbo, pos, size, packing, orig))
                pos += size

    ref = re.compile(rb"[A-Za-z0-9_\-\\/. ]{2,180}\.(?:paa|rvmat|p3d)", re.I)
    need, missing, queue, seen = {}, [], [m.lower().lstrip("\\") for m in models], set()
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        top = path.split("\\")[0]
        if top == "dz" or "\\" not in path:
            continue
        load(top)
        src = index.get(path)
        if src is None:
            missing.append(path)
            continue
        need[path] = src
        if path.endswith((".p3d", ".rvmat")):
            try:
                data = _read_entry(src)
            except Exception:
                continue
            for m in ref.findall(data):
                r = m.decode("latin-1").replace("/", "\\").strip().lstrip("\\").lower()
                first, _, rest = r.partition("\\")
                if first not in by_top and first != "dz":   # stray characters stuck to the front of the name
                    cut = next((first[k:] for k in range(1, len(first)) if first[k:] in by_top or first[k:] == "dz"), None)
                    if cut is None:
                        continue
                    r = cut + "\\" + rest
                if r not in seen:
                    queue.append(r)
    # DownBad names for the top folders. Folders of placed models come first (the map file already uses their new
    # names); a folder whose new name would clash with another keeps its original name.
    rename = {}
    if brand:
        placed_tops = sorted({m.lower().lstrip("\\").split("\\")[0] for m in models})
        all_tops = placed_tops + sorted({p.split("\\")[0] for p in need} - set(placed_tops))
        for t in all_tops:
            new = brand_top(t)
            if new != t and new not in rename.values() and new not in by_top:
                rename[t] = new
            elif t in placed_tops and new != t:
                rename[t] = new   # already written into the map, so it has to be honoured

    def rewrite(m):
        raw = m.group(0)
        text = raw.decode("latin-1")
        lead = len(text) - len(text.lstrip("\\/ "))
        first = text[lead:].replace("/", "\\").split("\\")[0]
        low = first.lower()
        k = 0 if low in rename else next((i for i in range(1, len(low)) if low[i:] in rename), None)
        if k is None:
            return raw
        old_top = low[k:]
        a = lead + k
        return (text[:a] + rename[old_top] + text[a + len(old_top):]).encode("latin-1")

    tops, blobs = {}, {}
    for path, src in need.items():
        top, rel = path.split("\\", 1)
        new_top = rename.get(top, top)
        tops.setdefault(new_top, {})[rel] = src
        if rename and path.endswith((".p3d", ".rvmat")):
            data = _read_entry(src)
            changed = ref.sub(rewrite, data)
            if len(changed) != len(data):
                raise RuntimeError(f"renaming changed the size of {path}")
            blobs[(new_top, rel)] = changed
    total = 0
    for top, items in tops.items():
        total += _write_pbo(os.path.join(addons_dir, f"{cls}_x_{top}.pbo"), top, items,
                            {rel: b for (t, rel), b in blobs.items() if t == top})
    # a file named inside a model but found nowhere is usually a leftover name, so only real model misses matter
    placed = {x.lower().lstrip("\\") for x in models}
    lost_models = sorted(m for m in missing if m in placed)
    # textures a copied model names that no installed mod has: these are what show up plain grey in game
    lost_tex = sorted(m for m in missing if m.endswith(".paa") and m not in placed)
    return total, lost_models, sorted(tops), lost_tex

