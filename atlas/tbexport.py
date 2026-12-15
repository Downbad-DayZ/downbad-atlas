"""Terrain Builder export: every object of a built map as Terrain Builder import files, one per kind (trees, bushes,
rocks, roads, water, other), plus a template library per kind listing the models those files use, so the map can be
opened and edited in Terrain Builder (DayZ Tools) next to the heightmap, satellite image and mask Atlas saves.

Import file lines are Terrain Builder's text format:
    "template name";X;Y;yaw;pitch;roll;scale;relative height;
X is shifted by 200000 (the easting the heightmap.asc file uses), Y is the map's north-south position. The relative
height is how far the model's own origin sits above (or below) the ground under it.
"""
import math
import os
import time

import numpy as np

EASTING = 200000.0

KINDS = (("trees", ("\\tree\\", "\\plants_takistan\\tree", "palm")), ("bushes", ("\\bush\\",)),
         ("rocks", ("rocks", "\\rock_", "stone")), ("roads", ("\\roads\\",)), ("water", ("\\water", "pond", "stream")))


def kind_of(path):
    p = path.lower()
    for k, keys in KINDS:
        if any(s in p for s in keys):
            return k
    return "other"


def _angles(m):
    """Yaw (clockwise from north), pitch and roll in degrees, and scale, from an object's matrix (side, up, forward,
    position)."""
    side, up, fwd = np.asarray(m[0:3], float), np.asarray(m[3:6], float), np.asarray(m[6:9], float)
    sc = float(np.linalg.norm(side)) or 1.0
    side, up, fwd = side / sc, up / (np.linalg.norm(up) or 1.0), fwd / (np.linalg.norm(fwd) or 1.0)
    yaw = math.degrees(math.atan2(fwd[0], fwd[2])) % 360.0
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd[1]))))
    roll = math.degrees(math.atan2(-side[1], up[1]))
    return yaw, pitch, roll, sc


def _ground(h, size_m, x, z):
    n = h.shape[0]
    c = size_m / n
    u = min(max(x / c - 0.5, 0), n - 1.001)
    v = min(max((size_m - z) / c - 0.5, 0), n - 1.001)
    i, j = int(u), int(v)
    fu, fv = u - i, v - j
    return float(h[j, i] * (1 - fu) * (1 - fv) + h[j, i + 1] * fu * (1 - fv) + h[j + 1, i] * (1 - fu) * fv + h[j + 1, i + 1] * fu * fv)


def _template_xml(name, path, model, fill):
    mn, mx = model.get("min", [0, 0, 0]), model.get("max", [0, 0, 0])
    cx, cy, cz = ((a + b) / 2 for a, b in zip(mn, mx))
    rad = 0.5 * math.sqrt(sum((b - a) ** 2 for a, b in zip(mn, mx)))
    return ("    <Template>\n"
            f"        <Name>{name}</Name>\n        <File>{path}</File>\n        <Date>{time.strftime('%m/%d/%y %H:%M:%S')}</Date>\n"
            "        <Archive></Archive>\n"
            f"        <Fill>{fill}</Fill>\n        <Outline>-16777216</Outline>\n        <Scale>1.000000</Scale>\n        <Hash>0</Hash>\n"
            "        <ScaleRandMin>0.000000</ScaleRandMin>\n        <ScaleRandMax>0.000000</ScaleRandMax>\n"
            "        <YawRandMin>0.000000</YawRandMin>\n        <YawRandMax>0.000000</YawRandMax>\n"
            "        <RollRandMin>0.000000</RollRandMin>\n        <RollRandMax>0.000000</RollRandMax>\n"
            "        <PitchRandMin>0.000000</PitchRandMin>\n        <PitchRandMax>0.000000</PitchRandMax>\n"
            "        <ScaleRandMinPerc>0.000000</ScaleRandMinPerc>\n        <ScaleRandMaxPerc>0.000000</ScaleRandMaxPerc>\n"
            "        <TexLLU>0.000000</TexLLU>\n        <TexLLV>0.000000</TexLLV>\n        <TexURU>1.000000</TexURU>\n        <TexURV>1.000000</TexURV>\n"
            f"        <BBRadius>{rad:.6f}</BBRadius>\n        <BBHScale>1.000000</BBHScale>\n        <AutoCenter>0</AutoCenter>\n"
            "        <XShift>0.000000</XShift>\n        <YShift>0.000000</YShift>\n        <ZShift>0.000000</ZShift>\n        <Height>0.000000</Height>\n"
            f"        <BoundingMin X=\"{mn[0]:.6f}\" Y=\"{mn[2]:.6f}\" Z=\"{mn[1]:.6f}\" />\n"
            f"        <BoundingMax X=\"{mx[0]:.6f}\" Y=\"{mx[2]:.6f}\" Z=\"{mx[1]:.6f}\" />\n"
            f"        <BoundingCenter X=\"{cx:.6f}\" Y=\"{cz:.6f}\" Z=\"{cy:.6f}\" />\n"
            "        <Placement></Placement>\n    </Template>\n")


FILLS = {"trees": -16744448, "bushes": -8355840, "rocks": -8355712, "roads": -4144960, "water": -16776961, "other": -32768}


def write(d_src, h, size_m, objects, library, log=print):
    """Writes source/terrain_builder/objects_<kind>.txt and source/terrain_builder/<map>_<kind>.tml."""
    out = os.path.join(d_src, "terrain_builder")
    os.makedirs(out, exist_ok=True)
    by_path = {str(m.get("p", "")).lower(): m for m in (library.get("models") or [])} if isinstance(library, dict) else {}
    files, used = {}, {}
    counts = {}
    try:
        for m, path in objects:
            p = str(path)
            k = kind_of(p)
            name = os.path.splitext(p.replace("\\", "/").split("/")[-1])[0]
            x, y, z = float(m[9]), float(m[10]), float(m[11])
            yaw, pitch, roll, sc = _angles(m)
            mdl = by_path.get(p.lower()) or {}
            cy = ((mdl.get("min") or [0, 0, 0])[1] + (mdl.get("max") or [0, 0, 0])[1]) / 2.0
            rel = y - cy * sc - _ground(h, size_m, x, z)
            f = files.get(k)
            if f is None:
                f = files[k] = open(os.path.join(out, f"objects_{k}.txt"), "w", newline="\r\n")
            f.write(f"\"{name}\";{x + EASTING:.3f};{z:.3f};{yaw:.3f};{pitch:.3f};{roll:.3f};{sc:.4f};{rel:.3f};\n")
            counts[k] = counts.get(k, 0) + 1
            used.setdefault(k, {}).setdefault(name, (p, mdl))
    finally:
        for f in files.values():
            f.close()
    for k, models in used.items():
        with open(os.path.join(out, f"atlas_{k}.tml"), "w", newline="\r\n") as f:
            f.write(f"<?xml version=\"1.0\" ?>\n<Library name=\"atlas_{k}\" shape=\"rectangle\" default_fill=\"{FILLS[k]}\" "
                    "default_outline=\"-16777216\" tex=\"0\">\n")
            for name, (p, mdl) in sorted(models.items()):
                f.write(_template_xml(name, p, mdl, FILLS[k]))
            f.write("</Library>\n")
    log("Terrain Builder files: " + ", ".join(f"{v:,} {k}" for k, v in sorted(counts.items())) + f" in {out}")
    return out
