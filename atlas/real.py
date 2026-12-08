"""Real-world terrain. Downloads the true elevation and a satellite photo of a chosen square of the Earth.

Elevation: Mapzen/AWS "Terrain Tiles" (public, no key). Decoding: metres = R*256 + G + B/256 - 32768.
Imagery:   Sentinel-2 cloudless 2016 by EOX IT Services GmbH (CC BY 4.0, contains modified Copernicus
           Sentinel data 2016 & 2017). Credit that line if you publish a map made with it.
Tiles are cached in the cache folder next to the app, so a square is only downloaded once."""
import io
import math
import os
import urllib.request
import numpy as np
from PIL import Image
from . import appdirs as _dirs

APP_DIR = _dirs.DATA_DIR
DEM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
IMG_URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"
CREDIT = "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016 & 2017)"


def _tile(url, kind, z, x, y):
    d = os.path.join(APP_DIR, "cache", kind, str(z), str(x))
    path = os.path.join(d, f"{y}.bin")
    if os.path.isfile(path) and os.path.getsize(path) > 100:
        with open(path, "rb") as f:
            return f.read()
    req = urllib.request.Request(url.format(z=z, x=x, y=y), headers={"User-Agent": "DownBadAtlas/1.0 (map building tool)"})
    with urllib.request.urlopen(req, timeout=40) as r:
        data = r.read()
    os.makedirs(d, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return data


def _frame(lat, lon, size_m, z):
    """Pixel box of the square in the world tile grid at zoom z: (x0, y0, x1, y1) as floats."""
    n = 256 * 2 ** z
    cx = (lon + 180.0) / 360.0 * n
    s = math.sin(math.radians(lat))
    cy = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    ground_per_px = 40075016.686 * math.cos(math.radians(lat)) / n
    half = size_m / 2.0 / ground_per_px
    return cx - half, cy - half, cx + half, cy + half, ground_per_px


def _mosaic(url, kind, lat, lon, size_m, z, mode, log):
    x0, y0, x1, y1, gpp = _frame(lat, lon, size_m, z)
    tx0, ty0, tx1, ty1 = int(math.floor(x0 / 256)), int(math.floor(y0 / 256)), int(math.floor(x1 / 256)), int(math.floor(y1 / 256))
    count = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
    if count > 400:
        raise RuntimeError("That area needs too many tiles. Pick a smaller map size.")
    big = Image.new(mode, ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    lim = 2 ** z
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            if not 0 <= ty < lim:
                continue
            im = Image.open(io.BytesIO(_tile(url, kind, z, tx % lim, ty))).convert(mode)
            big.paste(im.resize((256, 256)) if im.size != (256, 256) else im, ((tx - tx0) * 256, (ty - ty0) * 256))
    return big, (x0 - tx0 * 256, y0 - ty0 * 256, x1 - tx0 * 256, y1 - ty0 * 256), gpp


def heights(spec, log=print):
    """n x n heights in metres, row 0 = north, for the square chosen on the world map."""
    r = spec["terrain"]["real"]
    lat, lon, n, size_m = float(r["lat"]), float(r["lon"]), int(spec["grid"]), int(spec["size_m"])
    z = 13 if abs(lat) < 60 else 12
    try:
        big, box, gpp = _mosaic(DEM_URL, "dem", lat, lon, size_m, z, "RGB", log)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Could not download the elevation for this area ({e}). Check the internet connection and try again.")
    a = np.asarray(big, dtype=np.float32)
    elev = a[..., 0] * 256.0 + a[..., 1] + a[..., 2] / 256.0 - 32768.0
    h = np.asarray(Image.fromarray(elev, "F").resize((n, n), Image.BICUBIC, box=box), dtype=np.float32).copy()
    from .noise import fbm, blur
    h = 0.5 * h + 0.5 * blur(h, 1, 1)  # the source data is coarser than the game grid: remove its stair-steps
    sea = float((h <= 0).mean())
    note = ""
    if sea < 0.005:
        drop = float(h.min()) - 8.0
        h -= drop
        note = f" No sea in this square, so the ground was lowered by {drop:.0f} m to bring its lowest point near sea level."
    h += (fbm(n, beta=1.6, seed=int(spec.get("seed", 1)) + 5) - 0.5) * 1.2 * (h > 1.0)  # fine detail the data cannot hold
    h = np.where(np.abs(h) < 0.25, np.where(h >= 0, 0.35, -0.35), h).astype(np.float32)
    log(f"Real terrain at {lat:.4f}, {lon:.4f}: source detail about {gpp:.0f} m, land {100 * float((h > 0).mean()):.0f}%, "
        f"highest point {h.max():.0f} m.{note}")
    return h


def imagery(spec, px, log=print):
    """px x px RGB photo of the same square, row 0 = north. Returns None (and says why) if it cannot be fetched."""
    r = spec["terrain"]["real"]
    lat, lon, size_m = float(r["lat"]), float(r["lon"]), int(spec["size_m"])
    z = 14 if px > 1100 else 12
    try:
        big, box, gpp = _mosaic(IMG_URL, "img", lat, lon, size_m, z, "RGB", log)
    except Exception as e:
        log(f"Note: the satellite photo for this area could not be downloaded ({e}). Painted colours were used instead.")
        return None
    return np.asarray(big.resize((px, px), Image.BICUBIC, box=box), dtype=np.uint8)
