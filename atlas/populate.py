"""Stage 2: turns the bare land into a populated draft. Lays road pieces, plants forests, and builds a
first-draft layout for every location, using models from the asset library.

Placement rules were checked against Bohemia's sample map:
- an object's stored position is its bounding-box centre, at ground height + centre height
- road pieces chain end to start exactly ("A R" in a name is an arc of A degrees at radius R, bending right)
"""
import math
import re
import numpy as np

SEASONS = ("_summer", "_winter", "_latefall", "_dark", "_frozen", "_xmas", "_spring", "_leafless")
BAD_WORDS = ("proxy", "_ruin", "ruin_", "_dam", "damaged", "_part", "wreck", "_burned", "_destroyed", "_interior",
             "_door", "_glass", "_lod", "test", "_old_", "_stump", "_cut", "_trail", "fallen", "ghost", "_nolc", "_snow", "_noivy")


class Catalog:
    def __init__(self, library):
        self.models = [m for m in library.get("models", []) if "min" in m]
        self.by_path = {m["p"]: m for m in self.models}
        self.by_stem = {}
        for m in self.models:
            self.by_stem.setdefault(m["p"].split("\\")[-1][:-4], m)

    @staticmethod
    def size(m):
        return (m["max"][0] - m["min"][0], m["max"][1] - m["min"][1], m["max"][2] - m["min"][2])

    @staticmethod
    def centre(m):
        return ((m["max"][0] + m["min"][0]) / 2, (m["max"][1] + m["min"][1]) / 2, (m["max"][2] + m["min"][2]) / 2)

    def find(self, pattern, root="dz\\structures\\", min_fp=0.0, max_fp=1e9, exclude=BAD_WORDS):
        """Models whose path matches the regex, under a root, with footprint (larger side) in range."""
        rx = re.compile(pattern)
        out = []
        for m in self.models:
            p = m["p"]
            if root and not p.startswith(root):
                continue
            stem = p.split("\\")[-1][:-4]
            if any(b in stem for b in exclude):
                continue
            if not rx.search(p):
                continue
            w, _, d = self.size(m)
            if min_fp <= max(w, d) <= max_fp and min(w, d) > 0.3:
                out.append(m)
        return out

    def trees(self, kinds, sizes="23", forest=True, season="_summer"):
        """Tree models for species name fragments, preferring the chosen season variant."""
        out = []
        for sp in kinds:
            rx = re.compile(rf"^t_{sp}e?_([123])([a-z]*)$")
            base, seasonal = [], []
            for stem, m in self.by_stem.items():
                if not m["p"].startswith("dz\\plants"):
                    continue
                s2 = stem
                tag = ""
                for se in SEASONS:
                    if s2.endswith(se):
                        s2, tag = s2[:-len(se)], se
                        break
                mm = rx.match(s2)
                if not mm or mm.group(1) not in sizes or any(b in stem for b in ("_cut", "_stump", "_trail", "_test", "xmas")):
                    continue
                shape = mm.group(2)[:1]
                if forest and shape not in ("f", "s"):
                    continue
                if (not forest) and shape not in ("s", "w"):
                    continue
                (seasonal if tag == season else base if tag == "" else []).append(m)
            out += seasonal if seasonal else base
        return out

    def bushes(self, season="_summer"):
        names = ("prunusspinosa", "rosacanina", "sambucusnigra", "corylusavellana", "crataeguslaevigata", "betulahumilis")
        out = []
        for sp in names:
            c = [m for s, m in self.by_stem.items() if s.startswith("b_" + sp) and m["p"].startswith("dz\\plants")]
            pref = [m for m in c if m["p"].endswith(season + ".p3d")]
            plain = [m for m in c if not any(m["p"].endswith(se + ".p3d") for se in SEASONS)]
            out += pref or plain
        return out


class Objects:
    """Accumulates placed objects. Rows: aside(3) up(3) dir(3) pos(3)."""

    def __init__(self, h, size_m):
        self.h = h
        self.n = h.shape[0]
        self.cell = size_m / self.n
        self.size_m = size_m
        self.mats = []
        self.names = []
        self.tags = []

    def ground(self, x, z):
        x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
        u = np.clip(x / self.cell, 0, self.n - 1.001)
        v = np.clip((self.n - 1) - z / self.cell, 0, self.n - 1.001)
        i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
        fu = u - i0; fv = v - j0
        h = self.h
        return ((h[j0, i0] * (1 - fu) + h[j0, i0 + 1] * fu) * (1 - fv)
                + (h[j0 + 1, i0] * (1 - fu) + h[j0 + 1, i0 + 1] * fu) * fv)

    def ground_true(self, x, z):
        """The land's height the way the game draws it: each square is two triangles, split from its south-east
        corner to its north-west one."""
        x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
        u = np.clip(x / self.cell, 0, self.n - 1.001)
        v = np.clip((self.n - 1) - z / self.cell, 0, self.n - 1.001)
        i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
        a = u - i0; b = 1.0 - (v - j0)                      # east and north fractions inside the square
        h = self.h
        sw, se, nw, ne = h[j0 + 1, i0], h[j0 + 1, i0 + 1], h[j0, i0], h[j0, i0 + 1]
        return np.where(a + b <= 1.0, sw + (se - sw) * a + (nw - sw) * b, ne + (nw - ne) * (1 - a) + (se - ne) * (1 - b))

    def ground_top(self, x, z):
        """The highest the ground can be at a point. The game draws each square of land as two triangles, and
        which way it splits a square is not known here, so this takes the higher of the smooth surface and both
        possible splits. Anything laid flat on the land (road pieces) must clear this or it vanishes into it."""
        x = np.asarray(x, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
        u = np.clip(x / self.cell, 0, self.n - 1.001)
        v = np.clip((self.n - 1) - z / self.cell, 0, self.n - 1.001)
        i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
        fu = u - i0; fv = v - j0
        a, b, c, d = self.h[j0, i0], self.h[j0, i0 + 1], self.h[j0 + 1, i0], self.h[j0 + 1, i0 + 1]
        smooth = (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv
        t1 = np.where(fu > fv, a + (b - a) * fu + (d - b) * fv, a + (c - a) * fv + (d - c) * fu)
        t2 = np.where(fu + fv < 1, a + (b - a) * fu + (c - a) * fv, d + (c - d) * (1 - fu) + (b - d) * (1 - fv))
        return np.maximum(smooth, np.maximum(t1, t2))

    def add(self, model, x, z, yaw_deg, scale=1.0, tag="", sink=0.0):
        """Place one model with its origin on the ground at (x, z). yaw is clockwise from north."""
        cx, cy, cz = Catalog.centre(model)
        t = math.radians(yaw_deg)
        ax, az = math.cos(t), -math.sin(t)
        dx, dz = math.sin(t), math.cos(t)
        px = x + (ax * cx + dx * cz) * scale
        pz = z + (az * cx + dz * cz) * scale
        py = float(self.ground(x, z)) + cy * scale - sink
        self.mats.append((ax * scale, 0.0, az * scale, 0.0, scale, 0.0, dx * scale, 0.0, dz * scale, px, py, pz))
        self.names.append(model["p"])
        self.tags.append(tag)

    def add_sloped(self, model, x, z, yaw_deg, x_end, z_end, lift=0.05, tag=""):
        """A flat piece (a stretch of road) laid from (x, z) towards (x_end, z_end). It is tipped to the rise or
        fall of the ground between its two ends, then raised just enough that no part of it is under the land:
        the ground is checked at a grid of points across the whole piece, so it cannot vanish into a bump."""
        cx, cy, cz = Catalog.centre(model)
        sx, _, sz = Catalog.size(model)
        t = math.radians(yaw_deg)
        h0, h1 = float(self.ground(x, z)), float(self.ground(x_end, z_end))
        run = max(math.hypot(x_end - x, z_end - z), 1.0)
        f = math.atan2(h1 - h0, run)
        fwd = np.array([math.sin(t) * math.cos(f), math.sin(f), math.cos(t) * math.cos(f)])
        side = np.array([math.cos(t), 0.0, -math.sin(t)])
        up = np.cross(fwd, side)
        pos = np.array([x, h0, z]) + side * cx + up * cy + fwd * cz      # the middle of the piece
        # sample the piece's own footprint: how far would the land poke through it anywhere?
        us = np.linspace(-sx / 2, sx / 2, 5)
        vs = np.linspace(-sz / 2, sz / 2, max(3, int(sz / 2.5) + 1))
        uu, vv = np.meshgrid(us, vs)
        pts = pos[None, None, :] + uu[..., None] * side + vv[..., None] * fwd
        poke = float((self.ground_top(pts[..., 0], pts[..., 2]) - pts[..., 1]).max())
        pos[1] += max(poke, 0.0) + lift
        self.mats.append(tuple(float(v) for v in np.concatenate([side, up, fwd, pos])))
        self.names.append(model["p"])
        self.tags.append(tag)

    def add_lying(self, model, x, z, yaw_deg, flip=False, scale=1.0, lift=0.15, drop_deg=1.5, tag=""):
        """Lay a standing tree down on the ground. Its foot stays at (x, z) and its crown ends up along yaw
        (clockwise from north), resting on the ground. A leaning or curved trunk is turned so the curve lies flat
        on the ground instead of arching into the air; flip chooses which way it curves."""
        cx, cy, cz = Catalog.centre(model)
        top = float(model["max"][1]) - 1.5
        # in the model: the line from the foot to the middle of the crown, and the plane the trunk bends in
        c = np.array([cx, max(top, 1.0), cz], dtype=np.float64)
        c /= np.linalg.norm(c)
        lean = np.array([cx, 0.0, cz])
        if np.linalg.norm(lean) < 0.25:
            lean = np.array([1.0, 0.0, 0.0])
        n = np.cross(c, lean)
        n /= np.linalg.norm(n)
        if flip:
            n = -n
        b = np.cross(c, n)
        # on the map: the crown direction (dipping a touch so the fronds rest on the sand), straight up, and the side
        t = math.radians(yaw_deg)
        reach = math.hypot(cx, cz, max(top, 1.0)) * scale            # foot to crown
        g0 = float(self.ground(x, z)) + lift
        g1 = float(self.ground(x + math.sin(t) * reach, z + math.cos(t) * reach))
        # follow the ground: the crown comes to rest a little into the sand wherever the beach rises or falls
        f = math.asin(float(np.clip((g0 - g1 + 0.35) / max(reach, 1.0), -0.35, 0.35))) + math.radians(drop_deg) * 0
        d = np.array([math.sin(t) * math.cos(f), -math.sin(f), math.cos(t) * math.cos(f)])
        side = np.array([math.cos(t), 0.0, -math.sin(t)])
        upw = np.cross(d, side)
        if upw[1] < 0:
            upw = -upw
        w3 = np.cross(d, upw)
        R = np.outer(d, c) + np.outer(upw, n) + np.outer(w3, b)       # turns model directions into map directions
        pos = np.array([x, float(self.ground(x, z)) + lift, z]) + R @ np.array([cx, cy, cz]) * scale
        row = tuple(float(v) for v in np.concatenate([R[:, 0] * scale, R[:, 1] * scale, R[:, 2] * scale, pos]))
        self.mats.append(row)
        self.names.append(model["p"])
        self.tags.append(tag)

    def add_many(self, model, xs, zs, yaws_deg, scales, tag="", sink=0.0):
        if len(xs) == 0:
            return
        if getattr(self, "banned", None) is not None and self.banned.search(model["p"].lower()):
            return                      # a kind of tree this map is not to have
        cx, cy, cz = Catalog.centre(model)
        t = np.radians(yaws_deg)
        ax, az, dx, dz = np.cos(t), -np.sin(t), np.sin(t), np.cos(t)
        px = xs + (ax * cx + dx * cz) * scales
        pz = zs + (az * cx + dz * cz) * scales
        py = self.ground(xs, zs) + cy * scales - sink
        zero = np.zeros_like(px)
        m = np.stack([ax * scales, zero, az * scales, zero, scales, zero, dx * scales, zero, dz * scales, px, py, pz], axis=1)
        self.mats.extend(map(tuple, m.astype(np.float32)))
        self.names.extend([model["p"]] * len(xs))
        self.tags.extend([tag] * len(xs))

    def count(self):
        return len(self.mats)


class Occupancy:
    """2 m grid of ground already taken by roads and buildings."""

    def __init__(self, size_m, res=2.0):
        self.res = res
        self.n = int(math.ceil(size_m / res))
        self.size_m = size_m
        self.g = np.zeros((self.n, self.n), dtype=bool)

    def _ix(self, x, z):
        return int(x / self.res), int((self.size_m - z) / self.res)

    def taken(self, x, z, r=0.0):
        i, j = self._ix(x, z)
        k = int(math.ceil(r / self.res))
        if i - k < 0 or j - k < 0 or i + k >= self.n or j + k >= self.n:
            return True
        return bool(self.g[j - k:j + k + 1, i - k:i + k + 1].any())

    def mark_disc(self, x, z, r):
        i, j = self._ix(x, z)
        k = int(math.ceil(r / self.res))
        j0, j1, i0, i1 = max(0, j - k), min(self.n, j + k + 1), max(0, i - k), min(self.n, i + k + 1)
        if j0 < j1 and i0 < i1:
            jj, ii = np.ogrid[j0:j1, i0:i1]
            self.g[j0:j1, i0:i1] |= ((jj - j) ** 2 + (ii - i) ** 2) * self.res ** 2 <= r * r

    def mark_rect(self, x, z, yaw_deg, w, d, margin=1.5):
        """Footprint w (across) x d (along heading) centred at x,z."""
        t = math.radians(yaw_deg)
        ax, az, dx, dz = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
        hw, hd = w / 2 + margin, d / 2 + margin
        steps_w = max(1, int(hw * 2 / self.res) + 1)
        steps_d = max(1, int(hd * 2 / self.res) + 1)
        for a in np.linspace(-hw, hw, steps_w + 1):
            for b in np.linspace(-hd, hd, steps_d + 1):
                i, j = self._ix(x + ax * a + dx * b, z + az * a + dz * b)
                if 0 <= i < self.n and 0 <= j < self.n:
                    self.g[j, i] = True

    def rect_free(self, x, z, yaw_deg, w, d, margin=1.0):
        t = math.radians(yaw_deg)
        ax, az, dx, dz = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
        hw, hd = w / 2 + margin, d / 2 + margin
        for a in np.linspace(-hw, hw, max(2, int(hw * 2 / self.res) + 2)):
            for b in np.linspace(-hd, hd, max(2, int(hd * 2 / self.res) + 2)):
                i, j = self._ix(x + ax * a + dx * b, z + az * a + dz * b)
                if not (0 <= i < self.n and 0 <= j < self.n) or self.g[j, i]:
                    return False
        return True

    def lookup(self, xs, zs):
        i = np.clip((xs / self.res).astype(int), 0, self.n - 1)
        j = np.clip(((self.size_m - zs) / self.res).astype(int), 0, self.n - 1)
        return self.g[j, i]


# ---------------------------------------------------------------- roads

STRAIGHTS = (("25", 25.0), ("12", 12.5), ("6", 6.25))
ARCS = ((10, 100), (10, 75), (15, 75), (10, 50), (22, 50), (30, 25), (10, 25), (60, 10))
# the gentle bends real DayZ roads are mostly made of: (angle, radius, the number in the model's name)
GENTLE = ((0.5, 2000, "0 2000"), (1.0, 1000, "1 1000"), (7.5, 100, "7 100"))
ROAD_WIDTH = {"asf1": 12.0, "asf2": 9.0, "asf3": 6.5, "city": 9.0, "grav": 6.0, "mud": 5.0}


def _resample(points, step=1.0):
    pts = np.asarray(points, dtype=np.float64)
    seg = np.sqrt((np.diff(pts, axis=0) ** 2).sum(1))
    keep = np.concatenate([[True], seg > 1e-6])
    pts = pts[keep]
    if len(pts) < 2:
        return pts, np.zeros(len(pts))
    seg = np.sqrt((np.diff(pts, axis=0) ** 2).sum(1))
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1), t


def _pieces(cat, kind):
    """Available pieces of a road type: (model, length, turn_deg, local end x, local end z)."""
    out = []
    base = "dz\\structures\\roads\\parts\\"
    for tag, length in STRAIGHTS:
        m = cat.by_path.get(f"{base}{kind}_{tag}.p3d")
        if m:
            out.append((m, length, 0.0, 0.0, length))
    for a, r in ARCS:
        m = cat.by_path.get(f"{base}{kind}_{a} {r}.p3d")
        if m:
            ar = math.radians(a)
            out.append((m, r * ar, float(a), r * (1 - math.cos(ar)), r * math.sin(ar)))
    for a, r, tag in GENTLE:
        m = cat.by_path.get(f"{base}{kind}_{tag}.p3d")
        if m:
            ar = math.radians(a)
            out.append((m, r * ar, float(a), r * (1 - math.cos(ar)), r * math.sin(ar)))
    return out


def lay_road(objs, cat, occ, points, kind, tag="road", avoid_existing=True, stop_at_road=False, cap_end=False,
             follow=False, max_len=None, tight=False):
    """Follows a polyline with real road pieces. Returns the list of (x, z) centre points actually laid.
    follow: tip every piece to the slope of the ground under it (for roads over open country).
    max_len: use no piece longer than this, so the road hugs ground that rises and falls."""
    pieces = _pieces(cat, kind)
    if max_len:
        pieces = [p for p in pieces if p[1] <= max_len] or pieces
    if not pieces:
        return []
    path, _ = _resample(points, 1.0)
    if len(path) < 8:
        return []
    width = Catalog.size(pieces[0][0])[0]
    tang = np.gradient(path, axis=0)
    heading = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
    laid = []
    runs, cur = [], []
    for i, (x, z) in enumerate(path):  # skip stretches that would overlay an existing road
        if avoid_existing and occ.taken(x, z, 0.0):
            if len(cur) > 14:
                runs.append(cur)
            cur = []
        else:
            cur.append(i)
    if len(cur) > 14:
        runs.append(cur)
    if stop_at_road:  # a side street ends where it meets another road instead of carrying on across it
        runs = runs[:1]
    marks = []
    for run in runs:
        i = run[0]
        x, z, th = path[i, 0], path[i, 1], heading[i]
        end_i = run[-1]
        guard = 0
        while i < end_i - (3 if tight else 5) and guard < 5000:
            guard += 1
            best = None
            remaining = end_i - i
            for model, length, turn, ex, ez in pieces:
                if length > remaining + 3:
                    continue
                for side in ((1,) if turn == 0 else (1, -1)):
                    t = math.radians(th)
                    ax, az, dx, dz = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
                    lx = ex * side
                    nx, nz = x + ax * lx + dx * ez, z + az * lx + dz * ez
                    nth = th + turn * side
                    j = min(end_i, i + int(round(length)))
                    if follow:      # open-country roads steer back onto the line: aim at a point a little way ahead
                        lo, hi = max(run[0], i + 1), min(end_i, j + 18)
                        d = np.sqrt(((path[lo:hi + 1] - (nx, nz)) ** 2).sum(1))
                        k = lo + int(np.argmin(d))
                        ax_, az_ = path[min(end_i, k + 14)] - (nx, nz)
                        aim = math.degrees(math.atan2(ax_, az_)) if abs(ax_) + abs(az_) > 1.0 else heading[k]
                        dh = (aim - nth + 180) % 360 - 180
                        cost = float(d.min()) * 1.3 + abs(dh) * 0.22 - length * 0.02 + (2.0 if turn >= 60 else 0.0)
                        if best is None or cost < best[0]:
                            best = (cost, model, turn, side, nx, nz, nth, k, length)
                        continue
                    lo, hi = max(run[0], j - 4), min(end_i, j + 4)
                    d = np.sqrt(((path[lo:hi + 1] - (nx, nz)) ** 2).sum(1))
                    k = lo + int(np.argmin(d))
                    dh = (heading[k] - nth + 180) % 360 - 180
                    cost = float(d.min()) + abs(dh) * 0.35 - length * 0.03 + (2.0 if turn >= 60 else 0.0)
                    if best is None or cost < best[0]:
                        best = (cost, model, turn, side, nx, nz, nth, k, length)
            if best is None:
                break
            _, model, turn, side, nx, nz, nth, k, length = best
            if follow and side == 1:
                objs.add_sloped(model, x, z, th, nx, nz, tag=tag)
            elif follow:
                objs.add_sloped(model, nx, nz, nth + 180.0, x, z, tag=tag)
            elif side == 1:
                objs.add(model, x, z, th, tag=tag)
            else:  # the piece bends right; for a left bend, lay it backwards from the far end
                objs.add(model, nx, nz, nth + 180.0, tag=tag)
            steps = max(2, int(length / 2))
            for s in range(steps + 1):
                f = s / steps
                marks.append((x + (nx - x) * f, z + (nz - z) * f))
            laid.append((x, z))
            x, z, th = nx, nz, nth
            i = max(i + 1, k)
        laid.append((x, z))
    if cap_end and laid and runs and runs[0][-1] >= len(path) - 8:
        # dead end: finish with the proper end piece (the "konec" models) instead of a cut-off edge
        end = cat.by_path.get(f"dz\\structures\\roads\\parts\\{kind}_6konec.p3d")
        if end is not None and float(objs.ground(x, z)) > 1.0:
            objs.add(end, x, z, th, tag=tag)
            t = math.radians(th)
            for sdist in (1.5, 3.0, 4.5, 6.0):
                marks.append((x + math.sin(t) * sdist, z + math.cos(t) * sdist))
    for mx, mz in marks:
        occ.mark_disc(mx, mz, width / 2 + 0.5)
    return laid


def _smooth_line(points, passes=4, window=5, edge_fix=False):
    """A route on the 20 m planning grid, made into a line a road can follow: grid corners rounded off (Chaikin),
    then a moving average. The two ends stay exactly where they were.

    edge_fix: the moving average near the ends used to count missing points beyond the end as zero, which pulled
    the points next to each end towards the map's corner (a hook at both ends of every line). Maps on land
    generator 2 use the fixed average; older maps keep the old one so they rebuild exactly as they were."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 3:
        return P
    a, b = P[0].copy(), P[-1].copy()
    for _ in range(passes):
        Q = np.empty((2 * (len(P) - 1), 2))
        Q[0::2] = 0.75 * P[:-1] + 0.25 * P[1:]
        Q[1::2] = 0.25 * P[:-1] + 0.75 * P[1:]
        P = np.vstack([a, Q, b])
    R, _ = _resample(P, 4.0)
    if len(R) > 2 * window + 2:
        k = np.ones(window) / window
        if edge_fix:
            Rp = np.pad(R, ((window // 2, window - 1 - window // 2), (0, 0)), mode="edge")
            sm = np.stack([np.convolve(Rp[:, 0], k, mode="valid"), np.convolve(Rp[:, 1], k, mode="valid")], 1)
        else:
            sm = np.stack([np.convolve(R[:, 0], k, mode="same"), np.convolve(R[:, 1], k, mode="same")], 1)
        w = np.minimum(np.arange(len(R)), np.arange(len(R))[::-1])
        f = np.clip(w / float(window), 0.0, 1.0)[:, None]
        R = R * (1 - f) + sm * f
    R[0], R[-1] = a, b
    return R


def _unhook(line):
    """Takes the hooks out of a route. Where the route leaves an end, swings round and comes back past that same end
    (the planner set off from a place's exit the wrong way), the loop is cut out and the end joins the route
    directly where it passes closest."""
    P = np.asarray(line, dtype=np.float64)
    for _ in range(2):
        if len(P) >= 6:
            seg = np.hypot(*np.diff(P, axis=0).T)
            along = np.concatenate([[0.0], np.cumsum(seg)])
            d = np.hypot(P[:, 0] - P[0, 0], P[:, 1] - P[0, 1])
            later = along > 80.0
            if later.any():
                j = int(np.argmin(np.where(later, d / np.maximum(along, 1.0), np.inf)))
                if d[j] < 0.45 * along[j] and along[j] < 3000.0:
                    P = np.vstack([P[:1], P[j:]])
        P = P[::-1]
    return [tuple(q) for q in P]


def lay_route(objs, cat, occ, points, kind, start_heading=None, stop_on_road=True, cap_end=False, tag="road"):
    """Lays real road pieces along a line, the way a road designer joins them: every piece starts exactly where the
    last one ended, facing the same way, so there is never a gap or a kink between pieces. Each step looks two
    pieces ahead and picks the one that keeps the road closest to the line and turning along with it, preferring
    long pieces and the gentle bends real roads are made of. start_heading lines the first piece up with a street
    it continues. With stop_on_road the road ends as soon as it runs onto a road already laid, overlapping its edge
    the way junctions are built on DayZ maps. Returns the list of (x, z) points laid."""
    pieces = _pieces(cat, kind)
    if not pieces:
        return []
    path, _ = _resample(points, 1.0)
    if len(path) < 6:
        return []
    tang = np.gradient(path, axis=0)
    hd = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
    hx, hz = np.convolve(np.sin(np.radians(hd)), np.ones(9) / 9, "same"), np.convolve(np.cos(np.radians(hd)), np.ones(9) / 9, "same")
    heading = np.degrees(np.arctan2(hx, hz))
    def near(Q, i0):
        """Nearest point of the line to each of Q, looked for along the stretch of line just ahead (and a little
        behind) of where the road has got to: everything a piece or two can reach."""
        lo, hi = max(0, i0 - 30), min(len(path), i0 + 90)
        W = path[lo:hi]
        D = np.hypot(Q[:, None, 0] - W[None, :, 0], Q[:, None, 1] - W[None, :, 1])
        k = np.argmin(D, axis=1)
        return D[np.arange(len(Q)), k], k + lo
    n = len(path)
    # first place along the line where it runs onto a road already there (not counting the first stretch)
    hit = n
    if stop_on_road:
        for i in range(20, n):
            if occ.taken(path[i, 0], path[i, 1], 7.0):     # on, or running right alongside, a road already laid
                hit = i
                break
    end_i = min(n - 1, hit + 3)
    # every move: (model, length, side) and where it ends in the piece's own frame (x right, z ahead, turn)
    moves = []
    for model, length, turn, ex, ez in pieces:
        for side in ((1,) if turn == 0 else (1, -1)):
            moves.append((model, length, side, ex * side, ez, turn * side))
    L = np.array([m[1] for m in moves])
    MX = np.array([m[3] for m in moves])
    MZ = np.array([m[4] for m in moves])
    MT = np.array([m[5] for m in moves])
    # two moves in a row, as one move from the start
    tr = np.radians(MT)[:, None]
    PX = MX[:, None] + MX[None, :] * np.cos(tr) + MZ[None, :] * np.sin(tr)
    PZ = MZ[:, None] - MX[None, :] * np.sin(tr) + MZ[None, :] * np.cos(tr)
    PT = MT[:, None] + MT[None, :]
    PL = L[:, None] + L[None, :]
    SHARP = np.where(np.abs(MT) >= 55, 6.0, np.where(np.abs(MT) >= 22, 1.5, 0.0))
    x, z = float(path[0, 0]), float(path[0, 1])
    th = float(start_heading) if start_heading is not None else float(heading[min(6, n - 1)])
    i = 0
    laid = [(x, z)]
    marks = []
    guard = 0
    while guard < 4000:
        guard += 1
        left = end_i - i
        if left < 4:
            break
        t = math.radians(th)
        c_, s_ = math.cos(t), math.sin(t)
        # world positions of every one- and two-move end
        e1x, e1z = x + MX * c_ + MZ * s_, z - MX * s_ + MZ * c_
        e2x, e2z = x + PX * c_ + PZ * s_, z - PX * s_ + PZ * c_
        d1, k1 = near(np.stack([e1x, e1z], 1), i)
        d2, k2 = near(np.stack([e2x.ravel(), e2z.ravel()], 1), i)
        d2, k2 = d2.reshape(PX.shape), k2.reshape(PX.shape)
        h1 = np.abs((heading[k1] - (th + MT) + 180) % 360 - 180)
        h2 = np.abs((heading[k2] - (th + PT) + 180) % 360 - 180)
        back1 = np.maximum(i - k1, 0)
        cost = (d1[:, None] ** 2 + d2 ** 2) + 0.5 * (h1[:, None] ** 2 + h2 ** 2) / 25.0 + 5.0 * back1[:, None]
        # a long piece is a straight board: over a hump or a dip one end of it stands off the ground. The ground
        # under its middle is compared with a straight line between its ends; the more it bows, the dearer the piece.
        g0 = float(objs.ground(x, z))
        g1 = objs.ground(e1x, e1z)
        gm = objs.ground((x + e1x) / 2.0, (z + e1z) / 2.0)
        q1 = (x * 0.25 + e1x * 0.75, z * 0.25 + e1z * 0.75)
        gq = objs.ground(q1[0], q1[1])
        bow = np.maximum(np.abs(gm - (g0 + g1) / 2.0), np.abs(gq - (0.25 * g0 + 0.75 * g1)))
        cost = cost / PL - 0.02 * PL                       # per metre, and longer runs a little better
        cost = cost + (bow ** 2 * 40.0)[:, None]
        cost = cost + SHARP[:, None]                     # tight bends only where the line really turns hard
        # near the end, or the road it runs onto, only short pieces: the last one must not overshoot far
        too_long = L > left + 4.0
        cost[too_long, :] = np.inf
        if not np.isfinite(cost).any():
            short = int(np.argmin(L))
            cost[short, :] = 0.0
        a_, b_ = np.unravel_index(int(np.argmin(cost)), cost.shape)
        model, length, side, mx, mz, mt = moves[a_]
        nx, nz = float(e1x[a_]), float(e1z[a_])
        nth = th + mt
        if side == 1:
            objs.add_sloped(model, x, z, th, nx, nz, tag=tag)
        else:   # a piece bending the other way: laid backwards from its far end
            objs.add_sloped(model, nx, nz, nth + 180.0, x, z, tag=tag)
        steps = max(2, int(length / 2))
        for k in range(steps + 1):
            f = k / steps
            marks.append((x + (nx - x) * f, z + (nz - z) * f))
        x, z, th = nx, nz, nth
        laid.append((x, z))
        i = max(i + 1, int(k1[a_]))
        if stop_on_road and hit < n and i >= hit - 1:
            break           # on the road it joins: its edge is overlapped, which is how DayZ junctions are made
    if cap_end and hit >= n and len(laid) > 1:
        end = cat.by_path.get(f"dz\\structures\\roads\\parts\\{kind}_6konec.p3d")
        if end is not None and float(objs.ground(x, z)) > 1.0:
            objs.add(end, x, z, th, tag=tag)
    width = Catalog.size(pieces[0][0])[0]
    for mx_, mz_ in marks:
        occ.mark_disc(mx_, mz_, width / 2 + 0.5)
    return laid


def _road_kind(path):
    m = re.search(r"\\roads\\parts\\([a-z]+\d?)", path.lower())
    return m.group(1) if m else None


def open_road_ends(loc, place, cat):
    """The ends of a copied place's own streets that lead out of it: (x, z, heading pointing out, road kind).
    An end is open when no other road piece of the place starts or finishes there."""
    turn = float((loc.get("place") or {}).get("turn", 0.0))
    t = math.radians(turn)
    c, s_ = math.cos(t), math.sin(t)
    ends = []
    for row in place["objects"]:
        path = place["models"][row[0]]
        if not _ROAD_PART.search(path):
            continue
        m = cat.by_path.get(path)
        if m is None:
            continue
        name = path.lower().rsplit("\\", 1)[-1]
        if not re.match(r"[a-z]+\d?_(6|12|25)(konec)?\.p3d$", name):
            continue                                         # straights and end pieces: their ends are known exactly
        x = loc["x"] + row[1] * c + row[2] * s_
        z = loc["z"] - row[1] * s_ + row[2] * c
        yw = math.radians(float(row[3]) + turn)
        half = Catalog.size(m)[2] / 2.0
        fx, fz = math.sin(yw), math.cos(yw)
        for sgn in (1, -1):
            ends.append((x + fx * half * sgn, z + fz * half * sgn, math.degrees(math.atan2(fx * sgn, fz * sgn)), _road_kind(path), "konec" in name))
    out = []
    P = np.array([(e[0], e[1]) for e in ends]) if ends else np.zeros((0, 2))
    for k, e in enumerate(ends):
        if e[4]:
            continue                                         # the faded end of a konec piece is a dead end on purpose
        d = np.hypot(P[:, 0] - e[0], P[:, 1] - e[1])
        d[k] = 1e9
        if d.min() > 1.2:
            out.append(e[:4])
    return out


def bed_under_roads(objs, first, keep_sites, log=lambda s: None):
    """Shapes the land to the road pieces just laid (objs.mats[first:]), the way a road bed is cut and filled: the
    ground under every piece is set just under the piece's own surface, from kerb to kerb and along its whole
    length, then eased back into the land beside it over a few metres. A road can then never float over a dip or
    sink into a hump, and its edges meet the ground. The ground of copied places (keep_sites) is left alone."""
    from .noise import blur
    h = objs.h
    n, cell = objs.n, objs.cell
    num = np.zeros(h.shape, np.float64)
    den = np.zeros(h.shape, np.float64)
    for k in range(first, len(objs.mats)):
        if objs.tags[k] != "road":
            continue
        m = np.asarray(objs.mats[k], dtype=np.float64)
        side, up, fwd, pos = m[0:3], m[3:6], m[6:9], m[9:12]
        mdl = objs.names[k]
        sx = float(np.linalg.norm(side)) and 1.0
        L = float(np.linalg.norm(fwd))
        size = _SIZE.get(mdl)
        if size is None:
            continue
        w, ln = size
        us = np.arange(-w / 2 - 1.0, w / 2 + 1.01, min(2.0, cell / 2))
        vs = np.arange(-ln / 2, ln / 2 + 0.01, min(2.0, cell / 2))
        uu, vv = np.meshgrid(us, vs)
        P = pos[None, None, :] + uu[..., None] * side + vv[..., None] * fwd
        X, Y, Z = P[..., 0].ravel(), P[..., 1].ravel(), P[..., 2].ravel()
        i = np.clip(np.round(X / cell).astype(int), 0, n - 1)
        j = np.clip(np.round((n - 1) - Z / cell).astype(int), 0, n - 1)
        np.add.at(num, (j, i), Y - 0.06)
        np.add.at(den, (j, i), 1.0)
    under = den > 0
    if not under.any():
        return 0
    keep = np.zeros(h.shape, bool)
    yy, xx = np.mgrid[0:n, 0:n]
    for sx_, sz_, sr in keep_sites:
        i0, j0 = sx_ / cell, (n - 1) - sz_ / cell
        r = sr * 0.95 / cell
        y0, y1, x0, x1 = max(0, int(j0 - r)), min(n, int(j0 + r) + 1), max(0, int(i0 - r)), min(n, int(i0 + r) + 1)
        if y0 < y1 and x0 < x1:
            keep[y0:y1, x0:x1] |= (yy[y0:y1, x0:x1] - j0) ** 2 + (xx[y0:y1, x0:x1] - i0) ** 2 <= r * r
    under &= ~keep
    target = np.where(under, num / np.maximum(den, 1), 0.0)
    delta = np.where(under, target - h, 0.0).astype(np.float32)
    m_ = under.astype(np.float32)
    ring = max(1, int(round(6.0 / cell)))
    spread = blur(delta, ring, 2) / np.maximum(blur(m_, ring, 2), 1e-6)
    wgt = np.clip(blur(m_, ring, 2) * 2.0, 0.0, 1.0)
    out = np.where(under, target, h + spread * wgt)
    out = np.where(keep, h, out)
    moved = float(np.abs(out - h)[under].mean())
    h[...] = out.astype(h.dtype)
    log(f"Roads: the land under {int(under.sum()):,} squares of road shaped to the road surface (on average {moved:.2f} m).")
    return int(under.sum())


_SIZE = {}


_SCATTER_NO = re.compile(r"boat|boathouse|pier|dambog|lamp_|lamp\\|power_|crashbarrier|bridge|stadium|roadblock|"
                         r"hedgehog|\\rail|runway|helipad", re.I)


def place_scatter(objs, cat, occ, forest_mask, locs, spec, rng, log, scatter):
    """Sets the little things learned from finished maps out across the new one: lone houses and sheds by the
    roads, deer stands and feed shacks at the edges of the woods and in the fields, tents and huts in the forest.
    About as many to the square kilometre as the maps they came from had, each in the same kind of spot it stood in
    there, upright, with the props around it, keeping clear of places, roads and water."""
    from . import edits as _ed
    groups = []
    km2 = 0.0
    for mp in (scatter or {}).values():
        g_ = [g for g in mp.get("groups") or [] if not any(_SCATTER_NO.search(p) for p in g["models"])
              and all(cat.by_path.get(p) is not None for p in g["models"])]
        if mp.get("km2"):
            km2 += float(mp["km2"])
            groups += g_
    if not groups or km2 <= 0:
        return 0
    size_m = objs.size_m
    land = objs.h > 1.5
    land_km2 = float(land.sum()) * objs.cell ** 2 / 1e6
    weight = sum(float(g.get("weight", 1.0)) for g in groups)
    want = int(weight / km2 * land_km2 * float(spec.get("scatter_share", 0.8)))
    by_ctx = {}
    for g in groups:
        by_ctx.setdefault(g["ctx"], []).append(g)
    S = forest_mask.shape[0]
    mpp = size_m / S

    def fm(x, z):
        return forest_mask[int(np.clip((size_m - z) / mpp, 0, S - 1)), int(np.clip(x / mpp, 0, S - 1))] > 0

    def forest_share(x, z, r):
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        return float(np.mean([fm(x + r * math.cos(t), z + r * math.sin(t)) for t in a]))

    places = [(l["x"], l["z"], float(l.get("radius") or 100.0)) for l in locs]
    road_ix = [k for k, t in enumerate(objs.tags) if t == "road"]
    made = 0
    counts = {}
    tries = 0
    order = list(rng.permutation(len(groups)))
    gi = 0
    while made < want and tries < want * 40:
        tries += 1
        g = groups[order[gi % len(order)]]
        gi += 1
        r = float(g["r"])
        if g["ctx"] == "road" and road_ix:
            k = road_ix[int(rng.integers(len(road_ix)))]
            m = objs.mats[k]
            fx, fz = m[6], m[8]
            n_ = math.hypot(fx, fz) or 1.0
            side = 1 if rng.random() < 0.5 else -1
            off = r + float(rng.uniform(7.0, 15.0))
            x, z = m[9] + (fz / n_) * off * side, m[11] - (fx / n_) * off * side
            to_road = math.degrees(math.atan2(m[9] - x, m[11] - z))
            turn = to_road - float(g.get("road", 0.0))       # turned so it faces the road the way it did at home
        else:
            x, z = float(rng.uniform(60, size_m - 60)), float(rng.uniform(60, size_m - 60))
            share = forest_share(x, z, 30.0)
            here = fm(x, z)
            ctx = "forest" if here and share > 0.7 else "edge" if (not here and share >= 0.25) else "open" if share == 0 and not here else None
            if ctx != g["ctx"]:
                continue
            turn = float(rng.uniform(0, 360))
        if not (r + 20 < x < size_m - r - 20 and r + 20 < z < size_m - r - 20):
            continue
        ring = [(x + r * math.cos(t), z + r * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)] + [(x, z)]
        gs = [float(objs.ground(a, b)) for a, b in ring]
        if min(gs) < 1.5 or max(gs) - min(gs) > 3.0:
            continue                                         # water, shore or a slope too steep for it
        if any(math.hypot(x - px, z - pz) < pr * 1.15 + r for px, pz, pr in places):
            continue
        if occ.taken(x, z, r):
            continue
        t = math.radians(turn)
        c, s_ = math.cos(t), math.sin(t)
        for row in g["rows"]:
            mdl = cat.by_path.get(g["models"][row[0]])
            ox, oz = x + row[1] * c + row[2] * s_, z - row[1] * s_ + row[2] * c
            y = float(objs.ground_true(ox, oz)) + float(row[5])
            objs.mats.append(_ed.matrix([ox, y, oz], [float(row[3]) + turn, float(row[6]), float(row[7])], float(row[4])))
            objs.names.append(mdl["p"])
            objs.tags.append("scatter")
        occ.mark_disc(x, z, r)
        made += 1
        counts[g["ctx"]] = counts.get(g["ctx"], 0) + 1
    words = dict(road="by the roads", edge="at the edges of woods", forest="in the forest", open="out in the fields")
    log(f"Little things across the map: {made} set out (" + ", ".join(f"{v} {words.get(k, k)}" for k, v in counts.items()) + ").")
    return made


# ---------------------------------------------------------------- forests

def _blend(vanilla, mod, share):
    """One pick list in which roughly `share` of random picks come from the mod models."""
    vanilla, mod = list(vanilla or []), list(mod or [])
    if not mod or share <= 0.0:
        return vanilla
    if not vanilla or share >= 0.995:
        return mod
    best = None
    for rv in range(1, 9):
        for rm in range(1, 41):
            got = rm * len(mod) / (rv * len(vanilla) + rm * len(mod))
            if best is None or abs(got - share) < best[0] - 1e-9:
                best = (abs(got - share), rv, rm)
    return vanilla * best[1] + mod * best[2]


ROCK_SETS = dict(
    # (model file, how often it is picked). Stones and small boulders; then the big outcrops.
    rocks=(("stone1", 3), ("stone2", 3), ("stone3", 2), ("stone4", 3), ("stone5", 2), ("rock_monolith4", 1.2),
           ("rock_monolith3", 1.0), ("rock_apart2", 1.0)),
    bigrocks=(("rock_apart1", 2), ("rock_apart2", 2), ("rock_monolith2", 2), ("rock_monolith3", 2), ("rock_monolith4", 2),
              ("rock_spike3", 1.5), ("rock_monolith1", 0.6), ("rock_spike2", 0.6)),
)
ROCK_GRID = dict(rocks=(7.0, 0.5), bigrocks=(17.0, 0.5))   # one possible spot per square this size; share that get a rock


def scatter_rocks(objs, cat, occ, spec, rng, log):
    """Rocks painted by hand. Every rock is set deep into the ground - between half and four fifths of it buried -
    so it reads as bedrock breaking the surface, not a stone dropped on top."""
    marks = spec.get("_rocks") or []
    if not marks:
        return 0
    total = 0
    for kind in ("rocks", "bigrocks"):
        mine = [(x, z, r) for k, x, z, r in marks if k == kind]
        pool = [(cat.by_path.get("dz\\rocks\\" + n + ".p3d"), w) for n, w in ROCK_SETS[kind]]
        pool = [(m, w) for m, w in pool if m]
        if not mine or not pool:
            continue
        cell, share = ROCK_GRID[kind]
        spots = {}
        for x, z, r in mine:      # one spot per grid square, however many brush marks overlap it
            i0, i1 = int((x - r) // cell), int((x + r) // cell)
            j0, j1 = int((z - r) // cell), int((z + r) // cell)
            ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
            hx = np.modf(np.abs(np.sin(ii * 12.9898 + jj * 78.233) * 43758.5453))[0]
            hz = np.modf(np.abs(np.sin(ii * 39.3468 + jj * 11.1351) * 24634.6345))[0]
            hk = np.modf(np.abs(np.sin(ii * 93.9898 + jj * 67.3456) * 12345.6789))[0]
            px, pz = (ii + hx) * cell, (jj + hz) * cell
            ok = ((px - x) ** 2 + (pz - z) ** 2 <= r * r) & (hk < share)
            for a, b, c, d in zip(ii[ok], jj[ok], px[ok], pz[ok]):
                spots[(int(a), int(b))] = (float(c), float(d))
        w = np.array([w for _, w in pool], float)
        for (x, z) in spots.values():
            if not (4 < x < objs.size_m - 4 and 4 < z < objs.size_m - 4) or float(objs.ground(x, z)) < 0.3:
                continue
            m = pool[int(rng.choice(len(pool), p=w / w.sum()))][0]
            sc = float(0.7 + rng.random() * 0.7)
            hgt = float(m["max"][1] - m["min"][1])
            buried = 0.5 + 0.3 * float(rng.random())                        # 50 % to 80 % of the rock is underground
            sink = (float(m["max"][1]) - (1.0 - buried) * hgt) * sc         # leaves (1 - buried) of it above ground
            objs.add(m, x, z, float(rng.random() * 360.0), scale=sc, tag="rock", sink=sink)
            wd = Catalog.size(m)
            occ.mark_disc(x, z, max(1.0, 0.35 * max(wd[0], wd[2]) * sc))   # trees keep off the rock itself
            total += 1
    if total:
        log(f"Rocks: {total:,} placed by hand-painted areas, each set half to four fifths into the ground.")
    return total


BEACH_AMOUNT = dict(none=0.0, sparse=0.014, medium=0.032, cluttered=0.075)
DRIFTWOOD = ("d_betulapendula_fallen", "d_pinussylvestris_fallen", "d_pinussylvestris_fallenb", "d_piceaabies_fallenb",
             "d_fagussylvatica_fallenb", "d_quercusrobur_fallenb", "misc_trunk_torzo_ep1")


def beach_debris(objs, cat, occ, cls, spec, rng, log, locs=()):
    """Storm wreckage along every beach: fallen dead palms, a few dead palms still standing, and driftwood trunks.
    Only on tropical maps. terrain.beach_debris sets how much: none, sparse, medium (default) or cluttered."""
    from . import packs
    from .surface import GRAVEL, jungle_floor
    t = spec.get("terrain") or {}
    amount = str(t.get("beach_debris") or ("medium" if jungle_floor(spec) else "none")).lower()
    chance = BEACH_AMOUNT.get(amount, 0.0)
    if chance <= 0:
        return 0
    palms = packs.models("dbdead")
    logs = [cat.by_stem[s] for s in DRIFTWOOD if s in cat.by_stem]
    if not palms and not logs:
        return 0
    size_m = objs.size_m
    S = cls.shape[0]
    mpp = size_m / S
    step = 9.0
    n = int(size_m / step)
    gx, gz = np.meshgrid(np.arange(n), np.arange(n))
    xs = (gx + rng.random((n, n))).ravel() * step
    zs = (gz + rng.random((n, n))).ravel() * step
    keep = rng.random(len(xs)) < chance
    xs, zs = xs[keep], zs[keep]
    px = np.clip((xs / mpp).astype(int), 0, S - 1)
    py = np.clip(((size_m - zs) / mpp).astype(int), 0, S - 1)
    gh = objs.ground(xs, zs)
    ok = (cls[py, px] == GRAVEL) & (gh > 0.7) & (gh < 3.4) & ~occ.lookup(xs, zs)   # dry sand just above the waterline
    ok &= (xs > 12) & (xs < size_m - 12) & (zs > 12) & (zs < size_m - 12)
    for l in locs:   # ports and other sites keep a clean shore
        rr = float(l.get("radius", 0)) * 1.2 + 30.0
        ok &= (xs - l["x"]) ** 2 + (zs - l["z"]) ** 2 > rr * rr
    xs, zs, gh = xs[ok], zs[ok], gh[ok]
    made = dict(fallen=0, standing=0, wood=0)
    for x, z, g in zip(xs, zs, gh):
        roll = rng.random()
        if palms and (roll < 0.46 or not logs):
            m = palms[int(rng.integers(0, len(palms)))]
            if rng.random() < 0.2 and g > 1.6:     # a few dead ones still stand at the top of the beach
                objs.add(m, float(x), float(z), float(rng.random() * 360.0), scale=float(0.8 + rng.random() * 0.3), tag="tree", sink=0.3)
                made["standing"] += 1
            else:
                objs.add_lying(m, float(x), float(z), float(rng.random() * 360.0), flip=bool(rng.random() < 0.5),
                               scale=float(0.75 + rng.random() * 0.35), tag="tree")
                made["fallen"] += 1
        elif logs:
            m = logs[int(rng.integers(0, len(logs)))]
            # these trunks are modelled propped up on their branches: bedded well into the sand they read as driftwood
            sc = float(0.8 + rng.random() * 0.5)
            objs.add(m, float(x), float(z), float(rng.random() * 360.0), scale=sc, tag="tree", sink=0.62 * sc)
            made["wood"] += 1
    total = sum(made.values())
    if total:
        log(f"Beach wreckage ({amount}): {made['fallen']:,} fallen dead palms, {made['standing']:,} dead palms standing, "
            f"{made['wood']:,} driftwood trunks.")
    return total


def plant_forests(objs, cat, occ, forest_mask, cls, spec, rng, log, mod_trees=(), mod_bushes=(), share=0.0, lib_trees=(), lib_bushes=(), locs=()):
    size_m = objs.size_m
    S = forest_mask.shape[0]
    mpp = size_m / S
    con = cat.trees(("piceaabies", "pinussylvestris", "larixdecidua"), "23")
    con_small = cat.trees(("piceaabies", "pinussylvestris"), "1")
    bro = cat.trees(("fagussylvatica", "betulapendula", "quercusrobur", "carpinus", "fraxinusexcelsior"), "23")
    bro_small = cat.trees(("fagussylvatica", "betulapendula"), "1")
    if not con and not bro:
        log("WARNING: no tree models found in the asset library; forests were skipped.")
        return 0
    con = con or bro; bro = bro or con
    con_small = con_small or con; bro_small = bro_small or bro
    if mod_trees:
        big = [m for m in mod_trees if Catalog.size(m)[1] >= 7.0] or list(mod_trees)
        low = [m for m in mod_trees if Catalog.size(m)[1] < 7.0] or list(mod_trees)
        bro, bro_small = _blend(bro, big, share), _blend(bro_small, low, share)
        log(f"Forests: mixing in {len(set(m['p'] for m in mod_trees))} tree models from your mods")
    biome = str(spec.get("terrain", {}).get("biome", "temperate"))
    spacing = 5.2
    stem = lambda m: m["p"].split("\\")[-1].lower()
    weights = {}
    if biome == "northern":      # conifer country: spruce, pine and larch with a little birch
        birch = cat.trees(("betulapendula",), "23")
        bro, bro_small = con + birch[:max(1, len(con) // 4)], con_small
    elif biome in ("tropical", "dry", "mods"):
        rx = {"tropical": r"palm|cocos|coconut|banana|tropic|jungle|bamboo|ficus|mangrove|fern|_ju_|philodendron|paradise|monstera",
              "dry": r"acacia|olive|cypress|cupressus|juniper|dead|dry|cactus|pinuspinea|tamarix", "mods": r"."}[biome]
        picks = [m for m in lib_trees if re.search(rx, stem(m))]
        if biome == "dry":
            # Nasdara's own trees (the Badlands DLC, DZ\plants_takistan): olive, date palm, Turkish pine, ficus,
            # poplar and plum. They come with the game, so a desert needs no mod.
            desert = [m for m in cat.models if m["p"].startswith("dz\\plants_takistan\\tree\\")]
            picks = desert + [m for m in picks if m not in desert]
        weights = {}
        if biome == "tropical" and picks:
            # every warm-climate tree the mods offer joins in. Each kind has a share for the coast and one for
            # inland: palms and mangroves by the sea, the big jungle trees, tree ferns and bananas further in.
            jungle = any("_ju_" in stem(m) and not re.search(r"palm|coco", stem(m)) for m in picks)
            extra = [m for m in lib_trees if m not in picks and re.search(r"acacia|pistaci|amygdal|prunus|populus", stem(m))]
            for m in picks:
                n_ = stem(m)
                if re.search(r"palm|cocos|coconut", n_):
                    weights[m["p"]] = (1.0, 0.3 if jungle else 1.0)
                elif "mangrove" in n_:
                    weights[m["p"]] = (0.5, 0.04)
                elif re.search(r"fern|banana|bamboo", n_):
                    weights[m["p"]] = (0.3, 0.9)
                elif "ficus" in n_:
                    weights[m["p"]] = (0.3, 0.6 if jungle else 4.0)
                else:
                    weights[m["p"]] = (0.15, 1.2)   # the broad jungle trees
            for m in extra:   # dry-country trees: a sprinkle when there is real jungle, more when there is not
                weights[m["p"]] = (0.02, 0.05) if jungle else (0.06, 0.55)
            picks = picks + extra
        if picks:
            tall = [m for m in picks if Catalog.size(m)[1] >= 7.0] or picks
            low = [m for m in picks if Catalog.size(m)[1] < 7.0] or picks
            con, bro = list(tall), list(tall)          # separate lists: the first is the inland mix, the second the coast
            con_small, bro_small = list(low), list(low)
            # grid the trees are drawn from; the density field then thins it unevenly. "tree_density" in the land
            # settings scales the number of trees (1 = normal, 0.5 = half as many).
            dens = float(np.clip((spec.get("terrain") or {}).get("tree_density", 1.0), 0.2, 2.0))
            spacing = {"tropical": 5.0, "dry": 8.5, "mods": 5.0}[biome] / dens ** 0.5
            brx = rx + (r"|pistaci|amygdal" if biome == "tropical" else "")
            lb = [m for m in lib_bushes if biome == "mods" or re.search(brx, stem(m))]
            if biome == "dry":          # Nasdara's cactus, oleander, harmal and the rest
                lb = [m for m in cat.models if m["p"].startswith("dz\\plants_takistan\\bush\\")] + lb
            if lb:
                mod_bushes, share = lb, 1.0
            log(f"Forests: {biome} trees, {len(set(m['p'] for m in picks))} models from " + ", ".join(sorted({m.get('src', '?') for m in picks})))
        else:
            con, con_small = bro, bro_small  # at least keep the conifers out
            log(f"WARNING: you asked for {biome} forests but the asset library has no matching tree models, so broadleaf trees were used. "
                "Add a mod that has them on the Library tab (palms for tropical, acacia or olive for dry), tick it, and rebuild.")
    density = float(np.clip(spec.get("terrain", {}).get("tree_spacing_m", spacing), 3.5, 14.0))
    n = int(size_m / density)
    gx, gz = np.meshgrid(np.arange(n), np.arange(n))
    xs = (gx + rng.random((n, n))).ravel() * density
    zs = (gz + rng.random((n, n))).ravel() * density
    px = np.clip((xs / mpp).astype(int), 0, S - 1)
    py = np.clip(((size_m - zs) / mpp).astype(int), 0, S - 1)
    varied = biome in ("tropical", "dry", "mods")
    from .noise import fbm as _fbm
    if varied:
        # thick in some places, thin in others: a slow-changing field sets how many of the possible trees stand
        dn = _fbm(256, beta=2.0, seed=int(spec.get("seed", 1)) + 91)
        dn = (dn - dn.min()) / max(float(dn.max() - dn.min()), 1e-6)
        di = np.clip((xs / size_m * 255).astype(int), 0, 255); dj = np.clip((zs / size_m * 255).astype(int), 0, 255)
        chance = np.clip(0.12 + 1.15 * dn[dj, di] ** 1.6, 0.10, 0.96)
        inside = forest_mask[py, px] > 0
        # Where trees are few they stand in clumps, not one by one. A fine patchy field marks the clump spots:
        # in thin forest the same number of trees is gathered into those spots, with open ground between them.
        K = int(np.clip(size_m / 24, 256, 768))
        cn = _fbm(K, beta=1.5, seed=int(spec.get("seed", 1)) + 173)
        rank = np.empty(cn.size, np.float32)
        rank[np.argsort(cn, axis=None)] = np.linspace(0, 1, cn.size, dtype=np.float32)   # evenly spread 0..1
        cn = rank.reshape(cn.shape)
        ci = np.clip((xs / size_m * (K - 1)).astype(int), 0, K - 1); cj = np.clip((zs / size_m * (K - 1)).astype(int), 0, K - 1)
        spot = cn[cj, ci]
        cover = np.clip(chance * 1.5, 0.14, 1.0)            # how much of the ground the clumps cover here
        thin = chance < 0.62
        in_clump = spot > 1.0 - cover
        p_in = np.where(thin, np.where(in_clump, np.minimum(chance / cover, 0.9), 0.0), chance)
        # jungle painted by hand in Architect: thick where it was painted thick, clumps where it was painted light
        from .surface import PAINTED_FOREST, PAINTED_CLUMPS
        fm = forest_mask[py, px]
        p_in = np.where(fm == PAINTED_FOREST, 0.88, p_in)
        p_in = np.where((fm > 0) & (fm <= 200), fm.astype(np.float32) / 200.0, p_in)   # the island plan says how thick
        if (fm == PAINTED_CLUMPS).any():
            # clumps: the ground is cut into 30 m squares, about four in ten hold one tight group of trees
            qi, qj = np.floor(xs / 30.0), np.floor(zs / 30.0)
            hsh = lambda a: np.modf(np.abs(np.sin(qi * (12.9898 + a) + qj * (78.233 - a)) * 43758.5453))[0]
            mx, mz = (qi + 0.25 + 0.5 * hsh(1.0)) * 30.0, (qj + 0.25 + 0.5 * hsh(2.0)) * 30.0
            grp = (hsh(3.0) < 0.42) & ((xs - mx) ** 2 + (zs - mz) ** 2 < (7.0 + 6.0 * hsh(4.0)) ** 2)
            p_in = np.where(fm == PAINTED_CLUMPS, np.where(grp, 0.9, 0.0), p_in)
        c0 = cls[py, px]
        # out on the open grass: scattered clumps of several trees
        from .surface import jungle_floor as _jf
        open_ground = ((c0 == 2) | (c0 == 3) | (c0 == 4)) if _jf(spec) else ((c0 == 2) | (c0 == 3))
        lone = ~inside & open_ground & (spot > 0.986) & (rng.random(len(xs)) < 0.45)
        for l in locs:   # never on a building site: those stay clear for the team
            r = float(l.get("radius", 0)) * 1.5 + 30.0
            lone &= (xs - l["x"]) ** 2 + (zs - l["z"]) ** 2 > r * r
        keep = (inside & (rng.random(len(xs)) < p_in)) | lone
    else:
        keep = (forest_mask[py, px] > 0) & (rng.random(len(xs)) > 0.12)
    # Tree spread (0 = forests as solid blocks, 10 = spread out): thins the forests and opens gaps in them, and
    # carries trees out over the open land, most near the woods and fewer further off, in loose groups.
    spread = float(np.clip((spec.get("terrain") or {}).get("tree_spread", 0) or 0, 0, 10)) / 10.0
    out_tree = np.zeros(len(xs), dtype=bool)
    if spread > 0:
        from PIL import Image as _Im, ImageFilter as _IF
        fm0 = forest_mask[py, px] > 0
        seed0 = int(spec.get("seed", 1))
        gaps = _fbm(256, beta=1.8, seed=seed0 + 311)
        gaps = (gaps - gaps.min()) / max(float(gaps.max() - gaps.min()), 1e-6)
        gi_, gj_ = np.clip((xs / size_m * 255).astype(int), 0, 255), np.clip((zs / size_m * 255).astype(int), 0, 255)
        g = gaps[gj_, gi_]
        # inside the woods: some trees go, more where the gap field is high, so clearings open up
        drop = np.clip(spread * (0.1 + 0.45 * g), 0.0, 0.5)
        keep &= ~fm0 | (rng.random(len(xs)) > drop)
        # how close each spot is to the woods: the forest picture blurred over a few hundred metres
        small = _Im.fromarray(((forest_mask > 0) * 255).astype(np.uint8)).resize((512, 512), _Im.BILINEAR)
        near = np.asarray(small.filter(_IF.GaussianBlur(max(2.0, 350.0 / (size_m / 512)))), np.float32) / 255.0
        near = near / max(float(near.max()), 1e-6)
        ni, nj = np.clip((xs / size_m * 511).astype(int), 0, 511), np.clip(((size_m - zs) / size_m * 511).astype(int), 0, 511)
        c_ = cls[py, px]
        from .surface import GRASS as _G, TALL as _T, DIRT as _D
        land_ = (c_ == _G) | (c_ == _T) | (c_ == _D)
        p_out = spread * (0.02 + 0.17 * near[nj, ni]) * (0.3 + 1.4 * (1.0 - g))
        out_tree = ~fm0 & land_ & (rng.random(len(xs)) < p_out)
        for l in locs:   # building sites stay clear
            r = float(l.get("radius", 0)) * 1.3 + 25.0
            out_tree &= (xs - l["x"]) ** 2 + (zs - l["z"]) ** 2 > r * r
        keep |= out_tree
    xs, zs, out_tree = xs[keep], zs[keep], out_tree[keep]
    free = ~occ.lookup(xs, zs)
    xs, zs, out_tree = xs[free], zs[free], out_tree[free]
    if out_tree.any():   # not down on the beach or in the water
        dry_ = ~out_tree | (objs.ground(xs, zs) > 2.5)
        xs, zs = xs[dry_], zs[dry_]
        n_out = int(out_tree[dry_].sum())
        log(f"Forests: tree spread {spread * 10:.0f}/10, {n_out:,} trees out on the open land")
    hgt = objs.ground(xs, zs)
    hmax = max(float(objs.h.max()), 1.0)
    # conifers take over with altitude; broadleaf in the lowlands; a noise field breaks it into stands
    from .noise import fbm
    stand = fbm(256, beta=2.2, seed=int(spec.get("seed", 1)) + 77)
    si = np.clip((xs / size_m * 255).astype(int), 0, 255); sj = np.clip((zs / size_m * 255).astype(int), 0, 255)
    p_con = np.clip(0.2 + 0.9 * (hgt / hmax) + (stand[sj, si] - 0.5) * 0.9, 0.03, 0.97)
    is_con = rng.random(len(xs)) < p_con
    small = rng.random(len(xs)) < 0.22
    total = 0
    for gno, (group, sel) in enumerate(((con, is_con & ~small), (con_small, is_con & small), (bro, ~is_con & ~small), (bro_small, ~is_con & small))):
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            continue
        if weights:
            w = np.array([weights.get(m["p"], (1.0, 1.0))[1 if gno < 2 else 0] for m in group], float)
            pick = rng.choice(len(group), len(idx), p=w / w.sum())
        else:
            pick = rng.integers(0, len(group), len(idx))
        for gi, model in enumerate(group):
            ii = idx[pick == gi]
            if len(ii):
                if varied:   # young and old trees side by side, and whole stands that run taller or shorter
                    tallest = 46.0 / max(float(Catalog.size(model)[1]), 1.0)   # giants are not blown up any further
                    sc = np.clip((0.62 + rng.random(len(ii)) ** 1.5 * 0.95) * (0.85 + 0.4 * stand[sj[ii], si[ii]]), 0.55, min(1.75, max(0.8, tallest)))
                else:
                    sc = 0.85 + rng.random(len(ii)) * 0.35
                objs.add_many(model, xs[ii], zs[ii], rng.random(len(ii)) * 360.0, sc, tag="tree", sink=0.25)
                total += len(ii)
    # bushes: forest edge and tall grass
    bushes = _blend(cat.bushes(), mod_bushes, share)
    nb = 0
    if bushes:
        d2 = 13.0
        n2 = int(size_m / d2)
        gx, gz = np.meshgrid(np.arange(n2), np.arange(n2))
        bx = (gx + rng.random((n2, n2))).ravel() * d2
        bz = (gz + rng.random((n2, n2))).ravel() * d2
        px = np.clip((bx / mpp).astype(int), 0, S - 1); py = np.clip(((size_m - bz) / mpp).astype(int), 0, S - 1)
        near = np.zeros(len(bx), dtype=bool)
        for ox, oy in ((9, 0), (-9, 0), (0, 9), (0, -9)):
            near |= forest_mask[np.clip(py + oy, 0, S - 1), np.clip(px + ox, 0, S - 1)] > 0
        from .surface import TALL, GRASS
        c = cls[py, px]
        ok = (forest_mask[py, px] == 0) & (((c == TALL) & (rng.random(len(bx)) < 0.3)) | ((c == GRASS) & near & (rng.random(len(bx)) < 0.6)))
        if varied:   # undergrowth inside the forest as well: ferns and low plants between the trunks
            ok |= (forest_mask[py, px] > 0) & (rng.random(len(bx)) < 0.28)
            from .surface import jungle_floor as _jf2, FOREST as _F
            if _jf2(spec):   # and scattered over the open jungle floor, away from the building sites
                far_ok = np.ones(len(bx), dtype=bool)
                for l in locs:
                    rr = float(l.get("radius", 0)) * 1.3 + 20.0
                    far_ok &= (bx - l["x"]) ** 2 + (bz - l["z"]) ** 2 > rr * rr
                ok |= (forest_mask[py, px] == 0) & ((c == _F) | (c == TALL)) & far_ok & (rng.random(len(bx)) < 0.10)
        ok &= ~occ.lookup(bx, bz)
        bx, bz = bx[ok], bz[ok]
        pick = rng.integers(0, len(bushes), len(bx))
        for gi, model in enumerate(bushes):
            ii = np.nonzero(pick == gi)[0]
            if len(ii):
                objs.add_many(model, bx[ii], bz[ii], rng.random(len(ii)) * 360.0, 0.8 + rng.random(len(ii)) * 0.5, tag="bush")
                nb += len(ii)
    log(f"Forests: {total:,} trees and {nb:,} bushes")
    return total + nb


# ---------------------------------------------------------------- locations

def _fit(model, max_side):
    w, _, d = Catalog.size(model)
    return max(w, d) <= max_side


def _place_building(objs, occ, model, x, z, heading, rng, tag, flat_tol=0.6):
    """Centre the footprint on (x,z) with its long side along `heading`. Returns True if placed."""
    w, _, d = Catalog.size(model)
    yaw = heading if d >= w else heading + 90.0
    if rng.random() < 0.5:
        yaw += 180.0
    fw, fd = (w, d) if d >= w else (d, w)  # across, along (relative to heading)
    if not occ.rect_free(x, z, heading, fw, fd, 0.5):
        return False
    t = math.radians(heading)
    ax, az, dx, dz = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
    cs = [(x + ax * a + dx * b, z + az * a + dz * b) for a in (-fw / 2, fw / 2) for b in (-fd / 2, fd / 2)]
    hs = [float(objs.ground(cx, cz)) for cx, cz in cs]
    if min(hs) < 1.2 or max(hs) - min(hs) > flat_tol:
        return False
    # model origin from footprint centre
    cx, _, cz = Catalog.centre(model)
    ty = math.radians(yaw)
    bax, baz, bdx, bdz = math.cos(ty), -math.sin(ty), math.sin(ty), math.cos(ty)
    ox, oz = x - (bax * cx + bdx * cz), z - (baz * cx + bdz * cz)
    objs.add(model, ox, oz, yaw, tag=tag)
    occ.mark_rect(x, z, heading, fw, fd, 2.0)
    return True


def _line_buildings(objs, occ, cat, pool, points, road_w, rng, tag, gap=(5.0, 14.0), setback=5.0, fill=0.85, limit=10 ** 9):
    """Buildings down both sides of a street polyline."""
    if not pool:
        return 0
    path, _ = _resample(points, 1.0)
    if len(path) < 12:
        return 0
    tang = np.gradient(path, axis=0)
    head = np.degrees(np.arctan2(tang[:, 0], tang[:, 1]))
    placed = 0
    for side in (1, -1):
        i = int(rng.integers(4, 12))
        while i < len(path) - 6 and placed < limit:
            model = pool[int(rng.integers(0, len(pool)))]
            w, _, d = Catalog.size(model)
            along, across = max(w, d), min(w, d)
            j = min(len(path) - 1, i + int(along / 2))
            t = math.radians(head[j])
            ax, az = math.cos(t), -math.sin(t)
            off = side * (road_w / 2 + setback + across / 2)
            x, z = path[j, 0] + ax * off, path[j, 1] + az * off
            if rng.random() < fill and _place_building(objs, occ, model, x, z, head[j], rng, tag):
                placed += 1
                i = j + int(along / 2 + rng.uniform(*gap))
            else:
                i += int(rng.uniform(6, 12))
    return placed


def _pools(cat):
    S = "dz\\structures\\"
    p = dict(
        houses=cat.find(r"\\residential\\houses\\house_", S, 6, 26),
        blocks=cat.find(r"\\residential\\(houseblocks|tenements)\\", S, 10, 60),
        stores=cat.find(r"\\residential\\(stores|offices|police|medical)\\", S, 8, 45),
        sheds=cat.find(r"\\(residential\\sheds|industrial\\(sheds|garages))\\", S, 3, 30),
        farms=cat.find(r"\\industrial\\farms\\", S, 6, 45),
        church=cat.find(r"\\specific\\churches\\", S, 8, 50),
        industrial=cat.find(r"\\industrial\\(sheds|garages|houses|misc|construction)\\", S, 6, 60),
        stacks=cat.find(r"\\industrial\\(smokestacks|tanks|watertowers)\\", S, 3, 40),
        containers=cat.find(r"\\industrial\\containers\\container_1[a-d]", S, 4, 14),
        harbour=cat.find(r"\\industrial\\harbour\\(warehouse|boathouse|.*office|harbour_crane|pier_crane)", S, 6, 60),
        barracks=cat.find(r"\\military\\houses\\mil_barracks", S, 6, 40),
        tents=cat.find(r"\\military\\(tents|improvised|misc)\\.*tent", S, 3, 30),
        towers=cat.find(r"\\military\\.*(guardtower|guardhouse|watchtower|controltower|guardbox)", S, 2, 25),
        hbarrier=cat.find(r"\\(military|walls)\\.*hbarrier.*(big|5m|10m)", S, 3, 14) or cat.find(r"\\.*hbarrier", S, 3, 14),
        milwall=cat.find(r"\\walls\\(wall_indcnc_4|wall_milcnc_4|wall_tincom_3)\.p3d$", S, 2, 12) or cat.find(r"\\walls\\wall_indfnc_9\.p3d$", S, 2, 12),
        hangars=cat.find(r"\\(military\\airfield|specific\\airfields)\\.*(hangar|shelter|atc|control)", S, 8, 90),
        airmisc=cat.find(r"\\military\\airfield\\", S, 2, 40),
        camp=cat.find(r"\\specific\\(forest|refugeecamp)\\", S, 2, 20),
        castle=cat.find(r"\\specific\\(castles|castle|towers)\\.*(bergfrit|donjon|tower|gate)", S, 4, 40),
        runway=cat.by_path.get(S + "roads\\parts\\runway_main.p3d"),
        taxi=cat.by_path.get(S + "roads\\parts\\taxiway_25.p3d"),
    )
    return p


RESIDENTIAL = ("houses", "blocks", "stores", "sheds", "farms", "church")


def mod_pools(cat, roles, off=()):
    """{mod name: {pool name: [models]}} plus tree and bush lists, from the roles sheet, for mods that are switched on."""
    from .roles import POOL_OF
    off = {o.lower() for o in off}
    per, trees, bushes = {}, [], []
    for m in cat.models:
        r = roles.get(m["p"])
        src = m.get("src", "")
        if not r or src.lower() in off:
            continue
        w, _, d = Catalog.size(m)
        if r == "tree":
            trees.append(m)
        elif r == "bush":
            bushes.append(m)
        elif r in POOL_OF and min(w, d) > 0.2:
            per.setdefault(src, {}).setdefault(POOL_OF[r], []).append(m)
        elif r == "wall" and 3.0 <= max(w, d) <= 8.5 and 1.0 <= Catalog.size(m)[1] <= 3.3 and min(w, d) < 1.2 \
                and not re.search(r"pillar|pole|gate|door|broken|damaged|destroyed|hole|_end|wire|boom|rail|half", m["p"].split("\\")[-1]):
            per.setdefault(src, {}).setdefault("_walls", []).append(m)
    return per, trees, bushes


def apply_mods(pools, per, share):
    """Returns (shared pools with mod models blended in for everything that is not a town, town styles)."""
    out = dict(pools)
    for key in pools:
        if key in RESIDENTIAL or key in ("runway", "taxi"):
            continue
        extra = [m for mp in per.values() for m in mp.get(key, [])]
        out[key] = _blend(pools[key], extra, share)
    styles = {}
    for src, mp in per.items():
        if len(mp.get("houses", [])) >= 4:
            st = dict(out)
            for key in RESIDENTIAL:
                st[key] = list(mp.get(key, []))
            st["_walls"] = list(mp.get("_walls", []))
            if not st["sheds"]:
                st["sheds"] = pools["sheds"]
            styles[src] = st
    return out, styles


def _roads_in(roads_laid, x, z, r):
    """Portions of laid road polylines that fall inside a location."""
    out = []
    for pts in roads_laid:
        run = [(px, pz) for px, pz in pts if (px - x) ** 2 + (pz - z) ** 2 <= r * r]
        if len(run) >= 3:
            out.append(run)
    return out


def build_settlement(objs, cat, occ, loc, pools, roads_laid, rng):
    x, z, r = loc["x"], loc["z"], loc["radius"]
    kind = loc["type"]
    tag = loc["id"]
    streets = [(pts, 9.0) for pts in _roads_in(roads_laid, x, z, r * 0.95)]
    # side streets on a loose grid, turned to a random bearing
    base = rng.uniform(0, 180)
    spacing = {"city": 62.0, "town": 70.0, "village": 85.0}[kind]
    reach = r * (0.82 if kind != "village" else 0.6)
    lines = []
    for axis in (0.0, 90.0):
        t = math.radians(base + axis)
        dx, dz = math.sin(t), math.cos(t)
        ax, az = math.cos(t), -math.sin(t)
        k = int(reach / spacing)
        for o in range(-k, k + 1):
            if kind == "village" and (axis == 90.0 and o != 0):
                continue
            off = o * spacing + rng.uniform(-8, 8)
            half = math.sqrt(max(reach ** 2 - off ** 2, 0.0))
            if half < 35:
                continue
            a = (x + ax * off - dx * half, z + az * off - dz * half)
            b = (x + ax * off + dx * half, z + az * off + dz * half)
            lines.append([a, b])
    for ln in lines:
        laid = lay_road(objs, cat, occ, [ln[0], ln[1]], "city", tag=tag)
        if len(laid) >= 3:
            streets.append((laid, 9.0))
    placed = 0
    core, rural = pools["houses"], pools["houses"] + pools["sheds"] + pools["farms"]
    if kind == "city":
        if pools["church"]:
            placed += _line_buildings(objs, occ, cat, pools["church"], streets[0][0] if streets else [], 9.0, rng, tag, limit=1)
        mix = pools["blocks"] * 2 + pools["stores"] + pools["houses"]
    elif kind == "town":
        if pools["church"]:
            placed += _line_buildings(objs, occ, cat, pools["church"], streets[0][0] if streets else [], 9.0, rng, tag, limit=1)
        mix = pools["houses"] * 3 + pools["stores"] + pools["blocks"]
    else:
        mix = rural
    mix = mix or core
    for pts, w in streets:
        placed += _line_buildings(objs, occ, cat, mix, pts, w, rng, tag,
                                  gap=(4.0, 10.0) if kind == "city" else (6.0, 18.0), fill=0.9 if kind != "village" else 0.7)
    # back-yard sheds
    if pools["sheds"]:
        for _ in range(int(placed * 0.25)):
            a = rng.uniform(0, 2 * math.pi); d = rng.uniform(20, reach)
            _place_building(objs, occ, pools["sheds"][int(rng.integers(0, len(pools["sheds"])))],
                            x + math.sin(a) * d, z + math.cos(a) * d, rng.uniform(0, 360), rng, tag)
    return placed


def build_compound(objs, cat, occ, loc, pools, rng, big=False):
    """FOB / military base: fenced square with rows of tents and barracks, towers at the corners."""
    x, z, r = loc["x"], loc["z"], loc["radius"]
    tag = loc["id"]
    half = r * 0.72
    yaw0 = rng.uniform(0, 90)
    t = math.radians(yaw0)
    ax, az, dx, dz = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)

    def w2(a, b):
        return x + ax * a + dx * b, z + az * a + dz * b
    placed = 0
    walls = pools["hbarrier"] or pools["milwall"] or [None]
    wall = walls[int(rng.integers(0, len(walls)))]
    if wall:
        ww, _, wd = Catalog.size(wall)
        seg = max(ww, wd)
        along_x = ww >= wd
        n = max(2, int(math.ceil(2 * half / seg)))
        for side in range(4):
            for k in range(n):
                s = -half + (k + 0.5) * seg
                if s > half:
                    continue
                a, b = ((s, -half), (half, s), (-s, half), (-half, -s))[side]
                px, pz = w2(a, b)
                if occ.taken(px, pz, 2.0):  # a road comes through here: leave it open as a gate
                    continue
                heading = yaw0 + side * 90.0 + (0.0 if along_x else 90.0)
                cx, _, cz = Catalog.centre(wall)
                ty = math.radians(heading)
                ox = px - (math.cos(ty) * cx + math.sin(ty) * cz)
                oz = pz - (-math.sin(ty) * cx + math.cos(ty) * cz)
                if float(objs.ground(px, pz)) > 1.0:
                    objs.add(wall, ox, oz, heading, tag=tag)
                    placed += 1
        for a in np.linspace(-half, half, 12):
            for (p, q) in ((a, -half), (a, half), (-half, a), (half, a)):
                px, pz = w2(p, q)
                occ.mark_disc(px, pz, 2.5)
    if pools["towers"]:
        tw = pools["towers"][int(rng.integers(0, len(pools["towers"])))]
        for a, b in ((-1, -1), (1, 1)) if not big else ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            px, pz = w2(a * (half - 7), b * (half - 7))
            placed += _place_building(objs, occ, tw, px, pz, yaw0, rng, tag)
    inside = (pools["barracks"] if big else []) + pools["tents"] + (pools["barracks"][:2] if not big else [])
    inside = inside or pools["barracks"] or pools["sheds"]
    rows = np.arange(-half + 16, half - 10, 20.0)
    yard_side = (rng.random() < 0.5, rng.random() < 0.5)
    for ri, b in enumerate(rows):
        a = -half + 14
        while a < half - 12 and inside:
            m = inside[int(rng.integers(0, len(inside)))]
            w, _, d = Catalog.size(m)
            px, pz = w2(a + max(w, d) / 2, b)
            if abs(a + max(w, d) / 2) < 8 and b < -half + 30:  # keep the gate lane open
                a += 10
                continue
            # uneven on purpose: rows wander, some slots stay empty, one quarter is left open as a yard
            open_yard = (a > 0) == yard_side[0] and (b > 0) == yard_side[1]
            if not open_yard and rng.random() > 0.22:
                jx, jz = w2(a + max(w, d) / 2 + rng.uniform(-1.5, 1.5), b + rng.uniform(-3.5, 3.5))
                if _place_building(objs, occ, m, jx, jz, yaw0 + 90.0 + (90.0 if rng.random() < 0.2 else 0.0), rng, tag):
                    placed += 1
            a += max(w, d) + rng.uniform(4, 13)
    return placed


def build_airfield(objs, cat, occ, loc, pools, rng, part="all"):
    """part: 'runway' lays only the strip (done before roads so they stop at its edge), 'rest' the buildings."""
    x, z, tag = loc["x"], loc["z"], loc["id"]
    strip = loc.get("strip") or dict(length=800, width=120)
    L = strip["length"]
    a = math.radians(loc.get("angle", 0.0))  # surface.py: angle 0 = east-west, anticlockwise
    ux, uz = math.cos(a), math.sin(a)       # along the runway (east, north)
    heading = math.degrees(math.atan2(ux, uz))
    placed = 0
    rw = pools["runway"]
    if rw and part in ("all", "runway"):
        plen = Catalog.size(rw)[2]
        n = max(2, int(L / plen))
        sx, sz = x - ux * (n * plen / 2), z - uz * (n * plen / 2)
        for k in range(n):
            objs.add(rw, sx + ux * k * plen, sz + uz * k * plen, heading, tag=tag)
            placed += 1
        for s in np.linspace(0, n * plen, int(n * plen / 6)):
            occ.mark_disc(sx + ux * s, sz + uz * s, 24.0)
    if part == "runway":
        return placed
    # apron side: perpendicular (left of heading)
    nx, nz = -uz, ux
    off = strip["width"] / 2 + 40
    if pools["taxi"]:
        a0 = (x + nx * (strip["width"] / 2 - 20) - ux * L * 0.22, z + nz * (strip["width"] / 2 - 20) - uz * L * 0.22)
        a1 = (x + nx * (strip["width"] / 2 - 20) + ux * L * 0.22, z + nz * (strip["width"] / 2 - 20) + uz * L * 0.22)
        lay_road(objs, cat, occ, [a0, a1], "taxiway", tag=tag, avoid_existing=False)
    pool = pools["hangars"] or pools["airmisc"] or pools["sheds"]
    s = -L * 0.2
    while s < L * 0.2 and pool:
        m = pool[int(rng.integers(0, len(pool)))]
        w, _, d = Catalog.size(m)
        px, pz = x + nx * (off + min(w, d) / 2) + ux * s, z + nz * (off + min(w, d) / 2) + uz * s
        if _place_building(objs, occ, m, px, pz, heading, rng, tag, flat_tol=1.0):
            placed += 1
        s += max(w, d) + rng.uniform(10, 25)
    return placed


def build_cluster(objs, cat, occ, loc, pool, rng, count, extra=None, spread=0.7):
    """Loose cluster of buildings (industrial sites, ports, camps, castles, generic points of interest)."""
    x, z, r, tag = loc["x"], loc["z"], loc["radius"], loc["id"]
    placed = 0
    tries = 0
    base = rng.uniform(0, 90)
    while placed < count and tries < count * 12 and pool:
        tries += 1
        m = pool[int(rng.integers(0, len(pool)))]
        ang = rng.uniform(0, 2 * math.pi); d = rng.uniform(0, r * spread)
        if _place_building(objs, occ, m, x + math.sin(ang) * d, z + math.cos(ang) * d, base + (0 if rng.random() < 0.7 else 90), rng, tag, flat_tol=1.0):
            placed += 1
    for m in (extra or [])[:3]:
        for _ in range(8):
            ang = rng.uniform(0, 2 * math.pi); d = rng.uniform(r * 0.2, r * spread)
            if _place_building(objs, occ, m, x + math.sin(ang) * d, z + math.cos(ang) * d, base, rng, tag, flat_tol=1.2):
                placed += 1
                break
    return placed


_WORK_DRIVE = [None]
_LEAVE_OUT = [("rail", "lights", "rocks", "trees")]
_SKIP = {"rail": re.compile(r"\\rail\\tracks\\|\\rail\\misc\\rail_(?!platform)|lamp_rail", re.I),
         "lights": re.compile(r"\\lamp_|trafficlights", re.I),
         "power": re.compile(r"\\power\\power_(pole|wire|hv_|vhv_)", re.I)}


def _left_out(path, keep=()):
    """True when this piece of a copied place is one the user asked to leave behind (train tracks, street lights...).
    keep: kinds this particular place keeps anyway (a rail depot keeps its tracks, a power station its pylons)."""
    return any(k in _SKIP and k not in keep and _SKIP[k].search(path) for k in _LEAVE_OUT[0])


_JOB_KEEPS = {"rail": ("rail",), "power": ("power",), "harbour": ("rail",)}


def _leans_by_itself(model_path):
    """True for a model made to lie along the land (pavement, kerbs, ground litter)."""
    try:
        from . import edits as _ed
        return bool(_ed.follows_slope(model_path, _WORK_DRIVE[0] or "?:\\"))
    except Exception:
        return False


_DEBUG_HANG = None
_ROAD_PART = re.compile(r"\\roads\\parts\\", re.I)
_NO_COPY = re.compile(r"terrain_occluder|spawnpoint|forestpatch|activsurface|\\proxy\\", re.I)   # helpers that mean nothing off their own map
_HANGS = re.compile(r"power_wire|wires?_|\\power\\power_(hv|vhv)", re.I)                      # held up by what they hang from


def _draped(objs, m, x, z, yaw_deg, scale, above):
    """The 12 numbers for a flat piece laid along the land at (x, z): tipped to the ground under its whole length.
    A paper-thin piece (a stretch of road) is then raised just enough that no corner of it is under the land; a
    piece with some thickness (a kerb, a pavement slab) keeps the height over the ground it had on its own map."""
    from . import edits as _ed
    sx, sy, sz = Catalog.size(m)
    reach = float(np.clip(max(sx, sz) * scale / 2.0, 2.0, 9.0))
    mat = np.array(_ed.on_slope([x, 0.0, z], yaw_deg, scale, lambda a, b: float(objs.ground_true(a, b)), lift=0.0, reach=reach))
    side, up, fwd, pos = mat[0:3], mat[3:6], mat[6:9], mat[9:12].copy()
    if sy * scale > 0.12:
        pos[1] += float(np.clip(above, -0.3, 1.5))
    else:
        us = np.linspace(-sx / 2, sx / 2, 4)          # a placed piece is held by the middle of its box
        vs = np.linspace(-sz / 2, sz / 2, max(3, int(sz * scale / 3.0) + 1))
        uu, vv = np.meshgrid(us, vs)
        pts = pos[None, None, :] + uu[..., None] * side + vv[..., None] * fwd
        poke = float((objs.ground_top(pts[..., 0], pts[..., 2]) - pts[..., 1]).max())
        pos[1] += max(poke, 0.0) + 0.04 + float(np.clip(above, 0.0, 0.12))
    return tuple(float(v) for v in np.concatenate([side, up, fwd, pos]))


def piece_ground(loc, place, width=None):
    """(x, z, height) for every piece of a copied place: where it will stand and the height of the ground it stood on
    in its own map, moved to its new place. The land is fitted to these before anything is built."""
    turn = math.radians(float((loc.get("place") or {}).get("turn", 0.0)))
    c, s_ = math.cos(turn), math.sin(turn)
    x0, z0 = loc["x"], loc["z"]
    base = float(loc.get("height", 0.0))
    floor = loc.get("_sea_floor")
    out = []
    for row in place["objects"]:
        if len(row) < 9:
            continue
        mi, dx, dz, rel = row[0], row[1], row[2], float(row[5])
        path = place["models"][mi]
        if _left_out(path) or _NO_COPY.search(path) or _HANGS.search(path):
            continue
        if floor is not None and rel < floor:
            rel = floor
        x, z = x0 + dx * c + dz * s_, z0 - dx * s_ + dz * c
        out.append((x, z, base + rel))
        if _ROAD_PART.search(path):
            # a road is level from kerb to kerb: the ground right across it takes the height under its middle.
            # Only across the road itself (its own width): further out is the pavement, which stands higher.
            half = 0.4 * float(width(path)) if width else 2.5
            if half > 0.5:
                yw = math.radians(float(row[3]) + math.degrees(turn))
                sx, sz = math.cos(yw), -math.sin(yw)
                for k in (-half, -half / 2, half / 2, half):
                    out.append((x + sx * k, z + sz * k, base + rel))
    return out


def transplant(objs, cat, occ, loc, place, rng, log):
    """Rebuilds a place learned from a finished map, piece for piece, on the ground it was built on."""
    turn = float((loc.get("place") or {}).get("turn", 0.0))
    t = math.radians(turn)
    c, s_ = math.cos(t), math.sin(t)
    x0, z0, tag = loc["x"], loc["z"], loc["id"]
    base = float(loc.get("height", 0.0))
    made = missing = wet = skipped = hanging = 0
    pending = []
    keeps = _JOB_KEEPS.get(loc.get("job"), ())
    for row in place["objects"]:
        mi, dx, dz, yaw, scale, rel = row[:6]
        if _left_out(place["models"][mi], keeps):
            skipped += 1
            continue
        pitch, roll = (float(row[6]), float(row[7])) if len(row) >= 8 else (0.0, 0.0)
        m = cat.by_path.get(place["models"][mi])
        if m is None:
            missing += 1
            continue
        x, z = x0 + dx * c + dz * s_, z0 - dx * s_ + dz * c  # clockwise turn, matching the yaw convention
        if not (2 < x < objs.size_m - 2 and 2 < z < objs.size_m - 2):
            wet += 1
            continue
        yw = yaw + turn
        if len(row) >= 9:
            # Learned with the map's own land. A piece goes back at the height over the ground it had there, with
            # the tip its makers gave it. Flat pieces that lie on the land (road pieces, pavement) are laid along
            # the new land instead: the map file has to hold their tilt, the game does not do it for built-in pieces.
            from . import edits as _ed
            path = m["p"]
            if _NO_COPY.search(path):
                continue
            w, _, d = Catalog.size(m)
            above = float(row[8])
            sc = float(scale)
            if float(objs.ground(x, z)) < 0.3 and above < 0.5 and not place.get("coastal"):
                wet += 1
                continue
            road = bool(_ROAD_PART.search(path))
            if road:
                # only the paper-thin road pieces are laid along the land. Fences, walls, kerbs and pavement go
                # back exactly as their own map had them (level, at the same height over the same ground): tipping
                # them to the slope leaned fences sideways and lifted pavement off the ground.
                pending.append((0.0, 0, None, (m, x, z, yw, sc, 0.0, w, d)))
                continue
            # Every piece goes back exactly where it stood relative to the rest of its place: the ground under it
            # has already been fitted to the ground it had (terrain.fit_to_pieces), so nothing is guessed from the
            # new land, and walls, steps and doorways line up with each other as their makers built them.
            gy = base + float(rel)
            tall = (float(m["max"][1]) - float(m["min"][1])) * sc
            bottom, top = above - tall / 2.0, above + tall / 2.0      # a placed piece is held by the middle of its box
            pending.append((bottom, 1, (x, z, 0.5 * math.hypot(w, d) * sc, bottom + float(rel), top + float(rel), bool(_HANGS.search(path))),
                            (m, x, gy + above, z, yw, pitch, roll, sc, w, d)))
            continue
        if (abs(pitch) >= 0.5 or abs(roll) >= 0.5) and not _leans_by_itself(m["p"]):
            # the map's makers tipped this piece by hand (a pavement slab up a hill street, a leaning pole): built
            # in with the same tip and at the same height over its ground, or a sloping street comes out as steps
            from . import edits as _ed
            w, _, d = Catalog.size(m)
            y = base + float(rel) + Catalog.centre(m)[1] * float(scale)
            objs.mats.append(_ed.matrix([x, y, z], [yw, pitch, roll], float(scale)))
            objs.names.append(m["p"])
            objs.tags.append(tag)
            if max(w, d) > 3.0:
                occ.mark_rect(x, z, yw, w * scale, d * scale, 1.0)
            else:
                occ.mark_disc(x, z, 1.0)
            made += 1
            continue
        w, _, d = Catalog.size(m)
        cx, _, cz = Catalog.centre(m)
        ty = math.radians(yw)
        ox = x - (math.cos(ty) * cx + math.sin(ty) * cz) * scale
        oz = z - (-math.sin(ty) * cx + math.cos(ty) * cz) * scale
        # keep anything that stood above or below the ground (piers, roof items, stacked crates) at its real height
        lift = (base + float(rel)) - float(objs.ground(ox, oz))
        if abs(lift) < 0.7:
            lift = 0.0
        if lift == 0.0 and float(objs.ground(ox, oz)) < 0.3 and not place.get("coastal"):
            wet += 1
            continue
        objs.add(m, ox, oz, yw, scale=float(scale), tag=tag, sink=-lift)
        if max(w, d) > 3.0:
            occ.mark_rect(x, z, yw, w * scale, d * scale, 1.0)
        else:
            occ.mark_disc(x, z, 1.0)
        made += 1
    # Pieces that stood high off the ground stay only if something that was also copied holds them up. (The
    # platform, bridge or building they stood on may be a model from that map's own mod, which is not copied.)
    from . import edits as _ed
    held = {}
    for bottom, solid, sup, put in sorted(pending, key=lambda q: q[0]):
        if not solid:
            m, x, z, yw, sc, lift, w, d = put
            objs.mats.append(_draped(objs, m, x, z, yw, sc, lift))
        else:
            sx_, sz_, rad, b_abs, t_abs, hangs = sup
            m_ = put[0]
            big = max(put[8], put[9]) * put[7] > 10.0          # a building: only left out when it is plainly in the air
            if bottom > (7.0 if big else 3.0) and not hangs:
                ok = False
                ci, cj = int(sx_ // 8), int(sz_ // 8)
                for gi in range(ci - 4, ci + 5):
                    for gj in range(cj - 4, cj + 5):
                        for ox, oz, orad, ob, ot in held.get((gi, gj), ()):
                            if ot >= b_abs - 1.5 and ob < b_abs and math.hypot(ox - sx_, oz - sz_) <= orad + min(rad, 6.0):
                                ok = True
                                break
                        if ok:
                            break
                    if ok:
                        break
                if not ok:
                    hanging += 1
                    if _DEBUG_HANG is not None:
                        _DEBUG_HANG.append((place["map"], put[0]["p"], round(bottom, 1)))
                    continue
            held.setdefault((int(sx_ // 8), int(sz_ // 8)), []).append((sx_, sz_, min(rad, 30.0), b_abs, t_abs))
            m, x, y, z, yw, pitch, roll, sc, w, d = put
            objs.mats.append(_ed.matrix([x, y, z], [yw, pitch, roll], sc))
        objs.names.append(m["p"])
        objs.tags.append(tag)
        if max(w, d) > 3.0:
            occ.mark_rect(x, z, yw, w * sc, d * sc, 1.0)
        else:
            occ.mark_disc(x, z, 1.0)
        made += 1
    trees = 0
    for mi, dx, dz, yaw, scale in place.get("nature", []):
        rocky = "\\rocks" in place["models"][mi].lower()
        if ("rocks" if rocky else "trees") in _LEAVE_OUT[0]:
            continue
        m = cat.by_path.get(place["models"][mi])
        if m is None:
            continue
        x, z = x0 + dx * c + dz * s_, z0 - dx * s_ + dz * c
        if not (2 < x < objs.size_m - 2 and 2 < z < objs.size_m - 2) or float(objs.ground(x, z)) < 0.8 or occ.taken(x, z, 0.5):
            continue
        cx, _, cz = Catalog.centre(m)
        ty = math.radians(yaw + turn)
        objs.add(m, x - (math.cos(ty) * cx + math.sin(ty) * cz) * scale, z - (-math.sin(ty) * cx + math.cos(ty) * cz) * scale,
                 yaw + turn, scale=float(scale), tag="tree", sink=0.2)
        occ.mark_disc(x, z, 1.5)
        trees += 1
    note = f"copied from {place['map']} with its own ground ({place['buildings']} buildings, {made} objects, {trees} of its trees and rocks"
    if skipped:
        note += f", {skipped} left behind as you asked"
    if hanging:
        note += f", {hanging} left out because what they stood on was not copied"
    if missing:
        note += f", {missing} left out because their models are not in the asset library"
    if wet:
        note += f", {wet} left out because they fell in water or off the map"
    log(f"  {loc['name']}: " + note + ")")
    return made


def _clip_road(points, sites):
    """Drops the parts of a connecting road that would run through a copied place, which has its own streets."""
    runs, cur = [], []
    for px, pz in points:
        inside = any((px - sx) ** 2 + (pz - sz) ** 2 < (sr * 0.9) ** 2 for sx, sz, sr in sites)
        if inside:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
        else:
            cur.append([px, pz])
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def populate(h, spec, locs, roads, forest_mask, cls, library, log, progress=lambda f: None, mods=None):
    """Returns Objects. mods: dict(roles={path: role}, off=[mod names], share=0..1, trees=bool) or None."""
    size_m = spec["size_m"]
    rng = np.random.default_rng(int(spec.get("seed", 1)) + 2024)
    cat = Catalog(library)
    objs = Objects(h, size_m)
    occ = Occupancy(size_m)
    pools = _pools(cat)
    styles, m_trees, m_bushes, share = {}, [], [], 0.0
    if mods and mods.get("roles"):
        share = float(np.clip(mods.get("share", 0.5), 0.0, 1.0))
        per, m_trees, m_bushes = mod_pools(cat, mods["roles"], mods.get("off") or ())
        if share > 0 and per:
            pools, styles = apply_mods(pools, per, share)
            log("Mod assets in use: " + ", ".join(f"{k} ({sum(len(v) for v in mp.values())})" for k, mp in sorted(per.items())))
        if not mods.get("trees"):
            m_trees, m_bushes = [], []
    style_names = sorted(styles)

    from .nature import gen2 as _g2
    _gen2_lines = _g2(spec)          # new maps: road lines without the old hook at their ends (_smooth_line)
    # 1. runways first, so connecting roads stop at the edge of the strip; then the roads
    _WORK_DRIVE[0] = spec.get("_work_drive")
    lo = spec.get("leave_out")
    _LEAVE_OUT[0] = tuple(lo) if isinstance(lo, (list, tuple)) else ()
    for loc in locs:
        if loc["type"] == "airfield" and not loc.get("place"):
            build_airfield(objs, cat, occ, loc, pools, rng, part="runway")
    by_key = {(p["map"], p["x"], p["z"]): p for p in (library.get("_places") or [])}
    copies = {}
    for loc in ([] if spec.get("land_only") else locs):
        pl = loc.get("place")
        if pl and (pl.get("map"), pl.get("x"), pl.get("z")) in by_key:
            copies[loc["id"]] = by_key[(pl["map"], pl["x"], pl["z"])]
    copied_sites = [(l["x"], l["z"], l["radius"]) for l in locs if l["id"] in copies]
    copied_sites += [(o["x"], o["z"], o["radius"] * 1.25) for o in (spec.get("_own_sites") or [])]      # your own builds have their own streets
    n_pre = objs.count()
    laid_all = []
    land_only = bool(spec.get("land_only"))
    # Where a road reaches a copied place it carries on from the open end of one of that place's own streets:
    # same road type, same line, no gap. Everywhere else it is laid piece after piece along a smoothed line.
    ends_of = {l["id"]: open_road_ends(l, copies[l["id"]], cat) for l in locs if l["id"] in copies}
    copied_locs = [l for l in locs if l["id"] in copies]

    def street_end(line):
        """The open street end this end of the line should carry on from: close to it, and pointing the way the
        road goes on from there (a street pointing back into the place would make the road loop round)."""
        pt = line[0]
        far = next((q for q in line if math.hypot(q[0] - pt[0], q[1] - pt[1]) > 70.0), line[-1])
        best = None
        for l in copied_locs:
            if math.hypot(pt[0] - l["x"], pt[1] - l["z"]) > float(l["radius"]) * 1.3 + 40.0:
                continue
            for e in ends_of.get(l["id"]) or []:
                # only the streets that leave the place: near one of its road exits and pointing outwards
                if l.get("exits") and min(math.hypot(e[0] - q[0], e[1] - q[1]) for q in l["exits"]) > 30.0:
                    continue
                ox, oz = e[0] - l["x"], e[1] - l["z"]
                if (ox * math.sin(math.radians(e[2])) + oz * math.cos(math.radians(e[2]))) < 0.3 * math.hypot(ox, oz):
                    continue
                d = math.hypot(e[0] - pt[0], e[1] - pt[1])
                go = math.degrees(math.atan2(far[0] - e[0], far[1] - e[1]))
                turn = abs((go - e[2] + 180) % 360 - 180)
                if d < 45.0 and turn < 60.0:
                    score = d + turn * 0.8
                    if best is None or score < best[0]:
                        best = (score, e)
        return best[1] if best else None

    def lead_in(e, line):
        """The line from a street end: straight out along the street for 18 m, then on to the rest of the route."""
        ex, ez, hh = e[0], e[1], math.radians(e[2])
        out = [(ex, ez), (ex + math.sin(hh) * 18.0, ez + math.cos(hh) * 18.0)]
        rest = [p for p in line if math.hypot(p[0] - ex, p[1] - ez) > 45.0]
        return out + [tuple(p) for p in rest]

    joins = 0
    # the map generator lays real roads too when its building spots ask for them: asphalt along the main road,
    # gravel to each spot, dirt for the country tracks
    lay_roads = (not land_only) or bool((spec.get("spots") or {}).get("roads"))
    for r in ([] if not lay_roads else sorted(roads, key=lambda r: (-1 if r.get("tier") == "highway" else {"main": 0, "track": 2}.get(r["kind"], 1)))):
        kind = r.get("road") if r.get("road") and _pieces(cat, r["road"]) else {"main": "asf2", "track": "mud"}.get(r["kind"], "grav")
        for pts in (_clip_road(r["points"], copied_sites) if copied_sites else [[p for p in r["points"]]]):
            if len(pts) < 2:
                continue
            line = [tuple(p) for p in _smooth_line(pts, edge_fix=_gen2_lines)]
            ea, eb = street_end(line), street_end(line[::-1])
            # an end that reaches into a copied place without meeting one of its streets stops at the place's edge:
            # a road from outside never runs in among a place's own streets
            def outside(q):
                return all(math.hypot(q[0] - l["x"], q[1] - l["z"]) > float(l["radius"]) * 1.0 for l in copied_locs)
            if not ea:
                while len(line) > 2 and not outside(line[0]):
                    line = line[1:]
            if not eb:
                while len(line) > 2 and not outside(line[-1]):
                    line = line[:-1]
            if len(line) < 3:
                continue
            line = _unhook(line)
            if len(line) < 3:
                continue
            if eb and not ea:
                line, ea, eb = line[::-1], eb, None
            k = kind
            if ea and ea[3] and _pieces(cat, ea[3]):
                k = ea[3]                  # the road keeps the type of the street it continues
            if ea:
                joins += 1
                laid = lay_route(objs, cat, occ, lead_in(ea, line), k, start_heading=ea[2], stop_on_road=True,
                                 cap_end=r["kind"] == "track")
            else:
                laid = lay_route(objs, cat, occ, line, k, stop_on_road=True, cap_end=r["kind"] == "track")
            if len(laid) >= 2:
                laid_all.append(laid)
    if joins:
        log(f"Roads: {joins} road ends carried on from the ends of copied streets.")
    if not land_only:
        for k_ in range(n_pre, len(objs.mats)):
            m_ = cat.by_path.get(objs.names[k_])
            if m_ is not None and objs.names[k_] not in _SIZE:
                sx_, _, sz_ = Catalog.size(m_)
                _SIZE[objs.names[k_]] = (sx_, sz_)
        bed_under_roads(objs, n_pre, copied_sites, log)
    # highways drawn by hand in Architect: one road type for all of them, laid with real road pieces
    hw = spec.get("_highways") or []
    if hw:
        kind = next((k for k in (str((spec.get("terrain") or {}).get("highway_road") or ""), "asf1", "asf2", "city") if k and _pieces(cat, k)), None)
        n_hw = objs.count()
        for pts in hw if kind else []:
            lay_road(objs, cat, occ, pts, kind, tag="road", avoid_existing=False, follow=True, max_len=13.5)
            for x, z in pts[::2]:
                occ.mark_disc(x, z, 9.0)        # a clear verge: no trees leaning over the road
        log(f"Highways: {objs.count() - n_hw:,} road pieces laid along {len(hw)} hand-drawn route{'s' if len(hw) != 1 else ''}"
            + (f" (road type {kind})." if kind else ". No road pieces were found in the asset library, so only the roadbed was made."))
    wild_roads = (spec.get("_wild") or {}).get("roads") or []
    if wild_roads:      # the island plan's own network: three kinds of road, each laid with real pieces
        n_w = objs.count()
        tiers = []
        for tier, kinds, verge in (("main", ("asf1", "asf2", "city"), 9.0), ("minor", ("asf2", "asf3", "asf1"), 7.5), ("track", ("grav", "mud"), 5.0)):
            if tier == "main":
                kinds = (str((spec.get("terrain") or {}).get("highway_road") or ""),) + kinds
            kind = next((k for k in kinds if k and _pieces(cat, k)), None)
            tiers.append((tier, kind, verge, Catalog.size(_pieces(cat, kind)[0][0])[0] / 2.0 if kind else 0.0))
        half = {t: hw for t, _, _, hw in tiers}
        dense = [(_resample([tuple(p) for p in pts], 2.0)[0] if len(pts) >= 2 else np.zeros((0, 2))) for _, pts in wild_roads]

        def meets(idx, pt):
            """Half the width of the road this end runs into, or 0 when it is a free end."""
            best = 0.0
            for j_, (t2, _) in enumerate(wild_roads):
                q = dense[j_]
                if j_ == idx or not len(q) or not half.get(t2):
                    continue
                if float((((np.asarray(q) - pt) ** 2).sum(1)).min()) < 36.0:
                    best = max(best, half[t2])
            return best

        for tier, kind, verge, _hw in tiers:
            cap = cat.by_path.get(f"dz\\structures\\roads\\parts\\{kind}_6konec.p3d") if kind else None
            for idx, (t, pts) in enumerate(wild_roads):
                if t != tier or not kind or len(pts) < 2:
                    continue
                line, _ = _resample([tuple(p) for p in pts], 1.0)
                if len(line) < 60:
                    lay_road(objs, cat, occ, [tuple(p) for p in pts], kind, tag="road", avoid_existing=False, follow=True, max_len=13.5)
                    continue
                # A free end is finished with the proper end piece. That model's faded edge is at its own starting
                # end, so it is laid pointing INTO the road, fade outwards. An end that meets another road gets no
                # end piece: the road runs on until it just overlaps the edge of the road it joins.
                m0, m1 = meets(idx, np.asarray(line[0])), meets(idx, np.asarray(line[-1]))
                if cap is None:
                    m0, m1 = m0 or 0.01, m1 or 0.01
                s0 = 11 if not m0 else max(1, int(m0 - 2.5))
                s1 = 9 if not m1 else max(1, int(m1 - 2.5))
                body = line[s0:len(line) - s1]
                laid = lay_road(objs, cat, occ, [tuple(q) for q in body], kind, tag="road", avoid_existing=False, follow=True,
                                max_len=13.5, tight=bool(m1))
                hd = lambda a, b: math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
                if not m0:
                    a0, a1 = line[5], line[11]
                    d0 = math.hypot(a1[0] - a0[0], a1[1] - a0[1]) or 1.0
                    e0 = (a1[0] - (a1[0] - a0[0]) / d0 * 6.25, a1[1] - (a1[1] - a0[1]) / d0 * 6.25)
                    objs.add_sloped(cap, e0[0], e0[1], hd(e0, a1), a1[0], a1[1], tag="road")
                if not m1 and len(laid) >= 2:
                    b1, b0 = laid[-1], laid[-2]
                    d1 = math.hypot(b1[0] - b0[0], b1[1] - b0[1]) or 1.0
                    e1 = (b1[0] + (b1[0] - b0[0]) / d1 * 6.25, b1[1] + (b1[1] - b0[1]) / d1 * 6.25)
                    objs.add_sloped(cap, e1[0], e1[1], hd(e1, b1), b1[0], b1[1], tag="road")
                if m1 and len(laid) >= 2:
                    spec.setdefault("_join_gaps", []).append(math.hypot(laid[-1][0] - line[-1][0], laid[-1][1] - line[-1][1]) - m1)
                for q in pts[::2]:
                    occ.mark_disc(q[0], q[1], verge)
        g_ = spec.get("_join_gaps") or []
        if g_:
            log(f"Island roads: {len(g_)} junction ends, worst gap {max(g_):.1f} m, deepest overlap {-min(g_):.1f} m.")
        log(f"Island roads: {objs.count() - n_w:,} road pieces laid.")
    for x, z, r in spec.get("_edit_clear") or []:   # buildings and walls placed by hand: no tree grows through them
        occ.mark_disc(x, z, r)
    for x, z in spec.get("_edit_deleted") or []:    # trees taken out by hand in the editor stay out
        occ.mark_disc(x, z, 1.6)
    for x, z, r in spec.get("_flat") or []:   # areas painted flat are building ground: kept clear of trees and bushes
        occ.mark_disc(x, z, r + 2.0)
    scatter_rocks(objs, cat, occ, spec, rng, log)
    for x, z, r in spec.get("_clear") or []:  # clearings painted by hand: no trees, bushes or lone clumps
        occ.mark_disc(x, z, r)
    log(f"Roads: {objs.count() - n_pre:,} road pieces laid")
    progress(0.2)

    # 2. locations
    summary = []
    for loc in ([] if land_only else locs):
        before = objs.count()
        t = loc["type"]
        if loc["id"] in copies:
            transplant(objs, cat, occ, loc, copies[loc["id"]], rng, log)
            summary.append((loc, objs.count() - before))
            continue
        if t in ("city", "town", "village"):
            style = None
            if style_names and rng.random() < share:
                style = style_names[int(rng.integers(0, len(style_names)))]
            from . import towns
            sp = styles[style] if style else pools
            _, theme, church = towns.build_town(objs, cat, occ, loc, sp, laid_all, rng, style, sp.get("_walls", ()) if style else ())
            loc["_theme"] = theme
        elif t in ("military_fob", "military_base"):
            from . import towns
            build_compound(objs, cat, occ, loc, pools, rng, big=t == "military_base")
            towns.dress_site(objs, cat, occ, loc, rng, "military")
        elif t == "airfield":
            from . import towns
            build_airfield(objs, cat, occ, loc, pools, rng, part="rest")
            towns.dress_site(objs, cat, occ, loc, rng, "airfield")
        elif t == "industrial":
            from . import towns
            build_cluster(objs, cat, occ, loc, [m for m in pools["industrial"] if "\\misc\\" not in m["p"]], rng, 12, pools["stacks"])
            towns.dress_site(objs, cat, occ, loc, rng, "industrial")
        elif t == "port":
            from . import towns
            build_cluster(objs, cat, occ, loc, pools["harbour"] + pools["containers"] * 2 + [m for m in pools["industrial"] if "\\misc\\" not in m["p"]][:6], rng, 14)
            towns.dress_site(objs, cat, occ, loc, rng, "port")
        elif t == "castle":
            build_cluster(objs, cat, occ, loc, pools["castle"], rng, 4, spread=0.45)
        elif t == "camp":
            build_cluster(objs, cat, occ, loc, pools["camp"] or pools["tents"], rng, 6, spread=0.6)
        else:
            build_cluster(objs, cat, occ, loc, pools["sheds"], rng, 2, spread=0.4)
        made = objs.count() - before
        summary.append((loc, made))
        log(f"  {loc['name']}: {made} objects" + (f" ({loc['_theme']} theme)" if loc.get("_theme") else ""))
    progress(0.5)

    # the little things between the places, before the forests so trees keep clear of them
    from . import nature as _nature
    v2 = _nature.gen2(spec) and isinstance(cls, np.ndarray)      # (a wipe check passes no ground map: places only)
    if v2:
        spec.setdefault("scatter_share", 1.0)          # as many little things as the real maps have
    from . import region as _region_
    if _region_.active(spec):
        # the region's networks: lakes and streams, railway, pylons and substations (before the little things,
        # so those keep clear of the track and the water)
        from . import networks as _networks
        _networks.place(objs, cat, occ, spec, rng, log, locs)
        from . import story as _story
        _story.tell(objs, cat, occ, roads, locs, spec, rng, log)
    elif spec.get("_lakes_hi") or spec.get("_streams"):
        # lakes and streams chosen directly (the map generator): their water, before the trees so none stand in it
        from . import networks as _networks
        _networks.place(objs, cat, occ, spec, rng, log, locs)
    if not land_only and (library.get("_scatter") or {}) and spec.get("scatter", True) is not False:
        place_scatter(objs, cat, occ, forest_mask, locs, spec, rng, log, library.get("_scatter"))
    if v2:
        # what real maps have between their places: wrecks along the roads, power lines beside them, rock
        # breaking out of the steep ground. Before the forests, so the trees keep clear of all of it.
        all_sites = list(locs) + [dict(x=o["x"], z=o["z"], radius=o["radius"]) for o in (spec.get("_own_sites") or [])]
        for o in spec.get("_own_sites") or []:     # nothing grows or stands on a levelled building spot
            if str(o.get("id", "")).startswith("Y"):
                if o.get("shape"):
                    from .shaping import mark_spot
                    mark_spot(occ, dict(x=o["x"], z=o["z"], r=o["r"], shape=o["shape"]))
                else:
                    occ.mark_disc(float(o["x"]), float(o["z"]), float(o["radius"]) * 1.1)
        if not land_only:   # the map generator is land, water, trees and roads only: no wrecks, no power lines
            _nature.road_wrecks(objs, cat, occ, roads, all_sites, spec, rng, log)
            _nature.power_lines(objs, cat, occ, roads, all_sites, spec, rng, log)
        _nature.natural_rocks(objs, cat, occ, spec, rng, log, all_sites)

    # 3. forests last, so trees keep clear of roads and buildings
    all_trees, all_bushes = [], []
    if mods and mods.get("roles"):
        _, all_trees, all_bushes = mod_pools(cat, mods["roles"], mods.get("off") or ())
    if spec.get("no_trees"):        # kinds of tree the map should not have at all
        ban_ = re.compile("|".join(re.escape(str(b).lower()) for b in spec["no_trees"]))
        all_trees = [m_ for m_ in all_trees if not ban_.search(m_["p"].lower())]
        all_bushes = [m_ for m_ in all_bushes if not ban_.search(m_["p"].lower())]
        objs.banned = ban_
    if v2:
        _nature.plant(objs, cat, occ, forest_mask, cls, spec, rng, log, locs=locs, mod_trees=m_trees, mod_bushes=m_bushes,
                      share=share, lib_trees=all_trees, lib_bushes=all_bushes)
    else:
        plant_forests(objs, cat, occ, forest_mask, cls, spec, rng, log, m_trees, m_bushes, share, all_trees, all_bushes, locs=locs)
    if spec.get("_wild"):       # palm and banana groves: neat rows on the farmland plots
        from . import layout as _layout
        kind_map = _layout.FIELDS.get("kind")
        stem_ = lambda m: m["p"].split("\\")[-1].lower()
        crops = [[m for m in cat.by_path.values() if re.search(rx_, stem_(m)) and 5.0 < Catalog.size(m)[1] < 20.0]
                 for rx_ in (r"^t_ju_banana|banana", r"palm_coconut|^t_cocos|coconut")]
        crops = [c_ for c_ in crops if c_]
        if kind_map is not None and crops:
            n_k = kind_map.shape[0]
            size = objs.size_m
            before = objs.count()
            for code, ang in ((3, 14.0), (5, 63.0)):
                t_ = math.radians(ang)
                half = size * 0.75
                U, V = np.meshgrid(np.arange(-half, half, 6.0), np.arange(-half, half, 7.5))
                xs = size / 2 + U * math.cos(t_) - V * math.sin(t_) + rng.normal(0, 0.35, U.shape)
                zs = size / 2 + U * math.sin(t_) + V * math.cos(t_) + rng.normal(0, 0.35, U.shape)
                ok_ = (xs > 5) & (xs < size - 5) & (zs > 5) & (zs < size - 5)
                xs, zs = xs[ok_], zs[ok_]
                gi = np.clip((xs / size * n_k).astype(int), 0, n_k - 1)
                gj = np.clip(((size - zs) / size * n_k).astype(int), 0, n_k - 1)
                keep_ = kind_map[gj, gi] == code
                xs, zs = xs[keep_], zs[keep_]
                free = ~occ.lookup(xs, zs)
                xs, zs = xs[free], zs[free]
                which = (np.floor(xs / 260.0) * 7 + np.floor(zs / 260.0) * 13 + code).astype(int) % len(crops)   # one crop per grove
                for ci, pool in enumerate(crops):
                    sel = which == ci
                    pick_ = rng.integers(0, len(pool), int(sel.sum()))
                    for mi, mdl in enumerate(pool):
                        q = np.nonzero(sel)[0][pick_ == mi]
                        if len(q):
                            objs.add_many(mdl, xs[q], zs[q], rng.random(len(q)) * 360.0, 0.85 + 0.25 * rng.random(len(q)), tag="tree")
            log(f"Groves: {objs.count() - before:,} palms and banana plants set out in rows on the farmland.")
    beach_debris(objs, cat, occ, cls, spec, rng, log, locs)
    if land_only:
        # no tree or bush on ground the sea's waves wash over (under 1.2 m), where it would stand in water
        M_ = np.asarray(objs.mats, np.float64)
        if len(M_):
            tg_ = np.asarray(objs.tags)
            low = ((tg_ == "tree") | (tg_ == "bush")) & (objs.ground(M_[:, 9], M_[:, 11]) < 1.2)
            if low.any():
                keep_ = np.nonzero(~low)[0]
                objs.mats = [objs.mats[i] for i in keep_]
                objs.names = [objs.names[i] for i in keep_]
                objs.tags = [objs.tags[i] for i in keep_]
                log(f"Shore: {int(low.sum()):,} trees and bushes taken off ground the waves reach.")
    progress(1.0)
    return objs
