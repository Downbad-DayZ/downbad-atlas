"""Noise and small raster helpers (numpy only)."""
import numpy as np


def fbm(n, beta=2.0, seed=0, lo_cut=0.0):
    """Fractal noise on an n x n grid, values 0..1. Higher beta = smoother."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, n)).astype(np.float32)
    f = np.fft.rfft2(white)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    r[0, 0] = 1.0
    filt = 1.0 / np.power(r, beta / 2.0 + 0.5)
    if lo_cut > 0:
        filt *= 1.0 - np.exp(-(r / lo_cut) ** 2)
    filt[0, 0] = 0.0
    out = np.fft.irfft2(f * filt, s=(n, n)).astype(np.float32)
    lo, hi = np.percentile(out, [0.5, 99.5])
    return np.clip((out - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def box_blur(a, r):
    """Mean over a (2r+1) square window using a summed-area table."""
    if r <= 0:
        return a.astype(np.float32)
    p = np.pad(a.astype(np.float64), r, mode="edge")
    s = np.cumsum(np.cumsum(p, axis=0), axis=1)
    s = np.pad(s, ((1, 0), (1, 0)))
    k = 2 * r + 1
    h, w = a.shape
    out = s[k:k + h, k:k + w] - s[:h, k:k + w] - s[k:k + h, :w] + s[:h, :w]
    return (out / (k * k)).astype(np.float32)


def blur(a, r, passes=2):
    for _ in range(passes):
        a = box_blur(a, r)
    return a


def slope_deg(h, cell):
    gy, gx = np.gradient(h, cell)
    return np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy))).astype(np.float32)


def distance_cells(mask, max_d=64):
    """Approximate distance (in cells) from every cell to the nearest True cell, capped."""
    d = np.where(mask, 0, max_d).astype(np.int16)
    cur = mask.copy()
    for i in range(1, max_d):
        nxt = cur.copy()
        nxt[1:, :] |= cur[:-1, :]
        nxt[:-1, :] |= cur[1:, :]
        nxt[:, 1:] |= cur[:, :-1]
        nxt[:, :-1] |= cur[:, 1:]
        if i % 2 == 0:  # octagonal growth, closer to a true circle
            nxt[1:, 1:] |= cur[:-1, :-1]
            nxt[:-1, :-1] |= cur[1:, 1:]
            nxt[1:, :-1] |= cur[:-1, 1:]
            nxt[:-1, 1:] |= cur[1:, :-1]
        new = nxt & ~cur
        if not new.any():
            break
        d[new] = i
        cur = nxt
    return d


def sample_rows(a, v):
    """Linear interpolation of a 2D array along axis 0 at fractional row positions v."""
    v = np.clip(v, 0, a.shape[0] - 1)
    i0 = np.floor(v).astype(np.int64)
    i1 = np.minimum(i0 + 1, a.shape[0] - 1)
    f = (v - i0).astype(np.float32)[:, None]
    return a[i0] * (1 - f) + a[i1] * f


def upsample_band(a, rows_v, cols_u):
    """Bilinear sample of grid a at fractional rows (1D) x fractional cols (1D)."""
    band = sample_rows(a, rows_v)
    return sample_rows(band.T, cols_u).T
