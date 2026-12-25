"""Plane-wave SAR image formation from a height model (see ANALYSIS_PLAN.md).
Images are north-up arrays; the radar side is one of top/right/bottom/left. The terrain is never resampled between
sides: the array is turned by exact 90-degree steps so that the radar is at the top, simulated along columns, and
turned back."""
import numpy as np
from scipy.ndimage import gaussian_filter

THETA = np.deg2rad(39.0)
SIDES = ["top", "right", "bottom", "left"]          # side of the image where the radar is
K = {"top": 0, "right": 1, "bottom": 2, "left": 3}  # np.rot90 steps that bring that side to the top
OS = 3                                              # facet interpolation along range
FLOOR = 10 ** (-12 / 10)                            # noise floor relative to flat ground
LOOKS, CORR = 4, 0.6


def _range_power(h, px):
    """radar at the top. returns (power per ground-range bin of size px / flat-ground power, g0 in bins)."""
    n, m = h.shape
    y = np.arange((n - 1) * OS + 1) / OS
    i0 = np.minimum(y.astype(int), n - 2)
    w = (y - i0)[:, None]
    H = h[i0] * (1 - w) + h[i0 + 1] * w                     # heights on the finer range grid
    slope = np.gradient(H, px / OS, axis=0)                 # > 0: climbs away from the radar = faces the radar
    p = np.clip(np.cos(THETA) + np.sin(THETA) * slope, 0, None) / np.cos(THETA) / OS   # flat ground sums to 1 per bin
    t = y[:, None] * px * np.cos(THETA) + H * np.sin(THETA)  # coordinate across the beam; hidden if below a nearer facet
    vis = t >= np.maximum.accumulate(t, axis=0) - 1e-6
    p = p * vis
    g = y[:, None] - H / np.tan(THETA) / px                 # ground-range position in bins
    g0 = int(np.floor(g.min())) - 2
    nb = int(np.ceil(g.max())) + 3 - g0
    gi = g - g0
    b = np.floor(gi).astype(np.int64)
    f = gi - b
    col = np.arange(m)[None, :]
    out = np.bincount((b * m + col).ravel(), (p * (1 - f)).ravel(), nb * m)
    out += np.bincount(((b + 1) * m + col).ravel(), (p * f).ravel(), nb * m)
    return out.reshape(nb, m), g0


def speckle(shape, seed):
    rng = np.random.default_rng(seed)
    s = np.zeros(shape)
    for _ in range(LOOKS):
        for _ in range(2):
            z = gaussian_filter(rng.standard_normal(shape), CORR, mode="wrap")
            s += z * z
    return s / s.mean()


def _sample(img, pos):
    """linear sampling along rows at fractional row positions pos (same width as img)."""
    pos = np.clip(pos, 0, img.shape[0] - 1.001)
    i = pos.astype(int)
    f = pos - i
    c = np.arange(img.shape[1])[None, :]
    return img[i, c] * (1 - f) + img[i + 1, c] * f


def simulate(h, px, side, seed=None, cols=None):
    """h: heights (m) at pixel px (m). Returns the turned frame (radar at the top): rng (range image, linear), clean (the
    same without speckle), gpos (row of every ground pixel in rng), k; and geo / geo_clean, the ground-grid images.
    cols=(a, b): simulate only these columns of the turned frame. Range lines are independent (plane wave, zero
    azimuth coupling), so this is exact; geo is then returned in the turned frame for these columns only."""
    k = K[side]
    ht = np.rot90(h, k)
    if cols is not None:
        ht = ht[:, cols[0]:cols[1]]
    P, g0 = _range_power(ht, px)
    clean = P + FLOOR
    rng = clean if seed is None else clean * speckle(clean.shape, seed)
    gpos = np.arange(ht.shape[0])[:, None] - ht / np.tan(THETA) / px - g0
    geo, gc = _sample(rng, gpos), _sample(clean, gpos)
    if cols is None:
        geo, gc = np.rot90(geo, -k), np.rot90(gc, -k)
    return dict(geo=geo, geo_clean=gc, rng=rng, clean=clean, gpos=gpos, k=k)


def db(a):
    return 10 * np.log10(np.maximum(a, 1e-6))
