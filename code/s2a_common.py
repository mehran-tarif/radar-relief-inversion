"""S2a: geometry and scoring shared by the S2a scripts (ANALYSIS_PLAN.md). No model here.

Angles are clockwise from the top of the image. psi = where the radar is in the image. Turning the image clockwise by theta moves the
radar from a to a + theta."""
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from sar_sim import db, simulate, speckle

FULL, SIZE, PX = 264, 224, 10.0
PAD = 68  # 264 + 2 * 68 = 400: the corners of the 224 square (158 from the centre) stay inside the circle of radius 200
STEP = {"square": 186 / 224, "disc": 1.0, "native": 1.0}  # source pixels per output pixel
DISC = 93.0                                               # radius of the scored ground, source pixels
COARSE = [float(p) for p in range(0, 360, 15)]
SMALL = (2.5, 5.0, 7.5, 10.0)


def at(side, delta):
    """psi for a light delta degrees below the horizontal line on the right (E) or left (W) side."""
    return 90.0 + delta if side == "E" else 270.0 - delta


def delta_of(psi):
    return psi - 90.0 if psi <= 180 else 270.0 - psi


ANGLES_B = COARSE + [at(s, g * d) for s in "EW" for d in SMALL for g in (-1, 1)]
ANGLES_C = COARSE + [at(s, g * d) for s in "EW" for d in (5.0, 10.0) for g in (-1, 1)]
ANGLES_I2 = [at(s, g * 10.0) for s in "EW" for g in (-1, 1)]
ANGLES_T1 = [float(p) for p in range(0, 360, 30)]
ANGLES_B2 = [22.5 * k for k in range(16)]


def warp(a, theta, n=SIZE, step=1.0, order=1, mode="nearest"):
    """Turn the last two axes of a clockwise by theta degrees about the centre; n x n output, step source pixels per output pixel."""
    o, c = (np.arange(n) - (n - 1) / 2) * step, (a.shape[-1] - 1) / 2
    dy, dx = np.meshgrid(o, o, indexing="ij")
    t = np.deg2rad(theta)
    pos = [dy * np.cos(t) - dx * np.sin(t) + c, dx * np.cos(t) + dy * np.sin(t) + c]
    flat = a.reshape(-1, *a.shape[-2:]).astype(np.float64)
    return np.stack([map_coordinates(b, pos, order=order, mode=mode) for b in flat]).reshape(*a.shape[:-2], n, n)


def view(a, theta, window, order=1, image=True):
    """What the model sees (image=True) or the true heights in the same frame (image=False)."""
    out = warp(a, theta, step=STEP[window], order=order)
    if window == "disc" and image:
        y, x = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
        outside = x * x + y * y > (SIZE / 2) ** 2
        for b in range(len(out)):
            out[b][outside] = np.median(a[b])
    return out


def there_and_back(a, theta, window):
    return view(warp(a, theta, n=FULL), -theta, window)


D4 = {"CW": lambda a: np.rot90(a, -1, (-2, -1)), "CCW": lambda a: np.rot90(a, 1, (-2, -1)),
      "TR": lambda a: np.swapaxes(a, -2, -1), "AT": lambda a: np.swapaxes(a, -2, -1)[..., ::-1, ::-1]}
D4_BACK = {"CW": D4["CCW"], "CCW": D4["CW"], "TR": D4["TR"], "AT": D4["AT"]}


def radar_image(dem, real, psi, power, tile, pad="reflect"):
    """Arm C: radar image of dem (264 x 264, m) with the radar at psi. The speckle depends on the tile and band, never on psi."""
    wide = np.pad(dem, PAD, mode=pad)                         # one fixed terrain for every psi; the picture lies inside its circle
    h = warp(wide, -psi, n=len(wide), order=3, mode="reflect")      # radar now at the top
    clean = simulate(h, PX, "top")["geo_clean"]
    clean = np.maximum(warp(clean, psi, mode="reflect"), 1e-4) ** power  # smooth, so turning it back is harmless
    o = (FULL - SIZE) // 2
    out = []
    for b in range(2):
        z = db(clean * speckle((SIZE, SIZE), 1000 * tile + b))
        out.append(z - z.mean() + real[b, o:o + SIZE, o:o + SIZE].mean())
    return np.stack(out)


# ---- the direction of the radar -------------------------------------------------------------------------------------

def radar_azimuth(lat, lon, orbit, zone, km=500.0, incl=98.18, turns=175, days=12):
    """Direction from the ground to a right-looking satellite, clockwise from the top of a UTM image."""
    ci, q, d, L = np.cos(np.deg2rad(incl)), days / turns, km / 6371.0, np.deg2rad(lat)
    s = L
    for _ in range(50):  # latitude s of the point under the satellite whose beam reaches latitude L
        c2 = np.cos(s) ** 2
        north = np.sqrt(max(c2 - ci * ci, 1e-9)) * (1 if orbit == "asc" else -1)
        az = np.arctan2(ci - q * c2, north) + np.pi / 2
        reach = np.arcsin(np.sin(s) * np.cos(d) + np.cos(s) * np.sin(d) * np.cos(az))
        s += L - reach
    dl = np.arctan2(np.sin(az) * np.sin(d) * np.cos(s), np.cos(d) - np.sin(s) * np.sin(L))
    back = np.arctan2(-np.sin(dl) * np.cos(s), np.cos(L) * np.sin(s) - np.sin(L) * np.cos(s) * np.cos(dl))
    m = np.deg2rad((lon - (6 * zone - 183) + 180) % 360 - 180)
    return float(np.rad2deg(back - np.arctan(np.tan(m) * np.sin(L))) % 360)


def fitted_azimuth(vv, dem):
    """The same direction from the picture: brightness rises where the ground climbs away from the radar."""
    s, h = uniform_filter(vv.astype(np.float64), 5), uniform_filter(dem.astype(np.float64), 5)
    gy, gx = np.gradient(h, PX)
    A = np.c_[np.ones(gx.size), gx.ravel(), -gy.ravel()]
    b = np.linalg.lstsq(A, s.ravel(), rcond=None)[0]
    return float(np.rad2deg(np.arctan2(-b[1], -b[2])) % 360)


def turn_between(a, b):
    return (a - b + 180) % 360 - 180


# ---- scoring --------------------------------------------------------------------------------------------------------

def pool(a):
    n = a.shape[-1] // 2
    return a.reshape(*a.shape[:-2], n, 2, n, 2).mean((-3, -1))


class Scorer:
    """r and relief size after removing the plane, on 2 x 2 averages, inside a disc of source radius DISC (or the full square)."""

    def __init__(self, window):
        n = SIZE // 2
        y, x = np.mgrid[:n, :n] - (n - 1) / 2
        radius = np.inf if window == "all" else DISC / STEP[window] / 2
        self.m = x * x + y * y <= radius ** 2
        self.Q = np.linalg.qr(np.c_[np.ones(self.m.sum()), x[self.m], y[self.m]])[0]

    def flat(self, a):
        v = a[self.m].astype(np.float64)
        return v - self.Q @ (self.Q.T @ v)

    def __call__(self, pred, truth):
        p, t = self.flat(pred), self.flat(truth)
        d = np.sqrt((p @ p) * (t @ t))
        return float(p @ t / d) if d > 1e-6 else float("nan"), float(p @ t / (t @ t))
