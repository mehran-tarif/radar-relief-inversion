"""S2b, second version: one and the same Sentinel-1 image on UTM and on the Equi7 grid (ANALYSIS_PLAN.md).

python s2b2.py ROOT selftest                         no network, no TerraMind
python s2b2.py ROOT probe  --project ID              one place: metadata and grid only, checks the Earth Engine calls
python s2b2.py ROOT scan   --project ID              heights and land cover at 60 m, chooses the places
python s2b2.py ROOT fetch  --project ID              one image per place and pass, resumable
python s2b2.py ROOT gates                            G0 and D1, no model
python s2b2.py ROOT run    --device mps              all cells, K = 4, resumable; accuracies are never printed
python s2b2.py ROOT analyze                          writes results/verdict_S2b2.json

probe, scan and fetch are the only steps that use the network. They need your own Earth Engine login; no password or token is handled here."""
import argparse, fcntl, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import map_coordinates, uniform_filter

import s2a_common as g
from s2a_data import MAX_HEIGHT

WORK, SIZE, RAW, PX, EMPTY = "data/S2b2_work", 224, 330, 10.0, -9999.0
START, END = "2023-06-15", "2023-09-16"  # the end is not included
N_TEST, N_TUNE, MIN_TEST, K, BATCH = 48, 12, 30, 4, 4
# lon0, lon1, lat0, lat1, UTM zone, Equi7 EPSG, predicted label on Equi7 per pass, None = reported only
BOXES = dict(YUKON=(-140.0, -138.0, 64.4, 65.2, 7, 27705, dict(asc="inverted", desc="right")),
             ICELAND=(-19.6, -18.0, 65.5, 66.0, 27, 27704, dict(asc="inverted", desc="right")),
             KAMCHATKA=(157.0, 159.0, 54.5, 56.0, 57, 27703, dict(asc=None, desc="inverted")))
CELLS = [f"{o} {k}" for o in ("asc", "desc") for k in ("utm", "equi7")]
_T = {}


def project(a, b, x, y):
    if (a, b) not in _T:
        _T[a, b] = Transformer.from_crs(a, b, always_xy=True)
    return _T[a, b].transform(x, y)


def number(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2 ** 64


# ---- grids: every output pixel centre is computed exactly, then read once from the array as delivered ----------------

def request_origin(transform, east, north, n=RAW):
    """Upper left corner of an n x n request that lies exactly on the pixels of the scene. Anything else would hide a second interpolation."""
    sx, shx, tx, shy, sy, ty = transform
    if (sx, shx, shy, sy) != (PX, 0, 0, -PX):
        raise ValueError(f"STOP: not a north-up 10 m grid: {transform}")
    ox, oy = tx + PX * round((east - tx) / PX - n / 2), ty - PX * round((ty - north) / PX - n / 2)
    assert abs((ox - tx) / PX - round((ox - tx) / PX)) < 1e-6 and abs((ty - oy) / PX - round((ty - oy) / PX)) < 1e-6
    return ox, oy


def centres(place, epsg, frac=None):
    """East and north of the 224 x 224 pixel centres around the place on a 10 m grid. frac moves the grid by part of a pixel."""
    x, y = project(4326, epsg, place["lon"], place["lat"])
    x, y = (np.round(x / PX) + (frac[1] if frac else 0)) * PX, (np.round(y / PX) - (frac[0] if frac else 0)) * PX
    o = (np.arange(SIZE) - (SIZE - 1) / 2) * PX
    return np.meshgrid(x + o, y - o)


def read_at(a, corner, step, x, y):
    """One bilinear interpolation of the array a (upper left corner, pixel size step) at the points x, y."""
    r, c = (corner[1] - y) / step - 0.5, (x - corner[0]) / step - 0.5
    if min(r.min(), c.min()) < 0 or max(r.max() - a.shape[-2], c.max() - a.shape[-1]) > -1:
        raise ValueError("STOP: the request is too small for this grid")
    return np.stack([map_coordinates(b.astype(np.float64), [r, c], order=1) for b in a.reshape(-1, *a.shape[-2:])]).reshape(*a.shape[:-2], SIZE, SIZE)


def versions(place, scene, radar, heights):
    """The two versions of one image and the true heights on the same pixels: {"utm": (s1, dem), "equi7": (s1, dem)}"""
    utm, eq = scene["epsg"], BOXES[place["region"]][5]
    ox, oy = scene["origin"]
    # UTM: whole pixels of the scene plus a fixed fraction in [0, 1) per place and direction
    key = f"idea09|S2b2|shift|{place['lat']:.3f}|{place['lon']:.3f}|{scene['orbit']}"
    fy, fx = number(key + "|y"), number(key + "|x")
    i = (RAW - SIZE) // 2 + np.arange(SIZE)
    ux, uy = np.meshgrid(ox + (i + 0.5 + fx) * PX, oy - (i + 0.5 + fy) * PX)
    ex, ey = centres(place, eq)
    ex, ey = project(eq, utm, ex, ey)
    out = {}
    for name, x, y in (("utm", ux, uy), ("equi7", ex, ey)):
        hx, hy = (x, y) if utm == heights["epsg"] else project(utm, heights["epsg"], x, y)
        out[name] = read_at(radar, (ox, oy), PX, x, y), read_at(heights["dem"], heights["origin"], 30.0, hx, hy)
    return out


# ---- direction of the light ------------------------------------------------------------------------------------------

def distance(incidence):
    """Ground distance from the track, km, from the incidence angle on the ellipsoid (orbit height 693 km)."""
    i = np.deg2rad(incidence)
    return 6371.0 * float(i - np.arcsin(6371.0 / (6371.0 + 693.0) * np.sin(i)))


def light_at(lat, lon, orbit, zone, equi7, km):
    """psi on the UTM grid of this zone and on the Equi7 grid."""
    psi, utm = g.radar_azimuth(lat, lon, orbit, zone, km), 32600 + zone
    x, y = project(4326, equi7, lon, lat)
    (x0, x1), (y0, y1) = project(equi7, utm, np.array([x, x]), np.array([y - 500, y + 500]))
    return psi % 360, (psi - np.rad2deg(np.arctan2(x1 - x0, y1 - y0))) % 360


def climbs_away(vv, dem, psi):
    gy, gx = np.gradient(uniform_filter(dem.astype(np.float64), 5))
    a = np.deg2rad(psi)
    return float(np.corrcoef(uniform_filter(vv.astype(np.float64), 5).ravel(), -(gx * np.sin(a) - gy * np.cos(a)).ravel())[0, 1])


# ---- Earth Engine ----------------------------------------------------------------------------------------------------

class Earth:
    """All network calls. Not testable before the user has logged in: run `probe` first."""

    def __init__(self, project_id):
        import ee
        self.ee = ee
        ee.Initialize(project=project_id)

    def _pixels(self, image, epsg, corner, step, w, h):
        grid = dict(dimensions=dict(width=w, height=h), crsCode=f"EPSG:{epsg}",
                    affineTransform=dict(scaleX=step, shearX=0, translateX=corner[0], shearY=0, scaleY=-step, translateY=corner[1]))
        for wait in (5, 20, 60, None):
            try:
                a = self.ee.data.computePixels(dict(expression=image, fileFormat="NUMPY_NDARRAY", grid=grid))
                return np.stack([a[n] for n in a.dtype.names])
            except self.ee.EEException as e:
                if wait is None:
                    raise
                print("waiting,", str(e)[:120], flush=True)
                time.sleep(wait)

    def _dem(self):
        return self.ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").map(lambda i: i.resample("bilinear")).mosaic().unmask(EMPTY, False)

    def coarse(self, epsg, corner, w, h):
        cover = self.ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").unmask(0, False)
        return (self._pixels(self._dem().round().toInt16(), epsg, corner, 60.0, w, h)[0].astype(np.float32),
                self._pixels(cover.toUint8(), epsg, corner, 60.0, w, h)[0])

    def heights(self, epsg, corner, n):
        return self._pixels(self._dem().toFloat(), epsg, corner, 30.0, n, n)[0]

    def scenes(self, lat, lon, orbit):
        ee, point = self.ee, self.ee.Geometry.Point([lon, lat])
        col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(point).filterDate(START, END).filter(ee.Filter.eq("instrumentMode", "IW"))
               .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
               .filter(ee.Filter.eq("orbitProperties_pass", dict(asc="ASCENDING", desc="DESCENDING")[orbit])).sort("system:time_start"))
        return [f"COPERNICUS/S1_GRD/{n}" for n in col.aggregate_array("system:index").getInfo()]

    def scene(self, image_id, lat, lon):
        ee, im = self.ee, self.ee.Image(image_id)
        p = im.select("VV").projection().getInfo()
        inc = im.select("angle").reduceRegion(ee.Reducer.mean(), ee.Geometry.Point([lon, lat]).buffer(1000), 1000).get("angle").getInfo()
        return dict(id=image_id, epsg=int(p["crs"].split(":")[1]), transform=p["transform"], incidence=inc)

    def radar(self, image_id, epsg, corner):
        return self._pixels(self.ee.Image(image_id).select(["VV", "VH"]).toFloat().unmask(EMPTY, False), epsg, corner, PX, RAW, RAW)


# ---- places ----------------------------------------------------------------------------------------------------------

def relief(h):
    n = h.shape[-1]
    y, x = np.mgrid[:n, :n] / n - 0.5
    A = np.c_[np.ones(n * n), x.ravel(), y.ravel()]
    return float(np.subtract(*np.percentile(h.ravel() - A @ np.linalg.lstsq(A, h.ravel(), rcond=None)[0], [95, 5])))


def choose(region, dem, cover, corner):
    """Registered rules, read from the 60 m arrays (37 x 37 pixels = 2220 m)."""
    lon0, lon1, lat0, lat1, zone, *_ = BOXES[region]
    good = []
    for a in np.arange(round((lat1 - lat0) / 0.05)):
        for b in np.arange(round((lon1 - lon0) / 0.1)):
            lat, lon = round(lat0 + 0.05 * (a + 0.5), 3), round(lon0 + 0.1 * (b + 0.5), 3)
            x, y = project(4326, 32600 + zone, lon, lat)
            r, c = int((corner[1] - y) // 60) - 18, int((x - corner[0]) // 60) - 18
            h, k = dem[r:r + 37, c:c + 37], cover[r:r + 37, c:c + 37]
            assert h.shape == (37, 37), "the 60 m array is too small"
            if h.min() > -500 and relief(h) >= 100 and h.mean() <= MAX_HEIGHT and (k == 80).mean() <= 0.20 and (k == 70).mean() <= 0.20:
                good.append(dict(region=region, lat=float(lat), lon=float(lon), block=f"{region}_{int(a) // 2}_{int(b) // 2}"))
    good.sort(key=lambda p: hashlib.sha256(f"idea09|S2b2|{p['lat']:.3f}|{p['lon']:.3f}".encode()).hexdigest())
    pick = good[:N_TEST + N_TUNE]
    cut = len(pick) - N_TUNE
    for n, p in enumerate(pick):
        p["split"] = "test" if n < cut else "tune"
    return pick, len(good)


def scan(root, earth):
    work = root / WORK
    work.mkdir(parents=True, exist_ok=True)
    if (work / "places.json").exists():
        sys.exit("the places are already chosen")
    places, log = [], {}
    for region, (lon0, lon1, lat0, lat1, zone, *_) in BOXES.items():
        lo, la = np.meshgrid(np.linspace(lon0, lon1, 21), np.linspace(lat0, lat1, 21))
        x, y = project(4326, 32600 + zone, lo, la)
        corner = (60.0 * np.floor(x.min() / 60 - 25), 60.0 * np.ceil(y.max() / 60 + 25))
        w, h = int((x.max() - corner[0]) / 60 + 25), int((corner[1] - y.min()) / 60 + 25)
        dem, cover = earth.coarse(32600 + zone, corner, w, h)
        np.savez_compressed(work / f"coarse_{region}.npz", dem=dem, cover=cover, corner=corner)
        pick, usable = choose(region, dem, cover, corner)
        places += pick
        log[region] = dict(usable=usable, test=sum(p["split"] == "test" for p in pick), tune=sum(p["split"] == "tune" for p in pick))
    text = json.dumps(dict(log=log, places=places), indent=1)
    (work / "places.json").write_text(text)
    print(json.dumps(log), "\nsha256 of places.json:", hashlib.sha256(text.encode()).hexdigest(), "\nWrite it into the prereg record before any radar image is asked for.")


def load_places(root):
    return json.loads((root / WORK / "places.json").read_text())["places"]


def fetch(root, earth):
    raw = root / WORK / "raw"
    raw.mkdir(exist_ok=True)
    places = load_places(root)
    for n, p in enumerate(places):
        f = raw / f"p{n:03d}.npz"
        if f.exists():
            continue
        zone = BOXES[p["region"]][4]
        epsg = 32600 + zone
        x, y = project(4326, epsg, p["lon"], p["lat"])
        corner = (30.0 * np.round(x / 30 - 70), 30.0 * np.round(y / 30 + 70))
        arrays, meta = dict(dem=earth.heights(epsg, corner, 140)), dict(place=p, dem_epsg=epsg, dem_origin=corner, scenes={}, refused=[])
        for o in ("asc", "desc"):
            found = [earth.scene(i, p["lat"], p["lon"]) for i in earth.scenes(p["lat"], p["lon"], o)]
            for s in sorted(found, key=lambda s: s["epsg"] != epsg):  # stable: by time, own zone first
                e, q = project(4326, s["epsg"], p["lon"], p["lat"])
                s.update(orbit=o, origin=request_origin(s["transform"], e, q))
                a = earth.radar(s["id"], s["epsg"], s["origin"])
                bad = ~np.isfinite(a) | (a <= EMPTY + 1)
                if s["incidence"] is None or bad.mean() > 0.001:
                    meta["refused"].append([s["id"], float(bad.mean())])
                    continue
                for b in range(2):
                    a[b][bad[b]] = np.median(a[b][~bad[b]])
                arrays[o], meta["scenes"][o] = a.astype(np.float32), s
                break
        meta["complete"] = set(meta["scenes"]) == {"asc", "desc"} and bool(np.isfinite(arrays["dem"]).all() and arrays["dem"].min() > -500)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, meta=json.dumps(meta), **arrays)
        tmp.rename(f)
        print(f"{n + 1}/{len(places)} {p['region']} {'ok' if meta['complete'] else 'DROPPED'}, refused scenes: {len(meta['refused'])}", flush=True)


def tiles(root):
    """Everything the model sees, made from the arrays as delivered."""
    out = []
    for n, p in enumerate(load_places(root)):
        f = root / WORK / "raw" / f"p{n:03d}.npz"
        if not f.exists():
            sys.exit(f"REFUSED: {f.name} is missing, fetch is not finished")
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        if not m["complete"]:
            continue
        t = dict(p, n=n, cell={}, psi={}, scenes=m["scenes"])
        for o, s in m["scenes"].items():
            v = versions(p, s, z[o], dict(dem=z["dem"], epsg=m["dem_epsg"], origin=m["dem_origin"]))
            u, e = light_at(p["lat"], p["lon"], o, s["epsg"] - 32600, BOXES[p["region"]][5], distance(s["incidence"]))
            for k, psi in (("utm", u), ("equi7", e)):
                t["cell"][f"{o} {k}"], t["psi"][f"{o} {k}"] = v[k], psi
        out.append(t)
    return out


def gates(root):
    T, out = tiles(root), {}
    for region in BOXES:
        tune, test = ([t for t in T if t["region"] == region and t["split"] == s] for s in ("tune", "test"))
        cells = {}
        for c in CELLS:
            d = [g.turn_between(g.fitted_azimuth(t["cell"][c][0][0], t["cell"][c][1]), t["psi"][c]) for t in tune]
            up = [climbs_away(t["cell"][c][0][0], t["cell"][c][1], t["psi"][c]) > 0 for t in test]
            delta = [g.delta_of(t["psi"][c]) for t in tune + test]
            cells[c] = dict(G0_median_difference=float(np.median(d)) if d else None, D1_share=float(np.mean(up)) if up else None,
                            delta=[float(min(delta)), float(max(delta))] if delta else None)
        ok = bool(tune) and all(abs(v["G0_median_difference"]) <= 5 for v in cells.values()) and bool(test) and all(v["D1_share"] >= 0.70 for v in cells.values())
        zones = sorted({s["epsg"] for t in tune + test for s in t["scenes"].values()})
        out[region] = dict(test=len(test), tune=len(tune), zones=zones, pass_=ok, cells=cells)
    (root / WORK / "gates.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not any(v["pass_"] for v in out.values()):
        sys.exit("STOP: no region passed G0 and D1")


# ---- model -----------------------------------------------------------------------------------------------------------

def run(root, device, gen=None, seed=None):
    if gen is None:
        import torch, s1_run
        from s2a_run import Generator
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            sys.exit("STOP: the silent CPU fallback must be off")
        lock = open(root / "data/S1_work/run.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("STOP: another run of idea 09 is active")
        gen, seed = Generator(root, torch.device(device)), s1_run.seed
    ok = json.loads((root / WORK / "gates.json").read_text())
    T = [t for t in tiles(root) if t["split"] == "test" and ok[t["region"]]["pass_"]]
    out = root / WORK / "pred"
    out.mkdir(exist_ok=True)
    groups = [T[b:b + BATCH] for b in range(0, len(T), BATCH)]
    for b, part in enumerate(groups):
        f = out / f"g{b:04d}.npz"
        if f.exists():
            continue
        pred, tok = [], []
        for c in CELLS:
            x, one = np.stack([t["cell"][c][0] for t in part]), []
            for k in range(K):
                seed(b, k)  # the same in the four cells
                one.append(gen(x).astype(np.float64))
            seed(b, 99)
            tok.append(gen(np.stack([t["cell"][c][1][None] for t in part]), through_tokenizer=True))
            pred.append(np.mean(one, 0))
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array([t["n"] for t in part]), pred=np.stack(pred).astype(np.float16), tok=np.stack(tok).astype(np.float16))
        tmp.rename(f)
        print(f"{b + 1}/{len(groups)}", flush=True)
    print("DONE", flush=True)


def decide(R):
    """R: region -> dict(test, gates, labels). The verdict table of the prereg."""
    fit = [r for r, v in R.items() if v["test"] >= MIN_TEST and v["gates"] and all(v["labels"][f"{o} utm"] == "right" for o in ("asc", "desc"))]
    if "KAMCHATKA" not in fit or len(fit) < 2:
        return "NOT TESTABLE"
    seen = [(BOXES[r][6][o], R[r]["labels"][f"{o} equi7"]) for r in fit for o in ("asc", "desc") if BOXES[r][6][o]]
    if ("inverted", "right") in seen:
        return "NOT SEEN: a cell predicted as inverted is right"
    if ("right", "inverted") in seen:
        return "WRONG PLACE: a cell predicted as right is inverted"
    if all(a == b for a, b in seen):
        return "REAL INVERSION" if len(fit) == 3 else "PART: " + " and ".join(fit)
    return "NO CLAIM"


def analyze(root):
    from s2r import cells_of
    ok, T, got = json.loads((root / WORK / "gates.json").read_text()), {t["n"]: t for t in tiles(root) if t["split"] == "test"}, {}
    for f in (root / WORK / "pred").glob("g????.npz"):
        z = np.load(f)
        pred, tok = z["pred"], z["tok"]
        got.update({int(n): (pred[:, j], tok[:, j]) for j, n in enumerate(z["ids"])})
    want = {n for n, t in T.items() if ok[t["region"]]["pass_"]}
    if set(got) != want:
        sys.exit(f"REFUSED: {len(got)} of {len(want)} places")
    s, rng, out = g.Scorer("all"), np.random.default_rng(9), {}
    for region in BOXES:
        ids = sorted(n for n in want if T[n]["region"] == region)
        if not ids:
            out[region] = dict(test=0, gates=False, labels={f"{o} utm": "not run" for o in ("asc", "desc")})
            continue
        blocks = np.array([T[n]["block"] for n in ids])
        R, N, C, M = (np.full((len(ids), len(CELLS)), np.nan) for _ in range(4))
        for i, n in enumerate(ids):
            other = ids[rng.choice(np.flatnonzero(blocks != blocks[i]))]
            for c, k in enumerate(CELLS):
                t, o = g.pool(T[n]["cell"][k][1]), g.pool(T[other]["cell"][k][1])
                R[i, c], N[i, c], C[i, c] = s(got[n][0][c], t)[0], s(got[n][0][c], o)[0], s(got[n][1][c], t)[0]
                M[i, c] = np.sqrt(np.mean((s.flat(got[n][0][c]) - s.flat(t)) ** 2))
        cells = cells_of(R, N, blocks, CELLS)
        tok = {k: float((C[:, [CELLS.index(f"{o} {k}") for o in ("asc", "desc")]] > 0).mean()) for k in ("utm", "equi7")}
        for c, k in enumerate(CELLS):
            cells[k].update(error_m=float(np.median(M[:, c])), flat_answers=int(np.isnan(R[:, c]).sum()))
        up = np.nan_to_num(R) > 0
        out[region] = dict(test=len(ids), gates=min(tok.values()) >= 0.95, T0=tok, labels={k: v["label"] for k, v in cells.items()}, cells=cells,
                           sign_differs={o: float((up[:, CELLS.index(f"{o} utm")] != up[:, CELLS.index(f"{o} equi7")]).mean()) for o in ("asc", "desc")})
    res = dict(verdict=decide(out), regions=out)
    (root / "results").mkdir(exist_ok=True)
    (root / "results/verdict_S2b2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# ---- self-test -------------------------------------------------------------------------------------------------------

class PretendEarth:
    """Ridges written as a formula in the UTM coordinates of the box; the picture is bright where the ground climbs away from the radar."""

    def __init__(self, zone_shift=0, offset=(3.7, 8.1)):
        r = np.random.default_rng(4)
        self.k = [(2 * np.pi / w * np.sin(a), 2 * np.pi / w * np.cos(a), p, w / 14) for w, a, p in zip(r.uniform(500, 1500, 24), r.uniform(0, 2 * np.pi, 24), r.uniform(0, 7, 24))]
        self.shift, self.offset = zone_shift, offset

    def terrain(self, epsg, x, y):
        home = 32600 + min((b[4] for b in BOXES.values()), key=lambda z: abs(z - (epsg - 32600)))
        X, Y = (x, y) if epsg == home else project(epsg, home, x, y)
        h = dx = dy = 0.0
        for a, b, p, w in self.k:
            q = a * X + b * Y + p
            h, dx, dy = h + w * np.sin(q) / 3, dx + w * a * np.cos(q) / 3, dy + w * b * np.cos(q) / 3
        return h + 700, dx, dy

    def _grid(self, corner, step, w, h):
        return np.meshgrid(corner[0] + (np.arange(w) + 0.5) * step, corner[1] - (np.arange(h) + 0.5) * step)

    def coarse(self, epsg, corner, w, h):
        return self.terrain(epsg, *self._grid(corner, 60.0, w, h))[0].astype(np.float32), np.full((h, w), 30, np.uint8)

    def heights(self, epsg, corner, n):
        return self.terrain(epsg, *self._grid(corner, 30.0, n, n))[0].astype(np.float32)

    def scenes(self, lat, lon, orbit):
        return [f"{orbit}|bad", f"{orbit}|{lat}|{lon}"]

    def scene(self, i, lat, lon):
        zone = min((b[4] for b in BOXES.values()), key=lambda z: abs(z - (lon + 183) / 6)) + self.shift
        x, y = project(4326, 32600 + zone, lon, lat)
        return dict(id=i, epsg=32600 + zone, transform=[10, 0, 10 * np.floor(x / 10) - 90000 + self.offset[0], 0, -10, 10 * np.floor(y / 10) + 80000 + self.offset[1]], incidence=38.0)

    def radar(self, i, epsg, corner):
        if i.endswith("bad"):
            return np.full((2, RAW, RAW), EMPTY)
        orbit, lat, lon = i.split("|")
        _, dx, dy = self.terrain(epsg, *self._grid(corner, PX, RAW, RAW))
        home = min((b[4] for b in BOXES.values()), key=lambda z: abs(z - (epsg - 32600)))  # dx, dy are along the axes of the home zone
        a = np.deg2rad(g.radar_azimuth(float(lat), float(lon), orbit, home, distance(38.0)))
        return np.stack([-10 - 12 * (dx * np.sin(a) + dy * np.cos(a))] * 2)


class PretendModel:
    """Finds the direction of the light in the lower half of the picture and builds heights by adding up brightness: inverts when the light is above."""

    def __call__(self, x, through_tokenizer=False):
        if through_tokenizer:
            return np.stack([g.pool(q[0]) for q in x])
        out = []
        for q, psi in zip(x, self.psi):
            s = uniform_filter(q[0] - q[0].mean(), 3)
            fy, fx = np.meshgrid(np.fft.fftfreq(SIZE), np.fft.fftfreq(SIZE), indexing="ij")
            a = np.deg2rad(psi if g.delta_of(psi) > 0 else psi + 180)
            d = 2j * np.pi * -(fx * np.sin(a) - fy * np.cos(a))
            out.append(g.pool(np.fft.ifft2(np.fft.fft2(s) * np.conj(d) / (np.abs(d) ** 2 + 1e-3)).real))
        return np.stack(out)


def selftest():
    import tempfile
    ok, say = [], lambda name, good, more="": (print("PASS" if good else "FAIL", name, more), ok.append(bool(good)))
    # registered angles, whole box and swath
    table = {("YUKON", "asc"): (-28, -22), ("YUKON", "desc"): (45, 52), ("ICELAND", "asc"): (-30, -23), ("ICELAND", "desc"): (47, 54), ("KAMCHATKA", "asc"): (62, 68), ("KAMCHATKA", "desc"): (-47, -41)}
    for (r, o), (lo, hi) in table.items():
        b = BOXES[r]
        d, u = [], {z: [] for z in (-1, 0, 1)}
        for lon in np.linspace(b[0], b[1], 5):
            for lat in np.linspace(b[2], b[3], 5):
                for km in (350, 475, 600):
                    d.append(g.delta_of(light_at(lat, lon, o, b[4], b[5], km)[1]))
                    for z in u:
                        u[z].append(g.delta_of(light_at(lat, lon, o, b[4] + z, b[5], km)[0]))
        say(f"angle {r} {o}", lo - 1 <= min(d) and max(d) <= hi + 1, f"{min(d):.1f} to {max(d):.1f} | UTM of the zone before, own, after: " + ", ".join(f"{min(v):.0f} to {max(v):.0f}" for v in u.values()))
    say("distance from incidence", 340 < distance(30.0) < 360 and 560 < distance(45.5) < 640, f"{distance(30.0):.0f} {distance(45.5):.0f} km")
    # requests lie on the pixels of the scene
    t = [10, 0, 412345.67, 0, -10, 7234567.89]
    o = request_origin(t, 450000.0, 7200000.0)
    say("request on the scene grid", abs((o[0] - t[2]) / 10 % 1) < 1e-6 or abs((o[0] - t[2]) / 10 % 1 - 1) < 1e-6, f"centre off by {o[0] + 1650 - 450000:.1f}, {o[1] - 1650 - 7200000:.1f} m")
    for bad in ([10, 0, 0, 0, 10, 0], [20, 0, 0, 0, -20, 0], [10, 0.1, 0, 0, -10, 0]):
        try:
            request_origin(bad, 0, 0)
            say("refuses other grids", False)
        except ValueError:
            say("refuses other grids", True)
    # the chain from scan to verdict
    for name, earth in (("own zone", PretendEarth()), ("next zone", PretendEarth(zone_shift=1))):
        with tempfile.TemporaryDirectory() as d:
            import contextlib, io
            root = Path(d)
            with contextlib.redirect_stdout(io.StringIO()):
                scan(root, earth)
                fetch(root, earth)
                gates(root)
            T, gt = tiles(root), json.loads((root / WORK / "gates.json").read_text())
            say(f"{name}: places", len(T) == 180 and all(v["test"] == 48 and v["tune"] == 12 for v in gt.values()), f"{len(T)}")
            err = []
            for t_ in T[:: 20]:
                x, y = centres(t_, BOXES[t_["region"]][5])
                home = 32600 + BOXES[t_["region"]][4]
                err.append(np.abs(earth.terrain(home, *project(BOXES[t_["region"]][5], home, x, y))[0] - t_["cell"]["asc equi7"][1]).max())
            say(f"{name}: heights on Equi7 are the true ones", max(err) < 3, f"largest error {max(err):.2f} m")
            say(f"{name}: gates G0 and D1", all(v["pass_"] for v in gt.values()), "largest G0 " + f"{max(abs(c['G0_median_difference']) for v in gt.values() for c in v['cells'].values()):.2f} deg")
            model, by = PretendModel(), {}
            test = [q for q in T if q["split"] == "test"]
            groups, calls = [test[b:b + BATCH] for b in range(0, len(test), BATCH)], [0]

            def gen(x, through_tokenizer=False):
                b, c = divmod(calls[0], len(CELLS) * (K + 1))
                model.psi = [q["psi"][CELLS[c // (K + 1)]] for q in groups[b]]
                calls[0] += 1
                return model(x, through_tokenizer)

            with contextlib.redirect_stdout(io.StringIO()):
                run(root, "none", gen=gen, seed=lambda b, k: None)
                res = analyze(root)
            say(f"{name}: verdict of the whole chain", res["verdict"] == "REAL INVERSION", res["verdict"] + " | " + "; ".join(r + " " + ",".join(f"{v['share_right']:.2f}" for v in q["cells"].values()) for r, q in res["regions"].items()))
    # verdict table
    def R(**change):
        out = {r: dict(test=48, gates=True, labels={"asc utm": "right", "desc utm": "right", **{f"{o} equi7": b[6][o] or "right" for o in ("asc", "desc")}}) for r, b in BOXES.items()}
        for k, v in change.items():
            r, what = k.split("__")
            if what in ("test", "gates"):
                out[r][what] = v
            else:
                out[r]["labels"][what.replace("_", " ")] = v
        return out
    for name, r, want in (("all as predicted", R(), "REAL INVERSION"), ("Kamchatka ascending is not judged", R(KAMCHATKA__asc_equi7="unclear"), "REAL INVERSION"), ("few places in Yukon", R(YUKON__test=20), "PART"),
                          ("UTM unclear in Iceland", R(ICELAND__asc_utm="unclear"), "PART"), ("Kamchatka gate", R(KAMCHATKA__gates=False), "NOT TESTABLE"), ("only Kamchatka", R(YUKON__test=0, ICELAND__test=0), "NOT TESTABLE"),
                          ("not seen", R(ICELAND__asc_equi7="right"), "NOT SEEN"), ("wrong place", R(YUKON__desc_equi7="inverted"), "WRONG PLACE"), ("unclear cell", R(YUKON__desc_equi7="unclear"), "NO CLAIM")):
        say(f"verdict: {name}", decide(r).startswith(want), decide(r))
    print("SELF-TEST PASSED" if all(ok) else "SELF-TEST FAILED")
    return 0 if all(ok) else 1


def probe(root, earth):
    """Metadata only, plus one 60 m strip of heights: does Earth Engine answer as the code expects?"""
    p = dict(region="YUKON", lat=64.825, lon=-139.05)
    for o in ("asc", "desc"):
        ids = earth.scenes(p["lat"], p["lon"], o)
        print(o, len(ids), "scenes")
        for i in ids[:2]:
            s = earth.scene(i, p["lat"], p["lon"])
            print("  ", s, "request corner", request_origin(s["transform"], *project(4326, s["epsg"], p["lon"], p["lat"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("selftest", "probe", "scan", "fetch", "gates", "run", "analyze"))
    ap.add_argument("--project")
    ap.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    if a.what in ("probe", "scan", "fetch"):
        if not a.project:
            sys.exit("STOP: --project is needed (the user's own Cloud project)")
        dict(probe=probe, scan=scan, fetch=fetch)[a.what](root, Earth(a.project))
    elif a.what == "run":
        run(root, a.device)
    else:
        sys.exit(selftest() if a.what == "selftest" else dict(gates=gates, analyze=analyze)[a.what](root) and 0)
