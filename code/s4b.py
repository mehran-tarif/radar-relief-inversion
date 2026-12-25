"""S4b: the height network of S3 at 20 m on a published Equi7 product (ANALYSIS_PLAN.md). Everything on the Mac.

python s4b.py ROOT test                     made-up ground and a made-up product file
python s4b.py ROOT places --project ID      candidates from GLO-30 and WorldCover, scenes from the two catalogues, file sizes; no radar pixel
python s4b.py ROOT fetch                    the files, resumable, with hashes; they are not opened
python s4b.py ROOT tiles                    the S3 tiles at 20 m
python s4b.py ROOT train                    six networks, gate L after asis; resumable
python s4b.py ROOT images --project ID      only after gate L: windows as published, true heights, direction of the radar, gates on the images
python s4b.py ROOT open                     answers
python s4b.py ROOT analyze                  results/verdict_S4b.json"""
import argparse, hashlib, json, os, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

import s2a_common as g
import s2b2
import s3
from s4_gate20 import coarse

DEVICE, N, WIDE, PX, EMPTY, EPOCHS, REGIMES = "mps", 128, 200, 20.0, -9999, 40, ("asis", "light")
WORK, START, END, WANT, FEWEST, LIMIT = "data/S4b_work", "2023-06-15", "2023-09-16", 48, 30, 3.3e9
BOXES = dict(ALASKA=(-148.2, -145.6, 62.8, 63.7, 6, 27705, {}), KORYAK=(166.0, 168.5, 61.0, 62.0, 58, 27703, {}), JAPAN=(137.4, 138.2, 35.8, 36.7, 53, 27703, {}),
             OTZTAL=(10.4, 11.6, 46.7, 47.1, 32, 27704, {}), JOTUNHEIMEN=(7.6, 9.0, 61.3, 61.9, 32, 27704, {}))
LAND = {27703: "AS", 27704: "EU", 27705: "NA"}
MAIN, CONTROL = ("ALASKA asc", "KORYAK desc", "JAPAN desc"), "ALASKA desc"
CELLS = (*MAIN, CONTROL, "KORYAK asc", "OTZTAL asc", "OTZTAL desc", "JOTUNHEIMEN asc", "JOTUNHEIMEN desc")
ARMS = dict(asis=("asis", 0), light=("light", 0), light_wrong=("light", 180))
CATALOGUE, OUTLINES, WHO = "https://stac.eodc.eu/api/v1/search", "https://api.daac.asf.alaska.edu/services/search/param?", {"User-Agent": "stac-client"}
NEAR = 354.0  # km from the track to the near edge of the swath: median of 360 places of S2b2, spread 3.0
s2b2.BOXES, s2b2.WORK, s2b2.N_TEST, s2b2.N_TUNE = BOXES, WORK, 100000, 0
s3.WORK = WORK


# ---- places, scenes, files -------------------------------------------------------------------------------------------

def catalogue(box, tile_land):
    """All items of the product over the box in the summer, asked for in slices of ten days."""
    out, day = {}, np.datetime64(START)
    while day < np.datetime64(END):
        nxt = min(day + 10, np.datetime64(END))
        body = dict(collections=["SENTINEL1_SIG0_20M"], bbox=[box[0], box[2], box[1], box[3]], datetime=f"{day}T00:00:00Z/{nxt}T00:00:00Z", limit=250)
        d = json.loads(urllib.request.urlopen(urllib.request.Request(CATALOGUE, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **WHO}), timeout=90).read())
        if d.get("numberMatched", 0) > 250:
            sys.exit("STOP: a slice of the catalogue is not complete")
        out.update({f["id"]: f for f in d["features"] if f["properties"]["Equi7_TileID"].startswith(tile_land) and {"VV", "VH"} <= set(f["assets"])
                    and f["properties"]["parent"][17:25] == f["properties"]["datetime"][:10].replace("-", "")})  # a few entries name a scene of another year
        day = nxt
    return list(out.values())


def size_of(url):
    return int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=WHO), timeout=60).headers["Content-Length"])


def outlines_of(names):
    """Outlines of the source scenes from the public catalogue of ASF (Earth Engine does not hold all of them)."""
    def ask(part):
        u = OUTLINES + urllib.parse.urlencode(dict(granule_list=",".join(part), output="geojson"))
        return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=WHO), timeout=90).read())["features"]
    names = sorted(names)
    with ThreadPoolExecutor(4) as pool:
        return {f["properties"]["sceneName"]: f["geometry"]["coordinates"][0] for part in pool.map(ask, [names[k:k + 40] for k in range(0, len(names), 40)]) for f in part}


def track_km(outline, p, orbit, zone):
    """Ground distance from the track to the place, from its position across the swath."""
    a = np.deg2rad(g.radar_azimuth(p["lat"], p["lon"], orbit, zone))
    u, c = np.array([np.sin(a), np.cos(a)]), np.array(outline[:4], float)
    t = np.sort(-(u @ np.array(s2b2.project(4326, 32600 + zone, c[:, 0], c[:, 1]))))
    return NEAR + float(-(u @ np.array(s2b2.project(4326, 32600 + zone, p["lon"], p["lat"]))) - t[:2].mean()) / 1000


def pick_scene(places, items, outlines, orbit):
    """The scene whose outline holds most places (a square of 4 km around each); the earliest if equal."""
    from shapely.geometry import Polygon, box
    best = None
    for f in sorted(items, key=lambda f: f["properties"]["datetime"]):
        name = f["properties"]["parent"].split(".")[0]
        if f["properties"]["sat:orbit_state"] != dict(asc="ascending", desc="descending")[orbit] or name not in outlines:
            continue
        o = Polygon(outlines[name])
        held = [n for n, p in enumerate(places) if o.contains(box(p["lon"] - .018 / np.cos(np.deg2rad(p["lat"])), p["lat"] - .018, p["lon"] + .018 / np.cos(np.deg2rad(p["lat"])), p["lat"] + .018))]
        if best is None or len(held) > len(best[1]):
            best = f, held
    return best


def places(root, project):
    work = root / WORK
    earth = s2b2.Earth(project)
    if not (work / "places.json").exists():
        s2b2.scan(root, earth)  # all candidates that pass the rules, in hash order
    P, out = json.loads((work / "places.json").read_text())["places"], {}
    for r, b in BOXES.items():
        cand, items = [p for p in P if p["region"] == r], catalogue(b, LAND[b[5]])
        xy = np.array([s2b2.project(4326, b[5], p["lon"], p["lat"]) for p in cand])
        inside = {}
        for f in items:
            t, (x0, y0, x1, y1) = f["properties"]["Equi7_TileID"], f["properties"]["proj:bbox"]
            inside[t] = [n for n, (x, y) in enumerate(xy) if x0 + 2100 < x < x1 - 2100 and y0 + 2100 < y < y1 - 2100]
        tile = max(sorted(inside), key=lambda t: len(inside[t]))
        cand = [cand[n] for n in inside[tile]]
        items = [f for f in items if f["properties"]["Equi7_TileID"] == tile]
        outlines = outlines_of({f["properties"]["parent"].split(".")[0] for f in items})
        for o in s3.PASSES:
            if f"{r} {o}" not in CELLS:
                continue
            best = pick_scene(cand, items, outlines, o)
            if best is None or not best[1]:
                sys.exit(f"STOP: no scene for {r} {o}")
            f, held = best
            out[f"{r} {o}"] = dict(id=f["id"], scene=f["properties"]["parent"].split(".")[0], time=f["properties"]["datetime"], tile=tile, bbox=f["properties"]["proj:bbox"], epsg=b[5],
                                   url={k: f["assets"][k]["href"] for k in ("VV", "VH")}, bytes={k: size_of(f["assets"][k]["href"]) for k in ("VV", "VH")}, places=[dict(cand[n], km=track_km(outlines[f["properties"]["parent"].split(".")[0]], cand[n], o, b[4])) for n in held])
            q = out[f"{r} {o}"]
            print(f"{r} {o}: {tile}, {q['scene'][17:32]}, {len(held)} of {len(cand)} candidates, {sum(q['bytes'].values()) / 1e6:.0f} MB", flush=True)
    total = sum(sum(q["bytes"].values()) for q in out.values())
    print(f"together {total / 1e9:.2f} GB")
    if total > LIMIT:
        sys.exit("STOP: more than was allowed")
    (work / "scenes.json").write_text(json.dumps(out, indent=1))


def fetch(root):
    work = root / WORK
    S, log = json.loads((work / "scenes.json").read_text()), {}
    (work / "files").mkdir(exist_ok=True)

    def one(job):
        cell, k = job
        url, want = S[cell]["url"][k], S[cell]["bytes"][k]
        f = work / "files" / url.split("/")[-1]
        for _ in range(30):
            have = f.stat().st_size if f.exists() else 0
            if have == want:
                break
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-", **WHO}), timeout=30) as r, open(f, "ab") as out:
                    if have and r.status != 206:
                        raise OSError("the server does not continue a file")
                    while part := r.read(1 << 20):
                        out.write(part)
            except OSError as e:
                print("again:", f.name[:40], str(e)[:80], flush=True)
                time.sleep(3)
        if f.stat().st_size != want:
            sys.exit(f"STOP: {f.name} is not complete")
        h = hashlib.sha256()
        with open(f, "rb") as q:
            while part := q.read(1 << 22):
                h.update(part)
        print(f"{cell} {k}: {want / 1e6:.0f} MB", flush=True)
        return f.name, dict(url=url, bytes=want, sha256=h.hexdigest())
    with ThreadPoolExecutor(4) as pool:
        log = dict(pool.map(one, [(c, k) for c in S for k in ("VV", "VH")]))
    (work / "files.json").write_text(json.dumps(log, indent=1))
    print("DONE", f"{sum(v['bytes'] for v in log.values()) / 1e9:.2f} GB", flush=True)


# ---- the tiles of S3 at 20 m, training -------------------------------------------------------------------------------

def tiles(root):
    old, work = root / "data/S3_work", root / WORK
    work.mkdir(parents=True, exist_ok=True)
    info, s1, dem = json.loads((old / "tiles.json").read_text()), np.load(old / "s1.npy", mmap_mode="r"), np.load(old / "dem.npy", mmap_mode="r")
    a, h = np.stack([coarse(v) for v in s1]).astype(np.float32), g.pool(np.asarray(dem, np.float64)).astype(np.float32)
    t = a[[r["part"] == "train" for r in info["rows"]]]
    np.save(work / "s1.npy", a)
    np.save(work / "dem.npy", h)
    (work / "tiles.json").write_text(json.dumps(dict(mean=t.mean((0, 2, 3), dtype=np.float64).tolist(), std=t.std((0, 2, 3), dtype=np.float64).tolist(), rows=info["rows"])))
    print(a.shape, h.shape, json.loads((work / "tiles.json").read_text())["mean"])


def train(root, device=DEVICE, epochs=EPOCHS):
    import torch
    s3.quiet_gpu()
    work, lock, D = root / WORK, s3.only_one(root), s3.load(root)
    (work / "net").mkdir(exist_ok=True)
    total, gate = epochs * s3.per_round(D), work / "gate_L.json"
    for regime in REGIMES:
        for seed in s3.SEEDS:
            f = s3.file_of(root, regime, seed, False)
            if f.exists():
                continue
            t0 = time.time()
            net, log = s3.steps(D, regime, seed, device, total, size=N)
            tmp = f.with_suffix(".tmp")
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
            f.with_suffix(".json").write_text(json.dumps(dict(steps=total, loss=log, minutes=(time.time() - t0) / 60, device=device, sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())))
            tmp.rename(f)
            del net
            s3.free(device)
            print(f"{time.strftime('%H:%M')} {f.stem} saved, {(time.time() - t0) / 60:.1f} min, GPU {s3.gpu_gb(device)} GB, peak RAM {s3.ram_gb()} GB", flush=True)
        if regime == "asis" and not gate.exists():
            res = s3.gate_l(D, [s3.get(root, "asis", s, False, device) for s in s3.SEEDS], device, size=N)
            gate.write_text(json.dumps(res, indent=1))
            print("gate L", json.dumps(res), flush=True)
        if not json.loads(gate.read_text())["pass_"]:
            sys.exit("STOP: gate L failed, no image is opened")
    print("DONE", flush=True)


# ---- images ----------------------------------------------------------------------------------------------------------

def sample(a, left, top, step, x, y):
    """One bilinear reading of a (upper left corner left, top) at the points x, y."""
    r, c = (top - y) / step - .5, (x - left) / step - .5
    if min(r.min(), c.min()) < 0 or max(r.max() - a.shape[-2], c.max() - a.shape[-1]) > -1:
        raise ValueError("STOP: the array is too small")
    return np.stack([map_coordinates(b.astype(np.float64), [r, c], order=1) for b in a.reshape(-1, *a.shape[-2:])]).reshape(*a.shape[:-2], *x.shape)


def window(files, epsg, p, n):
    """n x n pixels as published around the place, in dB, with the coordinates of the upper left corner; None if pixels are missing."""
    from rasterio.windows import Window
    x, y = s2b2.project(4326, epsg, p["lon"], p["lat"])
    t = files[0].transform
    if (t.a, t.b, t.d, t.e) != (PX, 0, 0, -PX) or files[1].transform != t:
        sys.exit("STOP: not a north-up 20 m grid")
    c, r = int(round((x - t.c) / PX - n / 2)), int(round((t.f - y) / PX - n / 2))
    if min(c, r) < 0 or c + n > files[0].width or r + n > files[0].height:
        return None
    a = np.stack([f.read(1, window=Window(c, r, n, n)) for f in files]).astype(np.float64)
    bad = a <= EMPTY + 1
    if bad.mean() > 0.001:
        return None
    a /= 10.0
    for b in range(2):
        a[b][bad[b]] = np.median(a[b][~bad[b]])
    return a, t.c + c * PX, t.f - r * PX


def images(root, project=None, earth=None):
    import rasterio
    from pyproj import CRS, Transformer
    work = root / WORK
    if not json.loads((work / "gate_L.json").read_text())["pass_"]:
        sys.exit("STOP: gate L did not pass, the product stays closed")
    earth, S, report = earth or s2b2.Earth(project), json.loads((work / "scenes.json").read_text()), {}
    (work / "cells").mkdir(exist_ok=True)
    for cell, q in S.items():
        region, orbit = cell.split()
        zone = BOXES[region][4]
        utm, take = 32600 + zone, []
        files = [rasterio.open(work / "files" / q["url"][k].split("/")[-1]) for k in ("VV", "VH")]
        lon, lat = q["places"][0]["lon"], q["places"][0]["lat"]
        off = np.hypot(*(np.array(s2b2.project(4326, q["epsg"], lon, lat)) - Transformer.from_crs(4326, CRS.from_wkt(files[0].crs.to_wkt()), always_xy=True).transform(lon, lat)))
        if off > 1.0:
            sys.exit(f"STOP: the map grid of the file is not EPSG:{q['epsg']}, {off:.0f} m apart")
        for p in q["places"]:
            w = window(files, q["epsg"], p, WIDE)  # the wide window only serves the turned version; the pixels of the test are its middle
            if w and len(take) < WANT:
                take.append((p, w))

        def one(job):
            p, (a, left, top) = job
            x, y = s2b2.project(4326, utm, p["lon"], p["lat"])
            corner = (30.0 * np.round(x / 30 - 70), 30.0 * np.round(y / 30 + 70))
            h = earth.heights(utm, corner, 140)
            k = (WIDE - N) // 2
            o = (np.arange(N) + .5) * PX
            ex, ey = np.meshgrid(left + k * PX + o, top - k * PX - o)
            ux, uy = np.meshgrid(PX * np.round(x / PX) - N / 2 * PX + o, PX * np.round(y / PX) + N / 2 * PX - o)
            true = lambda X, Y: sample(h, corner[0], corner[1], 30.0, X, Y)
            psi = s2b2.light_at(p["lat"], p["lon"], orbit, zone, q["epsg"], p["km"])
            return (a[:, k:k + N, k:k + N], true(*s2b2.project(q["epsg"], utm, ex, ey)), psi[1], sample(a, left, top, PX, *s2b2.project(utm, q["epsg"], ux, uy)), true(ux, uy), psi[0], p["km"])
        with ThreadPoolExecutor(6) as pool:
            got = list(pool.map(one, take))
        v = [np.array([t[i] for t in got]) for i in range(7)]
        np.savez(work / "cells" / f"{cell}.npz", x=v[0].astype(np.float32), dem=v[1].astype(np.float32), psi=v[2], x_utm=v[3].astype(np.float32), dem_utm=v[4].astype(np.float32), psi_utm=v[5],
                 block=np.array([p["block"] for p, _ in take]), lat=np.array([p["lat"] for p, _ in take]), lon=np.array([p["lon"] for p, _ in take]))
        up = lambda a, h, s: float(np.mean([s2b2.climbs_away(i[0], j, k) > 0 for i, j, k in zip(a, h, s)]))
        fit = lambda a, h, s: float(np.median([g.turn_between(g.fitted_azimuth(i[0], j), k) for i, j, k in zip(a, h, s)]))
        report[cell] = dict(places=len(take), D1=up(v[0], v[1], v[2]), D1_utm=up(v[3], v[4], v[5]), light=[float(f([g.delta_of(k) for k in v[2]])) for f in (np.min, np.median, np.max)],
                            light_utm=[float(f([g.delta_of(k) for k in v[5]])) for f in (np.min, np.median, np.max)], read_from_picture_minus_computed=fit(v[0], v[1], v[2]), track_km=[float(v[6].min()), float(v[6].max())],
                            mean_db=[float(k) for k in v[0].mean((0, 2, 3))])
        print(cell, json.dumps(report[cell]), flush=True)
    ok = all(report[c]["places"] >= FEWEST and report[c]["D1"] >= 0.70 for c in (*MAIN, CONTROL)) and all(report[c]["D1_utm"] >= 0.70 for c in MAIN)
    (work / "gate_images.json").write_text(json.dumps(dict(pass_=ok, cells=report), indent=1))
    print("gates on the images", "pass" if ok else "FAIL")


# ---- answers and verdict ---------------------------------------------------------------------------------------------

def open_test(root, device=DEVICE):
    s3.quiet_gpu()
    work, lock, D = root / WORK, s3.only_one(root), s3.load(root)
    if not (json.loads((work / "gate_L.json").read_text())["pass_"] and (work / "gate_images.json").exists()):
        sys.exit("STOP: a gate is missing")
    keep, s3.ARMS, keep_arms = {}, ARMS, s3.ARMS
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "test"]
    group, psi = np.array([D["rows"][i]["group"] for i in ids]), np.array([D["rows"][i]["psi"] for i in ids])
    X, T = np.stack([s3.middle(D["s1"][i], N) for i in ids]), s3.heights(np.stack([s3.middle(D["dem"][i], N) for i in ids]))
    for arm, (regime, _) in ARMS.items():
        nets, rng = [s3.get(root, regime, s, False, device) for s in s3.SEEDS], np.random.default_rng(9)
        far = s3.elsewhere(group, rng)
        for c, op in s3.CONDS.items():
            keep[f"{arm}|{c}"] = s3.one_arm(D, nets, arm, s3.turn(X, op), s3.psi_after(psi, op), np.ascontiguousarray(s3.turn(T, op)), far, device)[1]
        for f in sorted((work / "cells").glob("*.npz")):
            z = np.load(f)
            other = s3.elsewhere(z["block"], rng)
            for kind in ("", "_utm"):
                m, r = s3.one_arm(D, nets, arm, z["x" + kind], z["psi" + kind], s3.heights(z["dem" + kind]), other, device)
                keep[f"{arm}|{f.stem}{kind}"], keep[f"map {arm}|{f.stem}{kind}"] = r, m.astype(np.float16)
        del nets
        s3.free(device)
        print(arm, "done", flush=True)
    s3.ARMS = keep_arms
    np.savez(work / "answers.npz", ids=np.array(ids), **keep)
    print("DONE", flush=True)


def label_of(r, unit, col=3):
    return s3.table(dict(a=dict(r_k=r)), "a", col, np.ones(len(r), bool), unit, ["k"])["k"]


def decide(ok, asis, light):
    """ok: all gates. asis and light: cell -> label; '_utm' = the same scene turned to UTM."""
    if not ok or asis[CONTROL] != "right" or any(asis[c + "_utm"] != "right" for c in MAIN):
        return "NOT TESTABLE", "not asked"
    if any(asis[c] != "inverted" for c in MAIN):
        return "NO CLAIM", "not asked"
    return "PUBLISHED PRODUCT INVERTS", "DIRECTION CURES IT THERE TOO" if all(light[c] == "right" for c in (*MAIN, CONTROL)) else "NO CLAIM"


def analyze(root):
    work = root / WORK
    A, rows, cells, tiles_ = np.load(work / "answers.npz"), json.loads((work / "tiles.json").read_text())["rows"], {}, {}
    ids = A["ids"]
    unit, orb, big = np.array([rows[i]["group"] for i in ids]), np.array([rows[i]["orbit"] for i in ids]), np.array([rows[i]["relief"] >= 100 for i in ids])
    for arm in ARMS:
        tiles_[arm] = {o: {c: label_of(A[f"{arm}|{c}"][big & (orb == o)], unit[big & (orb == o)]) for c in s3.CONDS} for o in s3.PASSES}
        cells[arm] = {}
        for f in sorted((work / "cells").glob("*.npz")):
            block = np.load(f)["block"]
            for kind in ("", "_utm"):
                v = label_of(A[f"{arm}|{f.stem}{kind}"], block)
                v["seeds"] = [[(q := label_of(A[f"{arm}|{f.stem}{kind}"], block, s))["share_right"], q["label"]] for s in range(3)]
                cells[arm][f.stem + kind] = v
    gates = json.loads((work / "gate_images.json").read_text())
    lab = {a: {c: v["label"] for c, v in cells[a].items()} for a in ARMS}
    one, two = decide(gates["pass_"] and json.loads((work / "gate_L.json").read_text())["pass_"], lab["asis"], lab["light"])
    res = dict(verdict=one, with_direction=two, cells=cells, tiles_at_20m=tiles_, gate_L=json.loads((work / "gate_L.json").read_text()), gate_images=gates)
    (root / "results").mkdir(exist_ok=True)
    (root / "results/verdict_S4b.json").write_text(json.dumps(res, indent=1))
    print(one, "|", two)
    for a in ARMS:
        for c, v in cells[a].items():
            print(f"{a:12s}{c:22s}right {100 * v['share_right']:5.1f}% [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}]  r {v['median_r']:+.2f}  size {v['spread']:.2f}  {v['label']}  seeds {[round(100 * s[0]) for s in v['seeds']]}")
        print("   S3 test tiles at 20 m", {o: {c: [round(100 * v["share_right"], 1), v["label"]] for c, v in q.items()} for o, q in tiles_[a].items()})
    return res


# ---- self-test -------------------------------------------------------------------------------------------------------

class FakeEarth:
    """Ridges written as a formula in UTM coordinates."""

    def __init__(self):
        r = np.random.default_rng(4)
        self.k = [(2 * np.pi / w * np.sin(a), 2 * np.pi / w * np.cos(a), p, w / 12) for w, a, p in zip(r.uniform(500, 1400, 24), r.uniform(0, 2 * np.pi, 24), r.uniform(0, 7, 24))]

    def ground(self, X, Y):
        h = dx = dy = 0.0
        for a, b, p, w in self.k:
            q = a * X + b * Y + p
            h, dx, dy = h + w * np.sin(q) / 3, dx + w * a * np.cos(q) / 3, dy + w * b * np.cos(q) / 3
        return h + 700, dx, dy

    def heights(self, epsg, corner, n):
        o = (np.arange(n) + .5) * 30
        return self.ground(*np.meshgrid(corner[0] + o, corner[1] - o))[0].astype(np.float32)


def made_tiles(earth, n_group):
    rng, s1, dem, rows, o = np.random.default_rng(3), [], [], [], (np.arange(132) + .5) * 20
    for k in range(n_group):
        for p, psi in (("asc", 258.0), ("desc", 102.0)):
            h, dx, dy = earth.ground(*np.meshgrid(rng.uniform(1e5, 9e5) + o, rng.uniform(1e6, 5e6) - o))
            a = np.deg2rad(psi)
            up = 12 * (dx * np.sin(a) + dy * np.cos(a))
            s1.append(np.stack([-10 - up, -17 - up]) + rng.normal(size=(2, 132, 132)))
            dem.append(h)
            rows.append(dict(part="train" if k % 5 < 3 else "tune" if k % 5 == 3 else "test", group=k, orbit=p, psi=psi, relief=200.0))
    s1 = np.stack(s1).astype(np.float32)
    t = s1[[r["part"] == "train" for r in rows]]
    return dict(rows=rows, s1=s1, dem=np.stack(dem).astype(np.float32), mean=t.mean((0, 2, 3), dtype=np.float64).tolist(), std=t.std((0, 2, 3), dtype=np.float64).tolist())


def test():
    """On the CPU, because the graphics card may be busy. One seed is trained and copied to the other two."""
    global WANT
    import contextlib, io, shutil, tempfile
    import rasterio, torch
    from rasterio.transform import from_origin
    torch.set_num_threads(6)
    ok, say = s3.reporter()
    WANT, seeds = 30, s3.SEEDS
    earth = FakeEarth()
    # a made-up published file in two regions, both passes, with an empty corner
    with tempfile.TemporaryDirectory() as d:
        root = Path(d).resolve()
        work = root / WORK
        for p in ("files", "net"):
            (work / p).mkdir(parents=True)
        for p in ("data/S1_work", "results"):
            (root / p).mkdir(parents=True)
        S, rng = {}, np.random.default_rng(1)
        for cell in CELLS:
            r, o = cell.split()
            lon0, lon1, lat0, lat1, zone, epsg, _ = BOXES[r]
            lat, lon = (lat0 + lat1) / 2, (lon0 + lon1) / 2
            x, y = s2b2.project(4326, epsg, lon, lat)
            left, top, m = 20 * np.floor(x / 20) - 13000, 20 * np.floor(y / 20) + 13000, 1300
            c = (np.arange(m) + .5) * 20
            ux, uy = s2b2.project(epsg, 32600 + zone, *np.meshgrid(left + c, top - c))
            _, dx, dy = earth.ground(ux, uy)
            a = np.deg2rad(g.radar_azimuth(lat, lon, o, zone, s2b2.distance(38.0)))
            db = np.stack([-10 - 12 * (dx * np.sin(a) + dy * np.cos(a)), -17 - 12 * (dx * np.sin(a) + dy * np.cos(a))]) + rng.normal(size=(2, m, m))
            v = np.round(10 * db).astype(np.int16)
            v[:, :150, :150] = EMPTY
            url = {}
            for k, b in zip(("VV", "VH"), v):
                url[k] = f"http://none/{r}_{o}_{k}.tif"
                with rasterio.open(work / "files" / url[k].split("/")[-1], "w", driver="GTiff", width=m, height=m, count=1, dtype="int16", crs=f"EPSG:{epsg}", transform=from_origin(left, top, 20, 20), nodata=EMPTY) as f:
                    f.write(b, 1)
            pl = []
            for n, (i, j) in enumerate((i, j) for i in range(8) for j in range(7)):
                X, Y = s2b2.project(epsg, 4326, left + 2200 + 3500 * j, top - 2200 - 3000 * i)
                pl.append(dict(region=r, lat=float(Y), lon=float(X), block=f"{r}_{i // 2}_{j // 2}", km=s2b2.distance(38.0)))
            S[cell] = dict(scene="S1A_fake", epsg=epsg, url=url, places=pl)
        (work / "scenes.json").write_text(json.dumps(S))
        D = made_tiles(earth, 130)  # the same kind of ground as in the made-up product, light 12 deg below the line as on UTM
        big = json.loads(json.dumps(dict(mean=D["mean"], std=D["std"], rows=D["rows"])))
        np.save(work / "s1.npy", D["s1"]), np.save(work / "dem.npy", D["dem"]), (work / "tiles.json").write_text(json.dumps(big))
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()) as said:
            s3.SEEDS = (0,)
            train(root, "cpu", epochs=16)
            s3.SEEDS = seeds
            for r in REGIMES:
                for k in seeds[1:]:
                    shutil.copy(s3.file_of(root, r, 0, False), s3.file_of(root, r, k, False))
        say("training and gate L", json.loads((work / "gate_L.json").read_text())["pass_"], f"{time.time() - t0:.0f} s, " + said.getvalue().split("gate L")[1][:140])
        with contextlib.redirect_stdout(io.StringIO()):
            images(root, earth=earth)
        G = json.loads((work / "gate_images.json").read_text())
        say("places, empty corner passed over, D1", G["pass_"] and all(v["places"] == WANT for v in G["cells"].values()), json.dumps({c: [v["places"], round(v["D1"], 2)] for c, v in G["cells"].items()})[:200])
        say("light on the grid as registered", all(lo - 2 <= G["cells"][c]["light"][1] <= hi + 2 for c, lo, hi in (("ALASKA asc", -36, -29), ("KORYAK desc", -58, -51), ("JAPAN desc", -21, -18), ("ALASKA desc", 52, 59), ("OTZTAL asc", -1, 2))),
            json.dumps({c: round(v["light"][1]) for c, v in G["cells"].items()}))
        say("light read from the picture agrees", max(abs(v["read_from_picture_minus_computed"]) for v in G["cells"].values()) < 6, f"{max(abs(v['read_from_picture_minus_computed']) for v in G['cells'].values()):.1f} deg")
        z = np.load(work / "cells/ALASKA asc.npz")
        e = s2b2.project(4326, 27705, z["lon"][3], z["lat"][3])
        with rasterio.open(work / "files/ALASKA_asc_VV.tif") as f:
            c, r = int(round((e[0] - f.transform.c) / 20 - 64)), int(round((f.transform.f - e[1]) / 20 - 64))
            raw = f.read(1)[r:r + 128, c:c + 128] / 10
        say("pixels are exactly those of the file", np.abs(z["x"][3, 0] - raw).max() < 1e-5)
        with contextlib.redirect_stdout(io.StringIO()):
            open_test(root, "cpu")
            res = analyze(root)
        print("     made-up product:", {a: {c: round(100 * v["share_right"]) for c, v in q.items() if not c.endswith("_utm")} for a, q in res["cells"].items()})
        say("the whole chain", res["verdict"] == "PUBLISHED PRODUCT INVERTS" and res["with_direction"].startswith("DIRECTION CURES"), res["verdict"] + " | " + res["with_direction"])
        say("told the opposite, all inverted", max(v["share_right"] for v in res["cells"]["light_wrong"].values()) < 0.2)
        (work / "gate_L.json").write_text(json.dumps(dict(pass_=False)))
        try:
            images(root, earth=earth)
            say("a failed gate keeps the product closed", False)
        except SystemExit as e:
            say("a failed gate keeps the product closed", "stays closed" in str(e))
    R, I, U = "right", "inverted", "unclear"
    base = {**{c: I for c in MAIN}, CONTROL: R, **{c + "_utm": R for c in MAIN}}
    cure = {**{c: R for c in MAIN}, CONTROL: R}
    for name, args, want in (("all as predicted", (True, base, cure), "PUBLISHED PRODUCT INVERTS"), ("only Japan fails", (True, {**base, "JAPAN desc": U}, cure), "NO CLAIM"), ("Alaska descending fails", (True, {**base, CONTROL: U}, cure), "NOT TESTABLE"),
                             ("a turned version fails", (True, {**base, "KORYAK desc_utm": U}, cure), "NOT TESTABLE"), ("a gate fails", (False, base, cure), "NOT TESTABLE")):
        say(f"verdict: {name}", decide(*args)[0] == want)
    say("verdict: no cure in one cell", decide(True, base, {**cure, "KORYAK desc": U}) == ("PUBLISHED PRODUCT INVERTS", "NO CLAIM"))
    a = np.random.default_rng(2).normal(-10, 4, (2, 264, 264))
    say("20 m images", coarse(a).shape == (2, 132, 132) and abs(10 ** (coarse(a)[0, 0, 0] / 10) - np.mean(10 ** (a[0, :2, :2] / 10))) < 0.02 * 10 ** (coarse(a)[0, 0, 0] / 10))
    return s3.finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("test", "places", "fetch", "tiles", "train", "images", "open", "analyze"))
    ap.add_argument("--project")
    a = ap.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        sys.exit("STOP: the silent CPU fallback must be off")
    root = Path(a.root).resolve()
    if a.what == "test":
        sys.exit(test())
    elif a.what in ("places", "images"):
        dict(places=places, images=images)[a.what](root, a.project)
    else:
        dict(fetch=fetch, tiles=tiles, train=train, open=open_test, analyze=analyze)[a.what](root)
