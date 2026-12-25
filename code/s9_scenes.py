"""S9, independent scenes, added later (ANALYSIS_PLAN.md): twelve new regions on three continental grids of Equi7, one place per overpass in the pass that is lit from the upper half.
The two versions of a scene, the heights, the model, its seeds and the scores are those of S2b2 and S2b3; the networks are those of S3, S5, S7 and S8, none is trained.

python s9_scenes.py ROOT selftest                     no network connection, no model
python s9_scenes.py ROOT scan    --project ID         places from geometry, heights, land cover and the list of scenes -> data/S9_work/places.json; no radar image
python s9_scenes.py ROOT scan_more --project ID       Note 1: the regions that found too few places go on in the same order
python s9_scenes.py ROOT fetch   --project ID         one image per place and pass, resumable
python s9_scenes.py ROOT gates   --project ID         gates on the light and on the brightness, no model
python s9_scenes.py ROOT run     --device mps         TerraMind, and TerraMind with the mirror, resumable; no share is printed
python s9_scenes.py ROOT nets    --device mps         every trained network, resumable; no share is printed
python s9_scenes.py ROOT analyze                      results/verdict_S9.json, results/per_place_S9.csv"""
import argparse, csv, fcntl, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import s2b2, s3
g = s2b2.g

WORK, YEAR, WANT, SPARE, APART = "data/S9_work", 2021, 6, 4, 20.0
# lon0, lon1, lat0, lat1, Equi7 EPSG, pass that is lit from the upper half
REGIONS = dict(BROOKS=(-154.0, -146.0, 67.4, 69.0, 27705, "asc"), PENINSULA=(-160.0, -152.0, 55.5, 59.5, 27705, "asc"), HAWAII=(-160.0, -154.8, 18.9, 22.3, 27705, "asc"),
               AZORES=(-31.3, -25.0, 36.9, 39.8, 27704, "asc"), IRELAND=(-10.5, -8.5, 51.6, 54.3, 27704, "asc"), ZAGROS=(44.5, 50.0, 32.5, 37.0, 27703, "asc"), ALBORZ=(48.5, 54.0, 36.0, 38.5, 27703, "asc"),
               KOLYMA=(144.0, 156.0, 60.5, 65.0, 27703, "desc"), VERKHOYANSK=(126.0, 138.0, 63.0, 68.0, 27703, "desc"), SAKHALIN=(142.0, 143.8, 47.0, 51.0, 27703, "desc"), SIKHOTE=(134.5, 140.0, 44.5, 50.0, 27703, "desc"), HONSHU=(137.0, 141.0, 35.5, 40.5, 27703, "desc"))
ZONES = {27703: "as", 27704: "eu", 27705: "na"}
OTHER = dict(asc="desc", desc="asc")
SETS = ("above", "opposite", "utm", "utm opposite")  # above: Equi7, the pass lit from the upper half; the other three are lit from the lower half
UPPER_WRONG, UPPER_RIGHT, ALL_RIGHT = dict(zip(SETS, ("inverted", "right", "right", "right"))), dict(zip(SETS, ("right", "inverted", "inverted", "inverted"))), dict.fromkeys(SETS, "right")
NETS = {"U-Net as": ("S3_work", "asis", UPPER_WRONG), "U-Net as 4x": ("S5c_work", "asis", UPPER_WRONG), "U-Net ew": ("S3_work", "ew", UPPER_WRONG), "U-Net half8": ("S8h_work", "half8", UPPER_WRONG), "U-Net ns": ("S7n_work", "ns", UPPER_RIGHT),
        "U-Net all8": ("S3_work", "all8", ALL_RIGHT), "U-Net all8 4x": ("S5_work", "all8", ALL_RIGHT), "U-Net as direction": ("S7l_work", "light", ALL_RIGHT), "U-Net all8 direction": ("S3_work", "light", ALL_RIGHT),
        "Copernicus-FM as": ("S3B_work", "asis", UPPER_WRONG), "Copernicus-FM all8": ("S3B_work", "all8", ALL_RIGHT), "Copernicus-FM all8 direction": ("S3B_work", "light", ALL_RIGHT),
        "SSL4EO-S12 as": ("S5b_work", "asis", UPPER_WRONG), "SSL4EO-S12 all8": ("S5b_work", "all8", ALL_RIGHT)}


def zone_of(lon):
    return int((lon + 180) // 6) + 1


def use_new_regions():
    """The functions of s2b2.py work on these regions and on this folder."""
    s2b2.WORK, s2b2.START, s2b2.END = WORK, f"{YEAR}-06-15", f"{YEAR}-09-16"
    s2b2.BOXES = {r: (*v[:4], None, v[4], {v[5]: "inverted", OTHER[v[5]]: "right"}) for r, v in REGIONS.items()}


def overpass(image_id):
    n = image_id.split("/")[-1].split("_")
    return f"{n[0]}_{n[6]}"


def deltas(lat, lon, orbit, zone, epsg, km):
    return tuple(float(g.delta_of(p)) for p in s2b2.light_at(lat, lon, orbit, zone, epsg, km))


def km_between(p, q):
    a, b = np.deg2rad([p["lat"], p["lon"]]), np.deg2rad([q["lat"], q["lon"]])
    return 6371 * float(np.arccos(np.clip(np.sin(a[0]) * np.sin(b[0]) + np.cos(a[0]) * np.cos(b[0]) * np.cos(a[1] - b[1]), -1, 1)))


# ---- places ------------------------------------------------------------------------------------------------------------------

def candidates(region, inside):
    """All raster points in the order of their hash whose light, for a radar 500 km away, lies 15 to 60 degrees above the line in the named pass, on the named continental grid."""
    lon0, lon1, lat0, lat1, epsg, up = REGIONS[region]
    out = []
    for a in range(round((lat1 - lat0) / 0.05)):
        for b in range(round((lon1 - lon0) / 0.1)):
            lat, lon = round(lat0 + 0.05 * (a + 0.5), 3), round(lon0 + 0.1 * (b + 0.5), 3)
            out.append(dict(region=region, lat=lat, lon=lon))
    out.sort(key=lambda p: hashlib.sha256(f"idea09|S9|{p['lat']:.3f}|{p['lon']:.3f}".encode()).hexdigest())
    return (p for p in out if inside(p["lon"], p["lat"]) and -60 <= deltas(p["lat"], p["lon"], up, zone_of(p["lon"]), epsg, 500.0)[1] <= -15)


def usable(earth, p):
    """The rules of S2b2 for height and cover, on 37 x 37 pixels of 60 m, and at least one scene of each pass in the list."""
    epsg = 32600 + zone_of(p["lon"])
    x, y = s2b2.project(4326, epsg, p["lon"], p["lat"])
    corner = (60.0 * (np.floor(x / 60) - 18), 60.0 * (np.ceil(y / 60) + 18))
    h, k = earth.coarse(epsg, corner, 37, 37)
    ok = h.min() > -500 and s2b2.relief(h) >= 100 and h.mean() <= s2b2.MAX_HEIGHT and (k == 80).mean() <= 0.20 and (k == 70).mean() <= 0.20
    if not ok:
        return None
    lists = {o: earth.scenes(p["lat"], p["lon"], o) for o in ("asc", "desc")}
    return dict(p, listed=lists) if all(lists.values()) else None


def scan(root, earth):
    import geopandas as gp, shapely
    work = root / WORK
    work.mkdir(parents=True, exist_ok=True)
    if (work / "places.json").exists():
        sys.exit("the places are already chosen")
    places, log = [], {}
    for region, v in REGIONS.items():
        poly = gp.read_parquet(root / f"data/where/{ZONES[v[4]]}_zone.parquet").geometry.iloc[0]
        it, got, looked = candidates(region, lambda lo, la: bool(shapely.contains_xy(poly, lo, la))), [], 0
        while len(got) < WANT + SPARE and looked < 240:
            part = [p for _, p in zip(range(12), it)]
            if not part:
                break
            looked += len(part)
            with ThreadPoolExecutor(6) as pool:
                for q in pool.map(lambda p: usable(earth, p), part):  # in the order of the hash
                    if q and len(got) < WANT + SPARE and all(km_between(q, o) >= APART for o in got):
                        got.append(q)
        for n, q in enumerate(got):
            q.update(rank=n, block=f"{region}_{n}", split="test")
        places += got
        log[region] = dict(looked=looked, chosen=len(got))
        print(region, log[region], flush=True)
    text = json.dumps(dict(log=log, places=places), indent=1)
    (work / "places.json").write_text(text)
    print("sha256 of places.json:", hashlib.sha256(text.encode()).hexdigest())


def scan_more(root, earth):
    """Note 1, before any radar image: scan() stopped after 240 points per region. Regions with fewer than WANT + SPARE places go on in the same order to the end of the raster; places already taken stay."""
    import geopandas as gp, shapely
    work = root / WORK
    old = json.loads((work / "places.json").read_text())
    if (work / "places_first.json").exists() or list((work / "raw").glob("*")):
        sys.exit("STOP: this was done, or images exist")
    places, log = [], {}
    for region, v in REGIONS.items():
        got, looked = [p for p in old["places"] if p["region"] == region], old["log"][region]["looked"]
        if len(got) < WANT + SPARE:
            poly = gp.read_parquet(root / f"data/where/{ZONES[v[4]]}_zone.parquet").geometry.iloc[0]
            it = candidates(region, lambda lo, la: bool(shapely.contains_xy(poly, lo, la)))
            for _ in range(looked):
                next(it, None)
            while len(got) < WANT + SPARE:
                part = [p for _, p in zip(range(64), it)]
                if not part:
                    break
                looked += len(part)
                with ThreadPoolExecutor(20) as pool:
                    for q in pool.map(lambda p: usable(earth, p), part):
                        if q and len(got) < WANT + SPARE and all(km_between(q, o) >= APART for o in got):
                            got.append(q)
        for n, q in enumerate(got):
            q.update(rank=n, block=f"{region}_{n}", split="test")
        places += got
        log[region] = dict(looked=looked, chosen=len(got))
        print(region, log[region], flush=True)
    (work / "places.json").rename(work / "places_first.json")
    text = json.dumps(dict(log=log, places=places), indent=1)
    (work / "places.json").write_text(text)
    print("sha256 of places.json:", hashlib.sha256(text.encode()).hexdigest())


# ---- images ------------------------------------------------------------------------------------------------------------------

def fetch(root, earth):
    """Region by region, places in the order of their rank until WANT are complete. Pass lit from the upper half: the earliest scene of an overpass that no other place has in this role.
    Other pass: the earliest scene of an overpass that at most one other place has. Scenes in the zone of the place come first."""
    raw = root / WORK / "raw"
    raw.mkdir(exist_ok=True)
    places, taken, times = s2b2.load_places(root), set(), {}
    full = dict.fromkeys(REGIONS, 0)
    for n, p in enumerate(places):
        f, up = raw / f"p{n:03d}.npz", REGIONS[p["region"]][5]
        if f.exists():
            m = json.loads(str(np.load(f)["meta"]))
        elif full[p["region"]] >= WANT:
            continue
        else:
            epsg = 32600 + zone_of(p["lon"])
            x, y = s2b2.project(4326, epsg, p["lon"], p["lat"])
            corner = (30.0 * np.round(x / 30 - 70), 30.0 * np.round(y / 30 + 70))
            arrays, m = dict(dem=earth.heights(epsg, corner, 140)), dict(place={k: v for k, v in p.items() if k != "listed"}, dem_epsg=epsg, dem_origin=corner, scenes={}, refused=[])
            for o in (up, OTHER[up]):
                free = (lambda q: q not in taken) if o == up else (lambda q: times.get(q, 0) < 2)
                late = []
                for step in (0, 1):
                    for i in (p["listed"][o] if step == 0 else late):
                        if o in m["scenes"] or not free(overpass(i)):
                            continue
                        s = earth.scene(i, p["lat"], p["lon"])
                        if step == 0 and s["epsg"] != epsg:
                            late.append(i)
                            continue
                        if s["incidence"] is None or not 32601 <= s["epsg"] <= 32660:
                            continue
                        d = deltas(p["lat"], p["lon"], o, s["epsg"] - 32600, REGIONS[p["region"]][4], s2b2.distance(s["incidence"]))[1]
                        if o == up and not -60 <= d <= -15:
                            m["refused"].append([i, "light", d])
                            continue
                        e, q = s2b2.project(4326, s["epsg"], p["lon"], p["lat"])
                        s.update(orbit=o, origin=s2b2.request_origin(s["transform"], e, q))
                        a = earth.radar(s["id"], s["epsg"], s["origin"])
                        bad = ~np.isfinite(a) | (a <= s2b2.EMPTY + 1)
                        if bad.mean() > 0.001:
                            m["refused"].append([i, "empty pixels", float(bad.mean())])
                            continue
                        for b in range(2):
                            a[b][bad[b]] = np.median(a[b][~bad[b]])
                        arrays[o], m["scenes"][o] = a.astype(np.float32), s
                if o not in m["scenes"]:
                    break
            m["complete"] = set(m["scenes"]) == {"asc", "desc"} and bool(np.isfinite(arrays["dem"]).all() and arrays["dem"].min() > -500)
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, meta=json.dumps(m), **arrays)
            tmp.rename(f)
            print(f"{p['region']} {n} {'ok' if m['complete'] else 'DROPPED'}, refused scenes: {len(m['refused'])}", flush=True)
        if m["complete"]:
            full[p["region"]] += 1
            taken.add(overpass(m["scenes"][up]["id"]))
            q = overpass(m["scenes"][OTHER[up]]["id"])
            times[q] = times.get(q, 0) + 1
    print("complete places per region:", full, "| overpasses in the pass lit from the upper half:", len(taken))


def tiles(root):
    out = []
    for n, p in enumerate(s2b2.load_places(root)):
        f = root / WORK / "raw" / f"p{n:03d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        if not m["complete"]:
            continue
        t = {k: v for k, v in p.items() if k != "listed"} | dict(n=n, cell={}, psi={}, scenes=m["scenes"], up=REGIONS[p["region"]][5])
        for o, s in m["scenes"].items():
            v = s2b2.versions(p, s, z[o], dict(dem=z["dem"], epsg=m["dem_epsg"], origin=m["dem_origin"]))
            u, e = s2b2.light_at(p["lat"], p["lon"], o, s["epsg"] - 32600, REGIONS[p["region"]][4], s2b2.distance(s["incidence"]))
            for k, psi in (("utm", u), ("equi7", e)):
                t["cell"][f"{o} {k}"], t["psi"][f"{o} {k}"] = v[k], psi
        out.append(t)
    return out


def of_set(t, name):
    """Cell of a place that belongs to a set, or None: the other pass on Equi7 counts only from 15 to 60 degrees below the line."""
    c = {"above": f"{t['up']} equi7", "opposite": f"{OTHER[t['up']]} equi7", "utm": f"{t['up']} utm", "utm opposite": f"{OTHER[t['up']]} utm"}[name]
    return c if name != "opposite" or 15 <= g.delta_of(t["psi"][c]) <= 60 else None


def gates(root, earth):
    import s2b3
    T, out = tiles(root), {}
    jobs = [(t, o) for t in T for o in ("asc", "desc")]
    with ThreadPoolExecutor(6) as pool:
        seen = dict(zip([(t["n"], o) for t, o in jobs], pool.map(lambda j: s2b3.to_radar(earth, *j), jobs)))
    turn = {r: {o: float(np.median([g.turn_between(seen[t["n"], o], t["psi"][f"{o} utm"]) for t in T if t["region"] == r])) for o in ("asc", "desc")} for r in REGIONS if any(t["region"] == r for t in T)}
    bright = {s: float(np.mean([s2b2.climbs_away(t["cell"][c][0][0], t["cell"][c][1], t["psi"][c]) > 0 for t in T if (c := of_set(t, s))])) for s in SETS}
    ups = [overpass(t["scenes"][t["up"]]["id"]) for t in T]
    delta = {s: [float(f(g.delta_of(t["psi"][c]) for t in T if (c := of_set(t, s)))) for f in (min, max)] for s in SETS}
    out = dict(places=len(T), regions={r: sum(t["region"] == r for t in T) for r in REGIONS}, overpasses=len(set(ups)), light=turn, brightness=bright, delta=delta, places_per_set={s: sum(of_set(t, s) is not None for t in T) for s in SETS})
    out["light_ok"], out["brightness_ok"] = all(abs(v) <= 5 for d in turn.values() for v in d.values()), min(bright.values()) >= 0.70
    out["enough"] = len(set(ups)) >= 40 and sum(v >= 3 for v in out["regions"].values()) >= 6
    assert len(set(ups)) == len(T)
    (root / WORK / "gates.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---- answers -----------------------------------------------------------------------------------------------------------------

def run(root, device, gen=None, seed=None, T=None):
    s3.quiet_gpu(device)
    if gen is None:
        import torch, s1_run
        from s2a_run import Generator
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            sys.exit("STOP: the silent CPU fallback must be off")
        lock = open(root / "data/S1_work/run.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gen, seed = Generator(root, torch.device(device)), s1_run.seed
    T, out = T or tiles(root), root / WORK / "pred"
    out.mkdir(exist_ok=True)
    for b in range(0, len(T), s2b2.BATCH):
        f, part = out / f"g{b // s2b2.BATCH:04d}.npz", T[b:b + s2b2.BATCH]
        if f.exists():
            continue
        keep = dict(ids=np.array([t["n"] for t in part]))
        for c in s2b2.CELLS + ["mirrored"]:
            cell = [f"{t['up']} equi7" if c == "mirrored" else c for t in part]
            x, h = np.stack([t["cell"][k][0] for t, k in zip(part, cell)]), np.stack([t["cell"][k][1][None] for t, k in zip(part, cell)])
            if c == "mirrored":  # the repair of S3: mirror, run, mirror back
                x, h = x[..., ::-1, :], h[..., ::-1, :]
            one = []
            for k in range(s2b2.K):
                seed(b // s2b2.BATCH, k)
                one.append(gen(x).astype(np.float64))
            seed(b // s2b2.BATCH, 99)
            tok, p = gen(h, through_tokenizer=True), np.mean(one, 0)
            keep[f"pred {c}"], keep[f"tok {c}"] = ((v[..., ::-1, :] if c == "mirrored" else v).astype(np.float16) for v in (p, tok))
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, **keep)
        tmp.rename(f)
        print(f"{b // s2b2.BATCH + 1}/{-(-len(T) // s2b2.BATCH)}", flush=True)
    print("DONE", flush=True)


def nets(root, device):
    s3.quiet_gpu(device)
    lock, T, plain, out = s3.only_one(root), tiles(root), (s3.network, s3.get, s3.load), root / WORK / "nets"
    out.mkdir(exist_ok=True)
    X, psi = {c: np.stack([t["cell"][c][0] for t in T]) for c in s2b2.CELLS}, {c: np.array([t["psi"][c] for t in T]) for c in s2b2.CELLS}
    for k, (d, n, _) in NETS.items():
        f = out / f"{k.replace(' ', '_')}.npz"
        if f.exists():
            continue
        if d == "S3B_work":
            import s3b
            s3.network, s3.get, s3.load = s3b.network, s3b.get, s3b.load
        elif d == "S5b_work":
            import s3b, s5
            s5.with_mae()
            s3b._SHARED.clear()
        else:
            s3.network, s3.get, s3.load = plain
        s3.WORK = f"data/{d}"
        D, N = s3.load(root), [s3.get(root, n, s, False, device) for s in (0, 1, 2)]
        keep = {c: np.stack([s3.answer(q, s3.picture(D, X[c], psi[c], n == "light"), device) for q in N]).astype(np.float16) for c in s2b2.CELLS}
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array([t["n"] for t in T]), **keep)
        tmp.rename(f)
        del N
        s3.free(device)
        print(k, "saved", flush=True)
    print("DONE", flush=True)


# ---- verdict -----------------------------------------------------------------------------------------------------------------

def plain(a):
    a = np.asarray(a, np.float64)
    a = a.reshape(len(a), 112, 2, 112, 2).mean((2, 4)) if a.shape[-1] == 224 else a
    y, x = np.mgrid[:112, :112]
    q = np.linalg.qr(np.c_[np.ones(x.size), x.ravel() - 55.5, y.ravel() - 55.5])[0]
    v = a.reshape(len(a), -1)
    v = v - v.mean(1, keepdims=True)
    return v - (v @ q) @ q.T


def corr(p, t):
    d = np.sqrt((p ** 2).sum(1) * (t ** 2).sum(1))
    return np.where(d > 1e-6, (p * t).sum(1) / np.maximum(d, 1e-12), 0.0)


def scores(p, h, far, net):
    """r, r with the heights of a place in another region, size, for flat maps p and h. TerraMind answers in metres; the networks answer in units of the spread of the true relief, as in s3.py (Note 2)."""
    return corr(p, h), corr(p, h[far]), p.std(1) if net else p.std(1) / h.std(1)


def label(r, null, size, unit, net):
    up, u = r > 0, np.unique(unit)
    s, k = np.array([up[unit == v].sum() for v in u]), np.array([(unit == v).sum() for v in u])
    d = np.random.default_rng(9).integers(len(u), size=(10_000, len(u)))
    lo, hi = (float(v) for v in np.percentile(s[d].sum(1) / k[d].sum(1), [1.25, 98.75]))
    share, gap, sz = float(up.mean()), float(np.median(np.abs(r)) - np.median(np.abs(null))), float(np.median(size))
    name = "no relief found" if gap < 0.10 else "no side taken" if net and sz < s3.SURE else "right" if share >= 0.60 and lo > 0.50 else "inverted" if share <= 0.40 and hi < 0.50 else "unclear"
    return dict(n=len(r), units=len(u), right=int(up.sum()), share_right=share, ci=[lo, hi], median_r=float(np.median(r)), gap=gap, size=sz, label=name)


def decide(gate, lab, regions):
    """lab: set -> label of TerraMind; regions: region -> (right, places) in the set above."""
    if not (gate["light_ok"] and gate["brightness_ok"] and gate["enough"] and gate["tokenizer_ok"]) or lab["utm"] != "right" or lab["utm opposite"] != "right":
        return "NOT TESTABLE"
    if lab["above"] != "inverted":
        return "NOT CONFIRMED"
    if lab["opposite"] != "right":
        return "NO CLAIM"
    return "CONFIRMED" if all(r <= n / 2 for r, n in regions.values()) else "CONFIRMED WITH EXCEPTIONS"


def analyze(root):
    T, gate = tiles(root), json.loads((root / WORK / "gates.json").read_text())
    region, order = np.array([t["region"] for t in T]), {t["n"]: i for i, t in enumerate(T)}
    unit = {o: np.array([overpass(t["scenes"][o]["id"]) for t in T]) for o in ("asc", "desc")}
    H = {c: plain(np.stack([t["cell"][c][1] for t in T])) for c in s2b2.CELLS}
    far = np.array([np.random.default_rng([9, i]).choice(np.flatnonzero(region != region[i])) for i in range(len(T))])
    files = [np.load(f) for f in sorted((root / WORK / "pred").glob("g????.npz"))]
    at = np.array([order[int(n)] for z in files for n in z["ids"]])
    assert sorted(at) == list(range(len(T)))
    back = np.argsort(at)
    P = {c: np.concatenate([z[f"pred {c}"] for z in files])[back] for c in s2b2.CELLS + ["mirrored"]}
    K = {c: np.concatenate([z[f"tok {c}"] for z in files])[back] for c in s2b2.CELLS + ["mirrored"]}
    up = np.array([t["up"] for t in T])
    H["mirrored"] = np.where((up == "asc")[:, None], H["asc equi7"], H["desc equi7"])
    tok = {c: float((corr(plain(K[c].reshape(len(T), *K[c].shape[-2:])), H[c]) > 0).mean()) for c in P}
    gate.update(tokenizer=tok, tokenizer_ok=min(tok.values()) >= 0.95)
    rows, res = [], {}

    def by_set(maps, net, name, seed=""):
        s = {c: scores(plain(maps[c]), H[c], far, net) for c in s2b2.CELLS}
        out = {}
        for q in SETS:
            cell = [of_set(t, q) for t in T]
            w = np.array([c is not None for c in cell])
            r, null, size = (np.array([s[c][j][i] for i, c in enumerate(cell) if c]) for j in range(3))
            units = np.array([unit[c.split()[0]][i] for i, c in enumerate(cell) if c])
            out[q] = label(r, null, size, units, net)
            out[q]["regions"] = {k: [int((r[region[w] == k] > 0).sum()), int((region[w] == k).sum())] for k in REGIONS if (region[w] == k).any()}
            rows.extend([name, seed, q, T[i]["n"], T[i]["region"], c, units[j], round(float(g.delta_of(T[i]["psi"][c])), 2), round(float(r[j]), 4), round(float(size[j]), 4)] for j, (i, c) in enumerate((i, c) for i, c in enumerate(cell) if c))
        return out

    res["TerraMind"] = by_set({c: P[c] for c in s2b2.CELLS}, False, "TerraMind")
    m, h = plain(P["mirrored"]), H["mirrored"]
    r, null, size = scores(m, h, far, False)
    res["TerraMind with the mirror"] = dict(above=label(r, null, size, np.array([unit[u][i] for i, u in enumerate(up)]), False))
    rows.extend(["TerraMind with the mirror", "", "above", t["n"], t["region"], f"{t['up']} equi7", unit[t["up"]][i], round(float(g.delta_of(t["psi"][f"{t['up']} equi7"])), 2), round(float(r[i]), 4), round(float(size[i]), 4)] for i, t in enumerate(T))
    error = lambda p, c: np.sqrt(((plain(p) - H[c]) ** 2).mean(1))
    e = {"above": np.where(up == "asc", error(P["asc equi7"], "asc equi7"), error(P["desc equi7"], "desc equi7")), "above, with the mirror": np.sqrt(((m - h) ** 2).mean(1)), "utm": np.where(up == "asc", error(P["asc utm"], "asc utm"), error(P["desc utm"], "desc utm")), "above, an answer without relief": h.std(1)}
    single = {}
    for k, (_, _, want) in NETS.items():
        z = np.load(root / WORK / "nets" / f"{k.replace(' ', '_')}.npz")
        assert list(z["ids"]) == [t["n"] for t in T]
        res[k] = by_set({c: z[c].astype(np.float64).mean(0) for c in s2b2.CELLS}, True, k, "mean")
        single[k] = [{q: [v["share_right"], v["label"]] for q, v in by_set({c: z[c][s] for c in s2b2.CELLS}, True, k, s).items()} for s in range(3)]
        res[k]["as predicted"] = all(res[k][q]["label"] == want[q] for q in SETS)
    lab = {q: res["TerraMind"][q]["label"] for q in SETS}
    out = dict(verdict=dict(TerraMind=decide(gate, lab, res["TerraMind"]["above"]["regions"]), mirror="NOT TESTABLE" if not gate["tokenizer_ok"] else "MIRROR WORKS" if res["TerraMind with the mirror"]["above"]["label"] == "right" else "MIRROR FAILS" if res["TerraMind with the mirror"]["above"]["label"] == "inverted" else "NO CLAIM",
                            **{f"cue, {k}": "HOLDS" if res[k]["as predicted"] else "DOES NOT HOLD" for k in ("U-Net all8 4x", "SSL4EO-S12 all8")}, **{f"as predicted, {k}": res[k]["as predicted"] for k in NETS}),
               gates=gate, median_error_m={k: float(np.median(v)) for k, v in e.items()}, results=res, each_network=single, places=[dict(n=t["n"], region=t["region"], lat=t["lat"], lon=t["lon"], scenes={o: s["id"] for o, s in t["scenes"].items()}) for t in T])
    (root / "results/verdict_S9.json").write_text(json.dumps(out, indent=1))
    with open(root / "results/per_place_S9.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["network", "seed", "set", "place", "region", "pass and grid", "overpass", "light below the line (deg)", "r", "size"])
        w.writerows(rows)
    print(json.dumps(out["verdict"], indent=1))
    for k, v in res.items():
        print(f"{k:30s}" + " | ".join(f"{q} {100 * v[q]['share_right']:5.1f}% ({100 * v[q]['ci'][0]:.0f}-{100 * v[q]['ci'][1]:.0f}) r{v[q]['median_r']:+.2f} {v[q]['label']}" for q in SETS if q in v))
    print("TerraMind, above, per region:", res["TerraMind"]["above"]["regions"], "\nerror (m):", out["median_error_m"])


def selftest():
    ok, say = s3.reporter()
    good = dict(light_ok=True, brightness_ok=True, enough=True, tokenizer_ok=True)
    R, bad = dict(A=(0, 6), B=(3, 6)), dict(A=(0, 6), B=(4, 6))
    say("verdicts", [decide(*v) for v in ((good, UPPER_WRONG, R), (good, UPPER_WRONG, bad), (good, dict(UPPER_WRONG, above="unclear"), R), (good, dict(UPPER_WRONG, utm="unclear"), R), (dict(good, enough=False), UPPER_WRONG, R), (good, dict(UPPER_WRONG, opposite="unclear"), R))]
        == ["CONFIRMED", "CONFIRMED WITH EXCEPTIONS", "NOT CONFIRMED", "NOT TESTABLE", "NOT TESTABLE", "NO CLAIM"])
    rng, unit = np.random.default_rng(0), np.arange(60)
    q = [label(r, rng.normal(0, .05, 60), np.full(60, z), unit, True)["label"] for r, z in ((np.full(60, .8), .9), (np.full(60, -.8), .9), (np.full(60, .8), .1), (rng.normal(0, .05, 60), .9))]
    say("labels", q == ["right", "inverted", "no side taken", "no relief found"], str(q))
    hill = plain(np.random.default_rng(1).normal(size=(4, 112, 112))) * 250.0
    say("the size of a true answer is 1 in both units", np.allclose(scores(hill, hill, np.array([1, 0, 3, 2]), False)[2], 1) and np.allclose(scores(hill / hill.std(1, keepdims=True), hill, np.array([1, 0, 3, 2]), True)[2], 1))
    say("overpass from the name of a scene", overpass("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20210615T160000_20210615T160025_027371_0344D5_1234") == "S1B_027371")
    for r, v in REGIONS.items():
        d = {o: [deltas(la, lo, o, zone_of(lo), v[4], 500.0) for lo in np.linspace(v[0] + .05, v[1] - .05, 5) for la in np.linspace(v[2], v[3], 4)] for o in ("asc", "desc")}
        up, low = [x[1] for x in d[v[5]]], [x[1] for x in d[OTHER[v[5]]]]
        say(f"{r}: light on Equi7", max(up) < 0 < min(low) and all(x[0] > 0 for o in d for x in d[o]), f"{min(up):.0f} to {max(up):.0f} in the pass lit from above, {min(low):.0f} to {max(low):.0f} in the other")
    return s3.finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("selftest", "scan", "scan_more", "fetch", "gates", "run", "nets", "analyze"))
    ap.add_argument("--project")
    ap.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    root = Path(a.root).resolve()
    use_new_regions()
    if a.what in ("scan", "scan_more", "fetch", "gates"):
        if not a.project:
            sys.exit("STOP: --project is needed (your own Cloud project)")
        dict(scan=scan, scan_more=scan_more, fetch=fetch, gates=gates)[a.what](root, s2b2.Earth(a.project))
    elif a.what == "selftest":
        sys.exit(selftest())
    else:
        dict(run=lambda r: run(r, a.device), nets=lambda r: nets(r, a.device), analyze=analyze)[a.what](root)
