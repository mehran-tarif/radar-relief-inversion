"""POST HOC, no model: further counts for the paper, all from stored answers and stored lists. No rule and no verdict is changed.
python draft_check3_posthoc.py ROOT -> results/posthoc/draft_check3.json, results/per_place/*.csv

average   mean of the answers over mirrors and turns (arm D of S2a): signed size (slope on the true relief, as in s2a_analyze.py) and amplitude (spread of the map divided by that of the true relief).
scenes    the networks with all mirrors and turns on the two grids, with whole scenes as the unit of the bootstrap: how many of the twelve combinations keep the label right.
light     range of the light over the 48 test places only; the gates of S2b2 have it over 60, tuning places included.
training  smallest turn between the light of each combination on the grids and the light of the training images (untouched).
swath     change of the direction of the light over the swath of Sentinel-1 at several latitudes.
per_place one line per image or place: r and size of TerraMind on the two grids, with the mirror and after the way back, and of every trained network (mean of three seeds and each seed)."""
import csv, json, sys
from pathlib import Path

import numpy as np
import s1_run, s2a_common as g, s2b2, s3

NETS = {"U-Net as": ("S3_work", "asis"), "U-Net as 4x": ("S5c_work", "asis"), "U-Net ew": ("S3_work", "ew"), "U-Net ns": ("S7n_work", "ns"), "U-Net half8": ("S8h_work", "half8"), "U-Net as direction": ("S7l_work", "light"),
        "U-Net all8": ("S3_work", "all8"), "U-Net all8 4x": ("S5_work", "all8"), "U-Net all8 direction": ("S3_work", "light"), "Copernicus-FM as": ("S3B_work", "asis"), "Copernicus-FM all8": ("S3B_work", "all8"),
        "Copernicus-FM all8 direction": ("S3B_work", "light"), "SSL4EO-S12 as": ("S5b_work", "asis"), "SSL4EO-S12 all8": ("S5b_work", "all8")}

root, out = Path(sys.argv[1]).resolve(), {}
L = lambda p: json.loads((root / p).read_text())
s = g.Scorer("all")

# ---- average of the answers over mirrors and turns: the same pictures and seeds as in arm D of S2a
_, rows, _, dem = s1_run.load(root)
new, old = {}, {}
for f in (root / "data/S2a_work/pred_A").glob("g????.npz"):
    z = np.load(f)
    new.update({int(i): z["pred"][:, j] for j, i in enumerate(z["ids"])})
for f in (root / "data/S1_work/pred_test").glob("b????.npz"):
    z = np.load(f)
    old.update({int(i): g.pool(z["pred"][:, 0, j].astype(np.float64)) for j, i in enumerate(z["ids"])})
undo, signed, amp = (lambda a: a, lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: a[::-1, ::-1]), [], []
for i in sorted(new):
    h = g.pool(dem[i].astype(np.float64))
    back = [u(a) for u, a in zip(undo, old[i])] + [g.D4_BACK[k](new[i][c].astype(np.float64)) for c, k in enumerate(g.D4)]
    signed.append([s(np.mean(back[:m], 0), h)[1] for m in (1, 2, 4, 8)])
    amp.append([s.flat(np.mean(back[:m], 0)).std() / s.flat(h).std() for m in (1, 2, 4, 8)])
names = ("one image", "image and east-west mirror", "four mirrors", "all eight")
out["average"] = {n: dict(signed=float(np.median(np.array(signed)[:, c])), amplitude=float(np.median(np.array(amp)[:, c]))) for c, n in enumerate(names)}
said = L("results/verdict_S2a.json")["arm_D"]
assert abs(out["average"]["four mirrors"]["signed"] - said["four mirrors"]["median_size"]) < 1e-6 and len(signed) == 1080

# ---- scenes as the unit
sc, out["scenes"] = L("results/posthoc/draft_check.json")["scenes"], {}
for k, n in (("U-Net all8 4x", "all8 160"), ("Copernicus-FM all8", "all8 Copernicus"), ("SSL4EO-S12 all8", "all8 SSL4EO"), ("U-Net all8 direction", "light"), ("Copernicus-FM all8 direction", "light Copernicus")):
    lost = {c: [v[n]["share"], v[n]["scenes"]] for c, v in sc.items() if not (v[n]["share"] >= .6 and v[n]["scenes"][0] > .5)}
    out["scenes"][k] = dict(right_with_scenes=12 - len(lost), not_right=lost)

# ---- light
T = s3.real_places(root)
region = np.array([t["region"] for t in T])
delta = {(r, c): np.array([g.delta_of(t["psi"][c]) for t in T if t["region"] == r]) for r in s2b2.BOXES for c in s2b2.CELLS}
out["light"] = {f"{r} {c}": [float(v.min()), float(v.max())] for (r, c), v in delta.items()}
info = L("data/S3_work/tiles.json")["rows"]
have = np.array([r["psi"] for r in info if r["part"] == "train"])
turn = lambda p: np.abs((have - p + 180) % 360 - 180).min()
out["training"] = {f"{r} {c}": [float(f(turn(t["psi"][c]) for t in T if t["region"] == r)) for f in (min, max)] for r in s2b2.BOXES for c in s2b2.CELLS}
out["swath"] = {str(la): {o: float(np.ptp([g.radar_azimuth(la, 3.0, o, 31, km) for km in np.linspace(345, 640, 25)])) for o in ("asc", "desc")} for la in (0, 45, 60, 70, 80)}

# ---- one line per place or image
folder = root / "results/per_place"
folder.mkdir(exist_ok=True)


def two(p, h):
    a, b = s.flat(np.asarray(p, np.float64)), s.flat(h)
    d = np.sqrt((a @ a) * (b @ b))
    return round(float(a @ b / d), 4) if d > 1e-6 else 0.0, round(float(a.std() / b.std()), 4)


pred, fixed, came = {}, {}, {}
for f in (root / "data/S2b3_work/pred").glob("g????.npz"):
    z = np.load(f)
    pred.update({int(n): z["pred"][:, j] for j, n in enumerate(z["ids"])})
for f in (root / "data/S3_work/repair").glob("g????.npz"):
    z = np.load(f)
    fixed.update({(int(n), str(c)): z[f"pred {c}"][j] for c in z["cells"] for j, n in enumerate(z["ids"])})
for f in (root / "data/S8r_work/pred").glob("g????.npz"):
    z = np.load(f)
    came.update({(int(n), o): z["pred"][i, j] for i, o in enumerate(s3.PASSES) for j, n in enumerate(z["ids"])})
with open(folder / "terramind_two_grids.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["place", "region", "lat", "lon", "block", "pass and grid", "version", "scene", "light below the line (deg)", "r", "size"])
    for t in T:
        for j, c in enumerate(s2b2.CELLS):
            o, h = c.split()[0], g.pool(t["cell"][c][1])
            for name, p, hh in (("as it is", pred[t["n"]][j], h), ("with the mirror", fixed.get((t["n"], c)), h), ("brought back to UTM", came.get((t["n"], o)) if c.endswith("equi7") else None, g.pool(t["cell"][f"{o} utm"][1]))):
                if p is not None:
                    w.writerow([t["n"], t["region"], t["lat"], t["lon"], t["block"], c, name, t["scenes"][o]["id"].split("/")[-1], round(float(g.delta_of(t["psi"][c])), 2), *two(p, hh)])
with open(folder / "networks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["network", "kind", "image or place", "region or pass", "group or block", "relief of at least 100 m", "orientation or pass and grid"] + [f"r, {q}" for q in ("mean of the maps", "seed 0", "seed 1", "seed 2")] + ["size, mean of the maps"])
    byn = {t["n"]: t for t in T}
    for k, (d, n) in NETS.items():
        z = np.load(root / f"data/{d}/pred/{n}.npz")
        for c in s3.CONDS:
            q = np.nan_to_num(z[f"r_{c}"])
            w.writerows([k, "image", info[i]["name"], info[i]["orbit"], info[i]["group"], int(info[i]["relief"] >= 100), c, *(round(float(v), 4) for v in (q[a, 3], q[a, 0], q[a, 1], q[a, 2], q[a, 8]))] for a, i in enumerate(z["ids"]))
        for c in s2b2.CELLS:
            q = np.nan_to_num(z[f"r_{c}"])
            w.writerows([k, "place", int(i), byn[int(i)]["region"], byn[int(i)]["block"], 1, c, *(round(float(v), 4) for v in (q[a, 3], q[a, 0], q[a, 1], q[a, 2], q[a, 8]))] for a, i in enumerate(z["places"]))
(root / "results/posthoc/draft_check3.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
print({p.name: p.stat().st_size // 1024 for p in folder.glob("*.csv")}, "KB")
