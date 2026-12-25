"""POST HOC, no model. Where does the southward lean of the brightness-fitted light come from?
Per place both passes lie on the same Equi7 pixels. Brightness in dB is regressed on the climb to the east and to the north (5 x 5 mean, as in G0):
    b_pass = -k_pass * (unit vector to the radar) + e        two passes, two components: k_asc, k_desc and e follow exactly.
e is what both passes share and the radar direction cannot explain. e_north > 0: south-facing ground is brighter in both passes.
Then: the same for VH and for VH - VV, on vegetated and on bare or mossy pixels apart, and the share of vegetation on south- and north-facing ground."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
import s2b2
g, root = s2b2.g, Path(sys.argv[1])
VEG, BARE = (10, 20, 30, 90), (60, 100)  # WorldCover: tree, shrub, grass, wetland / bare or sparse, moss and lichen
rng = np.random.default_rng(3)


def fit(s, east, north, m):
    A = np.c_[np.ones(m.sum()), east[m], north[m]]
    return np.linalg.lstsq(A, s[m], rcond=None)[0][1:]


def shared(b, u):
    """b = {pass: (east, north)}, u = {pass: unit vector to the radar (east, north)} -> k_asc, k_desc, e_east, e_north"""
    A = np.zeros((4, 4))
    for i, o in enumerate(("asc", "desc")):
        A[2 * i:2 * i + 2, i] = -np.array(u[o])
        A[2 * i:2 * i + 2, 2:] = np.eye(2)
    return np.linalg.solve(A, np.r_[b["asc"], b["desc"]])


rows = []
for t in s2b2.tiles(root):
    zone, eq = s2b2.BOXES[t["region"]][4], s2b2.BOXES[t["region"]][5]
    x, y = s2b2.project(4326, eq, np.array([t["lon"]] * 2), np.array([t["lat"] - .005, t["lat"] + .005]))
    top = np.arctan2(x[1] - x[0], y[1] - y[0])  # geographic north in the picture, clockwise from its top
    dem = uniform_filter(t["cell"]["asc equi7"][1].astype(float), 5)
    gy, gx = np.gradient(dem, s2b2.PX)
    north, east = gx * np.sin(top) - gy * np.cos(top), gx * np.cos(top) + gy * np.sin(top)
    c = np.load(root / s2b2.WORK / f"coarse_{t['region']}.npz")
    ux, uy = s2b2.project(eq, 32600 + zone, *s2b2.centres(t, eq))
    j, i = ((ux - c["corner"][0]) / 60).astype(int), ((c["corner"][1] - uy) / 60).astype(int)
    cover = c["cover"][i, j]
    veg, bare = np.isin(cover, VEG), np.isin(cover, BARE)
    u = {o: (np.sin(np.deg2rad(t["psi"][f"{o} equi7"]) - top), np.cos(np.deg2rad(t["psi"][f"{o} equi7"]) - top)) for o in ("asc", "desc")}
    img = {o: [uniform_filter(b.astype(float), 5) for b in t["cell"][f"{o} equi7"][0]] for o in ("asc", "desc")}
    row = dict(region=t["region"], block=str(t["block"]), veg=float(veg.mean()), bare=float(bare.mean()))
    for name, mask in (("all", np.ones_like(veg)), ("veg", veg), ("bare", bare)):
        if mask.mean() < 0.25:
            continue
        for b, pol in ((0, "VV"), (1, "VH"), (None, "VH-VV")):
            f = {o: fit(img[o][b] if b is not None else img[o][1] - img[o][0], east, north, mask) for o in img}
            row[f"{name} {pol}"] = shared(f, u).tolist()
    steep = np.hypot(east, north) > 0.1
    south, nor = steep & (north > np.abs(east)), steep & (north < -np.abs(east))
    if min(south.sum(), nor.sum()) > 500:
        row["veg_south"], row["veg_north"] = float(veg[south].mean()), float(veg[nor].mean())
        row["tree_shrub_south"], row["tree_shrub_north"] = (float(np.isin(cover, (10, 20))[q].mean()) for q in (south, nor))
        for b, pol in ((0, "VV"), (1, "VH")):
            m = (img["asc"][b] + img["desc"][b]) / 2
            row[f"mean_dB_south_minus_north_{pol}"] = float(m[south].mean() - m[nor].mean())
    rows.append(row)


def middle(v, blocks):
    v, blocks = np.array(v), np.array(blocks)
    names = np.unique(blocks)
    where = {n: np.flatnonzero(blocks == n) for n in names}
    draws = [np.median(v[np.concatenate([where[n] for n in rng.choice(names, len(names))])]) for _ in range(1000)]
    return dict(n=len(v), median=float(np.median(v)), ci=[float(q) for q in np.percentile(draws, (2.5, 97.5))])


out = {}
for r in s2b2.BOXES:
    R = [q for q in rows if q["region"] == r]
    o = dict(vegetated_share=float(np.mean([q["veg"] for q in R])), bare_share=float(np.mean([q["bare"] for q in R])))
    for name in ("all", "veg", "bare"):
        for pol in ("VV", "VH", "VH-VV"):
            P = [q for q in R if f"{name} {pol}" in q]
            if len(P) >= 15:
                k = np.array([q[f"{name} {pol}"] for q in P])
                b = [q["block"] for q in P]
                o[f"{name} {pol}"] = dict(k_asc=float(np.median(k[:, 0])), k_desc=float(np.median(k[:, 1])), east=middle(k[:, 2], b), north=middle(k[:, 3], b))
    P = [q for q in R if "veg_south" in q]
    for a in ("veg", "tree_shrub"):
        o[f"{a}_south_minus_north"] = middle([q[f"{a}_south"] - q[f"{a}_north"] for q in P], [q["block"] for q in P])
    for pol in ("VV", "VH"):
        o[f"mean_dB_south_minus_north_{pol}"] = middle([q[f"mean_dB_south_minus_north_{pol}"] for q in P], [q["block"] for q in P])
    out[r] = o
    print(f"\n{r}: vegetated {o['vegetated_share']:.2f}, bare or mossy {o['bare_share']:.2f}")
    for k, v in o.items():
        if isinstance(v, dict) and "north" in v:
            print(f"  {k:11s} k {v['k_asc']:+6.2f} {v['k_desc']:+6.2f} | shared, north {v['north']['median']:+.2f} {np.round(v['north']['ci'], 2)} | shared, east {v['east']['median']:+.2f} {np.round(v['east']['ci'], 2)} | n {v['north']['n']}")
        elif isinstance(v, dict):
            print(f"  {k:32s} {v['median']:+.3f} {np.round(v['ci'], 3)} n {v['n']}")
(root / "results/posthoc/lean_S2b2.json").write_text(json.dumps(out, indent=1))
