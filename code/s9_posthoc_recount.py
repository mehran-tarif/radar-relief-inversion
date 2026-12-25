"""After the fact, no model: S9 counted again from the stored maps with separate simple code. python s9_posthoc_recount.py ROOT -> results/posthoc/recount_S9.json
Places, images and heights are read from the raw files; the two versions of a scene are made by s2b2.versions, everything after that is written anew here."""
import json, sys
from pathlib import Path

import numpy as np
import s9_scenes as q
root = Path(sys.argv[1]).resolve()
q.use_new_regions()
T, V = q.tiles(root), json.loads((root / "results/verdict_S9.json").read_text())
n = 112
yy, xx = np.mgrid[:n, :n]
A = np.c_[np.ones(n * n), xx.ravel(), yy.ravel()]


def off(a):
    a = np.asarray(a, np.float64)
    if a.shape[-1] == 224:
        a = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4
    v = a.ravel()
    return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]


def r(p, h):
    return 0.0 if np.std(p) < 1e-6 else float(np.corrcoef(p, h)[0, 1])


H = [{c: off(t["cell"][c][1]) for c in t["cell"]} for t in T]
P = {}
for f in sorted((root / q.WORK / "pred").glob("g????.npz")):
    z = np.load(f)
    P.update({int(i): {k[5:]: z[k][j] for k in z.files if k.startswith("pred ")} for j, i in enumerate(z["ids"])})
worst, out = 0.0, {}


def place_sets(t):
    up, down = t["up"], {"asc": "desc", "desc": "asc"}[t["up"]]
    angle = (lambda p: p - 90 if p <= 180 else 270 - p)(t["psi"][f"{down} equi7"] % 360)
    s = {"above": f"{up} equi7", "utm": f"{up} utm", "utm opposite": f"{down} utm"}
    return s | ({"opposite": f"{down} equi7"} if 15 <= angle <= 60 else {})


def count(name, get, sets=q.SETS):
    global worst
    for s in sets:
        v = [r(off(get(i, t, c)), H[i][c]) for i, t in enumerate(T) for k, c in place_sets(t).items() if k == s]
        w = V["results"][name][s]
        out[f"{name}, {s}"] = dict(n=len(v), right=int(sum(x > 0 for x in v)), median_r=float(np.median(v)))
        assert len(v) == w["n"], (name, s)
        worst = max(worst, abs(sum(x > 0 for x in v) - w["right"]))


count("TerraMind", lambda i, t, c: P[t["n"]][c])
count("TerraMind with the mirror", lambda i, t, c: P[t["n"]]["mirrored"], ("above",))
for k in q.NETS:
    z = np.load(root / q.WORK / "nets" / f"{k.replace(' ', '_')}.npz")
    count(k, lambda i, t, c: z[c][:, i].astype(np.float64).mean(0))
ups = [t["scenes"][t["up"]]["id"].split("/")[-1] for t in T]
out["overpasses in the pass lit from the upper half"] = len({(u[:3], u.split("_")[6]) for u in ups})
out["dates"] = [min(u.split("_")[4][:8] for u in ups), max(u.split("_")[4][:8] for u in ups)]
out["smallest distance between two places of a region (km)"] = min(q.km_between(a, b) for x, a in enumerate(T) for b in T[x + 1:] if a["region"] == b["region"])
(root / "results/posthoc/recount_S9.json").write_text(json.dumps(out, indent=1))
print("largest difference between the two counts (places):", worst)
for k, v in out.items():
    print(k, v)
