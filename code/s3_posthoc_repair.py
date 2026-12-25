"""After the fact, no model: is the repair of S3 (Q4) counted right, and why is its error smaller than on UTM? python s3_posthoc_repair.py ROOT"""
import json, sys
from pathlib import Path
import numpy as np
import s2a_common as g, s2b2, s3
root = Path(sys.argv[1]).resolve()
T = {t["n"]: t for t in s3.real_places(root)}
s, n = g.Scorer("all"), 112
y, x = np.mgrid[:n, :n]
A = np.c_[np.ones(n * n), x.ravel(), y.ravel()]
def plane(a):
    a = a.ravel().astype(np.float64)
    return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
new, old = {}, {}
for f in sorted((root / "data/S3_work/repair").glob("g????.npz")):
    z = np.load(f)
    for c in z["cells"]:
        new.update({(int(i), str(c)): z[f"pred {c}"][j] for j, i in enumerate(z["ids"])})
for f in sorted((root / "data/S2b3_work/pred").glob("g????.npz")):
    z = np.load(f)
    old.update({(int(i), c): z["pred"][k, j] for j, i in enumerate(z["ids"]) for k, c in enumerate(s2b2.CELLS)})
out = {}
for region in s2b2.BOXES:
    for name, src, cells in (("before", old, s2b2.CELLS), ("repaired", new, s2b2.CELLS)):
        for c in cells:
            ids = [i for i, t in T.items() if t["region"] == region and (i, c) in src]
            if not ids:
                continue
            P, H = [plane(src[i, c]) for i in ids], [plane(T[i]["cell"][c][1].reshape(n, 2, n, 2).mean((1, 3))) for i in ids]
            r = [float(np.corrcoef(p, h)[0, 1]) if p.std() > 1e-6 else np.nan for p, h in zip(P, H)]
            v = dict(places=len(ids), right=float(np.mean(np.nan_to_num(r) > 0)), median_r=float(np.nanmedian(r)), size=float(np.median([p.std() / h.std() for p, h in zip(P, H)])),
                     relief_with_sign=float(np.median([p @ h / (h @ h) for p, h in zip(P, H)])), error_m=float(np.median([np.sqrt(np.mean((p - h) ** 2)) for p, h in zip(P, H)])),
                     light_below_line=float(np.median([g.delta_of(T[i]["psi"][c]) * (-1 if name == "repaired" else 1) for i in ids])))
            out[f"{region} {c} {name}"] = v
            print(f"{region:10s}{c:12s}{name:9s}" + "  ".join(f"{k} {q:.2f}" if isinstance(q, float) else f"{k} {q}" for k, q in v.items()))
(root / "results/posthoc/repair_S3.json").write_text(json.dumps(out, indent=1))
