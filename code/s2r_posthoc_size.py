"""After the fact, no model: does the size of TerraMind's answer grow when the light moves away from the horizontal line? Arm B of S2r (turned images).
python s2r_posthoc_size.py ROOT -> results/posthoc/size_S2r.json. Made after Q4 of S3; not registered, no verdict."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import s2a_common as g, s2r
from s1_analyze import boot, ci

root = Path(sys.argv[1]).resolve()
KEYS = {d: [f"{g.at(s, d):g}" for s in "EW"] for d in (0.0, 15.0, 30.0, 45.0, 60.0)}


def one(job):
    psi, h, maps = job
    s, out = g.Scorer("square"), []
    for d, two in KEYS.items():
        v = []
        for k in two:
            t, p = s.flat(g.pool(g.view(h[None].astype(np.float64), float(k) - psi, "square", image=False))[0]), s.flat(maps[k])
            v.append([p @ t / np.sqrt((p @ p) * (t @ t)) if p.std() > 1e-6 else 0.0, p.std() / t.std(), p @ t / (t @ t), np.sqrt(np.mean((p - t) ** 2))])
        out.append(np.mean(v, 0))  # mean of the two sides
    return np.array(out)


if __name__ == "__main__":
    work, rows, _, _, dem, _, _ = s2r.load(root)
    got = {}
    for f in (work / "pred_B").glob("g????.npz"):
        z = np.load(f)
        pred, keys = z["pred"], [str(k) for k in z["keys"]]
        got.update({int(n): {k: pred[keys.index(k), j] for two in KEYS.values() for k in two} for j, n in enumerate(z["ids"])})
    ids = sorted(got)
    with Pool(4) as pool:
        A = np.array(pool.map(one, [(rows[n]["psi"], dem[n], got[n]) for n in ids], chunksize=8))  # tiles x angles x (r, size, with sign, error)
    names, D, out = ("r", "size", "relief_with_sign", "error_m"), list(KEYS), {}
    cells, orb, st = (np.array([rows[n][k] for n in ids]) for k in ("cell", "orbit", "set"))
    for name, m in [("all", np.ones(len(ids), bool))] + [(f"{s} {o}", (st == s) & (orb == o)) for s in "FD" for o in ("asc", "desc")]:
        q = {f"{d:g}": dict(zip(names, np.median(A[m, i], 0).tolist())) for i, d in enumerate(D)}
        for a, b in ((15.0, 30.0), (15.0, 45.0)):
            diff = A[m, D.index(b)] - A[m, D.index(a)]
            bs = boot(diff, cells[m], np.random.default_rng(9))
            q[f"{b:g} minus {a:g}, mean and 97.5% interval"] = {k: [float(diff[:, i].mean()), ci(bs[:, i])] for i, k in enumerate(names)}
        out[name] = dict(tiles=int(m.sum()), cells=len(set(cells[m])), light_below_line=q)
        print(name, m.sum(), "tiles")
        for k, v in q.items():
            print("   ", k, "  ".join(f"{a} {b:.2f}" if isinstance(b, float) else f"{a} {b[0]:+.3f} [{b[1][0]:+.3f}, {b[1][1]:+.3f}]" for a, b in v.items()))
    (root / "results/posthoc/size_S2r.json").write_text(json.dumps(out, indent=1))
