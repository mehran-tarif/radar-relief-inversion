"""After the fact, no model: the two controls of S7 counted again from the stored maps with separate simple code. python s7_posthoc_recount.py ROOT -> results/posthoc/recount_S7.json"""
import json, sys
from pathlib import Path
import numpy as np
import s3
root = Path(sys.argv[1]).resolve()
n = 112
y, x = np.mgrid[:n, :n]
Q = np.linalg.qr(np.c_[np.ones(n * n), x.ravel() - 55.5, y.ravel() - 55.5])[0]


def plane(a):
    a = a.reshape(len(a), -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True)
    return a - (a @ Q) @ Q.T


def pooled(h):
    return h.astype(np.float64).reshape(len(h), n, 2, n, 2).mean((2, 4))


def numbers(p, t, sel):
    b, c = (p * t).mean(1)[sel], ((p * t).sum(1) / np.sqrt((p ** 2).sum(1) * (t ** 2).sum(1)))[sel]
    return dict(count=int(sel.sum()), right=float((b > 0).mean()), with_sign=float(b.mean()), median_r=float(np.median(c)))


T, V, out, worst = {t["n"]: t for t in s3.real_places(root)}, json.loads((root / "results/verdict_S7.json").read_text()), {}, [0, 0]
for run, W, arms in (("ns", root / "data/S7n_work", ("ns",)), ("light0", root / "data/S7l_work", ("light", "light_wrong"))):
    rows, dem = json.loads((W / "tiles.json").read_text())["rows"], np.load(W / "dem.npy", mmap_mode="r")
    for arm in arms:
        z = np.load(W / "pred" / f"{arm}.npz")
        big, orb = np.array([rows[i]["relief"] >= 100 for i in z["ids"]]), np.array([rows[i]["orbit"] for i in z["ids"]])
        H = plane(pooled(np.stack([dem[i, 20:244, 20:244] for i in z["ids"]])))
        H /= H.std(1, keepdims=True)
        todo = [("mirrored", o, c, H, big & (orb == o)) for c in s3.CONDS for o in s3.PASSES]
        region = np.array([T[i]["region"] for i in z["places"]])
        for c in ("asc utm", "asc equi7", "desc utm", "desc equi7"):
            G = plane(pooled(np.stack([T[i]["cell"][c][1] for i in z["places"]])))
            G /= G.std(1, keepdims=True)
            todo += [("real", r, c, G, region == r) for r in ("YUKON", "ICELAND", "KAMCHATKA")]
        maps = {c: plane(z[f"m_{c}"]) for c in {t[2] for t in todo}}  # stored in the frame of the untouched image
        for part, a, c, t, sel in todo:
            v = out[f"{run} {arm} {a} {c}"] = numbers(maps[c], t, sel)
            w = V[run][part][arm][a][c]
            worst = [max(worst[0], abs(v["right"] - w["share_right"])), max(worst[1], abs(v["median_r"] - w["median_r"]))]
        tr = [r for r in rows if r["part"] == "train"]
    out[f"{run} training images"] = {o: dict(count=sum(r["orbit"] == o for r in tr), psi=[float(f(r["psi"] for r in tr if r["orbit"] == o)) for f in (min, max)]) for o in s3.PASSES}
(root / "results/posthoc/recount_S7.json").write_text(json.dumps(out, indent=1))
print("largest difference between the two counts, share right and median r:", worst)
print({k: v for k, v in out.items() if "training" in k})
for run in V:
    for arm, S in V[run]["seeds"].items():
        print(run, arm, {f"{o} {c}": [round(100 * s[o][c][0], 1) for s in S] for o in s3.PASSES for c in s3.CONDS})
