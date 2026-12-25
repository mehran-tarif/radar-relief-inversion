"""After the fact, no model: the control of S5 counted again from the stored maps with separate simple code. python s5c_posthoc_recount.py ROOT"""
import json, sys
from pathlib import Path
import numpy as np
import s2a_common as g, s3
root = Path(sys.argv[1]).resolve()
W, n = root / "data/S5c_work", 112
s3.ARMS = {k: s3.ARMS[k] for k in ("asis",)}
y, x = np.mgrid[:n, :n]
Q = np.linalg.qr(np.c_[np.ones(n * n), x.ravel() - 55.5, y.ravel() - 55.5])[0]


def plane(a):
    a = a.reshape(len(a), -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True)
    return a - (a @ Q) @ Q.T


def pooled(h):
    return h.astype(np.float64).reshape(len(h), n, 2, n, 2).mean((2, 4))


rows, dem = json.loads((W / "tiles.json").read_text())["rows"], np.load(W / "dem.npy", mmap_mode="r")
T, V, out, worst = {t["n"]: t for t in s3.real_places(root)}, json.loads((root / "results/verdict_S5_control.json").read_text()), {}, 0
for arm in s3.ARMS:
    z = np.load(W / "pred" / f"{arm}.npz")
    ids = [i for i in z["ids"]]
    big, orb = np.array([rows[i]["relief"] >= 100 for i in ids]), np.array([rows[i]["orbit"] for i in ids])
    H = plane(pooled(np.stack([dem[i, 20:244, 20:244] for i in ids])))
    H /= H.std(1, keepdims=True)
    for c in s3.CONDS:  # the maps are stored in the frame of the untouched image
        p = plane(z[f"m_{c}"])
        b = (p * H).mean(1)
        for o in s3.PASSES:
            m = big & (orb == o)
            v = dict(tiles=int(m.sum()), right=float((b[m] > 0).mean()), with_sign=float(np.mean(b[m])), left_error=float(np.mean(((p - H) ** 2).mean(1)[m])))
            out[f"{arm} {o} {c}"] = v
            worst = max(worst, abs(v["right"] - V["mirrored"][arm][o][c]["share_right"]))
    region = np.array([T[i]["region"] for i in z["places"]])
    for c in ("asc utm", "asc equi7", "desc utm", "desc equi7"):
        G = plane(pooled(np.stack([T[i]["cell"][c][1] for i in z["places"]])))
        scale = G.std(1, keepdims=True)
        p = plane(z[f"m_{c}"])
        b = (p * G / scale).mean(1)
        for r in ("YUKON", "ICELAND", "KAMCHATKA"):
            v = dict(places=int((region == r).sum()), right=float((b[region == r] > 0).mean()), with_sign=float(np.mean(b[region == r])))
            out[f"{arm} {r} {c}"] = v
            worst = max(worst, abs(v["right"] - V["real"][arm][r][c]["share_right"]))
(root / "results/posthoc/recount_S5_control.json").write_text(json.dumps(out, indent=1))
print("largest difference in the share right between the two counts:", worst)
for arm in s3.ARMS:
    print(f"{arm:12s} error left on test tiles (1 = knows nothing):", {f"{o} {c}": round(out[f"{arm} {o} {c}"]["left_error"], 2) for o in s3.PASSES for c in s3.CONDS})
print("asis loss over training:", [round(v, 2) for v in json.loads((W / "net/asis_0.json").read_text())["loss"][::4]])
