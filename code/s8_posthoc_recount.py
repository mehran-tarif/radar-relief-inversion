"""After the fact, no model: both tests of S8 counted again from the stored maps with separate simple code. python s8_posthoc_recount.py ROOT -> results/posthoc/recount_S8.json"""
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


T, out, worst = {t["n"]: t for t in s3.real_places(root)}, {}, [0, 0]


def compare(v, w):
    global worst
    worst = [max(worst[0], abs(v["right"] - w["share_right"])), max(worst[1], abs(v["median_r"] - w["median_r"]))]
    return v


half8 = root / "results/verdict_S8_half8.json"
if half8.exists() and "mirrored" in json.loads(half8.read_text()):
    V, W = json.loads(half8.read_text()), root / "data/S8h_work"
    rows, dem, z = json.loads((W / "tiles.json").read_text())["rows"], np.load(W / "dem.npy", mmap_mode="r"), np.load(W / "pred/half8.npz")
    big, orb, region = np.array([rows[i]["relief"] >= 100 for i in z["ids"]]), np.array([rows[i]["orbit"] for i in z["ids"]]), np.array([T[i]["region"] for i in z["places"]])
    H = plane(pooled(np.stack([dem[i, 20:244, 20:244] for i in z["ids"]])))
    H /= H.std(1, keepdims=True)
    for c in s3.CONDS:  # stored in the frame of the untouched image
        for o in s3.PASSES:
            out[f"half8 {o} {c}"] = compare(numbers(plane(z[f"m_{c}"]), H, big & (orb == o)), V["mirrored"]["half8"][o][c])
    for c in ("asc utm", "asc equi7", "desc utm", "desc equi7"):
        G = plane(pooled(np.stack([T[i]["cell"][c][1] for i in z["places"]])))
        G /= G.std(1, keepdims=True)
        for r in ("YUKON", "ICELAND", "KAMCHATKA"):
            out[f"half8 {r} {c}"] = compare(numbers(plane(z[f"m_{c}"]), G, region == r), V["real"]["half8"][r][c])
    ways = {o: sorted({tuple(op for op in range(8) if 90 < s3.psi_after(r["psi"], op) < 270) for r in rows if r["part"] == "train" and r["orbit"] == o}) for o in s3.PASSES}
    out["ways of the training images"] = ways
V, Z = json.loads((root / "results/verdict_S8_return.json").read_text())["cells"], [np.load(f) for f in sorted((root / "data/S8r_work/pred").glob("g????.npz"))]
ids, P = np.concatenate([z["ids"] for z in Z]), np.concatenate([z["pred"] for z in Z], 1)
region = np.array([T[int(i)]["region"] for i in ids])
for j, o in enumerate(s3.PASSES):
    G = plane(pooled(np.stack([T[int(i)]["cell"][f"{o} utm"][1] for i in ids])))
    for r in ("YUKON", "ICELAND", "KAMCHATKA"):
        p = plane(np.nan_to_num(P[j]))
        with np.errstate(invalid="ignore", divide="ignore"):
            q = numbers(p, G, region == r)
        out[f"return {r} {o}"] = dict(q, error_m=float(np.median(np.sqrt(((p - G) ** 2).mean(1))[region == r])))
        worst[0] = max(worst[0], abs(q["right"] - V[f"{r} {o} equi7"]["share_right"]))
        assert abs(out[f"return {r} {o}"]["error_m"] - V[f"{r} {o} equi7"]["error_m"]) < .05
(root / "results/posthoc/recount_S8.json").write_text(json.dumps(out, indent=1))
print("largest difference between the two counts, share right and (half8) median r:", worst)
for k, v in out.items():
    print(k, v if not isinstance(v, dict) or "right" not in v else (v["count"], round(100 * v["right"], 1), round(v["median_r"], 3), round(v.get("error_m", 0), 1)))
