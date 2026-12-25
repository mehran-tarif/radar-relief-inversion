"""After the fact, no model: S10 counted again from the stored maps with separate simple code. python s10_posthoc_recount.py ROOT -> results/posthoc/recount_S10.json"""
import json, sys
from pathlib import Path

import numpy as np
import s3
root = Path(sys.argv[1]).resolve()
n = 112
yy, xx = np.mgrid[:n, :n]
A = np.c_[np.ones(n * n), xx.ravel(), yy.ravel()]
Q = np.linalg.qr(A)[0]


def off(a):
    a = np.asarray(a, np.float64)
    if a.shape[-1] == 224:
        a = (a[:, 0::2, 0::2] + a[:, 1::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 1::2]) / 4
    v = a.reshape(len(a), -1)
    return v - (v @ Q) @ Q.T


V, T = json.loads((root / "results/verdict_S10.json").read_text()), {t["n"]: t for t in s3.real_places(root)}
rows, dem = json.loads((root / "data/S10_work/tiles.json").read_text())["rows"], np.load(root / "data/S10_work/dem.npy", mmap_mode="r")
out, worst = {}, 0.0
for seed in range(3, 10):
    z = np.load(root / f"data/S10_work/pred/light_{seed}.npz")
    big, orb = np.array([rows[i]["relief"] >= 100 for i in z["ids"]]), np.array([rows[i]["orbit"] for i in z["ids"]])
    H = off(np.stack([dem[i, 20:244, 20:244] for i in z["ids"]]))
    region = np.array([T[int(i)]["region"] for i in z["places"]])
    res = {}
    for c in "OENR":  # stored in the frame of the untouched image
        up = (off(z[f"m_{c}"]) * H).sum(1) > 0
        for o in ("asc", "desc"):
            w = big & (orb == o)
            res[f"{o} {c}"] = int(up[w].sum())
            worst = max(worst, abs(up[w].mean() - V["new"][str(seed)]["mirrored"][o][c]["share_right"]))
    for c in ("asc utm", "asc equi7", "desc utm", "desc equi7"):
        up = (off(z[f"m_{c}"]) * off(np.stack([T[int(i)]["cell"][c][1] for i in z["places"]]))).sum(1) > 0
        for r in ("YUKON", "ICELAND", "KAMCHATKA"):
            res[f"{r} {c}"] = int(up[region == r].sum())
            worst = max(worst, abs(up[region == r].mean() - V["new"][str(seed)]["real"][r][c]["share_right"]))
    out[seed] = res
(root / "results/posthoc/recount_S10.json").write_text(json.dumps(out, indent=1))
print("largest difference between the two counts:", worst)
for k, v in out.items():
    print(k, v)
