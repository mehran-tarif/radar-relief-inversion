"""After the fact, no model: S4b counted again from the stored maps with separate simple code. python s4b_posthoc_recount.py ROOT"""
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]).resolve()
W, n = root / "data/S4b_work", 64
y, x = np.mgrid[:n, :n]
Q = np.linalg.qr(np.c_[np.ones(n * n), x.ravel() - 31.5, y.ravel() - 31.5])[0]
def plane(a):
    a = a.reshape(len(a), -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True)
    return a - (a @ Q) @ Q.T
A, V, out, worst = np.load(W / "answers.npz"), json.loads((root / "results/verdict_S4b.json").read_text())["cells"], {}, 0
for f in sorted((W / "cells").glob("*.npz")):
    z = np.load(f)
    for kind in ("", "_utm"):
        h = z["dem" + kind].astype(np.float64)
        H = plane(h.reshape(len(h), n, 2, n, 2).mean((2, 4)))
        H /= H.std(1, keepdims=True)
        for arm in ("asis", "light", "light_wrong"):
            b = (plane(A[f"map {arm}|{f.stem}{kind}"]) * H).mean(1)
            v = dict(places=len(b), right=float((b > 0).mean()), with_sign=float(b.mean()))
            out[f"{arm} {f.stem}{kind}"] = v
            worst = max(worst, abs(v["right"] - V[arm][f.stem + kind]["share_right"]))
(root / "results/posthoc/recount_S4b.json").write_text(json.dumps(out, indent=1))
print("largest difference between the two counts:", worst, "in", len(out), "cells")
