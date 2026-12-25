"""POST-HOC, from saved outputs of arm H only (no model): whose terrain does the answer show, that of the low band or that of the high band?
Not registered. Written after arm H came out NOT TESTABLE. python s2a_posthoc_bands.py ROOT -> results/posthoc/bands.json"""
import json, sys
from pathlib import Path
import numpy as np
import s2a_common as g
from s1_analyze import boot, ci
from s2a_bands import EDGE, FLIP, KEYS
root = Path(sys.argv[1]); W = root / "data/S2a_work"
rows, D, s = json.load(open(W / "tiles.json")), np.load(W / "tiles.npz")["dem"], g.Scorer("all")
test, got = [n for n, r in enumerate(rows) if r["split"] == "test"], {}
for f in (W / "pred_H").glob("g????.npz"):
    q = np.load(f)
    for j, n in enumerate(q["ids"]):
        got[int(n)] = q["pred"][:, j]
rng, cells, orb = np.random.default_rng(9), np.array([rows[n]["cell"] for n in test]), np.array([rows[n]["orbit"] for n in test])
cut = lambda n: g.pool(D[n][EDGE:EDGE + g.SIZE, EDGE:EDGE + g.SIZE].astype(float))
L, H, Z = (np.zeros((len(test), 4)) for _ in range(3))
for i, n in enumerate(test):
    t, o = cut(n), cut(test[rng.choice(np.flatnonzero(cells != cells[i]))])
    for c, k in enumerate(KEYS["H"]):
        L[i, c], H[i, c], Z[i, c] = (s(got[n][c], FLIP[a](h))[0] for a, h in ((k[0], t), (k[2], t), (k[2], o)))
out = {}
for o in ("asc", "desc"):
    m = orb == o
    b = boot((H[m] > 0).astype(float), cells[m], np.random.default_rng(9))
    out[o] = {k: dict(low_median_r=float(np.nanmedian(L[m, c])), low_abs=float(np.nanmedian(abs(L[m, c]))), high_median_r=float(np.nanmedian(H[m, c])), high_abs=float(np.nanmedian(abs(H[m, c]))),
                      high_share_right=float((H[m, c] > 0).mean()), high_ci=ci(b[:, c]), chance_abs=float(np.nanmedian(abs(Z[m, c]))), flat_answers=int(np.isnan(H[m, c]).sum())) for c, k in enumerate(KEYS["H"])}
(root / "results/posthoc/bands.json").write_text(json.dumps(out, indent=1))
for o in out:
    for k, v in out[o].items():
        print(o, k, " ".join(f"{a} {b if isinstance(b, (int, list)) else round(b, 3)}" for a, b in v.items()))
