"""Extra number for the S2r report, written before any answer was seen; no rule depends on it.
Counts answers without any relief (r is nan) for every cell. In the registered labels they count as "not right", so they could favour "inverted".
python s2r_flat.py ROOT -> results/flat_S2r.json"""
import json, sys
from pathlib import Path
import numpy as np
import s2a_common as g
from s2r import load, members_of, plan
root = Path(sys.argv[1])
work, rows, triples, *_ = load(root)
disc, full, out, most = g.Scorer("square"), g.Scorer("all"), {}, (0, "")
for arm, (sets, conds) in plan().items():
    r, s = triples if sets == "T" else rows, disc if arm in ("B", "I2", "I3") else full
    flat, n = {}, {}
    for f in sorted((work / f"pred_{arm}").glob("g????.npz")):
        z = np.load(f)
        pred, keys = z["pred"], [str(k) for k in z["keys"]]
        for j, i in enumerate(z["ids"]):
            for c, k in enumerate(keys):
                cell = f"{arm} {r[int(i)].get('set', 'T')} {r[int(i)]['orbit']} {k}"
                v = s.flat(np.nan_to_num(pred[c, j].astype(np.float64)))
                n[cell], flat[cell] = n.get(cell, 0) + 1, flat.get(cell, 0) + int(np.sqrt(v @ v) < 1e-6)
    out.update({k: dict(images=n[k], flat=flat[k], share=flat[k] / n[k]) for k in n})
over = {k: v for k, v in out.items() if v["share"] > 0.02}
(root / "results/flat_S2r.json").write_text(json.dumps(dict(over_2_percent=over, all=out), indent=1))
print("cells", len(out), "| images", sum(v["images"] for v in out.values()), "| flat", sum(v["flat"] for v in out.values()), "| cells above 2%:", len(over))
for k, v in over.items():
    print(" ", k, f"{v['flat']} of {v['images']}")
