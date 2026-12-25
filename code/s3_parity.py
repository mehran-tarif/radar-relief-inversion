"""The two networks of Note 3 on 16 tuning tiles, answers of both machines against each other and against the true heights. python s3_parity.py ROOT"""
import json, sys
from pathlib import Path
import numpy as np
import s3
root = Path(sys.argv[1]).resolve()
D = s3.load(root)
ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "tune"][:16]
T = s3.heights(np.stack([s3.middle(D["dem"][i]) for i in ids]))
A = {d: np.load(root / s3.WORK / f"same_{d}.npy") for d in ("cuda", "mps")}
out = {}
for k, name in enumerate(("asis_0", "light_0")):
    r = {d: s3.r_of(A[d][k], T) for d in A}
    out[name] = dict(largest_difference=float(np.abs(A["cuda"][k] - A["mps"][k]).max()), share_right={d: float((np.nan_to_num(v) > 0).mean()) for d, v in r.items()}, largest_r_difference=float(np.nanmax(np.abs(r["cuda"] - r["mps"]))))
out["pass"] = all(v["share_right"]["cuda"] == v["share_right"]["mps"] and v["largest_r_difference"] < 0.01 for v in out.values())
(root / "results/S3_parity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
