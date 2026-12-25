"""Does s1_analyze.py name the right pattern when the answer is known? Made-up terrain and made-up predictions, no model.

python s1_selftest.py TMP_DIR fixed|tilt|context|coin|nothing
"""
import contextlib, io, json, sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import s1_analyze
from s1_data import WORK, detrend
from s1_run import BATCH, COND, MULTI_TILES, order, turn

EXPECT = {"fixed": "FIXED: the high", "tilt": "TILT:", "context": "CONTEXT:", "coin": "COIN in", "nothing": "NO VERDICT"}
N = 200


def main(tmp, case):
    rng = np.random.default_rng(1)
    root = Path(tmp) / case
    work = root / WORK
    field = lambda s: gaussian_filter(rng.standard_normal((224, 224)), s, mode="wrap")
    dem = np.stack([200 * f / f.std() for f in (field(20) for _ in range(N))]).astype(np.float32)
    rows = [dict(split="test", orbit="asc" if i % 2 else "desc", cell=f"c{i // 2}", place=f"p{i // 2}", sample_id=f"{i}_0",
                 lat=0.0, lon=0.0, relief=500.0, d1=0.1) for i in range(N)]
    for d in ("pred_test", "pred_multi"):
        (work / d).mkdir(parents=True, exist_ok=True)
    np.savez(work / "tiles.npz", s1=np.zeros(1), dem=dem)
    (work / "tiles.json").write_text(json.dumps(dict(rows=rows)))
    (work / "gate_D1.json").write_text(json.dumps({"pass": True}))
    (work / "device_test.json").write_text(json.dumps({"device": "made up"}))

    def sign(cond, orbit):
        lit_west = (cond in "ON") == (orbit == "asc")
        s = {"fixed": 1 if lit_west else -1, "tilt": 1 if cond in "OE" else -1, "context": 1}.get(case, 0)
        return -s if rng.random() < 0.1 else s  # 10% of the tiles go against the rule

    idx = order(rows, "test")
    for folder, ids_all, conds in (("pred_test", idx, tuple(COND)), ("pred_multi", idx[:MULTI_TILES], ("O",))):
        for b in range(0, len(ids_all), BATCH):
            ids = ids_all[b:b + BATCH]
            pred = np.zeros((len(conds), 4, len(ids), 224, 224), np.float16)
            ctrl = np.zeros((len(conds), len(ids), 224, 224), np.float16)
            for c, cond in enumerate(conds):
                for j, i in enumerate(ids):
                    h = detrend(turn(dem[i].astype(np.float64), cond))
                    ctrl[c, j] = h
                    s = sign(cond, rows[i]["orbit"])
                    for k in range(4):
                        q = rng.choice([-1, 1]) if case == "coin" else s
                        pred[c, k, j] = detrend(q * h + 200 * (lambda f: f / f.std())(field(12)))
            np.savez(work / folder / f"b{b // BATCH:04d}.npz", ids=np.array(ids), cond=np.array(conds), pred=pred, ctrl=ctrl)
    with contextlib.redirect_stdout(io.StringIO()):
        s1_analyze.main(root)
    v = json.loads((root / "results/verdict_S1.json").read_text())
    ok = v["verdict"].startswith(EXPECT[case])
    print(f"{'PASS' if ok else 'FAIL'}  {case:8s} -> {v['verdict'][:70]} | draws {[d['label'] for d in v['draws'].values()]}")
    sys.exit(not ok)


if __name__ == "__main__":
    main(*sys.argv[1:3])
