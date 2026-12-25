"""S2a step 3: the registered analysis (ANALYSIS_PLAN.md). Refuses incomplete data.

python s2a_analyze.py ROOT       writes ROOT/results/verdict_S2a.json and results/curves_S2a.csv
"""
import csv, json, sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import s1_run
import s2a_common as g
from s1_analyze import boot, ci, label
from s2a_data import WORK
from s2a_run import OTHER, plan

SEED, RESAMPLES = 9, 2000
ARM_A = {"asc": {"CW": "inverted", "CCW": "right", "TR": "inverted", "AT": "right"},
         "desc": {"CW": "right", "CCW": "inverted", "TR": "right", "AT": "inverted"}}


def change_point(share, d):
    """d0 of P(right) = 1 / (1 + exp(-k (d - d0))), fitted to the share of right tiles at light angles d."""
    def loss(v):
        z = np.exp(v[1]) * (d - v[0])
        return float(np.mean(np.logaddexp(0, -z) * share + np.logaddexp(0, z) * (1 - share)))
    fits = [minimize(loss, (s, -1.0), method="L-BFGS-B", bounds=((-30, 30), (-5, 1.6))) for s in (-5.0, 0.0, 5.0)]
    return float(min(fits, key=lambda f: f.fun).x[0])


def curve(R, null, angles, cells):
    """R, null: tiles x angles. The registered label of one curve."""
    rng = np.random.default_rng(SEED)
    angles, hit = np.array(angles, float), (R > 0).astype(float)
    share, bs = hit.mean(0), boot(hit, cells, rng)
    cis = [ci(bs[:, k]) for k in range(len(angles))]
    lab = [label(a, c) for a, c in zip(share, cis)]
    gap = np.median(np.abs(np.nan_to_num(R)), 0) - np.median(np.abs(np.nan_to_num(null)), 0)
    d = np.array([g.delta_of(p) for p in angles])
    coarse = np.isin(angles, g.COARSE)
    ok = np.array([(l == ("right" if x > 0 else "inverted")) and v >= 0.10 for l, x, v in zip(lab, d, gap)])
    wrong = np.array([l == ("inverted" if x > 0 else "right") for l, x in zip(lab, d)])
    need, near = coarse & (np.abs(d) >= 15), coarse & (np.abs(d) >= 15) & (np.abs(d) <= 45)
    at = dict(zip(angles.tolist(), lab))
    if ok[need].all():
        name = "SOUTH"
    elif at.get(0.0) == at.get(180.0) == "right":
        name = "CONTEXT-V"
    elif ok[near].all() and not wrong[need].any():
        name = "LOCAL"
    else:
        name = "MIXED"
    points = {}
    for side in "EW":
        k = np.flatnonzero((np.abs(d) <= 30) & ((angles < 180) == (side == "E")))
        points[side] = dict(d0=change_point(share[k], d[k]), ci=ci([change_point(b, d[k]) for b in bs[:RESAMPLES][:, k]]))
    return dict(label=name, tiles=len(R), angles=angles.tolist(), share_right=share.tolist(), ci=cis, labels=lab,
                median_r=np.nanmedian(R, 0).tolist(), gap=gap.tolist(), change_point=points)


def at_the_line(c):
    return all(abs(p["d0"]) <= 5 and -10 <= p["ci"][0] and p["ci"][1] <= 10 for p in c["change_point"].values())


def decide(a_ok, b, c, controls):
    """The verdict table. b: labels per orbit, c: label of arm C or None."""
    if not controls:
        return "NO VERDICT for the curve: a control failed"
    if a_ok and set(b.values()) == {"SOUTH"}:
        return "SOUTH: light from the bottom of the image" + (", read from the shading" if c == "SOUTH" else ", cause not shown")
    if set(b.values()) == {"LOCAL"}:
        return "LOCAL: the rule holds only near the training directions"
    if "CONTEXT-V" in b.values():
        return "CONTEXT-V: the simple rule is wrong, reported as it is"
    return "NO CLAIM: all curves are reported, ask"


def read(work, arm, cfg):
    limit, conds = plan(arm, cfg)
    keys, got = [k for k, _ in conds], {}
    for f in sorted((work / f"pred_{arm}").glob("g????.npz")):
        z = np.load(f)
        if [str(k) for k in z["keys"]] != keys:
            sys.exit(f"REFUSED: {f.name} of arm {arm} has other conditions than the plan")
        for j, n in enumerate(int(v) for v in z["ids"]):
            got[n] = z["pred"][:, j]
    if len(got) != limit:
        sys.exit(f"REFUSED: arm {arm} has {len(got)} of {limit} tiles")
    return keys, got


def score(work, arm, cfg, rows, dem, window, turned):
    """r and the same against the heights of another cell, tiles x conditions."""
    keys, got = read(work, arm, cfg)
    s, rng, ids = g.Scorer(window), np.random.default_rng(SEED), sorted(got)
    cells = np.array([rows[n]["cell"] for n in ids])
    R, N = np.full((len(ids), len(keys)), np.nan), np.full((len(ids), len(keys)), np.nan)
    for q, n in enumerate(ids):
        two = np.stack([dem[n], dem[ids[rng.choice(np.flatnonzero(cells != cells[q]))]]]).astype(np.float64)
        still = None if turned else g.pool(g.view(two, 0.0, window, image=False))
        for c, k in enumerate(keys):
            t = still if still is not None else g.pool(g.view(two, float(k) - rows[n]["psi"], window, image=False))
            R[q, c], N[q, c] = s(got[n][c], t[0])[0], s(got[n][c], t[1])[0]
    return keys, R, N, cells, np.array([rows[n]["orbit"] for n in ids])


def arms_a_and_d(root, work):
    _, rows, _, dem = s1_run.load(root)
    want, s = {i for i, r in enumerate(rows) if r["split"] == "test"}, g.Scorer("all")
    new, old = {}, {}
    for f in (work / "pred_A").glob("g????.npz"):
        z = np.load(f)
        assert [str(k) for k in z["keys"]] == list(g.D4)
        new.update({int(i): z["pred"][:, j] for j, i in enumerate(z["ids"])})
    for f in (root / "data/S1_work/pred_test").glob("b????.npz"):
        z = np.load(f)
        old.update({int(i): g.pool(z["pred"][:, 0, j].astype(np.float64)) for j, i in enumerate(z["ids"])})
    if set(new) != want or set(old) != want:
        sys.exit(f"REFUSED: arm A has {len(new)} of {len(want)} tiles")
    ids, R, size = sorted(want), [], []
    undo = (lambda a: a, lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: a[::-1, ::-1])  # O E N R of S1
    for i in ids:
        h = g.pool(dem[i].astype(np.float64))
        R.append([s(new[i][c], g.D4[k](h))[0] for c, k in enumerate(g.D4)])
        back = [u(a) for u, a in zip(undo, old[i])] + [g.D4_BACK[k](new[i][c].astype(np.float64)) for c, k in enumerate(g.D4)]
        size.append([s(np.mean(back[:m], 0), h)[1] for m in (1, 2, 4, 8)])
    R, size, res = np.array(R), np.array(size), {}
    orb, cells = np.array([rows[i]["orbit"] for i in ids]), np.array([rows[i]["cell"] for i in ids])
    for o in ("asc", "desc"):
        m = orb == o
        bs, a = boot((R[m] > 0).astype(float), cells[m], np.random.default_rng(SEED)), (R[m] > 0).mean(0)
        res[o] = {k: dict(share_right=float(a[c]), ci=ci(bs[:, c]), label=label(a[c], ci(bs[:, c])), expected=ARM_A[o][k],
                          median_r=float(np.nanmedian(R[m][:, c]))) for c, k in enumerate(g.D4)}
    ok = all(v["label"] == v["expected"] for o in res.values() for v in o.values())
    names = ("original", "original and E-W mirror", "four mirrors", "all eight")
    return ok, res, {n: dict(median_size=float(np.median(size[:, c])), quartiles=np.percentile(size[:, c], [25, 75]).tolist()) for c, n in enumerate(names)}


def main(root):
    work, results = root / WORK, root / "results"
    rows, dem = json.loads((work / "tiles.json").read_text()), np.load(work / "tiles.npz")["dem"]
    cfg = json.loads((work / "gates_S2a.json").read_text())
    a_ok, arm_a, arm_d = arms_a_and_d(root, work)
    out = dict(gates=dict(G0=json.loads((work / "gate_G0.json").read_text()), W_C0=cfg), arm_A=dict(passes_for_SOUTH=a_ok, **arm_a), arm_D=arm_d)
    curves, b_labels, c_label, controls = {}, {}, None, False
    if cfg["window"]:
        w = cfg["window"]
        keys, R, N, cells, orb = score(work, "B", cfg, rows, dem, w, True)
        for o in ("asc", "desc"):
            curves[f"B {o}"] = curve(R[orb == o], N[orb == o], keys, cells[orb == o])
        b_labels = {o: curves[f"B {o}"]["label"] for o in ("asc", "desc")}
        out["at_the_line"] = bool(all(at_the_line(curves[f"B {o}"]) for o in ("asc", "desc")))
        i1 = float((score(work, "I1", dict(cfg), rows, dem, w, False)[1] > 0).mean())
        k2, R2, *_ , orb2 = score(work, "I2", cfg, rows, dem, w, True)
        same = {}
        for o in ("asc", "desc"):
            for c, k in enumerate(k2):
                a = float((R2[orb2 == o][:, c] > 0).mean())
                same[f"{o} {k}"] = [a, curves[f"B {o}"]["share_right"][keys.index(k)], ("right" if a >= 0.6 else "inverted" if a <= 0.4 else "unclear")
                                    == curves[f"B {o}"]["labels"][keys.index(k)]]
        t1 = (score(work, "T1", cfg, rows, dem, w, True)[1] > 0).mean(0).tolist()
        controls = i1 >= 0.90 and min(t1) >= 0.95
        out["controls"] = dict(I1_resampling=i1, I2_cubic=same, T1_tokenizer=t1, passed=bool(controls))
        k3, R3, N3, cells3, orb3 = score(work, "B2", cfg, rows, dem, OTHER[w], True)
        out["B2"] = {o: dict(zip(k3, (R3[orb3 == o] > 0).mean(0).tolist())) for o in ("asc", "desc")}
    if cfg["power"]:
        keys, R, N, cells, _ = score(work, "C", cfg, rows, dem, "native", False)
        curves["C"] = curve(R, N, keys, cells)
        c_label = curves["C"]["label"]
    out["curves"] = curves
    out["verdict"] = decide(a_ok, b_labels, c_label, controls) if cfg["window"] else "NO CURVE: gate W failed, only arm A is reported"
    (results / "verdict_S2a.json").write_text(json.dumps(out, indent=1))
    with open(results / "curves_S2a.csv", "w", newline="") as f:
        t = csv.writer(f)
        t.writerow(["curve", "psi", "delta", "share_right", "low", "high", "median_r", "gap", "label"])
        for n, c in curves.items():
            for k in np.argsort(c["angles"]):
                p = c["angles"][k]
                t.writerow([n, p, g.delta_of(p), c["share_right"][k], *c["ci"][k], c["median_r"][k], c["gap"][k], c["labels"][k]])
    print(json.dumps({k: v for k, v in out.items() if k != "curves"}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
