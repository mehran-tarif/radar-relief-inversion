"""S1 step 3: the pre-registered analysis (ANALYSIS_PLAN.md). Refuses incomplete data.

python s1_analyze.py ROOT       writes ROOT/results/verdict_S1.json and a per-tile table
"""
import csv, json, sys
from pathlib import Path

import numpy as np

from s1_run import MULTI_TILES, order

COND, B, SEED, LEVEL = ("O", "E", "N", "R"), 10_000, 9, 97.5


def pearson(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 1e-9 else float("nan")


def detrend(h):
    n = h.shape[-1]
    yy, xx = np.mgrid[:n, :n] / n - 0.5
    A = np.c_[np.ones(n * n), xx.ravel(), yy.ravel()]
    return h - (A @ np.linalg.lstsq(A, h.ravel(), rcond=None)[0]).reshape(h.shape)


def turn(a, c):
    return a[::-1] if c == "N" else a[:, ::-1] if c == "E" else a[::-1, ::-1] if c == "R" else a


def ew_slope(h):
    return np.gradient(h.reshape(28, 8, 28, 8).mean((1, 3)), axis=1)


def boot(values, cells, rng):
    """Bootstrap over cells. values: tiles x columns. Returns B x columns of means."""
    u, inv = np.unique(cells, return_inverse=True)
    tot = np.zeros((len(u), values.shape[1]))
    np.add.at(tot, inv, values)
    cnt = np.bincount(inv, minlength=len(u))
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)
    return (w @ tot) / (w @ cnt)[:, None]


def ci(x):
    t = (100 - LEVEL) / 2
    return [float(v) for v in np.percentile(x, [t, 100 - t])]


def label(a, c):
    return "right" if a >= 0.60 and c[0] > 0.5 else "inverted" if a <= 0.40 and c[1] < 0.5 else "unclear"


def pattern(acc, lab, nr, eo):
    if {lab["O"], lab["E"]} == {"right", "inverted"} and np.sign(nr[0]) == np.sign(eo) and (nr[1][0] > 0 or nr[1][1] < 0):
        return "FIXED"
    if lab["O"] == lab["E"] == "right" and lab["N"] == lab["R"] == "inverted":
        return "TILT"
    if all(v == "right" for v in lab.values()) and max(acc.values()) - min(acc.values()) < 0.10:
        return "CONTEXT"
    if lab["O"] == "right" and all(lab[c] == "unclear" for c in "ENR"):
        return "MEMORY"
    return "MIXED"


def coin(folder, want, rows, dem):
    """Note 2: is the sign a random draw? Every generated sample is scored on its own (originals only)."""
    got = {}
    for f in sorted(folder.glob("b????.npz")):
        z = np.load(f)
        for j, i in enumerate(int(v) for v in z["ids"]):
            got[i] = z["pred"][0, :, j]
    if set(got) != set(want):
        sys.exit(f"REFUSED: {len(set(got) & set(want))} of {len(want)} tiles are done in {folder.name}")
    ids, rng = sorted(got), np.random.default_rng(SEED)
    cells = np.array([rows[i]["cell"] for i in ids])
    orb = np.array([rows[i]["orbit"] for i in ids])
    rs, rn, rm = [], [], []
    for n, i in enumerate(ids):
        s = got[i].astype(np.float64)
        h, o = detrend(dem[i]), detrend(dem[ids[rng.choice(np.flatnonzero(cells != cells[n]))]])
        rs.append([pearson(q, h) for q in s])
        rn.append([pearson(q, o) for q in s])
        rm.append(pearson(s.mean(0), h))
    rs, rn, rm = np.nan_to_num(np.array(rs)), np.nan_to_num(np.array(rn)), np.nan_to_num(np.array(rm))
    u, inv = np.unique(cells, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(u))]
    same = np.full(len(ids), np.nan)  # share of same-sign pairs among pairs where both samples have |r| >= 0.3
    for n, r in enumerate(rs):
        p = [r[a] * r[b] > 0 for a in range(len(r)) for b in range(a + 1, len(r)) if min(abs(r[a]), abs(r[b])) >= 0.3]
        if p:
            same[n] = np.mean(p)
    gaps, sames = [], []
    for _ in range(2000):
        s = np.concatenate([groups[g] for g in rng.integers(len(u), size=len(u))])
        gaps.append(np.median(np.abs(rs[s])) - np.median(np.abs(rn[s])))
        if np.isfinite(same[s]).any():
            sames.append(np.nanmean(same[s]))
    gap, n_pairs = float(np.median(np.abs(rs)) - np.median(np.abs(rn))), int(np.isfinite(same).sum())
    share, share_ci = (float(np.nanmean(same)), ci(sames)) if n_pairs else (None, None)
    acc = {o: float((rs[orb == o] > 0).mean()) for o in ("asc", "desc")}
    signal = bool(gap >= 0.10 and ci(gaps)[0] > 0)
    if not signal:
        name = "NO SIGNAL in single samples"
    elif n_pairs < 30:
        name = "TOO FEW strong pairs"
    elif share <= 0.70 and share_ci[1] < 0.80 and all(0.40 <= v <= 0.60 for v in acc.values()):
        name = "COIN"
    elif share >= 0.90:
        name = "STABLE"
    else:
        name = "PARTLY RANDOM"
    return dict(tiles=len(ids), single_abs_r=float(np.median(np.abs(rs))), null_abs_r=float(np.median(np.abs(rn))), gap=gap, gap_ci=ci(gaps),
                mean_abs_r=float(np.median(np.abs(rm))), same_sign_share=share, same_sign_ci=share_ci, tiles_with_strong_pairs=n_pairs,
                single_accuracy=acc, single_signal=signal, label=name)


def main(root):
    work, results = root / "data/S1_work", root / "results"
    results.mkdir(exist_ok=True)
    rows = json.loads((work / "tiles.json").read_text())["rows"]
    dem = np.load(work / "tiles.npz")["dem"].astype(np.float64)
    want = {i for i, r in enumerate(rows) if r["split"] == "test"}
    draws = {"one_step": coin(work / "pred_test", want, rows, dem),
             "sixteen_steps": coin(work / "pred_multi", order(rows, "test")[:MULTI_TILES], rows, dem)}
    r1, r2, ct, mean_o = {}, {}, {}, {}
    for f in sorted((work / "pred_test").glob("b????.npz")):
        z = np.load(f)
        assert tuple(z["cond"]) == COND
        pred, ctrl = z["pred"].astype(np.float64).mean(1), z["ctrl"].astype(np.float64)
        for j, i in enumerate(int(v) for v in z["ids"]):
            h = detrend(dem[i])
            r1[i] = [pearson(pred[c, j], turn(h, k)) for c, k in enumerate(COND)]
            r2[i] = [pearson(ew_slope(pred[c, j]), ew_slope(turn(h, k))) for c, k in enumerate(COND)]
            ct[i] = [pearson(ctrl[c, j], turn(h, k)) for c, k in enumerate(COND)]
            mean_o[i] = pred[0, j]
    if set(r1) != want:
        sys.exit(f"REFUSED: {len(set(r1) & want)} of {len(want)} test tiles are done")

    ids = sorted(want)
    R, R2, CT = (np.array([d[i] for i in ids]) for d in (r1, r2, ct))
    cells = np.array([rows[i]["cell"] for i in ids])
    orb = np.array([rows[i]["orbit"] for i in ids])
    place = np.array([rows[i]["place"] for i in ids])
    rng = np.random.default_rng(SEED)

    # Gate E1: |r| on originals against |r| with the DEM of another cell.
    other = np.empty(len(ids), int)
    for n in range(len(ids)):
        other[n] = rng.choice(np.flatnonzero(cells != cells[n]))
    null = np.abs([pearson(mean_o[ids[n]], detrend(dem[ids[other[n]]])) for n in range(len(ids))])
    real = np.abs(np.nan_to_num(R[:, 0]))
    u, inv = np.unique(cells, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(u))]
    diff = []
    for _ in range(2000):
        s = np.concatenate([groups[g] for g in rng.integers(len(u), size=len(u))])
        diff.append(np.median(real[s]) - np.median(null[s]))
    gap = float(np.median(real) - np.median(null))
    gates = {"D1": json.loads((work / "gate_D1.json").read_text()),
             "T0": {"accuracy": dict(zip(COND, (CT > 0).mean(0).tolist())), "pass": bool(((CT > 0).mean(0) >= 0.95).all())},
             "E1": {"median_abs_r": float(np.median(real)), "null": float(np.median(null)), "gap": gap, "ci": ci(diff),
                    "pass": bool(gap >= 0.10 and ci(diff)[0] > 0)}}

    res = {}
    for name, M in (("primary", R), ("secondary_ew_slope", R2)):
        ok = (M > 0).astype(float)  # NaN > 0 is False, so NaN counts as wrong
        res[name] = {}
        for o in ("asc", "desc"):
            m = orb == o
            bs = boot(ok[m], cells[m], rng)
            a = ok[m].mean(0)
            acc, cis = dict(zip(COND, a.tolist())), {c: ci(bs[:, k]) for k, c in enumerate(COND)}
            lab = {c: label(acc[c], cis[c]) for c in COND}
            nr = (float(a[2] - a[3]), ci(bs[:, 2] - bs[:, 3]))
            s, sb = 2 * a - 1, 2 * bs - 1
            H = {"C_context": (1, 1, 1, 1), "S_side": (1, -1, 1, -1), "T_tilt": (1, 1, -1, -1), "X": (1, -1, -1, 1)}
            res[name][o] = dict(tiles=int(m.sum()), cells=len(set(cells[m])), accuracy=acc, ci=cis, label=lab,
                                median_r=dict(zip(COND, np.nanmedian(M[m], 0).tolist())),
                                contrasts={k: [float(s @ v) / 4, ci(sb @ np.array(v) / 4)] for k, v in H.items()},
                                pattern=pattern(acc, lab, nr, a[0] - a[1]),
                                prefers="west" if (a[0] > a[1]) == (o == "asc") else "east")

    p = res["primary"]
    both = {p[o]["pattern"] for o in ("asc", "desc")}
    is_coin = [k for k, v in draws.items() if v["label"] == "COIN"]
    if gates["D1"]["pass"] and gates["T0"]["pass"] and is_coin and not both & {"FIXED", "TILT", "CONTEXT"}:
        verdict = f"COIN in {is_coin}: relief is found but its sign is a random draw. No claim yet"
    elif not all(g["pass"] for g in gates.values()):
        verdict = "NO VERDICT: a gate failed"
    elif both == {"FIXED"} and p["asc"]["prefers"] == p["desc"]["prefers"]:
        verdict = "FIXED: the high-interest version goes on"
    elif "FIXED" in both:
        verdict = "FIXED in one direction or on different sides: no claim, a larger test is needed"
    elif both == {"TILT"}:
        verdict = "TILT: the medium-interest version goes on"
    elif both == {"CONTEXT"}:
        verdict = "CONTEXT: stop, the inversion story is over for TerraMind"
    else:
        verdict = "AMBIGUOUS: report C, S, T, X, no claim yet"

    # Secondary: the same place seen from both sides, unmodified images only.
    sg = np.where(R[:, 0] > 0, 1, -1)
    cross, same = [], []
    for q in np.unique(place):
        k = np.flatnonzero(place == q)
        for bag, want_same in ((cross, False), (same, True)):
            d = [sg[a] != sg[b] for x, a in enumerate(k) for b in k[x + 1:] if (orb[a] == orb[b]) == want_same]
            if d:
                bag.append(float(np.mean(d)))
    pairs = dict(cross_orbit=float(np.mean(cross)) if cross else None, places_cross=len(cross),
                 same_orbit=float(np.mean(same)) if same else None, places_same=len(same))

    out = dict(verdict=verdict, device=json.loads((work / "device_test.json").read_text()), gates=gates, results=res, draws=draws, pairs=pairs)
    (results / "verdict_S1.json").write_text(json.dumps(out, indent=1))
    with open(results / "tiles_S1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "cell", "orbit", "lat", "lon", "relief", "d1"] + [f"r_{c}" for c in COND] + [f"rs_{c}" for c in COND] + [f"tok_{c}" for c in COND])
        for n, i in enumerate(ids):
            q = rows[i]
            w.writerow([q[k] for k in ("sample_id", "cell", "orbit", "lat", "lon", "relief", "d1")] + R[n].tolist() + R2[n].tolist() + CT[n].tolist())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
