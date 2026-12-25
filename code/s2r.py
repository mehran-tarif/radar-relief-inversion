"""S2r, the repeat of S2a on other images (ANALYSIS_PLAN.md). Everything lives in data/S2r_work; no registered S1 or S2a file is touched.

python s2r.py ROOT data                    chooses the tiles, no model
python s2r.py ROOT selftest                the verdict rules on made-up answers
python s2r.py ROOT run --device mps        all arms, resumable; accuracies are never printed
python s2r.py ROOT analyze                 writes results/verdict_S2r.json, refuses incomplete data

Sets: F ground never used before, D another image from ground cells used in S1 or S2a, T three dates of one place from one orbit track.
"""
import argparse, fcntl, hashlib, json, os, sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import s2a_common as g
from s1_analyze import boot, ci, label
from s2a_bands import EDGE, FLIP

WORK, SMOOTH, CAP_T, FINER = "data/S2r_work", 3.0, 80, (1.0, 1.5, 2.0)
CUT = (slice(EDGE, EDGE + g.SIZE),) * 2
ANGLES = [f"{p:g}" for p in g.COARSE]
CLAIM = [k for k in ANGLES if 15 <= abs(g.delta_of(float(k))) <= 60]
CUBIC = [f"{g.at(s, q * 15.0):g}" for s in "EW" for q in (-1, 1)]
BANDS = ("O|R", "O|N", "N|E", "N|O", "-|O", "-|N", "O|-", "N|-")          # low | high, "-" = left out
DATES = ("O|-", "N|-", "O|O", "O|N", "N|N", "N|O")                        # mean of three dates | what is left of the first date
SIDE = dict(O="right", E="right", N="inverted", R="inverted")


# ---- tiles ----------------------------------------------------------------------------------------------------------

def track(product):
    """Relative orbit number from the product name."""
    return (int(product.split("_")[6]) - (73 if product[2] == "A" else 27)) % 175 + 1


def data(root):
    import pandas as pd
    from s1_data import cell_of, crop, digest, members, north_up, orbit, read_array
    from s2a_data import MAX_HEIGHT, MIN_RELIEF, disc_relief, zone_of
    src, work = root / "data/TerraMesh", root / WORK
    work.mkdir(exist_ok=True)
    if (work / "tiles.json").exists():
        sys.exit("the tiles are already chosen")
    s1 = json.loads((root / "data/S1_work/tiles.json").read_text())["rows"]
    s2 = json.loads((root / "data/S2a_work/tiles.json").read_text())
    old_cells, old_tiles = {r["cell"] for r in s1} | {r["cell"] for r in s2}, {r["name"] for r in s2}
    md = pd.read_parquet(src / "val_metadata.parquet")
    md = md[md["tar"].str.startswith("ssl4eos12")].copy()
    md["orbit"] = [orbit(p, lo) for p, lo in zip(md["S1_product_id"], md["center_lon"])]
    md = md[md["orbit"].notna() & (md["center_lat"].abs() <= 60)]
    md["cell"] = [cell_of(a, o) for a, o in zip(md["center_lat"], md["center_lon"])]
    md = md[[digest(c) % 5 != 0 for c in md["cell"]]].set_index("zarr")              # the test part of S1
    md["place"], md["track"] = md["sample_id"].str.split("_").str[0], [track(p) for p in md["S1_product_id"]]
    H, S = {}, {}
    for shard, part in md.groupby("tar"):
        for name, zf in members(src / "val/DEM", shard, set(part.index)):
            h, _ = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float64))
            if h.shape == (g.FULL, g.FULL) and np.isfinite(h).all() and (crop(h) == 0).mean() <= 0.20 and h.mean() <= MAX_HEIGHT and disc_relief(h) >= MIN_RELIEF:
                H[name] = h.astype(np.float32)
    md = md[md.index.isin(H)]
    bad = 0
    for shard, part in md.groupby("tar"):
        for name, zf in members(src / "val/S1GRD", shard, set(part.index)):
            s, _ = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float32))
            holes = ~np.isfinite(s)
            if s.shape != (2, g.FULL, g.FULL) or holes.mean() > 0.005:
                bad += 1
                continue
            for b in range(2):
                s[b][holes[b]] = np.median(s[b][~holes[b]])
            S[name] = s
    md = md[md.index.isin(S)]
    key = lambda n: hashlib.sha256(f"idea09|S2r|{n}".encode()).hexdigest()
    rows = []
    for o in ("asc", "desc"):
        part = md[md["orbit"] == o]
        pick = [("F", n) for n in part.index if part.cell[n] not in old_cells]
        rest = part[part["cell"].isin(old_cells) & ~part.index.isin(old_tiles)]
        pick += [("D", min(q.index, key=key)) for _, q in rest.groupby("cell")]
        for st, n in sorted(pick, key=lambda v: (v[0], key(v[1]))):
            r = md.loc[n]
            z = zone_of(r["crs"])
            rows.append(dict(name=n, set=st, cell=r["cell"], place=r["place"], orbit=o, lat=float(r["center_lat"]), lon=float(r["center_lon"]), zone=z,
                             psi=g.radar_azimuth(r["center_lat"], r["center_lon"], o, z), product=r["S1_product_id"]))
    triples = []
    for o in ("asc", "desc"):
        best = {}
        for (p, t), q in md[md["orbit"] == o].groupby(["place", "track"]):
            q = q[~q["S1_product_id"].str[:60].duplicated()].sort_values("S1_product_id", key=lambda v: v.str[17:32])
            if len(q) >= 3:
                c, k = q["cell"].iloc[0], key(f"{p}|{t}")
                if c not in best or k < best[c][0]:
                    best[c] = (k, dict(place=p, track=int(t), cell=c, orbit=o, names=list(q.index[:3])))
        triples += [v for _, v in sorted(best.values(), key=lambda v: v[0])[:CAP_T]]
    np.savez(work / "tiles.npz", s1=np.stack([S[r["name"]] for r in rows]), dem=np.stack([H[r["name"]] for r in rows]),
             t_s1=np.stack([[S[r["names"][0]], np.mean([S[n] for n in r["names"]], 0)] for r in triples]).astype(np.float32), t_dem=np.stack([H[r["names"][0]] for r in triples]))
    n = {f"{st} {o}": (len(q := [r for r in rows if r["set"] == st and r["orbit"] == o]), len({r["cell"] for r in q})) for st in "FD" for o in ("asc", "desc")}
    n.update({f"T {o}": (len(q := [r for r in triples if r["orbit"] == o]), len({r["cell"] for r in q}), sum(r["cell"] not in old_cells for r in q)) for o in ("asc", "desc")})
    (work / "tiles.json").write_text(json.dumps(dict(count=n, dropped_radar=bad, rows=rows, triples=triples), indent=1))
    print("tiles, cells (T: and cells on new ground):", n, "| dropped for holes in the radar image:", bad)


# ---- pictures -------------------------------------------------------------------------------------------------------

def bands(real, smooth=SMOOTH):
    a = real.astype(np.float64)
    low = np.stack([gaussian_filter(b, smooth, mode="nearest") for b in a])
    return low[(slice(None), *CUT)], (a - low)[(slice(None), *CUT)]


def join(low, high, key):
    a = FLIP[key[0]](low) if key[0] != "-" else np.broadcast_to(low.mean((1, 2), keepdims=True), low.shape)
    return a + FLIP[key[2]](high) if key[2] != "-" else a


def plan():
    """arm: (sets, conditions)"""
    flat = lambda s: s[(slice(None), *CUT)].astype(np.float64)
    turn = lambda p, order: (lambda s, h, r, n: g.view(s, p - r["psi"], "square", order))
    return dict(
        B=("FD", [(k, turn(float(k), 1)) for k in ANGLES]),
        I3=("FD", [(c, (lambda c: lambda s, h, r, n: g.view(FLIP[c](s), 0.0, "square"))(c)) for c in SIDE]),
        G=("FD", [(k, (lambda k: lambda s, h, r, n: join(*bands(s), k))(k)) for k in BANDS]),
        T=("T", [(k, (lambda k: lambda s, h, r, n: join(flat(s[1]), flat(s[0]) - flat(s[1]), k))(k)) for k in DATES]),
        I2=("F", [(k, turn(float(k), 3)) for k in CUBIC]),
        G2=("F", [(f"-|{c}|{w:g}", (lambda c, w: lambda s, h, r, n: join(*bands(s, w), f"-|{c}"))(c, w)) for w in FINER for c in "ON"]))


def load(root):
    work = root / WORK
    m, z = json.loads((work / "tiles.json").read_text()), np.load(work / "tiles.npz")
    return work, m["rows"], m["triples"], z["s1"], z["dem"], z["t_s1"], z["t_dem"]


def members_of(sets, rows, triples):
    return list(range(len(triples))) if sets == "T" else [n for n, r in enumerate(rows) if r["set"] in sets]


def run_all(root, device):
    import torch
    from s2a_extra import run
    from s2a_run import Generator
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        sys.exit("STOP: the silent CPU fallback must be off")
    lock = open(root / "data/S1_work/run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("STOP: another run of idea 09 is active")
    work, rows, triples, s1, dem, ts, td = load(root)
    a, one = s1[0].astype(np.float64)[(slice(None), *CUT)], ts[0].astype(np.float64)[(slice(None), slice(None), *CUT)]
    assert np.allclose(join(*bands(s1[0]), "O|O"), a) and np.allclose(join(one[1], one[0] - one[1], "O|O"), one[0]) and np.allclose(join(one[1], one[0] - one[1], "N|N"), one[0][:, ::-1])
    gen = Generator(root, torch.device(device))
    for arm, (sets, conds) in plan().items():
        x, h, r = (ts, td, triples) if sets == "T" else (s1, dem, rows)
        run(arm, conds, members_of(sets, rows, triples), gen, work, x, h, r)
    print("DONE", flush=True)


# ---- analysis -------------------------------------------------------------------------------------------------------

def cells_of(R, N, cells, keys):
    """The registered label of every column: relief must be there (gap >= 0.10), then the sign."""
    hit = (np.nan_to_num(R) > 0).astype(float)
    bs, out = boot(hit, cells, np.random.default_rng(9)), {}
    for c, k in enumerate(keys):
        gap = float(np.median(np.abs(np.nan_to_num(R[:, c]))) - np.median(np.abs(np.nan_to_num(N[:, c]))))
        a, q = float(hit[:, c].mean()), ci(bs[:, c])
        out[k] = dict(share_right=a, ci=q, median_r=float(np.nanmedian(R[:, c])), gap=gap, label=label(a, q) if gap >= 0.10 else "no relief found")
    return out


def light(k):
    return "right" if g.delta_of(float(k)) > 0 else "inverted"


def decide_light(B, I3):
    """B, I3: set -> orbit -> key -> cell."""
    if not all(I3["F"][o][c]["label"] == SIDE[c] for o in I3["F"] for c in SIDE) or min(I3["F"][o]["O"]["share_right"] for o in I3["F"]) < 0.90:
        return "NO VERDICT: control I3 failed"
    if not all(B["F"][o][k]["label"] == light(k) for o in B["F"] for k in CLAIM):
        return "NOT CONFIRMED"
    opposite = dict(right="inverted", inverted="right")
    if any(B["D"][o][k]["label"] == opposite[light(k)] for o in B["D"] for k in CLAIM):
        return "NO CLAIM: the two sets disagree"
    return "CONFIRMED: right with the light in the lower half, inverted in the upper half, 15 to 60 deg from the horizontal line"


def decide_bands(G, extra):
    want = {k: SIDE[k[2]] for k in BANDS[:6]}
    if not all(G[s][o][k]["label"] == want[k] for s in G for o in G[s] for k in want):
        return "NO READING"
    if not all(extra[s][o][k] >= 0.10 for s in extra for o in extra[s] for k in BANDS[:4]):
        return "NO READING"
    alone = all(G[s][o][k]["label"] == "no relief found" for s in G for o in G[s] for k in BANDS[6:])
    return "FINE BAND: the relief and its side are read from the fine band" + (", the coarse band alone gives no relief" if alone else "")


def decide_dates(T):
    lab = lambda k: {T[o][k]["label"] for o in T}
    if lab("O|O") != {"right"} or lab("N|N") != {"inverted"}:
        return "NOT TESTABLE"
    if lab("O|N") == {"right"} and lab("N|O") == {"inverted"}:
        return "TERRAIN: the side of the light comes from what stays the same between dates, not from the grain"
    if lab("O|N") == {"inverted"} and lab("N|O") == {"right"}:
        return "GRAIN: the side of the light comes from what changes between dates"
    return "NO READING"


def analyze(root):
    work, rows, triples, _, dem, _, t_dem = load(root)
    disc, full, res, extra = g.Scorer("square"), g.Scorer("all"), {}, {}
    for arm, (sets, conds) in plan().items():
        r, D, want, keys, got = triples if sets == "T" else rows, t_dem if sets == "T" else dem, members_of(sets, rows, triples), [k for k, _ in conds], {}
        for f in (work / f"pred_{arm}").glob("g????.npz"):
            z = np.load(f)
            assert [str(k) for k in z["keys"]] == keys, f
            pred = z["pred"]  # read once: every z["pred"] loads the whole file again
            got.update({int(n): pred[:, j] for j, n in enumerate(z["ids"])})
        if set(got) != set(want):
            sys.exit(f"REFUSED: arm {arm} has {len(got)} of {len(want)} tiles")
        cells, rng = np.array([r[n]["cell"] for n in want]), np.random.default_rng(9)
        R, N, L = (np.full((len(want), len(keys)), np.nan) for _ in range(3))
        for i, n in enumerate(want):
            two = np.stack([D[n], D[want[rng.choice(np.flatnonzero(cells != cells[i]))]]]).astype(np.float64)
            for c, k in enumerate(keys):
                if arm in ("B", "I2"):
                    t, s = g.pool(g.view(two, float(k) - r[n]["psi"], "square", image=False)), disc
                elif arm == "I3":
                    t, s = g.pool(g.view(FLIP[k](two), 0.0, "square", image=False)), disc
                else:  # bands: the terrain of the fine band; dates: the terrain of the mean
                    side = (k[2] if k[2] != "-" else k[0]) if arm != "T" else k[0]
                    t, s = g.pool(FLIP[side](two)[(slice(None), *CUT)]), full
                    if arm == "G" and "-" not in k:
                        L[i, c] = s(got[n][c], g.pool(FLIP[k[0]](two[0])[CUT]))[0]
                R[i, c], N[i, c] = s(got[n][c], t[0])[0], s(got[n][c], t[1])[0]
        orb, group = np.array([r[n]["orbit"] for n in want]), np.array([r[n].get("set", "T") for n in want])
        res[arm] = {st: {o: cells_of(R[m], N[m], cells[m], keys) for o in ("asc", "desc") if (m := (orb == o) & (group == st)).any()} for st in sets}
        if arm == "G":
            med = lambda a: np.median(np.abs(np.nan_to_num(a)), 0)
            extra = {st: {o: dict(zip(keys, (med(R[m]) - med(L[m])).tolist())) for o in ("asc", "desc") if (m := (orb == o) & (group == st)).any()} for st in sets}
    out = dict(light=decide_light(res["B"], res["I3"]), bands=decide_bands(res["G"], extra), dates=decide_dates(res["T"]["T"]),
               cubic_same_labels=bool(all(res["I2"]["F"][o][k]["label"] == res["B"]["F"][o][k]["label"] for o in res["I2"]["F"] for k in CUBIC)), fine_minus_coarse_abs_r=extra, arms=res)
    (root / "results/verdict_S2r.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("arms", "fine_minus_coarse_abs_r")}, indent=1))
    for arm in res:
        for st in res[arm]:
            for o in res[arm][st]:
                print(arm, st, o, " ".join(f"{k}:{v['share_right']:.2f}{'' if v['label'] in ('right', 'inverted') else '?'}" for k, v in res[arm][st][o].items()))


def selftest():
    rng = np.random.default_rng(1)
    cells = np.repeat(np.arange(16), 4)

    def made(labels, keys):  # answers with the wanted sign in 95% of the tiles; "no" = noise
        R = np.stack([rng.normal(0, 0.1, 64) if labels[k] == "no" else (1 if labels[k] == "right" else -1) * np.where(rng.random(64) < 0.95, 0.8, -0.8) for k in keys], 1)
        return cells_of(R, rng.normal(0, 0.1, R.shape), cells, keys)

    both = lambda f: {o: f() for o in ("asc", "desc")}
    say = lambda name, ok: (print("PASS" if ok else "FAIL", name), ok)[1]
    south, ok = {k: light(k) for k in ANGLES}, []
    i3 = {"F": both(lambda: made(SIDE, SIDE))}
    good = both(lambda: made(south, ANGLES))
    ok.append(say("light confirmed", decide_light({"F": good, "D": good}, i3).startswith("CONFIRMED")))
    ok.append(say("light vertical may fail", decide_light({"F": both(lambda: made({**south, "0": "no", "180": "no", "165": "no"}, ANGLES)), "D": good}, i3).startswith("CONFIRMED")))
    ok.append(say("light one angle wrong", decide_light({"F": both(lambda: made({**south, "45": "right"}, ANGLES)), "D": good}, i3) == "NOT CONFIRMED"))
    ok.append(say("sets disagree", decide_light({"F": good, "D": both(lambda: made({**south, "315": "right"}, ANGLES))}, i3).startswith("NO CLAIM")))
    ok.append(say("control", decide_light({"F": good, "D": good}, {"F": both(lambda: made({**SIDE, "R": "right"}, SIDE))}).startswith("NO VERDICT")))
    fine = {**{k: SIDE[k[2]] for k in BANDS[:6]}, "O|-": "no", "N|-": "no"}
    e = lambda v: {"F": both(lambda: {k: v for k in BANDS})}
    ok.append(say("fine band", decide_bands({"F": both(lambda: made(fine, BANDS))}, e(0.5)).endswith("no relief")))
    ok.append(say("fine band, coarse also works", decide_bands({"F": both(lambda: made({**fine, "O|-": "right"}, BANDS))}, e(0.5)).endswith("fine band")))
    ok.append(say("bands no reading", decide_bands({"F": both(lambda: made(fine, BANDS))}, e(0.0)) == "NO READING"))
    base = {"O|-": "right", "N|-": "inverted", "O|O": "right", "N|N": "inverted"}
    for name, a, b in (("TERRAIN", "right", "inverted"), ("GRAIN", "inverted", "right"), ("NO READING", "right", "right")):
        ok.append(say(f"dates {name}", decide_dates(both(lambda: made({**base, "O|N": a, "N|O": b}, DATES))).startswith(name)))
    ok.append(say("dates not testable", decide_dates(both(lambda: made({**base, "N|N": "no", "O|N": "right", "N|O": "inverted"}, DATES))) == "NOT TESTABLE"))
    im = rng.normal(size=(2, g.FULL, g.FULL))
    lo, hi = bands(im)
    ok.append(say("bands add up", np.allclose(join(lo, hi, "O|O"), im[(slice(None), *CUT)]) and np.allclose(join(lo, hi, "-|O") + join(lo, hi, "O|-") - lo.mean((1, 2), keepdims=True), im[(slice(None), *CUT)])))
    ok.append(say("16 angles in the claim", len(CLAIM) == 16 and {abs(g.delta_of(float(k))) for k in CLAIM} == {15, 30, 45, 60}))
    print("SELF-TEST PASSED" if all(ok) else "SELF-TEST FAILED")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("data", "selftest", "run", "analyze"))
    ap.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    sys.exit(dict(data=lambda: data(root), selftest=selftest, run=lambda: run_all(root, a.device), analyze=lambda: analyze(root))[a.what]())
