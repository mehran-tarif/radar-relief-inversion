"""POST HOC, no model: further counts for the paper, all from stored answers and stored lists. No rule, no verdict is changed.
python draft_check_posthoc.py ROOT -> results/posthoc/draft_check.json

agree      S1: do the four answers of an image (four random seeds) agree in sign, for each orientation? Pairs of answers that both have |r| >= 0.3, as in s1_analyze.py.
size       S2b3 and repair: spread of the answer divided by the spread of the true relief, both without their plane (median over places), and the error in metres of an answer without any relief.
scenes     S2b3: number of different Sentinel-1 scenes per region and pass; shares with a bootstrap over whole scenes (97.5%).
elsewhere  networks with all mirrors and turns: median |r| with the true heights and with those of another place.
gain       relief with its sign, all mirrors and turns minus as they are, with the 97.5% interval, counted as in s3.py.
sets       season and relief of the test images; how many test images of the networks TerraMind had in S1."""
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import s1_run, s2a_common as g, s2b2, s3
from s1_analyze import detrend, pearson

root, out = Path(sys.argv[1]).resolve(), {}
L = lambda p: json.loads((root / p).read_text())
score = g.Scorer("all")


def over(units, ok, n=10000):
    """97.5% bootstrap interval of a share over whole units."""
    u, k = np.unique(units, return_inverse=True)
    s, c, pick = np.bincount(k, ok), np.bincount(k), np.random.default_rng(9).integers(len(u), size=(n, len(u)))
    return [float(q) for q in np.quantile(s[pick].sum(1) / c[pick].sum(1), (.0125, .9875))]


# ---- S1: the four answers of an image
_, rows, _, dem = s1_run.load(root)
r = {}
for f in sorted((root / "data/S1_work/pred_test").glob("b????.npz")):
    z = np.load(f)
    names = [str(v) for v in z["cond"]]
    assert names == list(s3.CONDS), names
    for j, i in enumerate(int(v) for v in z["ids"]):
        h = detrend(dem[i])
        r[i] = [[pearson(z["pred"][c, k, j].astype(np.float64), np.ascontiguousarray(s3.turn(h, op))) for k in range(z["pred"].shape[1])] for c, op in enumerate(s3.CONDS.values())]
R = np.nan_to_num(np.array([r[i] for i in sorted(r)]))
out["agree"] = {}
for c, k in enumerate(s3.CONDS):
    a, b = np.triu_indices(R.shape[2], 1)
    strong = np.minimum(np.abs(R[:, c, a]), np.abs(R[:, c, b])) >= .3
    same = R[:, c, a] * R[:, c, b] > 0
    out["agree"][k] = dict(images=len(R), median_abs_r_of_one_answer=float(np.median(np.abs(R[:, c]))), share_right_of_one_answer=float((R[:, c] > 0).mean()), pairs=int(strong.sum()), of=int(strong.size),
                           agree=float(same[strong].mean()), images_with_four_equal_signs=float(((R[:, c] > 0).all(1) | (R[:, c] < 0).all(1)).mean()))

# ---- S2b3: size, answer without relief, scenes
T, pred, fixed = {t["n"]: t for t in s3.real_places(root)}, {}, {}
for f in (root / "data/S2b3_work/pred").glob("g????.npz"):
    z = np.load(f)
    pred.update({int(n): z["pred"][:, j] for j, n in enumerate(z["ids"])})
for f in (root / "data/S3_work/repair").glob("g????.npz"):
    z = np.load(f)
    for c in (str(v) for v in z["cells"]):
        for j, n in enumerate(z["ids"]):
            fixed[int(n), c] = z[f"pred {c}"][j]
say = L("results/verdict_S2b3.json")["regions"]
nets = {f"{f.stem}{tag}": np.load(f) for tag, d in (("", "S3_work"), (" 160", "S5_work"), (" 160", "S5c_work"), (" SSL4EO", "S5b_work"), (" Copernicus", "S3B_work")) for f in (root / f"data/{d}/pred").glob("*.npz")}
out["size"], out["scenes"] = {}, {}
for region in s2b2.BOXES:
    P = [t for t in T.values() if t["region"] == region]
    ids = [t["n"] for t in P]
    for k, c in enumerate(s2b2.CELLS):
        true = [score.flat(g.pool(t["cell"][c][1])) for t in P]
        for tag, maps in (("", [pred[n][k] for n in ids]), (" repaired", [fixed[n, c] for n in ids] if (ids[0], c) in fixed else None)):
            if maps is None:
                continue
            a = [score.flat(m) for m in maps]
            out["size"][f"{region} {c}{tag}"] = dict(size=float(np.median([p.std() / t.std() for p, t in zip(a, true)])), error_m=float(np.median([np.sqrt(((p - t) ** 2).mean()) for p, t in zip(a, true)])),
                                                     error_of_a_flat_answer_m=float(np.median([t.std() for t in true])), right=int(sum((p @ t) > 0 for p, t in zip(a, true))))
        unit = [str(t["scenes"][c.split()[0]]["id"]) for t in P]
        per = {u: [int(sum(score.flat(pred[n][k]) @ t > 0 for n, t, w in zip(ids, true, unit) if w == u)), unit.count(u)] for u in sorted(set(unit))}
        e = dict(scenes=len(set(unit)), overpasses=len({u.split("/")[-1].split("_")[6] for u in unit}), right_of_places_per_scene=list(per.values()), blocks=len({t["block"] for t in P}), largest_scene=max(Counter(unit).values()),
                 TerraMind=over(unit, np.array([score.flat(pred[n][k]) @ t > 0 for n, t in zip(ids, true)], float)))
        for name, z in nets.items():
            at = {int(n): q for q, n in enumerate(z["places"])}
            ok = np.array([np.nan_to_num(z[f"r_{c}"][at[n], 3]) > 0 for n in ids], float)
            e[name] = dict(share=float(ok.mean()), scenes=over(unit, ok))
        out["scenes"][f"{region} {c}"] = e
        q = out["size"][f"{region} {c}"]
        assert q["right"] == round(say[region]["cells"][c]["share_right"] * len(P)) and abs(q["error_m"] - say[region]["cells"][c]["error_m"]) < .05, (region, c, q)

# ---- the networks: r with another place, gain
info = L("data/S3_work/tiles.json")["rows"]
Z = nets["all8"]
used = [info[i] for i in Z["ids"]]
orb, group, big = np.array([q["orbit"] for q in used]), np.array([q["group"] for q in used]), np.array([q["relief"] >= 100 for q in used])
region = np.array([T[int(n)]["region"] for n in Z["places"]])
out["elsewhere"], out["gain"] = {}, {}
for name in ("all8", "all8 160", "all8 Copernicus", "all8 SSL4EO"):
    z, e = nets[name], {}
    med = lambda k, w: [float(np.median(np.abs(np.nan_to_num(z[f"r_{k}"][w, q])))) for q in (3, 4)]
    for o in s3.PASSES:
        e.update({f"{o} {k}": med(k, big & (orb == o)) for k in s3.CONDS})
    for q in s2b2.BOXES:
        e.update({f"{q} {k}": med(k, region == q) for k in s2b2.CELLS})
    out["elsewhere"][name] = e
signed = lambda z, k: np.nan_to_num(z[f"r_{k}"][:, 3]) * z[f"r_{k}"][:, 8]  # +1 = the true relief, -1 = its mirror image
for name, a, b in (("U-Net", "asis", "all8"), ("U-Net 160", "asis 160", "all8 160"), ("Copernicus-FM", "asis Copernicus", "all8 Copernicus"), ("SSL4EO-S12", "asis SSL4EO", "all8 SSL4EO")):
    out["gain"][name] = {}
    for o in s3.PASSES:
        w = big & (orb == o)
        d = np.stack([signed(nets[b], k) - signed(nets[a], k) for k in "NR"], 1)[w]
        bs = s3.boot(d, group[w], np.random.default_rng(9))
        out["gain"][name][o] = {k: [float(d[:, q].mean()), [float(v) for v in s3.ci(bs[:, q])]] for q, k in enumerate("NR")}
for name, f in (("U-Net", "verdict_S3_A"), ("Copernicus-FM", "verdict_S3_B")):  # the two that were counted before
    old = L(f"results/{f}.json")["gain"]
    assert all(abs(out["gain"][name][o][k][0] - old[o][k][0]) < 1e-6 and abs(out["gain"][name][o][k][1][0] - old[o][k][1]) < 1e-6 for o in s3.PASSES for k in "NR"), name


# ---- what the test images are
def season(q):
    m = int(q["product"].split("_")[4][4:6]) % 12 // 3
    return ("winter", "spring", "summer", "autumn")[m if q["lat"] >= 0 else (m + 2) % 4]


t1, s2r = [q for q in rows if q["split"] == "test"], L("data/S2r_work/tiles.json")["rows"]
relief, had = {q["name"]: q["relief"] for q in info}, {q["name"] for q in t1}
out["sets"] = dict(S1_seasons=Counter(season(q) for q in t1), turned_seasons=Counter(season(q) for q in s2r if q["set"] in "FD"),
                   turned_images_below_100m={k: dict(below=sum(relief.get(q["name"], 1e9) < 100 for q in s2r if q["set"] == k), images=sum(q["set"] == k for q in s2r), unknown=sum(q["name"] not in relief for q in s2r if q["set"] == k)) for k in "FD"},
                   network_test_images=int(big.sum()), of_these_in_S1=sum(q["name"] in had for q, w in zip(used, big) if w))
(root / "results/posthoc/draft_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("agree", "gain", "sets")}))
for k, v in out["size"].items():
    print(k, {a: round(b, 2) for a, b in v.items()})
for k, v in out["scenes"].items():
    print(k, v["scenes"], "scenes, largest", v["largest_scene"], "|", v["blocks"], "blocks | TerraMind", np.round(v["TerraMind"], 3), "|", {n: (round(v[n]["share"], 3), np.round(v[n]["scenes"], 3).tolist()) for n in ("all8 SSL4EO", "all8 160", "all8 Copernicus", "asis")})
print({a: np.round(b, 2).tolist() for a, b in out["elsewhere"]["all8"].items()})
