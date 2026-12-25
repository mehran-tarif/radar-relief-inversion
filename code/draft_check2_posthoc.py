"""POST HOC: further counts for the paper. No rule and no verdict is changed.
python draft_check2_posthoc.py ROOT                       from stored answers and lists, no model -> results/posthoc/draft_check2.json
python draft_check2_posthoc.py ROOT tune --device mps     every trained network on the 448 tuning images, untouched -> results/posthoc/tuning_all_networks.json

sets     how many images of the second turned test and of the networks' test set TerraMind had read before.
every    the networks on all 936 test images, without the limit of 100 m of relief.
scenes   places with the right sign per Sentinel-1 scene on the Equi7 grid.
seeds    each network alone on the two map grids, for the networks whose result file does not have it.
land     where_light.py counts only the land that both passes can reach; here the same shares of all land up to 80 degrees.
tune     share right, gap and size on the tuning images. Only for the networks trained on images as they are (and for the later controls) this was a gate."""
import argparse, json
from pathlib import Path

import numpy as np
import s2b2, s3

ap = argparse.ArgumentParser()
ap.add_argument("root"), ap.add_argument("what", nargs="?", default="count"), ap.add_argument("--device", default="mps")
a = ap.parse_args()
root = Path(a.root).resolve()
L = lambda p: json.loads((root / p).read_text())
NETS = {"U-Net as": ("S3_work", "asis"), "U-Net as 4x": ("S5c_work", "asis"), "U-Net ew": ("S3_work", "ew"), "U-Net ns": ("S7n_work", "ns"), "U-Net half8": ("S8h_work", "half8"), "U-Net as direction": ("S7l_work", "light"),
        "U-Net all8": ("S3_work", "all8"), "U-Net all8 4x": ("S5_work", "all8"), "U-Net all8 direction": ("S3_work", "light"), "Copernicus-FM as": ("S3B_work", "asis"), "Copernicus-FM all8": ("S3B_work", "all8"),
        "Copernicus-FM all8 direction": ("S3B_work", "light"), "SSL4EO-S12 as": ("S5b_work", "asis"), "SSL4EO-S12 all8": ("S5b_work", "all8")}

if a.what == "count":
    out, Z = {}, {k: np.load(root / f"data/{d}/pred/{n}.npz") for k, (d, n) in NETS.items() if (root / f"data/{d}/pred/{n}.npz").exists()}
    s1, s2r, s2a, info = L("data/S1_work/tiles.json")["rows"], L("data/S2r_work/tiles.json"), L("data/S2a_work/tiles.json"), L("data/S3_work/tiles.json")["rows"]
    s2a = s2a["rows"] if isinstance(s2a, dict) else s2a
    first, turned = {q["name"] for q in s1 if q["split"] == "test"}, {k: {q["name"] for q in s2r["rows"] if q["set"] == k} for k in sorted({q["set"] for q in s2r["rows"]})}
    dates = {n for t in s2r["triples"] for n in (t["names"] if isinstance(t, dict) and "names" in t else [])}
    test = {r["name"] for r in info if r["part"] == "test" and r["relief"] >= 100}
    tests, tuning = first | {n for v in turned.values() for n in v} | dates, {q["name"] for q in s2a}  # the 40 tuning images of S2a, S2r and S4 are among the last
    out["sets"] = {f"second turned test, set {k}": dict(images=len(v), in_S1_test=len(v & first), in_S1_at_all=len(v & {q["name"] for q in s1})) for k, v in turned.items()}
    out["sets"]["test images of the networks"] = dict(images=len(test), read_in_S1=len(test & first), read_in_S1_or_turned=len(test & (first | {n for v in turned.values() for n in v})), read_in_any_test=len(test & tests), read_in_any_test_or_as_tuning_images=len(test & (tests | tuning)))
    out["sets"]["second turned test, sets F and D"] = dict(first_turned_run=len({q["name"] for q in s2a if q.get("split") != "tune"} & (turned["F"] | turned["D"])))
    groups = {r["group"] for r in info if r["part"] == "test" and r["relief"] >= 100}
    out["sets"]["test images of the networks"].update(groups=len(groups), cells=len({r["cell"] for r in info if r["part"] == "test" and r["relief"] >= 100}))
    rows, T = [info[i] for i in Z["U-Net as"]["ids"]], {t["n"]: t for t in s3.real_places(root)}
    orb, group, P = np.array([r["orbit"] for r in rows]), np.array([r["group"] for r in rows]), [T[int(n)] for n in Z["U-Net as"]["places"]]
    region, block = np.array([t["region"] for t in P]), np.array([t["block"] for t in P])
    out["every"] = {k: {o: {c: [v["share_right"], v["label"], v["median_r"], v["spread"]] for c, v in s3.table({k: z}, k, 3, orb == o, group, list(s3.CONDS)).items()} for o in s3.PASSES} for k, z in Z.items()}
    out["every"]["images"] = {o: int((orb == o).sum()) for o in s3.PASSES}
    from s2b2 import CELLS
    pred = {}
    for f in (root / "data/S2b3_work/pred").glob("g????.npz"):
        z = np.load(f)
        pred.update({int(n): z["pred"][:, j] for j, n in enumerate(z["ids"])})
    import s2a_common as g
    score, out["scenes"] = g.Scorer("all"), []
    for r in s2b2.BOXES:
        for o in s3.PASSES:
            c, w = f"{o} equi7", np.flatnonzero(region == r)
            unit = np.array([str(P[i]["scenes"][o]["id"]) for i in w])
            for u in sorted(set(unit)):
                q = w[unit == u]
                tm = sum(float(score.flat(pred[P[i]["n"]][CELLS.index(c)]) @ score.flat(g.pool(P[i]["cell"][c][1]))) > 0 for i in q)
                out["scenes"].append(dict(region=r, orbit=o, date=u.split("/")[-1].split("_")[4][:8], scene=u.split("/")[-1], places=len(q), right={"TerraMind": int(tm), **{k: int((np.nan_to_num(z[f"r_{c}"][q, 3]) > 0).sum()) for k, z in Z.items()}}))
    out["seeds"] = {k: [{r: {c: [v["share_right"], v["label"]] for c, v in s3.table({k: z}, k, s, region == r, block, CELLS).items()} for r in s2b2.BOXES} for s in range(3)] for k, z in Z.items()}
    m, lat = np.load(root / "data/where/maps.npz"), 89.875 - .25 * np.arange(720)
    I = m["index"]
    la = np.repeat(lat, 1440)[I]
    wt, out["land"] = np.cos(np.deg2rad(la)), {}
    old = L("results/where_light.json")
    for k in sorted({n.rsplit("|", 1)[0] for n in m.files if "|" in n}):
        A, D = m[f"{k}|asc"].astype(float), m[f"{k}|desc"].astype(float)
        sat, name = k.split("|")
        inside = {"UTM": np.abs(la) <= 60, "Equi7": np.ones(len(I), bool), "EPSG:3413 (north of 60)": la >= 60, "EPSG:3031 (south of 60)": la <= -60}.get(name)
        if inside is None:
            inside = np.isfinite(A) | np.isfinite(D)
        with np.errstate(invalid="ignore"):
            both, one = np.isfinite(A) & np.isfinite(D) & inside, (np.isfinite(A) ^ np.isfinite(D)) & inside
            up, up15 = (A < 0) | (D < 0), (A <= -15) | (D <= -15)
            mid = ((A <= -15) & (A >= -60)) | ((D <= -15) & (D >= -60))
        s = lambda v, of: float(wt[v & of].sum() / wt[of].sum())
        assert abs(s(up, both) - old[f"{sat} | {name}"]["land"]["a pass above"]) < 1e-6, k
        out["land"][k] = dict(cells=int(inside.sum()), cells_both_passes=int(both.sum()), latitudes_both_passes=[float(la[both].min()), float(la[both].max())], share_of_the_land_both_passes=s(both, inside), share_one_pass_only=s(one, inside), of_all_land={"a pass above": s(up, inside), "by 15 or more": s(up15, inside), "by 15 to 60": s(mid, inside)}, of_land_with_both={"a pass above": s(up, both), "by 15 or more": s(up15, both), "by 15 to 60": s(mid, both)})
    (root / "results/posthoc/draft_check2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["sets"], indent=1))
    for k, v in out["every"].items():
        if k != "images":
            low, up = [v[o][c][0] for o in s3.PASSES for c in "OE"], [v[o][c][0] for o in s3.PASSES for c in "NR"]
            print(f"{k:30s} all test images: lower half {100 * min(low):.1f}-{100 * max(low):.1f}, upper half {100 * min(up):.1f}-{100 * max(up):.1f}")
    for v in out["scenes"]:
        print(v["region"], v["orbit"], v["date"], v["places"], v["right"])
    for k, v in out["land"].items():
        print(k, json.dumps({q: (round(w, 3) if not isinstance(w, dict) else {x: round(y, 3) for x, y in w.items()}) for q, w in v.items()}))
else:
    s3.quiet_gpu(a.device)
    lock, out, plain = s3.only_one(root), {}, (s3.network, s3.get, s3.load)
    for k, (d, n) in NETS.items():
        if not (root / f"data/{d}/net/{n}_2.pt").exists():
            continue
        if d == "S3B_work":
            import s3b
            s3.network, s3.get, s3.load = s3b.network, s3b.get, s3b.load
        elif d == "S5b_work":
            import s3b, s5
            s5.with_mae()
            s3b._SHARED.clear()  # the other encoder is still held
        else:
            s3.network, s3.get, s3.load = plain
        s3.WORK = f"data/{d}"
        D = s3.load(root)
        ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "tune"]
        group, psi = np.array([D["rows"][i]["group"] for i in ids]), [D["rows"][i]["psi"] for i in ids]
        X, t = np.stack([s3.middle(D["s1"][i]) for i in ids]), s3.heights(np.stack([s3.middle(D["dem"][i]) for i in ids]))
        x = s3.picture(D, X, psi, n == "light")
        p = np.mean([s3.answer(s3.get(root, n, s, False, a.device), x, a.device) for s in s3.SEEDS], 0)
        r, null = np.nan_to_num(s3.r_of(p, t)), np.nan_to_num(s3.r_of(p, t[s3.elsewhere(group, np.random.default_rng(9))]))
        out[k] = dict(tiles=len(ids), share_right=float((r > 0).mean()), gap=float(np.median(np.abs(r)) - np.median(np.abs(null))), size=float(np.median(s3.spread(p))))
        s3.free(a.device)
        print(k, {q: round(v, 3) for q, v in out[k].items()}, flush=True)
    for k, f in (("U-Net as", "S3_work"), ("Copernicus-FM as", "S3B_work"), ("SSL4EO-S12 as", "S5b_work"), ("U-Net as 4x", "S5c_work")):  # the four that were gates before
        old = L(f"data/{f}/gate_L.json")
        assert abs(old["share_right"] - out[k]["share_right"]) < 1e-9, (k, old["share_right"], out[k])
    (root / "results/posthoc/tuning_all_networks.json").write_text(json.dumps(out, indent=1))
