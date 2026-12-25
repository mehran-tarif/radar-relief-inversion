"""POST HOC: the seven networks of S10 on the independent scenes of S9, and all ten networks scene by scene in Kamchatka, descending, on Equi7. No rule asked for this, no verdict is changed.
python s10_posthoc_s9.py ROOT --device mps -> results/posthoc/seeds_on_S9.json"""
import argparse, json
from pathlib import Path

import numpy as np
import s2b2, s3, s9_scenes as q, s10_seeds as t10

ap = argparse.ArgumentParser()
ap.add_argument("root"), ap.add_argument("--device", default="mps")
a = ap.parse_args()
root, out = Path(a.root).resolve(), dict(independent_scenes={}, kamchatka_by_scene={})
s3.quiet_gpu(a.device)
lock = s3.only_one(root)
P = [t for t in s3.real_places(root) if t["region"] == "KAMCHATKA"]
scene = np.array([t["scenes"]["desc"]["id"].split("/")[-1] for t in P])
q.use_new_regions()
T = q.tiles(root)
region, H = np.array([t["region"] for t in T]), {c: q.plain(np.stack([t["cell"][c][1] for t in T])) for c in s2b2.CELLS}
far = np.array([np.random.default_rng([9, i]).choice(np.flatnonzero(region != region[i])) for i in range(len(T))])
unit = {o: np.array([q.overpass(t["scenes"][o]["id"]) for t in T]) for o in ("asc", "desc")}
t10.setup(root)
D = s3.load(root)
for seed in t10.SEEDS:
    net, res = s3.get(root, "light", seed, False, a.device), {}
    S = {c: q.scores(q.plain(s3.answer(net, s3.picture(D, np.stack([t["cell"][c][0] for t in T]), np.array([t["psi"][c] for t in T]), True), a.device)), H[c], far, True) for c in s2b2.CELLS}
    for s in q.SETS:
        cell = [q.of_set(t, s) for t in T]
        w = [i for i, c in enumerate(cell) if c]
        r, null, size = (np.array([S[cell[i]][j][i] for i in w]) for j in range(3))
        v = q.label(r, null, size, np.array([unit[cell[i].split()[0]][i] for i in w]), True)
        v["regions"] = {k: [int((r[region[w] == k] > 0).sum()), int((region[w] == k).sum())] for k in q.REGIONS}
        res[s] = v
    out["independent_scenes"][seed] = res
    print(seed, {s: (round(100 * v["share_right"], 1), round(v["median_r"], 2), v["label"]) for s, v in res.items()}, "lowest regions, lit from the upper half:", sorted(res["above"]["regions"].items(), key=lambda x: x[1][0] / x[1][1])[:2], flush=True)
old, places = np.load(root / t10.OLD / "pred/light.npz"), np.array([t["n"] for t in P])
for seed in range(10):
    z = old if seed < 3 else np.load(root / t10.WORK / f"pred/light_{seed}.npz")
    at = {int(n): i for i, n in enumerate(z["places"])}
    r = np.nan_to_num(z["r_desc equi7"][[at[n] for n in places], seed if seed < 3 else 0])
    out["kamchatka_by_scene"][seed] = {u: [int((r[scene == u] > 0).sum()), int((scene == u).sum()), round(float(np.median(r[scene == u])), 2)] for u in sorted(set(scene))}
# does the distance to the light of the training explain the weak answers? mean of the three networks of S7 on S9
have, z = np.array([r["psi"] for r in D["rows"] if r["part"] == "train"]), np.load(root / q.WORK / "nets/U-Net_as_direction.npz")
R, up = {c: q.corr(q.plain(z[c].astype(np.float64).mean(0)), H[c]) for c in s2b2.CELLS}, [f"{t['up']} equi7" for t in T]
far_ = [(float(np.abs((have - t["psi"][c] + 180) % 360 - 180).min()), float(R[c][i]), t["region"]) for i, (t, c) in enumerate(zip(T, up))]
w = [x for x in far_ if x[0] >= 45]
out["light0_far_from_the_training_light"] = dict(largest=max(far_)[0], places=len(w), right=sum(x[1] > 0 for x in w), median_r=float(np.median([x[1] for x in w])), regions=sorted({x[2] for x in w}),
                                                 note="mean of the three networks of S7; places of S9 lit from the upper half whose light is 45 degrees or more away from every light of the training")
(root / "results/posthoc/seeds_on_S9.json").write_text(json.dumps(out, indent=1))
for k, v in out["kamchatka_by_scene"].items():
    print(k, list(v.values()))
