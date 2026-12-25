"""POST HOC, no model and no image: numbers asked for in a last check of the sentences of the paper (version 9), all from files of this repository. No rule and no verdict is changed.
python draft_check4_posthoc.py ROOT -> results/posthoc/draft_check4.json

scenes    the U-Net trained on images as they are plus the direction (S7, light0), with whole scenes as the unit of the bootstrap: the mean of three networks in the twelve combinations of the two grids,
          and each of the ten networks of S7 and S10 for Kamchatka, descending, on Equi7. Bootstrap as in draft_check_posthoc.py (97.5% intervals).
angles    turn between the light of each place of S9 lit from the upper half and the nearest light of the training images of S3, once with all mirrors and quarter turns of these images and once without."""
import csv, json, sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1]).resolve() / "results"
L = lambda p: json.loads((R / p).read_text())
out = {}


def over(right, of, n=10000):
    s, c = np.array(right, float), np.array(of, float)
    pick = np.random.default_rng(9).integers(len(s), size=(n, len(s)))
    return [float(q) for q in np.quantile(s[pick].sum(1) / c[pick].sum(1), (.0125, .9875))]


def label(share, ci):
    return "right" if share >= .6 and ci[0] > .5 else "inverted" if share <= .4 and ci[1] < .5 else "unclear"


scene = {(r["place"], r["pass and grid"]): r["scene"] for r in csv.DictReader(open(R / "per_place/terramind_two_grids.csv")) if r["version"] == "as it is"}
region = {r["place"]: r["region"] for r in csv.DictReader(open(R / "per_place/terramind_two_grids.csv"))}


def by_scene(network):
    d = {}
    for r in csv.DictReader(open(R / "per_place/networks.csv")):
        if r["network"] == network and r["kind"] == "place":
            c, p = r["orientation or pass and grid"], r["image or place"]
            d.setdefault(f"{region[p]} {c}", {}).setdefault(scene[p, c], []).append(float(r["r, mean of the maps"]) > 0)
    res = {}
    for k, v in d.items():
        names = sorted(v)
        right, of = [sum(v[s]) for s in names], [len(v[s]) for s in names]
        ci = over(right, of)
        res[k] = dict(share=sum(right) / sum(of), scenes=ci, right_of_places_per_scene=[list(x) for x in zip(right, of)], label=label(sum(right) / sum(of), ci))
    return res


# the same function gives the stored counts of draft_check3.json
old = L("posthoc/draft_check3.json")["scenes"]
for k in ("U-Net all8 4x", "SSL4EO-S12 all8", "U-Net all8 direction"):
    assert sum(v["label"] == "right" for v in by_scene(k).values()) == old[k]["right_with_scenes"], k
out["scenes"] = {"U-Net as direction, mean of three networks": by_scene("U-Net as direction")}
one = {}
for s, v in L("posthoc/seeds_on_S9.json")["kamchatka_by_scene"].items():
    right, of = [x[0] for x in v.values()], [x[1] for x in v.values()]
    ci = over(right, of)
    one[s] = dict(share=sum(right) / sum(of), scenes=ci, label=label(sum(right) / sum(of), ci))
out["scenes"]["each network, Kamchatka, descending, Equi7"] = one

have = np.array([r["psi"] for r in L("inputs/S3_work/tiles.json")["rows"] if r["part"] == "train"])
every = np.concatenate([(sign * have + turn) % 360 for sign in (1, -1) for turn in (0, 90, 180, 270)])
gap = lambda p, a: float(np.abs((a - p + 180) % 360 - 180).min())
psi = lambda o, d: 270 - d if o == "asc" else 90 + d  # the light comes from the left on ascending and from the right on descending passes
P = [(r["region"], psi(r["pass and grid"].split()[0], float(r["light below the line (deg)"]))) for r in csv.DictReader(open(R / "per_place_S9.csv")) if r["network"] == "TerraMind" and r["set"] == "above"]
near = [(a, gap(p, every)) for a, p in P]
out["angles"] = dict(places=len(P), with_all_turns=dict(within_half_a_degree=sum(g < .5 for _, g in near), within_5_degrees=sum(g <= 5 for _, g in near), next_larger=min(g for _, g in near if g >= .5), largest_within=max(g for _, g in near if g < .5), regions={a: sum(b == a and g < .5 for b, g in near) for a in sorted({a for a, g in near if g < .5})}),
                     untouched_images_only=dict(smallest=min(gap(p, have) for _, p in P)))
T = [r for r in csv.DictReader(open(R / "per_place/terramind_two_grids.csv")) if r["version"] == "as it is" and r["pass and grid"].endswith("equi7")]
out["angles"]["three regions of S2b3, with all turns, smallest"] = min(gap(psi(r["pass and grid"].split()[0], float(r["light below the line (deg)"])), every) for r in T)
(R / "posthoc/draft_check4.json").write_text(json.dumps(out, indent=1))
for k, v in out["scenes"]["U-Net as direction, mean of three networks"].items():
    print(k, v)
print(json.dumps(one, indent=0), json.dumps(out["angles"], indent=1))
