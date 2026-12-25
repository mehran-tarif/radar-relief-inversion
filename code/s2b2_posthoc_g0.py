"""POST HOC, no model. Why did gate G0 of S2b2 fail? Two questions:
1. How much does the direction fitted from brightness vary from place to place (12 tuning places, and all 60)?
2. Is the computed light direction right? Independent answer: the incidence-angle band of the same scenes grows away from the track,
   so its downhill direction points to the radar. No terrain enters."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import s2b2
g = s2b2.g
root = Path(sys.argv[1])
T = s2b2.tiles(root)
out = {}
for region in s2b2.BOXES:
    for c in s2b2.CELLS:
        d = {s: np.array([g.turn_between(g.fitted_azimuth(t["cell"][c][0][0], t["cell"][c][1]), t["psi"][c]) for t in T if t["region"] == region and t["split"] == s]) for s in ("tune", "test")}
        a = np.r_[d["tune"], d["test"]]
        rng = np.random.default_rng(1)
        med12 = np.median(rng.choice(a, (4000, 12)), 1)
        out[f"{region} {c}"] = dict(tune=float(np.median(d["tune"])), test=float(np.median(d["test"])), all60=float(np.median(a)), iqr=[float(q) for q in np.percentile(a, (25, 75))],
                                    share_of_12_place_medians_over_5=float((np.abs(med12) > 5).mean()))
        print(f"{region:10s}{c:11s} tune {out[f'{region} {c}']['tune']:+6.2f}  test {out[f'{region} {c}']['test']:+6.2f}  all {np.median(a):+6.2f}  IQR {np.percentile(a,25):+6.1f} {np.percentile(a,75):+6.1f}  P(|median of 12|>5) {(np.abs(med12)>5).mean():.2f}", flush=True)
earth = s2b2.Earth(sys.argv[2])

def track(job):
    t, o = job
    s = t["scenes"][o]
    e, q = s2b2.project(4326, s["epsg"], t["lon"], t["lat"])
    n, step = 21, 1000.0
    a = earth._pixels(earth.ee.Image(s["id"]).select("angle").toFloat().unmask(-9999, False), s["epsg"], (e - n * step / 2, q + n * step / 2), step, n, n)[0]
    y, x = np.mgrid[:n, :n]
    ok = a > 0
    b = np.linalg.lstsq(np.c_[np.ones(ok.sum()), x[ok], -y[ok]], a[ok], rcond=None)[0]
    to_radar = np.rad2deg(np.arctan2(-b[1], -b[2])) % 360
    return t["region"], o, g.turn_between(to_radar, t["psi"][f"{o} utm"])

with ThreadPoolExecutor(6) as pool:
    res = list(pool.map(track, [(t, o) for t in T for o in ("asc", "desc")]))
for region in s2b2.BOXES:
    for o in ("asc", "desc"):
        d = np.array([r[2] for r in res if r[:2] == (region, o)])
        out[f"{region} {o} angle band"] = dict(n=len(d), median=float(np.median(d)), low=float(d.min()), high=float(d.max()))
        print(f"{region:10s}{o:5s} angle band minus computed: median {np.median(d):+.2f}, range {d.min():+.2f} to {d.max():+.2f}, n {len(d)}")
p = root / "results/posthoc/g0_S2b2.json"
p.parent.mkdir(exist_ok=True)
p.write_text(json.dumps(out, indent=1))
