"""S2b3: the unchanged code of S2b2 behind the light gates G1 and G2. python s2b3.py ROOT gates --project ID | run | analyze"""
import argparse, json, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import s2b2

g, OLD, NEW = s2b2.g, "data/S2b2_work", "data/S2b3_work"


def folder(root):
    """raw and places.json are links to S2b2; gates, answers and results are new files."""
    new = root / NEW
    new.mkdir(exist_ok=True)
    for n in ("raw", "places.json"):
        if not (new / n).exists():
            (new / n).symlink_to(root / OLD / n)
    view = new / "view"  # analyze() writes results/verdict_S2b2.json under its root: give it a root of its own
    (view / "data").mkdir(parents=True, exist_ok=True)
    if not (view / NEW).exists():
        (view / NEW).symlink_to(new)
    s2b2.WORK = type(s2b2.WORK)(NEW)
    return new, view


def to_radar(earth, t, o):
    s, n, step = t["scenes"][o], 21, 1000.0
    e, q = s2b2.project(4326, s["epsg"], t["lon"], t["lat"])
    a = earth._pixels(earth.ee.Image(s["id"]).select("angle").toFloat().unmask(-9999, False), s["epsg"], (e - n * step / 2, q + n * step / 2), step, n, n)[0]
    y, x = np.mgrid[:n, :n]
    ok = a > 0
    b = np.linalg.lstsq(np.c_[np.ones(ok.sum()), x[ok], -y[ok]], a[ok], rcond=None)[0]
    return float(np.rad2deg(np.arctan2(-b[1], -b[2])) % 360)


def gates(root, new, project_id):
    T, old, earth, out = s2b2.tiles(root), json.loads((root / OLD / "gates.json").read_text()), s2b2.Earth(project_id), {}
    jobs = [(t, o) for t in T for o in ("asc", "desc")]
    with ThreadPoolExecutor(6) as pool:
        seen = dict(zip([(t["n"], o) for t, o in jobs], pool.map(lambda j: to_radar(earth, *j), jobs)))
    for r in s2b2.BOXES:
        P, G1, G2 = [t for t in T if t["region"] == r], {}, {}
        for o in ("asc", "desc"):
            G1[o] = float(np.median([g.turn_between(seen[t["n"], o], t["psi"][f"{o} utm"]) for t in P]))
            d = {k: np.array([g.turn_between(g.fitted_azimuth(t["cell"][f"{o} {k}"][0][0], t["cell"][f"{o} {k}"][1]), t["psi"][f"{o} {k}"]) for t in P]) for k in ("utm", "equi7")}
            G2[o] = float(np.median(g.turn_between(d["equi7"], d["utm"])))
        light = all(abs(v) <= 5 for v in (*G1.values(), *G2.values()))
        out[r] = dict(old[r], G1=G1, G2=G2, old_pass=old[r]["pass_"], pass_=light and all(v["D1_share"] >= 0.70 for v in old[r]["cells"].values()))
        print(r, "G1", G1, "G2", G2, "pass", out[r]["pass_"])
    (new / "gates.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("gates", "run", "analyze"))
    ap.add_argument("--project")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    new, view = folder(root)
    if a.what == "gates":
        gates(root, new, a.project)
    elif a.what == "run":
        s2b2.run(root, "mps")
    else:
        s2b2.analyze(view)
        shutil.copy(view / "results/verdict_S2b2.json", root / "results/verdict_S2b3.json")
