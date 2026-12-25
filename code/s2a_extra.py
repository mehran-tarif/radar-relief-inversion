"""S2a, Note 3: two replacements for arm C, which failed gate C0. The registered S2a scripts are not touched.

python s2a_extra.py ROOT gates   --device mps    tuning tiles: which of the two arms may be run
python s2a_extra.py ROOT all     --device mps    the arms that passed, resumable
python s2a_extra.py ROOT analyze --device mps    writes results/verdict_S2a_extra.json

N  real shading, neutral grain: the turned real image is smoothed until its own grain is gone, then the same isotropic speckle is put on at every angle.
M  made image as in arm C, but with the grain size of real images.
"""
import argparse, fcntl, json, sys, time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import s1_run
import s2a_common as g
from s2a_analyze import curve
from s2a_data import WORK
from s2a_run import BATCH, POWERS, Generator, save
from sar_sim import LOOKS, db, simulate

GRAIN, SMOOTH = 1.1, 3.0  # grain from real tuning tiles (correlation about 0.66 at 1 pixel); smoothing in output pixels
ANGLES = [f"{p:g}" for p in g.ANGLES_C]


def grain(seed):
    rng, s = np.random.default_rng(seed), np.zeros((g.SIZE, g.SIZE))
    for _ in range(2 * LOOKS):
        s += gaussian_filter(rng.standard_normal(s.shape), GRAIN, mode="wrap") ** 2
    return s / s.mean()


def neutral(real, theta, window, tile):
    v = g.view(real, theta, window)
    out = []
    for b in range(2):
        z = db(gaussian_filter(10 ** (v[b] / 10), SMOOTH, mode="nearest") * grain(1000 * tile + b))
        out.append(z - z.mean() + v[b].mean())
    return np.stack(out)


def made(dem, real, psi, power, tile):
    wide = np.pad(dem, g.PAD, mode="reflect")
    clean = simulate(g.warp(wide, -psi, n=len(wide), order=3, mode="reflect"), g.PX, "top")["geo_clean"]
    clean, o = np.maximum(g.warp(clean, psi, mode="reflect"), 1e-4) ** power, (g.FULL - g.SIZE) // 2
    out = []
    for b in range(2):
        z = db(clean * grain(1000 * tile + b))
        out.append(z - z.mean() + real[b, o:o + g.SIZE, o:o + g.SIZE].mean())
    return np.stack(out)


def run(name, conds, ids, gen, work, s1, dem, rows):
    out, t0, done = work / f"pred_{name}", time.time(), 0
    out.mkdir(exist_ok=True)
    groups = [ids[k:k + BATCH] for k in range(0, len(ids), BATCH)]
    for b, part in enumerate(groups):
        f = out / f"g{b:04d}.npz"
        if f.exists():
            continue
        pred = []
        for _, make in conds:
            x = np.stack([make(s1[n], dem[n].astype(np.float64), rows[n], n) for n in part])
            s1_run.seed(b, 7)
            pred.append(gen(x))
        save(f, ids=np.array(part), keys=np.array([k for k, _ in conds]), pred=np.stack(pred))
        done += 1
        print(f"{name} {b + 1}/{len(groups)}  {(time.time() - t0) / done:.1f} s per group", flush=True)


def table(name, want, work, dem, rows, window, theta):
    s, got = g.Scorer(window), {}
    for f in sorted((work / f"pred_{name}").glob("g????.npz")):
        z = np.load(f)
        keys = [str(k) for k in z["keys"]]
        got.update({int(n): z["pred"][:, j] for j, n in enumerate(z["ids"])})
    if set(got) != set(want):
        sys.exit(f"REFUSED: {name} has {len(got)} of {len(want)} tiles")
    cells, rng = np.array([rows[n]["cell"] for n in want]), np.random.default_rng(9)
    R, N = np.full((len(want), len(keys)), np.nan), np.full((len(want), len(keys)), np.nan)
    for q, n in enumerate(want):
        two = np.stack([dem[n], dem[want[rng.choice(np.flatnonzero(cells != cells[q]))]]]).astype(np.float64)
        for c, k in enumerate(keys):
            t = g.pool(g.view(two, theta(k, rows[n]), window, image=False))
            R[q, c], N[q, c] = s(got[n][c], t[0])[0], s(got[n][c], t[1])[0]
    return keys, R, N, cells, np.array([rows[n]["orbit"] for n in want])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("gates", "all", "analyze"))
    ap.add_argument("--device", required=True, choices=("mps", "cuda", "cpu"))
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    work = root / WORK
    rows, z = json.loads((work / "tiles.json").read_text()), np.load(work / "tiles.npz")
    s1, dem, w = z["s1"], z["dem"], json.loads((work / "gates_S2a.json").read_text())["window"]
    tune, test = ([n for n, r in enumerate(rows) if r["split"] == k] for k in ("tune", "test"))
    if a.what != "analyze":
        lock = open(root / "data/S1_work/run.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("STOP: another run of idea 09 is active")
        gen = Generator(root, torch.device(a.device))
    if a.what == "gates":
        run("N_gate", [("nat", lambda s, h, r, n: neutral(s, 0.0, w, n))], tune, gen, work, s1, dem, rows)
        run("M_gate", [(f"{e}|{p:g}", (lambda p, e: lambda s, h, r, n: made(h, s, p, e, n))(p, e)) for e in POWERS for p in (257.0, 103.0)], tune, gen, work, s1, dem, rows)
        _, R, *_ = table("N_gate", tune, work, dem, rows, w, lambda k, r: 0.0)
        keys, M, *_ = table("M_gate", tune, work, dem, rows, "native", lambda k, r: 0.0)
        acc = {str(e): float((M[:, [k.startswith(f"{e}|") for k in keys]] > 0).mean()) for e in POWERS}
        out = dict(N=float((R > 0).mean()), N_median_r=float(np.nanmedian(R)), M=acc, run_N=bool((R > 0).mean() >= 0.90), power=next((e for e in POWERS if acc[str(e)] >= 0.90), None))
        (work / "gates_S2a_extra.json").write_text(json.dumps(out, indent=1))
        return print(json.dumps(out, indent=1))
    cfg = json.loads((work / "gates_S2a_extra.json").read_text())
    if a.what == "all":
        if cfg["run_N"]:
            run("N", [(p, (lambda p: lambda s, h, r, n: neutral(s, float(p) - r["psi"], w, n))(p)) for p in ANGLES], test, gen, work, s1, dem, rows)
        if cfg["power"]:
            run("M", [(p, (lambda p: lambda s, h, r, n: made(h, s, float(p), cfg["power"], n))(p)) for p in ANGLES], test, gen, work, s1, dem, rows)
        return print("DONE", flush=True)
    out = dict(gates=cfg, curves={})
    if cfg["run_N"]:
        keys, R, N, cells, orb = table("N", test, work, dem, rows, w, lambda k, r: float(k) - r["psi"])
        for o in ("asc", "desc"):
            out["curves"][f"N {o}"] = curve(R[orb == o], N[orb == o], keys, cells[orb == o])
    if cfg["power"]:
        keys, R, N, cells, _ = table("M", test, work, dem, rows, "native", lambda k, r: 0.0)
        out["curves"]["M"] = curve(R, N, keys, cells)
    out["labels"] = {k: v["label"] for k, v in out["curves"].items()}
    out["reading"] = ("the direction of the shading is enough; grain and pixel grid are not needed" if cfg["run_N"] and out["labels"]["N asc"] == out["labels"]["N desc"] == "SOUTH"
                      else "no reading")
    (root / "results/verdict_S2a_extra.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "curves"}, indent=1))


if __name__ == "__main__":
    main()
