"""S2a, Note 4: arms P and H. Real images, native 224 crop, no turning by other than exact flips, no interpolation.

python s2a_bands.py ROOT run --arms P [H] --device mps     resumable
python s2a_bands.py ROOT analyze --arms P [H]              writes results/verdict_S2a_bands.json

Each image (dB) is split into low = Gaussian of 3 pixels and high = the rest; low + high is the image.
P  low is turned into its negative around its mean, high stays: keys O+ N+ O- N-  (O original, N north-south mirror)
H  low of one mirror state with the high of another: O|R O|N N|E N|O   (first letter low, second letter high)
"""
import argparse, fcntl, json, sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import s2a_common as g
from s1_analyze import boot, ci, label
from s2a_data import WORK

SMOOTH, EDGE = 3.0, (g.FULL - g.SIZE) // 2
FLIP = {"O": lambda a: a, "E": lambda a: a[..., ::-1], "N": lambda a: a[..., ::-1, :], "R": lambda a: a[..., ::-1, ::-1]}
KEYS = {"P": ("O+", "N+", "O-", "N-"), "H": ("O|R", "O|N", "N|E", "N|O")}
# what is predicted if the coarse pattern decides the side, and if the fine band decides it
COARSE = {"P": dict(zip(KEYS["P"], ("right", "inverted", "inverted", "right"))), "H": dict(zip(KEYS["H"], ("right", "right", "inverted", "inverted")))}
FINE = {"H": dict(zip(KEYS["H"], ("right", "inverted", "inverted", "right")))}


def split(real):
    a = real.astype(np.float64)
    low = np.stack([gaussian_filter(b, SMOOTH, mode="nearest") for b in a])  # on the full tile, cut afterwards
    cut = (slice(None), slice(EDGE, EDGE + g.SIZE), slice(EDGE, EDGE + g.SIZE))
    return low[cut], (a - low)[cut]


def picture(real, key):
    low, high = split(real)
    if key[1] in "+-":
        if key[1] == "-":
            low = 2 * low.mean((1, 2), keepdims=True) - low
        return FLIP[key[0]](low + high)
    return FLIP[key[0]](low) + FLIP[key[2]](high)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("run", "analyze"))
    ap.add_argument("--arms", nargs="+", choices=("P", "H"), required=True)
    ap.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    work = root / WORK
    rows, z = json.loads((work / "tiles.json").read_text()), np.load(work / "tiles.npz")
    s1, dem = z["s1"], z["dem"]
    test = [n for n, r in enumerate(rows) if r["split"] == "test"]
    if a.what == "run":
        import torch
        from s2a_extra import run
        from s2a_run import Generator
        lock = open(root / "data/S1_work/run.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("STOP: another run of idea 09 is active")
        cut = s1[test[0]][:, EDGE:EDGE + g.SIZE, EDGE:EDGE + g.SIZE]
        assert np.allclose(picture(s1[test[0]], "O+"), cut, atol=1e-4) and np.allclose(sum(split(s1[test[0]])), cut, atol=1e-4)
        gen = Generator(root, torch.device(a.device))
        for arm in a.arms:
            run(arm, [(k, (lambda k: lambda s, h, r, n: picture(s, k))(k)) for k in KEYS[arm]], test, gen, work, s1, dem, rows)
        return print("DONE", flush=True)

    s, out = g.Scorer("all"), {}
    cells, orb = np.array([rows[n]["cell"] for n in test]), np.array([rows[n]["orbit"] for n in test])
    for arm in a.arms:
        got, keys, rng = {}, KEYS[arm], np.random.default_rng(9)
        for f in (work / f"pred_{arm}").glob("g????.npz"):
            q = np.load(f)
            assert tuple(str(k) for k in q["keys"]) == keys
            got.update({int(n): q["pred"][:, j] for j, n in enumerate(q["ids"])})
        if set(got) != set(test):
            sys.exit(f"REFUSED: arm {arm} has {len(got)} of {len(test)} tiles")
        cut = lambda n: g.pool(dem[n][EDGE:EDGE + g.SIZE, EDGE:EDGE + g.SIZE].astype(np.float64))
        R, N = np.zeros((len(test), 4)), np.zeros((len(test), 4))
        for i, n in enumerate(test):
            t, o = cut(n), cut(test[rng.choice(np.flatnonzero(cells != cells[i]))])
            for c, k in enumerate(keys):
                R[i, c], N[i, c] = s(got[n][c], FLIP[k[0]](t))[0], s(got[n][c], FLIP[k[0]](o))[0]
        res = {}
        for o in ("asc", "desc"):
            m = orb == o
            hit = (R[m] > 0).astype(float)
            bs = boot(hit, cells[m], np.random.default_rng(9))
            gap = np.median(np.abs(np.nan_to_num(R[m])), 0) - np.median(np.abs(np.nan_to_num(N[m])), 0)
            res[o] = {k: dict(share_right=float(hit[:, c].mean()), ci=ci(bs[:, c]), median_r=float(np.nanmedian(R[m][:, c])), gap=float(gap[c]),
                              label=label(hit[:, c].mean(), ci(bs[:, c])) if gap[c] >= 0.10 else "no relief found") for c, k in enumerate(keys)}
        fits = lambda table, only=keys: all(res[o][k]["label"] == table[k] for o in res for k in only)
        if arm == "P":
            name = ("FOLLOWS BRIGHTNESS" if fits(COARSE["P"]) else "NOT TESTABLE" if any(res[o][k]["label"] in ("unclear", "no relief found") for o in res for k in ("O-", "N-"))
                    else "OTHER")
        else:
            name = ("NOT TESTABLE" if not fits(COARSE["H"], ("O|R", "N|E")) else "COARSE DECIDES" if fits(COARSE["H"]) else "FINE DECIDES" if fits(FINE["H"]) else "NO READING")
        out[arm] = dict(result=name, **res)
    path = root / "results/verdict_S2a_bands.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **out}, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
