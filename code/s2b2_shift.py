"""S2b2, check before anything is downloaded: does the UTM version survive one bilinear interpolation? 40 tuning tiles of S2a, native 10 m pixels.
half = moved by 0.5 pixel both ways (the strongest smoothing); random = moved by a fixed fraction in [0, 1) per place, from sha256.
python s2b2_shift.py ROOT mps -> data/S2b2_work/shift.json. Limit written before: random must give >= 90% right, otherwise report before any download."""
import fcntl, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import map_coordinates
import s1_run
import s2a_common as g
from s2a_run import Generator, save

def fraction(name):
    h = hashlib.sha256(f"idea09|S2b2|shift|{name}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64, int.from_bytes(h[8:16], "big") / 2 ** 64

def moved(a, fy, fx):
    y, x = np.meshgrid(np.arange(g.SIZE) + 20.0 + fy, np.arange(g.SIZE) + 20.0 + fx, indexing="ij")
    return np.stack([map_coordinates(b.astype(np.float64), [y, x], order=1) for b in a])

if __name__ == "__main__":
    root = Path(sys.argv[1]); work = root / "data/S2b2_work"; work.mkdir(exist_ok=True)
    lock = open(root / "data/S1_work/run.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows, z = json.loads((root / "data/S2a_work/tiles.json").read_text()), np.load(root / "data/S2a_work/tiles.npz")
    tune = [n for n, r in enumerate(rows) if r["split"] == "tune"]; s1, dem = z["s1"], z["dem"]
    gen, s, out = Generator(root, torch.device(sys.argv[2])), g.Scorer("all"), {}
    from scipy.ndimage import gaussian_filter
    for name, f in (("half", lambda r: (0.5, 0.5)), ("random", lambda r: fraction(r["name"]))):
        R, fine = [], []
        for b in range(0, len(tune), 4):
            ids = tune[b:b + 4]; x = np.stack([moved(s1[n], *f(rows[n])) for n in ids])
            s1_run.seed(b // 4, 7); p = gen(x)
            for j, n in enumerate(ids):
                R.append(s(p[j], g.pool(moved(dem[n][None], *f(rows[n]))[0]))[0])
                a = s1[n][0, 20:244, 20:244].astype(float); hi = lambda v: (v - gaussian_filter(v, 3)).std(); fine.append(hi(x[j, 0]) / hi(a))
        R = np.array(R); out[name] = dict(images=len(R), right=float((np.nan_to_num(R) > 0).mean()), median_r=float(np.nanmedian(R)), lowest_r=float(np.nanmin(R)), fine_band_left=float(np.median(fine)))
    (work / "shift.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
