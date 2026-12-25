"""S4, gate before any download: does TerraMind still read the relief from 20 m images? (S4_harm_options.md, option 1)

python s4_gate20.py ROOT check      the arrays only, no model
python s4_gate20.py ROOT run        the 40 tuning tiles of S2a: 10 m as they are, 20 m enlarged to 10 m, the same mirrored north-south

20 m image: 2 x 2 mean of the power, back to dB, rounded to 0.1 dB as in the published files, enlarged to 10 m by one bilinear step.
Gate: at least 90% right on the 20 m images."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
import s2a_common as g


def coarse(x):
    """2 x 224 x 224 dB at 10 m -> 2 x 112 x 112 dB at 20 m."""
    return np.round(10 * np.log10(np.maximum(g.pool(10 ** (x.astype(np.float64) / 10)), 1e-6)), 1)


def enlarge(a):
    n = a.shape[-1]
    p = (np.arange(2 * n) + 0.5) / 2 - 0.5  # centres of the 10 m pixels, in 20 m pixels
    yx = np.meshgrid(p, p, indexing="ij")
    return np.stack([map_coordinates(b, yx, order=1, mode="nearest") for b in a])


def main(root, what):
    work = root / "data/S2a_work"
    rows, z = json.loads((work / "tiles.json").read_text()), np.load(work / "tiles.npz")
    ids = [i for i, r in enumerate(rows) if r["split"] == "tune"]
    x = np.stack([z["s1"][i][:, 20:244, 20:244] for i in ids]).astype(np.float64)
    h = np.stack([z["dem"][i][20:244, 20:244] for i in ids]).astype(np.float64)
    y = np.stack([enlarge(coarse(a)) for a in x])
    print(len(ids), "tuning tiles; mean and spread VV at 10 m", x[:, 0].mean().round(2), x[:, 0].std().round(2), "| 20 m enlarged", y[:, 0].mean().round(2), y[:, 0].std().round(2),
          "| correlation of the two pictures", np.median([np.corrcoef(a[0].ravel(), b[0].ravel())[0, 1] for a, b in zip(x, y)]).round(3))
    if what == "check":
        return
    import torch, s1_run, s3
    from s2a_run import Generator
    s3.quiet_gpu()
    lock = s3.only_one(root)
    gen, s, out = Generator(root, torch.device("mps")), g.Scorer("all"), {}
    for name, a, flip in (("10 m", x, False), ("20 m", y, False), ("20 m mirrored", y, True)):
        r = []
        for b in range(0, len(ids), 4):
            p, one = a[b:b + 4], []
            for k in range(4):
                s1_run.seed(700 + b // 4, k)
                one.append(gen(p[..., ::-1, :] if flip else p).astype(np.float64))
            for q, t in zip(np.mean(one, 0), h[b:b + 4]):
                r.append(s(q, g.pool(t[::-1] if flip else t)))
        r = np.array(r)
        out[name] = dict(tiles=len(r), share_right=float((np.nan_to_num(r[:, 0]) > 0).mean()), median_r=float(np.nanmedian(r[:, 0])), with_sign=float(np.nanmedian(r[:, 1])))
        print(name, out[name], flush=True)
    out["pass"] = out["20 m"]["share_right"] >= 0.90
    (root / "results/gate_S4_20m.json").write_text(json.dumps(out, indent=1))
    print("gate", "passes" if out["pass"] else "FAILS")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
