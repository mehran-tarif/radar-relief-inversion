"""POST HOC, no model: two questions about the independent scenes of S9, answered from the stored answers of TerraMind. No rule and no verdict is changed.
1. Is it enough to change the sign of the answer (after its plane is removed) instead of mirroring the image? The measure and its reading were fixed before the numbers were computed.
2. Do the counts hold when both grids are scored on almost the same ground, a disc of 1 km radius around the centre of each window?
python s9_posthoc_negation.py ROOT -> results/posthoc/negation_S9.json"""
import json, sys
from pathlib import Path

import numpy as np
import s2b2, s9_scenes as s9

RADIUS, PIXEL = 1000.0, 20.0  # metres; the scores use averages over 2 x 2 pixels of 10 m


def half(a):
    a = np.asarray(a, np.float64)
    return a.reshape(len(a), 112, 2, 112, 2).mean((2, 4)) if a.shape[-1] == 224 else a.reshape(len(a), 112, 112)


def plain(a, mask):
    """Without the plane that fits best inside the mask."""
    y, x = np.mgrid[:112, :112] - 55.5
    q = np.linalg.qr(np.c_[np.ones(mask.sum()), x[mask], y[mask]])[0]
    v = a[:, mask]
    v = v - v.mean(1, keepdims=True)
    return v - (v @ q) @ q.T


def score(p, h):
    return dict(r=s9.corr(p, h), size=p.std(1) / h.std(1), error=np.sqrt(((p - h) ** 2).mean(1)))


def short(s, w=slice(None)):
    return dict(right=int((s["r"][w] > 0).sum()), n=len(s["r"][w]), median_r=float(np.median(s["r"][w])), size=float(np.median(s["size"][w])), error_m=float(np.median(s["error"][w])))


def main(root):
    s9.use_new_regions()
    T = s9.tiles(root)
    order = {t["n"]: i for i, t in enumerate(T)}
    files = [np.load(f) for f in sorted((root / s9.WORK / "pred").glob("g????.npz"))]
    at = np.array([order[int(n)] for z in files for n in z["ids"]])
    assert sorted(at) == list(range(len(T)))
    P = {c: half(np.concatenate([z[f"pred {c}"] for z in files])[np.argsort(at)]) for c in s2b2.CELLS + ["mirrored"]}
    H = {c: half(np.stack([t["cell"][c][1] for t in T])) for c in s2b2.CELLS}
    of = lambda D, grid: np.stack([D[f"{t['up']} {grid}"][i] for i, t in enumerate(T)])
    maps = dict(utm=(of(P, "utm"), of(H, "utm"), 1), equi7=(of(P, "equi7"), of(H, "equi7"), 1), negated=(of(P, "equi7"), of(H, "equi7"), -1), mirror=(P["mirrored"], of(H, "equi7"), 1))
    y, x = np.mgrid[:112, :112] - 55.5
    region = np.array([t["region"] for t in T])
    draws = np.random.default_rng(9).integers(len(T), size=(10_000, len(T)))  # every place is another overpass
    assert len({s9.overpass(t["scenes"][t["up"]]["id"]) for t in T}) == len(T)
    out = dict(radius_m=RADIUS)
    for name, mask in (("window", np.ones((112, 112), bool)), ("disc", np.hypot(x, y) * PIXEL <= RADIUS)):
        S = {k: score(sign * plain(p, mask), plain(h, mask)) for k, (p, h, sign) in maps.items()}
        d = S["negated"]["error"] - S["mirror"]["error"]
        ci = np.quantile(np.median(d[draws], 1), (0.0125, 0.9875))
        out[name] = {k: short(s) for k, s in S.items()} | dict(negated_minus_mirror=dict(median_m=float(np.median(d)), ci=[float(v) for v in ci], mirror_better=int((d > 0).sum()), mirror_worse=int((d < 0).sum()), smallest=float(d.min()), largest=float(d.max())))
        if name == "window":
            out["regions"] = {r: {k: short(s, region == r) for k, s in S.items()} | dict(mirror_better=int((d[region == r] > 0).sum())) for r in dict.fromkeys(region.tolist())}
    v = json.loads((root / "results/verdict_S9.json").read_text())
    for k, q in (("equi7", "above"), ("mirror", "above, with the mirror"), ("utm", "utm")):
        assert abs(out["window"][k]["error_m"] - v["median_error_m"][q]) < 1e-6, k
    assert out["window"]["equi7"]["right"] == v["results"]["TerraMind"]["above"]["right"] and out["window"]["utm"]["right"] == v["results"]["TerraMind"]["utm"]["right"]
    (root / "results/posthoc/negation_S9.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "regions"}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
