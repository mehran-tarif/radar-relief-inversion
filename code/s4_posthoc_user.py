"""After the fact, for illustration only, no model: what the inversion means to somebody who uses the heights. The 144 places of S2b3, stored answers.
python s4_posthoc_user.py ROOT -> results/posthoc/user_S4.json. It restates the inversion in a user's units; it is not a finding of its own.

Rivers, flow and low ground come from the true heights alone (GLO-30, 140 x 140 cells of 30 m, pits filled, eight directions, a line starts at 0.1 km2).
The answers have lost their plane; the plane of the TRUE heights is added back, which favours the model.
  on_ridge   share of the river cells whose height lies above the mean of the 500 m around them
  uphill     share of the river cells from which the river, followed for 500 m, arrives higher than it started
  lost       share of the ground less than 15 m above its river that the heights place more than 15 m above it
  wet_hills  share of the ground more than 50 m above its river that the heights place less than 15 m above it. ADDED AFTER the first run had shown that "lost"
             does not differ: upside down, low ground stays low against its river and it is the hills that sink below it. Not one of the three planned numbers."""
import heapq, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter
import s2a_common as g, s2b2, s3
from s1_analyze import boot, ci

root = Path(sys.argv[1]).resolve()
STEP = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def rivers(h):
    """Priority flood from the edge: every cell gets the neighbour it drains to. Returns target index, cell order from the outlets upward, area in cells."""
    n, m = h.shape
    f, to, seen, q, order = h.astype(float).copy(), np.full(n * m, -1), np.zeros((n, m), bool), [], []
    for i in range(n):
        for j in range(m):
            if i in (0, n - 1) or j in (0, m - 1):
                heapq.heappush(q, (f[i, j], i, j))
                seen[i, j] = True
    while q:
        v, i, j = heapq.heappop(q)
        order.append(i * m + j)
        for a, b in STEP:
            r, c = i + a, j + b
            if 0 <= r < n and 0 <= c < m and not seen[r, c]:
                seen[r, c] = True
                f[r, c] = max(f[r, c], v + 1e-4)
                to[r * m + c] = i * m + j
                heapq.heappush(q, (f[r, c], r, c))
    # steepest way down on the filled surface where there is one, else the way the flood came
    F_, best = np.pad(f, 1, constant_values=np.inf), np.zeros((n, m))
    for a, b in STEP:
        drop = (f - F_[1 + a:n + 1 + a, 1 + b:m + 1 + b]) / np.hypot(a, b)
        ok = drop > best
        i, j = np.nonzero(ok)
        to[i * m + j] = (i + a) * m + j + b
        best[ok] = drop[ok]
    order = np.argsort(f.ravel())
    area = np.ones(n * m)
    for k in order[::-1]:
        if to[k] >= 0:
            area[to[k]] += area[k]
    return to, order, area


def one(job):
    n, t, answers = job
    z = np.load(root / "data/S2b3_work/raw" / f"p{n:03d}.npz")
    meta, dem = json.loads(str(z["meta"])), z["dem"].astype(float)
    (x0, y0), epsg, w = meta["dem_origin"], meta["dem_epsg"], dem.shape[1]
    to, order, area = rivers(dem)
    line = area >= 0.1e6 / 900
    base = np.full(area.size, -1)  # the river cell every cell drains to
    for k in order:
        base[k] = k if line[k] else base[to[k]] if to[k] >= 0 else -1
    ii, jj = np.divmod(np.arange(area.size), w)
    X, Y, h = x0 + (jj + .5) * 30, y0 - (ii + .5) * 30, dem.ravel()
    ahead, dist = np.arange(area.size), np.zeros(area.size)  # 500 m down the river
    for _ in range(40):
        go = (dist < 500) & (to[ahead] >= 0)
        nxt = np.where(go, to[ahead], ahead)
        dist += np.where(go, 30 * np.hypot(ii[nxt] - ii[ahead], jj[nxt] - jj[ahead]), 0)
        ahead = nxt
    s, out = g.Scorer("all"), {}
    for (cell, name), p in answers.items():
        o, kind = cell.split()
        sc = t["scenes"][o]
        if kind == "equi7":
            e = s2b2.BOXES[t["region"]][5]
            cx, cy = s2b2.project(4326, e, t["lon"], t["lat"])
            left, top = np.round(cx / 10) * 10 - 1120, np.round(cy / 10) * 10 + 1120
        else:
            e, key = sc["epsg"], f"idea09|S2b2|shift|{t['lat']:.3f}|{t['lon']:.3f}|{sc['orbit']}"
            left, top = sc["origin"][0] + (53 + s2b2.number(key + "|x")) * 10, sc["origin"][1] - (53 + s2b2.number(key + "|y")) * 10
        x, y = (X, Y) if e == epsg else s2b2.project(epsg, e, X, Y)
        r, c = (top - y) / 20 - .5, (x - left) / 20 - .5
        inside = (r >= 0) & (r <= 111) & (c >= 0) & (c <= 111)
        T = g.pool(t["cell"][cell][1]).astype(float)
        P = (T.ravel() - s.flat(T) + s.flat(p)).reshape(112, 112)
        res = []
        for M in (P, T):
            at = lambda A: map_coordinates(A, [r, c], order=1, mode="nearest")
            v, around = at(M), at(uniform_filter(M, 25, mode="nearest"))
            a = line & inside
            b = a & inside[ahead] & (dist >= 500)
            d = inside & ~line & (base >= 0) & inside[np.maximum(base, 0)]
            e_ = d & (h - h[np.maximum(base, 0)] > 50)
            d &= h - h[np.maximum(base, 0)] < 15
            res.append([np.mean(v[a] > around[a]) if a.sum() >= 10 else np.nan, np.mean(v[ahead][b] > v[b]) if b.sum() >= 10 else np.nan, np.mean((v - v[np.maximum(base, 0)])[d] > 15) if d.sum() >= 10 else np.nan, np.mean((v - v[np.maximum(base, 0)])[e_] < 15) if e_.sum() >= 10 else np.nan])
        assert np.corrcoef(map_coordinates(T, [r[inside], c[inside]], order=1), h[inside])[0, 1] > 0.99  # the two grids lie on each other
        out[cell, name] = res
    return n, out


if __name__ == "__main__":
    T, ans = {t["n"]: t for t in s3.real_places(root)}, {}
    for f in (root / "data/S2b3_work/pred").glob("g????.npz"):
        z = np.load(f)
        p = z["pred"]
        for j, i in enumerate(z["ids"]):
            ans.setdefault(int(i), {}).update({(c, "TerraMind"): p[k, j] for k, c in enumerate(s2b2.CELLS)})
    for f in (root / "data/S3_work/repair").glob("g????.npz"):
        z = np.load(f)
        for c in z["cells"]:
            for j, i in enumerate(z["ids"]):
                ans[int(i)][str(c), "repaired"] = z[f"pred {c}"][j]
    with Pool(4) as pool:
        got = dict(pool.map(one, [(n, T[n], ans[n]) for n in sorted(ans)], chunksize=4))
    names, res = ("on_ridge", "uphill", "lost", "wet_hills"), {}
    for reg in s2b2.BOXES:
        ids = [n for n in got if T[n]["region"] == reg]
        for key in sorted({k for n in ids for k in got[n]}, key=lambda k: (k[0].split()[1] != "utm", k)):
            A = np.array([got[n][key] for n in ids])  # places x (answer, truth) x 4
            row = {}
            for k, nm in enumerate(names):
                ok = np.isfinite(A[:, 0, k])
                blocks = np.array([T[n]["block"] for n in ids])[ok]
                row[nm] = dict(mean=float(A[ok, 0, k].mean()), ci=ci(boot(A[ok, 0, k][:, None], blocks, np.random.default_rng(9))[:, 0]), true_heights=float(A[ok, 1, k].mean()), places=int(ok.sum()))
            res[f"{reg} {key[0]} {key[1]}"] = row
            print(f"{reg:10s}{key[0]:12s}{key[1]:10s}" + "  ".join(f"{nm} {100 * v['mean']:3.0f}% [{100 * v['ci'][0]:.0f}, {100 * v['ci'][1]:.0f}] true {100 * v['true_heights']:.0f}% n{v['places']}" for nm, v in row.items()))
    (root / "results/posthoc/user_S4.json").write_text(json.dumps(res, indent=1))
