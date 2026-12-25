"""S8, two short tests that were added later (ANALYSIS_PLAN.md).
half8:   the U-Net of S3, 40 epochs, three seeds. Every training image is mirrored and turned as in all8, but only in the four of the eight ways that keep its light in the lower half.
return:  TerraMind. The Equi7 versions of the 144 places of S2b3 are brought back to the UTM grid of the scene with one more bilinear interpolation, as a user would do it.
Tiles, order, crops, loss, rate, start weights, labels and tables are those of s3.py; scenes, heights, grids and seeds of the model are those of s2b2.py.

python s8_controls.py ROOT train --device cuda    three networks, nothing is read from the test images
python s8_controls.py ROOT open --device mps      gate L once; then the test images and the two grids -> results/verdict_S8_half8.json
python s8_controls.py ROOT return --device mps    TerraMind on the returned images, resumable -> results/verdict_S8_return.json
python s8_controls.py ROOT test                   made-up labels and ground, no image, no model"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import s3  # with the word train, it leaves out the project modules that the training machine does not have

WORK, WORK_R = "data/S8h_work", "data/S8r_work"
CRITICAL = (("YUKON", "asc equi7"), ("ICELAND", "asc equi7"), ("KAMCHATKA", "desc equi7"))  # light from the upper half
WIDE = 340  # pixels of the Equi7 raster that is made before the way back: it covers the turned 224 x 224 square


def below(psi):
    """The four of the eight mirrors and turns that keep the light in the lower half of the image."""
    ops = [op for op in range(8) if np.cos(np.deg2rad(s3.psi_after(psi, op))) < 0]
    assert len(ops) == 4 and 0 in ops
    return ops


def batch(D, ids, regime, rng, size):
    """batch of s3.py with another list of turns; the three draws are the same, so the crops agree with those of all8."""
    room, x, h, psi = D["s1"].shape[-1] - size + 1, [], [], []
    for i in ids:
        a, b, k = rng.integers(room), rng.integers(room), rng.integers(8)
        op = below(D["rows"][i]["psi"])[k % 4]
        x.append(s3.turn(D["s1"][i, :, a:a + size, b:b + size], op))
        h.append(s3.turn(D["dem"][i, a:a + size, b:b + size], op))
        psi.append(s3.psi_after(D["rows"][i]["psi"], op))
    return s3.picture(D, np.stack(x), psi, False), np.ascontiguousarray(np.stack(h), dtype=np.float32)


def setup(root):
    s3.WORK, s3.REGIMES, s3.ARMS, s3.batch = WORK, {"half8": (0,)}, {"half8": ("half8", 0)}, batch
    (root / WORK / "net").mkdir(parents=True, exist_ok=True)
    for n in ("s1.npy", "dem.npy", "tiles.json"):
        if not (root / WORK / n).exists():
            (root / WORK / n).symlink_to(Path("../S3_work") / n)


def train(root, device, total=4560):
    import torch
    s3.quiet_gpu(device)
    setup(root)
    lock, D = s3.only_one(root, device) if device == "cuda" else None, s3.load(root)
    if s3.per_round(D) * s3.EPOCHS != 4560:
        sys.exit("STOP: another number of tiles than in S3")
    for seed in s3.SEEDS:
        f = s3.file_of(root, "half8", seed, False)
        if f.exists():
            continue
        t0 = time.time()
        net, log = s3.steps(D, "half8", seed, device, total)
        if total != 4560:
            print(f"trial: {total} steps on {device}, loss {log[-1]:.3f}, nothing saved", flush=True)
            break
        tmp = f.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
        f.with_suffix(".json").write_text(json.dumps(dict(run="half8", steps=total, loss=log, minutes=(time.time() - t0) / 60, device=device, sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())))
        tmp.rename(f)
        del net
        s3.free(device)
        print(f"{time.strftime('%H:%M')} {f.stem} saved, {(time.time() - t0) / 60:.1f} min, last loss {log[-1]:.3f}, GPU {s3.gpu_gb(device)} GB, peak RAM {s3.ram_gb()} GB", flush=True)
    print("DONE", flush=True)


def decide_half(lab, grid):
    """lab[pass][O E N R]; grid[(region, cell)]. The first rule that fits."""
    v = lambda cs: {lab[o][c] for o in s3.PASSES for c in cs}
    if v("OE") != {"right"}:
        return "NOT TESTABLE"
    if v("NR") == {"inverted"}:
        return "THE SIDE OF THE LIGHT DECIDES" if all(grid[k] == "inverted" for k in CRITICAL) else "ONLY ON MIRRORED IMAGES"
    return "VARIETY IS ENOUGH" if v("NR") == {"right"} else "NO CLAIM"


def decide_return(lab):
    """lab[(region, pass equi7)] of the six returned combinations."""
    three = [lab[k] == "right" for k in CRITICAL]
    if all(three):
        return "RETURN WORKS" if all(v == "right" for v in lab.values()) else "RETURN WORKS IN THE THREE COMBINATIONS ONLY"
    return "RETURN WORKS IN PART" if any(three) else "RETURN FAILS"


def open_(root, device):
    setup(root)
    f = root / WORK / "gate_L.json"
    if not f.exists():
        f.write_text(json.dumps(s3.gate_l(s3.load(root), [s3.get(root, "half8", s, False, device) for s in s3.SEEDS], device), indent=1))
    g = json.loads(f.read_text())
    print("gate L", json.dumps(g), flush=True)
    if not g["pass_"]:
        out = dict(verdict="NOT TESTABLE", why="gate L", gate_L=g)
    else:
        s3.open_test(root, device)
        rows, Z = json.loads((root / WORK / "tiles.json").read_text())["rows"], {"half8": np.load(root / WORK / "pred/half8.npz")}
        P = {t["n"]: t for t in s3.real_places(root)}
        rows, P = [rows[i] for i in Z["half8"]["ids"]], [P[int(n)] for n in Z["half8"]["places"]]
        orb, group, big = np.array([r["orbit"] for r in rows]), np.array([r["group"] for r in rows]), np.array([r["relief"] >= 100 for r in rows])
        region, block = np.array([t["region"] for t in P]), np.array([t["block"] for t in P])
        m = {o: s3.table(Z, "half8", 3, big & (orb == o), group, list(s3.CONDS)) for o in s3.PASSES}
        every = {o: s3.table(Z, "half8", 3, orb == o, group, list(s3.CONDS)) for o in s3.PASSES}
        real = {r: s3.table(Z, "half8", 3, region == r, block, s3.s2b2.CELLS) for r in s3.s2b2.BOXES}
        seeds = [{o: {k: [v["share_right"], v["label"]] for k, v in s3.table(Z, "half8", s, big & (orb == o), group, list(s3.CONDS)).items()} for o in s3.PASSES} for s in range(3)]
        real_seeds = [{r: {k: [v["share_right"], v["label"]] for k, v in s3.table(Z, "half8", s, region == r, block, s3.s2b2.CELLS).items()} for r in s3.s2b2.BOXES} for s in range(3)]
        verdict = decide_half({o: {k: v["label"] for k, v in m[o].items()} for o in s3.PASSES}, {(r, c): v["label"] for r, d in real.items() for c, v in d.items()})
        out = dict(verdict=verdict, gate_L=g, mirrored={"half8": m}, mirrored_all_test_tiles={"half8": every}, real={"half8": real}, seeds={"half8": seeds}, real_seeds={"half8": real_seeds})
        for part in (m, real):
            for o, v in part.items():
                print(f"{o:10s}" + " | ".join(f"{k} {100 * c['share_right']:5.1f}% r{c['median_r']:+.2f} s{c['spread']:.2f} {c['label']}" for k, c in v.items()))
    print("half8", out["verdict"])
    (root / "results/verdict_S8_half8.json").write_text(json.dumps(out, indent=1))


# ---- the way back to the north-up grid -------------------------------------------------------------------------------------------

def read_square(a, corner, step, x, y):
    """read_at of s2b2.py for any shape of x and y; outside of the array the result is nan."""
    from scipy.ndimage import map_coordinates
    r, c = (corner[1] - y) / step - 0.5, (x - corner[0]) / step - 0.5
    return np.stack([map_coordinates(b.astype(np.float64), [r, c], order=1, cval=np.nan) for b in a.reshape(-1, *a.shape[-2:])]).reshape(*a.shape[:-2], *x.shape)


def there_and_back(place, scene, radar):
    """Scene -> Equi7 raster, on the very pixels of the Equi7 version of S2b3 but wider -> the UTM pixels of the UTM version of S2b3. One bilinear interpolation each."""
    from s2b2 import BOXES, PX, RAW, SIZE, number, project
    utm, eq, (ox, oy) = scene["epsg"], BOXES[place["region"]][5], scene["origin"]
    x0, y0 = project(4326, eq, place["lon"], place["lat"])
    o = (np.arange(WIDE) - (WIDE - 1) / 2) * PX
    gx, gy = np.meshgrid(np.round(x0 / PX) * PX + o, np.round(y0 / PX) * PX - o)
    raster = read_square(radar, (ox, oy), PX, *project(eq, utm, gx, gy))
    key = f"idea09|S2b2|shift|{place['lat']:.3f}|{place['lon']:.3f}|{scene['orbit']}"
    i = (RAW - SIZE) // 2 + np.arange(SIZE)
    ux, uy = np.meshgrid(ox + (i + 0.5 + number(key + "|x")) * PX, oy - (i + 0.5 + number(key + "|y")) * PX)
    back = read_square(raster, (gx[0, 0] - PX / 2, gy[0, 0] + PX / 2), PX, *project(utm, eq, ux, uy))
    if not np.isfinite(back).all():
        raise ValueError(f"STOP: place {place.get('n')} is not covered")
    k = (WIDE - SIZE) // 2
    return back, raster[..., k:k + SIZE, k:k + SIZE]


def returned(root):
    """The 144 places with, for each pass, the returned image; checks that the raster in between is the Equi7 version that TerraMind saw."""
    T, out = s3.real_places(root), []
    for t in T:
        z = np.load(root / "data/S2b3_work/raw" / f"p{t['n']:03d}.npz")
        one = {}
        for o, s in t["scenes"].items():
            back, middle = there_and_back(t, s, z[o])
            assert np.abs(middle - t["cell"][f"{o} equi7"][0]).max() < 1e-6, "not the Equi7 version of S2b3"
            one[o] = back
        out.append(one)
    return T, out


def back_to_north(root, device, gen=None, seed=None):
    import fcntl, s2b2
    s3.quiet_gpu(device)
    if gen is None:
        import torch, s1_run
        from s2a_run import Generator
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            sys.exit("STOP: the silent CPU fallback must be off")
        lock = open(root / "data/S1_work/run.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gen, seed = Generator(root, torch.device(device)), s1_run.seed
    T, X = returned(root)
    out = root / WORK_R / "pred"
    out.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(T), s2b2.BATCH):
        f = out / f"g{b // s2b2.BATCH:04d}.npz"
        if f.exists():
            continue
        pred = []
        for o in s3.PASSES:
            x, one = np.stack([v[o] for v in X[b:b + s2b2.BATCH]]), []
            for k in range(s2b2.K):
                seed(b // s2b2.BATCH, k)
                one.append(gen(x).astype(np.float64))
            pred.append(np.mean(one, 0))
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array([t["n"] for t in T[b:b + s2b2.BATCH]]), pred=np.stack(pred).astype(np.float16))
        tmp.rename(f)
        print(f.stem, flush=True)
    result(root, T, X)


def result(root, T, X):
    import s2b2
    Z = [np.load(f) for f in sorted((root / WORK_R / "pred").glob("g????.npz"))]
    ids, P = np.concatenate([z["ids"] for z in Z]), np.concatenate([z["pred"] for z in Z], 1).astype(np.float64)
    assert list(ids) == [t["n"] for t in T]
    region, block, res = np.array([t["region"] for t in T]), np.array([t["block"] for t in T]), {}
    for j, o in enumerate(s3.PASSES):
        H = np.stack([t["cell"][f"{o} utm"][1] for t in T])
        for r in s2b2.BOXES:
            w = np.flatnonzero(region == r)
            res[f"{r} {o} equi7"] = score(P[j][w], H[w], block[w])
    same = {o: [float(np.corrcoef(x[o][0].ravel(), t["cell"][f"{o} utm"][0][0].ravel())[0, 1]) for t, x in zip(T, X)] for o in s3.PASSES}
    lab = {(k.split()[0], k.split(" ", 1)[1]): v["label"] for k, v in res.items()}
    out = dict(verdict=decide_return(lab), cells=res, likeness_to_the_utm_version={o: [float(np.min(v)), float(np.median(v))] for o, v in same.items()})
    (root / "results/verdict_S8_return.json").write_text(json.dumps(out, indent=1))
    for k, v in res.items():
        print(f"{k:22s} {100 * v['share_right']:5.1f}% r{v['median_r']:+.2f} size {v['size']:.2f} error {v['error_m']:.0f} m gap {v['gap']:.2f} {v['label']}")
    print("return", out["verdict"], out["likeness_to_the_utm_version"])


def score(p, h, block):
    """Labels as in S2b3: 2 x 2 averages, r without the plane, gap against the heights of a place in another block, intervals over blocks."""
    pp, hh = plain(p), plain(h)
    r = s3.r_of(pp, hh)
    rng = np.random.default_rng(9)
    far = np.array([rng.choice(np.flatnonzero(block != b)) for b in block])
    null, up = s3.r_of(pp, hh[far]), np.nan_to_num(r) > 0
    share, (lo, hi) = float(up.mean()), interval(up, block)
    gap = float(np.median(np.abs(np.nan_to_num(r))) - np.median(np.abs(np.nan_to_num(null))))
    label = "no relief found" if gap < 0.10 else "right" if share >= 0.60 and lo > 0.50 else "inverted" if share <= 0.40 and hi < 0.50 else "unclear"
    sp, sh = pp.std((-2, -1)), hh.std((-2, -1))
    return dict(places=len(r), share_right=share, ci=[lo, hi], median_r=float(np.median(np.nan_to_num(r))), gap=gap, size=float(np.median(sp / sh)), error_m=float(np.median(np.sqrt(((pp - hh) ** 2).mean((-2, -1))))), flat=int(np.isnan(r).sum()), label=label)


def plain(a):
    """Heights in metres without their plane; the true heights are averaged over 2 x 2 pixels, the answers of the model come averaged."""
    a = a.astype(np.float64)
    if a.shape[-1] == 224:
        a = a.reshape(len(a), 112, 2, 112, 2).mean((2, 4))
    y, x = np.mgrid[:a.shape[-2], :a.shape[-1]]
    q = np.linalg.qr(np.c_[np.ones(x.size), x.ravel() - x.mean(), y.ravel() - y.mean()])[0]
    v = a.reshape(len(a), -1)
    v = v - v.mean(1, keepdims=True)
    return (v - (v @ q) @ q.T).reshape(a.shape)


def interval(up, unit, n=10_000):
    rng, u = np.random.default_rng(9), np.unique(unit)
    s, k = np.array([up[unit == v].sum() for v in u]), np.array([(unit == v).sum() for v in u])
    d = rng.integers(len(u), size=(n, len(u)))
    return [float(v) for v in np.percentile(s[d].sum(1) / k[d].sum(1), [1.25, 98.75])]


def test():
    ok, say = s3.reporter()
    L = lambda b, a: {o: dict(O=b, E=b, N=a, R=a) for o in s3.PASSES}
    good, bad = {k: "right" for k in CRITICAL}, {k: "inverted" for k in CRITICAL}
    for args, want in (((L("right", "inverted"), bad), "THE SIDE OF THE LIGHT DECIDES"), ((L("right", "inverted"), {**bad, CRITICAL[0]: "unclear"}), "ONLY ON MIRRORED IMAGES"), ((L("right", "right"), good), "VARIETY IS ENOUGH"),
                       ((L("right", "unclear"), bad), "NO CLAIM"), ((L("unclear", "inverted"), bad), "NOT TESTABLE")):
        say("half8: " + want, decide_half(*args) == want)
    six = {(r, f"{o} equi7"): "right" for r in ("YUKON", "ICELAND", "KAMCHATKA") for o in s3.PASSES}
    for lab, want in ((six, "RETURN WORKS"), ({**six, ("YUKON", "desc equi7"): "unclear"}, "RETURN WORKS IN THE THREE COMBINATIONS ONLY"), ({**six, CRITICAL[0]: "inverted"}, "RETURN WORKS IN PART"), ({**six, **bad}, "RETURN FAILS")):
        say("return: " + want, decide_return(lab) == want)
    say("ascending keeps 0 1 4 7, descending 0 3 4 5", all(below(p) == [0, 1, 4, 7] for p in (252, 257, 262)) and all(below(p) == [0, 3, 4, 5] for p in (97, 103, 108)))
    rows = [dict(psi=257.0), dict(psi=103.0)]
    D = dict(s1=np.random.default_rng(0).normal(size=(2, 2, 40, 40)).astype(np.float32), dem=np.random.default_rng(1).normal(size=(2, 40, 40)).astype(np.float32), rows=rows, mean=[0, 0], std=[1, 1])
    x, h = batch(D, [0, 1], "half8", np.random.default_rng(3), 32)
    y, _ = s3.batch(D, [0, 1], "all8", np.random.default_rng(3), 32)
    say("the crops are those of all8", np.allclose(np.sort(x.reshape(2, -1)), np.sort(y.reshape(2, -1))), str(x.shape))
    return s3.finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("train", "open", "return", "test"))
    ap.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    ap.add_argument("--trial", type=int, help="a few steps, nothing saved")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    root = Path(a.root).resolve()
    if a.what == "test":
        sys.exit(test())
    train(root, a.device, a.trial or 4560) if a.what == "train" else open_(root, a.device) if a.what == "open" else back_to_north(root, a.device)
