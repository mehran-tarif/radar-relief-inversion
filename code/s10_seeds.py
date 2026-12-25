"""S10, seven more seeds for the U-Net that is trained on images as they are plus the direction of the radar (light0 of S7), added later (ANALYSIS_PLAN.md).
The training is that of S7, only the seeds are 3 to 9: order of the images, crops and start weights. Every network is read alone.

python s10_seeds.py ROOT train --device cuda    seven networks, nothing is read from the test images
python s10_seeds.py ROOT open --device mps      gate L of every network, once; then the test images and the two grids -> results/verdict_S10.json
python s10_seeds.py ROOT test                   made-up labels, no image"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import s3  # with the word train, it leaves out the project modules that the training machine does not have

WORK, SEEDS, OLD = "data/S10_work", tuple(range(3, 10)), "data/S7l_work"
CRITICAL = (("YUKON", "asc equi7"), ("ICELAND", "asc equi7"), ("KAMCHATKA", "desc equi7"))  # light from the upper half
OUTSIDE = ("KAMCHATKA", "asc equi7")


def setup(root):
    s3.WORK, s3.REGIMES, s3.SEEDS, s3.ARMS = WORK, {"light": (0,)}, SEEDS, {"light": ("light", 0)}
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
    for seed in SEEDS:
        f = s3.file_of(root, "light", seed, False)
        if f.exists():
            continue
        t0 = time.time()
        net, log = s3.steps(D, "light", seed, device, total)
        if total != 4560:
            print(f"trial: {total} steps on {device}, loss {log[-1]:.3f}, channels {next(net.parameters()).shape[1]}, nothing saved", flush=True)
            break
        tmp = f.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
        f.with_suffix(".json").write_text(json.dumps(dict(run="light0", steps=total, loss=log, minutes=(time.time() - t0) / 60, device=device, sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())))
        tmp.rename(f)
        del net
        s3.free(device)
        print(f"{time.strftime('%H:%M')} {f.stem} saved, {(time.time() - t0) / 60:.1f} min, last loss {log[-1]:.3f}, GPU {s3.gpu_gb(device)} GB, peak RAM {s3.ram_gb()} GB", flush=True)
    print("DONE", flush=True)


def kind(lab, grid):
    """One network alone: lab[pass][O E N R], grid[(region, cell)]."""
    v = [lab[o][c] for o in s3.PASSES for c in s3.CONDS] + [w for k, w in grid.items() if k != OUTSIDE]
    return "inverts" if "inverted" in v else "right" if set(v) == {"right"} else "in between"


def decide(kinds):
    """kinds of the seven new networks."""
    n = kinds.count("inverts")
    return "NOT RELIABLE" if n else "RELIABLE" if kinds.count("right") == len(kinds) else "NO CLAIM"


def gate(D, net, device):
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "tune"]
    group = np.array([D["rows"][i]["group"] for i in ids])
    x, t = s3.picture(D, np.stack([s3.middle(D["s1"][i]) for i in ids]), [D["rows"][i]["psi"] for i in ids], True), s3.heights(np.stack([s3.middle(D["dem"][i]) for i in ids]))
    m = s3.answer(net, x, device)
    r, null = np.nan_to_num(s3.r_of(m, t)), np.nan_to_num(s3.r_of(m, t[s3.elsewhere(group, np.random.default_rng(9))]))
    share, gap, size = float((r > 0).mean()), float(np.median(np.abs(r)) - np.median(np.abs(null))), float(np.median(s3.spread(m)))
    return dict(share_right=share, gap=gap, spread=size, pass_=bool(share >= 0.80 and gap >= 0.10 and size >= s3.SURE))


def open_(root, device):
    """The answers of the new networks are computed as in s3.open_test, one by one; the three of S7 are read from their stored answers."""
    setup(root)
    s3.quiet_gpu(device)
    lock, D, out = s3.only_one(root), s3.load(root), dict(new={}, old={})
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "test"]
    rows = [D["rows"][i] for i in ids]
    group, orb, big = np.array([r["group"] for r in rows]), np.array([r["orbit"] for r in rows]), np.array([r["relief"] >= 100 for r in rows])
    X, psi, T = np.stack([s3.middle(D["s1"][i]) for i in ids]), np.array([r["psi"] for r in rows]), s3.heights(np.stack([s3.middle(D["dem"][i]) for i in ids]))
    P = s3.real_places(root)
    region, block, cells = np.array([t["region"] for t in P]), np.array([t["block"] for t in P]), s3.s2b2.CELLS
    (root / WORK / "pred").mkdir(exist_ok=True)
    for seed in SEEDS:
        f = root / WORK / f"pred/light_{seed}.npz"
        if not f.exists():
            net, rng = s3.get(root, "light", seed, False, device), np.random.default_rng(9)
            keep, other = {"gate": json.dumps(gate(D, net, device))}, s3.elsewhere(group, rng)
            for c, op in s3.CONDS.items():
                truth = np.ascontiguousarray(s3.turn(T, op))
                m, keep[f"r_{c}"] = s3.one_arm(D, [net], "light", s3.turn(X, op), s3.psi_after(psi, op), truth, other, device)
                keep[f"m_{c}"] = np.ascontiguousarray(s3.back(m, op)).astype(np.float16)
            far = np.array([rng.choice(np.flatnonzero((region == a) & (block != b))) for a, b in zip(region, block)])
            for c in cells:
                H = s3.heights(np.stack([t["cell"][c][1] for t in P]))
                m, keep[f"r_{c}"] = s3.one_arm(D, [net], "light", np.stack([t["cell"][c][0] for t in P]), [t["psi"][c] for t in P], H, far, device)
                keep[f"m_{c}"] = m.astype(np.float16)
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, ids=np.array(ids), places=np.array([t["n"] for t in P]), **keep)
            tmp.rename(f)
            del net
            s3.free(device)
    for seed in (0, 1, 2) + SEEDS:
        if seed in SEEDS:  # columns of one network: r, r of the mean (the same), r elsewhere, size, size of the mean (the same)
            z = np.load(root / WORK / f"pred/light_{seed}.npz")
            get, g = (lambda k: (z[f"r_{k}"][:, 0], z[f"r_{k}"][:, 2], z[f"r_{k}"][:, 3])), json.loads(str(z["gate"]))
        else:      # columns of three networks: r x 3, r of the mean, r of the mean elsewhere, size x 3, size of the mean; the comparison with another place exists for the mean only
            z = np.load(root / OLD / "pred/light.npz")
            get, g = (lambda k: (z[f"r_{k}"][:, seed], z[f"r_{k}"][:, 4], z[f"r_{k}"][:, 5 + seed])), None
        lab = {o: {c: label(*(v[big & (orb == o)] for v in get(c)), group[big & (orb == o)]) for c in s3.CONDS} for o in s3.PASSES}
        grid = {(r, c): label(*(v[region == r] for v in get(c)), block[region == r]) for r in s3.s2b2.BOXES for c in cells}
        res = dict(kind=kind({o: {c: v["label"] for c, v in d.items()} for o, d in lab.items()}, {k: v["label"] for k, v in grid.items()}), gate_L=g, mirrored=lab, real={r: {c: grid[r, c] for c in cells} for r in s3.s2b2.BOXES})
        if g and not g["pass_"]:
            res["kind"] = "gate failed"
        out["new" if seed in SEEDS else "old"][str(seed)] = res
        print(seed, res["kind"], "| N, R", [round(100 * lab[o][c]["share_right"], 1) for o in s3.PASSES for c in "NR"], "| three", [(round(100 * grid[k]["share_right"], 1), round(grid[k]["median_r"], 2), grid[k]["label"]) for k in CRITICAL], "| other eight at least", round(100 * min(v["share_right"] for k, v in grid.items() if k not in CRITICAL and k != OUTSIDE), 1), flush=True)
    kinds = [v["kind"] for v in out["new"].values() if v["kind"] != "gate failed"]
    out["verdict"] = decide(kinds) if len(kinds) >= 5 else "NOT TESTABLE"
    print(out["verdict"], {k: [v["kind"] for v in out[w].values()].count(k) for w in ("new",) for k in ("right", "inverts", "in between", "gate failed")}, "| with the three of S7:", [v["kind"] for v in out["old"].values()])
    (root / "results/verdict_S10.json").write_text(json.dumps(out, indent=1))


def label(r, null, size, unit):
    """The labels of s3.py for one network."""
    r0, n0 = np.nan_to_num(r), np.nan_to_num(null)
    up, u = r0 > 0, np.unique(unit)
    s, k = np.array([up[unit == v].sum() for v in u]), np.array([(unit == v).sum() for v in u])
    d = np.random.default_rng(9).integers(len(u), size=(10_000, len(u)))
    lo, hi = (float(v) for v in np.percentile(s[d].sum(1) / k[d].sum(1), [1.25, 98.75]))
    share, gap, sz = float(up.mean()), float(np.median(np.abs(r0)) - np.median(np.abs(n0))), float(np.median(size))
    name = "no relief found" if gap < 0.10 else "no side taken" if sz < s3.SURE else "right" if share >= 0.60 and lo > 0.50 else "inverted" if share <= 0.40 and hi < 0.50 else "unclear"
    return dict(share_right=share, ci=[lo, hi], median_r=float(np.median(r0)), gap=gap, spread=sz, label=name)


def test():
    ok, say = s3.reporter()
    cells = [(r, c) for r in ("YUKON", "ICELAND", "KAMCHATKA") for c in ("asc utm", "asc equi7", "desc utm", "desc equi7")]
    good, lab = {k: "right" for k in cells}, {o: dict.fromkeys("OENR", "right") for o in s3.PASSES}
    say("right everywhere", kind(lab, {**good, OUTSIDE: "unclear"}) == "right")
    say("one inverted combination", kind(lab, {**good, CRITICAL[2]: "inverted"}) == "inverts")
    say("one unclear combination", kind(lab, {**good, CRITICAL[2]: "unclear"}) == "in between")
    say("verdicts", [decide(v) for v in (["right"] * 7, ["right"] * 6 + ["inverts"], ["right"] * 6 + ["in between"])] == ["RELIABLE", "NOT RELIABLE", "NO CLAIM"])
    rng = np.random.default_rng(0)
    unit = np.repeat(np.arange(24), 2)
    say("labels", [label(q, rng.normal(0, .05, 48), np.full(48, z), unit)["label"] for q, z in ((np.full(48, .8), .9), (np.full(48, -.8), .9), (np.full(48, .8), .1), (rng.normal(0, .05, 48), .9))] == ["right", "inverted", "no side taken", "no relief found"])
    return s3.finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("train", "open", "test"))
    ap.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    ap.add_argument("--trial", type=int, help="a few steps, nothing saved")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    root = Path(a.root).resolve()
    if a.what == "test":
        sys.exit(test())
    train(root, a.device, a.trial or 4560) if a.what == "train" else open_(root, a.device)
