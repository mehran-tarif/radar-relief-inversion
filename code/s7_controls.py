"""S7, two training controls that were added later (ANALYSIS_PLAN.md). The U-Net of S3, 40 epochs, three seeds; only what is done to the training images differs.
ns:     every training image, with its heights, is mirrored north-south: the light always comes from the upper half.
light0: the images as they are, plus the direction of the radar as an input (sine and cosine of psi), no mirrors and no turns.
Tiles, order, crops, loss, rate, start weights, labels and tables are those of s3.py.

python s7_controls.py ROOT train --device cuda   six networks, nothing is read from the test images
python s7_controls.py ROOT open --device mps     gate L of each, once; then the test images and the two grids -> results/verdict_S7.json
python s7_controls.py ROOT test                  made-up labels, no image"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import s3  # with the word train, it leaves out the project modules that the training machine does not have

# folder, name of the regime in s3.py (the word light gives four input channels), orientation of the training images
RUNS = dict(ns=("data/S7n_work", "ns", 6), light0=("data/S7l_work", "light", 0))
UPPER = {("YUKON", "asc equi7"), ("ICELAND", "asc equi7"), ("KAMCHATKA", "desc equi7")}  # light from the upper half; Kamchatka asc equi7 lies outside the range and is only reported
OUTSIDE = ("KAMCHATKA", "asc equi7")


def setup(run):
    work, regime, op = RUNS[run]
    s3.WORK, s3.REGIMES = work, {regime: (op,)}
    s3.ARMS = {regime: (regime, 0)} if run == "ns" else {"light": ("light", 0), "light_wrong": ("light", 180)}
    return work, regime, op


def links(root, work):
    (root / work / "net").mkdir(parents=True, exist_ok=True)
    for n in ("s1.npy", "dem.npy", "tiles.json"):
        if not (root / work / n).exists():
            (root / work / n).symlink_to(Path("../S3_work") / n)


def train(root, device, total=4560):
    import torch
    s3.quiet_gpu(device)
    for run in RUNS:
        work, regime, _ = setup(run)
        links(root, work)
        lock, D = s3.only_one(root, device) if device == "cuda" else None, s3.load(root)
        if s3.per_round(D) * s3.EPOCHS != 4560:
            sys.exit("STOP: another number of tiles than in S3")
        for seed in s3.SEEDS:
            f = s3.file_of(root, regime, seed, False)
            if f.exists():
                continue
            t0 = time.time()
            net, log = s3.steps(D, regime, seed, device, total)
            if total != 4560:
                print(f"trial {run}: {total} steps on {device}, loss {log[-1]:.3f}, channels {next(net.parameters()).shape[1]}, nothing saved", flush=True)
                break
            tmp = f.with_suffix(".tmp")
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
            f.with_suffix(".json").write_text(json.dumps(dict(run=run, steps=total, loss=log, minutes=(time.time() - t0) / 60, device=device, sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())))
            tmp.rename(f)
            del net
            s3.free(device)
            print(f"{time.strftime('%H:%M')} {run} {f.stem} saved, {(time.time() - t0) / 60:.1f} min, last loss {log[-1]:.3f}, GPU {s3.gpu_gb(device)} GB, peak RAM {s3.ram_gb()} GB", flush=True)
    print("DONE", flush=True)


def gate(D, nets, regime, op, device):
    """Gate L of s3.py in the orientation of the training images."""
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "tune"]
    group, psi = np.array([D["rows"][i]["group"] for i in ids]), [s3.psi_after(D["rows"][i]["psi"], op) for i in ids]
    x = s3.picture(D, np.ascontiguousarray(s3.turn(np.stack([s3.middle(D["s1"][i]) for i in ids]), op)), psi, regime == "light")
    t = s3.heights(np.ascontiguousarray(s3.turn(np.stack([s3.middle(D["dem"][i]) for i in ids]), op)))
    m = np.mean([s3.answer(n, x, device) for n in nets], 0)
    r, null = np.nan_to_num(s3.r_of(m, t)), np.nan_to_num(s3.r_of(m, t[s3.elsewhere(group, np.random.default_rng(9))]))
    share, gap, size = float((r > 0).mean()), float(np.median(np.abs(r)) - np.median(np.abs(null))), float(np.median(s3.spread(m)))
    return dict(tiles=len(ids), share_right=share, gap=gap, spread=size, pass_=bool(share >= 0.80 and gap >= 0.10 and size >= s3.SURE))


def decide_ns(lab, grid):
    """lab[pass][O E N R]; grid[(region, cell)]."""
    v = lambda cs: {lab[o][c] for o in s3.PASSES for c in cs}
    if v("NR") != {"right"}:
        return "NOT TESTABLE"
    if v("OE") == {"right"}:
        return "THE LIGHT IS NOT THE CAUSE"
    if v("OE") != {"inverted"}:
        return "NO CLAIM"
    want = {k: "right" if k in UPPER else "inverted" for k in grid if k != OUTSIDE}
    return "FAILS THE OTHER WAY ROUND" if all(grid[k] == w for k, w in want.items()) else "ONLY ON MIRRORED IMAGES"


def decide_light0(lab, grid):
    v = lambda cs: {lab[o][c] for o in s3.PASSES for c in cs}
    if v("OE") != {"right"}:
        return "NOT TESTABLE"
    if v("NR") == {"right"}:
        return "DIRECTION ALONE IS ENOUGH" if all(w == "right" for k, w in grid.items() if k != OUTSIDE) else "ONLY ON MIRRORED IMAGES"
    return "DIRECTION ALONE IS NOT ENOUGH" if v("NR") == {"inverted"} else "NO CLAIM"


def open_(root, device):
    out = {}
    for run in RUNS:
        work, regime, op = setup(run)
        links(root, work)
        f = root / work / "gate_L.json"
        if not f.exists():
            f.write_text(json.dumps(gate(s3.load(root), [s3.get(root, regime, s, False, device) for s in s3.SEEDS], regime, op, device), indent=1))
        g = json.loads(f.read_text())
        print(run, "gate L", json.dumps(g), flush=True)
        if not g["pass_"]:
            out[run] = dict(verdict="NOT TESTABLE", why="gate L", gate_L=g)
            continue
        s3.open_test(root, device)
        rows = json.loads((root / work / "tiles.json").read_text())["rows"]
        Z = {a: np.load(root / work / f"pred/{a}.npz") for a in s3.ARMS}
        first, P = Z[regime], {t["n"]: t for t in s3.real_places(root)}
        rows, P = [rows[i] for i in first["ids"]], [P[int(n)] for n in first["places"]]
        orb, group, big = np.array([r["orbit"] for r in rows]), np.array([r["group"] for r in rows]), np.array([r["relief"] >= 100 for r in rows])
        region, block = np.array([t["region"] for t in P]), np.array([t["block"] for t in P])
        m = {a: {o: s3.table(Z, a, 3, big & (orb == o), group, list(s3.CONDS)) for o in s3.PASSES} for a in Z}
        real = {a: {r: s3.table(Z, a, 3, region == r, block, s3.s2b2.CELLS) for r in s3.s2b2.BOXES} for a in Z}
        seeds = {a: [{o: {k: [v["share_right"], v["label"]] for k, v in s3.table(Z, a, s, big & (orb == o), group, list(s3.CONDS)).items()} for o in s3.PASSES} for s in range(3)] for a in Z}
        lab, grid = {o: {k: v["label"] for k, v in m[regime][o].items()} for o in s3.PASSES}, {(r, c): v["label"] for r, d in real[regime].items() for c, v in d.items()}
        out[run] = dict(verdict=(decide_ns if run == "ns" else decide_light0)(lab, grid), gate_L=g, mirrored=m, real=real, seeds=seeds)
        print(run, out[run]["verdict"])
        for a in Z:
            for part in (m[a], real[a]):
                for o, v in part.items():
                    print(f"{a:12s}{o:10s}" + " | ".join(f"{k} {100 * c['share_right']:5.1f}% r{c['median_r']:+.2f} s{c['spread']:.2f} {c['label']}" for k, c in v.items()))
    (root / "results/verdict_S7.json").write_text(json.dumps(out, indent=1))


def test():
    ok, say = s3.reporter()
    L = lambda below, above: {o: dict(O=below, E=below, N=above, R=above) for o in s3.PASSES}
    cells = [(r, c) for r in ("YUKON", "ICELAND", "KAMCHATKA") for c in ("asc utm", "asc equi7", "desc utm", "desc equi7")]
    flip = {k: "right" if k in UPPER else "inverted" for k in cells}
    for text, args, want in (("ns: the opposite error everywhere", (L("inverted", "right"), {**flip, OUTSIDE: "unclear"}), "FAILS THE OTHER WAY ROUND"), ("ns: one grid cell not", (L("inverted", "right"), {**flip, ("YUKON", "asc utm"): "unclear"}), "ONLY ON MIRRORED IMAGES"),
                             ("ns: right everywhere", (L("right", "right"), flip), "THE LIGHT IS NOT THE CAUSE"), ("ns: untouched unclear", (L("unclear", "right"), flip), "NO CLAIM"), ("ns: cannot read its own orientation", (L("inverted", "unclear"), flip), "NOT TESTABLE")):
        say(text, decide_ns(*args) == want)
    good = {k: "right" for k in cells}
    for text, args, want in (("light0: right everywhere", (L("right", "right"), {**good, OUTSIDE: "unclear"}), "DIRECTION ALONE IS ENOUGH"), ("light0: right on tiles only", (L("right", "right"), {**good, ("YUKON", "asc equi7"): "inverted"}), "ONLY ON MIRRORED IMAGES"),
                             ("light0: inverted above", (L("right", "inverted"), good), "DIRECTION ALONE IS NOT ENOUGH"), ("light0: unclear above", (L("right", "unclear"), good), "NO CLAIM"), ("light0: cannot read untouched images", (L("unclear", "right"), good), "NOT TESTABLE")):
        say(text, decide_light0(*args) == want)
    a = np.arange(9.).reshape(1, 3, 3)
    say("orientation 6 is the north-south mirror", np.array_equal(s3.turn(a, 6), a[:, ::-1]))
    say("the light moves to the upper half", all(np.cos(np.deg2rad(s3.psi_after(p, 6))) > 0 for p in (100, 105, 255, 260)))
    setup("light0")
    say("light0 trains on one orientation", s3.REGIMES == dict(light=(0,)) and s3.ARMS["light_wrong"] == ("light", 180))
    setup("ns")
    say("ns trains on one orientation", s3.REGIMES == dict(ns=(6,)))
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
