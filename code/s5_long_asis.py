"""S5, control (Note 2 of ANALYSIS_PLAN.md): the asis U-Net of S3 with four times the training steps. Does a longer training alone remove the inversion?
Everything but the number of steps is that of s3.py: tiles, order, crops, loss, rate, start weights, gate L, labels and tables.

python s5_long_asis.py ROOT unet_train --device cuda    three seeds, nothing is read from the test images
python s5_long_asis.py ROOT open --device mps           gate L on the tuning images, once; then the test images and the two grids -> results/verdict_S5_control.json
python s5_long_asis.py ROOT test                        made-up labels, no image"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import s5  # with the word unet_train, s3.py leaves out the project modules that the training machine does not have
import s3

WORK = "data/S5c_work"


def setup():
    s3.WORK, s3.ARMS, s3.REGIMES = WORK, dict(asis=("asis", 0)), dict(asis=(0,))


def train(root, device, total=s5.STEPS):
    import torch
    s3.quiet_gpu(device)
    setup()
    s5.links(root, WORK)
    lock, D = s3.only_one(root, device), s3.load(root)
    if s3.per_round(D) * 160 != s5.STEPS:
        sys.exit("STOP: another number of tiles than in S3")
    for seed in s3.SEEDS:
        f = s3.file_of(root, "asis", seed, False)
        if f.exists():
            continue
        t0 = time.time()
        net, log = s3.steps(D, "asis", seed, device, total)
        if total != s5.STEPS:
            print(f"trial of {total} steps on {device}: loss {log[-1]:.3f}, {time.time() - t0:.0f} s, nothing saved")
            return
        tmp = f.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
        f.with_suffix(".json").write_text(json.dumps(dict(steps=total, loss=log, minutes=(time.time() - t0) / 60, device=device, sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())))
        tmp.rename(f)
        del net
        s3.free(device)
        print(f"{time.strftime('%H:%M')} {f.stem} saved, {(time.time() - t0) / 60:.1f} min, last loss {log[-1]:.3f}, GPU {s3.gpu_gb(device)} GB, peak RAM {s3.ram_gb()} GB", flush=True)
    print("DONE", flush=True)


def decide(labels, grid):
    """labels[pass][O E N R]; grid: the verdict of the table of S2b2."""
    q1 = s3.decide_1(labels)
    if q1 == "SAME INVERSION" and grid == "REAL INVERSION":
        return "INVERTS ALL THE SAME"
    return "LONGER TRAINING REMOVES IT" if q1 == "ONLY TERRAMIND SO FAR" else "NOT TESTABLE" if q1 == "NOT TESTABLE" else "NO CLAIM"


def open_(root, device):
    setup()
    s5.links(root, WORK)
    gate = root / WORK / "gate_L.json"
    if not gate.exists():
        gate.write_text(json.dumps(s3.gate_l(s3.load(root), [s3.get(root, "asis", s, False, device) for s in s3.SEEDS], device), indent=1))
    g = json.loads(gate.read_text())
    print("gate L", json.dumps(g), flush=True)
    if not g["pass_"]:
        sys.exit("NOT TESTABLE: gate L failed, no second try")
    s3.open_test(root, device)
    rows = json.loads((root / WORK / "tiles.json").read_text())["rows"]
    Z = {"asis": np.load(root / WORK / "pred/asis.npz")}
    P = {t["n"]: t for t in s3.real_places(root)}
    rows, P = [rows[i] for i in Z["asis"]["ids"]], [P[int(n)] for n in Z["asis"]["places"]]
    orb, group, big = np.array([r["orbit"] for r in rows]), np.array([r["group"] for r in rows]), np.array([r["relief"] >= 100 for r in rows])
    region, block = np.array([t["region"] for t in P]), np.array([t["block"] for t in P])
    m = {o: s3.table(Z, "asis", 3, big & (orb == o), group, list(s3.CONDS)) for o in s3.PASSES}
    real = {r: s3.table(Z, "asis", 3, region == r, block, s3.s2b2.CELLS) for r in s3.s2b2.BOXES}
    seeds = [{o: {k: [v["share_right"], v["label"]] for k, v in s3.table(Z, "asis", s, big & (orb == o), group, list(s3.CONDS)).items()} for o in s3.PASSES} for s in range(3)]
    passed = json.loads((root / "data/S2b3_work/gates.json").read_text())
    grid = s3.s2b2.decide({r: dict(test=int((region == r).sum()), gates=passed[r]["pass_"], labels={k: v["label"] for k, v in real[r].items()}) for r in s3.s2b2.BOXES})
    labels = {o: {k: v["label"] for k, v in m[o].items()} for o in s3.PASSES}
    res = dict(verdict=decide(labels, grid), Q1=s3.decide_1(labels), grid=grid, gate_L=g, mirrored=dict(asis=m), real=dict(asis=real), seeds=dict(asis=seeds))
    (root / "results/verdict_S5_control.json").write_text(json.dumps(res, indent=1))
    print(res["verdict"], "|", res["Q1"], "|", grid)
    for part in (m, real):
        for o, v in part.items():
            print(f"{o:10s}" + " | ".join(f"{k} {100 * c['share_right']:5.1f}% r{c['median_r']:+.2f} s{c['spread']:.2f} {c['label']}" for k, c in v.items()))


def test():
    ok, say = s3.reporter()
    L = lambda below, above: {o: dict(O=below, E=below, N=above, R=above) for o in s3.PASSES}
    for text, args, want in (("inverts on both", (L("right", "inverted"), "REAL INVERSION"), "INVERTS ALL THE SAME"), ("mirrored inverted, grid open", (L("right", "inverted"), "NO CLAIM"), "NO CLAIM"),
                             ("right in all orientations", (L("right", "right"), "NOT SEEN"), "LONGER TRAINING REMOVES IT"), ("unclear above", (L("right", "unclear"), "NO CLAIM"), "NO CLAIM"),
                             ("cannot read untouched images", (L("unclear", "inverted"), "NOT TESTABLE"), "NOT TESTABLE")):
        say(text, decide(*args) == want)
    say("four times the steps of S3", s5.STEPS == 4 * 4560)
    return s3.finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("unet_train", "open", "test"))
    ap.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    ap.add_argument("--trial", type=int, help="a few steps, nothing saved")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    root = Path(a.root).resolve()
    if a.what == "test":
        sys.exit(test())
    train(root, a.device, a.trial or s5.STEPS) if a.what == "unet_train" else open_(root, a.device)
