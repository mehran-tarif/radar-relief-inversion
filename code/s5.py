"""S5: the cue to the side of the light without heights in the pretraining (ANALYSIS_PLAN.md).

python s5.py ROOT unet_train --device cuda    part A on the ASUS: the all8 U-Net of stage A with 4 times the steps; needs only s3.py
python s5.py ROOT unet_open | unet_analyze    on the Mac -> results/verdict_S5_A.json
python s5.py ROOT mae_test | mae_time | mae_train | mae_open | mae_analyze   part B on the Mac -> results/verdict_S5_B.json
python s5.py ROOT test                        the rule on made-up answers"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

_given = sys.argv
if "unet_train" in _given:  # s3.py leaves out the project modules, which the ASUS does not have, only when it sees one of its own words
    sys.argv = [*_given, "train"]
import s3
sys.argv = _given

UNET, MAE, OLD, STEPS = "data/S5_work", "data/S5b_work", "data/S3_work", 4 * 4560
MEAN, STD = [-12.54847273, -20.19237134], [5.25697717, 5.91150917]


# ---- part A ----------------------------------------------------------------------------------------------------------

def links(root, work):
    (root / work / "net").mkdir(parents=True, exist_ok=True)
    for n in ("s1.npy", "dem.npy", "tiles.json"):
        if not (root / work / n).exists():
            (root / work / n).symlink_to(root / OLD / n)


def unet_train(root, device, total=STEPS):
    import torch
    s3.quiet_gpu(device)
    s3.WORK = UNET
    links(root, UNET)
    lock, D = s3.only_one(root, device), s3.load(root)
    if total == STEPS and s3.per_round(D) * 160 != STEPS:
        sys.exit("STOP: another number of tiles than in stage A")
    for seed in s3.SEEDS:
        f = s3.file_of(root, "all8", seed, False)
        if f.exists():
            continue
        t0 = time.time()
        net, log = s3.steps(D, "all8", seed, device, total)
        tmp = f.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
        f.with_suffix(".json").write_text(json.dumps(dict(steps=total, loss=log, minutes=(time.time() - t0) / 60, device=device, sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())))
        tmp.rename(f)
        del net
        s3.free(device)
        print(f"{time.strftime('%H:%M')} {f.stem} saved, {(time.time() - t0) / 60:.1f} min, last loss {log[-1]:.3f}, GPU {s3.gpu_gb(device)} GB, peak RAM {s3.ram_gb()} GB", flush=True)
    print("DONE", flush=True)


def unet_open(root):
    s3.WORK, s3.ARMS, s3.REGIMES = UNET, dict(all8=("all8", 0)), dict(all8=s3.REGIMES["all8"])
    gate = root / UNET / "gate_L.json"
    if not gate.exists():
        gate.write_text((root / OLD / "gate_L.json").read_text())  # the gate of stage A; part A has none of its own
    s3.open_test(root, "mps")


# ---- part B ----------------------------------------------------------------------------------------------------------

def with_mae():
    """The chain of stage B with another encoder: SSL4EO-S12 MAE ViT-B/16, Sentinel-1 only."""
    import timm, torch
    import s3b

    def encoder(as_published=False):
        net = timm.create_model("vit_base_patch16_224", pretrained=False, in_chans=2, num_classes=0, global_pool="token")
        state = torch.load(s3b.ROOT / "hf/ssl4eo_mae/B2_vitb16_mae_ep99_enc.pth", weights_only=True, map_location="cpu")
        state = state.get("model", state)
        said = net.load_state_dict(state, strict=False)
        if said.missing_keys or [k for k in said.unexpected_keys if not k.startswith(("decoder", "mask_token", "head", "fc_norm"))]:
            sys.exit(f"STOP: the weights do not fit: {said}")
        return net.eval()

    def features(net, x):
        x = torch.floor(((x + 2) / 4).clamp(0, 1) * 255) / 255  # x has mean 0 and spread 1; whole numbers from 0 to 255 as in the public data code
        x = net.patch_embed(x)
        x, out = torch.cat([net.cls_token.expand(len(x), -1, -1), x], 1) + net.pos_embed, []
        for i, block in enumerate(net.blocks):
            x = block(x)
            if i in s3b.BLOCKS:
                out.append(x[:, 1:].transpose(1, 2).reshape(len(x), 768, 14, 14).contiguous())
        return out
    s3b.encoder, s3b.features, s3b.MEAN, s3b.STD = encoder, features, MEAN, STD
    s3.WORK = MAE
    return s3b


def mae(root, what):
    s3b = with_mae()
    if what == "mae_test":
        return s3b.test()
    s3b.parts = lambda tuned: [("asis",), ("all8",)]
    s3.REGIMES = {k: s3.REGIMES[k] for k in ("asis", "all8")}
    s3.ARMS = {k: s3.ARMS[k] for k in ("asis", "all8")}
    if what == "mae_time":
        s3b.timing(root)
    elif what == "mae_train":
        s3b.train(root, False)
    else:
        s3b.folder(root)
        s3.open_test(root, "mps")
    return 0


# ---- the rule --------------------------------------------------------------------------------------------------------

def better(new, old, group):
    """Paired over tiles, mean over the four orientations. Rows: tiles, columns: O E N R of (r). Returns share and r: mean difference and lower bound."""
    out = {}
    for name, f in (("share", lambda a: (np.nan_to_num(a) > 0).astype(float)), ("r", np.nan_to_num)):
        d = (f(new) - f(old)).mean(1)
        out[name] = [float(d.mean()), s3.ci(s3.boot(d[:, None], group, np.random.default_rng(9))[:, 0])]
    return out


def decide(mirrored, real, gain, name):
    """mirrored[pass][O E N R] and real[region][cell] = dict(label, median_r); gain[pass] from better()."""
    if all(v["label"] == "right" and v["median_r"] >= 0.5 for o in s3.PASSES for v in mirrored[o].values()) and sum(v["label"] == "right" for r in real.values() for v in r.values()) >= 10:
        return "CUE IN THE IMAGE"
    if name == "THIS ENCODER":  # part B, Note 1.2: no comparison with stage A
        return "NOT SHOWN WITH THIS ENCODER"
    if any(min(gain[o][k][1][0] for o in s3.PASSES) <= 0 for k in ("share", "r")):
        return f"NOT SHOWN WITHOUT {name}"
    return "NO CLAIM"


def analyze(root, work, name, result):
    s3.WORK = work
    rows = json.loads((root / work / "tiles.json").read_text())["rows"]
    Z = {f.stem: np.load(f) for f in sorted((root / work / "pred").glob("*.npz"))}
    old, P = np.load(root / OLD / "pred/all8.npz"), {t["n"]: t for t in s3.real_places(root)}
    if not np.array_equal(Z["all8"]["ids"], old["ids"]):
        sys.exit("REFUSED: not the same tiles")
    rows, P = [rows[i] for i in old["ids"]], [P[int(n)] for n in Z["all8"]["places"]]
    orb, group, big = np.array([r["orbit"] for r in rows]), np.array([r["group"] for r in rows]), np.array([r["relief"] >= 100 for r in rows])
    region, block, keys = np.array([t["region"] for t in P]), np.array([t["block"] for t in P]), list(s3.CONDS)
    res = dict(mirrored={}, real={}, seeds={}, real_seeds={}, gain={})
    for a in Z:
        res["mirrored"][a] = {o: s3.table(Z, a, 3, big & (orb == o), group, keys) for o in s3.PASSES}
        res["real"][a] = {r: s3.table(Z, a, 3, region == r, block, s3.s2b2.CELLS) for r in s3.s2b2.BOXES}
        res["seeds"][a] = [{o: {k: [v["share_right"], v["label"]] for k, v in s3.table(Z, a, s, big & (orb == o), group, keys).items()} for o in s3.PASSES} for s in range(3)]
        res["real_seeds"][a] = [{r: {k: [v["share_right"], v["label"]] for k, v in s3.table(Z, a, s, region == r, block, s3.s2b2.CELLS).items()} for r in s3.s2b2.BOXES} for s in range(3)]
    for o in s3.PASSES:
        m = big & (orb == o)
        res["gain"][o] = better(*(np.stack([z[f"r_{k}"][m, 3] for k in keys], 1) for z in (Z["all8"], old)), group[m])
    res["verdict"] = decide(res["mirrored"]["all8"], res["real"]["all8"], res["gain"], name)
    if "asis" in Z:
        lab = {o: {k: v["label"] for k, v in res["mirrored"]["asis"][o].items()} for o in s3.PASSES}
        passed = json.loads((root / "data/S2b3_work/gates.json").read_text())
        res["asis"] = {"Q1": s3.decide_1(lab), "real grid": s3.s2b2.decide({r: dict(test=int((region == r).sum()), gates=passed[r]["pass_"], labels={k: v["label"] for k, v in res["real"]["asis"][r].items()}) for r in s3.s2b2.BOXES})}
        res["gate_L"] = {f.stem: json.loads(f.read_text()) for f in sorted((root / work).glob("gate_L*.json"))}
    (root / "results" / result).write_text(json.dumps(res, indent=1))
    print(res["verdict"], res.get("asis", ""), "\ngain over the all8 U-Net of stage A:", json.dumps(res["gain"]))
    for a in Z:
        for part in ("mirrored", "real"):
            for o, v in res[part][a].items():
                print(f"{a:6s}{o:10s}" + " | ".join(f"{k} {100 * c['share_right']:5.1f}% r{c['median_r']:+.2f} s{c['spread']:.2f} {c['label']}" for k, c in v.items()))
        print("       seeds", [[round(100 * q[0]) for o in s3.PASSES for q in s[o].values()] for s in res["seeds"][a]])


def test():
    ok, say = s3.reporter()
    C = lambda lab="right", r=.8: dict(label=lab, median_r=r)
    M = lambda **k: {o: {c: C(**k) for c in s3.CONDS} for o in s3.PASSES}
    R = lambda bad: {r: {c: C("unclear" if (n * 4 + m) < bad else "right") for m, c in enumerate(s3.s2b2.CELLS)} for n, r in enumerate(s3.s2b2.BOXES)}
    G = lambda s, r: {o: dict(share=[.1, [s, .2]], r=[.1, [r, .2]]) for o in s3.PASSES}
    one = M()
    one["asc"]["N"] = C(r=.45)
    for text, args, want in (("all as asked", (M(), R(2), G(.1, .1)), "CUE IN THE IMAGE"), ("three real cells fail, better", (M(), R(3), G(.1, .1)), "NO CLAIM"), ("one r below 0.5, better", (one, R(0), G(.1, .1)), "NO CLAIM"),
                             ("not right, share not better", (M(lab="unclear"), R(9), G(-.1, .1)), "NOT SHOWN WITHOUT PRETRAINING"), ("not right, r not better", (M(lab="unclear"), R(9), G(.1, -.1)), "NOT SHOWN WITHOUT PRETRAINING"), ("not right but better", (M(lab="unclear"), R(9), G(.1, .1)), "NO CLAIM")):
        say(text, decide(*args, "PRETRAINING") == want)
    say("part B has two outcomes", decide(M(), R(2), None, "THIS ENCODER") == "CUE IN THE IMAGE" and decide(M(), R(3), None, "THIS ENCODER") == "NOT SHOWN WITH THIS ENCODER")
    rng = np.random.default_rng(3)
    group, old = np.repeat(np.arange(60), 4), rng.normal(.1, .5, (240, 4))
    g = better(old + .3, old, group), better(old + rng.normal(0, .3, old.shape), old, group)
    say("the paired difference sees a gain and does not invent one", g[0]["r"][1][0] > .25 and g[1]["r"][1][0] < 0 < g[1]["r"][1][1], json.dumps(g))
    return s3.finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("test", "unet_train", "unet_open", "unet_analyze", "mae_test", "mae_time", "mae_train", "mae_open", "mae_analyze"))
    ap.add_argument("--device", default="cuda", choices=("cuda", "mps"))
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    root = Path(a.root).resolve()
    if a.what == "test":
        sys.exit(test())
    elif a.what == "unet_train":
        unet_train(root, a.device)
    elif a.what == "unet_open":
        unet_open(root)
    elif a.what.endswith("analyze"):
        analyze(root, *((UNET, "PRETRAINING", "verdict_S5_A.json") if a.what == "unet_analyze" else (MAE, "THIS ENCODER", "verdict_S5_B.json")))
    else:
        sys.exit(mae(root, a.what))
