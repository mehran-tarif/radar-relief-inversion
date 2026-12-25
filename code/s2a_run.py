"""S2a step 2: generate heights at the registered light directions. Resumable, one file per group of 4 tiles.

python s2a_run.py ROOT gates --device mps    W and C0 on the tuning tiles, chooses the window and the shading exponent
python s2a_run.py ROOT smoke --device mps    one group of arm B: speed and memory
python s2a_run.py ROOT all   --device mps    A, B, I1, I2, T1, B2, C. Accuracies are never printed.
"""
import argparse, fcntl, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

import s1_run
import s2a_common as g
from s2a_data import WORK

BATCH, POWERS = 4, (1.0, 0.7, 1.4)
OTHER = {"square": "disc", "disc": "square"}


def plan(arm, cfg):
    """(number of tiles or None for all, list of (key, function(real, dem, row, number) -> what is given to the model))"""
    w = cfg.get("window")
    turned = lambda p, win, order=1: (lambda s, h, r, n: g.view(s, p - r["psi"], win, order))
    made = lambda p, e: (lambda s, h, r, n: g.radar_image(h, s, p, e, n))
    if arm == "W":
        return None, [(win, (lambda win: lambda s, h, r, n: g.view(s, 0.0, win))(win)) for win in ("square", "disc")]
    if arm == "C0":
        return None, [(f"{e}|{p:g}", made(p, e)) for e in POWERS for p in (257.0, 103.0)]
    if arm == "B":
        return 230, [(f"{p:g}", turned(p, w)) for p in g.ANGLES_B]
    if arm == "I1":
        return 230, [("back", lambda s, h, r, n: g.there_and_back(s, 22.5, w))]
    if arm == "I2":
        return 120, [(f"{p:g}", turned(p, w, 3)) for p in g.ANGLES_I2]
    if arm == "T1":
        return 60, [(f"{p:g}", (lambda p: lambda s, h, r, n: g.view(h[None], p - r["psi"], w, image=False))(p)) for p in g.ANGLES_T1]
    if arm == "B2":
        return 120, [(f"{p:g}", turned(p, OTHER[w])) for p in g.ANGLES_B2]
    if arm == "C":
        return 230, [(f"{p:g}", made(p, cfg["power"])) for p in g.ANGLES_C]
    raise ValueError(arm)


class Generator:
    def __init__(self, root, dev):
        self.dev, self.model = dev, s1_run.build(root).to(dev)
        self.tok = self.model.tokenizer[s1_run.DEM_KEY]
        self.mean, self.std = self.model.pretraining_mean[s1_run.DEM_KEY], self.model.pretraining_std[s1_run.DEM_KEY]

    def __call__(self, x, through_tokenizer=False):
        x = torch.from_numpy(np.ascontiguousarray(x)).float().to(self.dev)
        with torch.inference_mode():
            if through_tokenizer:
                t = self.tok.encode((x - self.mean) / self.std)[-1]
                y = self.tok.decode_tokens(t, image_size=(224, 224), timesteps=s1_run.STEPS, verbose=False) * self.std + self.mean
            else:
                y = self.model({"S1GRD": x})["DEM"]
        y = y[:, 0].float().cpu().numpy()
        if not np.isfinite(y).all():
            print("warning: non-finite values", flush=True)
        return np.stack([g.pool(s1_run.detrend(np.nan_to_num(q).astype(np.float64))) for q in y]).astype(np.float16)


def save(path, **kw):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **kw)
    tmp.rename(path)


def run_arm(arm, cfg, gen, work, rows, s1, dem, only=None):
    limit, conds = plan(arm, cfg)
    pool = [n for n, r in enumerate(rows) if r["split"] == ("tune" if arm in ("W", "C0") else "test")][:limit]
    groups = [pool[k:k + BATCH] for k in range(0, len(pool), BATCH)]
    out = work / f"pred_{arm}"
    out.mkdir(exist_ok=True)
    t0, done = time.time(), 0
    for b, ids in list(enumerate(groups))[:only]:
        f = out / f"g{b:04d}.npz"
        if f.exists():
            continue
        pred = []
        for _, make in conds:
            x = np.stack([make(s1[n], dem[n].astype(np.float64), rows[n], n) for n in ids])
            s1_run.seed(b, 7)  # the same at every angle and in every arm
            pred.append(gen(x, through_tokenizer=arm == "T1"))
        save(f, ids=np.array(ids), keys=np.array([k for k, _ in conds]), pred=np.stack(pred))
        done += 1
        print(f"{arm} {b + 1}/{len(groups)}  {(time.time() - t0) / done:.1f} s per group  {s1_run.memory(gen.dev)}", flush=True)


def run_a(gen, root, work):
    """Arm A: the S1 test tiles in the S1 batches with the seed of S1 sample 1."""
    _, rows, s1, _ = s1_run.load(root)
    idx = s1_run.order(rows, "test")
    out = work / "pred_A"
    out.mkdir(exist_ok=True)
    for b in range(0, (len(idx) + s1_run.BATCH - 1) // s1_run.BATCH):
        ids, f = idx[b * s1_run.BATCH:(b + 1) * s1_run.BATCH], out / f"g{b:04d}.npz"
        if f.exists():
            continue
        pred = []
        for turn in g.D4.values():
            s1_run.seed(b, 0)
            pred.append(gen(turn(s1[ids])))
        save(f, ids=np.array(ids), keys=np.array(list(g.D4)), pred=np.stack(pred))
        if b % 20 == 0:
            print(f"A {b + 1} groups", flush=True)


def gates(work, rows, dem):
    """W and C0, tuning tiles only. Accuracy = share with r > 0."""
    def acc(arm, window, wanted, psi_of):
        s, hit = g.Scorer(window), []
        for f in sorted((work / f"pred_{arm}").glob("g????.npz")):
            z = np.load(f)
            for c, k in enumerate(z["keys"]):
                if wanted(str(k)):
                    hit += [s(z["pred"][c, j], g.pool(g.view(dem[n][None], psi_of(k), window, image=False)[0]))[0] > 0 for j, n in enumerate(z["ids"])]
        return float(np.mean(hit)), len(hit)
    out = {"W": {w: acc("W", w, lambda k, w=w: k == w, lambda k: 0.0) for w in ("square", "disc")},
           "C0": {str(e): acc("C0", "native", lambda k, e=e: k.split("|")[0] == str(e), lambda k: 0.0) for e in POWERS}}
    out["window"] = next((w for w in ("square", "disc") if out["W"][w][0] >= 0.90), None)
    out["power"] = next((e for e in POWERS if out["C0"][str(e)][0] >= 0.90), None)
    (work / "gates_S2a.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("gates", "smoke", "all"))
    ap.add_argument("--device", required=True, choices=("mps", "cuda", "cpu"))
    a = ap.parse_args()
    root, dev = Path(a.root).expanduser(), torch.device(a.device)
    work = root / WORK
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        sys.exit("STOP: the silent CPU fallback must be off")
    if json.loads((root / "data/S1_work/device_test.json").read_text()) != dict(device=a.device, torch=torch.__version__):
        sys.exit("STOP: S1 was made on another device, arms A and D mix the two")
    if not json.loads((work / "gate_G0.json").read_text())["pass"]:
        sys.exit("STOP: gate G0 did not pass")
    lock = open(root / "data/S1_work/run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("STOP: another run of idea 09 is active")
    rows = json.loads((work / "tiles.json").read_text())
    z = np.load(work / "tiles.npz")
    s1, dem = z["s1"], z["dem"]
    if a.what == "gates":
        gen = Generator(root, dev)
        for arm in ("W", "C0"):
            run_arm(arm, {}, gen, work, rows, s1, dem)
        return gates(work, rows, dem)
    cfg = json.loads((work / "gates_S2a.json").read_text())
    gen = Generator(root, dev)
    if a.what == "smoke":
        if cfg["window"]:
            run_arm("B", cfg, gen, work, rows, s1, dem, only=1)
        return
    print("pid", os.getpid(), "window", cfg["window"], "power", cfg["power"], flush=True)
    run_a(gen, root, work)
    if cfg["window"]:
        for arm in ("B", "I1", "I2", "T1", "B2"):
            run_arm(arm, cfg, gen, work, rows, s1, dem)
    if cfg["power"]:
        run_arm("C", cfg, gen, work, rows, s1, dem)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
