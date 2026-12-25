"""S1 step 2: generate a DEM from Sentinel-1 GRD with TerraMind in four mirror conditions. Resumable.

python s1_run.py ROOT smoke --device mps|cuda|cpu     8 tuning tiles: shapes, memory, speed
python s1_run.py ROOT test  --device ...              all test tiles, plus the tokenizer control (gate T0)
python s1_run.py ROOT smoke_multi|multi --device ...  the 16-step arm of Note 2: originals only, no tokenizer control
One file per batch in ROOT/data/S1_work/pred_<split>/; a batch that already has its file is skipped.
Always fp32. All test tiles must come from one device. MPS needs gate_device_mps.json from s1_check_device.py first.
"""
import argparse, fcntl, json, os, random, sys, time
from pathlib import Path

import numpy as np
import torch

from s1_data import WORK, detrend

K, BATCH, STEPS = 4, 4, 10
MULTI_STEPS, MULTI_TILES = 16, 100  # Note 2: tokens drawn in 16 rounds, each round sees the earlier ones
COND = {"O": (False, False), "E": (False, True), "N": (True, False), "R": (True, True)}  # (flip rows, flip columns)
DEM_KEY = "tok_dem@224"


def turn(a, cond):
    fy, fx = COND[cond]
    if fy:
        a = a[..., ::-1, :]
    if fx:
        a = a[..., ::-1]
    return a.copy()


def seed(batch, k):
    s = 90000 + 100 * batch + k  # the same in the four conditions
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def load(root):
    work = root / WORK
    rows = json.loads((work / "tiles.json").read_text())["rows"]
    z = np.load(work / "tiles.npz")
    return work, rows, z["s1"], z["dem"]


def order(rows, split):
    idx = [i for i, r in enumerate(rows) if r["split"] == split]
    np.random.default_rng(9).shuffle(idx)  # so that a partial run is not one region
    return idx


def build(root):
    """The weights are fetched once by s1_setup.sh; nothing is downloaded here."""
    os.environ.setdefault("HF_HOME", str(root / "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from terratorch import FULL_MODEL_REGISTRY
    return FULL_MODEL_REGISTRY.build("terramind_v1_base_generate", pretrained=True, modalities=["S1GRD"],
                                     output_modalities=["DEM"], timesteps=STEPS, standardize=True).float().eval()


def many_rounds(model, rounds):
    """TerraTorch 1.2.17 passes num_tokens=196 to every round, so round 1 draws all tokens and round 2 fails on an empty set.
    Without that argument the library uses its own schedule (196 tokens spread over the rounds). Library files are not touched."""
    model.decoding_steps = rounds
    plain = model.sampler.generate
    model.sampler.generate = lambda *a, **kw: plain(*a, **{**kw, "num_tokens": None})


def memory(dev):
    if dev.type == "cuda":
        return f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
    if dev.type == "mps":
        return f"{torch.mps.driver_allocated_memory() / 2**30:.2f} GiB"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("split", choices=("smoke", "test", "smoke_multi", "multi"))
    ap.add_argument("--device", required=True, choices=("mps", "cuda", "cpu"))
    a = ap.parse_args()
    root, dev = Path(a.root).expanduser(), torch.device(a.device)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        sys.exit("STOP: the silent CPU fallback must be off, a missing operator has to be reported")
    work, rows, s1, dem = load(root)
    if not json.loads((work / "gate_D1.json").read_text())["pass"]:
        sys.exit("STOP: gate D1 did not pass, the model is not run")
    lock = open(work / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("STOP: another S1 run is active")
    smoke, multi = a.split.startswith("smoke"), a.split.endswith("multi")
    if not smoke:
        if a.device == "mps":
            g = work / "gate_device_mps.json"
            if not g.exists() or not json.loads(g.read_text())["pass"]:
                sys.exit("STOP: the MPS check has not passed (s1_check_device.py)")
        used = work / "device_test.json"
        me = dict(device=a.device, torch=torch.__version__)
        if used.exists() and json.loads(used.read_text()) != me:
            sys.exit(f"STOP: earlier test batches were made with {used.read_text()}, devices are not mixed")
        used.write_text(json.dumps(me))

    idx = order(rows, "tune" if smoke else "test")
    if smoke:
        idx = idx[:8]
    elif multi:
        idx = idx[:MULTI_TILES]
    conds = ("O",) if multi else tuple(COND)
    out = work / f"pred_{a.split}"
    out.mkdir(exist_ok=True)
    model = build(root).to(dev)
    if multi:
        many_rounds(model, MULTI_STEPS)
    tok = model.tokenizer[DEM_KEY]
    mean, std = model.pretraining_mean[DEM_KEY], model.pretraining_std[DEM_KEY]

    batches = [idx[i:i + BATCH] for i in range(0, len(idx), BATCH)]
    todo = [b for b in range(len(batches)) if not (out / f"b{b:04d}.npz").exists()]
    print(f"{a.split} on {a.device}: {len(idx)} tiles, {len(batches)} batches, {len(todo)} to do, pid {os.getpid()}", flush=True)

    def flat(x):  # stored without its plane, in the frame of the condition (not turned back)
        return np.stack([detrend(q.astype(np.float64)) for q in x.reshape(-1, 224, 224)]).reshape(x.shape).astype(np.float16)

    t0 = time.time()
    for n, b in enumerate(todo, 1):
        ids = batches[b]
        pred = np.empty((len(conds), K, len(ids), 224, 224), np.float32)
        ctrl = np.zeros((len(conds), len(ids), 224, 224), np.float32)
        with torch.inference_mode():
            for c, cond in enumerate(conds):
                x = torch.from_numpy(turn(s1[ids], cond)).float().to(dev)
                h = torch.from_numpy(turn(dem[ids], cond))[:, None].float().to(dev)
                for k in range(K):
                    seed(b, k + 50 * multi)
                    pred[c, k] = model({"S1GRD": x.clone()})["DEM"][:, 0].float().cpu().numpy()
                if multi:
                    continue
                seed(b, 99)
                tokens = tok.encode((h - mean) / std)[-1]
                rec = tok.decode_tokens(tokens, image_size=(224, 224), timesteps=STEPS, verbose=False)
                ctrl[c] = (rec * std + mean)[:, 0].float().cpu().numpy()
        if not np.isfinite(pred).all():
            print(f"warning: non-finite values in batch {b}", flush=True)
        tmp = out / f"b{b:04d}.tmp.npz"
        np.savez(tmp, ids=np.array(ids), cond=np.array(conds), pred=flat(np.nan_to_num(pred)), ctrl=flat(np.nan_to_num(ctrl)))
        tmp.rename(out / f"b{b:04d}.npz")
        rate = (time.time() - t0) / n
        if n <= 3 or n % 10 == 0 or n == len(todo):
            print(f"{time.strftime('%F %T')} batch {n}/{len(todo)}  {rate:.1f} s/batch  left {rate * (len(todo) - n) / 60:.0f} min  "
                  f"memory {memory(dev)}", flush=True)
    n_test = sum(r["split"] == "test" for r in rows)
    n_test = min(n_test, MULTI_TILES) if multi else n_test
    if smoke and todo:
        print(f"estimate for the {n_test} test tiles: {rate * n_test / BATCH / 60:.0f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
