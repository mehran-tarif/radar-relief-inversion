"""S3 stage A and Q4: networks that are not TerraMind, and a repair of TerraMind without training (ANALYSIS_PLAN.md, Notes 1 to 3).
Machines (Note 3): time and train on the ASUS (--device cuda, needs only this file, numpy, torch and segmentation-models-pytorch), all else on the Mac (--device mps).

python s3.py ROOT test_nets | test_rules | test_files     made-up pictures only, CPU, one thread each; no file of the project is read
python s3.py ROOT data           chooses the tiles, writes data/S3_work; no model
python s3.py ROOT time           50 steps per regime and the memory; fixes the epochs once; prints no error of any network
python s3.py ROOT repair         Q4: TerraMind on mirrored pictures, resumable
python s3.py ROOT repair_result  results/verdict_S3_repair.json
python s3.py ROOT train          three asis networks, gate L, then the rest; resumable after every network
python s3.py ROOT train --long   the second try of Note 1.3, 4 times the steps
python s3.py ROOT same           one network on the same tuning tiles on both machines
python s3.py ROOT open           answers on the test tiles and the real grid; refuses unless gate L passed and all networks are there
python s3.py ROOT analyze        results/verdict_S3_A.json

Turns: op 0 to 7 = mirror left-right first if op >= 4, then op % 4 quarter turns against the clock."""
import argparse, fcntl, gc, hashlib, json, os, resource, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np

try:
    import s2a_common as g
    import s2b2
    from s1_analyze import boot, ci
    from s2r import cells_of
except ImportError as e:  # the machine of the training has no pyproj; time, train and same do not use these
    g = s2b2 = boot = ci = cells_of = None
    if not {"time", "train", "same"} & set(sys.argv):
        raise

WORK, FULL, SIZE, BATCH, EPOCHS, LR, SEEDS = "data/S3_work", 264, 224, 16, 40, 1e-3, (0, 1, 2)
REGIMES = dict(asis=(0,), ew=(0, 4), all8=tuple(range(8)), light=tuple(range(8)))
CONDS, PASSES = dict(O=0, E=4, N=6, R=2), ("asc", "desc")
ARMS = dict(asis=("asis", 0), ew=("ew", 0), all8=("all8", 0), light=("light", 0), light_wrong=("light", 180))  # regime, added to psi
SURE = 0.20  # Note 2: least squares answers (2p - 1) x relief if it is right with chance p; p = 0.60 is the limit of the labels
COUNTS, HOURS, FEWEST = dict(train=1824, tune=448, test=936), 3.5, 15


def turn(a, op):
    return np.rot90(np.flip(a, -1) if op >= 4 else a, op % 4, (-2, -1))


def back(a, op):
    a = np.rot90(a, -(op % 4), (-2, -1))
    return np.flip(a, -1) if op >= 4 else a


def psi_after(psi, op):
    return ((-psi if op >= 4 else psi) - 90 * (op % 4)) % 360


def quiet_gpu(device="mps"):
    if device == "mps" and subprocess.run(["pgrep", "-f", "stage_a.py"], capture_output=True).stdout.strip():
        sys.exit("STOP: stage_a.py of idea 10 is running, this one waits")
    if device == "cuda":
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
        others = [v for v in out.splitlines() if v.strip() and v.split(",")[0].strip() != str(os.getpid())]
        if others:
            sys.exit(f"STOP: something else is on the graphics card, this one waits: {others}")


def only_one(root, device="mps"):
    lock = open(root / (WORK if device == "cuda" else "data/S1_work") / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("STOP: another run of idea 09 is active")
    return lock


def gpu_gb(device):
    import torch
    if device == "cuda":
        return round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return round(torch.mps.driver_allocated_memory() / 2**30, 2) if device == "mps" else 0.0


def ram_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20), 2)


def free(device):
    import torch
    gc.collect()
    if device != "cpu":
        (torch.cuda if device == "cuda" else torch.mps).empty_cache()


# ---- tiles ----------------------------------------------------------------------------------------------------------

def groups_of(lat, lon, names, link=25.0):
    """Cells closer than link km to each other form one group (single linkage); the part comes from the hash of its first cell."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    a, o = np.deg2rad(lat), np.deg2rad(lon)
    c = np.sin(a)[:, None] * np.sin(a) + np.cos(a)[:, None] * np.cos(a) * np.cos(o[:, None] - o)
    km = 6371 * np.arccos(np.clip(c, -1, 1))
    km = (km + km.T) / 2
    np.fill_diagonal(km, 0)
    lab, part = fcluster(linkage(squareform(km, checks=False), "single"), link, "distance"), {}
    for k in np.unique(lab):
        first = min(n for n, q in zip(names, lab) if q == k)
        u = int(hashlib.sha256(f"idea09|S3|{first}".encode()).hexdigest(), 16) % 20
        part[k] = "test" if u < 5 else "tune" if u < 8 else "train"
    return lab, [part[k] for k in lab], km


def data(root):
    import pandas as pd
    from s1_data import cell_of, crop, detrend, members, north_up, orbit, read_array
    from s2a_data import zone_of
    src, work = root / "data/TerraMesh", root / WORK
    work.mkdir(exist_ok=True)
    if (work / "tiles.json").exists():
        sys.exit("the tiles are already chosen")
    md = pd.read_parquet(src / "val_metadata.parquet")
    md = md[md["tar"].str.startswith("ssl4eos12")].copy()
    md["orbit"] = [orbit(p, lo) for p, lo in zip(md["S1_product_id"], md["center_lon"])]
    md = md[md["orbit"].notna() & (md["center_lat"].abs() <= 60)]
    md["cell"] = [cell_of(a, o) for a, o in zip(md["center_lat"], md["center_lon"])]
    md = md.set_index("zarr")
    H, size = {}, {}
    for shard, part in md.groupby("tar"):
        for name, zf in members(src / "val/DEM", shard, set(part.index)):
            h, _ = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float64))
            c = crop(h)
            if np.isfinite(c).all() and (c == 0).mean() <= 0.20:
                p = np.percentile(detrend(c), [5, 95])
                if p[1] - p[0] >= 40:
                    H[name], size[name] = h.astype(np.float32), float(p[1] - p[0])
    md = md[md.index.isin(H)].copy()
    cells = md.groupby("cell")[["center_lat", "center_lon"]].mean()
    lab, part, km = groups_of(cells["center_lat"].to_numpy(float), cells["center_lon"].to_numpy(float), list(cells.index))
    where = {c: (int(k), p) for c, k, p in zip(cells.index, lab, part)}
    count = {p: sum(where[c][1] == p for c in md["cell"]) for p in COUNTS}
    if count != COUNTS:
        sys.exit(f"STOP: {count} tiles, the plan has {COUNTS}")
    differ, names, rows = np.array(part)[:, None] != np.array(part), sorted(md.index), []
    for n in names:
        r = md.loc[n]
        z, (k, p) = zone_of(r["crs"]), where[r["cell"]]
        rows.append(dict(name=n, part=p, group=k, cell=r["cell"], orbit=r["orbit"], lat=float(r["center_lat"]), lon=float(r["center_lon"]), zone=z,
                         psi=g.radar_azimuth(r["center_lat"], r["center_lon"], r["orbit"], z), relief=size[n]))
    at, room = {n: i for i, n in enumerate(names)}, np.lib.format.open_memmap  # written straight to the disk, one tile at a time
    s1, dem = room(work / "s1.npy", "w+", np.float32, (len(names), 2, FULL, FULL)), room(work / "dem.npy", "w+", np.float32, (len(names), FULL, FULL))
    total, square, up = np.zeros(2), np.zeros(2), dict(asc=[], desc=[])
    for shard, q in md.groupby("tar"):
        for name, zf in members(src / "val/S1GRD", shard, set(q.index)):
            r, h = rows[at[name]], H.pop(name)
            s, _ = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float32))
            bad = ~np.isfinite(s)
            if s.shape != (2, FULL, FULL) or bad.mean() > 0.005 or h.shape != (FULL, FULL) or not np.isfinite(h).all():
                r["part"] = "dropped"
                continue
            for b in range(2):
                s[b][bad[b]] = np.median(s[b][~bad[b]])
            s1[at[name]], dem[at[name]] = s, h
            if r["part"] == "train":
                total, square = total + s.mean((1, 2), dtype=np.float64), square + (s.astype(np.float64) ** 2).mean((1, 2))
            if r["part"] == "test":
                up[r["orbit"]].append(s2b2.climbs_away(crop(s)[0], crop(h), r["psi"]) > 0)
    if H:
        sys.exit(f"STOP: {len(H)} radar images were not found")
    s1.flush()
    dem.flush()
    n = sum(r["part"] == "train" for r in rows)
    up = {o: float(np.mean(v)) for o, v in up.items()}
    info = dict(counted=count, dropped_for_holes=sum(r["part"] == "dropped" for r in rows), nearest_km_between_parts=float(km[differ].min()), D1_share=up,
                mean=(total / n).tolist(), std=np.sqrt(square / n - (total / n) ** 2).tolist(),
                delta={o: [float(v) for v in np.percentile([g.delta_of(r["psi"]) for r in rows if r["orbit"] == o], [0, 50, 100])] for o in PASSES},
                kept={p: {o: [sum(r["part"] == p and r["orbit"] == o for r in rows), len({r["group"] for r in rows if r["part"] == p and r["orbit"] == o})] for o in PASSES} for p in COUNTS})
    (work / "tiles.json").write_text(json.dumps(dict(info, rows=rows), indent=1))
    print(json.dumps(info, indent=1))
    if min(up.values()) < 0.70:
        sys.exit("STOP: gate D1")


def load(root):
    info = json.loads((root / WORK / "tiles.json").read_text())
    return dict(rows=info["rows"], mean=info["mean"], std=info["std"], s1=np.load(root / WORK / "s1.npy", mmap_mode="r"), dem=np.load(root / WORK / "dem.npy", mmap_mode="r"))


# ---- network ---------------------------------------------------------------------------------------------------------

_Q = {}


def flat(t):
    """Remove the plane from the last two axes (torch)."""
    import torch
    n = t.shape[-1]
    if (n, t.device) not in _Q:
        y, x = np.mgrid[:n, :n] - (n - 1) / 2
        _Q[n, t.device] = torch.from_numpy(np.linalg.qr(np.c_[np.ones(n * n), x.ravel(), y.ravel()])[0]).float().to(t.device)
    q, v = _Q[n, t.device], t.reshape(-1, n * n)
    v = v - v.mean(1, keepdim=True)  # first, so that heights of thousands of metres keep their digits
    return (v - (v @ q) @ q.T).reshape(t.shape)


def picture(D, x, psi, with_light):
    """dB images and radar directions to network input."""
    mean, std = (np.reshape(D[k], (2, 1, 1)).astype(np.float32) for k in ("mean", "std"))  # float32 all the way: 936 tiles must fit
    x = (x.astype(np.float32) - mean) / std
    if with_light:
        a = np.deg2rad(np.asarray(psi, np.float32))[:, None, None, None] * np.ones((1, 1, *x.shape[-2:]), np.float32)
        x = np.concatenate([x, np.sin(a), np.cos(a)], 1)
    return np.ascontiguousarray(x, dtype=np.float32)


def batch(D, ids, regime, rng, size):
    room, x, h, psi = D["s1"].shape[-1] - size + 1, [], [], []
    for i in ids:
        a, b, k = rng.integers(room), rng.integers(room), rng.integers(8)  # three draws in every regime, so the crops agree
        op = REGIMES[regime][k % len(REGIMES[regime])]
        x.append(turn(D["s1"][i, :, a:a + size, b:b + size], op))
        h.append(turn(D["dem"][i, a:a + size, b:b + size], op))
        psi.append(psi_after(D["rows"][i]["psi"], op))
    return picture(D, np.stack(x), psi, regime == "light"), np.ascontiguousarray(np.stack(h), dtype=np.float32)


def network(regime, seed):
    import torch
    import segmentation_models_pytorch as smp
    torch.manual_seed(1000 + seed)
    return smp.Unet("resnet18", encoder_weights=None, in_channels=4 if regime == "light" else 2, classes=1)


def half(t):
    import torch.nn.functional as F
    return F.avg_pool2d(t, 2)


def steps(D, regime, seed, device, total, size=SIZE, each=None):
    """total steps of training; returns the network and the mean loss of every 100 steps."""
    import torch
    net = network(regime, seed).to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05)
    pool, rng, order, log, part = [i for i, r in enumerate(D["rows"]) if r["part"] == "train"], np.random.default_rng([9, seed]), [], [], []
    for n in range(total):
        if len(order) < BATCH:
            order = list(rng.permutation(pool))  # what is left of a round is dropped
        ids, order = order[:BATCH], order[BATCH:]
        x, h = batch(D, ids, regime, rng, size)
        x, h = torch.from_numpy(x).to(device), torch.from_numpy(h).to(device)
        t = flat(half(h[:, None]))
        t = t / t.std((-2, -1), keepdim=True).clamp(min=1.0)
        for q in opt.param_groups:
            q["lr"] = LR * 0.5 * (1 + np.cos(np.pi * n / total))
        loss = ((half(net(x)) - t) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        part.append(loss.detach())
        if len(part) == 100 or n == total - 1:
            log.append(float(torch.stack(part).mean()))
            part = []
            if not np.isfinite(log[-1]):
                sys.exit(f"STOP: the loss of {regime} {seed} is not finite")
        if each:
            each(n)
    return net.eval(), log


def answer(net, x, device):
    import torch
    out = []
    with torch.inference_mode():
        for b in range(0, len(x), 32):
            out.append(flat(half(net(torch.from_numpy(x[b:b + 32]).to(device))))[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def per_round(D):
    return sum(r["part"] == "train" for r in D["rows"]) // BATCH


def timing(root, device):
    import torch
    quiet_gpu(device)
    lock, D, sec, mem = only_one(root, device), load(root), {}, []
    for again in range(2):  # eight networks one after another: does the memory grow?
        for regime in REGIMES:
            t = []

            def each(n):
                if n in (9, 49):
                    (torch.cuda if device == "cuda" else torch.mps).synchronize()
                    t.append(time.time())
                    mem.append(dict(regime=regime, again=again, step=n + 1, gpu_gb=gpu_gb(device), peak_ram_gb=ram_gb()))
            steps(D, regime, 0, device, 50, each=each)
            sec.setdefault(regime, []).append((t[1] - t[0]) / 40)
            free(device)
    nets = len(REGIMES) * len(SEEDS)
    one = per_round(D) * len(SEEDS) * sum(max(v) for v in sec.values())  # one epoch of all networks, seconds
    epochs = min(EPOCHS, int(HOURS * 3600 / one))
    plan = dict(seconds_per_step=sec, epochs=epochs, networks=nets, hours=round(epochs * one / 3600, 2), memory=mem, torch=torch.__version__, device=device, card=torch.cuda.get_device_name() if device == "cuda" else device)
    print(json.dumps(plan, indent=1))
    if epochs < FEWEST:
        sys.exit("STOP: too slow, ask again")
    f = root / WORK / "plan.json"
    if f.exists():
        sys.exit("the epochs were fixed before and stay")
    f.write_text(json.dumps(plan, indent=1))


def file_of(root, regime, seed, longer):
    return root / WORK / "net" / f"{regime}_{seed}{'_long' if longer else ''}.pt"


def get(root, regime, seed, longer, device):
    import torch
    net = network(regime, seed)
    net.load_state_dict(torch.load(file_of(root, regime, seed, longer), weights_only=True, map_location="cpu"))
    return net.to(device).eval()


# ---- scores ----------------------------------------------------------------------------------------------------------

def r_of(p, t):
    """Correlation of maps without their plane; a flat answer gives nan."""
    p, t = p.reshape(len(p), -1).astype(np.float64), t.reshape(len(t), -1).astype(np.float64)
    d = np.sqrt((p ** 2).sum(1) * (t ** 2).sum(1))
    return np.where(d > 1e-6, (p * t).sum(1) / np.maximum(d, 1e-12), np.nan)


def spread(p):
    """Size of the answers; the true relief has size 1 in training."""
    return p.reshape(len(p), -1).std(1, dtype=np.float64)


def heights(h):
    import torch
    return flat(half(torch.from_numpy(np.ascontiguousarray(h, dtype=np.float32))[:, None]))[:, 0].numpy()


def elsewhere(group, rng):
    return np.array([rng.choice(np.flatnonzero(group != k)) for k in group])


def middle(a, size=SIZE):
    o = (a.shape[-1] - size) // 2
    return a[..., o:o + size, o:o + size]


def gate_l(D, nets, device, size=SIZE):
    """Tuning tiles, untouched, mean of the three networks."""
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "tune"]
    group, orb = np.array([D["rows"][i]["group"] for i in ids]), np.array([D["rows"][i]["orbit"] for i in ids])
    x, t = picture(D, np.stack([middle(D["s1"][i], size) for i in ids]), None, False), heights(np.stack([middle(D["dem"][i], size) for i in ids]))
    each = [answer(n, x, device) for n in nets]
    size_ = float(np.median(spread(np.mean(each, 0))))
    r, null = r_of(np.mean(each, 0), t), r_of(np.mean(each, 0), t[elsewhere(group, np.random.default_rng(9))])
    share, gap = float((np.nan_to_num(r) > 0).mean()), float(np.median(np.abs(np.nan_to_num(r))) - np.median(np.abs(np.nan_to_num(null))))
    return dict(tiles=len(ids), groups=len(set(group)), share_right=share, gap=gap, spread=size_, by_pass={o: float((np.nan_to_num(r[orb == o]) > 0).mean()) for o in PASSES},
                by_seed=[float((np.nan_to_num(r_of(e, t)) > 0).mean()) for e in each], pass_=bool(share >= 0.80 and gap >= 0.10 and size_ >= SURE))


def train(root, longer, device):
    import torch
    quiet_gpu(device)
    lock, D, plan = only_one(root, device), load(root), json.loads((root / WORK / "plan.json").read_text())
    if torch.__version__ != plan["torch"] or device != plan["device"]:
        sys.exit("STOP: another torch or device than in the timing")
    if longer and json.loads((root / WORK / "gate_L.json").read_text())["pass_"]:
        sys.exit("STOP: the second try is only for a failed gate L")
    (root / WORK / "net").mkdir(exist_ok=True)
    total, gate = plan["epochs"] * per_round(D) * (4 if longer else 1), root / WORK / f"gate_L{'_long' if longer else ''}.json"
    for regime in REGIMES:
        for seed in SEEDS:
            f = file_of(root, regime, seed, longer)
            if f.exists():
                continue
            t0 = time.time()
            net, log = steps(D, regime, seed, device, total)
            tmp = f.with_suffix(".tmp")
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
            f.with_suffix(".json").write_text(json.dumps(dict(steps=total, loss=log, minutes=(time.time() - t0) / 60)))
            tmp.rename(f)
            del net
            free(device)
            print(f"{time.strftime('%H:%M')} {f.stem} saved, {(time.time() - t0) / 60:.1f} min, GPU {gpu_gb(device)} GB, peak RAM {ram_gb()} GB", flush=True)
        if regime == "asis" and not gate.exists():
            res = gate_l(D, [get(root, "asis", s, longer, device) for s in SEEDS], device)
            gate.write_text(json.dumps(res, indent=1))
            print("gate L", json.dumps(res), flush=True)
            free(device)
        if not json.loads(gate.read_text())["pass_"]:
            sys.exit("STOP: gate L failed" + (", stage A is NOT TESTABLE" if longer else ", the second try needs its own yes"))
    print("DONE", flush=True)


# ---- the test pictures -----------------------------------------------------------------------------------------------

def one_arm(D, nets, arm, x, psi, truth, other, device):
    """Mean of the seeds; columns: r per seed, r of the mean, r with the heights of another place, spread per seed, spread of the mean."""
    regime, add = ARMS[arm]
    maps = [answer(n, picture(D, x, (np.asarray(psi) + add) % 360, regime == "light"), device) for n in nets]
    m = np.mean(maps, 0)
    return m, np.stack([r_of(q, truth) for q in maps] + [r_of(m, truth), r_of(m, truth[other])] + [spread(q) for q in maps] + [spread(m)], 1)


def same(root, device):
    """The same trained network on 16 tuning tiles: run once on each machine, the two files are compared."""
    D = load(root)
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "tune"][:16]
    x = np.stack([middle(D["s1"][i]) for i in ids])
    np.save(root / WORK / f"same_{device}.npy", np.stack([answer(get(root, r, 0, False, device), picture(D, x, [D["rows"][i]["psi"] for i in ids], r == "light"), device) for r in ("asis", "light")]))
    files = [root / WORK / f"same_{d}.npy" for d in ("cuda", "mps")]
    if all(f.exists() for f in files):
        a, b = (np.load(f) for f in files)
        print(f"largest difference between the two machines {np.abs(a - b).max():.2e} (true relief = 1), smallest correlation {min(r_of(p, q).min() for p, q in zip(a, b)):.6f}")


def open_test(root, device):
    quiet_gpu(device)
    work, lock, D = root / WORK, only_one(root), load(root)
    longer = (work / "gate_L_long.json").exists()
    if not json.loads((work / f"gate_L{'_long' if longer else ''}.json").read_text())["pass_"]:
        sys.exit("STOP: gate L did not pass")
    missing = [f"{r} {s}" for r in REGIMES for s in SEEDS if not file_of(root, r, s, longer).exists()]
    if missing:
        sys.exit(f"STOP: networks are missing: {missing}")
    (work / "pred").mkdir(exist_ok=True)
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "test"]
    group = np.array([D["rows"][i]["group"] for i in ids])
    X, psi, T = np.stack([middle(D["s1"][i]) for i in ids]), np.array([D["rows"][i]["psi"] for i in ids]), heights(np.stack([middle(D["dem"][i]) for i in ids]))
    P = real_places(root)
    block, H = np.array([t["block"] for t in P]), {c: heights(np.stack([t["cell"][c][1] for t in P])) for c in s2b2.CELLS}
    region = np.array([t["region"] for t in P])
    for arm, (regime, _) in ARMS.items():
        f = work / "pred" / f"{arm}.npz"
        if f.exists():
            continue
        nets, keep, rng = [get(root, regime, s, longer, device) for s in SEEDS], {}, np.random.default_rng(9)
        other = elsewhere(group, rng)
        for c, op in CONDS.items():
            truth = np.ascontiguousarray(turn(T, op))
            m, keep[f"r_{c}"] = one_arm(D, nets, arm, turn(X, op), psi_after(psi, op), truth, other, device)
            keep[f"m_{c}"] = np.ascontiguousarray(back(m, op)).astype(np.float16)
        far = np.array([rng.choice(np.flatnonzero((region == a) & (block != b))) for a, b in zip(region, block)])
        for c in s2b2.CELLS:
            m, keep[f"r_{c}"] = one_arm(D, nets, arm, np.stack([t["cell"][c][0] for t in P]), [t["psi"][c] for t in P], H[c], far, device)
            keep[f"m_{c}"] = m.astype(np.float16)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array(ids), places=np.array([t["n"] for t in P]), **keep)
        tmp.rename(f)
        del nets
        free(device)
        print(arm, "saved", flush=True)
    print("DONE", flush=True)


def real_places(root):
    """The 144 test places of S2b3, exactly as TerraMind saw them."""
    keep, s2b2.WORK = s2b2.WORK, "data/S2b3_work"
    try:
        return [t for t in s2b2.tiles(root) if t["split"] == "test"]
    finally:
        s2b2.WORK = keep


# ---- verdicts --------------------------------------------------------------------------------------------------------

def decide_1(lab):
    """lab[pass][O E N R]."""
    v = [lab[o][c] for o in PASSES for c in "NR"]
    if any(lab[o][c] != "right" for o in PASSES for c in "OE"):
        return "NOT TESTABLE"
    return "SAME INVERSION" if set(v) == {"inverted"} else "ONLY TERRAMIND SO FAR" if set(v) == {"right"} else "NO CLAIM"


def decide_2(asis, all8, gain):
    """gain[pass][N R] = (difference of the relief with its sign, lower bound)."""
    v, old = [all8[o][c] for o in PASSES for c in "NR"], {asis[o][c] for o in PASSES for c in "NR"}
    if old == {"inverted"} and set(v) == {"inverted"}:
        return "OUR EXPLANATION IS WRONG"
    if old != {"inverted"} or "inverted" in v or any(gain[o][c][0] < 0.30 or gain[o][c][1] <= 0.15 for o in PASSES for c in "NR"):
        return "NO CLAIM"
    return "TURNS DECIDE"


def what_is_left(all8):
    v = {all8[o][c] for o in PASSES for c in CONDS}
    if v == {"right"}:
        return "TRUE CUE"
    if v == {"no relief found"}:
        return "NOTHING LEARNED"
    return "SIGN LOST" if v <= {"unclear", "no side taken"} else "MIXED"


def decide_3(light, wrong, real, left):
    """real: region -> labels of the four cells."""
    if any(wrong[o][c] != "inverted" for o in PASSES for c in CONDS):
        return "NO VERDICT"
    if any(light[o][c] != "right" for o in PASSES for c in CONDS):
        return "NO CLAIM"
    cells = [real[r][c] for r in s2b2.BOXES for c in s2b2.CELLS if not (r == "KAMCHATKA" and c == "asc equi7")]
    if set(cells) != {"right"}:
        return "ONLY ON MIRRORED IMAGES"
    return "DIRECTION IS ENOUGH" + (", but the word missing is not allowed: all8 is right without it" if left == "TRUE CUE" else "")


def table(Z, arm, col, where, unit, keys, old_rule=False):
    """Labels of the columns keys for one arm; col = 0..2 a seed, 3 the mean of the seeds."""
    A = np.stack([Z[arm][f"r_{k}"][where] for k in keys], 1)  # tiles x keys x columns
    out = cells_of(A[:, :, col], A[:, :, 4], unit[where], keys)
    for k, v in out.items():
        v["spread"] = float(np.median(A[:, keys.index(k), 5 + col]))
        if v["label"] != "no relief found" and v["spread"] < SURE and not old_rule:
            v["label"] = "no side taken"
    return out


def analyze(root):
    work = root / WORK
    D, Z = json.loads((work / "tiles.json").read_text())["rows"], {}
    for arm in ARMS:
        if not (work / "pred" / f"{arm}.npz").exists():
            sys.exit(f"REFUSED: {arm} is missing")
        Z[arm] = np.load(work / "pred" / f"{arm}.npz")
    rows, P = [D[i] for i in Z["asis"]["ids"]], {t["n"]: t for t in real_places(root)}
    P = [P[int(n)] for n in Z["asis"]["places"]]
    orb, group, big = np.array([r["orbit"] for r in rows]), np.array([r["group"] for r in rows]), np.array([r["relief"] >= 100 for r in rows])
    region, block, passed = np.array([t["region"] for t in P]), np.array([t["block"] for t in P]), json.loads((root / "data/S2b3_work/gates.json").read_text())
    res = verdicts(Z, orb, group, big, region, block, {r: passed[r]["pass_"] for r in s2b2.BOXES})
    res["gate_L"] = {f.stem: json.loads(f.read_text()) for f in sorted(work.glob("gate_L*.json"))}
    res["plan"] = {k: v for k, v in json.loads((work / "plan.json").read_text()).items() if k != "memory"}
    (root / "results/verdict_S3_A.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(verdict=res["verdict"], before_note_2=res["before_note_2"]["verdict"], gate_L=res["gate_L"]), indent=1))


def verdicts(Z, orb, group, big, region, block, passed):
    keys, out = list(CONDS), dict(verdict={}, mirrored={}, mirrored_all_test_tiles={}, seeds={}, real={}, real_seeds={}, gain={})
    lab, real = {}, {}
    for arm in ARMS:
        out["mirrored"][arm] = {o: table(Z, arm, 3, big & (orb == o), group, keys) for o in PASSES}
        out["mirrored_all_test_tiles"][arm] = {o: table(Z, arm, 3, orb == o, group, keys) for o in PASSES}
        out["seeds"][arm] = [{o: {k: [v["share_right"], v["label"]] for k, v in table(Z, arm, s, big & (orb == o), group, keys).items()} for o in PASSES} for s in range(len(SEEDS))]
        out["real"][arm] = {r: table(Z, arm, 3, region == r, block, s2b2.CELLS) for r in s2b2.BOXES}
        out["real_seeds"][arm] = [{r: {k: [v["share_right"], v["label"]] for k, v in table(Z, arm, s, region == r, block, s2b2.CELLS).items()} for r in s2b2.BOXES} for s in range(len(SEEDS))]
        lab[arm] = {o: {k: v["label"] for k, v in out["mirrored"][arm][o].items()} for o in PASSES}
        real[arm] = {r: {k: v["label"] for k, v in out["real"][arm][r].items()} for r in s2b2.BOXES}
        if arm in ("asis", "ew"):  # the table of S2b2 asks for an inversion; the other arms are read by Q3 and by their labels
            out["verdict"][f"real grid, {arm}"] = s2b2.decide({r: dict(test=int((region == r).sum()), gates=passed[r], labels=real[arm][r]) for r in s2b2.BOXES})
    for o in PASSES:
        m = big & (orb == o)
        signed = {a: np.stack([np.nan_to_num(Z[a][f"r_{c}"][m, 3]) * Z[a][f"r_{c}"][m, 8] for c in "NR"], 1) for a in ("asis", "all8")}  # +1 = the true relief, -1 = its mirror image
        more = signed["all8"] - signed["asis"]
        bs = boot(more, group[m], np.random.default_rng(9))
        out["gain"][o] = {c: [float(more[:, k].mean()), ci(bs[:, k])[0]] for k, c in enumerate("NR")}
    left = what_is_left(lab["all8"])
    out["verdict"].update({"Q1 asis": decide_1(lab["asis"]), "Q1 ew": decide_1(lab["ew"]), "Q2": decide_2(lab["asis"], lab["all8"], out["gain"]), "left in all8": left,
                           "Q3": decide_3(lab["light"], lab["light_wrong"], real["light"], left)})
    out["before_note_2"] = old_rule(Z, orb, group, big, region, block)
    return out


def old_rule(Z, orb, group, big, region, block):
    """The labels and verdicts without Note 2: no limit on the size of the answers, gain on the share of right signs. Reported beside the new ones."""
    keys = list(CONDS)
    lab = {a: {o: {k: v["label"] for k, v in table(Z, a, 3, big & (orb == o), group, keys, True).items()} for o in PASSES} for a in ARMS}
    real = {a: {r: {k: v["label"] for k, v in table(Z, a, 3, region == r, block, s2b2.CELLS, True).items()} for r in s2b2.BOXES} for a in ARMS}
    gain = {}
    for o in PASSES:
        m = big & (orb == o)
        hit = {a: np.stack([np.nan_to_num(Z[a][f"r_{c}"][m, 3]) > 0 for c in "NR"], 1).astype(float) for a in ("asis", "all8")}
        bs = boot(hit["all8"] - hit["asis"], group[m], np.random.default_rng(9))
        gain[o] = {c: [float((hit["all8"] - hit["asis"])[:, k].mean()), ci(bs[:, k])[0]] for k, c in enumerate("NR")}
    left = what_is_left(lab["all8"])
    return dict(verdict={"Q1 asis": decide_1(lab["asis"]), "Q1 ew": decide_1(lab["ew"]), "Q2": decide_2(lab["asis"], lab["all8"], gain), "left in all8": left,
                         "Q3": decide_3(lab["light"], lab["light_wrong"], real["light"], left)}, labels=lab, labels_real=real, gain=gain)


# ---- Q4: the repair of TerraMind -------------------------------------------------------------------------------------

def to_mirror(psi):
    return g.delta_of(psi) < 0  # the light is above the horizontal line; nothing else is used


def repair(root, device, gen=None, seed=None, tiles=None):
    if gen is None:
        import torch, s1_run
        from s2a_run import Generator
        quiet_gpu()
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            sys.exit("STOP: the silent CPU fallback must be off")
        lock = only_one(root)
        gen, seed = Generator(root, torch.device(device)), s1_run.seed
    T, out = tiles or real_places(root), root / WORK / "repair"
    out.mkdir(parents=True, exist_ok=True)
    for b in range(0, len(T), s2b2.BATCH):  # the groups and seeds of S2b3
        part, f = T[b:b + s2b2.BATCH], out / f"g{b // s2b2.BATCH:04d}.npz"
        cells = [c for c in s2b2.CELLS if to_mirror(part[0]["psi"][c])]
        if any(to_mirror(t["psi"][c]) != (c in cells) for t in part for c in s2b2.CELLS):
            sys.exit("STOP: the rule splits a group")
        if f.exists() or not cells:
            continue
        keep = dict(ids=np.array([t["n"] for t in part]), cells=np.array(cells))
        for c in cells:
            x, one = np.stack([t["cell"][c][0][..., ::-1, :] for t in part]), []
            for k in range(s2b2.K):
                seed(b // s2b2.BATCH, k)
                one.append(gen(x).astype(np.float64))
            seed(b // s2b2.BATCH, 99)
            tok = gen(np.stack([t["cell"][c][1][None, ::-1] for t in part]), through_tokenizer=True)
            keep[f"pred {c}"], keep[f"tok {c}"] = np.mean(one, 0)[..., ::-1, :].astype(np.float16), tok[..., ::-1, :].astype(np.float16)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, **keep)
        tmp.rename(f)
        print(f"{b // s2b2.BATCH + 1}/{len(T) // s2b2.BATCH}", flush=True)
    print("DONE", flush=True)


def decide_4(cells):
    if any(v["T0"] < 0.95 for v in cells.values()) or len(cells) != 3:
        return "NO CLAIM"
    lab = [v["label"] for v in cells.values()]
    return "REPAIR WORKS" if set(lab) == {"right"} else "REPAIR FAILS" if "inverted" in lab else "NO CLAIM"


def repair_result(root, tiles=None, before=None):
    T, s, got = {t["n"]: t for t in (tiles or real_places(root))}, g.Scorer("all"), {}
    for f in sorted((root / WORK / "repair").glob("g????.npz")):
        z = np.load(f)
        for c in z["cells"]:
            got.update({(int(n), str(c)): (z[f"pred {c}"][j], z[f"tok {c}"][j]) for j, n in enumerate(z["ids"])})
    want = {(n, c) for n, t in T.items() for c in s2b2.CELLS if to_mirror(t["psi"][c])}
    if set(got) != want:
        sys.exit(f"REFUSED: {len(got)} of {len(want)} answers")
    if before is None:
        before = json.loads((root / "results/verdict_S2b3.json").read_text())["regions"]
    rng, cells = np.random.default_rng(9), {}
    for r in s2b2.BOXES:
        for c in s2b2.CELLS:
            ids = sorted(n for n, k in want if k == c and T[n]["region"] == r)
            if not ids:
                continue
            block, H = np.array([T[n]["block"] for n in ids]), [g.pool(T[n]["cell"][c][1]) for n in ids]
            other = elsewhere(block, rng)
            R = np.array([[s(got[n, c][0], H[i])[0]] for i, n in enumerate(ids)])
            N = np.array([[s(got[n, c][0], H[other[i]])[0]] for i, n in enumerate(ids)])
            v = cells_of(R, N, block, [c])[c]
            v.update(places=len(ids), T0=float(np.mean([s(got[n, c][1], H[i])[0] > 0 for i, n in enumerate(ids)])),
                     error_m=float(np.median([np.sqrt(np.mean((s.flat(got[n, c][0]) - s.flat(H[i])) ** 2)) for i, n in enumerate(ids)])))
            if before:
                old, utm = before[r]["cells"][c], before[r]["cells"][c.replace("equi7", "utm")]
                v.update(share_right_before=old["share_right"], error_m_before=old["error_m"], error_m_utm=utm["error_m"])
            cells[f"{r} {c}"] = v
    res = dict(verdict=decide_4(cells), cells=cells)
    (root / "results").mkdir(exist_ok=True)
    (root / "results/verdict_S3_repair.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# ---- self-test -------------------------------------------------------------------------------------------------------

def made_up(n_group, size, tilt, seed=4):
    """Smooth random ground; the picture is bright where the ground climbs away from a radar tilt degrees below the line, on both sides."""
    from scipy.ndimage import gaussian_filter
    rng, s1, dem, rows = np.random.default_rng(seed), [], [], []
    for k in range(n_group):
        for o, psi in (("asc", 270.0 - tilt), ("desc", 90.0 + tilt)):
            h = gaussian_filter(rng.normal(size=(size + 40, size + 40)), 4)[20:-20, 20:-20]
            h = 60 * h / h.std() + 500
            gy, gx = np.gradient(h, 10.0)
            a = np.deg2rad(psi)
            up = -(gx * np.sin(a) - gy * np.cos(a))
            s1.append(np.stack([-12 + 12 * up, -19 + 12 * up]) + rng.normal(size=(2, size, size)))
            dem.append(h)
            rows.append(dict(part="train" if k % 5 < 3 else "tune" if k % 5 == 3 else "test", group=k, orbit=o, psi=psi, relief=200.0))
    s1, tr = np.stack(s1).astype(np.float32), [r["part"] == "train" for r in rows]
    return dict(rows=rows, s1=s1, dem=np.stack(dem).astype(np.float32), mean=s1[tr].mean((0, 2, 3)).tolist(), std=s1[tr].std((0, 2, 3)).tolist())


def reporter():
    ok = []

    def say(name, good, more=""):
        print("PASS" if good else "FAIL", name, more, flush=True)
        ok.append(bool(good))
    return ok, say


def finish(ok):
    print("peak memory %.1f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30))
    print("SELF-TEST PASSED" if all(ok) else "SELF-TEST FAILED", len(ok), "checks")
    return 0 if all(ok) else 1


def small_net(regime):
    import torch
    torch.set_num_threads(1)
    return {k: v.numpy() for k, v in steps(made_up(150, 72, 30.0), regime, 0, "cpu", 220, size=64)[0].state_dict().items()}


def test_nets():
    """Small networks on made-up ground: does the whole chain see the inversion and its repair?"""
    import torch
    torch.set_num_threads(1)
    ok, say = reporter()
    D, t0 = made_up(150, 72, 30.0), time.time()
    from concurrent.futures import ProcessPoolExecutor
    nets = {}
    with ProcessPoolExecutor(2) as pool:
        for r, w in zip(REGIMES, pool.map(small_net, REGIMES)):
            nets[r] = network(r, 0).eval()
            nets[r].load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in w.items()})
    say("gate L on a network that learned", (v := gate_l(D, [nets["asis"]], "cpu", 64))["pass_"], json.dumps({k: v[k] for k in ("share_right", "gap")}))
    say("gate L on a network that did not", not gate_l(D, [network("asis", 0).eval()], "cpu", 64)["pass_"])
    ids = [i for i, r in enumerate(D["rows"]) if r["part"] == "test"]
    X, T = np.stack([middle(D["s1"][i], 64) for i in ids]), heights(np.stack([middle(D["dem"][i], 64) for i in ids]))
    psi, group = np.array([D["rows"][i]["psi"] for i in ids]), np.array([D["rows"][i]["group"] for i in ids])
    far, share, size = elsewhere(group, np.random.default_rng(9)), {}, {}
    for arm in ARMS:
        A = {c: one_arm(D, [nets[ARMS[arm][0]]], arm, turn(X, op), psi_after(psi, op), np.ascontiguousarray(turn(T, op)), far, "cpu")[1] for c, op in CONDS.items()}
        share[arm], size[arm] = {c: float((a[:, 1] > 0).mean()) for c, a in A.items()}, float(np.median([a[:, 4] for a in A.values()]))
    print(f"     share right on made-up ground ({time.time() - t0:.0f} s):", json.dumps(share))
    say("asis and ew invert under light from above", all(share[a][c] > 0.8 for a in ("asis", "ew") for c in "OE") and all(share[a][c] < 0.2 for a in ("asis", "ew") for c in "NR"))
    say("without a cue no side is taken, the others are sure", size["all8"] < SURE < min(v for k, v in size.items() if k != "all8"), json.dumps(size))
    say("with the direction all four are right", min(share["light"].values()) > 0.9)
    say("with the opposite direction all four are inverted", max(share["light_wrong"].values()) < 0.1)
    # saving and reading a network
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / WORK / "net").mkdir(parents=True)
        torch.save(nets["asis"].state_dict(), file_of(root, "asis", 0, False))
        say("a saved network answers the same", np.allclose(answer(get(root, "asis", 0, False, "cpu"), picture(D, X[:4], None, False), "cpu"), answer(nets["asis"], picture(D, X[:4], None, False), "cpu")))
    return finish(ok)


def test_files():
    """train, open and analyze on made-up files with networks of one step: do the stops, the resuming and the files work?"""
    import contextlib, io
    import torch
    torch.set_num_threads(1)
    ok, say = reporter()
    me = globals()
    saved = {k: me[k] for k in ("quiet_gpu", "real_places", "BATCH", "gate_l")}
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as quiet:
        root = Path(d).resolve()
        for f in (WORK, "data/S1_work", "data/S2b3_work", "data/fake", "results"):
            (root / f).mkdir(parents=True)
        D = made_up(15, FULL, 30.0)
        np.save(root / WORK / "s1.npy", D.pop("s1"))
        np.save(root / WORK / "dem.npy", D.pop("dem"))
        (root / WORK / "tiles.json").write_text(json.dumps(D))
        (root / WORK / "plan.json").write_text(json.dumps(dict(epochs=1, torch=torch.__version__, device="cpu", memory=[])))
        (root / "data/S2b3_work/gates.json").write_text(json.dumps({r: dict(pass_=True) for r in s2b2.BOXES}))
        earth, keep = s2b2.PretendEarth(), s2b2.WORK
        s2b2.WORK = "data/fake"
        s2b2.scan(root, earth)
        places = json.loads((root / s2b2.WORK / "places.json").read_text())
        few = []
        for r in s2b2.BOXES:
            seen = {}
            for p in places["places"]:
                if p["region"] == r and p["split"] == "test":
                    seen.setdefault(p["block"], p)
            few += list(seen.values())[:2]
        (root / s2b2.WORK / "places.json").write_text(json.dumps(dict(places=few)))
        s2b2.fetch(root, earth)
        fake = s2b2.tiles(root)
        s2b2.WORK = keep
        me.update(quiet_gpu=lambda *a: None, real_places=lambda _: fake, BATCH=8, gate_l=lambda *a: dict(saved["gate_l"](*a), pass_=False))

        def stopped(f, *a):
            try:
                f(*a)
            except SystemExit as e:
                gc.collect()
                return str(e)
            return "went through"
        said = [stopped(train, root, False, "cpu"), stopped(open_test, root, "cpu"), stopped(train, root, True, "cpu")]
        nets = sorted(f.stem for f in (root / WORK / "net").glob("*.pt"))
        made = {f.name: f.stat().st_mtime_ns for f in (root / WORK / "net").glob("*.pt")}
        (root / WORK / "gate_L_long.json").unlink()
        L = json.loads((root / WORK / "gate_L.json").read_text())
        (root / WORK / "gate_L.json").write_text(json.dumps(dict(L, pass_=True)))
        said += [stopped(open_test, root, "cpu"), stopped(train, root, False, "cpu"), stopped(open_test, root, "cpu"), stopped(analyze, root)]
        kept = all((root / WORK / "net" / n).stat().st_mtime_ns == t for n, t in made.items())
        res = json.loads((root / "results/verdict_S3_A.json").read_text())
        z = np.load(root / WORK / "pred/light.npz")
        shapes = z["m_N"].shape, z["r_N"].shape, z["m_asc equi7"].shape, z["r_asc equi7"].shape
    me.update(saved)
    say("a failed gate stops after three networks", "second try" in said[0] and "gate L" in said[1], said[0])
    say("the second try, then NOT TESTABLE", "NOT TESTABLE" in said[2] and nets == sorted([f"asis_{k}{v}" for k in SEEDS for v in ("", "_long")]), said[2])
    say("missing networks keep the test closed", "missing" in said[3])
    say("resuming keeps finished networks", said[4] == "went through" and kept)
    say("open and analyze write their files", said[5:] == ["went through"] * 2 and shapes == ((6, 112, 112), (6, 9), (6, 112, 112), (6, 9)), str(said[5:]) + str(shapes))
    say("every arm, pass and seed is reported", all(len(res["seeds"][a]) == 3 and set(res["mirrored"][a]) == set(PASSES) and set(res["real"][a]) == set(s2b2.BOXES) for a in ARMS), ", ".join(res["verdict"]))
    return finish(ok)


def test_rules():
    """Turns, scores, parts, the repair chain and the verdict tables."""
    import contextlib, io
    import torch
    torch.set_num_threads(1)
    ok, say = reporter()
    # turns, directions, planes
    D = made_up(12, 72, 30.0)
    err = [abs(g.turn_between(g.fitted_azimuth(turn(D["s1"][i, 0], op), turn(D["dem"][i], op)), psi_after(D["rows"][i]["psi"], op))) for i in range(8) for op in range(8)]
    say("direction after each of the 8 turns, read from the picture", max(err) < 6, f"largest difference {max(err):.1f} deg")
    a = np.arange(2 * 6 * 6).reshape(2, 6, 6)
    say("turning back", all((back(turn(a, op), op) == a).all() for op in range(8)))
    say("the names O E N R", (turn(a, 4) == a[..., ::-1]).all() and (turn(a, 6) == a[:, ::-1]).all() and (turn(a, 2) == a[:, ::-1, ::-1]).all() and (turn(a, 0) == a).all())
    y, x = np.mgrid[:224, :224]
    h, s = 2000 + 3.0 * x - 2.0 * y + 20 * np.sin(x / 9.0) * np.cos(y / 14.0), g.Scorer("all")
    say("plane removal as in S1 to S2b3", np.abs(heights(h[None])[0].ravel() - s.flat(g.pool(h))).max() < 0.02)
    q = np.random.default_rng(1).normal(size=(112, 112))
    say("correlation as in S1 to S2b3", abs(r_of(heights(np.kron(q, np.ones((2, 2)))[None]), heights(h[None]))[0] - s(q, g.pool(h))[0]) < 1e-4)
    say("a flat answer is not right", np.isnan(r_of(np.zeros((1, 9)), np.ones((1, 9))))[0])
    # crops and order do not depend on the regime
    D["s1"][:] = np.random.default_rng(2).normal(size=D["s1"].shape)
    pics = {r: batch(D, [0, 1, 2], r, np.random.default_rng(3), 64)[1] for r in REGIMES}
    say("same crops in every regime", all(np.allclose(np.sort(pics[r].reshape(3, -1)), np.sort(pics["asis"].reshape(3, -1))) for r in REGIMES))
    # parts
    r = np.random.default_rng(5)
    la, lo = r.uniform(40, 44, 200), r.uniform(5, 11, 200)
    lab, part, km = groups_of(la, lo, [f"c{i:03d}" for i in range(200)])
    differ = np.array(part)[:, None] != np.array(part)
    say("parts are more than 25 km apart", km[differ].min() > 25 and len(set(part)) == 3, f"nearest {km[differ].min():.0f} km, {len(set(lab))} groups")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # the repair, with the made-up Earth and the made-up model of S2b2
        earth, keep = s2b2.PretendEarth(), s2b2.WORK
        with contextlib.redirect_stdout(io.StringIO()):
            s2b2.WORK = "data/fake"
            (root / s2b2.WORK).mkdir(parents=True)
            s2b2.scan(root, earth)
            s2b2.fetch(root, earth)
            fake = [t for t in s2b2.tiles(root) if t["split"] == "test"]
            s2b2.WORK = keep
        model, line = s2b2.PretendModel(), [(fake[b:b + 4], c) for b in range(0, len(fake), 4) for c in s2b2.CELLS if to_mirror(fake[b]["psi"][c])]
        for name, right_psi, want in (("repair", True, "REPAIR WORKS"), ("repair with a model that stays inverted", False, "REPAIR FAILS")):
            calls = [0]

            def gen(x, through_tokenizer=False):
                part, c = line[calls[0] // (s2b2.K + 1)]
                model.psi = [(180 - t["psi"][c]) % 360 for t in part]  # where the radar is in the mirrored picture
                calls[0] += 1
                if through_tokenizer:
                    return model(x, True)
                y = model(x)
                return y if right_psi else -y
            for f in (root / WORK / "repair").glob("*"):
                f.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                repair(root, "none", gen=gen, seed=lambda b, k: None, tiles=fake)
                res = repair_result(root, tiles=fake, before={})
            say(f"{name}: whole chain", res["verdict"] == want and len(res["cells"]) == 3, res["verdict"] + " | " + ", ".join(f"{k} {v['share_right']:.2f}" for k, v in res["cells"].items()))
    # verdict rules
    L = lambda o, e, n, r: {p: dict(O=o, E=e, N=n, R=r) for p in PASSES}
    R, I, U, F, W = "right", "inverted", "unclear", "no relief found", "no side taken"
    G = lambda d, lo: {p: dict(N=(d, lo), R=(d, lo)) for p in PASSES}
    for lab, want in ((L(R, R, I, I), "SAME INVERSION"), (L(R, R, R, R), "ONLY TERRAMIND SO FAR"), (L(R, U, I, I), "NOT TESTABLE"), (L(R, R, I, U), "NO CLAIM")):
        say(f"Q1 {want}", decide_1(lab) == want)
    for one, two, gain, want in ((L(R, R, I, I), L(U, U, U, U), G(.5, .3), "TURNS DECIDE"), (L(R, R, I, I), L(R, R, I, I), G(0, 0), "OUR EXPLANATION IS WRONG"), (L(R, R, I, I), L(U, U, U, U), G(.5, .1), "NO CLAIM"), (L(R, R, U, I), L(R, R, R, R), G(.5, .3), "NO CLAIM")):
        say(f"Q2 {want}", decide_2(one, two, gain) == want)
    for lab, want in ((L(R, R, R, R), "TRUE CUE"), (L(U, U, U, U), "SIGN LOST"), (L(U, W, W, W), "SIGN LOST"), (L(F, F, F, F), "NOTHING LEARNED"), (L(R, U, U, U), "MIXED")):
        say(f"left: {want}", what_is_left(lab) == want)
    good = {r: {c: R for c in s2b2.CELLS} for r in s2b2.BOXES}
    bad, free_cell = {**good, "YUKON": dict(good["YUKON"], **{"asc equi7": U})}, {**good, "KAMCHATKA": dict(good["KAMCHATKA"], **{"asc equi7": U})}
    for args, want in (((L(R, R, R, R), L(I, I, I, I), good, "SIGN LOST"), "DIRECTION IS ENOUGH"), ((L(R, R, R, R), L(I, I, I, I), free_cell, "MIXED"), "DIRECTION IS ENOUGH"), ((L(R, R, R, R), L(I, I, I, I), bad, "MIXED"), "ONLY ON MIRRORED IMAGES"),
                       ((L(R, R, R, R), L(I, I, U, I), good, "MIXED"), "NO VERDICT"), ((L(R, R, U, R), L(I, I, I, I), good, "MIXED"), "NO CLAIM")):
        say(f"Q3 {want}", decide_3(*args) == want)
    say("Q3 says when the word missing is not allowed", "not allowed" in decide_3(L(R, R, R, R), L(I, I, I, I), good, "TRUE CUE"))
    C = lambda lab, t0=1.0: dict(label=lab, T0=t0)
    for cells, want in ((dict(a=C(R), b=C(R), c=C(R)), "REPAIR WORKS"), (dict(a=C(R), b=C(I), c=C(R)), "REPAIR FAILS"), (dict(a=C(R), b=C(U), c=C(R)), "NO CLAIM"), (dict(a=C(R), b=C(R), c=C(R, .9)), "NO CLAIM")):
        say(f"Q4 {want}", decide_4(cells) == want)
    # the last step on made-up answers
    r, n = np.random.default_rng(7), 400
    orb, group, big = np.array(PASSES * (n // 2)), np.repeat(np.arange(n // 4), 4), np.ones(n, bool)
    region, block = np.repeat(list(s2b2.BOXES), 48), np.tile(np.arange(48), 3)

    def z(want, size=0.9):  # want(column) = wanted sign
        out = {}
        for k in list(CONDS) + s2b2.CELLS:
            m = n if k in CONDS else len(region)
            sign = np.array([want(k, None if k in CONDS else region[i]) for i in range(m)])
            hit = np.where(sign == 0, r.choice((-1, 1), m), np.where(r.random(m) < 0.95, sign, -sign))
            v = 0.8 * hit + r.normal(0, 0.05, m)
            out[f"r_{k}"] = np.stack([v, v, v, v, r.normal(0, 0.15, m)] + [np.full(m, size)] * 4, 1)
        return out
    south = lambda k, a: (1 if k in "OE" else -1) if k in CONDS else -1 if a and s2b2.BOXES[a][6][k.split()[0]] == "inverted" and k.endswith("equi7") else 1
    Z = dict(asis=z(south), ew=z(south), all8=z(lambda k, a: 0), light=z(lambda k, a: 1), light_wrong=z(lambda k, a: -1))
    run_ = lambda: verdicts(Z, orb, group, big, region, block, {r: True for r in s2b2.BOXES})["verdict"]
    v, want = run_(), ("SAME INVERSION", "TURNS DECIDE", "SIGN LOST", "DIRECTION IS ENOUGH", "REAL INVERSION")
    few = lambda v: (v["Q1 asis"], v["Q2"], v["left in all8"], v["Q3"], v["real grid, asis"])
    say("the whole verdict step", few(v) == want, json.dumps(v))
    for name, side in (("above", lambda k, a: -1 if k in "OE" else 1), ("below", south)):
        Z["all8"] = z(side, size=0.05)  # a network without a cue that leans a little to one side
        res = verdicts(Z, orb, group, big, region, block, {r: True for r in s2b2.BOXES})
        say(f"a faint lean to light from {name} changes nothing", few(res["verdict"]) == want, "the rule before Note 2 would say: " + res["before_note_2"]["verdict"]["Q2"])
    Z["all8"] = z(south)
    say("a firm rule in all8 is seen", run_()["Q2"] == "OUR EXPLANATION IS WRONG")
    return finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("test_nets", "test_rules", "test_files", "data", "time", "repair", "repair_result", "train", "same", "open", "analyze"))
    ap.add_argument("--device", choices=("mps", "cuda"), help="needed for every step that runs a network")
    ap.add_argument("--long", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # nothing is downloaded here
    root = Path(a.root).resolve()
    if a.what.startswith("test_"):
        sys.exit(dict(test_nets=test_nets, test_rules=test_rules, test_files=test_files)[a.what]())
    if a.what in ("data", "repair_result", "analyze"):
        dict(data=data, repair_result=repair_result, analyze=analyze)[a.what](root)
    elif not a.device:
        sys.exit("STOP: --device is needed")
    elif a.what == "train":
        train(root, a.long, a.device)
    else:
        dict(time=timing, repair=repair, same=same, open=open_test)[a.what](root, a.device)
