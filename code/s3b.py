"""S3 stage B: the heads on Copernicus-FM (ANALYSIS_PLAN.md, Note 4). Tiles, turns, scores, gate and verdict tables are those of s3.py, unchanged.

python s3b.py ROOT test       real encoder, made-up ground only; no tile of the project is read
python s3b.py ROOT time       50 steps of each kind and the memory; fixes the epochs once; prints no error of any network
python s3b.py ROOT train      three asis heads, gate L, then all8 and light together; resumable after every seed
python s3b.py ROOT train --tune    the second try: the whole network at rate 1e-4
python s3b.py ROOT open       answers on the test tiles and the real grid; refuses unless gate L passed
python s3b.py ROOT analyze    results/verdict_S3_B.json

Everything runs on the Mac (mps)."""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import s3

ROOT = Path(__file__).resolve().parents[1]
DEVICE, BLOCKS, RATE, TUNE_RATE = "mps", [2, 5, 8, 11], 1e-3, 1e-4
MEAN, STD, WAVE, BAND = [-12.59, -20.26], [5.26, 5.91], [5e7, 5e7], [1e9, 1e9]  # the authors' values for Sentinel-1 (main_pretrain.py, engine_pretrain.py)
OLD = "data/S3_work"
s3.WORK = "data/S3B_work"
s3.REGIMES = {k: v for k, v in s3.REGIMES.items() if k != "ew"}
s3.ARMS = {k: v for k, v in s3.ARMS.items() if k != "ew"}


class Kernel(nn.Module):
    """The first layer of Copernicus-FM is made by a small network from the wavelength and the bandwidth, in float64, which the Mac's graphics card does not have.
    For Sentinel-1 these two numbers never change, so the layer is made once on the CPU by the authors' own steps and then used as it is."""

    def __init__(self, maker):
        super().__init__()
        with torch.no_grad():
            wave, band = torch.tensor(WAVE).float(), torch.tensor(BAND).float()
            v = maker.fclayer(maker.spectrum_central_expansion(wave, maker.wv_planes) + maker.spectrum_bandwidth_expansion(band, maker.wv_planes))
            w, b = maker._get_weights(v)
            self.weight = nn.Parameter(w.view(2, 16, 16, 768).permute(3, 0, 1, 2).contiguous() * maker.scaler)
            self.bias = nn.Parameter(b.view(768) * maker.scaler)

    def forward(self, x, *_):
        return F.conv2d(x, self.weight, self.bias, stride=16, padding=1).flatten(2).transpose(1, 2), None


def encoder(as_published=False):
    """Copernicus-FM base; the file holds weights only and is read as such."""
    for p in (ROOT / "ext/copernicus_fm/src", ROOT / "ext/copernicus_fm"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from src.model_vit import vit_base_patch16
    net = vit_base_patch16(num_classes=0, global_pool=False, return_intermediate=True, intermediate_indices=BLOCKS)
    state = torch.load(ROOT / "hf/copernicus_fm/CopernicusFM_ViT_base_varlang_e100.pth", weights_only=True, map_location="cpu")
    state = state.get("model", state)
    lost = net.load_state_dict(state, strict=False).missing_keys
    if [k for k in lost if not k.startswith(("head", "norm.", "fc_norm"))]:  # what comes after the last block is not used
        sys.exit(f"STOP: weights are missing: {lost}")
    net.eval()
    if not as_published:
        net.patch_embed_spectral, net.patch_embed_variable = Kernel(net.patch_embed_spectral), None
    return net


_SHARED = {}


def shared(device):
    if device not in _SHARED:
        _SHARED[device] = encoder().to(device).requires_grad_(False)
    return _SHARED[device]


def features(net, x):
    meta = torch.full((len(x), 4), float("nan"), device=x.device)  # longitude, latitude, date, area: unknown
    return net.forward_features(x, meta, WAVE, BAND, None, "spectral", 16)[1]


class Head(nn.Module):
    def __init__(self, told):
        super().__init__()
        self.norm = nn.ModuleList(nn.LayerNorm(768) for _ in BLOCKS)
        self.mix = nn.Conv2d(4 * 768, 256, 1)
        w = (256 + (2 if told else 0), 128, 64, 32)
        self.up = nn.ModuleList(nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.GELU()) for a, b in zip(w, w[1:]))
        self.last = nn.Conv2d(32, 1, 1)

    def forward(self, f, side=None):
        x = self.mix(torch.cat([n(a.permute(0, 2, 3, 1)).permute(0, 3, 1, 2) for n, a in zip(self.norm, f)], 1))
        if side is not None:
            x = torch.cat([x, side[:, :, None, None].expand(-1, -1, *x.shape[-2:])], 1)
        for layer in self.up:
            x = layer(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return self.last(x)


class Net(nn.Module):
    """Picture in (two bands, in light two constant channels with the direction), map out. Only the head is stored, unless the encoder was trained too."""

    def __init__(self, regime, tuned):
        super().__init__()
        self.head = Head(regime == "light")
        self.own = encoder() if tuned else None

    def forward(self, x):
        f = features(self.own if self.own is not None else shared(x.device.type), x[:, :2])
        y = self.head(f, x[:, 2:, 0, 0] if x.shape[1] > 2 else None)
        return F.interpolate(y, scale_factor=2, mode="nearest")  # s3.py takes the 2 x 2 mean again: this gives back the same map


def network(regime, seed, tuned=False):
    own = None
    torch.manual_seed(1000 + seed)
    net = Net(regime, False)
    if tuned:
        own = encoder()
    net.own = own
    return net


def get(root, regime, seed, longer, device):
    net = network(regime, seed, longer)
    net.load_state_dict(torch.load(s3.file_of(root, regime, seed, longer), weights_only=True, map_location="cpu"))
    return net.to(device).eval()


_load = s3.load


def load(root):
    return dict(_load(root), mean=MEAN, std=STD)  # the numbers of the encoder, not of our tiles


s3.network, s3.get, s3.load = network, get, load


def fit(D, regimes, seed, device, total, tuned=False, each=None):
    """The training loop of s3.steps with a shared look through the frozen encoder: same order, crops, turns, target, loss and schedule."""
    if tuned and len(regimes) > 1:
        raise ValueError("a trained encoder is not shared")
    nets, rate = [network(r, seed, tuned).to(device).train() for r in regimes], TUNE_RATE if tuned else RATE
    opts = [torch.optim.AdamW(n.parameters(), lr=rate, weight_decay=0.05) for n in nets]
    pool, rng, order, logs, part = [i for i, r in enumerate(D["rows"]) if r["part"] == "train"], np.random.default_rng([9, seed]), [], [[] for _ in nets], []
    view = "light" if "light" in regimes else regimes[0]  # light has the turns of all8 plus the direction, which all8 does not get
    for n in range(total):
        if len(order) < s3.BATCH:
            order = list(rng.permutation(pool))
        ids, order = order[:s3.BATCH], order[s3.BATCH:]
        x, h = s3.batch(D, ids, view, rng, s3.SIZE)
        x, h = torch.from_numpy(x).to(device), torch.from_numpy(h).to(device)
        t = s3.flat(s3.half(h[:, None]))
        t = t / t.std((-2, -1), keepdim=True).clamp(min=1.0)
        if not tuned:
            with torch.no_grad():
                f = features(shared(torch.device(device).type), x[:, :2])
        now = []
        for r, net, opt in zip(regimes, nets, opts):
            for q in opt.param_groups:
                q["lr"] = rate * 0.5 * (1 + np.cos(np.pi * n / total))
            y = net.head(features(net.own, x[:, :2]) if tuned else f, x[:, 2:, 0, 0] if r == "light" else None)
            loss = ((y - t) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            now.append(loss.detach())
        part.append(torch.stack(now))
        if len(part) == 100 or n == total - 1:
            for log, v in zip(logs, torch.stack(part).mean(0).tolist()):
                log.append(v)
                if not np.isfinite(v):
                    sys.exit(f"STOP: a loss of {regimes} {seed} is not finite")
            part = []
        if each:
            each(n)
    return [n.eval() for n in nets], logs


def folder(root):
    new = root / s3.WORK
    (new / "net").mkdir(parents=True, exist_ok=True)
    for n in ("s1.npy", "dem.npy", "tiles.json"):
        if not (new / n).exists():
            (new / n).symlink_to(root / OLD / n)
    return new


def parts(tuned):
    return [("asis",), ("all8",), ("light",)] if tuned else [("asis",), ("all8", "light")]


def timing(root):
    s3.quiet_gpu()
    work, lock, D, sec, mem = folder(root), s3.only_one(root), load(root), {}, []
    for again in range(2):
        for p in parts(False):
            t = []

            def each(n):
                if n in (9, 49):
                    torch.mps.synchronize()
                    t.append(time.time())
                    mem.append(dict(heads="+".join(p), again=again, step=n + 1, gpu_gb=s3.gpu_gb(DEVICE), peak_ram_gb=s3.ram_gb()))
            fit(D, p, 0, DEVICE, 50, each=each)
            sec.setdefault("+".join(p), []).append((t[1] - t[0]) / 40)
            s3.free(DEVICE)
    one = s3.per_round(D) * len(s3.SEEDS) * sum(max(v) for v in sec.values())
    epochs = min(s3.EPOCHS, int(s3.HOURS * 3600 / one))
    plan = dict(seconds_per_step=sec, epochs=epochs, hours=round(epochs * one / 3600, 2), memory=mem, torch=torch.__version__, device=DEVICE)
    print(json.dumps(plan, indent=1))
    if epochs < s3.FEWEST:
        sys.exit("STOP: too slow, ask again")
    if (work / "plan.json").exists():
        sys.exit("the epochs were fixed before and stay")
    (work / "plan.json").write_text(json.dumps(plan, indent=1))


def train(root, tuned, device=DEVICE):
    s3.quiet_gpu()
    work, lock, D = folder(root), s3.only_one(root), s3.load(root)
    plan, gate = json.loads((work / "plan.json").read_text()), work / f"gate_L{'_long' if tuned else ''}.json"
    if tuned and json.loads((work / "gate_L.json").read_text())["pass_"]:
        sys.exit("STOP: the second try is only for a failed gate L")
    total = plan["epochs"] * s3.per_round(D)
    for p in parts(tuned):
        for seed in s3.SEEDS:
            files = [s3.file_of(root, r, seed, tuned) for r in p]
            if all(f.exists() for f in files):
                continue
            t0 = time.time()
            nets, logs = fit(D, p, seed, device, total, tuned)
            for f, net, log in zip(files, nets, logs):
                tmp = f.with_suffix(".tmp")
                torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
                f.with_suffix(".json").write_text(json.dumps(dict(steps=total, loss=log, minutes=(time.time() - t0) / 60, device=device, sha256=s3.hashlib.sha256(tmp.read_bytes()).hexdigest())))
                tmp.rename(f)
            del nets
            s3.free(device)
            print(f"{time.strftime('%H:%M')} {'+'.join(p)} {seed} saved, {(time.time() - t0) / 60:.1f} min, GPU {s3.gpu_gb(device)} GB, peak RAM {s3.ram_gb()} GB", flush=True)
        if p == ("asis",) and not gate.exists():
            res = s3.gate_l(D, [s3.get(root, "asis", s, tuned, device) for s in s3.SEEDS], device)
            gate.write_text(json.dumps(res, indent=1))
            print("gate L", json.dumps(res), flush=True)
            s3.free(device)
        if not json.loads(gate.read_text())["pass_"]:
            sys.exit("STOP: gate L failed" + (" twice, NOT TESTABLE" if tuned else ", the second try is --tune"))
    print("DONE", flush=True)


def analyze(root):
    work = root / s3.WORK
    D, Z = json.loads((work / "tiles.json").read_text())["rows"], {}
    for arm in s3.ARMS:
        if not (work / "pred" / f"{arm}.npz").exists():
            sys.exit(f"REFUSED: {arm} is missing")
        Z[arm] = np.load(work / "pred" / f"{arm}.npz")
    rows, P = [D[i] for i in Z["asis"]["ids"]], {t["n"]: t for t in s3.real_places(root)}
    P = [P[int(n)] for n in Z["asis"]["places"]]
    passed = json.loads((root / "data/S2b3_work/gates.json").read_text())
    res = verdicts(Z, np.array([r["orbit"] for r in rows]), np.array([r["group"] for r in rows]), np.array([r["relief"] >= 100 for r in rows]), np.array([t["region"] for t in P]),
                   np.array([t["block"] for t in P]), {r: passed[r]["pass_"] for r in s3.s2b2.BOXES})
    res["gate_L"] = {f.stem: json.loads(f.read_text()) for f in sorted(work.glob("gate_L*.json"))}
    res["plan"] = {k: v for k, v in json.loads((work / "plan.json").read_text()).items() if k != "memory"}
    (root / "results/verdict_S3_B.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(verdict=res["verdict"], before_note_2=res["before_note_2"]["verdict"], gate_L=res["gate_L"]), indent=1))


def verdicts(Z, *a):
    """The tables of s3.py ask for the arm ew, which stage B does not have: asis stands in for it and is taken out again."""
    keep = dict(s3.ARMS)
    s3.ARMS = dict(keep, ew=("asis", 0))
    try:
        res = s3.verdicts(dict(Z, ew=Z["asis"]), *a)
    finally:
        s3.ARMS = keep

    def without(v):
        return {k: without(q) for k, q in v.items() if k not in ("ew", "Q1 ew", "real grid, ew")} if isinstance(v, dict) else v
    return without(res)


def test():
    """Real encoder, made-up ground with relief of about 200 m width: does the chain see the inversion, and do the files work?"""
    import contextlib, io, tempfile
    from scipy.ndimage import gaussian_filter
    ok, say = s3.reporter()
    s3.quiet_gpu()
    smooth, rng = 8, np.random.default_rng(4)
    s1, dem, rows, n = [], [], [], s3.FULL
    for k in range(125):
        for o, psi in (("asc", 255.0), ("desc", 105.0)):
            h = gaussian_filter(rng.normal(size=(n + 60, n + 60)), smooth)[30:-30, 30:-30]
            h = 60 * h / h.std() + 500
            gy, gx = np.gradient(h, 10.0)
            a = np.deg2rad(psi)
            up = -(gx * np.sin(a) - gy * np.cos(a))
            s1.append((np.stack([-12 + 12 * up, -19 + 12 * up]) + rng.normal(size=(2, n, n))).astype(np.float32))
            dem.append(h.astype(np.float32))
            rows.append(dict(part="train" if k % 5 < 3 else "tune" if k % 5 == 3 else "test", group=k, orbit=o, psi=psi, relief=200.0))
    D = dict(rows=rows, s1=np.stack(s1), dem=np.stack(dem), mean=MEAN, std=STD)
    x = torch.from_numpy(s3.picture(D, D["s1"][:4, :, 20:244, 20:244], None, False)).to(DEVICE)
    with torch.no_grad():
        f = features(shared(DEVICE), x)
        g_ = features(shared(DEVICE), x.flip(-2))
        true = features(encoder(as_published=True), x.cpu())
    gap = max(float((p.cpu() - q).abs().max() / q.std()) for p, q in zip(f, true))
    say("the encoder on the graphics card gives the features of the published code on the CPU", gap < 0.02, f"largest difference {gap:.1e} of their spread")
    say("four blocks of features, finite", [tuple(a.shape) for a in f] == [(4, 768, 14, 14)] * 4 and all(torch.isfinite(a).all() for a in f), f"size {[round(float(a.std()), 2) for a in f]}")
    say("the encoder sees a difference when the picture is mirrored", float((g_[3].flip(-2) - f[3]).std() / f[3].std()) > 0.05, f"{float((g_[3].flip(-2) - f[3]).std() / f[3].std()):.2f}")
    a, b = network("asis", 1).head, network("all8", 1).head
    say("asis and all8 start from the same head", all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters())))
    pic = {r: s3.batch(D, [0, 1, 2], r, np.random.default_rng(3), 224) for r in s3.REGIMES}
    say("all8 and light see the same pictures", np.array_equal(pic["all8"][0], pic["light"][0][:, :2]) and np.array_equal(pic["all8"][1], pic["light"][1]))
    with torch.no_grad():
        q = network("light", 0).to(DEVICE).eval()
        y = q(torch.from_numpy(pic["light"][0]).to(DEVICE))
    say("the map comes back unchanged from the 2 x 2 mean", y.shape == (3, 1, 224, 224) and torch.equal(s3.half(y), y[..., ::2, ::2]))
    before, t0 = [p.clone() for p in shared(DEVICE).parameters()], time.time()
    (asis,), _ = fit(D, ("asis",), 0, DEVICE, 260)
    (all8, light), _ = fit(D, ("all8", "light"), 0, DEVICE, 260)
    say("the encoder stays as it was", all(torch.equal(p, q) for p, q in zip(before, shared(DEVICE).parameters())))
    nets = dict(asis=asis, all8=all8, light=light)
    say("gate L on a head that learned", (v := s3.gate_l(D, [asis], DEVICE))["pass_"], json.dumps({k: v[k] for k in ("share_right", "gap", "spread")}))
    say("gate L on a head that did not", not s3.gate_l(D, [network("asis", 0).to(DEVICE).eval()], DEVICE)["pass_"])
    ids = [i for i, r in enumerate(rows) if r["part"] == "test"]
    X, T = np.stack([s3.middle(D["s1"][i]) for i in ids]), s3.heights(np.stack([s3.middle(D["dem"][i]) for i in ids]))
    psi, far, out = np.array([rows[i]["psi"] for i in ids]), s3.elsewhere(np.array([rows[i]["group"] for i in ids]), np.random.default_rng(9)), {}
    for arm in s3.ARMS:
        A = {c: s3.one_arm(D, [nets[s3.ARMS[arm][0]]], arm, s3.turn(X, op), s3.psi_after(psi, op), np.ascontiguousarray(s3.turn(T, op)), far, DEVICE)[1] for c, op in s3.CONDS.items()}
        out[arm] = {c: [round(float((a[:, 1] > 0).mean()), 2), round(float(np.median(a[:, 4])), 2)] for c, a in A.items()}
    print(f"     share right and size on made-up ground ({time.time() - t0:.0f} s):", json.dumps(out))
    say("asis inverts under light from above", all(out["asis"][c][0] > 0.8 for c in "OE") and all(out["asis"][c][0] < 0.2 for c in "NR"))
    say("with the direction all four are right", min(v[0] for v in out["light"].values()) > 0.9)
    say("with the opposite direction all four are inverted", max(v[0] for v in out["light_wrong"].values()) < 0.1)
    # one step of the second try, saving and reading, the verdict step
    (tuned,), _ = fit(D, ("asis",), 0, DEVICE, 2, tuned=True)
    say("the second try trains the encoder too", not torch.equal(tuned.own.blocks[0].attn.qkv.weight, shared(DEVICE).blocks[0].attn.qkv.weight))
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / s3.WORK / "net").mkdir(parents=True)
        for net, longer in ((light, False), (tuned, True)):
            r = "light" if net is light else "asis"
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, s3.file_of(root, r, 0, longer))
            x = s3.picture(D, X[:4], psi[:4], r == "light")
            say(f"a saved network answers the same ({'whole' if longer else 'head only'}, {s3.file_of(root, r, 0, longer).stat().st_size / 1e6:.0f} MB)", np.allclose(s3.answer(get(root, r, 0, longer, DEVICE), x, DEVICE), s3.answer(net, x, DEVICE), atol=1e-4))
    del tuned
    s3.free(DEVICE)
    r, m = np.random.default_rng(7), 400
    region, block = np.repeat(list(s3.s2b2.BOXES), 48), np.tile(np.arange(48), 3)

    def z(want, size=0.9):
        res = {}
        for k in list(s3.CONDS) + s3.s2b2.CELLS:
            c = m if k in s3.CONDS else len(region)
            v = 0.8 * np.array([want(k, None if k in s3.CONDS else region[i]) for i in range(c)]) + r.normal(0, 0.05, c)
            res[f"r_{k}"] = np.stack([v] * 4 + [r.normal(0, 0.15, c)] + [np.full(c, size)] * 4, 1)
        return res
    south = lambda k, a: (1 if k in "OE" else -1) if k in s3.CONDS else -1 if s3.s2b2.BOXES[a][6][k.split()[0]] == "inverted" and k.endswith("equi7") else 1
    Z = dict(asis=z(south), all8=z(lambda k, a: 1, size=0.05), light=z(lambda k, a: 1), light_wrong=z(lambda k, a: -1))
    v = verdicts(Z, np.array(s3.PASSES * (m // 2)), np.repeat(np.arange(m // 4), 4), np.ones(m, bool), region, block, {r: True for r in s3.s2b2.BOXES})
    say("the verdict step without ew", (v["verdict"]["Q1 asis"], v["verdict"]["Q2"], v["verdict"]["left in all8"], v["verdict"]["Q3"], v["verdict"]["real grid, asis"]) == ("SAME INVERSION", "TURNS DECIDE", "SIGN LOST", "DIRECTION IS ENOUGH", "REAL INVERSION") and '"ew"' not in json.dumps(v), json.dumps(v["verdict"]))
    return s3.finish(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("what", choices=("test", "time", "train", "open", "analyze"))
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        sys.exit("STOP: the silent CPU fallback must be off")
    root = Path(a.root).resolve()
    if a.what == "test":
        sys.exit(test())
    elif a.what == "train":
        train(root, a.tune)
    elif a.what == "open":
        folder(root)
        s3.open_test(root, DEVICE)
    else:
        dict(time=timing, analyze=analyze)[a.what](root)
