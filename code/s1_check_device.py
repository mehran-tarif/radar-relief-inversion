"""S1 device check: does this device give the same result as the CPU? Four tuning tiles, conditions O and E.

python s1_check_device.py ROOT --device mps|cuda       writes ROOT/data/S1_work/gate_device_<device>.json

Random token sampling uses a different generator on each device, so equal seeds do not give equal samples there. The check
therefore uses the parts that must agree: (1) the most likely DEM tokens from the radar image, (2) the tokens of the true DEM,
(3) the height map decoded from the SAME tokens and the SAME start noise (the decoder draws its noise on the CPU).
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

from s1_data import detrend
from s1_run import DEM_KEY, STEPS, build, load, order, seed, turn

MIN_TOKENS, MIN_R = 0.99, 0.999


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--device", required=True, choices=("mps", "cuda"))
    a = ap.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        sys.exit("STOP: the silent CPU fallback must be off")
    root = Path(a.root).expanduser()
    work, rows, s1, dem = load(root)
    ids = order(rows, "tune")[:4]
    model = build(root)
    model.temps = 0.0  # most likely token instead of a random one
    tok = model.tokenizer[DEM_KEY]
    seen, decode = [], tok.decode_tokens

    def spy(tokens, **kw):
        seen.append(tokens.detach().cpu())
        return decode(tokens, **kw)

    res, fixed = {}, {}
    for name in ("cpu", a.device):
        dev = torch.device(name)
        model.to(dev)
        mean, std = model.pretraining_mean[DEM_KEY], model.pretraining_std[DEM_KEY]
        t0, res[name] = time.time(), {}
        for cond in ("O", "E"):
            with torch.inference_mode():
                x = torch.from_numpy(turn(s1[ids], cond)).float().to(dev)
                h = torch.from_numpy(turn(dem[ids], cond))[:, None].float().to(dev)
                seen.clear()
                tok.decode_tokens = spy
                seed(0, 0)
                model({"S1GRD": x})
                tok.decode_tokens = decode
                made, true = seen[0], tok.encode((h - mean) / std)[-1].cpu()
                fixed.setdefault(cond, made)  # the CPU tokens, decoded on both devices
                seed(0, 0)
                rec = tok.decode_tokens(fixed[cond].to(dev), image_size=(224, 224), timesteps=STEPS, verbose=False)
            res[name][cond] = made.numpy(), true.numpy(), (rec * std + mean)[:, 0].float().cpu().numpy().astype(np.float64)
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)

    rep = {}
    for cond in ("O", "E"):
        (m0, t0_, d0), (m1, t1_, d1) = res["cpu"][cond], res[a.device][cond]
        r = [float(np.corrcoef(detrend(p).ravel(), detrend(q).ravel())[0, 1]) for p, q in zip(d0, d1)]
        rep[cond] = dict(same_generated_tokens=float((m0 == m1).mean()), same_encoded_tokens=float((t0_ == t1_).mean()),
                         decoded_r=r, decoded_max_diff_m=float(np.abs(d0 - d1).max()))
    ok = all(v["same_generated_tokens"] >= MIN_TOKENS and v["same_encoded_tokens"] >= MIN_TOKENS and min(v["decoded_r"]) >= MIN_R
             for v in rep.values())
    out = dict(device=a.device, torch=torch.__version__, tiles=[rows[i]["sample_id"] for i in ids], result=rep)
    out["pass"] = bool(ok)
    (work / f"gate_device_{a.device}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
