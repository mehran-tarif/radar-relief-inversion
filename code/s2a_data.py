"""S2a step 1: choose the tiles, read them again at the full 264 x 264, compute the radar direction, gate G0. No model.

python s2a_data.py ROOT       writes ROOT/data/S2a_work/{tiles.npz, tiles.json, gate_G0.json}
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

from s1_data import members, north_up, read_array
from s2a_common import DISC, FULL, fitted_azimuth, radar_azimuth, turn_between

WORK, N_TEST, N_TUNE, MAX_HEIGHT, MIN_RELIEF = "data/S2a_work", 115, 20, 1800.0, 80.0


def disc_relief(h):
    y, x = np.mgrid[:FULL, :FULL] - (FULL - 1) / 2
    m = x * x + y * y <= DISC ** 2
    A = np.c_[np.ones(m.sum()), x[m], y[m]]
    v = h[m] - A @ np.linalg.lstsq(A, h[m], rcond=None)[0]
    return float(np.subtract(*np.percentile(v, [95, 5])))


def zone_of(crs):
    code = int("".join(c for c in str(crs) if c.isdigit())[-5:])
    if not (32601 <= code <= 32660 or 32701 <= code <= 32760):
        raise ValueError(f"not a UTM grid: {crs}")
    return code % 100


def main(root):
    src, work = root / "data/TerraMesh", root / WORK
    work.mkdir(exist_ok=True)
    s1_rows = json.loads((root / "data/S1_work/tiles.json").read_text())["rows"]
    md = pd.read_parquet(src / "val_metadata.parquet").set_index("zarr")
    key = lambda r: hashlib.sha256(f"idea09|S2|{r['name']}".encode()).hexdigest()

    shard_of = {r["name"]: md.loc[r["name"], "tar"] for r in s1_rows}
    dem = {}
    for shard in sorted(set(shard_of.values())):
        for name, zf in members(src / "val/DEM", shard, {n for n, s in shard_of.items() if s == shard}):
            h, _ = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float64))
            if h.shape == (FULL, FULL) and np.isfinite(h).all() and h.mean() <= MAX_HEIGHT and disc_relief(h) >= MIN_RELIEF:
                dem[name] = h
    chosen = []
    for split, want in (("test", N_TEST), ("tune", N_TUNE)):
        part = {}
        for o in ("asc", "desc"):
            seen, take = set(), []
            for n, r in sorted(enumerate(s1_rows), key=lambda q: key(q[1])):
                if r["split"] == split and r["orbit"] == o and r["name"] in dem and r["cell"] not in seen and len(take) < want:
                    seen.add(r["cell"])
                    take.append(dict(r, s1_index=n))
            if len(take) < want:
                sys.exit(f"STOP: only {len(take)} {split} {o} tiles, {want} are registered")
            part[o] = take
        chosen += [r for pair in zip(part["asc"], part["desc"]) for r in pair]  # alternating, so every prefix is balanced

    s1 = {}
    for shard in sorted({shard_of[r["name"]] for r in chosen}):
        for name, zf in members(src / "val/S1GRD", shard, {r["name"] for r in chosen if shard_of[r["name"]] == shard}):
            s, _ = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float32))
            bad = ~np.isfinite(s)
            if s.shape != (2, FULL, FULL) or bad.mean() > 0.005:
                sys.exit(f"STOP: {name} has a bad radar array, write a note before replacing it")
            for b in range(2):
                s[b][bad[b]] = np.median(s[b][~bad[b]])
            s1[name] = s
    for r in chosen:
        r["zone"] = zone_of(md.loc[r["name"], "crs"])
        r["psi"] = radar_azimuth(r["lat"], r["lon"], r["orbit"], r["zone"])

    gate = {}
    for o in ("asc", "desc"):
        d = [turn_between(fitted_azimuth(s1[r["name"]][0], dem[r["name"]]), r["psi"]) for r in chosen if r["split"] == "tune" and r["orbit"] == o]
        gate[o] = dict(n=len(d), median_difference=float(np.median(d)), quartiles=[float(q) for q in np.percentile(d, [25, 75])])
    gate["pass"] = bool(all(abs(gate[o]["median_difference"]) <= 3.0 for o in ("asc", "desc")))
    np.savez(work / "tiles.npz", s1=np.stack([s1[r["name"]] for r in chosen]), dem=np.stack([dem[r["name"]] for r in chosen]).astype(np.float32))
    (work / "tiles.json").write_text(json.dumps(chosen, indent=1))
    (work / "gate_G0.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps(gate, indent=1))
    for o in ("asc", "desc"):
        print(o, "radar direction, min / median / max:", np.percentile([r["psi"] for r in chosen if r["orbit"] == o], [0, 50, 100]).round(1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
