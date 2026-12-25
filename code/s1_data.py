"""S1 step 1: pick the tiles and build the arrays. No model is loaded here.

python s1_data.py ROOT        ROOT holds data/TerraMesh (val/S1GRD, val/DEM, val_metadata.parquet)
Writes ROOT/data/S1_work/tiles.npz, tiles.json and gate_D1.json.
"""
import hashlib, io, json, re, sys, tarfile, zipfile
from itertools import product
from math import ceil
from pathlib import Path

import numcodecs
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

CROP, MAX_LAT, MAX_CELLS, MIN_CELLS = 224, 60.0, 200, 60
WORK = "data/S1_work"
THRESHOLDS = (100.0, 60.0, 40.0)
ID_RE = re.compile(r"S1[A-D]_IW_GRDH_1SDV_(\d{8})T(\d{2})(\d{2})(\d{2})")


def read_array(zf, name):
    """Minimal zarr v2 reader, so that no old zarr version is needed."""
    meta = json.loads(zf.read(f"{name}/.zarray"))
    dtype, shape, chunks = np.dtype(meta["dtype"]), meta["shape"], meta["chunks"]
    codec = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None
    filters = [numcodecs.get_codec(f) for f in (meta.get("filters") or [])]
    sep, names = meta.get("dimension_separator", "."), set(zf.namelist())
    out = np.zeros(shape, dtype)
    if dtype.kind == "f":
        out[...] = np.nan  # a chunk that is absent stays NaN and the tile is dropped later
    for idx in product(*[range(ceil(s / c)) for s, c in zip(shape, chunks)]):
        key = f"{name}/" + (sep.join(map(str, idx)) if idx else "0")
        if key not in names:
            if dtype.kind != "f":
                raise KeyError(f"missing chunk {key}")
            continue
        buf = zf.read(key)
        if codec is not None:
            buf = codec.decode(buf)
        for f in reversed(filters):
            buf = f.decode(buf)
        raw = np.asarray(buf, object) if dtype.kind == "O" else np.frombuffer(bytes(buf), dtype)
        chunk = raw.reshape(chunks, order=meta["order"])
        dst = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(idx, chunks, shape))
        out[dst] = chunk[tuple(slice(0, d.stop - d.start) for d in dst)]
    return out


def north_up(zf, a):
    """Row 0 north, column 0 west. Returns the array and whether anything had to be flipped."""
    y, x = read_array(zf, "y"), read_array(zf, "x")
    fy, fx = bool(y[0] < y[-1]), bool(x[0] > x[-1])
    if fy:
        a = a[..., ::-1, :]
    if fx:
        a = a[..., ::-1]
    return a.copy(), fy or fx


def crop(a):
    o = (a.shape[-1] - CROP) // 2
    return a[..., o:o + CROP, o:o + CROP]


def detrend(h):
    n = h.shape[-1]
    yy, xx = np.mgrid[:n, :n] / n - 0.5
    A = np.c_[np.ones(n * n), xx.ravel(), yy.ravel()]
    return h - (A @ np.linalg.lstsq(A, h.ravel(), rcond=None)[0]).reshape(h.shape)


def orbit(product_id, lon):
    m = ID_RE.match(str(product_id))
    if not m:
        return None
    hour = (int(m[2]) + int(m[3]) / 60 + int(m[4]) / 3600 + lon / 15) % 24
    return "asc" if 14 <= hour < 22 else "desc" if 2 <= hour < 10 else None


def cell_of(lat, lon):
    return f"{int(np.floor(lat * 10))}_{int(np.floor(lon * 10))}"


def digest(cell):
    return int(hashlib.sha256(f"idea09|{cell}".encode()).hexdigest(), 16)


def members(folder, shard, wanted):
    with tarfile.open(folder / shard, "r:") as tar:
        for m in tar:
            name = Path(m.name).name
            if name in wanted:
                yield name, zipfile.ZipFile(io.BytesIO(tar.extractfile(m).read()))


def main(root):
    src, work = root / "data/TerraMesh", root / WORK
    work.mkdir(exist_ok=True)
    md = pd.read_parquet(src / "val_metadata.parquet")
    md = md[md["tar"].str.startswith("ssl4eos12")].copy()
    log = {"ssl4eo_tiles": len(md)}
    md["orbit"] = [orbit(p, lo) for p, lo in zip(md["S1_product_id"], md["center_lon"])]
    md = md[md["orbit"].notna() & (md["center_lat"].abs() <= MAX_LAT)]
    md["cell"] = [cell_of(a, o) for a, o in zip(md["center_lat"], md["center_lon"])]
    md = md.set_index("zarr")
    log["after_orbit_and_latitude"] = len(md)

    dem, relief, flipped = {}, {}, 0
    for shard, part in md.groupby("tar"):
        for name, zf in members(src / "val/DEM", shard, set(part.index)):
            h, f = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float64))
            flipped += f
            h = crop(h)
            if not np.isfinite(h).all() or (h == 0).mean() > 0.20:
                continue
            p5, p95 = np.percentile(detrend(h), [5, 95])
            relief[name] = p95 - p5
            if relief[name] >= THRESHOLDS[-1]:
                dem[name] = h.astype(np.float32)
    md["relief"] = pd.Series(relief)
    md["split"] = ["tune" if digest(c) % 5 == 0 else "test" for c in md["cell"]]
    for thr in THRESHOLDS:
        keep = md[md["relief"] >= thr]
        n_cells = keep.loc[keep["split"] == "test", "cell"].nunique()
        if n_cells >= MIN_CELLS:
            break
    log.update(dem_valid=len(relief), dem_flipped=flipped, threshold_m=thr, tiles_over_threshold=len(keep), test_cells=int(n_cells))
    chosen = sorted(keep.loc[keep["split"] == "test", "cell"].unique(), key=digest)[:MAX_CELLS]
    keep = keep[(keep["split"] == "tune") | keep["cell"].isin(chosen)]

    rows, S1, H, wrong_id, bad_s1 = [], [], [], 0, 0
    for shard, part in keep.groupby("tar"):
        for name, zf in members(src / "val/S1GRD", shard, set(part.index)):
            r = part.loc[name]
            fid = str(np.ravel(read_array(zf, "file_id"))[0])
            if fid[:60] != str(r["S1_product_id"])[:60]:
                wrong_id += 1
                continue
            s, _ = north_up(zf, read_array(zf, "bands").squeeze().astype(np.float32))
            s = crop(s)
            bad = ~np.isfinite(s)
            if s.shape[0] != 2 or bad.mean() > 0.001:
                bad_s1 += 1
                continue
            for b in range(2):
                s[b][bad[b]] = np.median(s[b][~bad[b]])
            rows.append(dict(name=name, sample_id=r["sample_id"], place=r["sample_id"].split("_")[0], cell=r["cell"], split=r["split"],
                             orbit=r["orbit"], lat=float(r["center_lat"]), lon=float(r["center_lon"]), relief=float(r["relief"]), product=fid))
            S1.append(s)
            H.append(dem[name])
    log.update(id_mismatch=wrong_id, bad_s1=bad_s1, tiles=len(rows))
    if wrong_id > 0.05 * len(keep):
        sys.exit(f"STOP: {wrong_id} of {len(keep)} product ids do not match the metadata")

    # Gate D1: brightness against the east-west slope. West-facing ground rises to the east.
    corr = []
    for s, h in zip(S1, H):
        gx = np.gradient(uniform_filter(h.astype(np.float64), 5), axis=1)
        corr.append(float(np.corrcoef(uniform_filter(s[0].astype(np.float64), 5).ravel(), gx.ravel())[0, 1]))
    for r, c in zip(rows, corr):
        r["d1"] = c
    gate = {}
    for o, sign in (("asc", 1), ("desc", -1)):
        c = np.array([r["d1"] for r in rows if r["orbit"] == o])
        gate[o] = dict(n=len(c), median=float(np.median(c)), expected_sign_share=float((sign * c > 0).mean()))
    gate["pass"] = bool(gate["asc"]["median"] > 0 > gate["desc"]["median"] and min(gate[o]["expected_sign_share"] for o in ("asc", "desc")) >= 0.70)

    for sp in ("tune", "test"):
        for o in ("asc", "desc"):
            sel = [r for r in rows if r["split"] == sp and r["orbit"] == o]
            log[f"{sp}_{o}"] = dict(tiles=len(sel), cells=len({r["cell"] for r in sel}))
    np.savez(work / "tiles.npz", s1=np.stack(S1), dem=np.stack(H))
    (work / "tiles.json").write_text(json.dumps(dict(log=log, rows=rows), indent=1))
    (work / "gate_D1.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps(log, indent=1), "\nD1", json.dumps(gate, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
