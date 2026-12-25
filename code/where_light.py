"""Geometry only, no image and no model: on which land does the radar stand in the upper half of the image, for map grids in use?
python where_light.py ROOT -> results/where_light.json, data/where/maps.npz.  Made after a first draft of the paper.

Zones of Equi7: src/equi7grid/data/zones of github.com/TUW-GEO/Equi7Grid (commit 269fdb6c). Land and relief: 0.25 deg cells, MOD44W and ETOPO1 from Earth Engine.
Relief = standard deviation of the 1-arc-minute heights within 5 x 5 cells of at least 60 m."""
import json, sys
from pathlib import Path
import geopandas as gp, numpy as np, shapely
from pyproj import Geod, Transformer
import s2a_common as g

root = Path(sys.argv[1]).resolve()
GEOD, R = Geod(ellps="WGS84"), 6371.0
S1 = dict(incl=98.18, turns=175, days=12, look=+1, km=475.0)
NISAR = dict(incl=98.4, turns=173, days=12, look=-1, km=650.0)  # science.nasa.gov/mission/nisar: 98.4 deg, 747 km, 12 days, left-looking; 173 orbits per cycle; middle of the swath


def to_radar(lat, orbit, incl, turns, days, look, km):
    """Direction from the ground to the satellite, clockwise from true north; formula of the supplement. nan where no orbit reaches."""
    ci, q, d, L = np.cos(np.deg2rad(incl)), days / turns, km / R, np.deg2rad(lat)
    s = np.array(L, float)
    for _ in range(400):
        c2 = np.cos(s) ** 2
        north = np.sqrt(np.maximum(c2 - ci * ci, 0)) * (1 if orbit == "asc" else -1)
        az = np.arctan2(ci - q * c2, north) + look * np.pi / 2
        s = s + 0.5 * (L - np.arcsin(np.clip(np.sin(s) * np.cos(d) + np.cos(s) * np.sin(d) * np.cos(az), -1, 1)))
    miss = np.abs(np.arcsin(np.clip(np.sin(s) * np.cos(d) + np.cos(s) * np.sin(d) * np.cos(az), -1, 1)) - L) > 1e-4
    dl = np.arctan2(np.sin(az) * np.sin(d) * np.cos(s), np.cos(d) - np.sin(s) * np.sin(L))
    back = np.arctan2(-np.sin(dl) * np.cos(s), np.cos(L) * np.sin(s) - np.sin(L) * np.cos(s) * np.cos(dl))
    return np.where(miss | (np.cos(s) ** 2 <= ci * ci), np.nan, np.rad2deg(back))


def delta_on(epsg, lat, lon, az):
    """Angle below the horizontal line on a map grid, from a step of 200 m towards the radar."""
    t = Transformer.from_crs(4326, epsg, always_xy=True)
    lo2, la2, _ = GEOD.fwd(lon, lat, np.nan_to_num(az), np.full(len(lat), 200.0))
    (x, y), (x2, y2) = t.transform(lon, lat), t.transform(lo2, la2)
    psi = np.rad2deg(np.arctan2(x2 - x, y2 - y)) % 360
    return np.where(np.isnan(az), np.nan, np.where(psi <= 180, psi - 90, 270 - psi))


z = np.load(root / "data/where/land.npz")
lat, lon = 89.875 - .25 * np.arange(720), -179.875 + .25 * np.arange(1440)
LO, LA = np.meshgrid(lon, lat)
land, hilly = z["land"] == 1, (z["land"] == 1) & (z["sd"] >= 60)
I = np.flatnonzero(land.ravel() & (np.abs(LA.ravel()) <= 80))
la, lo, w, hill = LA.ravel()[I], LO.ravel()[I], np.cos(np.deg2rad(LA.ravel()[I])), hilly.ravel()[I]
# check against the function used in all tests
a = np.array([g.radar_azimuth(x, 3.0, o, 31, 475.0) for x in (-70, -30, 0, 45, 75) for o in ("asc", "desc")])
b = np.array([to_radar(np.array([float(x)]), o, **S1)[0] % 360 for x in (-70, -30, 0, 45, 75) for o in ("asc", "desc")])
assert np.abs(g.turn_between(a, b)).max() < 0.05, (a, b)
codes, zone = dict(af=27701, an=27702, eu=27704, na=27705, oc=27706, sa=27707), np.zeros(len(I), int)
codes["as"] = 27703
for name, code in codes.items():
    poly = gp.read_parquet(root / f"data/where/{name}_zone.parquet").geometry.iloc[0]
    zone[shapely.contains_xy(poly, lo, la)] = code
utm = np.where(la >= 0, 32600, 32700) + (((lo + 180) // 6).astype(int) % 60 + 1)
grids = {"UTM": utm, "Equi7": zone, "EPSG:3035 (Europe)": np.where((la >= 34) & (la <= 72) & (lo >= -25) & (lo <= 45) & (zone == 27704), 3035, 0), "EPSG:3413 (north of 60)": np.where(la >= 60, 3413, 0), "EPSG:3031 (south of 60)": np.where(la <= -60, 3031, 0)}
out, maps = {}, dict(index=I)
for sat, par in (("Sentinel-1", S1), ("NISAR", NISAR)):
    for name, code in grids.items():
        if sat == "NISAR" and name not in ("UTM", "EPSG:3413 (north of 60)", "EPSG:3031 (south of 60)"):
            continue
        D = {}
        for o in ("asc", "desc"):
            az, d = to_radar(la, o, **par), np.full(len(I), np.nan)
            for c in np.unique(code[code > 0]):
                m = code == c
                d[m] = delta_on(int(c), la[m], lo[m], az[m])
            D[o] = d
            maps[f"{sat}|{name}|{o}"] = d.astype(np.float32)
        ok = np.isfinite(D["asc"]) & np.isfinite(D["desc"])
        if name == "UTM":
            ok &= np.abs(la) <= 60
        out[f"{sat} | {name}"] = row = dict(land_cells=int(ok.sum()))
        for what, sel in (("land", ok), ("hilly land", ok & hill)):
            share = lambda m: float(w[sel & m].sum() / w[sel].sum())
            row[what] = {**{o: dict(above=share(D[o] < 0), above_15=share(D[o] <= -15), near=share(np.abs(D[o]) < 15), below_15=share(D[o] >= 15)) for o in D},
                         "a pass above by 15 or more": share((D["asc"] <= -15) | (D["desc"] <= -15)), "a pass above by 15 to 60": share(((D["asc"] <= -15) & (D["asc"] >= -60)) | ((D["desc"] <= -15) & (D["desc"] >= -60))), "a pass above or within 15": share((D["asc"] < 15) | (D["desc"] < 15)), "a pass above": share((D["asc"] < 0) | (D["desc"] < 0)), "range": [float(np.nanmin(np.r_[D["asc"][sel], D["desc"][sel]])), float(np.nanmax(np.r_[D["asc"][sel], D["desc"][sel]]))]}
        q = row["land"]
        print(f"{sat:11s}{name:26s}" + " ".join(f"{o}: above {100 * q[o]['above']:.0f}% (15+: {100 * q[o]['above_15']:.0f}%), near {100 * q[o]['near']:.0f}% |" for o in D), f"a pass above {100 * q['a pass above']:.0f}%, by 15+ {100 * q['a pass above by 15 or more']:.0f}%", "range", np.round(q["range"]))
np.savez_compressed(root / "data/where/maps.npz", **maps)
(root / "results/where_light.json").write_text(json.dumps(out, indent=1))
