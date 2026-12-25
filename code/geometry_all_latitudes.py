"""Geometry only: is the light of Sentinel-1 ever above the horizontal line of a north-up (UTM) image? python geometry_all_latitudes.py ROOT -> results/geometry.json"""
import json, sys
from pathlib import Path
import numpy as np
import s2a_common as g
v = {}
for lat in range(-80, 81, 2):
    v[lat] = [g.delta_of(g.radar_azimuth(lat, 3 + dl, o, 31, km)) for dl in (-3, 0, 3) for o in ("asc", "desc") for km in (350, 475, 600)]
out = dict(latitudes=[-80, 80], smallest=min(min(x) for x in v.values()), largest=max(max(x) for x in v.values()), always_below=all(min(x) > 0 for x in v.values()))
Path(sys.argv[1], "results/geometry.json").write_text(json.dumps(out, indent=1))
print(out)
