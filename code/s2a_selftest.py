"""S2a self-test on made-up data: is the geometry right, and does the analysis name known cases? No model, no project data.

python s2a_selftest.py
"""
import numpy as np
from scipy.ndimage import gaussian_filter

import s2a_common as g
from s2a_analyze import change_point, curve, decide

bad = []


def check(name, ok, info=""):
    print("PASS" if ok else "FAIL", name, info)
    if not ok:
        bad.append(name)


rng = np.random.default_rng(1)
a = rng.standard_normal((2, g.FULL, g.FULL))
check("90 deg equals np.rot90 clockwise", np.allclose(g.warp(a, 90, n=g.FULL), np.rot90(a, -1, (-2, -1)), atol=1e-6))
check("180 deg equals two flips", np.allclose(g.warp(a, 180, n=g.FULL), a[:, ::-1, ::-1], atol=1e-6))
check("square window stays inside the tile at 45 deg", (g.SIZE - 1) / 2 * g.STEP["square"] * np.sqrt(2) <= (g.FULL - 1) / 2)
check("angle sets", (len(set(g.ANGLES_B)), len(set(g.ANGLES_C))) == (40, 32))
for k in g.D4:
    check(f"undo {k}", np.array_equal(g.D4_BACK[k](g.D4[k](a)), a))

h = gaussian_filter(rng.standard_normal((g.FULL, g.FULL)), 12)
h = 60 * h / h.std()
real = np.full((2, g.FULL, g.FULL), -10.0)
o = (g.FULL - g.SIZE) // 2
for psi in (0, 60, 103, 180, 257, 300):
    s = g.radar_image(h, real, psi, 1.0, 5)
    e = g.turn_between(g.fitted_azimuth(s[0], h[o:-o, o:-o]), psi)
    check(f"made image is lit from {psi}", abs(e) <= 8, f"error {e:.1f} deg")
flat = np.zeros((g.FULL, g.FULL))
check("flat ground gives the same picture at every angle", np.allclose(g.radar_image(flat, real, 30, 1.0, 5), g.radar_image(flat, real, 257, 1.0, 5), atol=1e-6))
y, x = np.mgrid[:g.SIZE, :g.SIZE] - (g.SIZE - 1) / 2
disc = x * x + y * y <= g.DISC ** 2
c = [(g.radar_image(h, real, p, 1.0, 5)[0] - g.radar_image(h, real, p, 1.0, 5, pad="edge")[0])[disc] for p in (0, 45, 257)]
check("what lies outside the real tile does not reach the scored disc", max(np.ptp(q) for q in c) < 1e-6, f"{max(np.ptp(q) for q in c):.1e} dB")
big = np.pad(g.radar_image(h, real, 257, 1.0, 5), ((0, 0), (o, o), (o, o)), mode="reflect")
for th in (30, 140):
    m = slice(40, -40)
    e = g.turn_between(g.fitted_azimuth(g.view(big, th, "square")[0][m, m], g.view(h[None], th, "square", image=False)[0][m, m]), 257 + th)
    check(f"turning by {th} moves the light by {th}", abs(e) <= 8, f"error {e:.1f} deg")
for lat in (-50, 0, 50):
    up, down = g.radar_azimuth(lat, 9.0, "asc", 32), g.radar_azimuth(lat, 9.0, "desc", 32)
    check(f"orbit at latitude {lat}", 240 < up < 270 and abs(up + down - 360) < 1e-6, f"asc {up:.1f} desc {down:.1f}")
check("grid convergence", abs(g.radar_azimuth(50, 12.0, "asc", 32) - g.radar_azimuth(50, 9.0, "asc", 32) + 2.3) < 0.1)

ang, n = np.array(g.ANGLES_B), 120
d, cells = np.array([g.delta_of(p) for p in ang]), np.arange(n)
null = rng.uniform(-0.3, 0.3, (n, len(ang)))
sign = np.where(rng.random((n, len(ang))) < 1 / (1 + np.exp(-0.8 * (d - 2))), 1, -1)
weak = rng.uniform(-0.3, 0.3, (n, len(ang)))
cases = {"SOUTH": 0.9 * sign, "LOCAL": np.where(np.abs(d) > 50, weak, 0.9 * sign), "CONTEXT-V": np.where(np.abs(d) > 60, 0.9, 0.9 * sign), "MIXED": weak}
for want, R in cases.items():
    c = curve(R, null, ang, cells)
    check(f"curve {want}", c["label"] == want, c["label"])
    if want == "SOUTH":
        check("change point 2 deg", all(abs(p["d0"] - 2) < 1.5 for p in c["change_point"].values()), str(c["change_point"]))
check("verdict text", decide(True, {"asc": "SOUTH", "desc": "SOUTH"}, "SOUTH", True).startswith("SOUTH") and decide(True, {"asc": "SOUTH", "desc": "LOCAL"}, None, True).startswith("NO CLAIM"))
print("SELF-TEST", "FAILED: " + ", ".join(bad) if bad else "PASSED")
raise SystemExit(bool(bad))
