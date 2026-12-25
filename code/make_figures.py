"""Figures of the paper. Every number is read from the result files or counted from stored answers; no model, nothing typed in by hand.
python make_figures.py ROOT [OUT] -> OUT (default ROOT/figures)/fig_a_place.*, fig_b_angle.*, fig_c_regimes.*, fig_d_grid.*, fig_d_table.csv"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import s2a_common as g, s2b2, s3
from s9_scenes import REGIONS as REGIONS9

root = Path(sys.argv[1]).resolve()
R, F, L = root / "results", Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else root / "figures", lambda n: json.loads((root / "results" / n).read_text())
INK, GREY, GRID, C1, C2, C3 = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 8, "axes.edgecolor": GREY, "axes.linewidth": .6, "axes.labelcolor": INK, "text.color": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "xtick.major.width": .6, "ytick.major.width": .6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})
NAMES, CELLN = dict(YUKON="Yukon", ICELAND="Iceland", KAMCHATKA="Kamchatka"), {"asc utm": "ascending, UTM", "desc utm": "descending, UTM", "asc equi7": "ascending, Equi7", "desc equi7": "descending, Equi7"}


def save(fig, name):
    for e in ("pdf", "png"):
        fig.savefig(F / f"{name}.{e}", dpi=220, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def flat(a):
    n = a.shape[-1]
    y, x = np.mgrid[:n, :n]
    A = np.c_[np.ones(n * n), x.ravel(), y.ravel()]
    return a - (A @ np.linalg.lstsq(A, a.ravel().astype(float), rcond=None)[0]).reshape(n, n)


PLACE = {}  # the place of fig_a, for the graphical abstract


def fig_a():
    """The Yukon place whose r on UTM, on Equi7 and after the repair is nearest to the three medians: a rule, not a choice by eye."""
    T = {t["n"]: t for t in s3.real_places(root)}
    old, new, sc = {}, {}, g.Scorer("all")
    for f in (root / "data/S2b3_work/pred").glob("g????.npz"):
        z = np.load(f)
        p = z["pred"]
        old.update({int(i): p[:, j] for j, i in enumerate(z["ids"])})
    for f in (root / "data/S3_work/repair").glob("g????.npz"):
        z = np.load(f)
        if "pred asc equi7" in z.files:
            new.update({int(i): z["pred asc equi7"][j] for j, i in enumerate(z["ids"])})
    ids = [n for n, t in T.items() if t["region"] == "YUKON"]
    maps = lambda n: (old[n][s2b2.CELLS.index("asc utm")], old[n][s2b2.CELLS.index("asc equi7")], new[n])
    true = lambda n: (g.pool(T[n]["cell"]["asc utm"][1]), g.pool(T[n]["cell"]["asc equi7"][1]))
    r = np.array([[sc(m, true(n)[k])[0] for m, k in zip(maps(n), (0, 1, 1))] for n in ids])
    pick = ids[int(np.argmin(np.abs(r - np.median(r, 0)).sum(1)))]
    t, m, h, q = T[pick], maps(pick), true(pick), r[ids.index(pick)]
    PLACE.update(cell=t["cell"], psi=t["psi"], maps=m)
    v = np.percentile(np.abs(flat(h[0])), 99)
    fig = plt.figure(figsize=(5.6, 3.05))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, .06], wspace=.08, hspace=.5)
    for k, (cell, psi) in enumerate((("asc utm", t["psi"]["asc utm"]), ("asc equi7", t["psi"]["asc equi7"]))):
        show = [("Radar image (VV)", t["cell"][cell][0][0], None), ("True relief", flat(h[k]), None), ("TerraMind", flat(m[k]), q[k])] + ([("TerraMind, repaired", flat(m[2]), q[2])] if k else [])
        for c, (title, a, rr) in enumerate(show):
            ax = fig.add_subplot(gs[k, c])
            if c == 0:
                ax.imshow(a, cmap="gray", vmin=np.percentile(a, 2), vmax=np.percentile(a, 98))
                s, co = np.sin(np.deg2rad(psi)), -np.cos(np.deg2rad(psi))
                n = a.shape[0]
                ax.annotate("", (n / 2 + s * n * .17, n / 2 + co * n * .17), (n / 2 + s * n * .46, n / 2 + co * n * .46), arrowprops=dict(arrowstyle="-|>", color=C2, lw=2, shrinkA=0, shrinkB=0))
                ax.set_ylabel(["UTM grid", "Equi7 grid"][k], fontsize=9)
                ax.set_xlabel(f"$\\delta$ = {g.delta_of(psi):+.0f}°".replace("-", "−"), color=GREY)
            else:
                im = ax.imshow(a, cmap="RdBu_r", vmin=-v, vmax=v)
                if rr is not None:
                    ax.set_xlabel(f"r = {rr:+.2f}".replace("-", "−"), color=GREY)
            if k == 0 or c == 3:
                ax.set_title(title, fontsize=8.5)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 4]))
    cb.set_label("height above the plane (m)")
    cb.outline.set_visible(False)
    save(fig, "fig_a_place")
    print("a: place", pick, t["lat"], t["lon"], "r", q.round(3), "medians", np.median(r, 0).round(3))


def fig_b():
    """Share right against the angle of the light, arm B of S2r: every image is turned to all 24 directions. S2a (no verdict) is not drawn."""
    B = L("verdict_S2r.json")["arms"]["B"]
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.6), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, side, title in zip(axs, "EW", ("Light from the right side", "Light from the left side")):
        ax.axvspan(-60, -15, color="#f3f3f3", lw=0), ax.axvspan(15, 60, color="#f3f3f3", lw=0)
        ax.axhline(50, color=GREY, lw=.7, ls=(0, (3, 3))), ax.axvline(0, color=GREY, lw=.7)
        for (name, st, o), col, mk in zip((("new ground, ascending", "F", "asc"), ("known ground, ascending", "D", "asc"), ("new ground, descending", "F", "desc"), ("known ground, descending", "D", "desc")), (C1, C1, C2, C2), "ooss"):
            pts = []
            for p in g.COARSE:
                if (90 - 90 <= p <= 180) if side == "E" else (p >= 180 or p == 0):
                    use = [B[st][o][f"{p:g}"]]
                    d = p - 90 if side == "E" else 270 - (p if p else 360)
                    pts.append((d, 100 * np.mean([u["share_right"] for u in use]), 100 * np.mean([u["ci"][0] for u in use]), 100 * np.mean([u["ci"][1] for u in use])))
            d, m, lo, hi = np.array(sorted(pts)).T
            if st == "F":
                ax.vlines(d, lo, hi, color=col, lw=.8, alpha=.45)
            ax.plot(d, m, color=col, lw=1.6 if st == "F" else 1, ls="-" if st == "F" else (0, (3, 1.5)), marker=mk, ms=4.2 if st == "F" else 3.4, mfc=col if st == "F" else "white", mec="white" if st == "F" else col, mew=.7, label=name, zorder=3)
        ax.set_title(title, fontsize=8.5), ax.set_xlim(-93, 93), ax.set_xticks(range(-90, 91, 30)), ax.set_ylim(-3, 103), ax.set_yticks(range(0, 101, 25))
        ax.set_xticklabels([f"{abs(v)}°" for v in range(-90, 91, 30)]), ax.grid(axis="y", color=GRID, lw=.5), ax.set_axisbelow(True)
        ax.set_xlabel("above the line     |     below the line")
    axs[0].set_ylabel("images with the right sign (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="lower center", ncol=2, handlelength=2.4, bbox_to_anchor=(.5, -.2))
    fig.text(.5, -.225, "Angle of the light to the horizontal line of the image. Thin bars: pointwise 97.5% intervals (new ground).", ha="center", va="top", fontsize=7.5, color=GREY)
    axs[1].text(-37.5, 96, "range of\nthe claim", ha="center", va="top", color=GREY, fontsize=7), axs[1].text(37.5, 4, "range of\nthe claim", ha="center", va="bottom", color=GREY, fontsize=7)
    save(fig, "fig_b_angle")


def fig_c():
    """Rows: the U-Net from zero and the head on the frozen encoder. Columns: what the training images looked like."""
    data = (("U-Net from zero", L("verdict_S3_A.json")), ("Head on\nCopernicus-FM", L("verdict_S3_B.json")))
    arms = (("asis", "As they are"), ("ew", "East-west\nmirror"), ("all8", "All mirrors\nand turns"), ("light", "The same, plus\nradar direction"), ("light_wrong", "Told the opposite\ndirection"))
    fig, axs = plt.subplots(2, 5, figsize=(5.7, 4.5), sharey=True, sharex=True, gridspec_kw=dict(wspace=.12, hspace=.32))
    for row, (net, V) in zip(axs, data):
        for ax, (a, title) in zip(row, arms):
            if net == "U-Net from zero":
                ax.set_title(title, fontsize=8)
            if a not in V["mirrored"]:
                ax.text(1.5, 50, "not run", ha="center", va="center", color=GREY, fontsize=8)
                ax.tick_params(length=0, labelbottom=False), [sp.set_visible(False) for sp in ax.spines.values()]
                continue
            ax.axhline(50, color=GREY, lw=.7, ls=(0, (3, 3)))
            for k, c in enumerate("OENR"):
                for o, col, mk, dx in (("asc", C1, "o", -.14), ("desc", C2, "s", .14)):
                    v = V["mirrored"][a][o][c]
                    ax.vlines(k + dx, 100 * v["ci"][0], 100 * v["ci"][1], color=col, lw=1, alpha=.5)
                    ax.plot([k + dx] * 3, [100 * s[o][c][0] for s in V["seeds"][a]], ls="", marker="_", ms=9, mew=1, color=INK, alpha=.75, zorder=4)
                    ax.plot(k + dx, 100 * v["share_right"], marker=mk, ms=5.5, color=col, mec="white", mew=.7, zorder=3, clip_on=False)
            q = [V["mirrored"][a][o][c] for o in s3.PASSES for c in "OENR"]
            ax.text(.5, -.05 if row is axs[0] else -.2, f"|r| {np.mean([abs(v['median_r']) for v in q]):.2f}, size {np.mean([v['spread'] for v in q]):.2f}", transform=ax.transAxes, ha="center", va="top", color=GREY, fontsize=7.5)
            ax.set_xticks(range(4)), ax.set_xticklabels(list("OENR")), ax.set_xlim(-.55, 3.55), ax.set_ylim(-4, 104), ax.set_yticks(range(0, 101, 25))
            ax.grid(axis="y", color=GRID, lw=.5), ax.set_axisbelow(True), ax.tick_params(axis="x", labelsize=8, length=0)
        row[0].set_ylabel(f"{net}\nright sign (%)")
    fig.legend(handles=[Line2D([], [], color=C1, marker="o", ls="", ms=5.5, label="ascending"), Line2D([], [], color=C2, marker="s", ls="", ms=5.5, label="descending"), Line2D([], [], color=INK, marker="_", ls="", ms=9, label="each of three seeds"), Line2D([], [], color=C1, lw=1, alpha=.5, label="97.5% interval")],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.06), fontsize=7.5)
    save(fig, "fig_c_regimes")


def fig_d():
    M, Q, V, W, X = L("verdict_S2b3.json")["regions"], L("verdict_S3_repair.json")["cells"], L("verdict_S3_A.json")["real"], L("verdict_S3_B.json")["real"], L("verdict_S5_B.json")["real"]
    LONG, N7, D7, H8 = L("verdict_S5_A.json")["real"], L("verdict_S7.json")["ns"]["real"], L("verdict_S7.json")["light0"]["real"], L("verdict_S8_half8.json")["real"]
    order, lines, T = ["asc utm", "desc utm", "asc equi7", "desc equi7"], [], s3.real_places(root)
    cols = (("TerraMind", "as it\nis", None, None), ("TerraMind", "re-\npaired", None, None), ("U-Net from zero", "as they\nare", V, "asis"), ("U-Net from zero", "mirr.\nN–S", N7, "ns"), ("U-Net from zero", "lower\nhalf", H8, "half8"), ("U-Net from zero", "all\nturns", V, "all8"), ("U-Net from zero", "same,\n4×", LONG, "all8"), ("U-Net from zero", "turns\n+ dir.", V, "light"), ("U-Net from zero", "as is\n+ dir.", D7, "light"),
            ("Head on Copernicus-FM", "as they\nare", W, "asis"), ("Head on Copernicus-FM", "all\nturns", W, "all8"), ("Head on Copernicus-FM", "turns\n+ dir.", W, "light"),
            ("Head on SSL4EO-S12", "as they\nare", X, "asis"), ("Head on SSL4EO-S12", "all\nturns", X, "all8"))
    for r in s2b2.BOXES:
        for c in order:
            fix = Q.get(f"{r} {c}")
            lines.append([NAMES[r], CELLN[c], np.median([g.delta_of(t["psi"][c]) for t in T if t["region"] == r]), M[r]["cells"][c]["share_right"], fix["share_right"] if fix else None] + [S[a][r][c]["share_right"] for _, _, S, a in cols[2:]])
    with open(F / "fig_d_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "pass and grid", "light below the line (deg)"] + [f"{a}, {b}".replace("-\n", "").replace("\n", " ") for a, b, _, _ in cols] + ["U-Net from zero, east-west mirror"])
        w.writerows([[*v[:2], f"{v[2]:.1f}", *("" if x is None else f"{100 * x:.1f}" for x in v[3:]), f"{100 * V['ew'][r][c]['share_right']:.1f}"] for v, (r, c) in zip(lines, [(r, c) for r in s2b2.BOXES for c in order])])
    fig, ax = plt.subplots(figsize=(7.1, 4.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#f3b9b9", "#efefef", "#b6d5f8", "#257de0"])
    at = [0, 1, 2.3, 3.3, 4.3, 5.3, 6.3, 7.3, 8.3, 9.6, 10.6, 11.6, 13.4, 14.4]
    s2b2_cells = [(r, c) for r in s2b2.BOXES for c in order]
    for i, v in enumerate(lines):
        y = i + .35 * (i // 4)
        ax.text(-4.35, y, v[1].replace("ending", "."), va="center", fontsize=7.8)
        ax.text(-.62, y, f"{v[2]:+.0f}°".replace("-", "−"), va="center", ha="right", fontsize=7.8, color=INK if v[2] > 0 else "#b02a2b", fontweight="normal" if v[2] > 0 else "bold")
        if i % 4 == 0:
            ax.text(-7.3, y, v[0], va="center", fontsize=8.5, fontweight="bold")
        for k, x in zip(at, v[3:]):
            if x is None:
                ax.text(k, y, "–", ha="center", va="center", fontsize=8, color="#8a8a8a")
                continue
            ax.add_patch(plt.Rectangle((k - .47, y - .44), .94, .88, color=cmap(x), lw=0))
            net, arm = cols[at.index(k)][2:]
            say = (net[arm][s2b2_cells[i][0]][s2b2_cells[i][1]] if net else M[s2b2_cells[i][0]]["cells"][s2b2_cells[i][1]] if k == 0 else Q[" ".join(s2b2_cells[i])])["label"] if k != 1 or v[4] is not None else "right"
            ax.text(k, y, f"{100 * x:.0f}" + {"no relief found": "$^{n}$", "unclear": "$^{u}$", "no side taken": "$^{s}$"}.get(say, ""), ha="center", va="center", fontsize=8, color="white" if x > .87 or x < .1 else INK)
    for k, (_, h, _, _) in zip(at, cols):
        ax.text(k, -.72, h, ha="center", va="bottom", fontsize=6.7)
    for lo, hi, h in ((0, 1, "TerraMind"), (2.3, 8.3, "U-Net from zero"), (9.6, 11.6, "Head on Copernicus-FM"), (13.4, 14.4, "Head on SSL4EO-S12")):
        ax.text((lo + hi) / 2, -2.35, h.replace("Head on ", "Head on\n"), ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.plot([lo - .45, hi + .45], [-2.2, -2.2], color=GREY, lw=.6)
    ax.text(-.62, -.72, "$\\delta$", ha="right", va="bottom", fontsize=7.4)
    ax.set_xlim(-7.35, 15.05), ax.set_ylim(12.4, -4.2), ax.axis("off")
    ax.text(-7.3, 12.35, "–: the rule changes nothing. n: no relief found, u: unclear; all others are labelled right or inverted.", fontsize=7.5, color=GREY, va="top")
    save(fig, "fig_d_grid")


def fig_0():
    """The two angles, and where the radar stands around the image in Yukon (medians over the places)."""
    T = [t for t in s3.real_places(root) if t["region"] == "YUKON"]
    fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.35), gridspec_kw=dict(wspace=.04))
    way = lambda psi: (np.sin(np.deg2rad(psi)), np.cos(np.deg2rad(psi)))
    for ax, title in zip(axs, ("(a) Angles", "(b) UTM grid", "(c) Equi7 grid")):
        ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fc="#f3f3f3", ec=GREY, lw=.8))
        ax.plot([-2.05, 2.05], [0, 0], color=INK, lw=.8, ls=(0, (4, 3)))
        ax.set_title(title, fontsize=8.5, pad=4), ax.set_xlim(-2.2, 2.2), ax.set_ylim(-2.3, 2.0), ax.set_aspect("equal"), ax.axis("off")
    ax, psi = axs[0], 118.0
    x, y = way(psi)
    ax.annotate("", (0, 0), (x * 1.75, y * 1.75), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, shrinkA=0, shrinkB=0))
    ax.plot(x * 1.88, y * 1.88, "s", color=INK, ms=5), ax.text(x * 1.88, y * 1.88 - .2, "radar", ha="center", va="top", fontsize=8)
    ax.plot([0, 0], [0, 1.45], color=GREY, lw=.8)
    ax.text(0, 1.5, "upper edge", ha="center", va="bottom", fontsize=7.5, color=GREY)
    a = np.linspace(0, psi, 60)
    ax.plot(.62 * np.sin(np.deg2rad(a)), .62 * np.cos(np.deg2rad(a)), color=C1, lw=1.4), ax.text(.52, .52, "$\\psi$", color=C1, fontsize=11, ha="left", va="bottom")
    a = np.linspace(90, psi, 30)
    ax.plot(1.3 * np.sin(np.deg2rad(a)), 1.3 * np.cos(np.deg2rad(a)), color=C2, lw=1.4), ax.text(1.42, -.3, "$\\delta$", color=C2, fontsize=11, ha="left", va="center")
    ax.text(-2.05, .08, "horizontal line", ha="left", va="bottom", fontsize=7, color=GREY)
    for ax, kind in zip(axs[1:], ("utm", "equi7")):
        for o, col, name in (("asc", C1, "ascending"), ("desc", C2, "descending")):
            psi = np.median([t["psi"][f"{o} {kind}"] for t in T])
            d, (x, y) = g.delta_of(psi), way(psi)
            ax.annotate("", (x * .4, y * .4), (x * 1.7, y * 1.7), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, shrinkA=0, shrinkB=0))
            flat_ = abs(d) < 20
            ax.text(np.sign(x) * 1.25 if flat_ else np.clip(x * 1.75, -1.35, 1.35), -1.12 if flat_ else y * 1.75 + (-.16 if y < 0 else .16), f"{name}\n$\\delta$ = {d:+.0f}°".replace("-", "−"), ha="center", va="top" if y < 0 else "bottom", fontsize=7.5)
    save(fig, "fig_0_light")


def fig_e():
    """Where on land the radar stands above the line on Equi7. Geometry only (code/where_light.py)."""
    z = np.load(root / "data/where/maps.npz")
    fig, axs = plt.subplots(2, 1, figsize=(5.6, 4.9), gridspec_kw=dict(hspace=.12))
    cmap, norm = matplotlib.colors.ListedColormap(["#dc3c3d", "#f3b9b9", "#d9d9d9", "#9dc8f7", "#257de0"]), matplotlib.colors.BoundaryNorm([-91, -15, 0, 0.0001, 15, 91], 5)
    del cmap, norm
    kinds = (("−90° to −15°", "#dc3c3d", lambda d: d <= -15), ("−15° to 0°", "#f3b3a6", lambda d: (d > -15) & (d < 0)), ("0° to 15°", "#cfe0f3", lambda d: (d >= 0) & (d < 15)), ("15° to 90°", "#5b9ee6", lambda d: d >= 15))
    for ax, o, title in zip(axs, ("asc", "desc"), ("Ascending passes", "Descending passes")):
        im = np.ones((720 * 1440, 3))
        d = z[f"Sentinel-1|Equi7|{o}"]
        for _, col, f in kinds:
            im[z["index"][f(d)]] = matplotlib.colors.to_rgb(col)
        ax.imshow(im.reshape(720, 1440, 3), extent=(-180, 180, -90, 90), interpolation="nearest", aspect=1.35)
        for (lo, la), n, bad, at in (((-139, 64.8), "Yukon", "asc", (-152, 40)), ((-18.8, 65.8), "Iceland", "asc", (-36, 47)), ((158, 55.2), "Kamchatka", "desc", (150, 21))):
            if bad != o:
                continue
            ax.plot(lo, la, marker="o", ms=6.5, mfc="none", mec=INK, mew=1.2), ax.annotate(n, (lo, la), at, ha="center", va="center", fontsize=7.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.7, shrinkA=0, shrinkB=4))
        far = [p for p in L("verdict_S9.json")["places"]]
        up = {r: v[5] for r, v in REGIONS9.items()}
        for r in up:
            if up[r] == o:
                ax.plot(np.mean([p["lon"] for p in far if p["region"] == r]), np.mean([p["lat"] for p in far if p["region"] == r]), marker="D", ms=4.2, mfc=INK, mec="white", mew=.7)
        ax.set_xlim(-180, 180), ax.set_ylim(-58, 84), ax.set_xticks([]), ax.set_yticks([]), ax.set_title(title, fontsize=8.5, loc="left", pad=3)
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color(GRID)
    fig.legend(handles=[Line2D([], [], marker="s", ls="", ms=8, color=c, label=n) for n, c, _ in kinds], loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, .032), handletextpad=.3, columnspacing=1.4,
               title="Angle of the light below the horizontal line (negative: above it)", title_fontsize=7.5)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=6, mfc="none", mec=INK, label="inverted, first test"), Line2D([], [], marker="D", ls="", ms=4.2, mfc=INK, mec="white", mew=.7, label="inverted, independent scenes")], loc="lower center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(.5, -.005), handletextpad=.3, columnspacing=1.4)
    save(fig, "fig_e_where")


def fig_g():
    """Graphical abstract, 13 x 5 cm: the scene of fig_a, radar image and answer of TerraMind, on both grids and repaired."""
    cells, psi, m = PLACE["cell"], PLACE["psi"], PLACE["maps"]
    v = np.percentile(np.abs(flat(m[0])), 99.5)
    fig = plt.figure(figsize=(13 / 2.54, 5.2 / 2.54))
    side, top = .172, .27  # of the width and of the height
    for x, cell, a, title, sub, col in ((.012, "asc utm", m[0], "Radar in the lower half", "the ridge stays a ridge", "#1c5fae"), (.395, "asc equi7", m[1], "Radar in the upper half", "the ridge becomes a valley", "#b02a2b"),
                                        (.79, None, m[2], "Mirror, run, mirror back", "the ridge is back", "#1c5fae")):
        if cell:
            ax = fig.add_axes((x, top, side, side * 13 / 5.2))
            im, n = cells[cell][0][0], cells[cell][0][0].shape[0]
            ax.imshow(im, cmap="gray", vmin=np.percentile(im, 2), vmax=np.percentile(im, 98))
            s, co = np.sin(np.deg2rad(psi[cell])), -np.cos(np.deg2rad(psi[cell]))
            ax.annotate("", (n / 2 + s * n * .13, n / 2 + co * n * .13), (n / 2 + s * n * .47, n / 2 + co * n * .47), arrowprops=dict(arrowstyle="-|>", color=C2, lw=2.2, shrinkA=0, shrinkB=0))
            ax.axhline(n / 2, color="white", lw=.7, ls=(0, (4, 3)))
            ax.axis("off")
        at = x + (side + .014 if cell else 0)
        ax = fig.add_axes((at, top, side, side * 13 / 5.2))
        ax.imshow(flat(a), cmap="RdBu_r", vmin=-v, vmax=v), ax.axis("off")
        mid = (x + at + side) / 2
        fig.text(mid, .925, title, ha="center", va="center", fontsize=7.6, fontweight="bold")
        fig.text(mid, .81, "same scene, map grid " + dict([("asc utm", "UTM"), ("asc equi7", "Equi7")])[cell] if cell else "no training needed", ha="center", va="center", fontsize=7, color=GREY)
        fig.text(mid, .165, sub, ha="center", va="center", fontsize=8, color=col, fontweight="bold")
    fig.text(.5, .045, "Radar image and heights generated by TerraMind (red: high, blue: low). Arrow: direction in which the radar illuminates the ground.", ha="center", va="center", fontsize=5.8, color=GREY)
    for e in ("pdf", "png"):
        fig.savefig(F / f"graphical_abstract.{e}", dpi=600)
    plt.close(fig)


for f in (fig_0, fig_a, fig_b, fig_c, fig_d, fig_e, fig_g):
    f()
print("saved in", F)
