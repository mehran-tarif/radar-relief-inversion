"""POST HOC, no model: two looks at the stored answers of S2a, made after its verdict. No rule, no claim, the verdict stays NO VERDICT.
usage: python s2a_posthoc_controls.py ROOT -> results/posthoc/controls_S2a.json

1. Control I1: one against two interpolations, 230 images. I1 = the image turned by 22.5 deg and back (two interpolations), at its natural direction.
   Once = arm B (one interpolation) at the one of its 40 directions that is nearest to the natural direction of the image.
   Score as in S2a: r in the disc, square window. A flat answer has no r. It is counted as r = 0 in the medians and as a failure.
2. Exact turns (arm A, no interpolation) against turned images (arm B, one interpolation) near vertical light, on the same 230 images,
   both scored in the disc of S2a. Arm B at 75 deg from the horizontal line (psi 15, 165, 195, 345); the light of arm A is 71 to 82 deg from it (median 79).
   As predicted: r < 0 with light from the upper half, r > 0 with light from the lower half; a flat answer counts as not as predicted.
   Median |r| is over the answers that are not flat."""
import json, sys
from pathlib import Path
import numpy as np
import s1_run
import s2a_analyze as a
import s2a_common as g


def share(r, upper):
    return float(((r < 0) if upper else (r > 0)).mean())


def cell(r, upper):
    return dict(images=len(r), predicted="inverted" if upper else "right", as_predicted=share(r, upper), median_abs_r=float(np.nanmedian(np.abs(r))), flat=int(np.isnan(r).sum()))


def span(cells, key):
    v = [c[key] for c in cells.values()]
    return [min(v), max(v)]


def main(root):
    work = root / a.WORK
    rows, dem = json.loads((work / "tiles.json").read_text()), np.load(work / "tiles.npz")["dem"]
    cfg = json.loads((work / "gates_S2a.json").read_text())

    # 1. control I1
    twice = a.score(work, "I1", cfg, rows, dem, cfg["window"], False)[1][:, 0]
    keys, B, _, _, orbit = a.score(work, "B", cfg, rows, dem, cfg["window"], True)
    ids, psi = sorted(a.read(work, "B", cfg)[1]), np.array(keys, float)
    assert ids == sorted(a.read(work, "I1", cfg)[1])
    away = np.abs([[g.turn_between(p, rows[n]["psi"]) for p in psi] for n in ids])
    once, fail = B[np.arange(len(ids)), away.argmin(1)], ~(twice > 0)
    i1 = dict(images=len(ids), right_twice=int((twice > 0).sum()), median_r_once=float(np.median(np.nan_to_num(once))), median_r_twice=float(np.median(np.nan_to_num(twice))),
              failures=int(fail.sum()), failures_flat=int(np.isnan(twice[fail]).sum()), failures_lowest_r=float(np.nanmin(twice[fail])), failures_right_once=int((once[fail] > 0).sum()),
              largest_angle_between_natural_and_used_direction=float(away.min(1).max()))

    # 2. exact turns against turned images
    s1_dem, s, exact = s1_run.load(root)[3], g.Scorer("native"), {}
    for f in sorted((work / "pred_A").glob("g????.npz")):
        z = np.load(f)
        assert [str(k) for k in z["keys"]] == list(g.D4)
        exact.update({int(i): z["pred"][:, j] for j, i in enumerate(z["ids"])})
    A = np.full((len(ids), len(g.D4)), np.nan)
    for q, n in enumerate(ids):
        i = rows[n]["s1_index"]
        h = g.pool(s1_dem[i].astype(np.float64))
        A[q] = [s(exact[i][c], turn(h))[0] for c, turn in enumerate(g.D4.values())]
    turns = {f"{o} {k}": cell(A[orbit == o, c], a.ARM_A[o][k] == "inverted") for o in ("asc", "desc") for c, k in enumerate(g.D4)}
    turned = {f"{o} {p}": cell(B[orbit == o, keys.index(k)], g.delta_of(p) < 0) for o in ("asc", "desc") for p in (15, 165, 195, 345) for k in keys if float(k) == p}
    assert len(turned) == 8
    out = dict(note="post hoc, no rule and no claim; definitions in the first lines of code/s2a_posthoc_controls.py", control_I1=i1,
               near_vertical_light=dict(exact_turns=turns, one_interpolation=turned,
                                        ranges={n: {k: span(c, k) for k in ("as_predicted", "median_abs_r")} for n, c in (("exact_turns", turns), ("one_interpolation", turned))}))
    (root / "results/posthoc/controls_S2a.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
