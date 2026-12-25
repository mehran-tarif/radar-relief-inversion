"""POST-HOC, written after the verdict: independent recount from the saved arrays, and a picture.
Does not import s1_analyze.py. Tiles in the picture are the ones closest to the median score, not hand-picked."""
import sys, glob, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
root = sys.argv[1]; W = f"{root}/data/S1_work"
T = np.load(f"{W}/tiles.npz"); rows = json.load(open(f"{W}/tiles.json"))["rows"]
S, D = T["s1"], T["dem"].astype(float)
y, x = np.mgrid[:224, :224]; A = np.c_[np.ones(224 * 224), x.ravel(), y.ravel()]; Q = np.linalg.qr(A)[0]
def flat(z): z = z.reshape(-1); return (z - Q @ (Q.T @ z)).reshape(224, 224)
def r(a, b): return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
G = {"O": lambda z: z, "E": lambda z: z[..., :, ::-1], "N": lambda z: z[..., ::-1, :], "R": lambda z: z[..., ::-1, ::-1]}
R, tok, ids, amp, keep = [], [], [], [], {}
for f in sorted(glob.glob(f"{W}/pred_test/*.npz")):
    b = np.load(f); P = b["pred"].astype(float).mean(1); C = b["ctrl"].astype(float)
    for j, i in enumerate(b["ids"]):
        t = flat(D[i])                                  # turn the answer back to the original frame instead of turning the truth
        R.append([r(G[c](P[k, j]), t) for k, c in enumerate(G)]); tok.append(r(C[0, j], t)); ids.append(i)
        amp.append([P[k, j].std() / t.std() for k in range(4)]); keep[int(i)] = P[:, j].astype(np.float32)
R, tok, ids, amp = map(np.array, (R, tok, ids, amp)); orb = np.array([rows[i]["orbit"] for i in ids]); lev = D[ids].mean((1, 2))
print("tiles", len(ids), "unique", len(set(ids)))
for o in ("asc", "desc"):
    m = orb == o; print(o, m.sum(), "share right O E N R", (R[m] > 0).mean(0).round(4), "median r", np.nanmedian(R[m], 0).round(3), "size of relief pred/true", np.median(amp[m], 0).round(2))
print("all four as in TILT:", ((R[:, 0] > 0) & (R[:, 1] > 0) & (R[:, 2] < 0) & (R[:, 3] < 0)).mean().round(4))
q = np.quantile(lev, [0, .25, .5, .75, .9, 1])
for a, c in zip(q[:-1], q[1:]):
    m = (lev >= a) & (lev <= c); print(f"mean height {a:.0f}-{c:.0f} m: tokenizer r {np.median(tok[m]):.3f}, share<0.8 {(tok[m] < .8).mean():.2f}; model |r| {np.nanmedian(abs(R[m]).mean(1)):.3f}")
np.savez(f"{root}/results/posthoc/recount.npz", ids=ids, R=R, tok=tok, level=lev)
def shade(z):
    gy, gx = np.gradient(z, 10.0); k = 1.5; n = np.sqrt(1 + (k * gx) ** 2 + (k * gy) ** 2); return (0.7071 + 0.5 * k * gx + 0.5 * k * gy) / n  # light from the upper left
pick = []
for o in ("asc", "desc"):
    m = np.where((orb == o) & np.isfinite(R).all(1))[0]; s = np.abs(R[m]).mean(1); pick += list(m[np.argsort(abs(s - np.median(s)))[:2]])
fig, ax = plt.subplots(len(pick), 6, figsize=(13, 2.25 * len(pick)))
head = ["radar image", "true height", "answer: original", "answer: E-W mirror", "answer: N-S mirror", "answer: 180 deg turn"]
for a, p in zip(ax, pick):
    i = int(ids[p]); t = flat(D[i]); v = np.abs(t).max()
    vv = S[i][0]; a[0].imshow(vv, cmap="gray", vmin=np.percentile(vv, 2), vmax=np.percentile(vv, 98)); a[1].imshow(t, cmap="RdBu_r", vmin=-v, vmax=v)
    for k, c in enumerate(G):
        a[2 + k].imshow(G[c](keep[i][k]), cmap="RdBu_r", vmin=-v, vmax=v); a[2 + k].set_xlabel(f"r = {R[p, k]:+.2f}", fontsize=10)
    a[0].set_ylabel({"asc": "ascending", "desc": "descending"}[orb[p]], fontsize=10); a[1].set_xlabel(f"up to {v:.0f} m", fontsize=10)
    for q_ in a: q_.set_xticks([]); q_.set_yticks([])
for q_, h in zip(ax[0], head): q_.set_title(h, fontsize=11)
fig.suptitle("Red = high, blue = low, plane removed. Answers are turned back, so all should look like 'true height'.", fontsize=11)
fig.tight_layout(); fig.savefig(f"{root}/results/posthoc/tilt_examples.png", dpi=110); print("picture ids", [int(ids[p]) for p in pick])
