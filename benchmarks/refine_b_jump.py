"""How the first value and the refined value fit together (docs/REFINER_B2_20261224.md, part 3). CPU; the 766 positions and B's P_5 games that the first refiner-B rule used already
(nothing of results/m2/refit-w5/games-* is read). Not a test: the choose half fits, the confirm half shows.
    refine_b_jump.py -> results/refiner-b-jump-20261224.json"""
import glob
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np

sys.argv = sys.argv[:1]
import refine_b_score as S
import refit_w5 as W

P2D = "results/m2/m6/refine-player2/"
G5 = S.Raw(S.D + "P5.npz")
P = np.load(P2D + "positions.npz")
game, T = P["game"], np.full(766, np.nan)
for f in sorted(glob.glob(P2D + "P5-new-*.npz")):
    z = np.load(f)
    T[z["ix"]] = z["B"].mean(1)
u = np.unique(game)
choose = np.isin(game, np.random.default_rng(20261224).permutation(u)[:(len(u) + 1) // 2])
noise = T * (1 - T) / 15
first = G5.z["p0"].astype(float)
height = np.full(766, 10)
J = {}
ab = {m: S.fit_map(G5, T, choose, m) for m in (1, 2, 3, 4)}
rmse = lambda a, k: round(float(np.sqrt(max((((a - T) ** 2 - noise)[k]).mean(), 0))), 4)  # noqa: E731
sig = lambda a, k: round(float((a - T)[k].mean()), 4)  # noqa: E731
# ---- W5-style shifts of a value against B: best fitting and cautious (lower limit), per range, fitted on the choose half
res = {}
vals = {"first value": first}
for m in (1, 2, 4):
    vals[f"refined m {m} (mean of the lines, W45)"] = G5.answer(1, "split", False, None, 16, m)[0]
for nm, v in vals.items():
    s = W.shifts(v[choose], T[choose], game[choose], height[choose])
    best, used = s["best"][0], s["used"][0]
    res[nm] = {"ranges .05-.25-.50-.75-.95: best shift of the logit": [round(x, 3) for x in best], "cautious shift (W5 rule)": [round(x, 3) for x in used], "sd": [round(x, 3) for x in s["se"][0]], "positions": s["positions"][0],
               "confirm half: rmse / signed with no shift, cautious, best": [[rmse(a, ~choose), sig(a, ~choose)] for a in (v, W.move(v, used, height), W.move(v, best, height))]}
J["shift of a value against B (fitted on the choose half)"] = res
# ---- per line end (B-map) against a shift of the averaged value
m_ = {}
for m in (1, 2, 4):
    base = G5.answer(1, "split", False, None, 16, m)[0]
    line = G5.answer(1, "split", False, ab, 16, m)[0]
    s = W.shifts(base[choose], T[choose], game[choose], height[choose])
    avg_best, avg_used = W.move(base, s["best"][0], height), W.move(base, s["used"][0], height)
    # one logit line on the averaged value, as the B-map but after the mean
    k = choose & (base > .001) & (base < .999)
    A = np.c_[np.ones(k.sum()), S.LG(base[k])]
    co = np.array([0.0, 1.0])
    for _ in range(40):
        q = S.SG(A @ co)
        co = co + np.linalg.solve((A * (q * (1 - q) + 1e-9)[:, None]).T @ A + np.diag([0, 3.0]), A.T @ (T[k] - q) - np.diag([0, 3.0]) @ (co - np.array([0, 1.0])))
    avg_line = np.where((base > .001) & (base < .999), S.SG(co[0] + co[1] * S.LG(base)), base)
    m_[f"m {m}"] = {"confirm half rmse / signed": {"as now (W45)": [rmse(base, ~choose), sig(base, ~choose)], "B-map on every line end": [rmse(line, ~choose), sig(line, ~choose)], "one logit line on the averaged value": [rmse(avg_line, ~choose), sig(avg_line, ~choose)],
                                                   "W5-style ranges on the averaged value, best": [rmse(avg_best, ~choose), sig(avg_best, ~choose)], "W5-style ranges, cautious": [rmse(avg_used, ~choose), sig(avg_used, ~choose)]},
                    "logit line on the average (a, b)": [round(float(x), 3) for x in co], "B-map (a, b)": [round(x, 3) for x in ab[m]]}
J["where to put the correction"] = m_
# ---- the jump from the first value to the refined value, by the first value (all 766)
fb = W.shifts(first[choose], T[choose], game[choose], height[choose])
first_c, first_b = W.move(first, fb["used"][0], height), W.move(first, fb["best"][0], height)
ref = G5.answer(1, "split", False, ab, 16, 2)[0]
rows = {}
for lo, hi in ((.05, .25), (.25, .5), (.5, .75), (.75, .95)):
    k = (first >= lo) & (first < hi)
    rows[f"{lo}-{hi}"] = {"positions": int(k.sum()), "B - first (W45)": sig(-first + 2 * T, k) if False else round(float((T - first)[k].mean()), 4), "first with cautious shift - first": round(float((first_c - first)[k].mean()), 4),
                          "first with best shift - first": round(float((first_b - first)[k].mean()), 4), "refined (B-map, m 2) - first (W45)": round(float((ref - first)[k].mean()), 4), "refined (B-map, m 2) - first with cautious shift": round(float((ref - first_c)[k].mean()), 4),
                          "refined (B-map, m 2) - first with best shift": round(float((ref - first_b)[k].mean()), 4), "mean abs jump from first with best shift": round(float(np.abs(ref - first_b)[k].mean()), 4), "jump down by more than .05 (share)": round(float((ref - first_b < -.05)[k].mean()), 3)}
J["jump from the first value to the refined value, by the first value (P_5, 766)"] = rows
J["all 766: rmse / signed"] = {"first (W45)": [rmse(first, ~choose), sig(first, ~choose)], "first, cautious shift": [rmse(first_c, ~choose), sig(first_c, ~choose)], "first, best shift": [rmse(first_b, ~choose), sig(first_b, ~choose)], "refined m 2, B-map": [rmse(ref, ~choose), sig(ref, ~choose)]}
json.dump(J, open("results/refiner-b-jump-20261224.json", "w", newline="\n"), indent=1, default=float)
print(json.dumps(J, indent=1, default=float))
