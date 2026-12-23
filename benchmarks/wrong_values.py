"""Takes the wrong and the untestable values of the formal test v3 apart (docs/WRONG_VALUES_20261224.md). CPU, numpy; reads the files of results/m2/acceptance-v3 (development data
since the report) and changes nothing. The verdicts are rebuilt with the frozen functions of acceptance_v3.py and checked against results/acceptance-v3.json.
    wrong_values.py -> results/wrong-values-20261224.json"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

sys.argv = sys.argv[:1]
import acceptance_v3 as V
import refit_w5 as W

D = V.D
J = {}
z = json.load(open(V.FROZEN))
s = dict(np.load(os.path.join(D, "states.npz")))
N, w, game, band, minh = len(s["w"]), s["w"], s["game"], s["band"], s["minh"]
lo, hi, _, _ = V.R.bounds(N, True)
play = {p["name"]: dict(np.load(os.path.join(D, f"play-{p['name']}.npz"))) for p in z["players"]}
head = [p["name"] for p in z["players"] if p["table"] == "headline"]
X = [x.rstrip("\n").split("\t") for x in open(os.path.join(D, "shown-candidate.tsv"))]
v, cert, cls = (np.array([[float(y) for y in x[c:c + 5]] for x in X]) for c in (3, 18, 26))
cut = np.array([x[23] == "1" for x in X])
L = V.limits([play[n] for n in head], lo, hi, .05)
k = V.judge(v, L, lo, hi)
off = json.load(open("results/acceptance-v3.json"))["tables"]["headline: one assigned player per state"]["all"]
assert all(np.bincount(k[:, n], minlength=6).tolist() == off[f"P{n + 1}"]["counts"] for n in range(5)), "the verdicts differ from the official report"
rate, G = np.full((N, 5), np.nan), np.zeros(N, int)
for n in head:
    i = play[n]["games"] > 0
    rate[i], G[i] = (play[n]["wins"] / np.maximum(play[n]["games"], 1)[:, None])[i], play[n]["games"][i]
rec = np.fromfile(os.path.join(D, "states48.bin"), V.A.REC)
cells = (rec["rows"].astype(np.int64)[:, :, None] >> np.arange(10)) & 1
h = (cells * np.arange(1, 21)[None, :, None]).max(1)
maxh, filled, bump = h.max(1), cells.sum((1, 2)), np.abs(np.diff(h, axis=1)).sum(1)
holes = (np.cumsum(cells[:, ::-1], 1)[:, ::-1] > 0).sum((1, 2)) - filled                     # empty cells under a filled one
tpos = np.array([next((j for j, p in enumerate(q) if p == 5), 9) for q in rec["w"]])           # place of the first T among current + 5 next (9 = none)
thold = (rec["hold"] & 7) == 5
d2 = np.floor(v * 100 + .5) / 100
exact = hi - lo <= 1e-4
truth = np.where(exact, (lo + hi) / 2, np.nan)
sh = lambda x, sel: round(100 * float((w * sel * x).sum() / max((w * sel).sum(), 1e-12)), 2)  # noqa: E731
BANDS = {"0-5": band == 0, "6-9": band == 1, "10+": band == 2}

# ---------------- 1. counts ----------------
T1 = {}
for b, sel in BANDS.items():
    T1[b] = {"positions": int(sel.sum()), "some value wrong, % of play in the band": sh((k == 1).any(1), sel)}
    for n in range(5):
        x = k[:, n]
        T1[b][f"P{n + 1}"] = {"proven right": int((x[sel] == 0).sum()), "right (95%)": int((x[sel] == 2).sum()), "within .01 / .02": int(((x[sel] == 3) | (x[sel] == 4)).sum()), "wrong": int((x[sel] == 1).sum()), "not testable": int((x[sel] == 5).sum()),
                              "exact truth known": int(exact[sel, n].sum()), "exact and between .005 and .995": int((exact[sel, n] & (truth[sel, n] > .005) & (truth[sel, n] < .995)).sum()),
                              "shown between .005 and .995": int(((v[sel, n] > .005) & (v[sel, n] < .995)).sum()), "width of [L, U] of the values not proven: median": round(float(np.median((hi - L)[sel, n][~exact[sel, n]])) if (~exact[sel, n]).any() else 0, 3)}
J["counts by height and P_n"] = T1

# ---------------- 2. the wrong values ----------------
high = (k == 1) & ((d2 - .005) > hi + 1e-6)                          # above the proven upper bound
lowv = (k == 1) & ~high                                               # below L
low_proof = lowv & ((d2 + .005) <= lo - 1e-6)                         # below a PROVEN lower bound
size = np.where(high, d2 - hi, np.where(lowv, L - d2, 0))
T2 = {}
for b, sel in list(BANDS.items())[1:]:
    for n in range(5):
        q = sel & (k[:, n] == 1)
        if not q.any():
            continue
        sz = size[q, n]
        T2[f"{b} P{n + 1}"] = {"wrong": int(q.sum()), "too high (above a proven upper bound)": int((q & high[:, n]).sum()), "too low": int((q & lowv[:, n]).sum()), "too low against a proven lower bound": int((q & low_proof[:, n]).sum()),
                               "exact truth known": int((q & exact[:, n]).sum()), "truth 0 / between / 1 (exact ones)": [int((q & exact[:, n] & (truth[:, n] < .005)).sum()), int((q & exact[:, n] & (truth[:, n] >= .005) & (truth[:, n] <= .995)).sum()), int((q & exact[:, n] & (truth[:, n] > .995)).sum())],
                               "size: median, share above .02, .05, .10": [round(float(np.median(sz)), 3), *[round(float((sz > t).mean()), 2) for t in (.02, .05, .10)]],
                               "shown value: below .05, .05-.5, .5-.95, above .95": [int((v[q, n] < .05).sum()), int(((v[q, n] >= .05) & (v[q, n] < .5)).sum()), int(((v[q, n] >= .5) & (v[q, n] < .95)).sum()), int((v[q, n] >= .95).sum())],
                               "class of the display: approximate, rough": [int((cls[q, n] == 2).sum()), int((cls[q, n] == 3).sum())], "after HOLD": int((q & (s["after_hold"] == 1)).sum()), "cut by the time limit": int((q & cut).sum()),
                               "mean signed error where the truth is exact": round(float((v - truth)[q & exact[:, n], n].mean()), 3) if (q & exact[:, n]).any() else None}
J["wrong values"] = T2

# ---------------- 3. P_3 against P_4 at 10+: why as many wrong ----------------
sel = band == 2
P3 = {}
for n in (1, 2, 3, 4):
    mid = sel & (v[:, n] > .005) & (v[:, n] < .995)
    err = (v - np.where(exact, truth, np.clip(rate, lo, np.maximum(hi, lo))))[:, n]
    P3[f"P{n + 1}"] = {"shown between .005 and .995": int(mid.sum()), "of them: exact truth, wrong, not testable, right or within .02": [int((mid & exact[:, n]).sum()), int((mid & (k[:, n] == 1)).sum()), int((mid & (k[:, n] == 5)).sum()), int((mid & np.isin(k[:, n], (0, 2, 3, 4))).sum())],
                       "error against exact truth or the player's rate: mean, mean abs, rmse": [round(float(err[mid].mean()), 4), round(float(np.abs(err[mid]).mean()), 4), round(float(np.sqrt((err[mid] ** 2).mean())), 4)],
                       "where the truth is exact: mean, mean abs, share off by more than .02": [round(float(err[mid & exact[:, n]].mean()), 4), round(float(np.abs(err[mid & exact[:, n]]).mean()), 4), round(float((np.abs(err[mid & exact[:, n]]) > .02).mean()), 3)] if (mid & exact[:, n]).any() else None,
                       "values with a proven upper bound below 1 (a too-high error can be seen)": int((mid & (hi[:, n] < .995)).sum()), "width hi - L, median (not exact)": round(float(np.median((hi - L)[mid & ~exact[:, n], n])), 3) if (mid & ~exact[:, n]).any() else None,
                       "too high but not testable: shown more than .02 above the player's 95% upper limit, no proof": int((mid & (k[:, n] == 5) & (v[:, n] > rate[:, n] + .02 + 2 * np.sqrt(rate[:, n] * (1 - rate[:, n]) / np.maximum(G, 1)))).sum())}
J["10+: mid values by P_n"] = P3

# ---------------- 4. what would have fixed a wrong value ----------------
def rejudge(nv):
    return V.judge(nv, L, lo, hi)


fixes = {}
# (a) a longer proof: the value clipped into the long bounds [lo, hi] of the test's proofs
k_proof = rejudge(np.clip(v, lo, np.maximum(lo, hi)))
fixes["long proof (clip into the proven bounds)"] = k_proof
# by time: the Rust solver's seconds per layer (exact results only)
secs = np.full((N, 5), np.inf)
for line in open(os.path.join(D, "rust.tsv")):
    f = line.split("\t")
    if len(f) > 8 and f[8] == "exact":
        secs[int(f[0]), int(f[1]) - 1] = float(f[7])
for t in (.25, 1.0, 4.0):
    okt = secs <= t
    fixes[f"exact solve within {t} s (one thread)"] = rejudge(np.where(okt, np.clip(v, lo, np.maximum(lo, hi)), v))
# (b) W5: shift of P_4 and P_5 (approximation: the display's own bound is taken as 'certified or 1')
fit = json.load(open(W.O + "fit.json"))
x = (v.copy(), np.where(cert > 0, v, 1.0), minh)
v5 = W.w5(x, {n: fit[f"P{n}"]["used"] for n in (4, 5)})
fixes["W5 shift (P_4, P_5)"] = rejudge(v5)
fixes["W5 shift + long proof"] = rejudge(np.clip(v5, lo, np.maximum(lo, hi)))
# (c) a shift of P_3 by value range fitted on these very positions (in-sample: an upper limit of what a range-wise P_3 correction can do)
v3 = v.copy()
mid3 = (band >= 1) & (v[:, 2] > .02) & (v[:, 2] < .98)
ref3 = np.where(exact, truth, np.clip(rate, lo, np.maximum(hi, lo)))[:, 2]
shift3 = {}
for a_, b_ in zip(W.RANGES, W.RANGES[1:]):
    q = mid3 & (v[:, 2] >= a_) & (v[:, 2] < b_)
    if q.sum() >= 10:
        grid = np.linspace(-1.5, 1.5, 301)
        e = np.array([(1 / (1 + np.exp(-(W.lg(v[q, 2]) + g_))) - ref3[q]).mean() for g_ in grid])
        g0 = float(grid[np.argmin(np.abs(e))])
        v3[q, 2] = 1 / (1 + np.exp(-(W.lg(v[q, 2]) + g0)))
        shift3[f"{a_}-{b_}"] = [int(q.sum()), round(g0, 2), round(float((v[q, 2] - ref3[q]).mean()), 4)]
v3 = np.minimum.accumulate(np.maximum.accumulate(v3[:, ::-1], 1)[:, ::-1], 1)
fixes["P_3 shift by value range (fitted here, in-sample)"] = rejudge(v3)
F = {"P_3 range shifts: positions, best shift of the logit, mean error before": shift3}
tall = band >= 1
base_any = (k == 1).any(1)
for nm, kk in fixes.items():
    r = {"some value wrong at 6+ rows, % of play there: before, after": [sh(base_any, tall), sh((kk == 1).any(1), tall)], "all positions: before, after": [sh(base_any, band >= 0), sh((kk == 1).any(1), band >= 0)],
         "goal (all five right to 2 decimals), all positions: before, after": [sh(((k == 0) | (k == 2)).all(1), band >= 0), sh(((kk == 0) | (kk == 2)).all(1), band >= 0)]}
    for n in range(5):
        r[f"P{n + 1} wrong at 6+: before, fixed, new"] = [int((tall & (k[:, n] == 1)).sum()), int((tall & (k[:, n] == 1) & (kk[:, n] != 1)).sum()), int((tall & (k[:, n] != 1) & (kk[:, n] == 1)).sum())]
    F[nm] = r
J["what would have fixed them"] = F
# every wrong value at 6+ gets one label: the first fix that removes it
order = ["exact solve within 0.25 s (one thread)", "exact solve within 1.0 s (one thread)", "exact solve within 4.0 s (one thread)", "long proof (clip into the proven bounds)", "W5 shift (P_4, P_5)"]
lab = np.full((N, 5), "", dtype=object)
for nm in order[::-1]:
    lab[(k == 1) & (fixes[nm] != 1)] = nm
lab[(k == 1) & (lab == "")] = "none of these (too low against the player's games, P_1 - P_3, or beyond the W5 shift)"
J["first fix of each wrong value at 6+ (count by P_n)"] = {nm: [int((tall[:, None] & (lab == nm))[:, n].sum()) for n in range(5)] for nm in [*order, "none of these (too low against the player's games, P_1 - P_3, or beyond the W5 shift)"]}
rest = tall[:, None] & (lab == "none of these (too low against the player's games, P_1 - P_3, or beyond the W5 shift)")
J["the rest: by P_n too high / too low, median size"] = {f"P{n + 1}": [int((rest[:, n] & high[:, n]).sum()), int((rest[:, n] & lowv[:, n]).sum()), round(float(np.median(size[rest[:, n], n])), 3) if rest[:, n].any() else None] for n in range(5)}

# ---------------- 5. the untestable values ----------------
U = {}
for b, sel in list(BANDS.items()):
    for n in range(5):
        q = sel & (k[:, n] == 5)
        if q.sum() < 5:
            continue
        U[f"{b} P{n + 1}"] = {"not testable": int(q.sum()), "proven upper bound 1 (no check of the high side)": int((q & (hi[:, n] > .995)).sum()), "shown - L: median": round(float(np.median((d2 - L)[q, n])), 3),
                              "shown above the player's rate by more than .02": int((q & (v[:, n] > rate[:, n] + .02)).sum()), "shown below the player's rate": int((q & (v[:, n] < rate[:, n])).sum()),
                              "mean shown - player's rate": round(float((v - rate)[q, n].mean()), 4), "after the W5 shift: testable again / wrong": [int((q & (fixes["W5 shift (P_4, P_5)"][:, n] != 5)).sum()), int((q & (fixes["W5 shift (P_4, P_5)"][:, n] == 1)).sum())]}
J["not testable"] = U

# ---------------- 6. what the board looks like (10+, positions with a wrong value against the others with a mid value) ----------------
anymid = ((v > .005) & (v < .995)).any(1)
a_, b_ = sel & base_any, (band == 2) & anymid & ~base_any
feat = {"lowest column": minh, "highest column": maxh, "filled cells": filled, "covered empty cells": holes, "bumpiness": bump, "place of the first T (current = 0, none = 9)": tpos, "T in HOLD": thold * 1.0, "after HOLD": s["after_hold"] * 1.0,
        "pieces left in the bag": np.array([bin(int(q)).count("1") for q in rec["bag"]]), "cut by the time limit": cut * 1.0, "shown P_2": v[:, 1], "shown P_3": v[:, 2], "shown P_5": v[:, 4]}
J["10+: positions with a wrong value against other mid positions (mean; n)"] = {"n": [int(a_.sum()), int(b_.sum())], **{nm: [round(float(x[a_].mean()), 3), round(float(x[b_].mean()), 3)] for nm, x in feat.items()}}
J["10+: share with a wrong value by highest column"] = {f"{lo_}-{hi_}": [int((sel & (maxh >= lo_) & (maxh <= hi_)).sum()), sh(base_any, sel & (maxh >= lo_) & (maxh <= hi_))] for lo_, hi_ in ((10, 14), (15, 16), (17, 18), (19, 20))}
J["display proof: wrong values whose layer the display had certified / not"] = [int(((k == 1) & (cert > 0)).sum()), int(((k == 1) & (cert == 0)).sum())]
J["wrong values in a position cut by the time limit"] = [int(((k == 1) & cut[:, None]).sum()), int((k == 1).sum()), "positions cut:", int(cut.sum())]
json.dump(J, open("results/wrong-values-20261224.json", "w", newline="\n"), indent=1, default=float)
print(json.dumps(J, indent=1, default=float))

# ---------------- 7. background proofs: values the display had not certified but the long proofs settle exactly ----------------
BG = {}
for t in (.25, 1.0, 4.0, np.inf):
    okt = exact & (cert == 0) & ((secs <= t) if np.isfinite(t) else True) & tall[:, None]
    BG["any time (8 s C#, Rust, plan certificates)" if not np.isfinite(t) else f"Rust solver within {t} s"] = {
        f"P{n + 1}": {"values": int(okt[:, n].sum()), "were wrong": int((okt[:, n] & (k[:, n] == 1)).sum()), "were not testable": int((okt[:, n] & (k[:, n] == 5)).sum()), "were right (95%) or within .02": int((okt[:, n] & np.isin(k[:, n], (2, 3, 4))).sum()),
                      "shown off by more than .005 from the exact value": int((okt[:, n] & (np.abs(v[:, n] - truth[:, n]) > .005)).sum()), "largest error": round(float(np.abs(v - truth)[okt[:, n], n].max()), 3) if okt[:, n].any() else 0} for n in range(5)}
J["background proofs at 6+: not certified by the display, exact in the long proofs"] = BG
J["values at 6+ certified by the display, by P_n"] = [int((tall & (cert[:, n] > 0)).sum()) for n in range(5)]
J["positions at 6+"] = int(tall.sum())
# normal model: share of mid values judged too low when the error against the player's rate has standard deviation sd (threshold = what 600 games can see, about .03)
from statistics import NormalDist
J["model: share of mid values judged too low for an error sd of .12, .09, .07, .05, .03 (threshold .03, no bias)"] = [round(NormalDist().cdf(-.03 / x), 3) for x in (.12, .09, .07, .05, .03)]
json.dump(J, open("results/wrong-values-20261224.json", "w", newline="\n"), indent=1, default=float)
print("---7---")
print(json.dumps({k_: J[k_] for k_ in list(J)[-4:]}, indent=1, default=float))
