"""Where the wrong values of the formal test v4 sit, and what would fix them at first value (docs/WRONG_VALUES_V4_20261224.md). Development data since the report; changes nothing of the test.
The verdicts are rebuilt with the frozen functions of the pack and checked against results/acceptance-v4.json. CPU only.
    wrong_values_v4.py -> results/wrong-values-v4-20261224.json"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "results", "m2", "acceptance-v4", "pack", "benchmarks"))
sys.argv = ["acceptance_v4.py"]
import acceptance_v4 as Q

D, V, R = Q.D, Q.V, Q.R
z, off = json.load(open(os.path.join(D, "frozen.json"), encoding="utf-8")), json.load(open(os.path.join(HERE, "results", "acceptance-v4.json")))
s = dict(np.load(os.path.join(D, "states.npz")))
N, w, band, game = len(s["w"]), s["w"], s["band"], s["game"]
lo, hi, _, _ = R.bounds(N, True)
play = {p["name"]: dict(np.load(os.path.join(D, f"play-{p['name']}.npz"))) for p in z["players"]}
X = [x.rstrip("\n").split("\t") for x in open(os.path.join(D, "shown-candidate.tsv"))]
v, cert = np.array([[float(y) for y in x[3:8]] for x in X]), np.array([[x[18 + c] == "1" for c in range(5)] for x in X])
al = Q.alphas(play)
L = Q.limits(play, lo, hi, al)
judge = lambda x: V.judge(x, L, lo, hi)      # noqa: E731
k = judge(v)
assert all(np.bincount(k[:, n], minlength=6).tolist() == off["tables"]["headline"]["all"][f"P{n + 1}"]["counts"] for n in range(5)), "the verdicts differ from the report"
bad, exact, d2 = k == 1, hi - lo <= 1e-4, np.floor(v * 100 + .5) / 100
b = play["B"]["games"] > 0
rate = np.where(b[:, None], play["B"]["wins"], play["run15"]["wins"]) / np.where(b, play["B"]["games"], play["run15"]["games"])[:, None]
G = np.where(b, play["B"]["games"], play["run15"]["games"])[:, None]
ref = np.where(exact, (lo + hi) / 2, np.clip(rate, lo, np.maximum(hi, lo)))
top = np.zeros((N, 5))
for n, q in play.items():
    for i in np.nonzero(q["games"])[0]:
        top[i] = [max(top[i, c], 1 - R.lower(q["games"][i] - q["wins"][i, c], q["games"][i], float(al[n][i]))) for c in range(5)]
gap = np.where(bad & (d2 < L), L - (d2 + .005), 0)            # how much a too low value must rise to be no longer wrong
high = bad & (v > hi)
share = lambda x, sel=np.ones(N, bool): round(100 * float((w * sel * x).sum() / (w * sel).sum()), 2)      # noqa: E731
B = {"0-5": band == 0, "6-9": band == 1, "10+": band == 2}
mult = np.stack([np.bincount(x, minlength=game.max() + 1) for x in np.random.default_rng(0).integers(0, game.max() + 1, (2000, game.max() + 1))])[:, game]
J = {"what": "development data since the report of v4"}


def after(nv, name):
    """What the table of v4 would say with other values."""
    nv = np.minimum.accumulate(np.clip(nv, 0, 1), 1)
    kk = judge(nv)
    x, y = (kk == 1).any(1), bad.any(1)
    e = (mult * w * (x * 1. - y)).sum(1) / (mult * w).sum(1)
    sus = ((nv > top + .02) & (nv <= hi + .005) & (hi - lo > 1e-4)).any(1)
    good = ((kk != 1) & (kk != 5)).all(1)
    J.setdefault("what would change", {})[name] = {"some value wrong %": share(x), "change, se": [round(share(x) - share(y), 2), round(100 * float(e.std()), 2)], "at 6-9, 10+": [share(x, B["6-9"]), share(x, B["10+"])],
                                                   "1a": share(good, ~V.left_out(kk, nv, hi)), "goal": share(((kk == 0) | (kk == 2)).all(1)), "suspiciously high %": share(sus), "wrong values P1..P5": (kk == 1).sum(0).tolist()}


J["positions with a wrong value"] = {"all": int(bad.any(1).sum()), **{m: {"positions": int((bad.any(1) & q).sum()), "of": int(q.sum()), "% there": share(bad.any(1), q), "points of the total": round(share(bad.any(1), q) * float(w[q].sum() / w.sum()), 2)} for m, q in B.items()}}
J["wrong values: count, too high; gap of the too low ones, median, 75%, 90%; share of gaps under .01, .02, .05"] = {m: {f"P{c + 1}": [int((bad[:, c] & q).sum()), int((high[:, c] & q).sum()), *([round(float(y), 3) for y in np.quantile(gap[q & bad[:, c] & ~high[:, c], c], [.5, .75, .9])] + [round(float((gap[q & bad[:, c] & ~high[:, c], c] < t).mean()), 2) for t in (.01, .02, .05)] if (q & bad[:, c] & ~high[:, c]).any() else [])] for c in range(5)} for m, q in B.items()}
sets = {}
for i in np.nonzero(bad.any(1))[0]:
    n = "+".join(f"P{c + 1}" for c in range(5) if bad[i, c])
    sets[n] = sets.get(n, 0) + 1
J["which P_n are wrong together"] = dict(sorted(sets.items(), key=lambda x: -x[1]))
J["positions by the largest gap in them"] = {f"under {t}": int((bad.any(1) & ~high.any(1) & (gap.max(1) < t)).sum()) for t in (.005, .01, .02, .03, .05, .1, 1)}
J["shown value of the wrong ones: under .05, .05-.5, .5-.95, .95 and more"] = {f"P{c + 1}": np.histogram(v[bad[:, c], c], [0, .05, .5, .95, 1.01])[0].tolist() for c in range(5)}
J["wrong against a proof (below a proven lower bound or above a proven upper one)"] = (bad & ((d2 + .005 <= lo - 1e-6) | high)).sum(0).tolist()
mid = (v > .005) & (v < .995) & ~cert
J["mid values not certified by the app: count, wrong %, not testable %, mean shown - reference, rmse without game noise"] = {
    m: {f"P{c + 1}": [int((mid[:, c] & q).sum()), *([round(100 * float((k[mid[:, c] & q, c] == y).mean()), 1) for y in (1, 5)] + [round(float((v - ref)[mid[:, c] & q, c].mean()), 3), round(float(max((((v - ref) ** 2 - np.where(exact, 0, ref * (1 - ref) / G))[mid[:, c] & q, c]).mean(), 0) ** .5), 3)] if (mid[:, c] & q).any() else [])] for c in range(5)} for m, q in B.items()}
J["positions with any such mid value: count, % of play, share of them with a wrong value"] = {m: [int((mid.any(1) & q).sum()), share(mid.any(1), q), share(bad.any(1), q & mid.any(1))] for m, q in B.items()}
m, goal = mid.any(1), ((k == 0) | (k == 2)).all(1)
J["undecided positions (any such mid value) against the others"] = {n: {"positions": int(q.sum()), "% of play": share(q), "goal %": share(goal, q), "some value wrong %": share(bad.any(1), q), "wrong positions": int((bad.any(1) & q).sum())} for n, q in (("undecided", m), ("others", ~m))}
# ---------------- what if
after(v, "as measured")
for c in range(5):
    x = v.copy()
    x[:, c] = np.where(bad[:, c], ref[:, c], v[:, c])
    kk = np.where(np.arange(5) == c, np.where(bad, 2, k), k)
    J.setdefault("if every wrong value of one P_n were right: some value wrong %", {})[f"P{c + 1}"] = share((kk == 1).any(1))
for m, q in B.items():
    J.setdefault("if one height had no wrong value: some value wrong %", {})[m] = share(bad.any(1) & ~q)
after(np.clip(v, lo, np.maximum(hi, lo)), "values clipped into the long proofs of the test (ceiling for more proof time)")
e = mid & (band > 0)[:, None]
for f in (.75, .5, .25):
    after(np.where(e, ref + f * (v - ref), v), f"mid values at 6+ {round(100 * (1 - f))}% closer to the player's result (what a better net or search would have to do)")
lg, sg = (lambda x: np.log(x / (1 - x))), (lambda x: 1 / (1 + np.exp(-x)))
for t in (.1, .25, .5, 1.):
    after(np.where(e, sg(lg(np.clip(v, 1e-6, 1 - 1e-6)) + t), v), f"mid values at 6+ raised by {t} logits (only moves errors to the side the test hardly sees)")
# best shift per height and P_n, fitted on one half of the games, judged on the other
half = np.isin(game, np.random.default_rng(3).permutation(game.max() + 1)[: (game.max() + 1) // 2])
x = v.copy()
for a_, c_ in ((half, ~half), (~half, half)):
    for h in (1, 2):
        for c in range(1, 5):
            q, r = e[:, c] & (band == h) & a_, e[:, c] & (band == h) & c_
            if q.sum() >= 15:
                g = np.linspace(-1, 1, 201)
                t = g[np.argmin([abs((sg(lg(np.clip(v[q, c], 1e-6, 1 - 1e-6)) + y) - ref[q, c]).mean()) for y in g])]
                x[r, c] = sg(lg(np.clip(v[r, c], 1e-6, 1 - 1e-6)) + t)
after(x, "one more shift per height and P_n, fitted on the other half of the games")
json.dump(J, open(os.path.join(HERE, "results", "wrong-values-v4-20261224.json"), "w", newline="\n"), indent=1)
print(json.dumps(J, indent=1))
