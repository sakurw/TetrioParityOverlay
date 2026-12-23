"""W5 (shown P_4 and P_5 moved toward the stronger player B) next to W45 on the 1,600 positions of the formal test v3 (docs/W5_ON_V3_20261224.md).
DEVELOPMENT DATA, NOT AN ACCEPTANCE RESULT. Judged by the frozen code of acceptance_v3.py (judge, limits, left_out) from its files; changes none of them.
    w5_on_v3.py                     -> results/w5-on-v3-20261224.json
    w5_on_v3.py --play <play.npz>   the same once more with the higher lower limits of the supplement (wins [N, 5], games [N] of player B, 99% limits as in acceptance_v3_extra.py)
    ... --out <json>
Two comparisons:
  "same search"   W45 = the values v3 displayed; W5 = the same values with the shift (refit_w5.w5), left alone where the search was cut, as the program does
  "program"       both folders in the patched program without a time limit (results/m2/w5-on-v3/dev-W45.tsv, dev-W5.tsv)
Standard errors: whole replay games, paired. CPU, 2 threads on logical CPUs 16-31."""
import json
import os
import sys

import numpy as np

a = sys.argv[1:]
opt = lambda n, d=None: a[a.index(n) + 1] if n in a else d      # noqa: E731
play_file, out_file = opt("--play"), opt("--out", "results/w5-on-v3-20261224.json")
play_file = play_file and os.path.abspath(play_file)
out_file = os.path.abspath(out_file)
sys.argv = sys.argv[:1]
import acceptance_v3_extra as X
import refit_w5 as W

os.chdir(X.V.HERE)
V, R, D, Z = X.V, X.R, X.D, "results/m2/w5-on-v3/"
z = X.ready()
s, v0, lo, hi, L0 = X.judged(z)
N, w, band, low = len(v0), s["w"], s["band"], s["minh"]
off = json.load(open(X.OFFICIAL))
M = json.load(open("results/m2/candidates/next/final-W5/model.json", encoding="utf-8"))["shownValue"]["shift"]
assert M["split_height"] == 10 and all(len(M["ranges"][n - 1]) == 1 for n in (4, 5)) and M["ranges"][:3] == [None] * 3
shift = {n: np.array(M["ranges"][n - 1][0]) for n in (4, 5)}


def program(name):
    t = np.loadtxt(Z + f"dev-{name}.tsv")
    assert (t[:, 0] == np.arange(N)).all()
    return {"cut": t[:, 1] > 0, "proof": t[:, 2] > 0, "v": t[:, 3:8], "lo": t[:, 8:13], "hi": t[:, 13:18], "cls": t[:, 18:23], "low": t[:, 23:28], "high": t[:, 28:33]}


p45, p5 = program("W45"), program("W5")
cut = np.array([x.split("\t")[23] == "1" for x in open(os.path.join(D, "shown-candidate.tsv"))])
v1 = np.where(cut[:, None], v0, W.w5((v0, np.maximum(np.minimum(p5["hi"], 1), v0), low), shift))
assert (v1 >= v0 - 1e-9).all() and (np.diff(v1, axis=1) <= 1e-9).all() and np.abs(v1 - v0)[low < 6].max() == 0
PAIRS = {"same search": (v0, v1), "program": (p45["v"], p5["v"])}
game = s["game"]
B = np.stack([np.bincount(x, minlength=game.max() + 1) for x in np.random.default_rng(0).integers(0, game.max() + 1, (2000, game.max() + 1))])[:, game]
play = {p["name"]: np.load(os.path.join(D, f"play-{p['name']}.npz")) for p in z["players"] if p["table"] == "headline"}
rate, G = np.full((N, 5), np.nan), np.zeros(N, int)
for q in play.values():
    i = q["games"] > 0
    rate[i], G[i] = q["wins"][i] / q["games"][i][:, None], q["games"][i]
GROUPS = {"all": band >= 0, "0-5": band == 0, "6-9": band == 1, "10+": band == 2, "spawn": s["after_hold"] == 0, "after HOLD": s["after_hold"] == 1}
upper = lambda r, g, al: np.array([[1 - R.lower(int(n - round(x * n)), int(n), al) if n else 1 for x in y] for y, n in zip(r, g)])      # noqa: E731


def ratio(x, d, sel):
    ww = w * sel * d
    b = (B * ww * x).sum(1) / np.maximum((B * ww).sum(1), 1e-12)
    return float((ww * x).sum() / max(ww.sum(), 1e-12)), b


def compare(pair, L, top):
    k = [V.judge(v, L, lo, hi) for v in pair]
    one = np.ones(N, bool)
    lines = {"goal": [(((q == 0) | (q == 2)).all(1), one) for q in k], "1a": [(((q != 1) & (q != 5)).all(1), ~V.left_out(q, v, hi)) for q, v in zip(k, pair)], "1b": [(((q != 1) & (q != 5)).all(1), one) for q in k],
             "left out of 1a": [(V.left_out(q, v, hi), one) for q, v in zip(k, pair)], "some value wrong": [((q == 1).any(1), one) for q in k],
             "some value suspiciously high (no proof, not counted as wrong)": [(((v > top + .02) & (v <= hi + .005) & (hi - lo > 1e-4)).any(1), one) for v in pair]}
    J = {"tables": {}}
    for g, sel in GROUPS.items():
        J["tables"][g] = {"states": int(sel.sum())}
        for m, ((x0, d0), (x1, d1)) in lines.items():
            (a0, b0), (a1, b1) = ratio(x0, d0, sel), ratio(x1, d1, sel)
            J["tables"][g][m] = {"W45": [round(100 * a0, 2), round(100 * float(b0.std()), 2)], "W5": [round(100 * a1, 2), round(100 * float(b1.std()), 2)], "W5 - W45": [round(100 * (a1 - a0), 2), round(100 * float((b1 - b0).std()), 2)]}
    side = lambda v, q: np.where(q != 1, 0, np.where(v > hi, 1, -1))      # noqa: E731
    s0, s1 = (side(v, q) for v, q in zip(pair, k))
    J["values P_1..P_5"] = {"wrong W45, too low": (s0 < 0).sum(0).tolist(), "wrong W45, too high": (s0 > 0).sum(0).tolist(), "wrong W5, too low": (s1 < 0).sum(0).tolist(), "wrong W5, too high": (s1 > 0).sum(0).tolist(),
                            "fixed": ((s0 != 0) & (s1 == 0)).sum(0).tolist(), "of these now suspiciously high": ((s0 != 0) & (s1 == 0) & (pair[1] > top + .02)).sum(0).tolist(), "new": ((s0 == 0) & (s1 != 0)).sum(0).tolist(), "wrong in both": ((s0 != 0) & (s1 != 0)).sum(0).tolist(),
                            "right to 2 decimals before, not after": ((np.isin(k[0], (0, 2))) & ~np.isin(k[1], (0, 2))).sum(0).tolist(), "not before, right after": ((~np.isin(k[0], (0, 2))) & np.isin(k[1], (0, 2))).sum(0).tolist(),
                            "suspiciously high W45": ((pair[0] > top + .02) & (pair[0] <= hi + .005) & (hi - lo > 1e-4)).sum(0).tolist(), "suspiciously high W5": ((pair[1] > top + .02) & (pair[1] <= hi + .005) & (hi - lo > 1e-4)).sum(0).tolist()}
    J["states with a wrong value"] = {"W45": int((s0 != 0).any(1).sum()), "W5": int((s1 != 0).any(1).sum()), "no longer": int(((s0 != 0).any(1) & ~(s1 != 0).any(1)).sum()), "new": int((~(s0 != 0).any(1) & (s1 != 0).any(1)).sum())}
    J["states with a wrong value, by the P_n that are wrong"] = {nm: {"only P_1..P_3": int(((x[:, :3] != 0).any(1) & ~(x[:, 3:] != 0).any(1)).sum()), "only P_4, P_5": int((~(x[:, :3] != 0).any(1) & (x[:, 3:] != 0).any(1)).sum()), "both": int(((x[:, :3] != 0).any(1) & (x[:, 3:] != 0).any(1)).sum())} for nm, x in (("W45", s0), ("W5", s1))}
    miss = lambda v, x: [None if not (x[:, c] < 0).any() else [round(float(q), 3) for q in np.quantile((L - v)[:, c][x[:, c] < 0], [.5, .9])] for c in range(5)]      # noqa: E731
    J["too low by at least (below L): median, 90% point, P_1..P_5"] = {"W45": miss(pair[0], s0), "W5": miss(pair[1], s1)}
    J["values moved by more than .005"] = (np.abs(pair[1] - pair[0]) > .005).sum(0).tolist()
    return J


def error(pair, r, g):
    """Shown minus win rate on undecided values (W45 between .05 and .95, no exact value) at 6+ rows: mean and root mean square without the noise of the games."""
    J = {}
    for n in (4, 5):
        i = (band > 0) & (pair[0][:, n - 1] > .05) & (pair[0][:, n - 1] < .95) & ((hi - lo)[:, n - 1] > 1e-4) & (g > 0)
        t = r[i, n - 1]
        nz = t * (1 - t) / np.maximum(g[i] - 1, 1)
        e = [p[i, n - 1] - t for p in pair]
        sq = [x ** 2 - nz for x in e]
        u, c = np.unique(game[i], return_inverse=True)
        bb = np.random.default_rng(1).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000)
        S = [bb @ np.bincount(c, x) for x in sq]
        J[f"P_{n}"] = {"values": int(i.sum()), "mean W45, W5": [round(float(x.mean()), 4) for x in e], "se": [round(float(((bb @ np.bincount(c, x)) / (bb @ np.bincount(c))).std()), 4) for x in e], "rmse W45, W5": [round(float(max(x.mean(), 0)) ** .5, 4) for x in sq],
                       "squared error, change %, se": [round(100 * float(sq[1].mean() / sq[0].mean() - 1), 1), round(100 * float((S[1] / S[0] - 1).std()), 1)]}
    return J


J = {"what": "development data, NOT an acceptance result: W5 on the positions of the formal test v3, judged by its frozen code", "cut positions of v3 (keep their value)": int(cut.sum()),
     "program without time limit": {"cut": int(p5["cut"].sum()), "no proof": int((~p5["proof"]).sum()), "W45 against the values of v3: values off by > .005": int((np.abs(p45["v"] - v0) > .005).sum()), "in positions that were cut in v3": int((np.abs(p45["v"] - v0) > .005)[cut].sum())}}
top = upper(rate, G, .05)
for nm, pair in PAIRS.items():
    J[nm] = compare(pair, L0, top) | {"against the players of v3 (run15 at 6+)": error(pair, rate, G)}
q = J["same search"]["tables"]
t = off["tables"]["headline: one assigned player per state"]
for g, og in (("all", "all"), ("0-5", "min height 0-5"), ("6-9", "min height 6-9"), ("10+", "min height 10+"), ("spawn", "spawn"), ("after HOLD", "after hold")):      # W45 must be the published result
    for m, om in (("goal", "GOAL"), ("1a", "all right or within .02 (1a"), ("1b", "all right or within .02 (1b"), ("some value wrong", "some value wrong")):
        assert q[g][m]["W45"] == next(x for k, x in t[og]["all five"].items() if k.startswith(om)), (g, m)
J["W45 column"] = "equal to the published report of v3 in every line, standard errors included"
J["check: no position of v3 was used to fit W5"] = "see results/w5-on-v3-overlap.json"
if play_file:
    y, i = np.load(play_file), np.load(os.path.join(X.SUP, "states.npz"))["index"]
    assert y["wins"].shape == v0.shape and set(np.nonzero(y["games"])[0]) == set(i) and len(set(y["games"][i].tolist())) == 1, "not the states of the supplement"
    L2 = np.maximum(L0, V.limits([{"wins": y["wins"], "games": y["games"]}], lo, hi, .01))
    r2, g2, top2 = np.full((N, 5), np.nan), np.zeros(N, int), top.copy()
    r2[i], g2[i] = y["wins"][i] / y["games"][i][:, None], y["games"][i]
    top2[i] = np.maximum(top[i], upper(r2[i], g2[i], .01))
    J["with the supplement (player B)"] = {"states played": len(i), "games per state": int(y["games"][i][0])} | {nm: compare(pair, L2, top2) | {"against player B on the played states": error(pair, r2, g2)} for nm, pair in PAIRS.items()}
V.write(out_file, J)


def show(title, C):
    print("\n" + title)
    for g, t in C["tables"].items():
        print(f" {g:10s} " + " | ".join(f"{m[:26]} {x['W45'][0]} -> {x['W5'][0]} ({x['W5 - W45'][0]:+}±{x['W5 - W45'][1]})" for m, x in t.items() if m != "states"))
    print(" ", json.dumps(C["values P_1..P_5"]), "\n ", C["states with a wrong value"], C["states with a wrong value, by the P_n that are wrong"], C["too low by at least (below L): median, 90% point, P_1..P_5"], "moved", C["values moved by more than .005"])
    print(" ", {k: x for k, x in C.items() if k.startswith("against")})


print(J["program without time limit"], "cut in v3", int(cut.sum()))
for nm in PAIRS:
    show(nm, J[nm])
    if play_file:
        show(nm + ", with the supplement", J["with the supplement (player B)"][nm])
