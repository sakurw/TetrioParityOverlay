"""90% ranges of the refined P_4 and P_5 as they are shown with W5 (docs/REFINER_B2_RESULT_20261224.md: P_4 its own shift per number of moves, P_5 the shift of the first value). CPU only.
    refined_ranges.py tiny      made-up results with a known spread; decides nothing
    refined_ranges.py freeze    rule + hashes -> results/refined-ranges-frozen.json, before the script reads a game
    refined_ranges.py run       fit on the fit sets of W5, check on its test sets -> results/refined-ranges.json
    refined_ranges.py folder    if the check passes: shifts and ranges into candidates/next/final-W5 (installs nothing)"""
import hashlib
import json
import os
import sys

import numpy as np

COMMAND, sys.argv = sys.argv[1:], sys.argv[:1]                    # the imported scripts read the command line
import refine_b2_score as B      # noqa: E402
import refit_w5 as W      # noqa: E402
import reliability_w5 as C      # noqa: E402
import remix_test as R      # noqa: E402

FROZEN, OUT, NEW = "results/refined-ranges-frozen.json", "results/refined-ranges.json", C.NEW
MOVES = (1, 2, 4)
P4 = {1: .5086, 2: .5068, 4: .5722}                                  # results/refiner-b2-20261224.json, confirmed there
HALF = {1: .21, 2: .18, 4: .18}                                      # the fixed ranges of the refiner patch until now
RULE = """Value: refined answer of m = 1, 2, 4 moves + shift of the logit (P_4: .5086, .5068, .5722; P_5: the shifts W5 uses for the first value), never above the proof bound. m = 3 (last answer when time is up):
shift and range of m = 2. P_3 and below: no shift, fixed ranges +-.21 (m = 1) and +-.18 (more) as before.
Fit: undecided positions (W45 value .05 - .95) of cal, play, playhold, 8 games of player B each, weighted to their shares in play; raw answers of results/m2/refiner-b2 (16 lines).
Per P_n and m: standard deviation s = min(.3, exp(a + b ln(v (1 - v) + .001))), v = shown value, by weighted maximum likelihood with the variance of the games, p (1 - p) / 8, p = (8 x win rate + 4 v) / 12,
added. Range = v + q05 s to v + q95 s inside 0, 1 and the proof bounds; q05 and q95 = weighted 5% and 95% points of (win rate - v) / sqrt(s^2 + variance of the games), at least 1.645 (normal) to each side,
because the points alone came out too narrow on made-up results.
Class: stays C (rough) unless proven. Within .05 can not be tested with 16 games, so no refined value is called better than rough.
Check: undecided positions of held, heldplay, heldhold (16 games), answers of the engine the app starts (refined-held-P<n>.npz), weighted to their shares in play. For P_4 and P_5 and every m the range holds
the win rate in at least 90% - 2 SE; noise of the games added to the distance to each end (1.645 sd), as in reliability_w5.py; also after HOLD alone. All 12 have to pass, else the fixed ranges stay.
Reported, no criterion: mean width, share below and above, the fixed ranges on the same positions. SE: whole replay games.
These test sets were used before (W5, correction of the refined values); 11 replays are on both sides because they were recorded twice.""".split("\n")


def shown(raw, m, n, height, hi, s5):
    a = [[P4[m]] * 4] if n == 4 else s5
    return np.minimum(W.move(np.asarray(raw, float), a, height), np.maximum(hi, 0))


def spread(v, w):
    return np.minimum(.3, np.exp(w[0] + w[1] * np.log(v * (1 - v) + 1e-3)))


def fit_one(v, y, k, w):
    """[a, b], q05, q95."""
    nv, e2, w = C.noise(y, v, k), (y - v) ** 2, w / w.mean()
    x = np.log(v * (1 - v) + 1e-3)
    best = None
    for b in np.linspace(-.5, 1.5, 41):                              # two numbers: a grid is enough and has one answer
        A = np.linspace(-6, 1, 141)
        s2 = np.minimum(.3, np.exp(A[:, None] + b * x)) ** 2 + nv
        L = (w * (np.log(s2) + e2 / s2)).sum(1)
        i = int(L.argmin())
        if best is None or L[i] < best[0] - 1e-9:
            best = L[i], float(A[i]), float(b)
    c = [round(best[1], 4), round(best[2], 4)]
    z = (y - v) / np.sqrt(spread(v, c) ** 2 + nv)
    q = R_quantile(z, w, .05), R_quantile(z, w, .95)
    return {"spread": c, "q05": round(min(q[0], -1.645), 4), "q95": round(max(q[1], 1.645), 4)}


def R_quantile(z, w, p):
    o = np.argsort(z)
    c = np.cumsum(w[o])
    return float(z[o][min(int(np.searchsorted(c, p * c[-1])), len(z) - 1)])


def ends(v, f, lo, hi):
    s = spread(v, f["spread"])
    top = np.maximum(hi, v)
    return np.maximum(np.maximum(v + f["q05"] * s, lo), 0), np.minimum(np.minimum(v + f["q95"] * s, top), 1)


def inside(v, a, b, y, k):
    far = 1.645 * np.sqrt(C.noise(y, v, k))
    e = y - v
    return (e >= -np.sqrt((v - a) ** 2 + far ** 2) - 1e-9) & (e <= np.sqrt((b - v) ** 2 + far ** 2) + 1e-9)


def bounds(names):
    d = [C.step_values(m) for m in names]
    return np.concatenate([x["lo"] for x in d]), np.concatenate([np.maximum(x["hi"], x["lo"]) for x in d])


def fit_data(n, games):
    J = B.join([B.Set(m, n, games) for m in W.FIT])
    lo = np.concatenate([C.step_values(m)["lo"][x.ix, n - 1] for m, x in zip(W.FIT, J["sets"])])
    k = (J["first"] > .05) & (J["first"] < .95)
    w, _ = B.play_weights(J, n, True)
    return J, lo, k, w


def test_data(n, games):
    (x, b, g), (lo, hi) = W.join(W.HELD), bounds(W.HELD)
    f = np.load(f"{W.O}refined-held-P{n}.npz")
    y, k = games(n)
    u = (x[0][:, n - 1] > .05) & (x[0][:, n - 1] < .95)
    assert not np.isnan(y[u]).any() and not np.isnan(f["m4"][u]).any()
    t, tb, _ = W.join(("play",))
    o = (t[0][:, n - 1] > .05) & (t[0][:, n - 1] < .95)
    w, _ = W.as_in_play(x[0][u, n - 1], b[u], t[0][o, n - 1], tb[o])
    return dict(raw={m: f[f"m{m}"][u].astype(float) for m in MOVES}, y=y[u], k=k, w=w, g=g[u], lo=lo[u, n - 1], hi=hi[u, n - 1], h=x[2][u], hold=b[u, 40] >= 8)


def work(fit_games, test_games, s5):
    out, good = {"fit": {}, "check": {}}, True
    for n in W.NS:
        J, lo, k, w = fit_data(n, fit_games)
        T = test_data(n, test_games)
        for m in MOVES:
            v = shown(B.value(J, f"m{m}"), m, n, J["height"], J["hi"], s5)
            f = out["fit"][f"P{n} m{m}"] = fit_one(np.clip(v[k], 0, 1), J["y"].mean(1)[k], J["y"].shape[1], w[k])
            v = np.clip(np.maximum(shown(T["raw"][m], m, n, T["h"], T["hi"], s5), T["lo"]), 0, 1)
            a, b = ends(v, f, T["lo"], T["hi"])
            fa, fb = np.maximum(np.maximum(v - HALF[m], T["lo"]), 0), np.minimum(np.minimum(v + HALF[m], np.maximum(T["hi"], v)), 1)
            for nm, u in (("all", np.ones(len(v), bool)), ("after HOLD", T["hold"])):
                i, j = inside(v, a, b, T["y"], T["k"])[u], inside(v, fa, fb, T["y"], T["k"])[u]
                c, z, mean = W.wse(i * 1., T["w"][u], T["g"][u]), W.wse(j * 1., T["w"][u], T["g"][u]), lambda q: float((T["w"][u] * q[u]).sum() / T["w"][u].sum())
                e = T["y"] - v
                ok = bool(c[0] >= .9 - 2 * c[1])
                out["check"][f"P{n} m{m} {nm}"] = {"positions": int(u.sum()), "holds the win rate": c, "below, above": [mean(~inside(v, a, b, T["y"], T["k"]) * (e < 0)), mean(~inside(v, a, b, T["y"], T["k"]) * (e > 0))], "mean width": mean(b - a),
                                                       "fixed ranges: holds": z, "fixed ranges: mean width": mean(fb - fa), "pass": ok}
                good &= ok
    out["pass"] = bool(good)
    for p in ("fit", "check"):
        for k, x in out[p].items():
            print(k, {a: np.round(b, 3).tolist() if not isinstance(b, bool) else b for a, b in x.items()})
    print("pass:", out["pass"])
    return out


def tiny():
    """True rate = shown value with a spread that is known; then the same with a test side that is twice as wide: that has to fail."""
    s5, SG = C.shifts(), lambda z: 1 / (1 + np.exp(-z))
    for wide in (1, 2.5):
        rng = np.random.default_rng(3)

        def make(v, k, sd):
            p = np.clip(v, 1e-3, 1 - 1e-3)
            return rng.binomial(k, SG(np.log(p / (1 - p)) + rng.normal(0, sd, len(p)))) / k

        def fg(x):
            v = shown(x.R.lines(2)[0][0][:, 0, :16].mean(1), 2, x.n, x.height, x.hi, s5[x.n] if x.n == 5 else None)
            y = make(v, 8, .6)
            return np.repeat(y[:, None], 8, 1)

        def tg(n):
            (x, b, g), z = W.join(W.HELD), np.load(f"{W.O}refined-held-P{n}.npz")["m2"].astype(float)
            q, y = ~np.isnan(z), np.full(len(z), np.nan)
            y[q] = make(shown(z[q], 2, n, x[2][q], x[1][q, n - 1], s5[5]), 16, .6 * wide)
            return y, 16
        print("\nmade-up, test side", wide, "x as wide")
        work(fg, tg, s5[5])


def freeze():
    assert not os.path.exists(FROZEN), "already frozen"
    f = ["refined_ranges.py", "refine_b2_score.py", "refine_b_score.py", W.FROZEN, C.FROZEN, W.O + "fit.json", *(f"{W.O}refined-held-P{n}.npz" for n in W.NS), *(f"{B.RAW}{m}_P{n}.npz" for m in W.FIT for n in W.NS)]
    json.dump({"rule": RULE, "sha256": {x: R.sha(x) for x in f}}, open(FROZEN, "w", newline="\n"), indent=1)
    print("frozen", R.sha(FROZEN))


def frozen():
    j = json.load(open(FROZEN))
    assert j["rule"] == RULE and j["sha256"] == {x: R.sha(x) for x in j["sha256"]}, "something changed after the freeze"
    return W.frozen()


def run():
    arm = frozen()

    def fg(x):
        ix, y = W.load_games(arm, x.name, x.n)
        assert np.array_equal(ix, x.ix)
        return y

    def tg(n):
        y = W.results(arm, W.HELD, n)
        return y.mean(1), y.shape[1]
    json.dump(work(fg, tg, C.shifts()[5]), open(OUT, "w", newline="\n"), indent=1)


def folder():
    frozen()
    j = json.load(open(OUT))
    f, rel = NEW + "/model.json", NEW + "/reliability.json"
    M, L = json.load(open(f, encoding="utf-8")), json.load(open(rel))
    s = M["shownValue"]["shift"]
    assert "refined" not in s and [s["ranges"][n - 1] for n in W.NS] == [C.shifts()[n] for n in W.NS]
    s["refined"] = [None, None, None, {str(m): P4[m] for m in MOVES}, None]
    L["shownValue"] = M["shownValue"]
    if j["pass"]:
        L["refined"] = [None, None, None, *({str(m): j["fit"][f"P{n} m{m}"] for m in MOVES} for n in W.NS)]
    json.dump(L, open(rel, "w", newline="\n"), indent=1)
    M["reliability"]["sha256"] = hashlib.sha256(open(rel, "rb").read()).hexdigest()
    json.dump(M, open(f, "w", encoding="utf-8", newline="\n"), indent=1)
    print("updated", NEW, "ranges:", "fitted" if j["pass"] else "fixed ones stay")


if __name__ == "__main__":
    {"tiny": tiny, "freeze": freeze, "run": run, "folder": folder}[COMMAND[0]]()
