"""One check of the frozen reliability rule on the fresh states of acceptance_final.py. Rule, criteria and consequences are fixed before any
of those files is opened (freeze); no number of the rule is chosen here.
    reliability_test.py freeze <reliability.json>       -> results/reliability-frozen-20261223.json
    reliability_test.py run <check.tsv> [<out.json>]    check.tsv: ContinuationRuntime.Bench reliability-check of acceptance-final/states49.bin (the shipped code)
Reference: proofs (long searches), and per player the win rate of a fixed number of games per state without a stop rule. Win rates are LOWER
BOUNDS of the optimum. 'Too low' can not be excluded for a value below 1; a value shown as 1.00 can not be too low.

Criteria
 T1  A by proof: no value whose long proof differs by more than .005 from it.
 T2  A for a shown 1.00 without a proof, for every P_n and band of min height that has such values: the share of values that are more than .005
     too high is below 5% at 95% confidence. Two valid bounds, .05 split between them and between the players, the smaller one counts:
     mean loss rate (Markov: share <= upper limit / .005), and states with a loss (share <= upper limit of their share / (1 - .995^games)).
     A band that fails or has too few games: A is switched off there (class B at best) in the delivered file.
 T3  B: at least 90% of the values are within .05 of the reference, game noise allowed for (1.645 standard errors).
 T4  90% ranges of B and C without a proof: at least 85% contain the reference, noise allowed for, among the values with noise below a third of the range.
     If T3 or T4 fails, the ranges are not delivered as '90%' and the report says so."""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, "results", "reliability-frozen-20261223.json")


def sha(p):
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def freeze(rule):
    assert not os.path.exists(FROZEN), "already frozen"
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rule_sha256": sha(rule), "test_script_sha256": sha(os.path.abspath(__file__)), "fit_script_sha256": sha(os.path.join(HERE, "reliability_fit.py")), "rule": json.load(open(rule))},
              open(FROZEN, "w", newline="\n"), indent=1)
    print(open(FROZEN).read()[:420])


def run(path, out=None):
    import acceptance as A
    import acceptance_final as F
    import acceptance_final_report as R
    fz = json.load(open(FROZEN))
    assert fz["test_script_sha256"] == sha(os.path.abspath(__file__)), "the criteria were changed after the freeze"
    done = lambda f, w: w in open(os.path.join(F.D, f)).read()      # noqa: E731
    assert done("gpu.log", "GPUDONE") and done("cpu.log", "CPUDONE"), "the sample is not complete"
    z = dict(np.load(os.path.join(F.D, "states.npz")))
    N, w, band, game = len(z["w"]), z["w"], z["band"], z["game"]
    lo, hi, _, conflict = R.bounds(N)
    # check.tsv: state, then for n = 1..5: shown, class (0 A by proof, 1 A shown 1.00, 2 B, 3 C), low, high; cut
    T = np.array([[float(x) for x in l.split("\t")] for l in open(path)])
    T = T[np.argsort(T[:, 0])]
    assert len(T) == N
    v, k, a, b, cut = T[:, 1:21:4], T[:, 2:21:4].astype(int), T[:, 3:21:4], T[:, 4:21:4], T[:, 21] > 0
    P = {}
    for n, f, bands, G in (("run10f", "play-run10f@64.5-bands12-g190.npz", (1, 2), 190), ("v2 12", "play-v2@b16d5-bands12-g190.npz", (1, 2), 190), ("v2 0", "play-v2@b16d5-bands0-g150.npz", (0,), 150)):
        t = dict(np.load(os.path.join(F.D, f)))
        assert (t["games"][np.isin(band, bands)] == G).all(), f
        P[n] = (t["wins"], t["games"], bands, G)
    J = {"frozen": {x: fz[x] for x in ("time", "rule_sha256", "test_script_sha256")}, "states": N, "cut": int(cut.sum()), "proofs_in_conflict": conflict}
    ex = hi - lo <= 1e-4
    mid = (lo + hi) / 2
    s = (k == 0) & ex
    J["T1"] = {"values": int((k == 0).sum()), "solved": int(s.sum()), "off_by_more_than_.005": int((np.abs(v - mid)[s] > .005 + 2e-4).sum())}
    J["T1"]["pass"] = J["T1"]["off_by_more_than_.005"] == 0
    print("T1", J["T1"])
    J["T2"] = []
    top = k == 1
    for n in range(5):
        for q in range(3):
            i = top[:, n] & (band == q)
            if not i.any():
                continue
            row = {"P": n + 1, "min_height": "0-5 6-9 10+".split()[q], "states": int(i.sum()), "population_share": round(100 * float(w[i].sum()), 2), "solved": int((i & ex[:, n]).sum()), "solved_and_wrong": int((i & (hi[:, n] < .995)).sum()), "players": {}}
            open_ = i & (lo[:, n] < .995)                              # what a proof settles needs no games
            row["proven_right"] = int((i & ~open_).sum())
            use = [x for x in P if q in P[x][2]]
            best = 1.0 if open_.any() else 0.0
            for x in use:
                win, games, _, G = P[x]
                m, W = int(open_.sum()), int(win[open_, n].sum())
                if not m:
                    continue
                al = .05 / len(use) / 2
                bad = int((win[open_, n] < G).sum())
                u1 = min(1, (1 - R.lower(W, m * G, al)) / .005)
                u2 = min(1, (1 - R.lower(m - bad, m, al)) / (1 - .995 ** G))
                row["players"][x.split()[0]] = {"states": m, "games": m * G, "losses": m * G - W, "states_with_a_loss": bad, "most_losses_in_a_state": int((G - win[open_, n]).max()), "share_over_.005_at_most": [round(u1, 4), round(u2, 4)]}
                best = min(best, u1, u2)
            row["share_over_.005_at_most"] = round((best * open_.sum() + row["solved_and_wrong"]) / i.sum(), 4)
            row["pass"] = bool(row["share_over_.005_at_most"] < .05 and row["solved_and_wrong"] == 0)
            J["T2"].append(row)
            print("T2", row)
    # reference for the ranges: proven value, else the better of the players' plain rates (190 or 150 games: the luck of a maximum of two is inside the noise allowed for)
    ref, se = np.where(ex, mid, np.nan), np.zeros((N, 5))
    rate, err = np.full((N, 5), -1.0), np.zeros((N, 5))
    for win, games, bands, G in P.values():
        i = np.isin(band, bands)
        p = win / G
        e = np.sqrt((win + 1) / (G + 2) * (1 - (win + 1) / (G + 2)) / G)
        better = i[:, None] & (p > rate)
        rate, err = np.where(better, p, rate), np.where(better, e, err)
    ref, se = np.where(ex, mid, np.clip(rate, lo, np.maximum(hi, lo))), np.where(ex, 0, err)
    e = ref - v
    inside = (e >= -(np.sqrt((a - v) ** 2 + (1.645 * se) ** 2)) - 1e-6) & (e <= np.sqrt((b - v) ** 2 + (1.645 * se) ** 2) + 1e-6)
    share = lambda x, s: None if not s.any() else [round(float(x[s].mean()), 4), int(s.sum())]      # noqa: E731
    B, C = k == 2, k == 3
    clear = (se < (b - a) / 3) & (B | C)
    J["T3"] = {"within_.05": share(np.abs(e) <= .05 + 1.645 * se, B), **{f"P{n + 1}": share((np.abs(e) <= .05 + 1.645 * se)[:, n], B[:, n]) for n in range(5)}, "typical_error_minus_noise": round(float(np.sqrt(max((e[B] ** 2 - se[B] ** 2).mean(), 0))), 4)}
    J["T3"]["pass"] = J["T3"]["within_.05"][0] >= .9
    J["T4"] = {"inside": share(inside, clear), "class B": share(inside, clear & B), "class C": share(inside, clear & C), **{f"P{n + 1}": share(inside[:, n], clear[:, n]) for n in range(5)}, **{f"min height {'0-5 6-9 10+'.split()[q]}": share(inside, clear & (band == q)[:, None]) for q in range(3)},
               "after hold": share(inside, clear & (z["after_hold"] == 1)[:, None]), "cut": share(inside, clear & cut[:, None]), "too_high": share(e < 0, clear & ~inside), "typical_error_minus_noise_of_C": round(float(np.sqrt(max((e[C] ** 2 - se[C] ** 2).mean(), 0))), 4)}
    J["T4"]["pass"] = J["T4"]["inside"][0] >= .85
    print("T3", J["T3"], "\nT4", J["T4"])
    ng = game.max() + 1
    mult = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]
    J["classes"] = {}
    for g, s in (("all", band >= 0), ("0-5", band == 0), ("6-9", band == 1), ("10+", band == 2), ("after hold", z["after_hold"] == 1)):
        J["classes"][g] = {}
        for n in range(5):
            r = []
            for c in range(4):
                ww = w * s
                bs = (mult * ww * (k[:, n] == c)).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
                r.append([round(100 * float((ww * (k[:, n] == c)).sum() / ww.sum()), 1), round(100 * float(bs.std()), 1)])
            J["classes"][g][f"P{n + 1}"] = dict(zip(("A proven", "A shown 1.00", "B", "C"), r))
        print(f"{g:10s} " + " | ".join(f"P{n + 1} " + "/".join(f"{x[0]:.1f}" for x in J["classes"][g][f"P{n + 1}"].values()) for n in range(5)))
    J["top_allowed"] = [[bool(n > 0 and not any(x["P"] == n + 1 and x["min_height"] == h and not x["pass"] for x in J["T2"])) for h in ("0-5", "6-9", "10+")] for n in range(5)]
    print("top_allowed", J["top_allowed"])
    json.dump(J, open(out or os.path.join(HERE, "results", "reliability-test-20261223.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.argv = sys.argv[:1]
    {"freeze": freeze, "run": run}[a[0]](*a[1:])
