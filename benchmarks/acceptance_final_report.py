"""Tables of acceptance_final.py. CPU only. Rules in the header of acceptance_final.py."""
import glob
import json
import os
from math import exp, lgamma, log

import numpy as np

import acceptance as A
import acceptance_final as F

DEL = (.005, .01, .02)
_c = {}


def tail(k, n, p):
    """P(X >= k), X ~ Bin(n, p)"""
    if k <= 0:
        return 1.0
    if p <= 0 or p >= 1:
        return float(p >= 1)
    return sum(exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log(1 - p)) for i in range(k, n + 1))


def lower(k, n, alpha):
    """Exact (Clopper-Pearson) one-sided lower limit of a win rate."""
    k, n = int(k), int(n)
    if (k, n, alpha) not in _c:
        a, b = 0.0, k / n
        for _ in range(50):
            m = (a + b) / 2
            a, b = (m, b) if tail(k, n, m) < alpha else (a, m)
        _c[k, n, alpha] = a
    return _c[k, n, alpha]


def bounds(N, repaired=False):
    """repaired: also the states the plan prover crashed on, run again with the repaired program (NOT part of the frozen plan)."""
    lo, hi, src = np.zeros((N, 5)), np.ones((N, 5)), {}
    p = A.table(os.path.join(F.D, "prove.tsv"))
    l, h = np.zeros((N, 5)), np.ones((N, 5))
    for i, v in p.items():
        l[i], h[i] = v[:5], v[5:10]
    src["C# prover"] = (l, h)
    l, h = np.zeros((N, 5)), np.ones((N, 5))
    if os.path.exists(os.path.join(F.D, "rust.tsv")):
        for line in open(os.path.join(F.D, "rust.tsv")):
            f = line.split("\t")
            if len(f) > 3:
                l[int(f[0]), int(f[1]) - 1], h[int(f[0]), int(f[1]) - 1] = float(f[2]), float(f[3])
        src["Rust solver"] = (l, h)
    l = np.zeros((N, 5))
    for q in glob.glob(os.path.join(F.D, "bag", "*.tsv")):
        if q.endswith("-fix.tsv") and not repaired:
            continue
        ids = [int(x) for x in open(q[:-4] + ".txt").read().split()]
        for line in open(q):
            f = line.split("\t")
            if len(f) == 12:
                assert f[8] == "0" and f[9] == "0", (q, line)
                l[ids[int(f[0])], int(f[1]) - 1] = max(l[ids[int(f[0])], int(f[1]) - 1], float(f[2]))      # "crash" lines have 0; those states were run again (n<k>-fix)
    src["plan certificates"] = (l, np.ones((N, 5)))
    for l, h in src.values():
        lo, hi = np.maximum(lo, l), np.minimum(hi, h)
    lo, hi = np.maximum.accumulate(lo[:, ::-1], 1)[:, ::-1], np.minimum.accumulate(hi, 1)
    return lo, hi, src, int((lo > hi + 2e-4).sum())


def main():
    """Headline: frozen plan only. Everything else is in "extras"."""
    z = dict(np.load(os.path.join(F.D, "states.npz")))
    N, w, game, band = len(z["w"]), z["w"], z["game"], z["band"]
    lo, hi, src, conflict = bounds(N)
    P = {}
    for f in sorted(glob.glob(os.path.join(F.D, "play-*-bands*.npz"))):
        if ".tmp." in f:
            continue
        T, G = dict(np.load(f)), int(f.rsplit("-g", 1)[1][:-4])
        n = os.path.basename(f)[5:].split("-bands")[0]
        q = P.setdefault(n, dict(wins=np.zeros((N, 5), int), games=np.zeros(N, int)))
        done = T["games"] == G                                                                      # only complete, fixed counts
        q["wins"][done], q["games"][done] = T["wins"][done], T["games"][done]
    count = sum((q["games"] > 0).astype(int) for q in P.values())
    beaten = sum(int(((q["wins"] > 0) & (hi < 1e-9)).sum()) for q in P.values())                      # wins where the proof says 0: must be none

    def limits(names, lo=lo):
        k = sum((P[n]["games"] > 0).astype(int) for n in names)
        L = lo.copy()
        for n in names:
            for i in np.nonzero(P[n]["games"])[0]:
                for c in range(5):
                    L[i, c] = max(L[i, c], lower(P[n]["wins"][i, c], P[n]["games"][i], .05 / k[i]))
        return np.minimum(L, np.maximum(hi, lo))

    S = [x.rstrip("\n").split("\t") for x in open(os.path.join(F.D, "shown-states.tsv"))]
    v = np.array([[float(y) for y in x[3:8]] for x in S])
    J = [x.rstrip("\n").split("\t") for x in open(os.path.join(F.D, "shown-joined.tsv"))]
    jid, jv, jshown, jbags = np.array([int(x[0]) for x in J]), np.array([[float(y) for y in x[3:8]] for x in J]), np.array([x[2] == "1" for x in J]), np.array([int(x[1]) for x in J])

    def judge(v, L, i=slice(None), lo=lo, hi=hi):
        """0 right, 1 wrong, 2/3/4 truth within .005/.01/.02 of the shown value, 5 untested. The limits L are proofs or 95% limits."""
        d = np.floor(v * 100 + .5).astype(int)
        r2 = lambda x: np.floor(x * 100 + .5).astype(int)      # noqa: E731
        out = np.full(v.shape, 5)
        for c, x in reversed(list(enumerate(DEL))):
            out[(d / 100 - L[i] <= x + 1e-9) & (hi[i] - d / 100 <= x + 1e-9)] = 2 + c
        out[((d - .5) / 100 > hi[i] + 1e-6) | ((d + .5) / 100 <= L[i] - 1e-6)] = 1
        ex = (hi - lo)[i] <= 1e-4                                                                  # both ends proven; 2e-4: float noise at a rounding border
        out[((r2(lo[i]) == d) & (r2(hi[i]) == d)) | (ex & (np.abs(v - (lo + hi)[i] / 2) <= 2e-4))] = 0
        return out

    ng = game.max() + 1
    mult = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]

    def share(x, sel):
        ww = w * sel
        b = (mult * ww * x).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
        return [round(100 * float((ww * x).sum() / ww.sum()), 2), round(100 * float(b.std()), 2)]

    out = {"frozen": json.load(open(os.path.join(F.D, "frozen.json"))), "states": N, "games": int(ng), "conflicts_between_proofs": conflict, "wins_against_proven_zero": beaten,
           "players": {n: {"states": int((q["games"] > 0).sum()), "games": int(q["games"].sum()), "games_per_state": sorted(set(q["games"][q["games"] > 0].tolist()))} for n, q in P.items()},
           "states_per_number_of_players": np.bincount(count).tolist(), "time_ms": {"p50": float(np.median([float(x[-1]) for x in S])), "p95": float(np.quantile([float(x[-1]) for x in S], .95))},
           "cut_by_time_limit": int(sum(x[-2] == "1" for x in S)), "tables": {}, "pooled": [], "error_against_players": {}, "worst": {}}
    groups = {"all": np.ones(N, bool), "min height 0-5": band == 0, "min height 6-9": band == 1, "min height 10+": band == 2, "spawn": z["after_hold"] == 0, "after hold": z["after_hold"] == 1}
    old = [n for n in P if n.startswith("v2")]
    names = ["right", "wrong", "within 0.005", "within 0.01", "within 0.02", "untested"]
    for title, use in (("all players", list(P)), ("old net only (v2, other training line)", old)):
        L = limits(use)
        k = judge(v, L)
        t = out["tables"][title] = {}
        print("\n==", title)
        for g, sel in groups.items():
            t[g] = {"states": int(sel.sum()), "population_share": round(100 * float(w[sel].sum()), 2)}
            for n in range(5):
                x = k[:, n]
                row = {"right": share(x == 0, sel), "wrong": share(x == 1, sel), **{f"within {d}": share((x >= 2) & (x <= 2 + c), sel) for c, d in enumerate(DEL)}, "untested": share(x == 5, sel),
                       "counts": np.bincount(x[sel], minlength=6).tolist(), "too_high_over_0.02_excluded": share((np.floor(v[:, n] * 100 + .5) / 100 - L[:, n] <= .02 + 1e-9), sel)}
                t[g][f"P{n + 1}"] = row
                print(f"{g:15s} P{n + 1} " + " | ".join(f"{a} {row[a][0]:.1f}±{row[a][1]:.1f}" for a in names) + f" | too high >.02 excluded {row['too_high_over_0.02_excluded'][0]:.1f}")
            t[g]["all five"] = {"right": share((k == 0).all(1), sel), "right_or_within_0.02": share((k != 1).all(1) & (k != 5).all(1), sel), "some_wrong": share((k == 1).any(1), sel)}
            print(f"{g:15s} all five", t[g]["all five"])
        if title == "all players":
            keep, Lall = k, L
    # joined a few turns before: several bags possible
    k = judge(jv, Lall, jid)
    many = jbags > 1
    out["joined"] = {"positions": len(jid), "several_bags": int(many.sum()), "hidden_because_spread_over_0.02_or_too_many_bags": int((~jshown).sum()),
                     "values": {f"P{n + 1}": dict(zip(["right", "wrong", "within .005", "within .01", "within .02", "untested"], np.bincount(k[many & jshown, n], minlength=6).tolist())) for n in range(5)},
                     "largest_change_against_known_bag": np.abs(jv - v[jid])[many & jshown].max(0).round(4).tolist() if (many & jshown).any() else None}
    print("\njoined", out["joined"])
    # pooled loss rates: fixed counts, groups by the shown value only
    for n, q in P.items():
        for b, (l, h) in enumerate(A.BANDS):
            for c in range(5):
                s = (band == b) & (q["games"] > 0) & (v[:, c] >= .995) & (lo[:, c] < .995)
                if s.any():
                    m, x = int(q["games"][s].sum()), int(q["wins"][s, c].sum())
                    u = 1 - lower(x, m, .05)
                    out["pooled"].append(dict(player=n, min_height=f"{l}-{h}", P=c + 1, states=int(s.sum()), population_share=round(100 * float(w[s].sum()), 2), games=m, losses=m - x, states_with_a_loss=int((q["wins"][s, c] < q["games"][s]).sum()), mean_loss_upper95=round(u, 6),
                                              share_over_005_at_most=round(min(1, u / .005), 4), share_over_01_at_most=round(min(1, u / .01), 4), share_over_02_at_most=round(min(1, u / .02), 4)))
                    print(out["pooled"][-1])
    # point estimates (diagnosis): shown - best of the players' plain win rates, moved into the proven range
    m = np.max([np.where(q["games"][:, None] > 0, q["wins"] / np.maximum(q["games"], 1)[:, None], -1) for q in P.values()], 0)
    ref = np.where(m >= 0, np.clip(m, lo, np.maximum(hi, lo)), np.nan)
    for g, sel in list(groups.items())[:4]:
        out["error_against_players"][g] = {f"P{n + 1}": {"bias": [round(x / 100, 5) for x in share(np.nan_to_num(v[:, n] - ref[:, n]), sel & ~np.isnan(ref[:, n]))], "mae": [x / 100 for x in share(np.nan_to_num(np.abs(v[:, n] - ref[:, n])), sel & ~np.isnan(ref[:, n]))]} for n in range(5)}
        print(g, out["error_against_players"][g])
    for n in range(5):
        gap = np.where(keep[:, n] == 1, np.maximum(v[:, n] - hi[:, n], Lall[:, n] - v[:, n]), -1)
        out["worst"][f"P{n + 1}"] = [dict(state=int(i), min_height=int(z["minh"][i]), after_hold=bool(z["after_hold"][i]), shown=round(float(v[i, n]), 4), truth_at_least=round(float(Lall[i, n]), 4), truth_at_most=round(float(hi[i, n]), 4)) for i in np.argsort(-gap)[:8] if gap[i] > 0]
    out["proven_exact"] = {s: ((h - l) <= 1e-4).mean(0).round(4).tolist() for s, (l, h) in src.items()}
    # ---- outside the frozen plan ----
    X = out["extras"] = {}
    row = lambda k, sel: {f"P{n + 1}": {"right": share(k[:, n] == 0, sel), "wrong": share(k[:, n] == 1, sel), "within 0.02": share((k[:, n] >= 2) & (k[:, n] <= 4), sel), "untested": share(k[:, n] == 5, sel)} for n in range(5)}      # noqa: E731
    al = np.ones(N, bool)
    if glob.glob(os.path.join(F.D, "bag", "*-fix.tsv")):
        lo2, hi2, _, c2 = bounds(N, True)
        X["repaired plan prover"] = {"conflicts": c2, "all": row(judge(v, limits(list(P), lo2), lo=lo2, hi=hi2), al), "cells_that_change": (judge(v, limits(list(P), lo2), lo=lo2, hi=hi2) != keep).sum(0).tolist()}
    d0 = np.floor(v * 100 + .5)
    for name, f in (("repeat of the frozen configuration", "repeat-shown.tsv"), ("without the move-order net", "noorder-shown.tsv")):
        f = os.path.join(F.D, f)
        if os.path.exists(f):
            R = [x.rstrip("\n").split("\t") for x in open(f)]
            u = np.array([[float(y) for y in x[3:8]] for x in R])
            q = lambda T: np.array([[int(y) for y in x[18:23]] for x in T])      # noqa: E731
            X[name] = {"all": row(judge(u, Lall), al), "two_decimals_differ_from_first_run": [share(np.floor(u[:, n] * 100 + .5) != d0[:, n], al) for n in range(5)], "proven_in_60_ms": [share(q(R)[:, n] == 1, al) for n in range(5)],
                       "proven_in_60_ms_first_run": [share(q(S)[:, n] == 1, al) for n in range(5)], "cut": int(sum(x[-2] == "1" for x in R)), "p95_ms": float(np.quantile([float(x[-1]) for x in R], .95))}
    ind = os.path.join(F.D, "independence.npz")
    if os.path.exists(ind):
        t = np.load(ind)
        X["without states whose board equals a training start"] = {"dropped": int(t["same_board_as_a_training_start"].sum()), "all": row(keep, ~t["same_board_as_a_training_start"])}
        X["only boards below the range of the order net (highest column under 8)"] = {"states": int((~t["board_in_order_net_range"]).sum()), "all": row(keep, ~t["board_in_order_net_range"])}
    for k, x in X.items():
        print("extra:", k, json.dumps(x)[:1500])
    json.dump(out, open(os.path.join(A.HERE, "results", "acceptance-final-20261223.json"), "w"), indent=1)
    np.savez(os.path.join(F.D, "judged.npz"), verdict=keep, lower=Lall, lo=lo, hi=hi, shown=v)
    print("conflicts", conflict, "wins against proven zero", beaten, out["players"], out["time_ms"], "cut", out["cut_by_time_limit"], "exact", out["proven_exact"])


if __name__ == "__main__":
    main()
