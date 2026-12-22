"""Tables of value_consistency.py: value_consistency_report.py [--json <file>]. Definitions in docs/VALUE_CONSISTENCY_20261223.md.
d (drift of a move) = mean over the pieces that can be revealed of the value after the move - value before it (one T-spin less to go after a
T-spin, value 1 when none is left). Self-play: d should be 0. A human move: d must not be positive. Errors of means: whole source games as clusters."""
import json
import os
import sys

import numpy as np

import acceptance as A
import value_consistency as C

HB = [("0-5", 0, 5), ("6-9", 6, 9), ("10-20", 10, 20)]
VB = [0, .02, .1, .3, .7, .9, .98, 1.0001]


def lines(name):
    p = os.path.join(C.D, name)
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def height(h):
    return int(A.min_height(np.frombuffer(bytes.fromhex(h)[:40], "<u2")[None])[0])


def mean(x, w, c):
    """Weighted mean and its standard error with clusters c."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    if len(x) == 0:
        return {"n": 0}
    m = (w * x).sum() / w.sum()
    _, k = np.unique(c, return_inverse=True)
    e = np.bincount(k, w * (x - m))
    g = len(e)
    return {"mean": round(float(m), 5), "se": round(float(np.sqrt((e ** 2).sum() * g / max(g - 1, 1)) / w.sum()), 5), "n": len(x), "clusters": g}


def after(V, j, spin):
    """Values after the move that belong to P_(j+1) before it."""
    return np.ones(len(V)) if spin and j == 0 else V[:, j - spin]


def size(x, w):
    x, w = np.abs(x), np.asarray(w, float)
    f = lambda t: round(float((w * (x > t)).sum() / w.sum()), 4)                                    # noqa: E731
    return {"mean_abs": round(float((w * x).sum() / w.sum()), 5), "over_0.005": f(.005), "over_0.03": f(.03), "over_0.1": f(.1)}


def play(aim, z):
    L = lines(f"play-{aim}.jsonl")
    if not L:
        return None, []
    G, S = {}, []
    for e in L:
        g = G.setdefault(e["g"], {"v0": e["v"][aim - 1], "p0": e["l"][aim - 1] >= 1, "noise": 0.0})
        n, src = e["need"], int(z["game"][e["g"]])
        if "end" in e:
            g["won"] = e["end"]
        if "end" in e and e["end"] == 1:                                                            # the last T-spin: the value before it must be 1
            S.append(dict(e=e, g=e["g"], src=src, w=1, pop=z["w"][e["g"]], n=n, v=e["v"][n - 1], d=1 - e["v"][n - 1], dr=1 - e["r"][n - 1], noise=0.0, spin=1, h=height(e["s"]), low=1 - e["v"][n - 1], lower=[]))
        elif "end" in e:
            S.append(dict(e=e, g=e["g"], src=src, w=1, pop=z["w"][e["g"]], n=n, v=e["v"][n - 1], d=-e["v"][n - 1], dr=-e["r"][n - 1], noise=0.0, spin=0, h=height(e["s"]), low=-1, lower=[]))
        elif e["full"]:
            k = int(e["kind"] > 0)
            X = {q: np.array([y[q] for y in e["after"]]) for q in "vrl"}
            t = after(X["v"], n - 1, k)
            noise = t[[y["p"] for y in e["after"]].index(e["p"])] - t.mean()
            g["noise"] += noise
            S.append(dict(e=e, g=e["g"], src=src, w=e["w"], pop=z["w"][e["g"]], n=n, v=e["v"][n - 1], d=t.mean() - e["v"][n - 1], dr=after(X["r"], n - 1, k).mean() - e["r"][n - 1],
                          noise=noise, spin=k, h=height(e["s"]), low=after(X["l"], n - 1, k).mean() - e["v"][n - 1],
                          lower=[after(X["v"], j, k).mean() - e["v"][j] for j in range(n - 1)]))
    G = {k: g for k, g in G.items() if "won" in g}
    S = [s for s in S if s["g"] in G]
    q = lambda k: np.array([s[k] for s in S])                                                       # noqa: E731
    d, dr, w, src, n, v, h, pop = (q(k) for k in ("d", "dr", "w", "src", "n", "v", "h", "pop"))
    J = {"games": len(G), "moves_averaged": len(S), "drift_population": mean(d, w * pop, src), "drift_all": mean(d, w, src), "drift_search_alone": mean(dr, w, src), "size_all": size(d, w)}

    def table(groups):
        return {k: mean(d[s], w[s], src[s]) | {"search_alone": round(float((w * dr)[s].sum() / w[s].sum()), 5)} | size(d[s], w[s]) for k, s in groups.items() if s.sum() > 1}
    J["by_height"] = table({k: (h >= a) & (h <= b) for k, a, b in HB})
    J["by_n"] = table({f"P_{k}": n == k for k in range(1, 6)})
    J["by_value"] = table({f"{a}-{min(b, 1)}": (v >= a) & (v < b) for a, b in zip(VB, VB[1:])})
    J["by_height_and_n"] = table({f"{k} P_{m}": (h >= a) & (h <= b) & (n == m) for k, a, b in HB for m in range(1, 6)})
    J["by_height_and_value"] = table({f"{k} {a}-{min(b, 1)}": (h >= lo) & (h <= hi) & (v >= a) & (v < b) for k, lo, hi in HB for a, b in zip(VB, VB[1:])})
    J["by_move"] = table({"t-spin": q("spin") == 1, "other": q("spin") == 0})
    low = q("low")
    J["proven_too_low"] = {"moves": int((low > 1e-3).sum()), "over_0.01": int((low > .01).sum()), "largest": round(float(low.max()), 4)}
    r = [(s["g"], x) for s in S for x in s["lower"]]
    J["other_layers_rise"] = {"note": "P_j with j below the aim: the move is not chosen for it, so only a rise is an error", "share_over_0.005": round(float(np.mean([x > .005 for _, x in r])), 4), "share_over_0.03": round(float(np.mean([x > .03 for _, x in r])), 4)}
    # outcome against the first value. The reveal sum has mean 0, so outcome - sum has the same mean and less noise
    v0, won, y = (np.array([g[k] for g in G.values()]) for k in ("v0", "won", "noise"))
    y = won - y
    ps, pw = z["game"][list(G)], z["w"][list(G)]
    hg = z["minh"][list(G)]
    cal = {}
    for name, s in ({"all, population": v0 >= 0} | {f"value {a}-{min(b, 1)}": (v0 >= a) & (v0 < b) for a, b in zip(VB, VB[1:])} | {f"height {k}": (hg >= a) & (hg <= b) for k, a, b in HB}).items():
        if s.sum() < 2:
            continue
        u = pw[s] if "population" in name else np.ones(s.sum())
        cal[name] = {"games": int(s.sum()), "first_value": round(float((u * v0[s]).sum() / u.sum()), 4), "won": mean(won[s], u, ps[s]), "won_less_noise": mean(y[s], u, ps[s]), "gap": mean(y[s] - v0[s], u, ps[s])}
    J["calibration"] = cal
    pr = np.array([g["p0"] for g in G.values()])
    J["proven_1_at_start"] = {"games": int(pr.sum()), "lost_by_the_moves_of_the_search": int((pr & (won == 0)).sum())}
    return J, S


def human():
    H = lines("human.jsonl")
    if not H:
        return None, []
    z = dict(np.load(os.path.join(C.D, "pairs.npz")))
    ok = [e for e in H if e["legal"]]
    i = np.array([e["i"] for e in ok])
    k = [int(e["kind"] > 0) for e in ok]
    V = np.array([e["v"] for e in ok])
    get = lambda q: np.array([[after(np.array([y[q] for y in e["after"]]), j, s).mean() - e["v"][j] if e["after"] else -9 for j in range(5)] for e, s in zip(ok, k)])   # noqa: E731
    D, low, same = get("v"), get("l"), np.array([e["same"] for e in ok])
    band, src = z["band"][i], z["game"][i]
    w = z["share"][band] / np.bincount(band, minlength=3)[band]
    R = np.maximum(D, 0)
    J = {"positions": len(H), "move_not_in_the_model": len(H) - len(ok), "used": len(ok), "games": len(np.unique(src))}

    def row(s):
        m = R[s].max(1)
        return {"positions": int(s.sum()), "any_P_rises_over_0.005": mean(m > .005, w[s], src[s]), "over_0.01": mean(m > .01, w[s], src[s]), "over_0.03": mean(m > .03, w[s], src[s]), "over_0.1": mean(m > .1, w[s], src[s]),
                "mean_rise_P1_P5": [mean(R[s][:, j], w[s], src[s])["mean"] for j in range(5)], "over_0.01_P1_P5": [mean(R[s][:, j] > .01, w[s], src[s])["mean"] for j in range(5)],
                "largest": round(float(m.max()), 3), "proven_too_low_over_0.001": int((low[s].max(1) > .001).sum()), "over_0.01_proven": int((low[s].max(1) > .01).sum())}
    J["all_population"] = row(band >= 0)
    J["by_height"] = {n: row(band == b) for b, (n, _, _) in enumerate(HB)}
    J["same_move_as_the_search_P5"] = {n: row((band == b) & (same[:, 4] == t)) for b, (nn, _, _) in enumerate(HB) for t, n in ((1, nn + " same"), (0, nn + " other"))}
    tall = band == 2
    J["tall_by_value"] = {f"P_{j + 1} {a}-{min(b, 1)}": {"positions": int(s.sum()), "over_0.01": mean(D[s, j] > .01, w[s], src[s]), "over_0.03": mean(D[s, j] > .03, w[s], src[s]), "mean_rise": mean(R[s, j], w[s], src[s])}
                          for j in (1, 4) for a, b in zip(VB, VB[1:]) for s in [tall & (V[:, j] >= a) & (V[:, j] < b)] if s.sum() > 20}
    return J, [dict(e=e, d=D[t], low=low[t], h=int(z["minh"][e["i"]])) for t, e in enumerate(ok)]


def r2(x):
    return np.floor(np.asarray(x) * 100 + .5).astype(int)


def frame(z):
    F = lines("frame.jsonl")
    if not F:
        return None
    i = np.array([e["i"] for e in F])
    band, w, src = z["band"][i], z["w"][i], z["game"][i]
    run = [e["runs"][0] for e in F]
    final, whole = np.array([r["v"] for r in run]), np.array([e["whole"]["v"] for e in F])
    early = np.array([r["early"] or r["v"] for r in run])
    has, cut, proof = np.array([r["early"] is not None for r in run]), np.array([r["cut"] for r in run]) == 1, np.array([r["proof"] for r in run]) == 1
    wait = np.array([r["ms"] - r["atms"] if r["early"] else 0 for r in run])

    def change(a, b, s):
        if s.sum() < 2:
            return {"positions": int(s.sum())}
        m = np.abs(a - b)[s].max(1)
        return {"positions": int(s.sum()), "shown_2_decimals_differ": mean((r2(a) != r2(b))[s].any(1), w[s], src[s]), "over_0.01": mean(m > .01, w[s], src[s])["mean"], "over_0.03": mean(m > .03, w[s], src[s])["mean"], "largest": round(float(m.max()), 3)}
    groups = {"all": band >= 0} | {n: band == b for b, (n, _, _) in enumerate(HB)}
    J = {"positions": len(F), "ms": {q: round(float(np.quantile([r["ms"] for r in run], q)), 1) for q in (.5, .95, .99, 1)}, "cut": mean(cut, w, src), "proof_missing": mean(~proof, w, src), "first_value_published": mean(has, w, src),
         "wait_from_first_to_final_ms": {q: round(float(np.quantile(wait[has], q)), 1) for q in (.5, .95, 1)} if has.any() else {},
         "first_to_final": {k: change(early, final, s & has) for k, s in groups.items()},
         "cut_to_whole": {k: change(final, whole, s & cut) for k, s in groups.items()},
         "uncut_to_whole": {k: change(final, whole, s & ~cut) for k, s in groups.items()},
         "same_position_again": {k: change(final, np.array([e["runs"][1]["v"] for e in F]), s) for k, s in groups.items()}}
    t = np.array(["held" in e for e in F])
    held = np.array([e["held"]["v"] if "held" in e else e["whole"]["v"] for e in F]) - whole
    J["after_pressing_hold"] = {"positions": int(t.sum()), "rises_over_0.005_impossible": mean((held[t] > .005).any(1), w[t], src[t]), "rises_over_0.03": mean((held[t] > .03).any(1), w[t], src[t]), "falls_over_0.03_hold_was_not_best": mean((held[t] < -.03).any(1), w[t], src[t])}
    t = np.array(["bags" in e for e in F])
    if t.any():
        sp = np.array([np.max(np.subtract(e["bags"]["max"], e["bags"]["min"])) for e in F if "bags" in e])
        J["bag_unknown"] = {"positions": int(t.sum()), "hidden_spread_over_0.02": mean(sp > .02, w[t], src[t]), "shown_mean_to_known_bag": change(np.array([e["bags"]["v"] if "bags" in e else e["whole"]["v"] for e in F]), whole, t & (np.array([0 if "bags" not in e else np.max(np.subtract(e["bags"]["max"], e["bags"]["min"])) for e in F]) <= .02))}
    return J


def plan(z):
    """The leaf behind the value, valued again after the 6 placements (blind) and the usual play over the same draws (again)."""
    P = lines("plan.jsonl")
    if not P:
        return None
    G = np.load(os.path.join(C.D, "plan-start.npy"))
    src, one = z["game"][G[[e["i"] for e in P]]], np.ones(len(P))
    v = np.array([e["v"][0] for e in P])
    end = np.array([1.0 if e["left"] == 0 else 0.0 if e["left"] < 0 else e["chain"][-1] for e in P])
    blind = np.array([np.mean(e["blind"]) for e in P])
    path = np.array([np.mean(e["again"], 0) for e in P])
    d8 = np.array([np.array(e["again"])[:, 5] - np.array(e["blind"]) for e in P])
    J = {"positions": len(P), "draws": len(P[0]["blind"]), "value": mean(v, one, src), "value_at_the_end_of_the_line": mean(end - v, one, src), "leaf_valued_again_minus_value": mean(blind - v, one, src),
         "looking_again_minus_blind": mean(path[:, 5] - blind, one, src), "looking_again_minus_value": mean(path[:, 5] - v, one, src), "looking_again_minus_value_after_k_moves": [mean(path[:, k] - v, one, src) for k in range(6)],
         "share_of_draws_looking_again_worse_by_0.03": round(float((d8 < -.03).mean()), 3)}
    J["by_value"] = {f"{a}-{b}": {"positions": int(s.sum()), "leaf": mean((blind - v)[s], one[s], src[s]), "again": mean((path[:, 5] - v)[s], one[s], src[s])} for a, b in zip(VB[1:], VB[2:-1]) for s in [(v >= a) & (v < b)] if s.sum() > 5}
    n = np.array([e["need"] for e in P])
    J["by_n"] = {f"P_{k}": {"positions": int(s.sum()), "leaf": mean((blind - v)[s], one[s], src[s]), "again": mean((path[:, 5] - v)[s], one[s], src[s])} for k in range(1, 6) for s in [n == k] if s.sum() > 5}
    return J


def worst_list(S, count):
    """The largest |d| of self-play, one per game."""
    out, used = [], set()
    for s in sorted(S, key=lambda s: -abs(s["d"])):
        if s["g"] not in used and "after" in s["e"]:
            used.add(s["g"])
            out.append(s)
        if len(out) == count:
            break
    return out


if __name__ == "__main__":
    z = A.load()
    J = {"date": "2026-12-23", "definition": __doc__, "play": {}}
    for aim in (5, 3, 2):
        J["play"][str(aim)], S = play(aim, z)
        if aim == 5:
            S5 = S
    J["human"], H = human()
    J["frame"] = frame(z)
    J["plan"] = plan(z)
    p = os.path.join(C.D, "causes.json")
    J["worst_cases"] = json.load(open(p)) if os.path.exists(p) else None
    if "--json" in sys.argv:
        json.dump(J, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    else:
        print(json.dumps(J, indent=1))
