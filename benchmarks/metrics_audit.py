"""Are the other T-spin evaluations next to P_1..P_5 consistent with them (docs/METRICS_AUDIT_20261223.md)?
    metrics_audit.py audit      contradictions on screen, old states with the weights of real play; the values with and without the clamps of the app (ContinuationMetrics.Fit)
    metrics_audit.py freeze     rule of the repair + hashes -> results/metrics-repair-frozen.json, before it is compared with played games
    metrics_audit.py repair     effect on the numbers and comparison with the games of M6_EVALS -> results/metrics-audit-20261223.json (together with audit and exact)
Input: results/m2/metrics-audit/<set>-<model>.tsv from a private copy of the app path (search and proof as shown, without the 80 ms limit), <set>-exact.tsv from an
enumeration of every line of play. Sets: acc = first acceptance sample, final = second one (used up before), played = the 1,200 states x 32 games of M6_EVALS. Old replays only."""
import hashlib
import json
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
O = "results/m2/metrics-audit/"
HALF = .005 + 1e-9
S, A, K, F, Q, D = 0, 10, 20, 24, 38, 40


def lowest(name):
    b = np.fromfile(O + name + ".bin", np.uint8).reshape(-1, 49)
    r = np.ascontiguousarray(b[:, :40]).view("<u2").astype(int)
    return (((r[:, :, None] >> np.arange(10)) & 1) * np.arange(1, 21)[None, :, None]).max(1).min(1)


def load(name, model):
    L = [x.rstrip("\n").split("\t") for x in open(O + f"{name}-{model}.tsv", encoding="utf-8")]
    v = np.array([[float(x) for x in l[1:91]] for l in L])      # P 5, raw 41, fitted 41, visible T, spin now, dead end
    return dict(P=v[:, :5], raw=v[:, 5:46], fit=v[:, 46:87], visible=v[:, 87].astype(int), now=v[:, 88] > 0, dead=v[:, 89] > 0, words=[l[-1] for l in L], row=[l[-3] for l in L], numbers=[l[-2].split() for l in L])


def weights(name):
    if name == "acc":
        z = np.load("results/m2/acceptance/states.npz")
        import acceptance as X
        z = X.load()
        return z["w"] / z["w"].sum(), z["game"]
    if name == "final":
        z = np.load("results/m2/acceptance-final/states.npz")
        return z["w"] / z["w"].sum(), z["game"]
    z = np.load("results/m2/m6/evals1/test-final-states.npz")
    return z["band_share"][z["band"]] / np.bincount(z["band"])[z["band"]], np.arange(len(z["band"]))


def share(x, w, g):
    m = (w * x).sum() / w.sum()
    r = np.bincount(g, w * (x - m))
    k = (np.bincount(g, w) > 0).sum()
    return [round(100 * float(m), 2), round(100 * float(np.sqrt((r ** 2).sum() * k / max(k - 1, 1)) / w.sum()), 2)]


def aim(P):
    return np.where(P[:, 4] >= .02, 5, np.where(P[:, 2] >= .02, 3, 1))


def checks(d, v):
    """name -> (contradiction, size). v: the 41 values. Above .005 only: less cannot be seen in 2 decimals."""
    P, count = d["P"], v[:, :10].sum(1)
    m = aim(P)
    floor = m * P[np.arange(len(P)), m - 1]
    up = lambda a, b: (a - b > HALF, a - b)      # noqa: E731
    r = {"F_7 > P_1": up(v[:, F + 6], P[:, 0]), "F_14 > P_1": up(v[:, F + 13], P[:, 0]), "F_7 > F_14": up(v[:, F + 6], v[:, F + 13]), "Q_1 > P_1": up(v[:, Q], P[:, 0]), "Q_2 > P_2": up(v[:, Q + 1], P[:, 1]),
         "count > P_1 + .. + P_5 + 5 P_5": up(count, P.sum(1) + 5 * P[:, 4]), "count < 5 P_5 (3 P_3, P_1 when that is the aim)": up(floor, count),
         "count < P_1 + .. + P_5 (possible: another way to play)": up(P.sum(1), count), "count < Q_1 + Q_2": up(v[:, Q] + v[:, Q + 1], count), "attack < 4 Q_1 + 4 Q_2": up(4 * v[:, Q] + 4 * v[:, Q + 1], v[:, A + 9])}
    for n in range(5):
        r[f"S_{n + 1} > P_{n + 1}"] = up(v[:, n], P[:, n])
    r["count seen in 1 decimal: below 5.0 while P_5 is shown as 1.00"] = ((np.floor(P[:, 4] * 100 + .5) >= 100) & (np.floor(count * 10 + .5) < 50), 5 - count)
    w = d["words"]
    has = lambda t: np.array([t in x for x in w])      # noqa: E731
    r["word TSD, but Q_1 < .75"] = (has("TSD になりそう") & (v[:, Q] < .75 - HALF), .75 - v[:, Q])
    r["word mini or TSD likely, but P_1 < .75"] = (has("になりそう") & (P[:, 0] < .75 - HALF), .75 - P[:, 0])
    r["word T usable at once, but P_1 < .6"] = (has("すぐ T-spin に使えそう") & (P[:, 0] < .6 - HALF), .6 - P[:, 0])
    k = np.clip(d["visible"], 1, 14)
    r["word T usable at once, but less within its turn"] = (has("すぐ T-spin に使えそう") & (d["visible"] > 0) & (v[np.arange(len(v)), F + k - 1] < .6 - HALF), .6 - v[np.arange(len(v)), F + k - 1])
    r["word T not usable at once, but a T-spin within its turn >= .7 without a held T"] = (has("すぐには") & (d["visible"] > 0) & (d["hold"] != 5) & (v[np.arange(len(v)), F + k - 1] >= .7) & ~d["now"], v[np.arange(len(v)), F + k - 1])
    return r


def audit(out=True):
    R = {}
    for m in ("W45", "D"):
        parts = []
        for s in ("acc", "final"):
            d = load(s, m)
            d["hold"] = np.fromfile(O + s + ".bin", np.uint8).reshape(-1, 49)[:, 40] % 8
            w, g = weights(s)
            parts.append((d, w, g, np.digitize(lowest(s), [6, 10])))
        for kind in ("raw", "fit"):
            C = [checks(d, d[kind]) for d, *_ in parts]
            n0 = len(parts[0][1])
            w, g, b = np.r_[parts[0][1] / 2, parts[1][1] / 2], np.r_[parts[0][2], parts[1][2] + parts[0][2].max() + 1], np.r_[parts[0][3], parts[1][3]]
            for name in C[0]:
                x, z = np.r_[C[0][name][0], C[1][name][0]], np.r_[C[0][name][1], C[1][name][1]]
                r = {"share of positions as in play %": share(x, w, g), "first / final sample": [round(100 * float(w[:n0][x[:n0]].sum() * 2), 2), round(100 * float(w[n0:][x[n0:]].sum() * 2), 2)],
                     "by lowest column 0-5, 6-9, 10+": [round(100 * float((w * x)[b == k].sum() / w[b == k].sum()), 2) for k in range(3)], "states": int(x.sum())}
                if x.any():
                    o = np.sort(z[x])
                    r["size median, p90, max"] = [round(float(np.quantile(o, q)), 3) for q in (.5, .9, 1)]
                R.setdefault(name, {})[f"{m} {'as shown' if kind == 'fit' else 'before the clamps'}"] = r
        P, raw = np.r_[parts[0][0]["P"], parts[1][0]["P"]], np.r_[parts[0][0]["raw"], parts[1][0]["raw"]]
        ok = ~np.isnan(raw[:, 0])
        for n in range(5):
            e = np.where(ok, raw[:, n] - P[:, n], 0)
            R.setdefault("metric net S_n - shown P_n", {})[f"{m} P{n + 1}"] = {"mean": round(float((w * e).sum()), 4), "mean abs": round(float((w * np.abs(e)).sum()), 4), "mean abs by band": [round(float((w * np.abs(e))[b == k].sum() / w[b == k].sum()), 4) for k in range(3)], "mean by band": [round(float((w * e)[b == k].sum() / w[b == k].sum()), 4) for k in range(3)]}
    if out:
        for k, v in R.items():
            print(k)
            for m, x in v.items():
                print("    ", m, x)
    return R


RULE = """Only contradiction left on screen: the count of T-spins (row, 1 decimal) is below m P_m, although the note on screen says that the play aims at m T-spins (m = 5 when
P_5 >= .02, else 3 when P_3 >= .02, else 1): such a play reaches every n <= m at least as often as m. Variants, all after the clamps of today:
  now   nothing
  L     S_n = max(S_n, P_m) for n <= m (never above P_n, because P_n >= P_m)
  T     L, and for m = 5 the tail follows P_5: S_n = raw S_n * P_5 / raw S_5 for n = 6 .. 10 (at most P_5)
  hide  no count where it is more than .05 below m P_m
Adopted: L, when (1) no count is left below m P_m; (2) on the 1,200 states x 32 games of M6_EVALS the mean abs error of the count, weighted as in play, is not above "now" by more
than 2 paired SE; (3) the mean signed error of the count is within .15 in each of the four height bands. T instead of L only if its mean abs error is below that of L by more than 2
paired SE and (3) holds. "hide" if neither L nor T passes. Nothing else changes (F_7, F_14, Q_1, Q_2, attack, words).
Known limit: those games were played by the player of the metrics net (run9), who is weaker than the player behind P_n now (run15). So the comparison is against L and T.
Reported besides: S_5 against the P_5 games of run15 on 1,000 held-out undecided states (fit-val-run15.pt).""".split("\n")
FROZEN = "results/metrics-repair-frozen.json"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def freeze():
    assert not os.path.exists(FROZEN)
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE, "sha256": {k: sha(k) for k in ("metrics_audit.py", "results/m2/m6/evals1/test-final-states.npz", O + "played.bin", "results/m2/m6/exact/fit-val-run15.pt")}}, open(FROZEN, "w", newline="\n"), indent=1)
    print(sha(FROZEN))


def variant(d, name):
    v, P = d["fit"].copy(), d["P"]
    m = aim(P)
    pm = P[np.arange(len(P)), m - 1]
    if name in ("L", "T"):
        for n in range(5):
            v[:, n] = np.where(n < m, np.maximum(v[:, n], np.minimum(pm, P[:, n])), v[:, n])
    if name == "T":
        s = np.where((m == 5) & (d["raw"][:, 4] > 1e-9), P[:, 4] / np.maximum(d["raw"][:, 4], 1e-9), np.nan)
        for n in range(5, 10):
            v[:, n] = np.where(np.isnan(s), v[:, n], np.minimum(d["raw"][:, n] * np.nan_to_num(s), P[:, 4]))
    return v, m * pm


def paired(x, w):
    k = w > 0
    m = float((w * x).sum() / w.sum())
    return [round(m, 4), round(float(np.sqrt((w[k] ** 2 * (x[k] - m) ** 2).sum()) / w.sum()), 4)]


def repair():
    j = json.load(open(FROZEN))
    assert not [k for k, h in j["sha256"].items() if sha(k) != h], "changed since the freeze"
    R = {"frozen": sha(FROZEN), "contradictions": audit(False), "repair": {}}
    z = np.load("results/m2/m6/evals1/test-final-states.npz")
    y = z["played"][:, :10].sum(1)
    w, band = weights("played")[0], z["band"]
    import torch
    t = torch.load("results/m2/m6/exact/fit-val-run15.pt", map_location="cpu", weights_only=False)["wins"][5].numpy().astype(float).mean(1)
    for m in ("W45", "D"):
        d = load("played", m)
        ok = ~np.isnan(d["raw"][:, 0])
        q = R["repair"][m] = {"states without values (no move)": int((~ok).sum())}
        W, E = w * ok, {}
        for n in ("now", "L", "T"):
            v, floor = variant(d, n)
            c = np.nan_to_num(v[:, :10].sum(1))
            e = E[n] = c - y
            hidden = floor - c > .05
            q[n] = {"count below m P_m %": round(100 * float((W * (floor - c > HALF)).sum() / W.sum()), 3), "would be hidden %": round(100 * float((W * hidden).sum() / W.sum()), 3), "signed": paired(e, W), "abs": paired(np.abs(e), W), "abs - now": paired(np.abs(e) - np.abs(E["now"]), W),
                    "signed by band 0-2, 3-5, 6-9, 10+": [paired(e, W * (band == b))[0] for b in range(4)], "abs by band": [paired(np.abs(e), W * (band == b))[0] for b in range(4)], "changed states": int((np.abs(e - E["now"]) > HALF).sum())}
            if n != "now":
                x = np.abs(e - E["now"]) > HALF
                q[n]["where it changes"] = {"signed now": paired(E["now"], W * x), "signed": paired(e, W * x), "abs now": paired(np.abs(E["now"]), W * x), "abs": paired(np.abs(e), W * x)} if x.any() else {}
        q["T abs - L"] = paired(np.abs(E["T"]) - np.abs(E["L"]), W)
        for k, i in (("F_7", F + 6), ("F_14", F + 13), ("Q_1", Q)):
            e = np.nan_to_num(d["fit"][:, i]) - z["played"][:, i]
            q[k + " today against the games"] = {"signed": paired(e, W), "abs": paired(np.abs(e), W), "signed by band": [paired(e, W * (band == b))[0] for b in range(4)]}
        good = lambda n: abs(q[n]["abs - now"][0]) <= 2 * q[n]["abs - now"][1] or q[n]["abs - now"][0] < 0      # noqa: E731
        near = lambda n: all(abs(x) <= .15 for x in q[n]["signed by band 0-2, 3-5, 6-9, 10+"])      # noqa: E731
        L, Tt = good("L") and near("L") and q["L"]["count below m P_m %"] == 0, near("T") and q["T"]["count below m P_m %"] == 0 and q["T abs - L"][0] < -2 * q["T abs - L"][1]
        q["checks"] = {"L": [q["L"]["count below m P_m %"] == 0, good("L"), near("L")], "T better than L": Tt}
        q["choice"] = "T" if Tt else "L" if L else "hide"
        if os.path.exists(O + f"val-{m}.tsv"):
            d = load("val", m)
            q["S_5 against the games of run15, 1,000 undecided states"] = {"now": paired(d["fit"][:, 4] - t, np.ones(1000)), "L": paired(variant(d, "L")[0][:, 4] - t, np.ones(1000)), "count now -> L": [round(float(variant(d, k)[0][:, :10].sum(1).mean()), 3) for k in ("now", "L")]}
        print(m, json.dumps(q, indent=1))
    if os.path.exists(O + "exact.json"):
        R["exact"] = json.load(open(O + "exact.json"))
    json.dump(R, open("results/metrics-audit-20261223.json", "w", newline="\n"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    sys.argv = sys.argv[:1]
    {"audit": audit, "freeze": freeze, "repair": repair}[c]()
