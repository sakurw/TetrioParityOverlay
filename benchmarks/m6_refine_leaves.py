"""More leaves for the large net in the search of m6_refine.py: 32 (now), 64, 128 at the root and at the later steps. Docs: REFINER_ENGINE_20261223.md.
    m6_refine_leaves.py rule | run | score | confirm      -> results/refiner-leaves-20261223.json
The mix (search maximum, net value of the chosen move -> shown value) of P_4 and P_5 is fitted again for every number of leaves, on root values, always without the replay games it is scored on.
All settings of a position are run one after the other in random order, so their times are paired. STOP file as in m6_refine.py."""
import json
import os
import pickle
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT, RAW = "results/refiner-leaves-20261223.json", "results/m2/m6/rollout/leaves"
SET = [(32, 32), (64, 32), (128, 32), (32, 64), (32, 128), (64, 64), (128, 128)]
MS = (0, 1, 2, 4)
RULE = {"adopt if": ["squared distance to run15's win rate (P_4 and P_5, 1,000 validation positions, noise of 16 games removed) at m = 0 or at m = 2 falls against 32 / 32 with change + 2 paired SE <= -5%",
                     "not worse on the 167 old positions at that m (point estimate, same undecided values)", "|signed error of exact P_2| <= .02 at m = 0 and m = 1 (P_2 uses no more), inside the proof bounds of the app",
                     "time until m = 2 (m = 0 if only m = 0 passes) at most 15% longer: median of the paired ratios"],
        "both sides": "mix of P_4 / P_5 fitted for the number of leaves by 5-fold split over replay games, also for 32 / 32; P_1 - P_3 keep their mix",
        "choice": "of several settings that pass the first and the last line, the one with the lowest squared distance at m = 2; only that one is confirmed on the old positions and the exact values, once"}


def lg(x):
    x = np.clip(x, 1e-3, 1 - 1e-3)
    return np.log(x / (1 - x))


def engine():
    import torch
    import m6_refine as E_
    torch.cuda.set_per_process_memory_fraction(E_.opt("--gpu-gb", 2.8) / 16)
    torch.set_num_threads(1)
    return E_, E_.Engine(E_.NET, E_.SHOWN)


def games(E, x, need, tops):
    """raw values per m and the time until m; x = rows, hold, bag, pieces."""
    E.cache.clear()
    E.tops = tops
    t, raw, ms = time.perf_counter(), {}, {}
    for m, _, _, inf in E.lines(*x, need=need, lines=16, max_m=4):
        ms[m] = 1000 * (time.perf_counter() - t)
        if m in MS:
            raw[m] = inf["raw"]
    return raw, ms


def run():
    J = json.load(open(OUT))
    assert "rule" in J
    E_, E = engine()
    X, _ = E_.validation()
    rng, out = np.random.default_rng(4), {s: [] for s in SET}
    games(E, X[0], (4, 5), (128, 128))
    for i, x in enumerate(X):
        if os.path.exists("results/m2/m6/rollout/STOP"):
            sys.exit("stop file")
        for k in rng.permutation(len(SET)):
            out[SET[k]].append(games(E, x, (4, 5), SET[k]))
        if i % 100 == 99:
            print(i + 1, flush=True)
            pickle.dump(out, open(RAW + ".pkl", "wb"))


def fit(v, q, y):
    """a, b, c as m6_fit.fit_shown (ridge 3 towards 0, .5, .5)."""
    A, pr = np.stack([np.ones(len(v)), lg(v), lg(q)], 1), np.array([0, .5, .5])
    c = pr.copy()
    for _ in range(30):
        p = 1 / (1 + np.exp(-A @ c))
        c += np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + 3 * np.eye(3), A.T @ (y - p) - 3 * (c - pr))
    return c


def shown(r, co, low):
    """One raw entry -> shown value. co: mix of P_4 / P_5, low: mixes of P_1..P_3."""
    if isinstance(r, float):
        return r
    v, q, a = r
    c = co if a >= 3 else low[a]
    return 0.0 if v <= 1e-3 else 1 / (1 + np.exp(-(c[0] + c[1] * lg(v) + c[2] * lg(q))))


def value(raw, m, n, root, later, low):
    """Mean over the lines; an aim that was skipped or settled at the root keeps the root value."""
    if m == 0 or n not in raw[m]:
        return shown(raw[0][n][0], root, low)
    return float(np.mean([shown(r, later, low) for r in raw[m][n]]))


def load():
    import torch
    import m6_closed_loop
    W = torch.load("results/m2/m6/exact/fit-val-run15.pt", map_location="cpu")["wins"]
    y = np.stack([W[n].double().numpy() for n in (4, 5)])
    return pickle.load(open(RAW + ".pkl", "rb")), y.mean(2), y.var(2, ddof=1) / y.shape[2], m6_closed_loop.games_of_val()


def low_mix():
    return json.load(open("results/m2/app-model/reliability.json"))["shownValue"]["wide"]["coefficients"][:3]


def score():
    out, y, nz, game = load()
    J, low, N = json.load(open(OUT)), low_mix(), len(game)
    g = np.unique(game, return_inverse=True)[1]
    fold = (np.random.default_rng(3).permutation(g.max() + 1) % 5)[g]
    rng = np.random.default_rng(1)
    B = np.stack([np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)[g] for _ in range(4000)]).astype(float)
    root = {t: np.array([[out[t, 32][i][0][0][n][0][:2] for n in (3, 4)] for i in range(N)]) for t in (32, 64, 128)}        # [N, P_4 / P_5, search / net]
    coef = {t: [fit(*(root[t][k][:, :, j].ravel() for j in (0, 1)), y[:, k].T.ravel()) for k in ([fold != f for f in range(5)] + [np.ones(N, bool)])] for t in root}
    J["mix fitted on all validation positions (a, b, c)"] = {str(t): [round(float(x), 4) for x in c[5]] for t, c in coef.items()}
    J["search maximum before the mix, mean minus win rate (P_4, P_5)"] = {str(t): [round(float((root[t][:, j, 0] - y[j]).mean()), 4) for j in (0, 1)] for t in root}
    err, res = {}, {}
    for s in SET:
        r = res[f"{s[0]} / {s[1]}"] = {}
        for m in MS:
            p = np.array([[value(out[s][i][0], m, n, coef[s[0]][fold[i]], coef[s[1]][fold[i]], low) for i in range(N)] for n in (3, 4)])
            e = err[s, m] = ((p - y) ** 2 - nz).mean(0)
            f = err[(32, 32), m]
            r[f"m {m}"] = {"rmse": round(max(e.mean(), 0) ** .5, 4), "signed P_4, P_5": [round(float(x), 4) for x in (p - y).mean(1)], "change against 32 / 32 %": round(100 * float(e.mean() / f.mean() - 1), 1),
                           "paired se": round(100 * float(np.std(B @ e / (B @ f) - 1)), 1)}
        k = [i for i in range(N) if out[(32, 32)][i][0].get(2)]      # positions with an open P_4 or P_5
        for m in MS:
            a, b = (np.array([out[q][i][1].get(m, np.nan) for i in k]) for q in (s, (32, 32)))
            r[f"m {m}"]["ms median, p95; ratio"] = [round(float(np.nanmedian(a)), 1), round(float(np.nanpercentile(a, 95)), 1), round(float(np.nanmedian(a / b)), 3)]
        r["other first move than 32 / 32 (P_4, P_5) %"] = [round(100 * float(np.mean([abs(out[s][i][0][0][n][0][1] - out[(32, 32)][i][0][0][n][0][1]) > .02 for i in range(N)])), 1) for n in (3, 4)]
    J["1,000 validation positions"] = res
    passed = []
    for s in SET[1:]:
        r = res[f"{s[0]} / {s[1]}"]
        ok = {m: r[f"m {m}"]["change against 32 / 32 %"] + 2 * r[f"m {m}"]["paired se"] <= -5 for m in (0, 2)}
        if (ok[2] and r["m 2"]["ms median, p95; ratio"][2] <= 1.15) or (ok[0] and r["m 0"]["ms median, p95; ratio"][2] <= 1.15):
            passed.append((r["m 2"]["rmse"], s))
    J["passes the first and the last line"] = [f"{s[0]} / {s[1]}" for _, s in sorted(passed)]
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    for k, v in J.items():
        if k != "rule":
            print(k, "" if isinstance(v, dict) else v)
            if isinstance(v, dict):
                for a, b in v.items():
                    print("  ", a, b if not isinstance(b, dict) else "")
                    if isinstance(b, dict):
                        for c, d in b.items():
                            print("      ", c, d)


def confirm():
    """Once: the chosen setting (or, when none passes, the one given as "64/32" for information only) and 32 / 32 on the 167 old positions and the exact values."""
    import m6_refine_old as O
    import remix_test as R
    J = json.load(open(OUT))
    assert "confirmation" not in J, "done already"
    best = J["passes the first and the last line"][:1]
    s = tuple(int(x) for x in (best[0] if best else sys.argv[2]).split("/"))
    low, mix = low_mix(), {t: np.array(J["mix fitted on all validation positions (a, b, c)"][str(t)]) for t in (32, 64, 128)}
    _, E = engine()
    a = np.load("results/m2/truth-audit/audit.npz")
    d = np.loadtxt(R.O + "dump-audit.tsv")
    d = d[np.argsort(d[:, 0])]
    lo, hi = d[:, 16:21], d[:, 21:26]
    V, W = {}, {}
    old = {name: (O.records(f), *O.undecided(name, O.records(f)[0])) for name, f in O.SETS.items()}
    for t in ((32, 32), s):
        for name, ((r, h, w, b), _, u) in old.items():
            ix = np.nonzero(u.any(1))[0]
            raw = [games(E, (r[i], h[i], b[i], w[i]), (4, 5), t)[0] for i in ix]
            V[t, name] = {m: np.array([[value(x, m, n, mix[t[0]], mix[t[1]], low) for n in (3, 4)] for x in raw]) for m in MS}
        raw = [games(E, (r, h, b, w), (2, 3), t)[0] for r, h, b, w in zip(a["rows"].astype(int), a["hold"].astype(int), a["before"].astype(int), a["win"].astype(int))]
        W[t] = {m: np.array([[value(x, m, n, mix[t[0]], mix[t[1]], low) for n in (1, 2)] for x in raw]) for m in MS}
    C = J["confirmation"] = {"setting": f"{s[0]} / {s[1]}", "passed before": bool(best), "old positions": {}, "exact values inside the proof bounds": {}}
    E1, E0, G = {m: [] for m in MS}, {m: [] for m in MS}, []
    sg = {(t, m): [] for t in (s, (32, 32)) for m in MS}
    for name, f in O.SETS.items():
        u = old[name][2]
        ix = np.nonzero(u.any(1))[0]
        u, st = u[ix], np.load(f"results/m2/{f}/states.npz")["game"][ix]
        if f == "acceptance":
            q = np.load("results/m2/acceptance/reference-first-set-20261223.npz")
            y, nz = q["ref"][ix, 3:], q["se"][ix, 3:] ** 2
        else:
            q = np.load("results/m2/acceptance-final/play-run10f@64.5-bands12-g190.npz")
            c = q["games"][ix][:, None]
            y = q["wins"][ix, 3:] / c
            nz = y * (1 - y) / (c - 1)
        G.append(st + 10 ** 6 * len(G))
        for m in MS:
            for t, z in ((s, E1), ((32, 32), E0)):
                z[m].append((((V[t, name][m] - y) ** 2 - nz) * u).sum(1))
                sg[t, m].append((V[t, name][m] - y)[u])
    B = O.boot(np.concatenate(G))
    for m in MS:
        x, z = np.concatenate(E1[m]), np.concatenate(E0[m])
        C["old positions"][f"m {m}"] = {"change against 32 / 32 %": round(100 * float(x.sum() / z.sum() - 1), 1), "paired se": round(100 * float(np.std(B @ x / (B @ z) - 1)), 1),
                                        "signed: new, 32 / 32": [round(float(np.concatenate(sg[t, m]).mean()), 4) for t in (s, (32, 32))]}
    for n in (2, 3):
        k = (a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1]
        for m in MS:
            e = {t: np.clip(W[t][m][:, n - 2], lo[:, n - 1], np.maximum(lo, hi)[:, n - 1])[k] - a["lo"][k, n - 1] for t in (s, (32, 32))}
            C["exact values inside the proof bounds"][f"P_{n} m {m}"] = {"signed: new, 32 / 32": [round(float(x.mean()), 4) for x in e.values()], "abs": [round(float(np.abs(x).mean()), 4) for x in e.values()],
                                                                         "squared": [round(float((x ** 2).mean()), 5) for x in e.values()]}
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    print(json.dumps(C, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "rule":
        assert not os.path.exists(OUT)
        json.dump({"time of the rule": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE}, open(OUT, "w", newline="\n"), indent=1)
    else:
        {"run": run, "score": score, "confirm": confirm}[sys.argv[1]]()
