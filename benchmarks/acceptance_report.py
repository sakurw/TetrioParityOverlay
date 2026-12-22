"""Scoring for acceptance.py: acceptance.py report <name> [--out <json>] [--players p1,p2]. CPU only.

Reference of P_n(state): the proven value where the proof fixes it (hi - lo <= 1e-4), else the played estimate moved into [lo, hi].
Played = a LOWER BOUND of the optimum. Verdict on the shown 2 decimals d (rounding of the app):
  proven_right    the whole proven range rounds to d
  proven_wrong    no value of the proven range rounds to d
  low             d + 0.005 < played - 2 se: some player does better than the shown value, so it is too low (statistical)
  consistent      |d - played| <= 0.005 + 2 se: agrees with the strongest player; the optimum itself may still be higher
  above           d - 0.005 > played + 2 se: higher than any player we have; wrong or better than our player: undecidable
  open            no games
"""
import glob
import json
import os
import sys

import numpy as np

import acceptance as A

V = ["proven_right", "proven_wrong", "low", "consistent", "above", "open"]


def r2(x):
    return np.floor(np.asarray(x) * 100 + 0.5).astype(int)


MODE = "best"                                             # best (debiased) | single (first player only) | naive (biased maximum, for comparison)


def reference(n, players=None, mode=None):
    """Bounds and the played reference. Several players per state: the best one, WITHOUT the upward bias of a maximum. Every estimate
    x (standard error s) is split into two independent halves x + s Z and x - s Z (Gaussian thinning: the same as two disjoint
    halves of the games); the player is chosen on the first half and valued on the second; mean over 400 splits. The result
    estimates the win rate of a player that somebody could really choose, so it stays a lower bound of the optimum."""
    mode = mode or MODE
    lo, hi, src, conflict = A.bounds(n)
    names = players or sorted(os.path.basename(f)[5:-4] for f in glob.glob(os.path.join(A.D, "play-*.npz")) if "probe-" not in f and ".tmp." not in f)
    if mode == "single":
        names = [p for p in names if p.startswith("run9n@64")]
    aim = lambda p: int(p[-1]) if "-aim" in p else 5      # noqa: E731
    names = sorted((p.replace(":", ".") for p in names), key=lambda p: (not p.startswith("run9n@64.5"), aim(p) != 5, p))
    X, E, info = np.full((len(names), n, 5), np.nan), np.full((len(names), n, 5), np.nan), {}
    games, raw = np.zeros(n), np.full((n, 5), np.nan)
    for k, p in enumerate(names):
        t = A.stats(dict(np.load(os.path.join(A.D, f"play-{p}.npz"))))
        i = t["n"] >= 12
        c = slice(None) if aim(p) == 5 else slice(aim(p) - 1, aim(p))                           # games that aim at n count for P_n only
        X[k, i, c], E[k, i, c] = t["cv"][i][:, c], t["se"][i][:, c]
        games += t["n"]
        raw[i & np.isnan(raw[:, 0])] = t["raw"][i & np.isnan(raw[:, 0])]
        info[p] = {"states": int(i.sum()), "games": int(t["n"].sum())}
    have = ~np.isnan(X)
    x, e = np.where(have, X, -9.0), np.where(have, E, 0.0)
    if mode == "naive":
        w = (np.arange(len(names))[:, None, None] == x.argmax(0)).astype(float)
        m = np.where(have.any(0), x.max(0), np.nan)
    else:
        rng = np.random.default_rng(12345)
        m, w = np.zeros((n, 5)), np.zeros(x.shape)
        for _ in range(400):
            z = rng.standard_normal(x.shape)
            b = (x + e * z).argmax(0)
            m += np.take_along_axis(x - e * z, b[None], 0)[0]
            w += np.arange(len(names))[:, None, None] == b
        m, w = np.where(have.any(0), m / 400, np.nan), w / 400
    se = np.where(have.any(0), np.sqrt((w * e ** 2).sum(0)), np.nan)
    return dict(lo=lo, hi=hi, src=src, conflict=conflict, m=m, se=se, games=games, raw=raw, who=w.argmax(0)[:, 4], info=info, names=names, share=w, players_x=X, players_se=E)


def verdict(v, R):
    d, lo, hi, m, se = r2(v), R["lo"], R["hi"], R["m"], R["se"]
    dl, dh = (d - .5) / 100, (d + .5) / 100
    out = np.full(v.shape, 5)
    have = ~np.isnan(m)
    m0, s0 = np.nan_to_num(np.clip(m, lo, hi)), np.nan_to_num(se)
    out[have] = 3
    out[have & (dh < m0 - 2 * s0)] = 2
    out[have & (dl > m0 + 2 * s0)] = 4
    out[(dh <= lo - 1e-6) | (dl > hi + 1e-6)] = 1
    out[(r2(lo) == d) & (r2(hi) == d)] = 0
    ex = hi - lo <= 1e-4                                                                          # exact up to float noise at a rounding border
    out[ex & (np.abs(v - (lo + hi) / 2) <= 2e-4)] = 0
    return out


def main(args):
    global MODE
    MODE = args[args.index("--reference") + 1] if "--reference" in args else MODE
    name = args[0]
    z = A.load()
    N = len(z["rec"])
    t = A.table(os.path.join(A.D, f"shown-{name}.tsv"))
    X = np.array([t[i] for i in range(N)])
    shown, alone, ms = X[:, :5], X[:, 5:10], X[:, 20]
    applo, apphi = X[:, 10:15], X[:, 15:20]
    R = reference(N, args[args.index("--players") + 1].split(",") if "--players" in args else None)
    ex = R["hi"] - R["lo"] <= 1e-4
    ref = np.where(ex, (R["lo"] + R["hi"]) / 2, np.clip(R["m"], R["lo"], R["hi"]))
    se = np.where(ex, 0, R["se"])
    ok = ~np.isnan(ref)
    w, game = z["w"], z["game"]
    from math import erf, sqrt
    phi = np.vectorize(lambda x: erf(x / sqrt(2)))
    ver, veralone = verdict(shown, R), verdict(alone, R)
    rng = np.random.default_rng(0)
    ng = game.max() + 1
    draws = rng.integers(0, ng, (1000, ng))
    mult = np.stack([np.bincount(x, minlength=ng) for x in draws])[:, game]                        # games resampled whole

    def mean(x, sel):
        ww = w * sel
        b = (mult * ww * x).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
        return [round(float((ww * x).sum() / ww.sum()), 4), round(float(b.std()), 4)]

    J = {"name": name, "date": "2026-12-22", "states": N, "games_sampled_from": int(ng), "population": "replay states of all heights, one weight per height band",
         "note": "reference = proven value, else played rate of the strongest affordable player (LOWER BOUND of the optimum)", "source_conflicts": R["conflict"], "players": R["info"], "reference_mode": MODE,
         "app_ms": {"p50": round(float(np.median(ms)), 1), "p95": round(float(np.quantile(ms, .95)), 1)}, "verdicts": V, "groups": {}, "calibration": {}, "worst": {}}
    J["app_proof_agrees_with_reference_bounds"] = bool((applo <= R["hi"] + 2e-4).all() and (apphi >= R["lo"] - 2e-4).all())
    groups = {"all (population)": np.ones(N, bool)} | {f"min height {lo}-{hi}": z["band"] == b for b, (lo, hi) in enumerate(A.BANDS)}
    for g, sel in groups.items():
        G = {"states": int(sel.sum()), "population_share": round(float(w[sel].sum()), 4)}
        for n in range(5):
            s = sel & ok[:, n]
            e = np.where(ok[:, n], shown[:, n] - ref[:, n], 0)
            ea = np.where(ok[:, n], alone[:, n] - ref[:, n], 0)
            sn = np.nan_to_num(se[:, n])
            row = {"with_reference": round(float(w[s].sum() / w[sel].sum()), 4), "proven_exact": mean(ex[:, n], sel), "bias": mean(e, s), "mae": mean(np.abs(e), s), "mae_noise_floor": mean(.798 * sn, s),
                   "mae_search_alone": mean(np.abs(ea), s)}
            for d in (.005, .01, .02):
                row[f"within_{d}"] = mean(np.abs(e) <= d + 1e-9, s)
                row[f"within_{d}_if_perfect"] = mean(np.where(sn > 0, phi(d / np.maximum(sn, 1e-9)), 1), s)
            row["verdict"] = {k: mean(ver[:, n] == j, sel) for j, k in enumerate(V)}
            row["verdict_search_alone"] = {k: mean(veralone[:, n] == j, sel)[0] for j, k in enumerate(V)}
            row["verdict_counts"] = np.bincount(ver[sel, n], minlength=6).tolist()
            G[f"P{n + 1}"] = row
        G["all_five"] = {"no_error_found": mean(np.isin(ver, (0, 3)).all(1), sel), "all_proven_right": mean((ver == 0).all(1), sel), "some_wrong_or_low": mean(np.isin(ver, (1, 2)).any(1), sel)}
        J["groups"][g] = G
    edges = np.array([0, .005, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .995, 1.0001])
    for n in range(5):
        b = np.digitize(shown[:, n], edges) - 1
        J["calibration"][f"P{n + 1}"] = [{"from": float(edges[k]), "to": min(1.0, float(edges[k + 1])), "states": int(i.sum()), "weight": round(float(w[i].sum()), 5), "shown": round(float(np.average(shown[i, n], weights=w[i])), 4),
                                          "reference": round(float(np.average(ref[i, n], weights=w[i])), 4), "se": round(float(np.sqrt(((w[i] * np.nan_to_num(se[i, n])) ** 2).sum()) / w[i].sum()), 4)}
                                         for k in range(len(edges) - 1) if (i := (b == k) & ok[:, n]).any()]
        x = np.where(ok[:, n], np.abs(shown[:, n] - ref[:, n]) - 2 * np.nan_to_num(se[:, n]), -1)
        J["worst"][f"P{n + 1}"] = [{"state": int(i), "min_height": int(z["minh"][i]), "shown": round(float(shown[i, n]), 4), "reference": round(float(ref[i, n]), 4), "se": round(float(se[i, n]), 4), "proven": [round(float(R["lo"][i, n]), 4), round(float(R["hi"][i, n]), 4)],
                                    "verdict": V[ver[i, n]], "rows": " ".join(f"{r:x}" for r in z["rec"]["rows"][i][:z["maxh"][i]]), "hold": int(z["rec"]["hold"][i]), "pieces": z["rec"]["w"][i].tolist()} for i in np.argsort(-x)[:8]]
    J["reference_quality"] = {f"P{n + 1}": {"unproven_states": int((~ex[:, n]).sum()), "median_se": round(float(np.nanmedian(np.where(ex[:, n], np.nan, se[:, n]))), 4), "se_over_0.01": int((np.nan_to_num(se[:, n]) > .01).sum()),
                                            "mean_reference": mean(np.nan_to_num(ref[:, n]), ok[:, n]), "mean_upper_bound": mean(R["hi"][:, n], np.ones(N, bool))} for n in range(5)}
    out = args[args.index("--out") + 1] if "--out" in args else os.path.join(A.HERE, "results", f"acceptance-{name}.json")
    json.dump(J, open(out, "w"), indent=1)
    np.savez(os.path.join(A.D, f"scored-{name}.npz"), shown=shown, alone=alone, ref=ref, se=se, lo=R["lo"], hi=R["hi"], verdict=ver, games=R["games"], who=R["who"], raw=R["raw"])
    for g, G in J["groups"].items():
        print(f"\n{g}: {G['states']} states, share {G['population_share']}; all five: {G['all_five']}")
        for n in range(1, 6):
            r = G[f"P{n}"]
            print(f" P{n} proven {r['proven_exact'][0]:.3f} bias {r['bias'][0]:+.4f}±{r['bias'][1]:.4f} mae {r['mae'][0]:.4f} (floor {r['mae_noise_floor'][0]:.4f}, search alone {r['mae_search_alone'][0]:.4f})"
                  f" within .005/.01/.02 {r['within_0.005'][0]:.3f}/{r['within_0.01'][0]:.3f}/{r['within_0.02'][0]:.3f} (perfect {r['within_0.005_if_perfect'][0]:.3f}/{r['within_0.01_if_perfect'][0]:.3f}/{r['within_0.02_if_perfect'][0]:.3f})"
                  f" | " + " ".join(f"{k} {v[0]:.3f}" for k, v in r["verdict"].items()))
    print("\nconflicts", R["conflict"], "app proofs agree", J["app_proof_agrees_with_reference_bounds"], "players", R["info"], "app ms", J["app_ms"], "\n", J["reference_quality"])


def compare(names, exclude=(), skip="", out_name=None, mode=None):
    """Several weights on the same states against the same reference, first name = baseline. Differences are paired; standard errors
    from resampling whole games. d(MSE) is free of the noise of the reference, because the noise is the same in both terms."""
    z = A.load()
    N, w, game = len(z["rec"]), z["w"], z["game"]
    files = [os.path.basename(f)[5:-4] for f in sorted(glob.glob(os.path.join(A.D, "play-*.npz"))) if "probe-" not in f and ".tmp." not in f]
    R = reference(N, [f for f in files if not skip or skip not in f], mode)
    ex = R["hi"] - R["lo"] <= 1e-4
    ref = np.where(ex, (R["lo"] + R["hi"]) / 2, np.clip(R["m"], R["lo"], R["hi"]))
    se = np.where(ex, 0, R["se"])
    ok = ~np.isnan(ref)
    ng = game.max() + 1
    mult = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]
    X = {k: np.array([v for _, v in sorted(A.table(os.path.join(A.D, f"shown-{k}.tsv")).items())]) for k in names}
    assert all(len(x) == N for x in X.values())
    out = {"names": names, "players": R["info"], "note": "reference: proven, else played (lower bound)", "groups": {}}
    ok[list(exclude)] = False
    w = np.where(np.isin(np.arange(N), list(exclude)), 0, w)
    groups = {"all": np.ones(N, bool)} | {f"min height {lo}-{hi}": z["band"] == b for b, (lo, hi) in enumerate(A.BANDS)}
    for g, sel in groups.items():
        out["groups"][g] = {}
        print("\n" + g)
        for k in names:
            row = {}
            ver = verdict(X[k][:, :5], R)
            clean, base = np.isin(ver, (0, 3)).all(1), np.isin(verdict(X[names[0]][:, :5], R), (0, 3)).all(1)

            def stat(x, s):
                ww = w * s
                b = (mult * ww * x).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
                return [round(float((ww * x).sum() / ww.sum()), 5), round(float(b.std()), 5)]
            row["no_error_found"], row["no_error_found_minus_base"] = stat(clean, sel), stat(clean.astype(float) - base, sel)
            line = f"  {k:14s} no error {row['no_error_found'][0]:.4f} ({row['no_error_found_minus_base'][0]:+.4f}±{row['no_error_found_minus_base'][1]:.4f})"
            for n in range(5):
                s = sel & ok[:, n]
                d, d0 = (np.where(ok[:, n], X[q][:, n] - ref[:, n], 0) for q in (k, names[0]))
                e = {"bias": stat(d, s), "mae": stat(np.abs(d), s), "mae_minus_base": stat(np.abs(d) - np.abs(d0), s), "mse_minus_base": stat(d ** 2 - d0 ** 2, s),
                     "rmse_corrected": round(float(np.sqrt(max(0, (w * s * (d ** 2 - np.nan_to_num(se[:, n]) ** 2)).sum() / (w * s).sum()))), 5),
                     "too_low": stat(np.maximum(-d, 0), s), "too_high": stat(np.maximum(d, 0), s), "no_error": stat(np.isin(ver[:, n], (0, 3)), sel), "wrong": stat(np.isin(ver[:, n], (1, 2)), sel)}
                row[f"P{n + 1}"] = e
                line += f" | P{n + 1} ok {e['no_error'][0]:.3f} bias {e['bias'][0]:+.4f} mae {e['mae'][0]:.4f} ({e['mae_minus_base'][0]:+.4f}±{e['mae_minus_base'][1]:.4f}) rmse {e['rmse_corrected']:.4f}"
            out["groups"][g][k] = row
            print(line)
    json.dump(out, open(out_name or os.path.join(A.HERE, "results", "acceptance-compare-20261222.json"), "w"), indent=1)


def fixed(name):
    """Pooled loss rates of near-certain values. Only the games of "play ... --fixed": state list frozen before, the same number of games
    for every state, no stop rule. States are grouped by the SHOWN value, never by results. Upper limits: Clopper-Pearson 95% per state
    group with equal weights per state, valid for the mean loss rate; share of states with a loss rate above d <= mean / d (Markov)."""
    from math import exp, lgamma, log
    z = A.load()
    N, w = len(z["rec"]), z["w"]
    X = np.array([v for _, v in sorted(A.table(os.path.join(A.D, f"shown-{name}.tsv")).items())])[:, :5]
    lo, hi, _, _ = A.bounds(N)
    out = {}

    def upper(k, n):
        lb = lambda i: lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)      # noqa: E731
        a, b = k / n, 1.0
        for _ in range(60):
            m = (a + b) / 2
            c = sum(exp(lb(i) + i * log(m) + (n - i) * log(1 - m)) for i in range(k + 1)) if 0 < m < 1 else 0
            a, b = (m, b) if c > .05 else (a, m)
        return b
    for f in sorted(glob.glob(os.path.join(A.D, "play-*-fixed.npz"))):
        T = dict(np.load(f))
        g = T["n"][:, 0]
        G = int(g.max())
        full = g == G
        P = out[os.path.basename(f)[5:-4]] = {"states": int(full.sum()), "games_per_state": G, "unfinished_states": int(((g > 0) & ~full).sum()), "rows": []}
        for n in range(5):
            open_ = full & (hi[:, n] - lo[:, n] > 1e-4)
            for b, (l, h) in list(enumerate(A.BANDS)) + [(9, (0, 20))]:
                s = open_ & (X[:, n] >= .995) & ((z["band"] == b) | (b == 9))
                if not s.any():
                    continue
                k, m = int((g - T["raw"][:, n])[s].sum()), int(g[s].sum())
                u = upper(k, m)
                row = {"P": n + 1, "min_height": f"{l}-{h}", "shown_at_least_0.995": int(s.sum()), "population_share": round(float(w[s].sum()), 4), "games": m, "losses": k, "states_with_a_loss": int((T["raw"][s, n] < g[s]).sum()),
                       "mean_loss_rate": round(k / m, 6), "upper95": round(u, 6), "share_of_states_loss_over_0.005_at_most": round(min(1, u / .005), 4), "share_over_0.02_at_most": round(min(1, u / .02), 4)}
                P["rows"].append(row)
                print(row)
    json.dump(out, open(os.path.join(A.HERE, "results", f"acceptance-fixed-{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "fixed":
        fixed(sys.argv[2])
    elif sys.argv[1] == "compare":
        a = sys.argv[2:]                                   # names ... [--exclude <file with state numbers>] [--skip-player <text>] [--out <json>]
        o = {k: a[a.index(k) + 1] for k in ("--exclude", "--skip-player", "--out", "--reference") if k in a}
        compare([x for x in a if x not in o and x not in o.values()], [int(x) for x in open(o["--exclude"]).read().split()] if "--exclude" in o else (), o.get("--skip-player", ""), o.get("--out"), o.get("--reference"))
    else:
        main(sys.argv[1:])
