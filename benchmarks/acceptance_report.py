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


def reference(n, players=None):
    lo, hi, src, conflict = A.bounds(n)
    files = [os.path.join(A.D, f"play-{p.replace(':', '.')}.npz") for p in players] if players else sorted(f for f in glob.glob(os.path.join(A.D, "play-*.npz")) if "probe-" not in f and ".tmp." not in f)
    m, se, games, raw, who = np.full((n, 5), np.nan), np.full((n, 5), np.nan), np.zeros(n), np.full((n, 5), np.nan), np.full(n, -1)
    info = {}
    width = lambda f: max(int(x.split(".")[0]) for x in os.path.basename(f)[5:-4].split("@")[1].split("-")[0].split("+"))      # noqa: E731
    aim = lambda f: int(f[-5]) if "-aim" in f else 5      # noqa: E731
    files = sorted(files, key=lambda f: (width(f), -aim(f)))
    for k, f in enumerate(files):                                                                    
        s = A.stats(dict(np.load(f)))
        i = s["n"] >= 12
        if aim(f) == 5:
            new = i & (who < 0)
            m[new], se[new], games[new], raw[new], who[new] = s["cv"][new], s["se"][new], s["n"][new], s["raw"][new], k
            old = i & ~new
            cols = [c for c in range(5) if old.any()]
        else:
            old, cols = i, [aim(f) - 1]
        for c in cols:                                                                                        # several players for one P_n: pooled, or the better one when they differ by more than 2 se
            x, y, sx, sy = s["cv"][old, c], m[old, c], s["se"][old, c], se[old, c]
            d = np.abs(x - y) > 2 * np.hypot(sx, sy)
            wx = sy ** 2 / (sx ** 2 + sy ** 2)
            m[old, c] = np.where(d, np.maximum(x, y), wx * x + (1 - wx) * y)
            se[old, c] = np.where(d, np.where(x > y, sx, sy), sx * sy / np.hypot(sx, sy))
        info[os.path.basename(f)[5:-4]] = {"states": int(i.sum()), "games": int(s["n"].sum())}
    return dict(lo=lo, hi=hi, src=src, conflict=conflict, m=m, se=se, games=games, raw=raw, who=who, info=info)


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
         "note": "reference = proven value, else played rate of the strongest affordable player (LOWER BOUND of the optimum)", "source_conflicts": R["conflict"], "players": R["info"],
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


def compare(names, exclude=(), skip="", out_name=None):
    """Several weights on the same states against the same reference, first name = baseline. Differences are paired; standard errors
    from resampling whole games. d(MSE) is free of the noise of the reference, because the noise is the same in both terms."""
    z = A.load()
    N, w, game = len(z["rec"]), z["w"], z["game"]
    files = [os.path.basename(f)[5:-4] for f in sorted(glob.glob(os.path.join(A.D, "play-*.npz"))) if "probe-" not in f and ".tmp." not in f]
    R = reference(N, [f for f in files if not skip or skip not in f])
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


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        a = sys.argv[2:]                                   # names ... [--exclude <file with state numbers>] [--skip-player <text>] [--out <json>]
        o = {k: a[a.index(k) + 1] for k in ("--exclude", "--skip-player", "--out") if k in a}
        compare([x for x in a if x not in o and x not in o.values()], [int(x) for x in open(o["--exclude"]).read().split()] if "--exclude" in o else (), o.get("--skip-player", ""), o.get("--out"))
    else:
        main(sys.argv[1:])
