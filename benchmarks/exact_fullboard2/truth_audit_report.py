"""Truth audit: shown values and played win rates against exact intermediate optima.  python truth_audit_report.py -> results/truth-audit-20261223.json"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
D = os.path.join(RES, "m2", "truth-audit")
z = dict(np.load(os.path.join(D, "audit.npz")))
N = len(z["rows"])
truth = (z["lo"] + z["hi"]) / 2
BANDS = (("lowest column 10-13", 10, 13), ("14-15", 14, 15), ("16+", 16, 20))


def cse(e, cl):
    """Mean and cluster-robust standard error (clusters = games)."""
    e = np.asarray(e, float)
    if len(e) == 0:
        return None, None
    m = e.mean()
    s = {}
    for v, c in zip(e - m, cl):
        s[c] = s.get(c, 0.0) + v
    g = len(s)
    se = (np.sqrt(sum(v * v for v in s.values())) / len(e)) * (np.sqrt(g / (g - 1)) if g > 1 else 1)
    return round(float(m), 4), round(float(se), 4)


def block(e, sel, extra=None):
    e, cl = e[sel], z["cluster"][sel]
    if len(e) == 0:
        return {"states": 0}
    m, se = cse(e, cl)
    r = {"states": int(len(e)), "games_clusters": int(len(set(cl.tolist()))), "mean": m, "se": se, "mean_abs": round(float(np.abs(e).mean()), 4),
         "above_+0.02": int((e > 0.02).sum()), "below_-0.02": int((e < -0.02).sum()), "abs_gt_0.05": round(float((np.abs(e) > 0.05).mean()), 4), "abs_gt_0.10": round(float((np.abs(e) > 0.10).mean()), 4)}
    if extra:
        r.update(extra)
    return r


def table(err, n):
    """err[N]: signed error for layer n (NaN = no value)."""
    mid = z["mid"][:, n] & ~np.isnan(err)
    out = {"all": block(err, mid)}
    for name, a, b in BANDS:
        out[name] = block(err, mid & (z["low"] >= a) & (z["low"] <= b))
    out["replay positions"] = block(err, mid & (z["src"] == 0))
    out["after-move / leaf positions"] = block(err, mid & (z["src"] == 1))
    out["position was in a label file run15 loaded (labels-v10)"] = block(err, mid & z["in_v10"])
    out["position in no label file run15 loaded"] = block(err, mid & ~z["in_v10"])
    out["truth below 0.5"] = block(err, mid & (truth[:, n] < 0.5))
    out["truth 0.5 and above"] = block(err, mid & (truth[:, n] >= 0.5))
    return out


res = {"states": int(N), "exact_mid_values_per_layer": z["mid"].sum(0).tolist(), "games": int(len(set(z["cluster"].tolist()))),
       "sources": {"replay positions (labels-audit.npz)": int((z["src"] == 0).sum()), "after-move / leaf positions (w-labels-audit.npz, one revealed piece each)": int((z["src"] == 1).sum())},
       "overlap": {"all states come from training-split games": True, "in labels-v10 (last max-form label file run15 loaded)": int(z["in_v10"].sum()),
                   "note": "every state is a row of a training game, so run9 - run15 could have started self-play from the replay positions; run10 never saw labels; run15 loaded labels-v4, 5, 7, 8, 10 (max form) and no W-form file"},
       "lowest_column_histogram": np.bincount(z["low"], minlength=20).tolist(), "shown": {}, "played": {}, "worst": {}}
# ---- shown values
for m in "DCWA":
    p = os.path.join(D, f"shown-{m}.tsv")
    if not os.path.exists(p):
        continue
    t = np.array([[float(x) for x in l.split("\t")] for l in open(p)])
    t = t[np.argsort(t[:, 0])]
    sh, raw, lo, hi, ms = t[:, 1:6], t[:, 6:11], t[:, 11:16], t[:, 16:21], t[:, 21]
    r = {"milliseconds": {"mean": round(float(ms.mean()), 1), "p95": round(float(np.percentile(ms, 95)), 1), "max": round(float(ms.max()), 1)}}
    for n in range(3):
        r[f"P{n + 1} with prover clamp"] = table(sh[:, n] - truth[:, n], n)
        r[f"P{n + 1} search alone"] = table(raw[:, n] - truth[:, n], n)
        mid = z["mid"][:, n]
        r[f"P{n + 1} runtime proof"] = {"exact in 60 ms": int((mid & (hi[:, n] - lo[:, n] <= 1e-4)).sum()), "upper bound below 1": int((mid & (hi[:, n] < 1 - 1e-4)).sum()), "of": int(mid.sum()),
                                         "truth outside the runtime bounds": int((mid & ((truth[:, n] < lo[:, n] - 1e-4) | (truth[:, n] > hi[:, n] + 1e-4))).sum())}
        e = np.where(mid, sh[:, n] - truth[:, n], np.nan)
        o = np.argsort(-np.abs(np.nan_to_num(e)))[:8]
        res["worst"].setdefault(f"shown {m}", {})[f"P{n + 1}"] = [{"state": int(i), "lowest column": int(z["low"][i]), "truth": round(float(truth[i, n]), 4), "shown": round(float(sh[i, n]), 4), "search alone": round(float(raw[i, n]), 4)} for i in o]
    res["shown"][m] = r
# ---- played win rates
P = {}
for f in sorted(os.listdir(D)):
    if f.startswith("play-") and f.endswith(".npz") and ".tmp" not in f:
        T = dict(np.load(os.path.join(D, f)))
        name = f[5:-4]
        n_ = np.maximum(T["n"], 1)
        cv, rawp = T["s1"] / n_, T["raw"] / n_
        se = np.sqrt(np.maximum(T["s2"] / n_ - cv ** 2, 1e-6) / n_)
        P[name] = (cv, se, T["n"])
        r = {"games": int(T["n"].sum()), "games per state and layer (min)": int(T["n"][z["mid"]].min()) if z["mid"].any() else 0}
        for n in range(3):
            ok = T["n"][:, n] > 0
            gap = np.where(ok, truth[:, n] - cv[:, n], np.nan)
            t = table(gap, n)
            mid = z["mid"][:, n] & ok
            zs = gap[mid] / se[mid, n]
            t["played above the optimum by more than 3 standard errors"] = int((zs < -3).sum())
            t["mean standard error of one state"] = round(float(se[mid, n].mean()), 4) if mid.any() else None
            t["plain win share - optimum (no luck subtraction), mean"] = round(float((rawp[mid, n] - truth[mid, n]).mean()), 4) if mid.any() else None
            r[f"P{n + 1} optimum - played"] = t
            o = np.argsort(-np.nan_to_num(np.where(mid, gap, np.nan)))[:8]
            res["worst"].setdefault(f"played {name}", {})[f"P{n + 1}"] = [{"state": int(i), "lowest column": int(z["low"][i]), "truth": round(float(truth[i, n]), 4), "played": round(float(cv[i, n]), 4), "se": round(float(se[i, n]), 4)} for i in o]
        res["played"][name] = r
if len(P) >= 2:
    best = np.max([v[0] for v in P.values()], 0)
    res["played"]["best of the players per state (upward biased by selection)"] = {f"P{n + 1} optimum - played": table(np.where(z["mid"][:, n], truth[:, n] - best[:, n], np.nan), n)["all"] for n in range(3)}
# ---- independent truth check
b = os.path.join(D, "brute.json")
if os.path.exists(b):
    c = bad = 0
    for i, v in json.load(open(b))["values"].items():
        for n, y in enumerate(v[:3]):
            c += 1
            bad += not (z["lo"][int(i), n] - 2e-5 <= float(y) <= z["hi"][int(i), n] + 2e-5)
    res["truth_check_brute_force"] = {"values compared": c, "outside the label interval": bad}
# ---- parts written by other steps (injected plans, extension to lowest column 6-13) are kept
for f in ("inject-summary.json", "extension-summary.json"):
    if os.path.exists(os.path.join(D, f)):
        res.update(json.load(open(os.path.join(D, f))))
json.dump(res, open(os.path.join(RES, "truth-audit-20261223.json"), "w"), indent=1)
for m, r in res["shown"].items():
    print("shown", m, r["milliseconds"])
    for k, v in r.items():
        if k.startswith("P") and "proof" not in k:
            print("  ", k, v["all"])
        elif "proof" in k:
            print("  ", k, v)
for m, r in res["played"].items():
    print("played", m, {k: v for k, v in r.items() if not k.startswith("P")})
    for k, v in r.items():
        if k.startswith("P"):
            print("  ", k, v["all"] if "all" in v else v)
