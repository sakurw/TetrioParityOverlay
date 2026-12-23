"""Shown F_k, Q_n and count against exact optima on old positions; writes results/m2/metrics-audit/exact.json, read by metrics_audit.py repair.
F_k (a T-spin within k turns) of the BEST play: every line of the six visible pieces, turn by turn until the first T-spin; when there is none, the 7th piece is averaged
over the bag (it is seen after the first move). The shown F_k belongs to a play that aims at five T-spins, so it may be lower; it must not be higher. Positions with too many
lines are left out, so low boards without a quick T-spin are missing. P_1, P_2: exact labels of the solver."""
import json

import numpy as np

import metrics_audit as M


def main():
    R = {}
    for name, sets in (("both samples as in play", None), ("solved tall states with exact P_2 < .995", "pooltall")):
        e = np.loadtxt(M.O + ("all" if sets is None else sets) + "-exact.tsv")
        first, seven, ok = e[:, 1], e[:, 2], e[:, 1] >= 0
        if sets is None:
            parts, W = [M.load(s, "W45") for s in ("acc", "final")], [M.weights(s)[0] for s in ("acc", "final")]
            fit, raw, w = np.r_[parts[0]["fit"], parts[1]["fit"]], np.r_[parts[0]["raw"], parts[1]["raw"]], np.r_[W[0], W[1]] / 2
        else:
            d = M.load(sets, "W45")
            fit, raw, w = d["fit"], d["raw"], np.ones(len(d["fit"]))
        q = R[name] = {"states": len(e), "enumerated": int(ok.sum()), "enumerated, weighted %": round(100 * float((w * ok).sum() / w.sum()), 1)}
        w = w * ok
        for k in range(1, 8):
            best = (first <= k).astype(float) if k < 7 else seven
            for v, nm in ((fit, "as shown"), (raw, "before the clamps")):
                x = np.nan_to_num(v[:, M.F + k - 1]) - best
                hi = x > M.HALF
                q[f"F_{k} {nm}"] = {"above the optimum %": round(100 * float((w * hi).sum() / w.sum()), 2), "states": int((hi & ok).sum()), "largest": round(float(x[ok].max()), 3), "mean optimum": round(float((w * best).sum() / w.sum()), 3), "mean shown": round(float((w * np.nan_to_num(v[:, M.F + k - 1])).sum() / w.sum()), 3)}
        k = ok & (first == 99) & (seven < 1)
        q["no T-spin possible within 6 turns, and at best a chance on turn 7"] = {"states": int(k.sum()), "F_7 shown > .05 too high": int((np.nan_to_num(fit[:, M.F + 6]) - seven > .05)[k].sum())}
        if sets:
            z = np.load(M.O + sets + ".npz")
            c = fit[:, :10].sum(1)
            up = {"Q_1 > exact P_1": fit[:, M.Q] - z["P1"], "F_14 > exact P_1": fit[:, M.F + 13] - z["P1"], "S_1 > exact P_1": fit[:, 0] - z["P1"], "Q_2 > exact P_2": fit[:, M.Q + 1] - z["P2"], "count > exact P_1 + 9 P_2": c - z["P1"] - 9 * z["P2"],
                  "raw S_1 > exact P_1": raw[:, 0] - z["P1"], "raw S_2 > exact P_2": raw[:, 1] - z["P2"], "raw Q_2 > exact P_2": raw[:, M.Q + 1] - z["P2"]}
            for nm, x in up.items():
                h = x > M.HALF
                q[nm] = {"states": int(h.sum()), "of": len(x), "median size": round(float(np.median(x[h])), 3) if h.any() else 0, "largest": round(float(x.max()), 3)}
    json.dump(R, open(M.O + "exact.json", "w", newline="\n"), indent=1)
    for k, v in R.items():
        print(k)
        for a, b in v.items():
            print("   ", a, b)


main()
