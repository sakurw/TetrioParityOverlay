"""Extension of the truth audit to lowest column 6-13 (old replay states): what could be solved, exact intermediate values, and how
often a certified bound contradicts the shown value.  python truth_audit_ext.py -> results/m2/truth-audit/extension-summary.json"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.path.dirname(HERE), "results", "m2", "truth-audit")
pool = np.load(os.path.join(D, "pool.npz"))
SRC = ("first acceptance sample", "final acceptance sample", "older replay states (population)")


def bounds(f):
    v = {}
    for l in open(os.path.join(D, f)):
        x = l.rstrip("\n").split("\t")
        if x[1] != "end":
            v.setdefault(int(x[0]), {})[int(x[1])] = (float(x[2]), float(x[3]))
    return {i: np.array([q[n] for n in (1, 2, 3, 4)]) for i, q in v.items() if len(q) == 4}


def shown(m):
    t = np.array([[float(x) for x in l.split("\t")] for l in open(os.path.join(D, f"pool-shown-{m}.tsv"))])
    return t[np.argsort(t[:, 0])][:, 1:6]


S = {m: shown(m) for m in "WD"}
out = {"pool": {"states": int(len(pool["src"])), "by source": {SRC[k]: int((pool["src"] == k).sum()) for k in range(3)}, "lowest column": "6-13",
                "note": "random states with lowest column 6-13, no after-hold states; exact duplicates removed"}}
mids = []
for tag, f, what in (("random", "audit-A.tsv", "500 states drawn at random from the pool"), ("shown undecided", "audit-B.tsv", "states of the pool whose shown P_3 (model W) is in .05-.95, in random order")):
    if not os.path.exists(os.path.join(D, f)):
        continue
    B = bounds(f)
    idx = np.array(sorted(B))
    lo, hi = np.array([B[i][:, 0] for i in idx]), np.array([B[i][:, 1] for i in idx])
    r = {"selection": what, "tried": int(len(idx)), "by source": {SRC[k]: int((pool["src"][idx] == k).sum()) for k in range(3)}, "layers": {}, "contradictions": {}}
    for n in range(4):
        ex = hi[:, n] - lo[:, n] <= 1e-5
        mid = ex & (lo[:, n] >= 0.02) & (hi[:, n] <= 0.98)
        r["layers"][f"P{n + 1}"] = {"exact": int(ex.sum()), "exact 0": int((ex & (hi[:, n] < 1e-5)).sum()), "exact 1": int((ex & (lo[:, n] > 1 - 1e-5)).sum()), "exact in .02-.98": int(mid.sum()),
                                    "not solved": int((~ex).sum()), "of them with an upper bound below 1": int((~ex & (hi[:, n] < 1 - 1e-5)).sum()), "of them with a lower bound above 0.5": int((~ex & (lo[:, n] > 0.5)).sum())}
        for j in np.nonzero(mid)[0]:
            mids.append({"set": tag, "state": int(idx[j]), "layer": n + 1, "lowest column": int(pool["low"][idx[j]]), "truth": round(float(lo[j, n]), 4),
                         "shown W": round(float(S["W"][idx[j], n]), 4), "shown D": round(float(S["D"][idx[j], n]), 4)})
        for m in "WD":
            s = S[m][idx, n]
            c = {"states": int(len(idx)), "shown above the certified upper bound by > 0.005": int((s > hi[:, n] + 0.005).sum()), "by > 0.02": int((s > hi[:, n] + 0.02).sum()), "by > 0.10": int((s > hi[:, n] + 0.10).sum()),
                 "shown below the certified lower bound by > 0.005": int((s < lo[:, n] - 0.005).sum()), "by > 0.02 ": int((s < lo[:, n] - 0.02).sum()), "by > 0.10 ": int((s < lo[:, n] - 0.10).sum()),
                 "not solved exactly": int((~ex).sum()), "not solved and shown above the upper bound by > 0.005": int((~ex & (s > hi[:, n] + 0.005)).sum()),
                 "not solved and shown below the lower bound by > 0.005": int((~ex & (s < lo[:, n] - 0.005)).sum())}
            r["contradictions"].setdefault(m, {})[f"P{n + 1}"] = c
    # P_5: only the bound P_5 <= P_4
    for m in "WD":
        s = S[m][idx, 4]
        r["contradictions"][m]["P5 (upper bound of P_4 only)"] = {"states": int(len(idx)), "shown above the certified upper bound by > 0.005": int((s > hi[:, 3] + 0.005).sum()), "by > 0.02": int((s > hi[:, 3] + 0.02).sum())}
    out[tag] = r
out["exact_intermediate_values_found"] = {"count per layer": {f"P{n}": sum(1 for q in mids if q["layer"] == n) for n in (1, 2, 3, 4)}, "values": mids}
for m in "WD":
    e = np.array([q[f"shown {m}"] - q["truth"] for q in mids if q["layer"] >= 2])
    if len(e):
        out["exact_intermediate_values_found"][f"shown {m} - truth (P_2..P_4)"] = {"n": int(len(e)), "mean": round(float(e.mean()), 4), "mean abs": round(float(np.abs(e).mean()), 4), "above +0.02": int((e > 0.02).sum()), "below -0.02": int((e < -0.02).sum())}
json.dump({"extension_lowest_column_6_13": out}, open(os.path.join(D, "extension-summary.json"), "w"), indent=1)
for tag in ("random", "shown undecided"):
    if tag in out:
        print(tag, out[tag]["tried"], json.dumps(out[tag]["layers"]))
        for m in "WD":
            print("  ", m, json.dumps(out[tag]["contradictions"][m]))
print(json.dumps(out["exact_intermediate_values_found"])[:1500])
