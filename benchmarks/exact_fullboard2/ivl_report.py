"""Shares of tight intervals per time budget: python ivl_report.py <minh.npy> name=<ivl.tsv> ... [--json out]
Several files after one name (comma separated) are merged per (state, budget): max lo, min hi."""
import json
import sys

import numpy as np


def load(paths):
    v = {}
    for p in paths.split(","):
        for l in open(p):
            x = l.rstrip("\n").split("\t")
            if x[1] == "end":
                continue
            k = (int(x[0]), float(x[2]))
            a = v.get(k, (0.0, 1.0))
            v[k] = (max(a[0], float(x[3])), min(a[1], float(x[4])))
    return v


def table(v, minh):
    out = {}
    for name, f in (("min height 6-9", lambda h: 6 <= h < 10), ("min height >= 10", lambda h: h >= 10), ("all tall", lambda h: h >= 6)):
        for b in sorted({k[1] for k in v}):
            g = np.array([h - l for (i, bb), (l, h) in v.items() if bb == b and f(minh[i])])
            if len(g):
                r = [x for (i, bb), x in v.items() if bb == b and f(minh[i])]
                out[f"{name} @ {b:g}s"] = {"states": len(g), "le_0.005": round(float((g <= 0.005).mean()), 4), "le_0.01": round(float((g <= 0.01).mean()), 4), "le_0.02": round(float((g <= 0.02).mean()), 4),
                                          "mean_width": round(float(g.mean()), 4), "exact_mid_values": int(sum(h - l <= 1e-4 and 1e-4 < l < 1 - 1e-4 for l, h in r)),
                                          "hi_below_1": int(sum(h < 1 - 1e-4 for l, h in r)), "tight_and_below_1": int(sum(h - l <= 0.01 and h < 1 - 1e-4 for l, h in r))}
    return out


if __name__ == "__main__":
    minh = np.load(sys.argv[1])
    res = {}
    for a in sys.argv[2:]:
        if "=" not in a:
            continue
        name, p = a.split("=", 1)
        res[name] = table(load(p), minh)
        for k, r in res[name].items():
            print(name, k, r)
    if "--json" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
