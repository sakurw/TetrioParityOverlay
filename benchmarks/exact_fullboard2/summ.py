"""Share of states whose proven bounds are tight, per layer and height band.
    python summ.py <states.bin> <solver.tsv> [more.tsv ...]      # lines: index n lo hi ...; several files are merged (max lo, min hi)
"""
import sys

import numpy as np

D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def tops(path):
    r = np.fromfile(path, D)["rows"]
    top = 20 - (r[:, ::-1] != 0).argmax(1)
    top[(r == 0).all(1)] = 0
    return top


def load(paths):
    v = {}
    for p in paths:
        for line in open(p):
            x = line.rstrip("\n").split("\t")
            if len(x) < 4 or x[1] == "end":
                continue
            k = (int(x[0]), int(x[1]))
            lo = float(x[2])
            hi = float(x[3]) if x[3] not in ("done", "open") else 1.0     # certificate files have no upper bound
            a = v.get(k, (0.0, 1.0))
            v[k] = (max(a[0], lo), min(a[1], hi))
    # monotone in n: P_n <= P_(n-1), P_n >= P_(n+1)
    for (i, n) in sorted(v):
        if (i, n - 1) in v:
            v[(i, n)] = (v[(i, n)][0], min(v[(i, n)][1], v[(i, n - 1)][1]))
    for (i, n) in sorted(v, reverse=True):
        if (i, n + 1) in v:
            v[(i, n)] = (max(v[(i, n)][0], v[(i, n + 1)][0]), v[(i, n)][1])
    return v


def table(top, v, bands=((0, 5), (6, 9), (10, 12), (13, 15), (16, 20), (0, 20))):
    out = {}
    for n in range(1, 6):
        for a, z in bands:
            g = [v[(i, n)] for (i, m) in v if m == n and a <= top[i] <= z]
            if not g:
                continue
            d = np.array([h - l for l, h in g])
            out[f"P{n} top {a}-{z}"] = {"states": len(g), "le_0.005": round(float((d <= 0.005).mean()), 4), "le_0.01": round(float((d <= 0.01).mean()), 4),
                                         "le_0.02": round(float((d <= 0.02).mean()), 4), "one": int(sum(l > 1 - 1e-4 for l, h in g)),
                                         "zero": int(sum(h < 1e-4 for l, h in g)), "mean_gap": round(float(d.mean()), 4)}
    return out


if __name__ == "__main__":
    t = table(tops(sys.argv[1]), load(sys.argv[2:]))
    for k, r in t.items():
        print(k, r)
