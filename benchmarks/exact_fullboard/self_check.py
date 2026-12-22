"""Self-check of solved values by real games: every group must pass or the data is not usable.

    python self_check.py jobs <states.bin> <solver.tsv> <jobs.txt> [per cell]   # stratified random sample
    python self_check.py judge <states.bin> <check.tsv> [out.json]              # exit code 1 on any failure
Strata: layer x board height (highest column <= 12 / 13..15 / >= 16) x kind (0, between, 1, only bounded with hi < 1).
Failures: a 0 that is ever won, a 1 that the optimal policy ever loses with every decision solved, a value or upper bound
that the players miss by more than 4.5 standard errors.
"""
import json
import sys

import numpy as np

D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def band(path):
    r = np.fromfile(path, D)["rows"]
    top = 20 - (r[:, ::-1] != 0).argmax(1)
    top[(r == 0).all(1)] = 0
    return np.where(top <= 12, "low <=12", np.where(top <= 15, "mid 13-15", "high >=16"))


def kind(lo, hi):
    return ("zero" if hi < 1e-4 else "one" if lo > 1 - 1e-4 else "between" if hi - lo <= 1e-4 else "bound" if hi < 1 - 1e-4 else None)


if sys.argv[1] == "jobs":
    b, cells = band(sys.argv[2]), {}
    for line in open(sys.argv[3]):
        x = line.rstrip("\n").split("\t")
        if x[1] != "end":
            i, n, lo, hi = int(x[0]), int(x[1]), float(x[2]), float(x[3])
            k = kind(lo, hi)
            if k:
                cells.setdefault((n, b[i], k), []).append((i, n, lo, hi))
    per = int(sys.argv[5]) if len(sys.argv) > 5 else 15
    rng = np.random.default_rng(20261222)
    jobs = []
    for c in sorted(cells):
        v = cells[c]
        pick = rng.permutation(len(v))[:per]
        jobs += [v[j] for j in pick]
        print(c, len(v), "->", len(pick))
    jobs = [jobs[j] for j in rng.permutation(len(jobs))]
    open(sys.argv[4], "w").write("".join(f"{i} {n} {lo:.7f} {hi:.7f}\n" for i, n, lo, hi in jobs))
    print("jobs", len(jobs))
else:
    b, cells, bad = band(sys.argv[2]), {}, []
    for line in open(sys.argv[3]):
        x = line.split("\t")
        i, n, lo, hi, g, sw, ow, op = int(x[0]), int(x[1]), float(x[2]), float(x[3]), int(x[4]), int(x[5]), int(x[6]), int(x[7])
        k = kind(lo, hi)
        c = cells.setdefault(f"P{n} {b[i]} {k}", {"values": 0, "games": 0, "strong_wins": 0, "optimal_wins": 0, "optimal_games": 0, "unsolved_decisions": 0, "failures": 0})
        f = []
        if k == "zero":
            f += ["a 0 was won"] * (sw > 0)
        else:
            se = max((hi * (1 - hi) / g) ** 0.5, 0.5 / g)
            f += ["strong player above the upper bound"] * (sw / g > hi + 4.5 * se)
            if ow >= 0 and op == 0:
                f += ["a 1 was lost"] * (k == "one" and ow < g)
                f += ["optimal policy misses the value"] * (k == "between" and abs(ow / g - lo) > 4.5 * se)
        c["values"] += 1
        c["games"] += g
        c["strong_wins"] += sw
        c["optimal_wins"] += max(ow, 0)
        c["optimal_games"] += g * (ow >= 0)
        c["unsolved_decisions"] += op
        c["failures"] += bool(f)
        if f:
            bad.append({"index": i, "layer": n, "lo": lo, "hi": hi, "games": g, "strong_wins": sw, "optimal_wins": ow, "why": f})
    for k in sorted(cells):
        print(k, cells[k])
    print("RESULT", "FAILED" if bad else "passed", len(bad), "of", sum(c["values"] for c in cells.values()))
    for x in bad[:12]:
        print("  ", x)
    if len(sys.argv) > 4:
        json.dump({"cells": cells, "failures": bad}, open(sys.argv[4], "w"), indent=1)
    sys.exit(bool(bad))
