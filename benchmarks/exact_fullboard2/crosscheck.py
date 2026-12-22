"""Soundness checks of the new bounds against exact values.

    python crosscheck.py <exact solver.tsv> <brute.json or -> [lower:<bag.tsv>] [upper:<relax or free.tsv>] ...
Exact values: lines of the exact solver with status "exact" (index n lo hi ...), and brute.py values (independent move
generator, fractions). A lower bound above an exact value, or an upper bound below one, is a failure (exit code 1).
"""
import json
import sys

exact = {}
for line in open(sys.argv[1]):
    x = line.rstrip("\n").split("\t")
    if len(x) > 8 and x[8] == "exact":
        exact[(int(x[0]), int(x[1]))] = float(x[2])
brute = {}
if sys.argv[2] != "-":
    for i, v in json.load(open(sys.argv[2]))["values"].items():
        for n, y in enumerate(v):
            brute[(int(i), n + 1)] = float(y)
bad = 0
for a in sys.argv[3:]:
    kind, path = a.split(":", 1)
    stat = {"exact": [0, 0, 0, 0], "brute": [0, 0, 0, 0]}      # compared, tight (within 0.005), mid values compared, failures
    for line in open(path):
        x = line.rstrip("\n").split("\t")
        k = (int(x[0]), int(x[1]))
        v = float(x[2]) if kind == "lower" else float(x[3])
        for name, ref in (("exact", exact), ("brute", brute)):
            if k in ref:
                s = stat[name]
                s[0] += 1
                s[1] += abs(v - ref[k]) <= 0.005
                s[2] += 1e-4 < ref[k] < 1 - 1e-4
                f = v > ref[k] + 2e-5 if kind == "lower" else v < ref[k] - 2e-5
                s[3] += f
                if f:
                    print("FAIL", kind, path, k, "bound", v, name, ref[k])
    for name in stat:
        c, t, m, f = stat[name]
        print(f"{kind} {path} vs {name}: compared {c}, within 0.005 of the value {t}, values strictly between 0 and 1 {m}, failures {f}")
        bad += f
print("RESULT", "FAILED" if bad else "passed")
sys.exit(bool(bad))
