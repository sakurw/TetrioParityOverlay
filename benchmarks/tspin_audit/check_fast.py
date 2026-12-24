"""Version 2 of the fast enumerator against the counting run (version 1, itself equal to the brute force in kinds):
check_fast.py <time2 output> -> pairs of full and mini T-spins per k must be the same; prints speed."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
C = {r["i"]: r for r in map(json.loads, open(os.path.join(D, "count-k5.jsonl")))}
R = [json.loads(l) for l in open(os.path.join(D, sys.argv[1]))]
bad = n = 0
for r in R:
    c = C[r["i"]]
    for k, e in enumerate(r["k"], 1):
        if k > c["k_done"]:
            continue
        n += 1
        if (e[1], e[2]) != (c["pairs_full"][k - 1], c["pairs_mini"][k - 1]):
            bad += 1
            if bad < 8:
                print("different", r["i"], k, e[1:3], c["pairs_full"][k - 1], c["pairs_mini"][k - 1])
print("positions", len(R), "compared", n, "different", bad)
for k in range(1, 8):
    v = np.array([r["k"][k - 1][0] for r in R if len(r["k"]) >= k])
    if not len(v):
        continue
    ch = np.array([r["k"][k - 1][5] for r in R if len(r["k"]) >= k])
    g = np.array([r["k"][k - 1][4] + r["k"][k - 1][7] for r in R if len(r["k"]) >= k])
    print("k<=%d n %d ms median %.2f 90%% %.2f 99%% %.1f max %.1f | children/s %.2fM, searches/s %.2fM" % (k, len(v), np.median(v), np.quantile(v, .9), np.quantile(v, .99), v.max(), ch.sum() / v.sum() / 1e3, g.sum() / v.sum() / 1e3))
