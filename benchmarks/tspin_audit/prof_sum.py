"""Sums of the profile of core runs: prof_sum.py <output> ... (ms summed over the workers; wall = sum of the runs' ms)"""
import json, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
N = ["finals", "expand", "merge", "setup search", "slot test", "told check", "T search", "tell", "work"]
for fn in sys.argv[1:]:
    R = [json.loads(l) for l in open(os.path.join(D, fn))]
    p = [sum(r["profile"][i] for r in R) for i in range(9)]
    w = [sum(r["work"][i] for r in R) for i in range(9)]
    print(fn, "wall %.0f ms" % sum(r["ms"] for r in R), " ".join("%s %.0f" % (N[i], p[i]) for i in range(9)),
          "derive %.0f" % sum(r.get("diag", {}).get("derive_ms", 0) for r in R), "| children %d slot tests %d T searches %d" % (w[1], w[2], w[3]))
