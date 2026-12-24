"""Sums of the diagnostic counters of a run of the next core: diag_report.py <core output> [baseline output to compare the finds with]"""
import json, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
R = [json.loads(l) for l in open(os.path.join(D, sys.argv[1]))]
tot = {}
for r in R:
    for k, v in r.get("diag", {}).items():
        tot[k] = tot.get(k, 0) + v
print(sys.argv[1], "positions", len(R))
for k, v in tot.items():
    if v:
        print("   %-70s %d" % (k, v))
if len(sys.argv) > 2:
    B = {r["i"]: r for r in map(json.loads, open(os.path.join(D, sys.argv[2])))}
    same = sum(r["k"] == B[r["i"]]["k"] and r["facts"] == B[r["i"]]["facts"] for r in R)
    lost = sum(B[r["i"]]["k"][-1][0] - r["k"][-1][0] for r in R)
    print("   same finds as the full run: %d of %d positions; finds missing in all: %d of %d" % (same, len(R), lost, sum(B[r["i"]]["k"][-1][0] for r in R)))
