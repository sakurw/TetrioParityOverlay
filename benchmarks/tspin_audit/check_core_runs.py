"""Two runs of the core's check program must tell the same finds: check_core_runs.py <run a> <run b>
(per position: finds and distinct slots within every k, finds by facts). Prints times and the work of run b."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
A = {r["i"]: r for r in map(json.loads, open(os.path.join(D, sys.argv[1])))}
B = {r["i"]: r for r in map(json.loads, open(os.path.join(D, sys.argv[2])))}
ids = [i for i in A if i in B]
same = sum(A[i]["k"] == B[i]["k"] and A[i]["facts"] == B[i]["facts"] and A[i]["done"] == B[i]["done"] for i in ids)
print("positions", len(ids), "| same finds per k and by facts:", same, "| order right in b:", sum(B[i]["order_ok"] for i in ids))
for nm, R in (("a", A), ("b", B)):
    ms = np.array([R[i]["ms"] for i in ids])
    print(" %s: ms median %.1f, 90%% %.0f, 99%% %.0f, max %.0f | within 100 ms %.3f, 300 ms %.3f, 1 s %.3f | T searches %d, boards not searched %s" % (
        nm, np.median(ms), np.quantile(ms, .9), np.quantile(ms, .99), ms.max(), (ms <= 100).mean(), (ms <= 300).mean(), (ms <= 1000).mean(),
        sum(R[i]["work"][3] for i in ids), sum(R[i]["work"][6] for i in ids) if len(R[ids[0]]["work"]) > 6 else "-"))
