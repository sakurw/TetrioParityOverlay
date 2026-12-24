"""The unit result set (slot x first placement) with and without skipping known slots, and against the counting run:
check_units.py <units without skip> <units with skip>"""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
A = [json.loads(l) for l in open(os.path.join(D, sys.argv[1]))]
B = [json.loads(l) for l in open(os.path.join(D, sys.argv[2]))]
C = {r["i"]: r for r in map(json.loads, open(os.path.join(D, "count-k5.jsonl")))}
same = n = slot_ok = m = 0
for a, b in zip(A, B):
    assert a["i"] == b["i"]
    for k in range(min(len(a["k"]), len(b["k"]))):
        n += 1
        same += a["k"][k][1:5] == b["k"][k][1:5] and a["k"][k][9] == b["k"][k][9]
        c = C[a["i"]]
        if k < c["k_done"]:
            m += 1
            slot_ok += (a["k"][k][1], a["k"][k][2]) == (c["cum_slots_full"][k], c["cum_slots_all"][k])
print("cases", n, "| skip and no skip give the same set:", same, "| compared with the counting run", m, "slots equal:", slot_ok)
for k in range(3, 8):
    S = [(a, b) for a, b in zip(A, B) if len(a["k"]) >= k and len(b["k"]) >= k]
    if not S:
        continue
    ta = np.array([a["k"][k - 1][0] for a, _ in S]); tb = np.array([b["k"][k - 1][0] for _, b in S])
    print("k<=%d n %d: total ms %.0f -> %.0f (x%.2f) | median %.1f -> %.1f, 90%% %.0f -> %.0f | T searches %d -> %d of %d slot tests, %d children" % (
        k, len(S), ta.sum(), tb.sum(), ta.sum() / tb.sum(), np.median(ta), np.median(tb), np.quantile(ta, .9), np.quantile(tb, .9),
        sum(a["k"][k - 1][7] for a, _ in S), sum(b["k"][k - 1][7] for _, b in S), sum(b["k"][k - 1][6] for _, b in S), sum(b["k"][k - 1][5] for _, b in S)))
    print("      units per position (slot x first placement, full): mean %.0f max %d; slots full mean %.1f" % (np.mean([b["k"][k - 1][3] for _, b in S]), max(b["k"][k - 1][3] for _, b in S), np.mean([b["k"][k - 1][1] for _, b in S])))
