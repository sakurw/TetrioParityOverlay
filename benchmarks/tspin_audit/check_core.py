"""TSpinCompleteCore (C#, ITSpinCore) against the counting run and, by replay, against the rules of the truth tool.
check_core.py <core output> <plans> <verify output>
1. slots (T placement + lines) of full and of all T-spins within k = the counting run's (complete enumeration, another program);
2. every way replays: reachable placements in HOLD order, T-spin of the told kind and lines;
3. facts: the told bits against the way (HOLD anywhere, a setup clears, T as a setup piece);
4. Complete(k) in order, no find for a k that was already complete."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
C = {r["i"]: r for r in map(json.loads, open(os.path.join(D, "count-k5.jsonl")))}
R = [json.loads(l) for l in open(os.path.join(D, sys.argv[1]))]
n = ok = 0
for r in R:
    c = C[r["i"]]
    for k, e in enumerate(r["k"]):
        if k < c["k_done"]:
            n += 1
            good = (e[1], e[2]) == (c["cum_slots_full"][k], c["cum_slots_all"][k])
            ok += good
            if not good and n - ok < 6:
                print("slots differ", r["i"], k + 1, e, c["cum_slots_full"][k], c["cum_slots_all"][k])
print("positions", len(R), "| slots within k equal to the counting run:", ok, "of", n, "| order of Complete and finds right:", sum(r["order_ok"] for r in R), "| done:", dict(zip(*np.unique([r["done"] for r in R], return_counts=True))))
ms = np.array([r["ms"] for r in R]); told = np.array([r["work"][5] for r in R])
print("ms median %.1f 90%% %.0f 99%% %.0f max %.0f | finds mean %.0f median %.0f max %d | boards stored at most: mean %.0f max %d" % (np.median(ms), np.quantile(ms, .9), np.quantile(ms, .99), ms.max(), told.mean(), np.median(told), told.max(), np.mean([r["work"][4] for r in R]), max(r["work"][4] for r in R)))
if len(sys.argv) > 3:
    plans = open(os.path.join(D, sys.argv[2]))
    v = {}
    bad_facts = total = 0
    verdicts = {}
    for line, res in zip(plans, open(os.path.join(D, sys.argv[3]))):
        p, q = json.loads(line), json.loads(res)
        assert p["i"] == q["i"]
        for plan, verdict in zip(p["plans"], q["verdicts"]):
            total += 1
            head = "ok" if verdict.startswith("ok") and "here" not in verdict and "hold flag" not in verdict else verdict.split(";")[-1].strip() if verdict.startswith("ok") else verdict.split(": ", 1)[-1]
            verdicts[head] = verdicts.get(head, 0) + 1
            f = plan["facts"]
            steps = plan["steps"]
            hold = any(s["hold"] for s in steps)
            tset = any(s["p"] == 5 for s in steps[:-1])
            clear = "clears" in verdict
            if bool(f & 1) != hold or bool(f & 4) != tset or bool(f & 2) != clear:
                bad_facts += 1
    print("ways replayed:", total, verdicts, "| facts HOLD / setup clear / T setup not as the way says:", bad_facts)
