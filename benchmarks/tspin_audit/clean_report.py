"""Clean times of a1-2 (run_clean.ps1): clean_report.py [json to write]"""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
out = {}
def load(n):
    p = os.path.join(D, n)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None
for most, files in ((5, ("clean-%s-k5-1.jsonl", "clean-%s-k5-2.jsonl")), (6, ("clean-%s-k6.jsonl",))):
    for cfg, label in (("p4", "4 threads on P-cores"), ("e8", "8 threads on E-cores")):
        runs = [r for r in (load(f % cfg) for f in files) if r]
        if not runs: continue
        best = np.min([[r["ms"] for r in run] for run in runs], axis=0)
        done = sum(r["done"] == most for r in runs[0])
        ok = np.array([r["done"] == most for r in runs[0]])
        line = {"positions": len(best), "complete": done, "median_ms": float(np.median(best)), "p90_ms": float(np.quantile(best, .9)), "p99_ms": float(np.quantile(best, .99)), "max_ms": float(best.max()),
                "within_100ms": float((best <= 100).mean()), "within_300ms": float((best <= 300).mean()), "within_1s": float((best <= 1000).mean()),
                "complete_within_1s": int(((best <= 1000) & ok).sum()), "sum_ms": float(best.sum()), "runs": len(runs)}
        if len(runs) > 1: line["within_100ms_each_run"] = [float((np.array([r["ms"] for r in run]) <= 100).mean()) for run in runs]
        out["most %d, %s" % (most, label)] = line
        print("most %d, %s: %s" % (most, label, json.dumps(line)))
for cfg in ("p4", "e8"):
    for after in (5, 40, 300):
        r = load("clean-cancel-%s-%d.jsonl" % (cfg, after))
        if r:
            out["cancel %s after %d ms" % (cfg, after)] = r[0]
            print("cancel", cfg, "after", after, "ms:", json.dumps(r[0]))
if len(sys.argv) > 1: json.dump(out, open(sys.argv[1], "w"), indent=1)
