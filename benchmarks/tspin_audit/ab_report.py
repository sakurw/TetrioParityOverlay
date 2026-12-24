"""Old against new in turn in one process (check program, command ab): ab_report.py <output>"""
import json, os, statistics as st, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
R = [json.loads(l) for l in open(os.path.join(D, sys.argv[1]))]
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
for key in ("ms", "mean"):
    o = [r["old_" + key] for r in R]; n = [r["new_" + key] for r in R]
    print("%s: old median %.1f 90%% %.1f max %.1f sum %.0f | new median %.1f 90%% %.1f max %.1f sum %.0f | ratio of sums %.2f, median of ratios %.2f | within 100 ms: old %d new %d of %d"
          % ("best" if key == "ms" else "mean", st.median(o), q(o, .9), max(o), sum(o), st.median(n), q(n, .9), max(n), sum(n), sum(o) / sum(n),
             st.median([a / b for a, b in zip(o, n)]), sum(v <= 100 for v in o), sum(v <= 100 for v in n), len(R)))
print("same number of finds:", sum(r["old_finds"] == r["new_finds"] for r in R), "of", len(R))
