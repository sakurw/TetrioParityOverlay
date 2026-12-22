"""Summary of solve output: summ.py <out.tsv>..."""
import sys

import numpy as np

for f in sys.argv[1:]:
    r = [l.split("\t") for l in open(f) if not l.strip().endswith("end")]
    for n in range(1, 6):
        q = [x for x in r if x[1] == str(n)]
        if not q:
            continue
        lo, hi, t = (np.array([float(x[k]) for x in q]) for k in (2, 3, 7))
        ex = hi - lo < 1e-4
        one, zero = ex & (lo > 0.9999), ex & (hi < 1e-4)
        near = (hi - lo < 0.01) & ~ex
        print(f"{f.split('/')[-1]} n={n} states {len(q)} exact {ex.mean():.3f} (zero {zero.sum()} mid {(ex & ~one & ~zero).sum()} one {one.sum()}) gap<.01 {near.sum()} "
              f"open {(~ex).sum()} time med {np.median(t):.2f} mean {t.mean():.2f}s")
