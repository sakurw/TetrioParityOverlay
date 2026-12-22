"""Which states of the one-shot sample the plan prover (exact_fullboard2 bagrun) cannot handle: after HOLD, the current piece comes from
the hold, but with exactly one piece left in the bag the program takes all six visible pieces as drawn from that bag."""
import glob

import numpy as np

import acceptance as A

D = "results/m2/acceptance-final/"
z, r = dict(np.load(D + "states.npz")), np.fromfile(D + "states48.bin", A.REC)
one = np.array([bin(int(b)).count("1") == 1 for b in r["bag"]])
perm = np.array([len(set(w.tolist()) | {p for p in range(7) if b >> p & 1}) == 7 for w, b in zip(r["w"], r["bag"])])
rule = one & ~perm
print("states the rule names:", rule.sum(), "of", len(r), "| after hold:", (rule & (z["after_hold"] == 1)).sum(), "| per band", np.bincount(z["band"][rule], minlength=3).tolist(), "of", np.bincount(z["band"]).tolist(),
      "| population share %.2f%%" % (100 * z["w"][rule].sum()))
for n in (3, 4, 5):
    tried, crash = [], []
    for q in glob.glob(D + f"bag/n{n}-*.tsv"):
        ids = [int(x) for x in open(q[:-4] + ".txt").read().split()]
        for line in open(q):
            f = line.split("\t")
            tried.append(ids[int(f[0])])
            if f[3] == "crash":
                crash.append(ids[int(f[0])])
    t, c = np.array(tried, int), np.array(crash, int)
    if len(t):
        print(f"P_{n}: tried {len(t)}, crashed {len(c)}, crashed and named {rule[c].sum() if len(c) else 0}, named but not crashed {(rule[t]).sum() - (rule[c].sum() if len(c) else 0)}, crashes per band {np.bincount(z['band'][c], minlength=3).tolist() if len(c) else 0}, tried per band {np.bincount(z['band'][t], minlength=3).tolist()}")
