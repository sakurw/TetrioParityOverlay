"""Node counts of the solver with whole and with cropped boards in its table keys. python proofs.py <work folder>"""
import json
import os
import sys

import numpy as np

W = sys.argv[1]
mh = np.load(W + "/s90.npy")
o = {}
for n in (2, 3):
    if not os.path.exists(f"{W}/s{n}-crop.tsv"):
        continue
    F, C, K = (np.loadtxt(f"{W}/s{n}-{m}.tsv") for m in ("full", "crop", "count"))
    k = min(map(len, (F, C, K)))
    F, C, K = F[:k], C[:k], K[:k]
    done = lambda a: a[:, 6] == 0
    both, nodes = done(F) & done(C), lambda a: a[:, 3] + a[:, 4]
    big = both & (nodes(F) >= 100)
    r = dict(states=k, solved_full=int(done(F).sum()), solved_cropped=int(done(C).sum()), solved_both=int(both.sum()),
             different_values=int((abs(F[both, 1] - C[both, 1]) > 2e-6).sum() + (abs(F[both, 2] - C[both, 2]) > 2e-6).sum()),
             contradictions=int(((F[:, 1] > C[:, 2] + 2e-6) | (C[:, 1] > F[:, 2] + 2e-6)).sum()),
             nodes_full=int(nodes(F)[both].sum()), nodes_cropped=int(nodes(C)[both].sum()),
             nodes_saved=float(1 - nodes(C)[both].sum() / max(nodes(F)[both].sum(), 1)),
             median_saved_100_nodes_or_more=float(np.median(1 - nodes(C)[big] / nodes(F)[big])) if big.any() else None, states_100_nodes_or_more=int(big.sum()),
             distinct_keys_full=int(K[:, 7].sum()), distinct_keys_cropped=int(K[:, 8].sum()), keys_merged=float(1 - K[:, 8].sum() / K[:, 7].sum()))
    for b, m in ((">=10", mh[:k] >= 10), (">=14", mh[:k] >= 14)):
        r["keys_merged " + b] = float(1 - K[m, 8].sum() / max(K[m, 7].sum(), 1))
    o[f"P{n}"] = r
json.dump(o, open(W + "/proofs.json", "w"), indent=1)
print(json.dumps(o, indent=1))
