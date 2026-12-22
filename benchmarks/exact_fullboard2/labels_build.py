"""labels*.tsv (+ their states npz) -> results/m2/exact-labels/labels-v<k>.npz and a summary.

    python labels_build.py <version>
Keys of the npz: rows int16 [N,20], hold uint8 (7 = none), win uint8 [N,6], g0 uint8 (bag set before win[0]), bag uint8 (set left
after win[5]), row int64 (row in m6-netstudy/real.npz train_*), low uint8 (lowest column), undecided bool, lo float32 [N,3],
hi float32 [N,3] (certified: lo <= P_n <= hi for n = 1, 2, 3; max form = value of the shown position, best move), sec float32 [N,3].
Rows of held-out games are dropped again here (fit-split held_games_rows, acceptance-final row list).
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(os.path.dirname(HERE), "results", "m2")
OUT = os.path.join(M2, "exact-labels")
ver = sys.argv[1]
bad = np.concatenate([np.load(os.path.join(M2, "m6", "exact", "fit-split.npz"))["held_games_rows"], np.load(os.path.join(M2, "acceptance-final", "final-games-real-npz-train-rows.npz"))["rows"]])
cols, seen = {k: [] for k in ("rows", "hold", "win", "g0", "bag", "row", "low", "undecided", "lo", "hi", "sec")}, {}
dropped = 0
for f in sorted(glob.glob(os.path.join(OUT, "labels*.tsv"))):
    s = np.load(f.replace("labels_", "states_").replace("labels.tsv", "states.npz").replace(".tsv", ".npz"))
    cur = {}
    for line in open(f):
        x = line.rstrip("\n").split("\t")
        i = int(x[0])
        if x[1] != "end":
            cur.setdefault(i, {})[int(x[1])] = (float(x[2]), float(x[3]), float(x[4]))
            continue
        v, r = cur.pop(i), int(s["row"][i])
        if len(v) != 3:
            continue
        if r in seen:
            # solved again later: keep the tighter bound of each layer
            j = seen[r]
            for q, n in enumerate((1, 2, 3)):
                cols["lo"][j][q] = max(cols["lo"][j][q], v[n][0])
                cols["hi"][j][q] = min(cols["hi"][j][q], v[n][1])
                cols["sec"][j][q] += v[n][2]
            continue
        seen[r] = len(cols["row"])
        for k in ("rows", "hold", "win", "g0", "bag", "row", "low", "undecided"):
            cols[k].append(s[k][i])
        for j, k in enumerate(("lo", "hi", "sec")):
            cols[k].append([v[n][j] for n in (1, 2, 3)])
z = {k: np.array(v) for k, v in cols.items()}
ok = ~np.isin(z["row"], bad)
dropped = int((~ok).sum())
z = {k: v[ok] for k, v in z.items()}
z["lo"], z["hi"], z["sec"] = z["lo"].astype(np.float32), z["hi"].astype(np.float32), z["sec"].astype(np.float32)
assert (z["lo"] <= z["hi"] + 1e-6).all()
np.savez_compressed(os.path.join(OUT, f"labels-{ver}.npz"), **z)
w = z["hi"] - z["lo"]
S = {"file": f"labels-{ver}.npz", "states": int(len(w)), "dropped_held_out_rows": dropped, "undecided_by_the_trainers_list": int(z["undecided"].sum()),
     "lowest_column_histogram": np.bincount(z["low"], minlength=20).tolist(), "layers": {}, "types": {}}
for n in range(3):
    lo, hi = z["lo"][:, n], z["hi"][:, n]
    S["types"][f"P{n + 1}"] = {"exact 0": int((hi < 1e-5).sum()), "exact between 0 and 1": int(((hi - lo <= 1e-5) & (lo > 1e-5) & (hi < 1 - 1e-5)).sum()), "exact 1": int((lo > 1 - 1e-5).sum()),
                               "interval with hi < 1": int(((hi - lo > 1e-5) & (hi < 1 - 1e-5)).sum()), "interval with hi = 1, lo >= 0.99": int(((hi - lo > 1e-5) & (hi >= 1 - 1e-5) & (lo >= 0.99)).sum()),
                               "interval with hi = 1, lo < 0.99": int(((hi - lo > 1e-5) & (hi >= 1 - 1e-5) & (lo < 0.99)).sum())}
for n in range(3):
    lo, hi = z["lo"][:, n], z["hi"][:, n]
    ex = w[:, n] <= 1e-5
    mid = ex & (lo > 1e-4) & (hi < 1 - 1e-4)
    S["layers"][f"P{n + 1}"] = {"exact": int(ex.sum()), "exact_share": round(float(ex.mean()), 4), "exact_0": int((ex & (hi < 1e-4)).sum()), "exact_1": int((ex & (lo > 1 - 1e-4)).sum()),
                                "exact_between": int(mid.sum()), "share_between_of_exact": round(float(mid.sum() / max(ex.sum(), 1)), 4),
                                "interval_le_0.01": int((w[:, n] <= 0.01).sum()), "interval_wider": int((w[:, n] > 0.01).sum()), "mean_width": round(float(w[:, n].mean()), 4),
                                "hi_below_1": int((hi < 1 - 1e-4).sum()), "lo_above_0": int((lo > 1e-4).sum()), "mean_seconds": round(float(z["sec"][:, n].mean()), 2)}
    for a, b in ((6, 7), (8, 9), (10, 12), (13, 19)):
        m = (z["low"] >= a) & (z["low"] <= b)
        if m.any():
            S["layers"][f"P{n + 1}"][f"low {a}-{b}"] = {"states": int(m.sum()), "exact_share": round(float(ex[m].mean()), 4), "mean_of_exact": round(float(lo[m & ex].mean()), 4) if (m & ex).any() else None,
                                                         "between_of_exact": int((mid & m).sum()), "mean_width": round(float(w[m, n].mean()), 4)}
json.dump(S, open(os.path.join(OUT, f"labels-{ver}.json"), "w"), indent=1)
print(json.dumps(S, indent=1))
