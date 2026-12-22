"""w-labels.tsv -> results/m2/exact-labels/w-labels-v<k>.npz (W form: value after a move, before the next piece is revealed).

    python w_build.py <version>
Keys: rows int16 [N,20], hold uint8 (7 = none, +8 = lock), q uint8 [N,5], bag uint8 (set the 6th piece is drawn from), row int64
(real.npz train_* row the state was derived from), index int64 (record in w-states.bin), lo, hi float32 [N,3]: certified bounds of
W_n = mean over the revealed piece r of P_n(rows, hold, [q, r]), n = 1, 2, 3; plo, phi float32 [N,3,7]: the bounds per revealed
piece (NaN where the piece is not in the bag).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "m2", "exact-labels")
REC = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
s, rows = np.fromfile(os.path.join(OUT, "w-states.bin"), REC), np.load(os.path.join(OUT, "w-states-rows.npy"))
cur, idx, lo, hi, plo, phi = {}, [], [], [], [], []
for line in open(os.path.join(OUT, "w-labels.tsv")):
    x = line.rstrip("\n").split("\t")
    i = int(x[0])
    if x[1] != "end":
        cur.setdefault(i, {})[int(x[1])] = (float(x[2]), float(x[3]), [tuple(float(v) for v in p.split(":")) for p in x[5:]])
        continue
    v = cur.pop(i, {})
    if len(v) != 3:
        continue
    a, b = np.full((3, 7), np.nan, np.float32), np.full((3, 7), np.nan, np.float32)
    for n in (1, 2, 3):
        for r, l, h in v[n][2]:
            a[n - 1, int(r)], b[n - 1, int(r)] = l, h
    idx.append(i)
    lo.append([v[n][0] for n in (1, 2, 3)])
    hi.append([v[n][1] for n in (1, 2, 3)])
    plo.append(a)
    phi.append(b)
idx = np.array(idx)
z = dict(rows=s["rows"][idx].astype(np.int16), hold=s["hold"][idx], q=s["w"][idx, :5], bag=s["bag"][idx], row=rows[idx].astype(np.int64), index=idx.astype(np.int64),
         lo=np.array(lo, np.float32), hi=np.array(hi, np.float32), plo=np.array(plo), phi=np.array(phi))
assert (z["lo"] <= z["hi"] + 1e-6).all()
np.savez_compressed(os.path.join(OUT, f"w-labels-{sys.argv[1]}.npz"), **z)
w = z["hi"] - z["lo"]
print("states", len(idx))
for n in range(3):
    l, h = z["lo"][:, n], z["hi"][:, n]
    print(f"W_{n + 1}: exact {int((w[:, n] <= 1e-5).sum())} (0: {int((h < 1e-5).sum())}, between: {int(((w[:, n] <= 1e-5) & (l > 1e-5) & (h < 1 - 1e-5)).sum())}, 1: {int((l > 1 - 1e-5).sum())}), "
          f"width <= 0.01: {int((w[:, n] <= 0.01).sum())}, hi < 1: {int((h < 1 - 1e-5).sum())}, mean width {w[:, n].mean():.4f}")
