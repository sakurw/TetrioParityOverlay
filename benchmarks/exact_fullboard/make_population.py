"""Replay decision states -> results/m2/exact-fullboard/population.npz + .bin (48-byte records, no ids).
Record: 20 x u16 rows, hold (7 = none), 6 pieces (current + 5 next), bag set left after them."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(os.path.dirname(HERE), "results", "m2")
OUT = os.path.join(M2, "exact-fullboard")
os.makedirs(OUT, exist_ok=True)
P = {c: i for i, c in enumerate("ijlostz")}
rec, over = [], 0
for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    r = list(e["rows"])
    while r and r[-1] == 0:
        r.pop()
    if len(r) > 20 or any(v == 1023 for v in r):
        over += 1
        continue
    g = 0
    for c in e["bag_rem"]:
        g |= 1 << P[c]
    g = g or 127
    ok = len(e["next"]) == 5
    for c in e["next"]:
        p = P[c]
        ok &= bool(g >> p & 1)
        g &= ~(1 << p)
        g = g or 127
    if not ok:
        over += 1
        continue
    rec.append((r + [0] * (20 - len(r)), 7 if e["hold"] is None else P[e["hold"]], [P[e["cur"]]] + [P[c] for c in e["next"]], g))
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
a = np.array([(tuple(x[0]), x[1], tuple(x[2]), x[3]) for x in rec], D)
a = a[np.random.default_rng(20261222).permutation(len(a))]      # the order carries no round information
a.tofile(os.path.join(OUT, "population.bin"))
top = 20 - (a["rows"][:, ::-1] != 0).argmax(1)
top[(a["rows"] == 0).all(1)] = 0
print(len(a), "states kept", over, "dropped; height >= 10:", int((top >= 10).sum()))
