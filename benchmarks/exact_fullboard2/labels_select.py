"""States for the exact labels: training-split replay rows outside every held-out game.

    python labels_select.py           -> results/m2/exact-labels/states.bin (48-byte records) + states.npz (rows, hold, win, g0, bag, row, low)
Order: 1. undecided states (error-anatomy/train-states.npz) with lowest column >= 6, 2. undecided with lowest column 3-5 (first 1,000),
3. the other undecided ones with lowest column >= 3, 4. other training rows with lowest column >= 6 (random order).
Excluded games: m6/exact/fit-split.npz held_games_rows (validation and first acceptance sample), the games of the frozen
acceptance-final sample (exact row list acceptance-final/final-games-real-npz-train-rows.npz), test games (not in train_* at all).
Rows labelled by an earlier run (labels_run*.tsv) are left out. Game numbers exist only in memory; nothing of them is written.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(os.path.dirname(HERE), "results", "m2")
OUT = os.path.join(M2, "exact-labels")
REC = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])

P = {c: i for i, c in enumerate("ijlostz")}
ids, rec = {}, []
for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    g = ids.setdefault(e["id"], len(ids))
    r = list(e["rows"])
    while r and r[-1] == 0:
        r.pop()
    if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
        continue
    rec.append([g] + r + [0] * (20 - len(r)) + [7 if e["hold"] is None else P[e["hold"]], P[e["cur"]], sum(1 << P[c] for c in e["bag_rem"])] + [P[c] for c in e["next"][:5]])
n = len(ids)
del ids
t = np.array(rec, np.int32)
test = np.isin(t[:, 0], np.random.default_rng(1).permutation(n)[:max(n // 8, 1)])
g0 = t[:, 23] | (1 << t[:, 22])
win = np.concatenate([t[:, 22:23], t[:, 24:29]], 1)
ok, g = np.ones(len(t), bool), g0.copy()
for k in range(6):
    ok &= (g >> win[:, k] & 1) == 1
    g &= ~(1 << win[:, k])
    g[g == 0] = 127
z = np.load(os.path.join(M2, "m6-netstudy", "real.npz"))
k = ~test & ok
assert (t[k, 1:21] == z["train_rows"]).all() and (win[k] == z["train_win"]).all(), "the rebuilt rows differ from real.npz"
game, rows, hold, w6, bag, gz = t[k, 0], t[k, 1:21], t[k, 21], win[k], g[k], g0[k]
keep = np.ones(len(rows), bool)
keep[np.load(os.path.join(M2, "m6", "exact", "fit-split.npz"))["held_games_rows"]] = False
# frozen final sample: exact row list of its games (made by the acceptance agent from the game identities; read only)
fin = np.load(os.path.join(M2, "acceptance-final", "final-games-real-npz-train-rows.npz"))["rows"]
keep[fin] = False
# rows that already have labels from an earlier run (any run file: index -> row through its own states npz)
os.makedirs(OUT, exist_ok=True)
have = np.zeros(len(rows), bool)
redo = set()        # rows whose P_1 or P_2 stayed open: tall ones are solved again with the longer budget
import glob
for f in glob.glob(os.path.join(OUT, "labels_run*.tsv")):
    zr = np.load(f.replace("labels_", "states_").replace(".tsv", ".npz"))["row"]
    for line in open(f):
        x = line.rstrip("\n").split("\t")
        if x[1] == "end":
            have[zr[int(x[0])]] = True
        elif int(x[1]) <= 2 and float(x[3]) - float(x[2]) > 0.01:
            redo.add(int(zr[int(x[0])]))
print("training rows", len(rows), "kept", int(keep.sum()), "| rows of final-sample games", len(fin), "| rows labelled before", int(have.sum()), "of them still allowed", int((have & keep).sum()))
keep_new = keep & ~have
h_ = np.zeros((len(rows), 10), np.int32)
for y in range(20):
    for x in range(10):
        h_[:, x] = np.where(rows[:, y] >> x & 1, y + 1, h_[:, x])
again = np.array(sorted(r for r in redo if h_[r].min() >= 12 and keep[r]), np.int64)
print("open P_1 / P_2 on tall rows, solved again:", len(again))
h = np.zeros((len(rows), 10), np.int32)
for y in range(20):
    for x in range(10):
        h[:, x] = np.where(rows[:, y] >> x & 1, y + 1, h[:, x])
low = h.min(1)
tz = np.load(os.path.join(M2, "error-anatomy", "train-states.npz"))
key = lambda r, hh, w: np.concatenate([r.astype(np.int32), np.asarray(hh)[:, None].astype(np.int32), w.astype(np.int32)], 1)  # noqa: E731
where = {}
for i, x in enumerate(key(rows, hold, w6)):
    where.setdefault(x.tobytes(), i)
und = np.array(sorted({where[x.tobytes()] for x in key(tz["rows"], tz["hold"], tz["win"]) if x.tobytes() in where}))
und = und[keep_new[und]]
rng = np.random.default_rng(20261223)
und = rng.permutation(und)
a = und[low[und] >= 6]
b = und[(low[und] >= 3) & (low[und] < 6)]
rest = np.setdiff1d(np.nonzero(keep_new & (low >= 6))[0], und)
rest = rng.permutation(rest)[:80000]
# Order from the third run on: the undecided list turned out to hold only states with P_1 = P_2 = 1 (it is "undecided" for 5
# T-spins), so the other rows come first, the tallest first (that is where values below 1 are), mixed 4 : 1 with undecided ones.
tall = rest[np.argsort(-low[rest], kind="stable")]
tall = np.concatenate([rng.permutation(tall[low[tall] >= 12]), rng.permutation(tall[(low[tall] >= 9) & (low[tall] < 12)]), tall[low[tall] < 9]])
mix, ia, it = [], 0, 0
while it < len(tall) or ia < len(a):
    mix.extend(tall[it:it + 4].tolist())
    it += 4
    mix.extend(a[ia:ia + 1].tolist())
    ia += 1
order = np.array(again.tolist() + mix + b.tolist(), np.int64)
print("undecided kept", len(und), "low >= 6:", len(a), "low 3-5:", len(b), "other rows low >= 6:", len(rest), "total", len(order))
s = np.zeros(len(order), REC)
s["rows"], s["hold"], s["w"], s["bag"] = rows[order], hold[order], w6[order], bag[order]
os.makedirs(OUT, exist_ok=True)
s.tofile(os.path.join(OUT, "states.bin"))
np.savez_compressed(os.path.join(OUT, "states.npz"), rows=rows[order].astype(np.int16), hold=hold[order].astype(np.uint8), win=w6[order].astype(np.uint8), g0=gz[order].astype(np.uint8),
                    bag=bag[order].astype(np.uint8), row=order.astype(np.int64), low=low[order].astype(np.uint8), undecided=np.isin(order, und))
