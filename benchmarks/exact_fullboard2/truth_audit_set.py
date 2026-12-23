"""States of the truth audit: tall training-split positions whose P_n is known exactly and lies in .02-.98.

    python truth_audit_set.py     -> results/m2/truth-audit/audit.npz, states48.bin (solver), states49.bin (AcceptanceApp)
Sources: exact-labels/labels-audit.npz (max form, replay positions) and exact-labels/w-labels-audit.npz (positions after a move and
search leaves from the trainer; one revealed piece per state and layer). audit.npz: rows, hold, win [N,6], bag (after win[5]),
before (bag before win[1]), low, src (0 = replay position, 1 = after-move / leaf position), row (real.npz train_* row it comes from),
cluster (anonymous game number for clustered errors), in_v10 (the position was in a max-form label file run15 loaded),
lo, hi [N,3] (certified bounds of P_1..P_3), mid [N,3] (exact and in .02-.98).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(os.path.dirname(HERE), "results", "m2")
L, OUT = os.path.join(M2, "exact-labels"), os.path.join(M2, "truth-audit")
REC = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
rng = np.random.default_rng(20261223)


def after(g, p):
    g = g & ~(1 << p)
    return g if g else 127


def before(g, p):       # bag set before piece p was drawn, given the set after it
    return (1 << p) if g == 127 else g | (1 << p)


ismid = lambda lo, hi: (hi - lo <= 1e-5) & (lo >= 0.02) & (hi <= 0.98)  # noqa: E731
A = dict(np.load(os.path.join(L, "labels-audit.npz")))
v10 = set(np.load(os.path.join(L, "labels-v10.npz"))["row"].tolist())
S = []
for i in np.nonzero(ismid(A["lo"], A["hi"]).any(1))[0]:
    S.append(dict(rows=A["rows"][i], hold=int(A["hold"][i]), win=A["win"][i].astype(int), bag=int(A["bag"][i]), low=int(A["low"][i]), src=0, row=int(A["row"][i]),
                  in_v10=int(A["row"][i]) in v10, lo=A["lo"][i], hi=A["hi"][i]))
W = dict(np.load(os.path.join(L, "w-labels-audit.npz")))
m = ismid(W["plo"], W["phi"])
for i in np.nonzero(m.any((1, 2)) & (W["hold"] < 8))[0]:
    pick = sorted({int(rng.choice(np.nonzero(m[i, n])[0])) for n in range(3) if m[i, n].any()})
    for r in pick:
        rows = W["rows"][i]
        h = np.zeros(10, int)
        for y in range(20):
            for x in range(10):
                if rows[y] >> x & 1:
                    h[x] = y + 1
        S.append(dict(rows=rows, hold=int(W["hold"][i]), win=np.array(list(W["q"][i]) + [r]), bag=after(int(W["bag"][i]), r), low=int(h.min()), src=1, row=int(W["row"][i]),
                      in_v10=False, lo=W["plo"][i, :, r], hi=W["phi"][i, :, r]))
# anonymous game numbers of the rows (the ids stay in memory)
P, ids, game = {c: k for k, c in enumerate("ijlostz")}, {}, []
for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    g = ids.setdefault(e["id"], len(ids))
    r = list(e["rows"])
    while r and r[-1] == 0:
        r.pop()
    if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
        continue
    game.append((g, P[e["cur"]], sum(1 << P[c] for c in e["bag_rem"]), [P[c] for c in e["next"][:5]]))
n = len(ids)
del ids
test = set(np.random.default_rng(1).permutation(n)[:max(n // 8, 1)].tolist())
tr = []
for g, cur, rem, nx in game:
    b, ok = rem | (1 << cur), True
    for p in [cur] + nx:
        ok &= bool(b >> p & 1)
        b = after(b, p)
    if ok and g not in test:
        tr.append(g)
tr = np.array(tr)
assert len(tr) == len(np.load(os.path.join(M2, "m6-netstudy", "real.npz"))["train_rows"])
gg = tr[[s["row"] for s in S]]
ren = {g: k for k, g in enumerate(rng.permutation(np.unique(gg)))}
z = dict(rows=np.array([s["rows"] for s in S], np.int16), hold=np.array([s["hold"] for s in S], np.uint8), win=np.array([s["win"] for s in S], np.uint8),
         bag=np.array([s["bag"] for s in S], np.uint8), low=np.array([s["low"] for s in S], np.uint8), src=np.array([s["src"] for s in S], np.uint8),
         row=np.array([s["row"] for s in S], np.int64), cluster=np.array([ren[g] for g in gg], np.int32), in_v10=np.array([s["in_v10"] for s in S]),
         lo=np.array([s["lo"] for s in S], np.float32), hi=np.array([s["hi"] for s in S], np.float32))
z["mid"] = ismid(z["lo"], z["hi"])
bf = []
for s in S:
    g = s["bag"]
    for p in s["win"][:0:-1]:
        g = before(g, int(p))
    bf.append(g)
z["before"] = np.array(bf, np.uint8)
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, "audit.npz"), **z)
r48 = np.zeros(len(S), REC)
r48["rows"], r48["hold"], r48["w"], r48["bag"] = z["rows"], z["hold"], z["win"], z["bag"]
r48.tofile(os.path.join(OUT, "states48.bin"))
R49 = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1"), ("before", "u1")])
r49 = np.zeros(len(S), R49)
r49["rows"], r49["hold"], r49["w"], r49["bag"], r49["before"] = z["rows"], z["hold"], z["win"], z["bag"], z["before"]
r49.tofile(os.path.join(OUT, "states49.bin"))
print("states", len(S), "replay positions", int((z["src"] == 0).sum()), "after-move / leaf positions", int((z["src"] == 1).sum()), "| mid per layer", z["mid"].sum(0).tolist(),
      "| games", len(ren), "| in labels-v10", int(z["in_v10"].sum()), "| lowest column", np.bincount(z["low"], minlength=20).tolist())
