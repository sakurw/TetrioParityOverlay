"""Collects the solver output (A.tsv, B.tsv, optional A-play.tsv / B-play.tsv) into truth.npz and the committed fixture.

    python build_truth.py [fixture.json] [fixture size]
lo / hi [S, 5]: proven bounds of P_1..P_5 (equal within 1e-4 = exact). play_* : games of the strong player (statistical
lower bound, not part of lo). population = group A, tall = group B. Position ids are not stored anywhere.
"""
import json
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "m2", "exact-fullboard")
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def read(tag, name):
    a = np.fromfile(os.path.join(OUT, name + ".bin"), D)
    lo, hi, sec, nodes = np.zeros((len(a), 5)), np.ones((len(a), 5)), np.zeros((len(a), 5)), np.zeros((len(a), 5))
    done = np.zeros(len(a), bool)
    files = [f for f in (f"{tag}.tsv", f"{tag}-long.tsv") if os.path.exists(os.path.join(OUT, f))]
    for f in files:                                       # a longer run can only tighten the bounds
        for line in open(os.path.join(OUT, f)):
            x = line.rstrip("\n").split("\t")
            i = int(x[0])
            if x[1] == "end":
                done[i] = True
                continue
            n = int(x[1]) - 1
            lo[i, n], hi[i, n] = max(lo[i, n], float(x[2])), min(hi[i, n], float(x[3]))
            sec[i, n] += float(x[7])
            nodes[i, n] += int(x[4]) + int(x[5])
    old = os.path.join(OUT, "unsound-20261222", f"{tag}.tsv")
    if os.path.exists(old):                               # the room() bug never touched lower bounds: keep the proofs, nothing else
        for line in open(old):
            x = line.split("\t")
            if x[1].strip() != "end":
                lo[int(x[0]), int(x[1]) - 1] = max(lo[int(x[0]), int(x[1]) - 1], float(x[2]))
    # P_1 >= P_2 >= ... : carry bounds over
    lo = np.maximum.accumulate(lo[:, ::-1], 1)[:, ::-1]
    hi = np.maximum(np.minimum.accumulate(hi, 1), lo)
    pl = np.full((len(a), 6), -1)
    p = os.path.join(OUT, f"{tag}-play.tsv")
    if os.path.exists(p):
        for line in open(p):
            x = line.split("\t")
            pl[int(x[0])] = [int(v) for v in x[1:7]]
    r = {k: a[k][done] for k in ("rows", "hold", "w", "bag")}
    r.update(lo=lo[done], hi=hi[done], seconds=sec[done], nodes=nodes[done], play_games=pl[done, 0], play_wins=pl[done, 1:],
             population=np.full(done.sum(), tag == "A"), tall=np.full(done.sum(), tag == "B"))
    return r


parts = [read("A", "A-population"), read("B", "B-tall")]
T = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
T["empty"] = 200 - np.unpackbits(np.ascontiguousarray(T["rows"]).view("u1").reshape(-1, 40), axis=1).sum(1)
np.savez_compressed(os.path.join(OUT, "truth.npz"), **T)
ex = T["hi"] - T["lo"] <= 1e-4
mid = ex & (T["lo"] > 1e-4) & (T["hi"] < 1 - 1e-4)
print("states", len(ex), "exact per layer", ex.sum(0), "strictly between 0 and 1", mid.sum(0), "all five exact", int(ex.all(1).sum()))
if len(sys.argv) > 1:
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = np.random.default_rng(1)
    # first states with a value between 0 and 1, then states with many exact layers spread over the number of empty cells
    first = np.nonzero(mid.any(1))[0]
    rest = np.setdiff1d(np.nonzero(ex[:, 0])[0], first)
    key = np.lexsort((rng.random(len(rest)), -ex[rest].sum(1)))
    rest = rest[key]
    b = T["empty"][rest] // 10
    seen, rank = {}, []
    for v in b:
        seen[v] = seen.get(v, 0) + 1
        rank.append(seen[v])
    rest = rest[np.argsort(rank, kind="stable")]
    pick = np.concatenate([first[:size * 2 // 3], rest])[:size]
    st = [{"rows": T["rows"][i].tolist(), "hold": int(T["hold"][i]), "w": T["w"][i].tolist(), "bag": int(T["bag"][i]),
           "lo": np.round(T["lo"][i], 6).tolist(), "hi": np.round(T["hi"][i], 6).tolist(), "population": bool(T["population"][i]), "tall": bool(T["tall"][i])} for i in pick]
    head = {"format": "rows: 20 bit masks bottom up (bit x = column x); hold 0..6 = I J L O S T Z, 7 = none; w: current + 5 next; bag: set left after w "
                      "(bit = piece, full set after the last one); lo / hi: proven bounds of P_1..P_5 for the best player who always sees 5 next pieces",
            "rules": "docs/EXACT_FULLBOARD_20261222.md"}
    with open(sys.argv[1], "w", newline="\n") as f:
        f.write(json.dumps(head)[:-1] + ', "states": [\n' + ",\n".join(json.dumps(s, separators=(",", ":")) for s in st) + "\n]}\n")
    print("fixture", len(st), "states", os.path.getsize(sys.argv[1]) // 1024, "KB")
