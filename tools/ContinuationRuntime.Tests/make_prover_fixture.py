"""Exact P_1..P_5 of small positions by brute force -> Fixtures/prover-brute.json (tests of ProverTests.cs).

    python make_prover_fixture.py play  <boards.bin> <candidates.bin> <positions> [seed]
    ContinuationRuntime.Bench prover-solve <candidates.bin> <values.tsv> --n 5 --ms 300
    python make_prover_fixture.py brute <candidates.bin> <values.tsv> <out.json> <positions>
    python make_prover_fixture.py merge <out.json> <brute.json ...> --rust <states.bin> <rust.tsv> <values.tsv>
play: random play from the given boards, then often new random pieces (48-byte records of benchmarks/exact_fullboard, hold + 8 = hold already used).
brute: benchmarks/exact_fullboard/brute.py (own move generator, exact fractions, no pruning). The solver's values only choose the
positions: mostly some with a value strictly between 0 and 1. merge: also adds positions with a value strictly between 0 and 1 that are too large for the brute force, with the values of the fixed
Rust solver (by = "rust", P_1 only). Only boards and pieces are stored.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "..", "benchmarks", "exact_fullboard", "brute.py")
ns = {"__file__": PATH, "__name__": "brute"}
argv, sys.argv = sys.argv, ["brute.py", "none"]
exec(compile(open(PATH, encoding="utf-8").read().replace("\nmain()\n", "\n"), "brute.py", "exec"), ns)
sys.setrecursionlimit(10000)
LIMIT = 300_000                             # positions per state; finished layers are kept
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def play(boards, out, count, seed):
    pop = np.fromfile(boards, D)
    rng = np.random.default_rng(seed)
    res = []
    while len(res) < count:
        s = pop[rng.integers(len(pop))]
        rows, hold, w, bag = tuple(int(x) for x in s["rows"]), int(s["hold"]), [int(x) for x in s["w"]], int(s["bag"])
        if rng.random() < 0.1:
            hold = 7
        for _ in range(int(rng.integers(0, 6))):
            acts = [(x, hold) for x in ns["placements"](rows, w[0])]
            if hold < 7 and hold != w[0]:
                acts += [(x, w[0]) for x in ns["placements"](rows, hold)]
            if not acts:
                break
            holes = [sum(bin(a[0][y + 1] & ~a[0][y] & 1023).count("1") for y in range(19)) for a in acts]
            rows, hold = acts[int(rng.choice([i for i, h in enumerate(holes) if h <= min(holes) + 1]))]
            p = int(rng.choice([p for p in range(7) if bag >> p & 1]))
            w, bag = w[1:] + [p], ns["bag_after"](bag, p)
        while rng.random() < 0.7:               # new pieces without a visible T: the value then often depends on when the T comes
            bag = int(rng.integers(1, 128))
            w = []
            for _ in range(6):
                w.append(int(rng.choice([p for p in range(7) if bag >> p & 1])))
                bag = ns["bag_after"](bag, w[-1])
            hold = int(rng.choice([0, 1, 2, 3, 4, 6, 7]))
            if 5 not in w:
                break
        res.append((rows, hold + 8 if hold < 7 and rng.random() < 0.5 else hold, tuple(w), bag))
    np.array(res, D).tofile(out)


def brute(cand, tsv, out, count):
    a = np.fromfile(cand, D)
    val, cost = {}, {}
    for line in open(tsv):
        f = line.rstrip("\n").split("\t")
        if f[1] != "end" and f[8] == "exact":
            val.setdefault(int(f[0]), []).append(float(f[2]))
            cost[int(f[0])] = cost.get(int(f[0]), 0) + int(f[4])
    mid = sorted((i for i, v in val.items() if any(1e-4 < x < 1 - 1e-4 for x in v)), key=cost.get)
    pos = sorted((i for i, v in val.items() if i not in set(mid) and max(v) > 0), key=cost.get)
    dead = [i for i, v in val.items() if max(v) == 0]
    # interleaved: 6 with a value between 0 and 1, 3 with values 0 and 1, 1 dead
    order = []
    while len(order) < 3 * count and (mid or pos):
        for q, k in ((mid, 6), (pos, 3), (dead, 1)):
            order += q[:k]
            del q[:k]
    res, skipped = [], 0
    for i in order:
        s = a[i]
        h = int(s["hold"])
        v, _ = ns["solve"](tuple(int(x) for x in s["rows"]), h + 2 if h > 7 else h, tuple(int(x) for x in s["w"]), int(s["bag"]), 5, LIMIT, {})
        if not v:
            skipped += 1
            continue
        res.append({"rows": s["rows"].tolist(), "hold": h & 7, "used": h > 7, "w": s["w"].tolist(), "bag": int(s["bag"]), "p": [float(x) for x in v], "by": "brute"})
        if len(res) == count:
            break
    with open(out, "w", newline="\n") as f:
        f.write("[\n" + ",\n".join(json.dumps(o, separators=(",", ":")) for o in res) + "\n]\n")
    print(len(res), "positions,", skipped, "too large,", sum(any(0 < x < 1 for x in o["p"]) for o in res), "with a value between 0 and 1")


def exact(tsv):
    r = {}
    for line in open(tsv):
        f = line.rstrip("\n").split("\t")
        if f[1] != "end" and f[8] == "exact":
            r[int(f[0]), int(f[1])] = float(f[2])
    return r


def merge(out, parts, states, rust, mine):
    res = [dict(x, by="brute") for p in parts for x in json.load(open(p))]
    known = {(tuple(x["rows"]), x["hold"], x["used"], tuple(x["w"]), x["bag"]) for x in res}
    a, r, m = np.fromfile(states, D), exact(rust), exact(mine)
    for i, s in enumerate(a):
        p = [round(r[i, 1], 7)] if (i, 1) in r and (i, 1) in m else []     # higher layers of these take seconds
        h = int(s["hold"])
        if p and (tuple(s["rows"].tolist()), h & 7, h > 7, tuple(s["w"].tolist()), int(s["bag"])) not in known:
            res.append({"rows": s["rows"].tolist(), "hold": h & 7, "used": h > 7, "w": s["w"].tolist(), "bag": int(s["bag"]), "p": p, "by": "rust"})
    with open(out, "w", newline="\n") as f:
        f.write("[\n" + ",\n".join(json.dumps(o, separators=(",", ":")) for o in res) + "\n]\n")
    print(len(res), "positions", sum(x["by"] == "rust" for x in res), "by rust", sum(any(0 < v < 1 for v in x["p"]) for x in res), "with a value between 0 and 1")


if argv[1] == "merge":
    k = argv.index("--rust")
    merge(argv[2], argv[3:k], *argv[k + 1:k + 4])
elif argv[1] == "play":
    play(argv[2], argv[3], int(argv[4]), int(argv[5]) if len(argv) > 5 else 5)
else:
    brute(argv[2], argv[3], argv[4], int(argv[5]))
