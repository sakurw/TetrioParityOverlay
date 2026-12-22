"""Positions right after HOLD -> Fixtures/prover-after-hold.json (ProverTests.AfterHold).

    python make_after_hold_fixture.py states <boards.bin> <states.bin> <per group> [seed]
    exact_fullboard solve <states.bin> <rust.tsv> ...                       # fixed Rust solver, P_1..P_3
    python make_after_hold_fixture.py brute <states.bin> <brute.json> [positions per state] [first] [step]
    python make_after_hold_fixture.py build <states.bin> <rust.tsv> <out.json> [brute.json ...]
Groups = kind x number of pieces left in the bag before NEXT 1 (1..7):
  swap   the current piece came out of hold (any kind but T, also one that is still in the bag); the piece drawn last went into hold
  swapT  the same with a T out of hold
  store  the piece drawn before went into the empty hold; the current piece is the next one from the bag
Hold can not be used for the current piece in any of them. Boards are 48-byte records (benchmarks/exact_fullboard); no ids are stored.
"""
import json
import os
import sys

import numpy as np

D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
KINDS = ("swap", "swapT", "store")


def after(g, p):
    g &= ~(1 << p)
    return g or 127


def states(boards, out, per, seed):
    pop = np.fromfile(boards, D)
    rng = np.random.default_rng(seed)
    res, groups = [], []
    for kind in KINDS:
        for size in range(1, 8):
            for _ in range(per):
                left = sorted(int(p) for p in rng.choice(7, size, replace=False))
                g = sum(1 << p for p in left)
                gone = [p for p in range(7) if p not in left] or list(range(7))     # size 7: the bag before has just ended
                last = int(rng.choice(gone))
                if kind == "store":
                    # `last` is the current piece; the one before it is in hold (from the bag before when `last` opened this one)
                    before = [p for p in gone if p != last] or list(range(7))
                    cur, hold = last, int(rng.choice(before))
                else:
                    hold = last
                    cur = 5 if kind == "swapT" else int(rng.choice([p for p in range(7) if p != 5]))
                w, b = [cur], g
                for _ in range(5):
                    p = int(rng.choice([p for p in range(7) if b >> p & 1]))
                    w.append(p)
                    b = after(b, p)
                res.append((pop[rng.integers(len(pop))]["rows"], hold + 8, tuple(w), b))
                groups.append((kind, size))
    np.array(res, D).tofile(out)
    json.dump(groups, open(out + ".groups.json", "w"))
    print(len(res), "states")


def brute(path, out, limit, first, step):
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "..", "..", "benchmarks", "exact_fullboard", "brute.py")
    ns = {"__file__": src, "__name__": "brute"}
    argv, sys.argv = sys.argv, ["brute.py", "none"]
    exec(compile(open(src, encoding="utf-8").read().replace("\nmain()\n", "\n"), "brute.py", "exec"), ns)
    sys.argv = argv
    sys.setrecursionlimit(10000)
    a, res = np.fromfile(path, D), {}
    for i in range(first, len(a), step):
        s = a[i]
        v, _ = ns["solve"](tuple(int(x) for x in s["rows"]), int(s["hold"]) + 2, tuple(int(x) for x in s["w"]), int(s["bag"]), 3, limit, {})
        if v:
            res[i] = [float(x) for x in v]
    json.dump(res, open(out, "w"))
    print(len(res), "of", len(a), "solved")


def build(path, tsv, out, parts):
    a, groups = np.fromfile(path, D), json.load(open(path + ".groups.json"))
    lo, hi = np.zeros((len(a), 3)), np.ones((len(a), 3))
    for line in open(tsv):
        f = line.rstrip("\n").split("\t")
        if f[1] != "end":
            lo[int(f[0]), int(f[1]) - 1], hi[int(f[0]), int(f[1]) - 1] = float(f[2]), float(f[3])
    by = np.zeros(len(a), int)
    for p in parts:
        for i, v in json.load(open(p)).items():
            i = int(i)
            for n, x in enumerate(v):
                assert lo[i, n] - 2e-6 <= x <= hi[i, n] + 2e-6, (i, n, x, lo[i, n], hi[i, n])
                lo[i, n] = hi[i, n] = x
            by[i] = len(v)
    res = [{"kind": groups[i][0], "left": groups[i][1], "rows": s["rows"].tolist(), "hold": int(s["hold"]) - 8, "w": s["w"].tolist(), "bag": int(s["bag"]),
            "lo": np.round(lo[i], 7).tolist(), "hi": np.round(hi[i], 7).tolist(), "brute": int(by[i])} for i, s in enumerate(a)]
    with open(out, "w", newline="\n") as f:
        f.write("[\n" + ",\n".join(json.dumps(o, separators=(",", ":")) for o in res) + "\n]\n")
    print(len(res), "states,", int((by > 0).sum()), "with brute force values")


if sys.argv[1] == "states":
    states(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 1)
elif sys.argv[1] == "brute":
    brute(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 20_000, *(int(x) for x in sys.argv[5:7] or (0, 1)))
else:
    build(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
