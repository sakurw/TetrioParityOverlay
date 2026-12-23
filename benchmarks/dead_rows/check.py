"""Brute-force check of the cropping rule: P_n of a board = P_n of the board without its dead rows under a lower ceiling.

    python check.py make <boards.bin> <states.bin> <count> <seed>
    dead_rows rows <states.bin> <rows.tsv>
    python check.py run <states.bin> <rows.tsv> <out.json> <positions> [first] [step]
    python check.py tree <states.bin> <rows.tsv> <out.json> <boards per step> [first] [step]
    python check.py sum <out.json ...>
run: values. tree: the stronger claim that the games are the same: for a fixed piece sequence with many T, the boards that can be
reached step by step (up to the n-th T-spin) are the same after the dead rows are removed. It reaches n = 5, where values are too costly.
Own move generator and plain recursion with fractions (after benchmarks/exact_fullboard/brute.py), with the ceiling as a parameter; it knows
nothing about the rule. control1 / control2 = one and two rows more removed, control_earlier_n = the rows for one T-spin less:
these must disagree sometimes, or the check could not find a wrong rule."""
import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gpu_movegen"))
import tables as TB  # noqa: E402

T, NONE, FULL = 5, 7, 1023
CELLS = [[TB.cells(p, r) for r in range(4)] for p in range(7)]
KICKS = [[[TB.kicks(p, a, b) if a != b else [] for b in range(4)] for a in range(4)] for p in range(7)]
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def placements(rows, p):
    """rows: one mask per row below the ceiling. Children as tuples of the same length."""
    top = len(rows)
    g = list(rows) + [0] * 10

    def free(r, x, y):
        for dx, dy in CELLS[p][r]:
            cx, cy = x + dx, y + dy
            if cx < 0 or cx > 9 or cy < 0 or (cy < top and g[cy] >> cx & 1):
                return False
        return True

    if not free(0, 3, top):
        return ()
    seen, todo, turned = {(0, 3, top)}, [(0, 3, top)], set()
    while todo:
        r, x, y = todo.pop()
        nxt = [s for s in ((r, x - 1, y), (r, x + 1, y), (r, x, y - 1)) if free(*s)]
        if p != 3:
            for d in (1, 2, 3):
                q = (r + d) % 4
                for kx, ky in KICKS[p][r][q]:
                    if free(q, x + kx, y + ky):
                        turned.add((q, x + kx, y + ky))
                        nxt.append((q, x + kx, y + ky))
                        break
        for s in nxt:
            if s not in seen:
                seen.add(s)
                todo.append(s)
    out = set()
    for r, x, y in seen:
        if free(r, x, y - 1):
            continue
        cells = [(x + dx, y + dy) for dx, dy in CELLS[p][r]]
        if max(c[1] for c in cells) >= top:
            continue
        b = g[:top]
        for cx, cy in cells:
            b[cy] |= 1 << cx
        lines = sum(v == FULL for v in b)
        if p != T:
            if lines == 0:
                out.add(tuple(b))
            continue
        if lines == 0 or (r, x, y) not in turned:
            continue
        solid = lambda i, j: not 0 <= i < 10 or j < 0 or (j < top and bool(g[j] >> i & 1))
        corners = sum(solid(x + 1 + i, y + 1 + j) for i in (-1, 1) for j in (-1, 1))
        if corners >= 3 or not (free(r, x - 1, y) or free(r, x + 1, y) or free(r, x, y + 1)):
            b = [v for v in b if v != FULL]
            out.add(tuple(b + [0] * (top - len(b))))
    return tuple(out)


class TooBig(Exception):
    pass


def after(g, p):
    return g & ~(1 << p) or 127


def solve(rows, hold, w, bag, n, limit, moves):
    memo = {}

    def kids(b, p):
        if (b, p) not in moves:
            moves[b, p] = placements(b, p)
        return moves[b, p]

    def value(b, h, w, bag, n):
        if n == 0:
            return Fraction(1)
        k = (b, h, w, bag, n)
        if k in memo:
            return memo[k]
        if len(memo) >= limit:
            raise TooBig
        memo[k] = None
        c = w[0]
        acts = [(x, h - 10 if h >= 10 else h, n - (c == T)) for x in kids(b, c)]
        if h == NONE:
            acts.append((b, c + 10, n))
        elif h < 10 and h != c:
            acts += [(x, c, n - (h == T)) for x in kids(b, h)]
        ps = [p for p in range(7) if bag >> p & 1]
        best = Fraction(0)
        for x, h2, m in acts:
            best = max(best, sum((value(x, h2, w[1:] + (p,), after(bag, p), m) for p in ps), Fraction(0)) / len(ps))
        memo[k] = best
        return best

    return value(rows, hold, w, bag, n)


def make(boards, out, count, seed):
    pop = np.fromfile(boards, D)
    rng = np.random.default_rng(seed)
    res = []
    while len(res) < count:
        kind = rng.integers(4)
        if kind == 0:                             # a real tall board
            rows = [int(x) for x in pop[rng.integers(len(pop))]["rows"]]
        elif kind == 3:                           # T slots on top of each other, so that several T-spins follow quickly
            rows = [FULL & ~(1 << int(rng.integers(10))) for _ in range(int(rng.integers(4, 12)))]
            while len(rows) < 15:
                x = int(rng.integers(1, 9))
                rows += [FULL & ~(1 << x), FULL & ~(7 << x - 1), FULL & ~((3 << x) if rng.random() < .5 else (3 << x - 1))]
                if rng.random() < .3:
                    rows.append(FULL & ~(1 << int(rng.integers(10))))
            rows = rows[:18] + [0] * (20 - len(rows[:18]))
        else:                                     # garbage: one or two holes per row, wells that change column, thin roofs
            rows, x = [], int(rng.integers(10))
            for _ in range(int(rng.integers(12, 19))):
                if rng.random() < .35:
                    x = int(rng.integers(10)) if rng.random() < .5 else min(9, max(0, x + int(rng.choice([-1, 1]))))
                r = FULL & ~(1 << x)
                if kind == 2 and rng.random() < .3:
                    r &= ~(1 << int(rng.integers(10)))
                rows.append(r)
            rows += [0] * (20 - len(rows))
        for _ in range(int(rng.integers(0, 4))):
            p = int(rng.integers(7))
            k = placements(tuple(rows), p)
            if k:
                rows = list(k[int(rng.integers(len(k)))])
        bag = int(rng.integers(1, 128))
        w = []
        for _ in range(6):
            w.append(int(rng.choice([p for p in range(7) if bag >> p & 1])))
            bag = after(bag, w[-1])
        if rng.random() < .5:                     # T pieces close together make several T-spins possible
            for i in rng.choice(6, 2, replace=False):
                w[int(i)] = T
        res.append((rows, int(rng.integers(8)), tuple(w), bag))
    np.array([(tuple(r), h, w, b) for r, h, w, b in res], D).tofile(out)


def run(path, tsv, out, limit, first, step):
    sys.setrecursionlimit(10000)
    a, low = np.fromfile(path, D), np.loadtxt(tsv, dtype=int)
    C = {k: {str(n): 0 for n in range(1, 6)} for k in ("compared", "nonzero", "between", "mismatch", "rows_removed", "control1", "control1_differs", "control2", "control2_differs", "too_big")}
    bad = []
    for i in range(first, len(a), step):
        s = a[i]
        rows, st = tuple(int(x) for x in s["rows"]), (int(s["hold"]), tuple(int(x) for x in s["w"]), int(s["bag"]))
        moves = {}
        for n in range(1, 6):
            c = max(int(low[i, n]) - 1, 0)
            if c == 0:
                break
            k = str(n)
            try:
                v = solve(rows, *st, n, limit, moves)
                u = solve(rows[c:], *st, n, limit, {})
            except TooBig:
                C["too_big"][k] += 1
                break
            C["compared"][k] += 1
            C["nonzero"][k] += v > 0
            C["between"][k] += 0 < v < 1
            C["rows_removed"][k] += c
            if u != v:
                C["mismatch"][k] += 1
                bad.append([i, n, c, str(v), str(u)])
            for e in (1, 2):
                try:
                    x = solve(rows[c + e:], *st, n, limit, {})
                except TooBig:
                    continue
                C[f"control{e}"][k] += 1
                C[f"control{e}_differs"][k] += x != v
        json.dump(dict(counts=C, bad=bad), open(out, "w"))


def tree(path, tsv, out, cap, first, step):
    a, low = np.fromfile(path, D), np.loadtxt(tsv, dtype=int)
    C = {k: {str(n): 0 for n in range(1, 6)} for k in ("compared", "boards", "reached_nth_spin", "mismatch", "rows_removed", "control1", "control1_differs", "control2", "control2_differs", "control_earlier_n", "control_earlier_n_differs")}
    bad = []

    def grow(rows, seq, n, c):
        """Per step the set of (board above row c, T-spins). The same `cap` smallest ones go on in every variant."""
        now, res = {(rows, 0)}, []
        for p in seq:
            nxt = set()
            for b, t in now:
                if t < n:
                    nxt |= {(x, t + (p == T)) for x in placements(b, p)}
                    if p == T:
                        nxt.add((b, t))                    # T held back
            full = {(b[c:], t) for b, t in nxt}
            res.append(full)
            keep = sorted(full, key=lambda v: (-v[1], sum(x.bit_count() for x in v[0]), hash(v)))[:cap]
            keep = set(keep)
            now = {(b, t) for b, t in nxt if (b[c:], t) in keep}
        return res

    for i in range(first, len(a), step):
        rows = tuple(int(x) for x in a[i]["rows"])
        rng = np.random.default_rng(i)
        for n in range(1, 6):
            c = max(int(low[i, n]) - 1, 0)
            if c == 0:
                break
            seq = [T if rng.random() < .65 else int(rng.integers(7)) for _ in range(n + 4)]
            u, v = grow(rows, seq, n, c), grow(rows[c:], seq, n, 0)
            k = str(n)
            C["compared"][k] += 1
            C["boards"][k] += sum(map(len, u))
            C["reached_nth_spin"][k] += any(t == n for q in u for _, t in q)
            C["rows_removed"][k] += c
            if u != v:
                C["mismatch"][k] += 1
                bad.append([i, n, c, seq])
            for e in (1, 2):
                C[f"control{e}"][k] += 1
                C[f"control{e}_differs"][k] += grow(rows, seq, n, c + e) != grow(rows[c + e:], seq, n, 0)
            before = max(int(low[i, n - 1]) - 1, 0) if n > 1 else 0
            if before > c:                                     # the rule for one T-spin less: ignores that a covering row can go
                C["control_earlier_n"][k] += 1
                C["control_earlier_n_differs"][k] += grow(rows, seq, n, before) != grow(rows[before:], seq, n, 0)
        json.dump(dict(counts=C, bad=bad), open(out, "w"))


def total(paths):
    R = [json.load(open(p)) for p in paths]
    C = {k: {n: sum(r["counts"][k][n] for r in R) for n in "12345"} for k in R[0]["counts"]}
    for k, v in C.items():
        print(k.ljust(18), v)
    print("mismatches", sum((r["bad"] for r in R), []))
    return C


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "make":
        make(a[1], a[2], int(a[3]), int(a[4]))
    elif a[0] in ("run", "tree"):
        (run if a[0] == "run" else tree)(a[1], a[2], a[3], int(a[4]), int(a[5]) if len(a) > 5 else 0, int(a[6]) if len(a) > 6 else 1)
    else:
        total(a[1:])
