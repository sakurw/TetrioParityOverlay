"""Independent check of the solver: plain recursion with exact fractions, no bounds, no pruning, no merging, and its own
cell-by-cell move generator (only gpu_movegen/tables.py is shared).

    python brute.py <states.bin> <max positions> <out.json> [first] [count]      # values by brute force
    python brute.py --compare <out.json> <solver.tsv>                             # against `exact_fullboard solve`
A state stops at the layer that needs more than <max positions> different (state, n); the finished layers are kept.
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gpu_movegen"))
import tables as TB  # noqa: E402

T, NONE, H = 5, 7, 40
CELLS = [[TB.cells(p, r) for r in range(4)] for p in range(7)]
KICKS = [[[TB.kicks(p, a, b) if a != b else [] for b in range(4)] for a in range(4)] for p in range(7)]
FULL = 1023


def placements(rows, p):
    """rows: 20 row masks. Set of child boards (tuples of 20 rows)."""
    g = list(rows) + [0] * (H - 20)

    def free(r, x, y):
        for dx, dy in CELLS[p][r]:
            cx, cy = x + dx, y + dy
            if not (0 <= cx < 10 and 0 <= cy < H) or g[cy] >> cx & 1:
                return False
        return True

    if not free(0, 3, 20):
        return set()
    seen, todo, turned = {(0, 3, 20)}, [(0, 3, 20)], set()
    while todo:
        r, x, y = todo.pop()
        nxt = [(r, x - 1, y), (r, x + 1, y), (r, x, y - 1)]
        nxt = [s for s in nxt if free(*s)]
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
        if max(c[1] for c in cells) >= 20:
            continue
        b = g[:20]
        for cx, cy in cells:
            b[cy] |= 1 << cx
        lines = sum(v == FULL for v in b)
        if p != T:
            if lines == 0:
                out.add(tuple(b))
            continue
        if lines == 0 or (r, x, y) not in turned:
            continue
        cx, cy = x + 1, y + 1

        def solid(i, j):
            return not (0 <= i < 10 and 0 <= j < H) or bool(g[j] >> i & 1)

        corners = sum(solid(cx + i, cy + j) for i in (-1, 1) for j in (-1, 1))
        stuck = not (free(r, x - 1, y) or free(r, x + 1, y) or free(r, x, y + 1))
        if corners >= 3 or stuck:
            b = [v for v in b if v != FULL]
            out.add(tuple(b + [0] * (20 - len(b))))
    return out


class TooBig(Exception):
    pass


def bag_after(g, p):
    g &= ~(1 << p)
    return g or 127


def solve(rows, hold, w, bag, nmax, limit, moves):
    memo = {}

    def kids(b, p):
        k = (b, p)
        if k not in moves:
            moves[k] = tuple(placements(b, p))
        return moves[k]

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
            acts.append((b, c + 10, n))     # stored: the next piece must be placed, no second hold
        elif h < 10 and h != c:
            acts += [(x, c, n - (h == T)) for x in kids(b, h)]
        best = Fraction(0)
        ps = [p for p in range(7) if bag >> p & 1]
        for x, h2, m in acts:
            v = sum((value(x, h2, w[1:] + (p,), bag_after(bag, p), m) for p in ps), Fraction(0)) / len(ps)
            best = max(best, v)
        memo[k] = best
        return best

    r = []
    try:
        for n in range(1, nmax + 1):
            r.append(value(rows, hold, w, bag, n))
    except TooBig:
        pass
    return r, len(memo)


def main():
    if sys.argv[1] == "--compare":
        ref = json.load(open(sys.argv[2]))
        got = {}
        for line in open(sys.argv[3]):
            f = line.rstrip("\n").split("\t")
            if f[1] != "end":
                got[int(f[0]), int(f[1])] = (float(f[2]), float(f[3]), f[8])
        worst, cnt, mid, bad, opened = 0., 0, 0, 0, 0
        for i, v in ref["values"].items():
            for n, x in enumerate(v, 1):
                if (int(i), n) not in got:
                    continue
                lo, hi, st = got[int(i), n]
                cnt += 1
                mid += 0 < x < 1
                bad += not (lo - 2e-6 <= x <= hi + 2e-6)
                if st == "exact":
                    worst = max(worst, abs(lo - x), abs(hi - x))
                else:
                    opened += 1
        print(f"compared {cnt} values ({mid} strictly between 0 and 1): outside the solver's bounds {bad}, max error of exact values {worst:.1e}, open {opened}")
        return
    sys.setrecursionlimit(10000)
    D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
    a = np.fromfile(sys.argv[1], D)
    limit, out = int(sys.argv[2]), sys.argv[3]
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    count = int(sys.argv[5]) if len(sys.argv) > 5 else len(a)
    res, skipped, size = {}, 0, 0
    for i in range(first, min(len(a), first + count)):
        s = a[i]
        v, k = solve(tuple(int(x) for x in s["rows"]), int(s["hold"]), tuple(int(x) for x in s["w"]), int(s["bag"]), 5, limit, {})
        size += k
        if not v:
            skipped += 1
            continue
        res[i] = [float(x) for x in v]
        json.dump({"values": res, "skipped": skipped, "positions": size}, open(out, "w"))
    print("solved", len(res), "skipped", skipped, "positions", size)


main()
