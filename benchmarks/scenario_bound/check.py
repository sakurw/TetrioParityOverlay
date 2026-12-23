"""Independent check of scenario_bound on small positions: the same trees (same random numbers), but every move by another move generator
(dead_rows/check.py) and plain recursion without any pruning, merging or bounds.
    python check.py <states.bin> <run.tsv> <shape> <seed> <out.json> <positions per tree> <rows> [first] [step]
Compared per tree: the tree value and the clairvoyant mean of its leaves must lie in [lo, hi] of the run (equal where lo = hi)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "dead_rows"))
import check as B  # noqa: E402

M64 = (1 << 64) - 1
LEN = 90
MS = int(os.environ.get("MS", 15))  # only trees that took the run at most this long: the others are too big here


class Rng:
    def __init__(self, s):
        self.s = s & M64

    def draw(self, bag):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ z >> 30) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ z >> 27) * 0x94D049BB133111EB) & M64
        ps = [p for p in range(7) if bag >> p & 1]
        return ps[((z ^ z >> 31) >> 32) * len(ps) >> 32]


def grow(path, bag, shape, rng):
    """(window, children) or (window, sequence)"""
    if not shape:
        s, g = list(path), bag
        while len(s) < LEN:
            p = rng.draw(g)
            s.append(p)
            g = B.after(g, p)
        return tuple(path[-6:]), None, s
    ps = [p for p in range(7) if bag >> p & 1]
    if shape[0] and len(ps) > 1:
        ps = [rng.draw(bag) for _ in range(shape[0])]
    return tuple(path[-6:]), [grow(path + [p], B.after(bag, p), shape[1:], rng) for p in ps], None


def leaves(t):
    return [(t[2], 1.0)] if t[1] is None else [(s, q / len(t[1])) for c in t[1] for s, q in leaves(c)]


class Game:
    def __init__(self, limit):
        self.moves, self.limit, self.count = {}, limit, 0

    def kids(self, b, h, c, n):
        """(board, hold, n) after every legal move with current piece c; h >= 8: hold used"""
        def put(p):
            if (b, p) not in self.moves:
                self.count += 1
                if self.count > self.limit:
                    raise B.TooBig
                self.moves[b, p] = B.placements(b, p)
            return self.moves[b, p]
        out = [(x, h & 7, n - (c == B.T)) for x in put(c)]
        if h == B.NONE:
            out.append((b, c + 8, n))
        elif h < 7 and h != c:
            out += [(x, c, n - (h == B.T)) for x in put(h)]
        return out

    def known(self, b, h, n, seq):
        now = {(b, h, n)}
        for c in seq:
            nxt = set()
            for s in now:
                for k in self.kids(*s[:2], c, s[2]):
                    if k[2] == 0:
                        return 1.0
                    nxt.add(k)
            now = nxt
            if not now:
                return 0.0
            if len(now) > self.limit:
                raise B.TooBig
        raise B.TooBig

    def value(self, t, b, h, n, memo):
        if n == 0:
            return 1.0
        k = (id(t), b, h, n)
        if k not in memo:
            if t[1] is None:
                memo[k] = self.known(b, h, n, t[2][t[3]:])
            else:
                memo[k] = max((sum(self.value(c, *m, memo) for c in t[1]) / len(t[1]) for m in self.kids(b, h, t[0][0], n)), default=0.0)
        return memo[k]


def cut(t, d=0):
    """store at which piece of its sequence the window of a leaf starts"""
    return (t[0], None if t[1] is None else [cut(c, d + 1) for c in t[1]], t[2], d)


def main():
    path, tsv, shape, seed, out, limit, rows = sys.argv[1:8]
    first, step = (int(v) for v in (sys.argv[8:10] or (0, 1)))
    S = np.fromfile(path, B.D)
    shape, seed = [int(v) for v in shape.split(",")] if shape != "-" else [], int(seed)
    r = {"compared": 0, "exactly_equal": 0, "wrong": 0, "too_big": 0, "tree_below_clairvoyant": 0, "between_0_and_1": 0}
    lines = [v for v in open(tsv).read().split("\n") if v and int(v.split("\t")[10]) <= MS]
    for line in lines[first:int(rows) * step + first:step]:
        f = line.split("\t")
        i, n, k = (int(v) for v in f[:3])
        lo, hi, cl, ch = (float(v) for v in f[3:7])
        s = S[i]
        t = cut(grow([int(p) for p in s["w"]], int(s["bag"]), shape, Rng(seed ^ i << 40 ^ n << 36 ^ k << 4)))
        g, b = Game(int(limit)), tuple(int(v) for v in s["rows"])
        try:
            v = g.value(t, b, int(s["hold"]), n, {})
            c = sum(q * g.known(b, int(s["hold"]), n, x) for x, q in leaves(t))
        except B.TooBig:
            r["too_big"] += 1
            continue
        r["compared"] += 1
        r["exactly_equal"] += hi - lo < 1e-9 and ch - cl < 1e-9
        r["tree_below_clairvoyant"] += v < c - 1e-9
        r["between_0_and_1"] += 1e-9 < v < 1 - 1e-9
        if not (lo - 2e-6 <= v <= hi + 2e-6 and cl - 2e-6 <= c <= ch + 2e-6):
            r["wrong"] += 1
            print("WRONG", f, v, c, flush=True)
    json.dump(r, open(out, "w"))
    print(r)


if __name__ == "__main__":
    main()
