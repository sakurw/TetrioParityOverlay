"""One number for every REAL game of the old replays (docs/DUPLICATE_GAMES_20261224.md). Some games were recorded twice under two ids; a split by id puts one recording on each side.
Every new split and every standard error over games must use `real` from here, never the replay id.

    import replay_real_games as G
    g = G.table()                      ids (hashed as in the data), real [n], round [n]; position in the table = the number that replay_games(), make_real() and make_val() use
    real = g["real"][number]           number: replay number of a position (e.g. m6_metrics2.replay_games(), game of the W5 sets, the 766)
    G.train_test()                     real-game number of every row of real.npz (train, test)
    G.of_positions(rows, hold, win)    real-game number of any position of the old replays (win = current + 5 next; hold > 7: HOLD was pressed), -1 = not found
    G.split(real, share, seed)         bool per position: whole real games on one side
    G.shared(a, b)                     what two sets share: real games, positions of each side in them, rounds
Same game: half or more of the positions of the shorter recording (boards of 8 or more cells, HOLD, current and next pieces) are in the other one. A small number of equal
positions is no proof: the two players of one round get the same pieces and often build the same opening. Same round: the first 20 pieces are equal.
    replay_real_games.py build         -> results/duplicate-games-20261224.npz (no names, no files)"""
import ctypes
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, OUT = os.path.join(HERE, "results", "m2", "boards_full.jsonl"), os.path.join(HERE, "results", "duplicate-games-20261224.npz")
P = {c: i for i, c in enumerate("ijlostz")}


def quiet(threads=2):
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessAffinityMask.argtypes, k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_size_t], [ctypes.c_void_p, ctypes.c_uint32]
        k.SetProcessAffinityMask(k.GetCurrentProcess(), 0xFFFF0000)
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def lines(path=SRC):
    """(id, record, rows without empty top rows, position usable) for every line. path: one file or several."""
    for line in (x for f in ([path] if isinstance(path, str) else path) for x in open(f, encoding="utf-8")):
        e = json.loads(line)
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        yield e["id"], e, r, len(r) <= 20 and all(0 <= v < 1023 for v in r) and len(e["next"]) >= 5


def root(one, x):
    while one[x] != x:
        one[x] = one[one[x]]
        x = one[x]
    return x


def build(path=SRC, least=.5):
    ids, at, seq, size = {}, defaultdict(set), {}, Counter()
    for k, e, r, ok in lines(path):
        n = ids.setdefault(k, len(ids))
        size[n] += 1
        s = seq.setdefault(n, "" if e["i"] else e["cur"] + e["next"])
        if s and len(s) < 40:                                 # the pieces in the order they came: every next queue moves on by 1 or 2
            for d in (0, 1, 2):
                if len(e["next"]) >= 5 and s[-(5 - d):] == e["next"][:5 - d]:
                    seq[n] = s + e["next"][5 - d:5]
                    break
        if ok and sum(bin(v).count("1") for v in r) >= 8:
            at[tuple(r), e["hold"], e["cur"], e["next"][:5]].add(n)
    same = Counter()
    for v in at.values():
        v = sorted(v)
        same.update((v[j], v[i]) for i in range(len(v)) for j in range(i))
    N = len(ids)
    one, rnd = list(range(N)), list(range(N))
    pairs = [(a, b, c) for (a, b), c in sorted(same.items())]
    for a, b, c in pairs:
        if c >= least * min(size[a], size[b]):
            one[root(one, a)] = root(one, b)
    first = {}
    for n, s in seq.items():
        if len(s) >= 20:
            rnd[root(rnd, n)] = root(rnd, first.setdefault(s[:20], n))
    for n in range(N):
        rnd[root(rnd, n)] = root(rnd, root(one, n))
    num = lambda x: np.unique([root(x, n) for n in range(N)], return_inverse=True)[1]      # noqa: E731
    return dict(ids=np.array(list(ids)), real=num(one), round=num(rnd), positions=np.array([size[n] for n in range(N)]), pair=np.array([p[:2] for p in pairs]).reshape(-1, 2), equal_positions=np.array([p[2] for p in pairs]))


def table():
    return dict(np.load(OUT))


def rows_with_numbers():
    """Every usable line: replay number, rows, hold, g0 (set before the current piece), current + 5 next, queue fits the bag."""
    ids, rec = {}, []
    for k, e, r, ok in lines():
        n = ids.setdefault(k, len(ids))
        if ok:
            rec.append([n] + r + [0] * (20 - len(r)) + [7 if e["hold"] is None else P[e["hold"]], sum(1 << P[c] for c in e["bag_rem"]), P[e["cur"]]] + [P[c] for c in e["next"][:5]])
    a = np.array(rec, np.int32)
    g0 = a[:, 22] | 1 << a[:, 23]
    fits, g = np.ones(len(a), bool), g0.copy()
    for t in range(6):
        fits &= (g >> a[:, 23 + t] & 1) == 1
        g &= ~(1 << a[:, 23 + t])
        g[g == 0] = 127
    return dict(number=a[:, 0], rows=a[:, 1:21], hold=a[:, 21], g0=g0, win=a[:, 23:29], fits=fits, ids=len(ids))


def train_test(a=None):
    a = rows_with_numbers() if a is None else a
    test = np.isin(a["number"], np.random.default_rng(1).permutation(a["ids"])[:max(a["ids"] // 8, 1)])      # the split of real.npz, by id
    r = table()["real"][a["number"]]
    return r[~test & a["fits"]], r[test & a["fits"]]


def of_positions(rows, hold, win, a=None):
    """Real-game number per position. After HOLD (hold = 8 + piece) the replay row is the one before HOLD: current piece = hold - 8, and hold or the first next piece = the piece in play."""
    a = rows_with_numbers() if a is None else a
    real, at = table()["real"], {}
    for n, r, h, w in zip(a["number"].tolist(), a["rows"].astype(np.int16), a["hold"].tolist(), a["win"].tolist()):
        at.setdefault((r.tobytes(), h, tuple(w)), n)
        at.setdefault((r.tobytes(), "empty", *w), n)
    out = []
    for r, h, w in zip(np.asarray(rows).astype(np.int16), np.asarray(hold).tolist(), np.asarray(win).tolist()):
        b = r.tobytes()
        n = at.get((b, h, tuple(w))) if h < 8 else at.get((b, w[0], (h - 8, *w[1:])))
        if n is None and h > 7:                              # HOLD was empty: the piece in play was the first next one
            n = next((at[k] for k in ((b, 7, (h - 8, *w[:5])),) if k in at), None)
        out.append(-1 if n is None else int(real[n]))
    return np.array(out)


def split(real, share, seed):
    u = np.unique(real)
    return np.isin(real, np.random.default_rng(seed).permutation(u)[:round(share * len(u))])


def shared(a, b):
    a, b = np.asarray(a), np.asarray(b)
    a_, b_ = a[a >= 0], b[b >= 0]
    c = np.intersect1d(a_, b_)
    t = table()
    of = {}
    for x, y in zip(t["real"], t["round"]):
        of[int(x)] = int(y)
    ra, rb = {of[int(x)] for x in set(a_.tolist())}, {of[int(x)] for x in set(b_.tolist())}
    return {"real games": len(c), "positions of the first": int(np.isin(a, c).sum()), "positions of the second": int(np.isin(b, c).sum()), "rounds": len(ra & rb)}


if __name__ == "__main__":
    quiet()
    if sys.argv[1:] == ["build"]:
        z = build()
        np.savez_compressed(OUT, **z)
        c = Counter(np.bincount(z["real"]).tolist())
        print("ids", len(z["ids"]), "real games", int(z["real"].max() + 1), "recordings per game", dict(c), "rounds", int(z["round"].max() + 1), "ids per round", dict(Counter(np.bincount(z["round"]).tolist())))
        e, p, s = z["equal_positions"], z["pair"], z["positions"]
        part = e / s[p].min(1)
        print("pairs of ids with an equal position", len(e), "| equal part of the shorter one: below .1, .1-.4, .4-.55, above", np.histogram(part, [0, .1, .4, .55, 2])[0].tolist(),
              "| one game:", int((part >= .5).sum()), "| lines in second recordings", int(s[p[part >= .5]].min(1).sum()), "of", int(s.sum()))
