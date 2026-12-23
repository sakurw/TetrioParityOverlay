"""Refiner closer to player B (docs/REFINER_B_20261224.md, rule: results/refiner-b-rule-20261224.json). GPU part: raw material for every variant of the rule; nothing is scored here.

For each position and aim n: the root search of run15 (32 leaves), up to 3 candidate first moves (the move of run15, then other first moves within .20 of the best value in a root search with
128 leaves, as player B), every possible next piece after each candidate (m = 1), and L = 32 lines of new pieces (Sobol net, the same lines for every candidate) carried on by the 64:5
search of run15 to m = 4. "alt": at every m = 1 node the best other move within .20 (among its 32 valued leaves) is carried on with the same lines as well.
Stored per line end: the shown value (installed mix), and how many T-spins are still to make there (-1 = aim finished, value 1; -2 = dead end, value 0).

    m6_refine_b.py gen <data.npz> <set> <out.npz> [--from a --to b]     set: P5 | P2 | P3  (data.npz: <set>_rows, _hold, _bag, _win; bag = set just before win[1] is drawn)
    m6_refine_b.py time <data.npz> <out.npz> [--positions 120]           one position at a time: seconds until m = 1..4 for K = 1, 2, 3 x second move no / yes x 8, 16, 32 lines
    m6_refine_b.py tiny <data.npz>                                       a few positions, checks, nothing kept
Stop: file STOP next to the output (never kill a CUDA process); gen keeps finished chunks and goes on with the same command."""
import os
import sys
import time

import numpy as np
import torch

import m6_refine as E_
from m6_refine_player import bags

KM, LM, MM, CLOSE, GROUPS = 3, 32, 4, .20, 512
a = sys.argv[1:]


def opt(n, d):
    return type(d)(a[a.index(n) + 1]) if n in a else d


class S:
    """Batched searches of the engine: value, move and (on request) the list of first moves."""

    def __init__(self):
        self.E = E_.Engine(E_.NET, E_.SHOWN, groups=GROUPS)

    def part(self, rows, hold, bag, sq, need, firsts):
        try:
            r = self.E.arrays(rows, hold.astype(np.uint8), bag, sq.astype(np.uint8), (1 << (need - 1)).astype(np.uint8), firsts=firsts)
        except E_.Full:
            h = len(rows) // 2
            x, y = (self.part(rows[s], hold[s], bag[s], sq[s], need[s], firsts) for s in (slice(0, h), slice(h, None)))
            f = [np.concatenate([u, v]) for u, v in zip(x[1], [y[1][0] + h, *y[1][1:]])] if firsts else None
            return [np.concatenate([u, v]) for u, v in zip(x[0], y[0])], f
        s, n = np.arange(len(rows)), need - 1
        return [r[k][s, n] for k in range(6)], ([r[7][0], *r[7][2:]] if firsts else None)

    def search(self, rows, hold, bag, sq, need, firsts=False, top=32):
        """[shown value, rows, hold, spin, exists, search value]; list of first moves: node, search value, rows, hold, spin (best first)."""
        self.E.top, out, lists = top, [], []
        for i in range(0, len(rows), GROUPS):
            j = slice(i, i + GROUPS)
            x, f = self.part(rows[j], hold[j], bag[j], sq[j], need[j], firsts)
            out.append(x)
            if firsts:
                lists.append([f[0].astype(np.int64) + i, *f[1:]])
        self.E.top = 32
        return [np.concatenate(z) for z in zip(*out)], ([np.concatenate(z) for z in zip(*lists)] if firsts else None)


def others(first, cr0, ch0, cs0, K, close):
    """From a list of first moves (best first): up to K - 1 moves other than (cr0, ch0, cs0) within `close` of the best value. Returns rows [N, K-1, 20], hold, spin, valid, value, value of the given move."""
    N = len(cr0)
    r, h, s, ok, v = np.zeros((N, K - 1, 20), np.int16), np.zeros((N, K - 1), np.int64), np.zeros((N, K - 1), bool), np.zeros((N, K - 1), bool), np.full((N, K - 1), np.nan)
    own, lead, have = np.full(N, np.nan), np.full(N, -np.inf), np.zeros(N, int)
    if first is None or K < 2:
        return r, h, s, ok, v, own
    np.maximum.at(lead, first[0], first[1])
    for p, val, rr, hh, ss in zip(*first):
        if hh == ch0[p] and ss == cs0[p] and (rr == cr0[p]).all():
            own[p] = val
        elif have[p] < K - 1 and lead[p] - val <= close:
            k = have[p]
            r[p, k], h[p, k], s[p, k], ok[p, k], v[p, k] = rr, hh, ss, True, val
            have[p] += 1
    return r, h, s, ok, v, own


def numbers(N, L, seed):
    """[N, L, MM] numbers that draw the pieces: Sobol net with a shift per position."""
    rng = np.random.default_rng([20261224, seed])
    return ((E_.SOBOL[None, :L, :MM] ^ rng.integers(0, 64, (N, 1, MM))) + rng.random((N, L, MM))) / 64


def draw(tail, u):
    """Piece number u in [0, 1) of the set `tail` (bit mask), and the set after it."""
    have = (tail[..., None] >> np.arange(7) & 1).astype(bool)
    n = have.sum(-1)
    p = np.take_along_axis(np.argsort(~have, -1, kind="stable"), np.minimum((u * n).astype(int), n - 1)[..., None], -1)[..., 0]
    rest = tail & ~(1 << p)
    return p, np.where(rest == 0, 127, rest)


def carry(Sx, st, piece, m, out_p, out_need, where):
    """One step of lines. st: dict of arrays per line state (pid = number of the node the line stands on, rows / hold = move played there, g = set before q5[0], q5, left, live).
    Lines on the same node with the same piece share the search. Writes the value and the T-spins left into out_*[where + (m,)], returns the new state."""
    live = np.nonzero(st["live"])[0]
    if not len(live):
        return st
    key, inv = np.unique(np.stack([st["pid"][live], piece[live]], 1), axis=0, return_inverse=True)
    f = np.zeros(len(key), int)
    f[inv.ravel()] = np.arange(len(live))
    j = live[f]
    sq = np.concatenate([st["q5"][j], piece[j][:, None]], 1)
    x, _ = Sx.search(st["rows"][j], st["hold"][j], st["g"][j], sq, st["left"][j])
    k = inv.ravel()
    p, r, h, spin, ok = x[0][k], x[1][k], x[2][k], x[3][k], x[4][k]
    idx = tuple(w[live] for w in where)
    out_p[idx + (np.full(len(live), m),)] = p
    out_need[idx + (np.full(len(live), m),)] = st["left"][live]
    left2 = st["left"][live] - spin
    done, dead = ok & (left2 <= 0), ~ok
    new = {k_: v.copy() for k_, v in st.items() if isinstance(v, np.ndarray)}
    new["pid"][live] = st["base"] + k                                # node numbers of this step are new
    new["rows"][live], new["hold"][live] = r, h
    new["g"][live] = bags(st["g"][live], st["q5"][live][:, 1:2])[:, 0]       # the next node's current piece is this node's first next piece
    new["q5"][live] = sq[k][:, 1:]
    new["left"][live] = left2
    new["live"][live] = ok & (left2 > 0)
    new["end"][live] = np.where(done, 1, np.where(dead, 2, 0))       # the next depths get 1 / 0
    new["base"] = st["base"] + len(key)
    return new


def generate(Sx, rows, hold, bag, win, n, K=KM, L=LM, second=True, depth=MM, seed=0, clock=None):
    """Raw material for N positions with aim n (see the module text). clock: list that receives time.perf_counter() after m = 0, 1, 2, .. (for one position)."""
    N = len(rows)
    need = np.full(N, n)
    b, _ = Sx.search(rows, hold, bag, win, need)
    first = Sx.search(rows, hold, bag, win, need, True, 128)[1] if K > 1 else None
    r2, h2, s2, ok2, v2, own = others(first, b[1], b[2], b[3], K, CLOSE)
    cr, ch, cs = np.concatenate([b[1][:, None], r2], 1), np.concatenate([b[2][:, None], h2], 1), np.concatenate([b[3][:, None], s2], 1)
    valid = np.concatenate([b[4][:, None], ok2 & b[4][:, None]], 1)
    out = {"p0": b[0], "v0": b[5], "ok0": b[4], "valid": valid, "spin": cs, "v128": np.concatenate([own[:, None], v2], 1)}
    if clock is not None:
        clock.append(time.perf_counter())
    q5, left1 = win[:, 1:], np.where(valid, n - cs, -9)
    tail, after1 = bags(bag, q5)[:, -1], bags(bag, q5[:, :1])[:, 0]
    have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
    # ---- m = 1: every possible piece after every candidate
    P1, N1, A1 = np.full((N, K, 7), np.nan, np.float32), np.full((N, K, 7), -9, np.int8), np.zeros((N, K, 7), bool)
    fin = valid & (left1 <= 0)
    P1[fin[:, :, None] & have[:, None, :]], N1[fin[:, :, None] & have[:, None, :]] = 1, -1
    i, k, c = np.nonzero(have[:, None, :] & (valid & (left1 > 0))[:, :, None])
    at = np.full((N, K, 7), -1)
    at[i, k, c] = np.arange(len(i))
    x1, f1 = Sx.search(cr[i, k], ch[i, k], after1[i], np.concatenate([q5[i], c[:, None]], 1), left1[i, k], firsts=second and depth >= 3) if len(i) else ([np.zeros(0)] * 6, None)
    P1[i, k, c], N1[i, k, c] = x1[0], left1[i, k]
    out |= {"have": have, "P1": P1, "N1": N1}
    if clock is not None:
        clock.append(time.perf_counter())
    if depth < 2 or not len(i):                                    # no candidate that goes on: nothing more to search
        if clock is not None:
            clock += [clock[-1]] * (depth - 1)
        if depth >= 2:
            out |= {"A1": A1, "PL": np.full((2, N, K, L, MM - 1), np.nan, np.float32), "NL": np.full((2, N, K, L, MM - 1), -9, np.int8), "piece1": np.zeros((N, L), np.int8), "fin": fin}
        return out
    # ---- lines
    u = numbers(N, L, seed)
    p1, t2 = draw(np.repeat(tail[:, None], L, 1), u[..., 0])
    PL, NL = np.full((2, N, K, L, MM + 1), np.nan, np.float32), np.full((2, N, K, L, MM + 1), -9, np.int8)       # [main / alt, position, candidate, line, depth]
    ii, kk, ll = np.nonzero(np.broadcast_to((valid & (left1 > 0))[:, :, None], (N, K, L)))
    j = at[ii, kk, p1[ii, ll]]
    spin, ok = x1[3][j].astype(bool), x1[4][j].astype(bool)
    l2 = left1[ii, kk] - spin
    g2 = bags(after1[ii], q5[ii][:, 1:2])[:, 0]
    q6 = np.concatenate([q5[ii][:, 1:], p1[ii, ll][:, None]], 1)
    main = {"pid": j.copy(), "rows": x1[1][j].astype(np.int16), "hold": x1[2][j].astype(np.int64), "g": g2, "q5": q6, "left": l2, "live": ok & (l2 > 0), "end": np.where(ok & (l2 <= 0), 1, np.where(~ok, 2, 0)), "base": len(i)}
    paths = [(0, main)]
    if second and depth >= 3 and f1 is not None:
        ar, ah, as_, aok, av, _ = others(f1, x1[1].astype(np.int16), x1[2].astype(np.int64), x1[3].astype(bool), 2, CLOSE)
        A1[i, k, c] = aok[:, 0]
        l2a = left1[ii, kk] - as_[j, 0]
        okA = aok[j, 0]
        alt = {"pid": j + 10 ** 8, "rows": ar[j, 0], "hold": ah[j, 0], "g": g2.copy(), "q5": q6.copy(), "left": np.where(okA, l2a, -9), "live": okA & (l2a > 0), "end": np.where(okA & (l2a <= 0), 1, np.where(okA, 0, 3)), "base": 2 * 10 ** 8}
        paths.append((1, alt))
    out["A1"] = A1
    tails, pieces = t2, None
    for m in range(2, depth + 1):
        pieces, tails = draw(tails, u[..., m - 1])
        for w, st in paths:
            e = st["end"]
            PL[w, ii[e == 1], kk[e == 1], ll[e == 1], m], NL[w, ii[e == 1], kk[e == 1], ll[e == 1], m] = 1, -1
            PL[w, ii[e == 2], kk[e == 2], ll[e == 2], m], NL[w, ii[e == 2], kk[e == 2], ll[e == 2], m] = 0, -2
        paths = [(w, carry(Sx, st, pieces[ii, ll], m, PL[w], NL[w], (ii, kk, ll))) for w, st in paths]
        if clock is not None:
            clock.append(time.perf_counter())
    out |= {"PL": PL[:, :, :, :, 2:], "NL": NL[:, :, :, :, 2:], "piece1": p1.astype(np.int8), "fin": fin}
    return out


def load(path, name):
    z = np.load(path)
    return z[name + "_rows"].astype(np.int16), z[name + "_hold"].astype(np.int64), z[name + "_bag"].astype(np.int64), z[name + "_win"].astype(np.int64)


def gen():
    name, out = a[2], a[3]
    r, h, g, w = load(a[1], name)
    lo, hi = opt("--from", 0), min(opt("--to", len(r)), len(r))
    Sx, n, stop = S(), int(name[1]), os.path.join(os.path.dirname(os.path.abspath(out)), "STOP")
    step = opt("--chunk", 64)
    for s in range(lo, hi, step):
        part = f"{out}.{s:05d}.npz"
        if os.path.exists(part):
            continue
        if os.path.exists(stop):
            sys.exit("stop file")
        t = time.time()
        e = min(s + step, hi)
        searches = Sx.E.searches
        o = generate(Sx, r[s:e], h[s:e], g[s:e], w[s:e], n, seed=s)
        np.savez_compressed(part + ".tmp.npz", start=s, end=e, **o)
        os.replace(part + ".tmp.npz", part)
        print(name, s, e, round(time.time() - t, 1), "s", Sx.E.searches - searches, "searches", flush=True)
    Z = [np.load(f"{out}.{s:05d}.npz") for s in range(lo, hi, step)]
    np.savez_compressed(out, lo=lo, hi=hi, **{k: np.concatenate([z[k] for z in Z], 1 if k in ("PL", "NL") else 0) for k in Z[0].files if k not in ("start", "end")})
    print("written", out, flush=True)


def timing():
    r, h, g, w = load(a[1], "P5")
    Sx, T = S(), {}
    pick = np.random.default_rng(5).permutation(len(r))[:opt("--positions", 120)]
    out, stop = a[2], os.path.join(os.path.dirname(os.path.abspath(a[2])), "STOP")
    warm = generate(Sx, r[:8], h[:8], g[:8], w[:8], 5)                # compiles and fills the pools
    del warm
    cfgs = [(K, sec, L) for K in (1, 2, 3) for sec in (False, True) for L in (8, 16, 32)]
    res, n_search = np.full((len(cfgs), len(pick), MM + 1), np.nan), np.zeros((len(cfgs), len(pick)))
    for jp, p in enumerate(pick):
        if os.path.exists(stop):
            sys.exit("stop file")
        for jc in np.random.default_rng(int(p)).permutation(len(cfgs)):        # random order per position: drifts of the machine hit all structures alike
            K, sec, L = cfgs[jc]
            Sx.E.cache.clear()
            torch.cuda.synchronize()
            cl, s0 = [time.perf_counter()], Sx.E.searches
            generate(Sx, r[p:p + 1], h[p:p + 1], g[p:p + 1], w[p:p + 1], 5, K=K, L=L, second=sec, seed=int(p), clock=cl)
            torch.cuda.synchronize()
            d = np.diff(np.array(cl))
            res[jc, jp, :len(d)] = np.cumsum(d)
            n_search[jc, jp] = Sx.E.searches - s0
        if jp % 20 == 19:
            np.savez(out, cfgs=np.array([(K, int(sec), L) for K, sec, L in cfgs]), seconds=res, searches=n_search, positions=pick, done=jp + 1)
            print(jp + 1, "positions; median ms until m = 0..4, K 1 / 16 lines:", np.round(1000 * np.nanmedian(res[1, :jp + 1], 0), 1), "K 3 + second / 16:", np.round(1000 * np.nanmedian(res[16, :jp + 1], 0), 1), flush=True)
    np.savez(out, cfgs=np.array([(K, int(sec), L) for K, sec, L in cfgs]), seconds=res, searches=n_search, positions=pick, done=len(pick), gpu=torch.cuda.get_device_name(0))
    print("written", out, flush=True)


def tiny():
    r, h, g, w = load(a[1], "P5")
    Sx = S()
    t = time.time()
    o = generate(Sx, r[:6], h[:6], g[:6], w[:6], 5)
    print("6 positions", round(time.time() - t, 1), "s", {k: v.shape for k, v in o.items()})
    # the base candidate with every line must agree with the engine's own lines() in what both define: m = 1 exact mean
    for p in range(3):
        y = list(Sx.E.lines(r[p], int(h[p]), int(g[p]), w[p], need=(5,), max_m=1, skip=2.0))
        mine = np.nanmean(o["P1"][p, 0][o["have"][p]]) if o["valid"][p, 0] else None
        print("position", p, "root", round(float(o["p0"][p]), 4), round(y[0][1][4], 4), "m = 1", None if mine is None else round(float(mine), 4), round(y[1][1][4], 4))
    cl = [time.perf_counter()]
    generate(Sx, r[:1], h[:1], g[:1], w[:1], 5, K=1, L=16, second=False, clock=cl)
    print("one position, K 1, 16 lines: ms until m = 0..4", np.round(1000 * np.cumsum(np.diff(cl)), 1))
    print("valid candidates", o["valid"].sum(1), "alt at m = 1 nodes", int(o["A1"].sum()), "main values m = 2..4 (candidate 0, mean over lines)", np.round(np.nanmean(o["PL"][0, :, 0], 1), 3).tolist())
    print("ok")


if __name__ == "__main__":
    {"gen": gen, "time": timing, "tiny": tiny}[a[0]]()
