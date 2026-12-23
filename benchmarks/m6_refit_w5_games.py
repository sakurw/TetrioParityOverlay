"""Games of the refining players for the W5 refit (docs/REFIT_W5_PLAN_20261224.md), also from positions where HOLD is used already. Players: m6_refine_player2.py.
    m6_refit_w5_games.py test                       positions after HOLD: rules of the first move in every search, against the CPU values (parts-play.tsv), time per game; nothing is kept
    m6_refit_w5_games.py run --arm refined|B|C|base --set play|heldplay|cal|held --n 3|4|5 --index <list.npy> --games 8 [--gpu-gb 2.8]
        -> results/m2/refit-w5/games-<arm>-<set>-P<n>-<part>.npz: ix (rows of <set>.npz), won [positions, games]; finished parts are kept
    m6_refit_w5_games.py refined [--sets held,heldplay,heldhold]      refined values of the engine as m6_refiner.py computes them (all P_n in one request, 16 lines, room 48, own first moves,
        no time limit) for the positions of index-<set>-P<n>.npy -> refined-held-P<n>.npz: m1, m2, m4, one value per row of the sets in this order, nan elsewhere. A P_n that the engine
        reads at .95 or more is not refined there: it keeps the engine's own first value
Input <set>.npz: rows, hold (piece, + 8 = HOLD used, 7 = empty), bag (set just before next[0] is drawn), win (current + 5 next). STOP file in results/m2/refit-w5; never kill it."""
import json
import os
import sys
import time

import numpy as np
import torch

import m6_common as C
import m6_refine as E_
import m6_refine_player2 as P2
from m6_common import dev
from m6_refine_player import CAP, bags

D = os.path.join(C.M2, "refit-w5")
P2.D = D                                                            # play() looks for the STOP file there
PART = 4000                                                         # games per part


def load(name):
    z = np.load(os.path.join(D, name + ".npz"))
    S = {k: z[k].astype(np.int16 if k == "rows" else np.int64) for k in ("rows", "hold", "bag", "win")}
    g, h = S["bag"], S["hold"]
    assert ((h >= 0) & (h <= 14)).all() and (S["rows"] < 1023).all() and (S["rows"] >= 0).all()
    for k in range(1, 6):                                           # the NEXT pieces must fit the bag as it is given; it is never rebuilt from the current piece
        assert (g >> S["win"][:, k] & 1).all(), "bag"
        g = g & ~(1 << S["win"][:, k])
        g = np.where(g == 0, 127, g)
    return S


def pieces(S, ep, seed):
    t = lambda x: torch.from_numpy(x.astype(np.int64)).to(dev)  # noqa: E731
    return np.concatenate([S["win"][ep][:, :1], C.make_sequences(t(S["bag"][ep]), t(S["win"][ep][:, 1:]), CAP + 8, seed)[0].cpu().numpy()], 1)


def games(P, S, ix, G, n, arm, seed):
    ep = np.repeat(ix, G)
    P.zero()
    P.log, P.rng = None, np.random.default_rng([8, seed])
    w = P.play(S["rows"][ep], S["hold"][ep], S["bag"][ep], n, pieces(S, ep, seed), P2.ARMS[arm])
    return None if w is None else w.reshape(len(ix), G)


def run():
    o = E_.opt
    arm, name, n, G = o("--arm", ""), o("--set", ""), o("--n", 0), o("--games", 0)
    if arm not in P2.ARMS or n not in (3, 4, 5) or G < 1:
        sys.exit(__doc__)
    S, ix = load(name), np.load(o("--index", ""))
    assert ix.ndim == 1 and len(np.unique(ix)) == len(ix) and ix.min() >= 0 and ix.max() < len(S["bag"])
    P = P2.Player()
    for part, i in enumerate(np.array_split(ix, max(-(-len(ix) * G // PART), 1))):
        f = os.path.join(D, f"games-{arm}-{name}-P{n}-{part:02d}.npz")
        if os.path.exists(f):
            z = np.load(f)
            assert np.array_equal(z["ix"], i) and z["won"].shape == (len(i), G), f"{os.path.basename(f)} belongs to another list or number of games"
            continue
        t = time.time()
        w = games(P, S, i, G, n, arm, 400_000 + 1000 * n + part + 50_000 * (sum(map(ord, name)) % 97))
        if w is None:
            print("stop file", flush=True)
            return
        np.savez(f + ".tmp.npz", ix=i, won=w)
        os.replace(f + ".tmp.npz", f)
        s = time.time() - t
        print(json.dumps({"arm": arm, "set": name, "P": n, "part": part, "positions": len(i), "won": round(float(w.mean()), 4), "ms per game": round(1000 * s / w.size, 1), "moves per game": round(P.moves / w.size, 1), "searches": P.E.searches}), flush=True)
    print("done", flush=True)


def refined():
    names = E_.opt("--sets", "held,heldplay,heldhold").split(",")
    S = [load(n) for n in names]
    size = [len(x["bag"]) for x in S]
    at = np.concatenate([[0], np.cumsum(size)])
    want = {n: np.zeros(at[-1], bool) for n in (3, 4, 5) if all(os.path.exists(os.path.join(D, f"index-{m}-P{n}.npy")) for m in names)}
    assert 4 in want and 5 in want
    for k, m in enumerate(names):
        for n in want:
            want[n][at[k] + np.load(os.path.join(D, f"index-{m}-P{n}.npy"))] = True
    out = {n: {m: np.full(at[-1], np.nan) for m in (1, 2, 4)} for n in want}
    E, todo = E_.Engine(E_.NET, E_.SHOWN), np.nonzero(np.any(list(want.values()), 0))[0]
    t = time.time()
    for c, i in enumerate(todo):
        if os.path.exists(os.path.join(D, "STOP")):
            sys.exit("stop file")
        k = int(np.searchsorted(at, i, side="right")) - 1
        z, j = S[k], i - at[k]
        E.cache.clear()
        for m, p, _, _ in E.lines(z["rows"][j], z["hold"][j], z["bag"][j], z["win"][j], max_m=4, lines=16, room=48):
            for n in want:
                if want[n][i] and m in out[n]:
                    out[n][m][i] = p[n - 1]
        if c % 200 == 199:
            print(c + 1, "of", len(todo), round(time.time() - t), "s", flush=True)
    for n in want:
        assert all((np.isfinite(v) == want[n]).all() for v in out[n].values())
        np.savez(os.path.join(D, f"refined-held-P{n}.npz"), **{f"m{m}": v for m, v in out[n].items()})
    print("done", {n: int(w.sum()) for n, w in want.items()}, flush=True)


def test():
    P, S = P2.Player(), load("play")
    used = np.nonzero(S["hold"] > 7)[0]
    k = np.random.default_rng(1).permutation(used)[:400]
    r, h, b, w, nd = S["rows"][k], S["hold"][k], S["bag"][k], S["win"][k], np.full(len(k), 5)
    in_bag = (b >> w[:, 0] & 1) > 0
    print("after HOLD:", len(k), "positions, current kind still in the bag:", int(in_bag.sum()))
    res = {}
    for free in (False, True):                                      # free: the flag taken away, as a check that the test can fail
        hh = h - 8 if free else h
        bad = {}
        for top in (32, 128):
            a, f = P.search(r, hh, b, w, nd, True, top)
            put = lambda i, hold: hold != h[i] - 8                  # noqa: E731  HOLD changed: only by using it
            bad[f"search, {top} leaves"], bad[f"list of first moves, {top}"] = int((put(np.arange(len(k)), a[2]) & a[4]).sum()), int(put(f[0], f[3].astype(int)).sum())
            if top == 32:
                base, first = a, f
        q = np.nonzero(base[4] & (base[0] > .05) & (base[0] < .95))[0]
        back = np.full(len(k), -1)
        back[q] = np.arange(len(q))
        m = back[first[0]] >= 0
        for arm in ("refined", "B", "C"):
            P.rng, P.log = np.random.default_rng(2), None
            x = P.choose(P2.ARMS[arm], r[q], hh[q], b[q], w[q], nd[q], [z[q] for z in base], [back[first[0][m]], *(z[m] for z in first[1:])])
            bad[f"chosen by {arm}"] = int((x[1] != h[q] - 8).sum())
        res["flag taken away" if free else "as given"] = bad
        print("first moves that use HOLD,", "flag taken away:" if free else "as given:", bad)
    assert not any(res["as given"].values()) and all(v > 0 for v in res["flag taken away"].values())
    seen = P.search(r, h, b, w, nd)[0]
    assert (seen[2][seen[4]] <= 7).all()
    # second move: HOLD is free again
    nxt = np.concatenate([w[:, 1:], np.array([[next(c for c in range(7) if g >> c & 1)] for g in bags(b, w[:, 1:])[:, -1]])], 1)
    ok = seen[4] & ~seen[3]
    y = P.search(seen[1][ok], seen[2][ok], bags(b, w[:, 1:2])[ok, 0], nxt[ok], nd[ok])[0]
    print("HOLD used by the second move:", int((y[2][y[4]] % 8 != seen[2][ok][y[4]] % 8).sum()), "of", int(y[4].sum()))
    f = os.path.join(D, "parts-play.tsv")                           # CPU: search maximum and net value, 24 and 64 wide, for P_1 .. P_5
    if os.path.exists(f):
        c = np.loadtxt(f)
        c = c[np.argsort(c[:, 0])]
        at = np.searchsorted(c[:, 0], k)
        have = (at < len(c)) & (c[np.minimum(at, len(c) - 1), 0] == k)
        v = c[at[have], 1:].reshape(-1, 5, 4)[:, :, 2]
        for n in (4, 5):
            e = np.abs(P.search(r[have], h[have], b[have], w[have], np.full(int(have.sum()), n))[0][5] - v[:, n - 1])
            print(f"P_{n}, 64 wide search value, engine - CPU: positions {len(e)}, median {np.median(e):.4f}, over .05: {100 * (e > .05).mean():.1f}%, largest {e.max():.3f}")
    # the game loop: same games twice, and time per game without the log on undecided positions
    p = P.search(S["rows"][:3000], S["hold"][:3000], S["bag"][:3000], S["win"][:3000], np.full(3000, 5))[0][0]
    ix = np.nonzero((p > .05) & (p < .95))[0]
    ix = np.concatenate([ix[S["hold"][ix] > 7][:30], ix[S["hold"][ix] <= 7][:70]])
    for arm in ("base", "refined", "B", "C"):
        t = time.time()
        a = games(P, S, ix, 8, 5, arm, 77)
        s = time.time() - t
        print(arm, "P_5", round(float(a.mean()), 3), "| after HOLD", round(float(a[S["hold"][ix] > 7].mean()), 3), "| ms per game", round(1000 * s / a.size), "| moves per game", round(P.moves / a.size, 1), "| searches per move", round(P.E.searches / P.moves, 2), flush=True)
    assert (a == games(P, S, ix, 8, 5, "C", 77)).all()
    print("TEST OK")


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(E_.opt("--gpu-gb", 2.8) / 16)
    torch.set_num_threads(1)
    {"test": test, "run": run, "refined": refined}[sys.argv[1]]()
