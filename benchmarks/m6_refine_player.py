"""Is a player that chooses between its two best first moves by refined values stronger than run15 (docs/LOOKAHEAD_ANALYSIS_20261223.md, section 4)?

base     run15 at 64:5, aiming at P_n, in the engine of m6_refine.py
refined  the same, but where the shown value is in .05 - .95 and the best other first move is within .10 (search value), both moves are carried on for 2 moves with the same
         8 lines of new pieces (all possible first pieces are searched, the lines continue from them) and the higher mean is played; equal means: the move of the base player
Both play the same games: same positions, same pieces. The lines draw their pieces from the bag with their own random numbers and never see the coming pieces of the game.
The result of a game is counted, not a refined value, so taking the larger of two estimates brings no bias into the result.

    m6_refine_player.py rule                 writes the rule to results/refine-player-20261223.json, before the first game
    m6_refine_player.py run                  1,000 validation positions x 16 games (P_5) and the audit positions x 64 games (P_2, P_3); every part is kept, the same command goes on
    m6_refine_player.py score
    m6_refine_player.py tiny                 a few games and checks, nothing is kept
Stop: file STOP in results/m2/m6/refine-player. Never kill it."""
import json
import os
import sys
import time

import numpy as np
import torch

import m6_common as C
import m6_refine as E_
from m6_common import dev

D, OUT = os.path.join(C.M6, "refine-player"), os.path.join(C.HERE, "results", "refine-player-20261223.json")
LOW, HIGH, CLOSE, LINES, CAP, GROUPS = .05, .95, .10, 8, 300, 512
RULE = {"passes": "P_5 of the refined player minus the base player on 1,000 undecided validation positions x 16 games >= +.01 and more than 2 standard errors (paired, over replay games), "
                  "AND on the truth audit (middle exact values, 64 games each) the mean of (exact - played) over P_2 and P_3 positions together is not larger for the refined player",
        "both players": "play in this run with the same engine, same positions and same pieces; the stored games of run15 are only a check of the base player",
        "refined where": f"shown value {LOW} - {HIGH} and the best other first move within {CLOSE} of the best search value; 2 moves, {LINES} lines",
        "limits": "the validation positions chose the time point of run15; if it passes, the confirmation is on positions that were never used"}


def bags(g, sq):
    """[N, 6] sets after every piece of sq."""
    out = []
    for k in range(sq.shape[1]):
        g = g & ~(1 << sq[:, k].astype(np.int64))
        g = np.where(g == 0, 127, g)
        out.append(g)
    return np.stack(out, 1)


def lowest(r):
    return (((r.astype(int)[:, :, None] >> np.arange(10)) & 1) * np.arange(1, 21)[None, :, None]).max(1).min(1)


class Player:
    def __init__(self, seed=0):
        self.E, self.rng = E_.Engine(E_.NET, E_.SHOWN, groups=GROUPS), np.random.default_rng(seed)
        self.moves = self.close = self.changed = 0
        self.trigger = (LOW, HIGH, CLOSE)

    def search(self, rows, hold, bag, sq, need, second=False):
        """One aim per position; bag = set after the current piece sq[:, 0] came into play. Returns shown value, rows, hold, spin, exists, search value, (rows, hold, spin, search value) of the best other first move."""
        out = []
        for i in range(0, len(rows), GROUPS):
            out += self.part(rows[i:i + GROUPS], hold[i:i + GROUPS], bag[i:i + GROUPS], sq[i:i + GROUPS], need[i:i + GROUPS], second)
        return [np.concatenate(z) for z in zip(*out)]

    def part(self, rows, hold, bag, sq, need, second):
        try:
            r = self.E.arrays(rows, hold.astype(np.uint8), bag, sq.astype(np.uint8), (1 << (need - 1)).astype(np.uint8), second)
        except E_.Full:
            h = len(rows) // 2
            return self.part(rows[:h], hold[:h], bag[:h], sq[:h], need[:h], second) + self.part(rows[h:], hold[h:], bag[h:], sq[h:], need[h:], second)
        s, a = np.arange(len(rows)), need - 1
        one = [r[k][s, a] for k in (0, 1, 2, 3, 4, 5)]
        return [one + [x[s, a] for x in r[7]] if second else one]

    def refined(self, rows, hold, left, g1, q5):
        """Mean value [N, 2] of two moves per position after 2 moves. rows [N, 2, 20], hold [N, 2], left [N, 2] T-spins still needed (0: the move completes the aim), g1 [N] set before q5[0] is drawn, q5 [N, 5]."""
        N = len(rows)
        tail = bags(g1, q5)[:, -1]
        have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
        v1, nxt = np.zeros((N, 2, 7)), {}
        i, m, c = np.nonzero(have[:, None, :] & (left > 0)[:, :, None])                # every possible first piece
        after1 = bags(g1, q5[:, :1])[:, 0]
        x = self.search(rows[i, m], hold[i, m], after1[i], np.concatenate([q5[i], c[:, None]], 1), left[i, m])
        v1[i, m, c] = x[0]
        at = np.full((N, 2, 7), -1)
        at[i, m, c] = np.arange(len(i))
        # the lines: the same pieces for both moves of a position, first and second piece spread evenly
        n1 = have.sum(1)
        order = np.argsort(~have, 1, kind="stable")
        u = ((E_.SOBOL[None, :LINES, :2] ^ self.rng.integers(0, 64, (N, 1, 2))) + self.rng.random((N, LINES, 2))) / 64
        p1 = np.take_along_axis(order, np.minimum((u[..., 0] * n1[:, None]).astype(int), n1[:, None] - 1), 1)
        left_bag = tail[:, None] & ~(1 << p1)
        left_bag = np.where(left_bag == 0, 127, left_bag)
        k = (left_bag[..., None] >> np.arange(7) & 1).astype(bool)
        n2 = k.sum(2)
        p2 = np.take_along_axis(np.argsort(~k, 2, kind="stable"), np.minimum((u[..., 1] * n2).astype(int), n2 - 1)[..., None], 2)[..., 0]
        val = np.zeros((N, 2, LINES))
        val[left <= 0] = 1
        i, m, l = np.nonzero(np.broadcast_to((left > 0)[:, :, None], val.shape))
        j = at[i, m, p1[i, l]]
        ok, spin = x[4][j], x[3][j]
        l2 = left[i, m] - spin
        val[i, m, l] = np.where(ok & (l2 <= 0), 1.0, 0.0)
        go = np.nonzero(ok & (l2 > 0))[0]
        if len(go):
            i, m, l, j, l2 = i[go], m[go], l[go], j[go], l2[go]
            q2 = np.concatenate([q5[i, 1:], p1[i, l][:, None]], 1)
            g2 = bags(after1[i], q5[i, 1:2])[:, 0]
            key, inv = np.unique(np.stack([j, p2[i, l]], 1), axis=0, return_inverse=True)      # lines with the same two pieces share the search
            f = np.zeros(len(key), int)
            f[inv.ravel()] = np.arange(len(j))
            y = self.search(x[1][j[f]], x[2][j[f]], g2[f], np.concatenate([q2[f], p2[i[f], l[f]][:, None]], 1), l2[f])
            val[i, m, l] = y[0][inv.ravel()]
        return val.mean(2)

    def play(self, rows, hold, bag, n, seq, refine):
        """1 where a game reaches n T-spins. seq [N, T] pieces (the first six are those of the position)."""
        N = len(rows)
        rows, hold, g, left = rows.copy(), hold.copy(), bag.copy(), np.full(N, n)
        won, act = np.zeros(N, bool), np.arange(N)
        for t in range(CAP):
            if not len(act):
                break
            if os.path.exists(os.path.join(D, "STOP")):
                return None
            sq = seq[act, t:t + 6].astype(np.int64)
            r = self.search(rows[act], hold[act], g[act], sq, left[act], refine)
            p, nr, nh, spin, ok, v = r[:6]
            self.moves += len(act)
            if refine:
                a, b, c = self.trigger
                k = np.nonzero(ok & (p > a) & (p < b) & (r[9] >= 0) & (v - r[9] <= c))[0]
                self.close += len(k)
                if len(k):
                    a = act[k]
                    two = lambda x, y: np.stack([x[k], y[k]], 1)     # noqa: E731,B023
                    s2 = two(spin, r[8])
                    m = self.refined(two(nr, r[6]), two(nh, r[7]), left[a][:, None] - s2, g[a], sq[k, 1:])
                    b = k[m[:, 1] > m[:, 0] + 1e-9]
                    self.changed += len(b)
                    nr[b], nh[b], spin[b] = r[6][b], r[7][b], r[8][b]
            g[act] = bags(g[act], sq[:, 1:2])[:, 0]
            rows[act], hold[act] = np.where(ok[:, None], nr, rows[act]), np.where(ok, nh, hold[act])
            left[act] -= spin & ok
            won[act[ok & (left[act] <= 0)]] = True
            act = act[ok & (left[act] > 0)]
        return won


def sets():
    X, _ = E_.validation()
    a = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
    b = a["before"].astype(np.int64)
    V = {"rows": np.array([x[0] for x in X], np.int16), "hold": np.array([x[1] for x in X]), "bag": np.array([x[2] for x in X]), "win": np.array([x[3] for x in X])}
    A = {"rows": a["rows"].astype(np.int16), "hold": a["hold"].astype(np.int64), "bag": b, "win": a["win"].astype(np.int64)}      # "before" = the set before next[0]
    assert (bags(A["bag"], A["win"][:, 1:])[:, -1] == a["bag"]).all()
    ok = {n: np.nonzero((a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1])[0] for n in (2, 3)}
    return [("P5", 5, V, np.arange(len(X)), 16)] + [(f"exact P{n}", n, A, ok[n], 64) for n in (2, 3)] + [("P4", 4, V, np.arange(len(X)), 16)]


# players: base, refined (the rule), narrow (reported only: refines less often)
ARMS = {"base": None, "refined": (LOW, HIGH, CLOSE), "narrow": (.3, .7, .05)}


def games(P, S, ix, G, n, refine, part):
    ep = np.repeat(ix, G)
    t = lambda k: torch.from_numpy(S[k][ep].astype(np.int64)).to(dev)  # noqa: E731
    seq = C.make_sequences(t("bag"), t("win")[:, 1:], CAP + 8, 71_000 + 100 * n + part)[0].cpu().numpy()       # the same pieces for both players
    seq = np.concatenate([S["win"][ep][:, :1], seq], 1)             # the current piece is in play already
    P.rng = np.random.default_rng([5, n, part])
    w = P.play(S["rows"][ep], S["hold"][ep], S["bag"][ep], n, seq, refine)
    return None if w is None else w.reshape(len(ix), G)


def run():
    os.makedirs(D, exist_ok=True)
    if "rule" not in json.load(open(OUT)):
        sys.exit("write the rule first")
    P = Player()
    for name, n, S, ix, G in sets():
        for part, i in enumerate(np.array_split(ix, max(len(ix) * G // 4000, 1))):
            f = os.path.join(D, f"{name.replace(' ', '-')}-{part:02d}.npz")
            if os.path.exists(f):
                continue
            w, c = {}, {}
            for arm, trigger in ARMS.items():
                P.moves = P.close = P.changed = P.E.searches = 0
                P.trigger, t = trigger, time.time()
                w[arm] = games(P, S, i, G, n, trigger is not None, part)
                if w[arm] is None:
                    print("stop file", flush=True)
                    return
                c["n_" + arm] = np.array([P.moves, P.close, P.changed, P.E.searches, time.time() - t])
            np.savez(f + ".tmp.npz", ix=i, **w, **c)
            os.replace(f + ".tmp.npz", f)
            print(json.dumps({"set": name, "part": part, "positions": len(i), **{a: round(float(x.mean()), 4) for a, x in w.items()}, "moves, close, changed, searches, s": {a: [round(float(x)) for x in c["n_" + a]] for a in w},
                              "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}), flush=True)
    print("done", flush=True)


def score():
    import m6_closed_loop
    J, a_, rng = json.load(open(OUT)), np.load(os.path.join(C.M2, "truth-audit", "audit.npz")), np.random.default_rng(1)
    old = E_.validation()[1][5].numpy().mean(1)
    group = {"P5": m6_closed_loop.games_of_val(), "exact": a_["cluster"].astype(np.int64)}

    def se(x, g):
        g = np.unique(g, return_inverse=True)[1]
        W = np.stack([np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)[g] for _ in range(2000)])
        return float((W @ x / W.sum(1)).std())

    res, gap, gg = {}, [], []
    old = {5: old, 4: E_.validation()[1][4].numpy().mean(1)}
    for name, n, S, ix, _ in sets():
        fs = sorted(f for f in os.listdir(D) if f.startswith(name.replace(" ", "-")) and f.endswith(".npz") and ".tmp" not in f)
        z = [np.load(os.path.join(D, f)) for f in fs]
        i = np.concatenate([x["ix"] for x in z]) if z else []
        if len(i) != len(ix):
            sys.exit(f"{name}: {len(i)} of {len(ix)} positions")
        x = {a: np.concatenate([q[a] for q in z]).mean(1) for a in ARMS}
        c = {a: np.sum([q["n_" + a] for q in z], 0) for a in ARMS}
        exact = name.startswith("exact")
        g, low = group["exact" if exact else "P5"][i], lowest(S["rows"][i])
        r = res[name] = {"positions": len(i), "played": {a: round(float(v.mean()), 4) for a, v in x.items()}}
        for a in ("refined", "narrow"):
            d = x[a] - x["base"]
            r[f"{a} - base, se"] = [round(float(d.mean()), 4), round(se(d, g), 4)]
            r[f"{a} - base by lowest column"] = {nm: [round(float(d[k].mean()), 4), round(se(d[k], g[k]), 4), int(k.sum())] for nm, k in (("6-9", low < 10), ("10-13", (low >= 10) & (low < 14)), ("14+", low >= 14)) if k.sum() > 9}
            r[f"{a}: moves with a choice, of these changed, searches per move, time per move / base"] = [round(float(v), 3) for v in (c[a][1] / c[a][0], c[a][2] / max(c[a][1], 1), c[a][3] / c[a][0], c[a][4] / c[a][0] / (c["base"][4] / c["base"][0]))]
        d = x["refined"] - x["narrow"]
        r["refined - narrow, se"] = [round(float(d.mean()), 4), round(se(d, g), 4)]
        if exact:
            e = a_["lo"][i, n - 1]
            r["exact - played"] = {a: round(float((e - v).mean()), 4) for a, v in x.items()}
            gap.append({a: x[a] - x["base"] for a in ("refined", "narrow")})
            gg.append(g)
        else:
            r["base player minus the stored games of run15"] = [round(float((x["base"] - old[n][i]).mean()), 4), round(se(x["base"] - old[n][i], g), 4)]
    p, q = res["P5"]["refined - base, se"], np.concatenate(gg)
    e = {a: np.concatenate([y[a] for y in gap]) for a in ("refined", "narrow")}
    res["exact P2 and P3 together: player - base, se"] = {a: [round(float(d.mean()), 4), round(se(d, q), 4)] for a, d in e.items()}
    res["passes"] = bool(p[0] >= .01 and p[0] > 2 * p[1] and e["refined"].mean() >= 0)
    J["result"] = res
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    print(json.dumps(res, indent=1))


def tiny():
    """Checks on a few positions: the second move is another one and not better, equal pieces give equal games, refined values against a direct calculation with the engine."""
    P = Player()
    name, n, S, ix, _ = sets()[0]
    i = ix[:60]
    sq, nd = S["win"][i], np.full(len(i), 5)
    r = P.search(S["rows"][i], S["hold"][i], S["bag"][i], sq, nd, True)
    have = r[9] >= 0
    diff = (r[1] != r[6]).any(1) | (r[2] != r[7])
    print("another first move:", have.sum(), "of", len(i), "| really another:", (diff & have).sum(), "| better than the best:", (r[9][have] > r[5][have] + 1e-6).sum(), "| within .10:", (r[5][have] - r[9][have] <= CLOSE).sum())
    assert diff[have].all() and not (r[9][have] > r[5][have] + 1e-6).any()
    k = np.nonzero(have & (r[0] > LOW) & (r[0] < HIGH))[0][:12]
    two = lambda x, y: np.stack([x[k], y[k]], 1)  # noqa: E731
    left = 5 - two(r[3], r[8]).astype(int)
    g1 = S["bag"][i][k]
    m = np.mean([P.refined(two(r[1], r[6]), two(r[2], r[7]), left, g1, sq[k, 1:]) for _ in range(12)], 0)
    d = []
    for a, b in enumerate(k):                                       # exact m = 2 from the engine for the two moves
        for c in (0, 1):
            h = int(two(r[2], r[7])[a, c])
            after = [None] * 4 + [{"rows": two(r[1], r[6])[a, c].tolist(), "hold": h - 8 if h > 7 else h, "stored": h > 7, "spin": bool(two(r[3], r[8])[a, c])}]
            P.E.cache.clear()
            v = [p[4] for _, p, _ in P.E.refine(S["rows"][i][b], S["hold"][i][b], S["bag"][i][b], sq[b], need=(5,), max_m=2, after=after)][2]
            d.append(m[a, c] - v)
    print("refined value (12 x 8 lines) - exact enumeration: mean", round(float(np.mean(d)), 4), "largest", round(float(np.abs(d).max()), 4))
    assert abs(np.mean(d)) < .02 and np.abs(d).max() < .12
    t = time.time()
    a, b, c = (games(P, S, ix[:20], 4, 5, x, 0) for x in (False, False, True))
    print("same games twice: different results", (a != b).sum(), "| base", a.mean(), "refined", c.mean(), "| moves", P.moves, "close", P.close, "changed", P.changed, "|", round(P.E.searches / (time.time() - t)), "searches/s (upper bound)")
    print("TINY OK")


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(E_.opt("--gpu-gb", 3.0) / 16)
    torch.set_num_threads(1)
    mode = sys.argv[1]
    if mode == "rule":
        if os.path.exists(OUT):
            sys.exit("the rule is written already")
        json.dump({"time of the rule": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE}, open(OUT, "w", newline="\n"), indent=1)
    else:
        {"run": run, "score": score, "tiny": tiny}[mode]()
