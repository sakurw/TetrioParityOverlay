"""Wider choice for the player that picks its move by refined values (docs/STRONGER_PLAYER_PLAN_20261223.md, sections 3 and 4.3). Follow-up of m6_refine_player.py, whose player "refined" is one arm.

base      run15 at 64:5
refined   the best 2 first moves within .10 of the search value, 2 moves on, 8 lines (as in m6_refine_player.py)
B         the best 3 different first moves within .20, 8 lines; the candidates come from a second root search in which the large net values 128 leaves (the move of the base player stays
          candidate 1 and is played unless another one is better)
C         as B, then a race: moves whose mean is within 2 standard errors (paired over the lines) or .02 of the best one get 8 more lines; the choice uses all 16
All arms: refined only where the shown value is in .05 - .95; the candidates of a decision see the same lines; lines never see the coming pieces of the game.

    m6_refine_player2.py count      how many unused undecided positions of old replays there are (test part of real.npz; games never used for training)
    m6_refine_player2.py rule       writes the rule and the positions, before the first game -> results/refine-player2-20261223.json
    m6_refine_player2.py run        new positions x 16 games (P_5), audit positions x 64 (P_2, P_3); parts are kept        m6_refine_player2.py score
    m6_refine_player2.py tiny       checks, nothing is kept
Every refined decision is logged (results/m2/m6/refine-player2/log-*.npz): per candidate the search value with 32 (nan: not among the leaves), 128 leaves and 24 wide, the net value after the move,
mean and spread of the lines, and the choice. STOP file in that folder; never kill it."""
import json
import os
import sys
import time

import numpy as np
import torch

import m6_common as C
import m6_refine as E_
import m6_refine_player as P1
from m6_common import dev
from m6_refine_player import CAP, GROUPS, HIGH, LOW, bags, lowest

D, OUT = os.path.join(C.M6, "refine-player2"), os.path.join(C.HERE, "results", "refine-player2-20261223.json")
START = os.path.join(D, "positions.npz")
# candidates, distance of the search values, leaves of the search that lists them, lines, race
ARMS = {"base": None, "refined": (2, .10, 32, 8, False), "B": (3, .20, 128, 8, False), "C": (3, .20, 128, 8, True)}
KM, GAMES, MOST = 3, 16, 1000
RULE = {"starts only if": "the test of m6_refine_player.py passed",
        "B or C replaces refined if": "P_5 on the new positions x 16 games: B (C) minus refined >= +.005 and more than 2 standard errors (paired, over replay games), AND on the audit positions (exact P_2 and P_3 "
                                     "together, 64 games) the mean of (exact - played) is not larger than that of refined",
        "if both do": "C only if it beats B by more than 2 standard errors, else B (cheaper)",
        "positions": "undecided ones (shown P_5 of the engine .05 - .95, lowest column 6 or more, HOLD free) of the test part of the old replays: no training start of any net here, not among the 1,000 validation positions, "
                     "no board of an acceptance set; at most 8 per game, at least 3 pieces apart; dates before 2026-12-15",
        "two comparisons": "B and C are both tested at 2 standard errors; a pass by less than 2.5 is called weak"}


class Player:
    def __init__(self):
        self.E, self.rng, self.log = E_.Engine(E_.NET, E_.SHOWN, groups=GROUPS), np.random.default_rng(0), None
        self.zero()

    def zero(self):
        self.moves = self.choices = self.changed = self.extra = self.E.searches = 0

    # ---------------------------------------------------------------- searches
    def part(self, rows, hold, bag, sq, need, firsts):
        try:
            r = self.E.arrays(rows, hold.astype(np.uint8), bag, sq.astype(np.uint8), (1 << (need - 1)).astype(np.uint8), firsts=firsts)
        except E_.Full:
            h = len(rows) // 2
            a, b = (self.part(rows[s], hold[s], bag[s], sq[s], need[s], firsts) for s in (slice(0, h), slice(h, None)))
            f = [np.concatenate([x, y]) for x, y in zip(a[1], [b[1][0] + h, *b[1][1:]])] if firsts else None
            return [np.concatenate([x, y]) for x, y in zip(a[0], b[0])], f
        s, a = np.arange(len(rows)), need - 1
        return [r[k][s, a] for k in range(6)], ([r[7][0], *r[7][2:]] if firsts else None)

    def search(self, rows, hold, bag, sq, need, firsts=False, top=32, width=64):
        """shown value, rows, hold, spin, exists, search value; list of first moves: position, search value, rows, hold, spin."""
        self.E.top, self.E.width, out, lists = top, width, [], []
        for i in range(0, len(rows), GROUPS):
            j = slice(i, i + GROUPS)
            a, f = self.part(rows[j], hold[j], bag[j], sq[j], need[j], firsts)
            out.append(a)
            if firsts:
                lists.append([f[0].astype(np.int64) + i, *f[1:]])
        self.E.top, self.E.width = 32, 64
        return [np.concatenate(z) for z in zip(*out)], ([np.concatenate(z) for z in zip(*lists)] if firsts else None)

    # ---------------------------------------------------------------- refined values
    def lines(self, rows, hold, left, valid, bag, q5, u):
        """[N, K, L] values after 2 moves. rows [N, K, 20], hold, left (T-spins still needed, 0 = the move completes the aim), valid [N, K]; bag = set before q5[0]; u [N, L, 2] numbers that draw the pieces."""
        N, K, L = *left.shape, u.shape[1]
        val, live = np.zeros((N, K, L)), valid & (left > 0)
        val[valid & (left <= 0)] = 1
        if not live.any():
            return val
        tail = bags(bag, q5)[:, -1]
        have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
        after1 = bags(bag, q5[:, :1])[:, 0]
        i, m, c = np.nonzero(have[:, None, :] & live[:, :, None])                       # every possible first piece
        x = self.search(rows[i, m], hold[i, m], after1[i], np.concatenate([q5[i], c[:, None]], 1), left[i, m])[0]
        at = np.full((N, K, 7), -1)
        at[i, m, c] = np.arange(len(i))
        n1 = have.sum(1)
        p1 = np.take_along_axis(np.argsort(~have, 1, kind="stable"), np.minimum((u[..., 0] * n1[:, None]).astype(int), n1[:, None] - 1), 1)
        rest = tail[:, None] & ~(1 << p1)
        rest = np.where(rest == 0, 127, rest)
        k = (rest[..., None] >> np.arange(7) & 1).astype(bool)
        n2 = k.sum(2)
        p2 = np.take_along_axis(np.argsort(~k, 2, kind="stable"), np.minimum((u[..., 1] * n2).astype(int), n2 - 1)[..., None], 2)[..., 0]
        i, m, l = np.nonzero(np.broadcast_to(live[:, :, None], val.shape))
        j = at[i, m, p1[i, l]]
        ok, spin = x[4][j], x[3][j]
        l2 = left[i, m] - spin
        val[i, m, l] = np.where(ok & (l2 <= 0), 1.0, 0.0)
        go = np.nonzero(ok & (l2 > 0))[0]
        if len(go):
            i, m, l, j, l2 = i[go], m[go], l[go], j[go], l2[go]
            q2, g2 = np.concatenate([q5[i, 1:], p1[i, l][:, None]], 1), bags(after1[i], q5[i, 1:2])[:, 0]
            key, inv = np.unique(np.stack([j, p2[i, l]], 1), axis=0, return_inverse=True)        # lines with the same two pieces share the search
            f = np.zeros(len(key), int)
            f[inv.ravel()] = np.arange(len(j))
            y = self.search(x[1][j[f]], x[2][j[f]], g2[f], np.concatenate([q2[f], p2[i[f], l[f]][:, None]], 1), l2[f])[0]
            val[i, m, l] = y[0][inv.ravel()]
        return val

    def draw(self, N, first, L):
        """Numbers of lines first .. first + L of a Sobol net with a new shift per position."""
        if first == 0:
            self.shift = self.rng.integers(0, 64, (N, 1, 2))
        return ((E_.SOBOL[None, first:first + L, :2] ^ self.shift) + self.rng.random((N, L, 2))) / 64

    def choose(self, cfg, rows, hold, bag, sq, need, base, first):
        """base: result of the base search for these positions; first: its list of first moves. Returns rows, hold, spin of the chosen moves and what goes to the log."""
        K, close, leaves, L, race = cfg
        N = len(rows)
        cr, ch, cs = (np.zeros((N, KM, *s), t) for s, t in (((20,), np.int16), ((), np.int64), ((), bool)))
        valid, v32, v128, v24 = np.zeros((N, KM), bool), *(np.full((N, KM), np.nan) for _ in range(3))
        cr[:, 0], ch[:, 0], cs[:, 0], valid[:, 0], v32[:, 0] = base[1], base[2], base[3], True, base[5]
        if leaves != 32:
            first = self.search(rows, hold, bag, sq, need, True, leaves)[1]
        lead = np.full(N, -np.inf)
        np.maximum.at(lead, first[0], first[1])
        have = np.ones(N, int)
        for p, v, r, h, s in zip(*first):                            # best first
            same = (r == cr[p, 0]).all() and h == ch[p, 0] and s == cs[p, 0]
            if same:
                if leaves != 32:
                    v128[p, 0] = v
            elif have[p] < K and lead[p] - v <= close:
                k = have[p]
                cr[p, k], ch[p, k], cs[p, k], valid[p, k] = r, h, s, True
                (v32 if leaves == 32 else v128)[p, k] = v
                have[p] += 1
        many = np.nonzero(have > 1)[0]
        pick = np.zeros(N, int)
        if not len(many):
            return base[1], base[2], base[3], many, None
        cr, ch, cs, valid, v32, v128, v24 = (x[many] for x in (cr, ch, cs, valid, v32, v128, v24))
        left = np.where(valid, need[many][:, None] - cs, -1)
        g, q5 = bag[many], sq[many, 1:]
        val = self.lines(cr, ch, left, valid, g, q5, self.draw(len(many), 0, L))
        val[~valid] = np.nan
        mean, count = np.where(valid, np.nan_to_num(val).mean(2), -1.0), np.where(valid, L, 0)
        spread = np.where(valid, np.nan_to_num(val).std(2, ddof=1), np.nan)
        if race:
            top = mean.argmax(1)
            d = np.nan_to_num(np.take_along_axis(val, top[:, None, None], 1) - val)
            on = valid & ((d.mean(2) <= 2 * d.std(2, ddof=1) / L ** .5) | (d.mean(2) <= .02))
            two = np.nonzero(on.sum(1) > 1)[0]
            u = self.draw(len(many), L, L)
            if len(two):
                more = self.lines(cr[two], ch[two], left[two], on[two], g[two], q5[two], u[two])
                both = np.concatenate([np.nan_to_num(val[two]), more], 2)
                mean[two] = np.where(on[two], both.mean(2), -1.0)                                # a move that is out of the race can not win any more
                spread[two] = np.where(on[two], both.std(2, ddof=1), spread[two])
                count[two] = np.where(on[two], 2 * L, count[two])
        better = mean > mean[:, :1] + 1e-9
        c = np.where(better.any(1), mean.argmax(1), 0)
        pick[many] = c
        if self.log is not None:
            n = self.E.searches
            f = self.search(rows[many], hold[many], g, sq[many], need[many], True, 32, 24)[1]        # only for the log
            for p, v, r, h, s in zip(*f):
                for k in range(KM):
                    if valid[p, k] and h == ch[p, k] and s == cs[p, k] and (r == cr[p, k]).all():
                        v24[p, k] = v
            i, k = np.nonzero(valid)
            net = np.full(valid.shape, np.nan)
            for a in range(0, len(i), 4096):
                b = slice(a, a + 4096)
                net[i[b], k[b]] = self.E.child_net(cr[i[b], k[b]], ch[i[b], k[b]], g[i[b]], q5[i[b]], left[i[b], k[b]])
            self.extra += self.E.searches - n
            info = dict(need=need[many], shown=base[0][many], v32=v32, v128=v128, v24=v24, net=net, mean=np.where(count > 0, mean, np.nan), spread=spread, lines=count, spin=cs, valid=valid, choice=c)
        else:
            info = None
        r, h, s = base[1].copy(), base[2].copy(), base[3].copy()
        a = np.arange(len(many))
        r[many], h[many], s[many] = cr[a, c], ch[a, c], cs[a, c]
        self.choices += len(many)
        self.changed += int((c > 0).sum())
        return r, h, s, many, info

    # ---------------------------------------------------------------- games
    def play(self, rows, hold, bag, n, seq, cfg):
        """1 where a game reaches n T-spins; the same games as m6_refine_player.Player.play."""
        N = len(rows)
        rows, hold, g, left = rows.copy(), hold.copy(), bag.copy(), np.full(N, n)
        won, act = np.zeros(N, bool), np.arange(N)
        for t in range(CAP):
            if not len(act):
                break
            if os.path.exists(os.path.join(D, "STOP")):
                return None
            sq = seq[act, t:t + 6].astype(np.int64)
            b, first = self.search(rows[act], hold[act], g[act], sq, left[act], cfg is not None)
            nr, nh, spin, ok = b[1].copy(), b[2].copy(), b[3].copy(), b[4]
            self.moves += len(act)
            if cfg:
                k = np.nonzero(ok & (b[0] > LOW) & (b[0] < HIGH))[0]
                if len(k):
                    back = np.full(len(act), -1)
                    back[k] = np.arange(len(k))
                    f = back[first[0]] >= 0
                    a = act[k]
                    r, h, s, many, info = self.choose(cfg, rows[a], hold[a], g[a], sq[k], left[a], [x[k] for x in b], [back[first[0][f]], *(x[f] for x in first[1:])])
                    nr[k], nh[k], spin[k] = r, h, s
                    if info is not None:
                        self.log.append(dict(game=a[many], move=np.full(len(many), t), **info))
            g[act] = bags(g[act], sq[:, 1:2])[:, 0]
            rows[act], hold[act] = np.where(ok[:, None], nr, rows[act]), np.where(ok, nh, hold[act])
            left[act] -= spin & ok
            won[act[ok & (left[act] <= 0)]] = True
            act = act[ok & (left[act] > 0)]
        return won


# ------------------------------------------------ positions ------------------------------------------------
def pool(P):
    """Unused undecided positions of old replays (see RULE) as arrays, with the replay game number."""
    import m6_metrics2 as Q
    z = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz"))
    r, h, w = z["test_rows"].astype(np.int16), z["test_hold"].astype(np.int64), z["test_win"].astype(np.int64)
    bag, game = bags(z["test_g0"].astype(np.int64), w[:, :1])[:, 0], Q.replay_games()[1]
    assert len(game) == len(r)
    used = {x[0] for x in E_.validation()[0]}
    for f in ("acceptance", "acceptance-final"):
        b = np.fromfile(os.path.join(C.M2, f, "states49.bin"), np.uint8).reshape(-1, 49)
        used |= {tuple(x) for x in np.ascontiguousarray(b[:, :40]).view("<u2").astype(int).tolist()}
    k = np.nonzero(lowest(r) >= 6)[0]
    k = k[[tuple(x) not in used for x in r[k].tolist()]]
    p = P.search(r[k], h[k], bag[k], w[k], np.full(len(k), 5))[0][0]
    u = k[(p > LOW) & (p < HIGH)]
    keep, last, n = [], {}, {}
    for i in u:                                                      # rows of one game follow each other in play order
        g = game[i]
        if n.get(g, 0) < 8 and i - last.get(g, -99) >= 3:
            keep.append(i)
            last[g], n[g] = i, n.get(g, 0) + 1
    print(json.dumps({"test positions with lowest column 6 or more, board not used before": len(k), "undecided": len(u), "their replay games": len(set(game[u])), "at most 8 per game, 3 apart": len(keep), "games": len(set(game[keep]))}))
    keep = np.array(keep)
    return dict(rows=r[keep], hold=h[keep], bag=bag[keep], win=w[keep], game=game[keep], shown=p[np.searchsorted(k, keep)])


def sets():
    z = dict(np.load(START))
    A = P1.sets()
    return [("P5 new", 5, z, np.arange(len(z["game"])), GAMES)] + [(a, n, S, ix, G) for a, n, S, ix, G in A if a.startswith("exact")]


def games(P, S, ix, G, n, cfg, part):
    ep = np.repeat(ix, G)
    t = lambda x: torch.from_numpy(x.astype(np.int64)).to(dev)  # noqa: E731
    seq = C.make_sequences(t(S["bag"][ep]), t(S["win"][ep][:, 1:]), CAP + 8, 91_000 + 100 * n + part)[0].cpu().numpy()
    seq = np.concatenate([S["win"][ep][:, :1], seq], 1)
    P.rng = np.random.default_rng([6, n, part])
    w = P.play(S["rows"][ep], S["hold"][ep].astype(np.int64), S["bag"][ep].astype(np.int64), n, seq, cfg)
    return None if w is None else w.reshape(len(ix), G)


def run():
    J = json.load(open(OUT))
    before = json.load(open(P1.OUT)).get("result", {})
    if not before.get("passes"):
        sys.exit("the first player test has not passed (or is not scored): nothing is played")
    assert J["positions"]["number"] == len(np.load(START)["game"])
    P = Player()
    for name, n, S, ix, G in sets():
        for part, i in enumerate(np.array_split(ix, max(len(ix) * G // 4000, 1))):
            f = os.path.join(D, f"{name.replace(' ', '-')}-{part:02d}.npz")
            if os.path.exists(f):
                continue
            w, c = {}, {}
            for arm, cfg in ARMS.items():
                P.zero()
                P.log, t = [], time.time()
                w[arm] = games(P, S, i, G, n, cfg, part)
                if w[arm] is None:
                    print("stop file", flush=True)
                    return
                c["n_" + arm] = np.array([P.moves, P.choices, P.changed, P.E.searches - P.extra, time.time() - t, P.extra])
                if P.log:
                    np.savez_compressed(os.path.join(D, f"log-{name.replace(' ', '-')}-{part:02d}-{arm}.npz"), first_position=i, games_per_position=G, **{k: np.concatenate([x[k] for x in P.log]) for k in P.log[0]})
            np.savez(f + ".tmp.npz", ix=i, **w, **c)
            os.replace(f + ".tmp.npz", f)
            print(json.dumps({"set": name, "part": part, "positions": len(i), **{a: round(float(x.mean()), 4) for a, x in w.items()}, "moves, choices, changed, searches, s, searches for the log": {a: [round(float(x)) for x in c["n_" + a]] for a in w},
                              "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}), flush=True)
    print("done", flush=True)


def score():
    J, z0, a_ = json.load(open(OUT)), dict(np.load(START)), np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))

    def se(x, g):
        g, rng = np.unique(g, return_inverse=True)[1], np.random.default_rng(1)
        W = np.stack([np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)[g] for _ in range(4000)])
        return float((W @ x / W.sum(1)).std())

    pair = lambda d, g: [round(float(d.mean()), 4), round(se(d, g), 4)]  # noqa: E731
    PAIRS = [("refined", "base"), ("B", "refined"), ("C", "refined"), ("C", "B")]
    res, gap, gg = {}, {p: [] for p in PAIRS}, []
    for name, n, S, ix, _ in sets():
        z = [np.load(os.path.join(D, f)) for f in sorted(os.listdir(D)) if f.startswith(name.replace(" ", "-")) and f.endswith(".npz") and ".tmp" not in f]
        i = np.concatenate([x["ix"] for x in z]) if z else []
        if len(i) != len(ix):
            sys.exit(f"{name}: {len(i)} of {len(ix)} positions")
        x, c = {a: np.concatenate([q[a] for q in z]).mean(1) for a in ARMS}, {a: np.sum([q["n_" + a] for q in z], 0) for a in ARMS}
        exact = name.startswith("exact")
        g, low = (a_["cluster"].astype(np.int64) if exact else z0["game"])[i], lowest(S["rows"][i])
        r = res[name] = {"positions": len(i), "replay games": len(set(g)), "played": {a: round(float(v.mean()), 4) for a, v in x.items()}}
        for a, b in PAIRS:
            d = x[a] - x[b]
            r[f"{a} - {b}, se"] = pair(d, g)
            r[f"{a} - {b} by lowest column"] = {nm: [*pair(d[k], g[k]), int(k.sum())] for nm, k in (("6-9", low < 10), ("10-13", (low >= 10) & (low < 14)), ("14+", low >= 14)) if k.sum() > 9}
            if exact:
                gap[a, b].append(d)
        r["share of moves with a choice, of these changed, searches per move, time / base"] = {a: [round(float(q), 3) for q in (v[1] / v[0], v[2] / max(v[1], 1), v[3] / v[0], v[4] / v[0] / (c["base"][4] / c["base"][0]))] for a, v in c.items()}
        if exact:
            e = a_["lo"][i, n - 1]
            r["exact - played"] = {a: round(float((e - v).mean()), 4) for a, v in x.items()}
            gg.append(g)
    gap = res["exact P2 and P3 together: difference, se"] = {f"{a} - {b}": pair(np.concatenate(v), np.concatenate(gg)) for (a, b), v in gap.items()}
    q = {a: res["P5 new"][f"{a} - refined, se"] for a in ("B", "C")}
    ok = {a: bool(v[0] >= .005 and v[0] > 2 * v[1] and gap[f"{a} - refined"][0] >= 0) for a, v in q.items()}
    d = res["P5 new"]["C - B, se"]
    J["result"] = res | {"passes": ok, "weak (less than 2.5 standard errors)": {a: bool(ok[a] and q[a][0] < 2.5 * q[a][1]) for a in ok}, "player from now on": ("C" if ok["C"] and (not ok["B"] or d[0] > 2 * d[1]) else "B" if ok["B"] else "refined")}
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    print(json.dumps(J["result"], indent=1))


def tiny():
    """The arm "refined" against the player of the first test; candidates against that search; race; log."""
    P, Q = Player(), P1.Player()
    _, n, S, ix, _ = P1.sets()[0]
    i, G = ix[100:112], 4
    ep = np.repeat(i, G)
    t = lambda x: torch.from_numpy(x.astype(np.int64)).to(dev)  # noqa: E731
    seq = np.concatenate([S["win"][ep][:, :1], C.make_sequences(t(S["bag"][ep]), t(S["win"][ep][:, 1:]), CAP + 8, 5)[0].cpu().numpy()], 1)
    out = {}
    for arm, cfg in ARMS.items():
        P.zero()
        P.rng, P.log, s = np.random.default_rng(3), [], time.time()
        out[arm] = P.play(S["rows"][ep], S["hold"][ep], S["bag"][ep], n, seq, cfg)
        print(arm, "won", round(float(out[arm].mean()), 3), "moves", P.moves, "choices", P.choices, "changed", P.changed, "searches", P.E.searches - P.extra, "for the log", P.extra, "s", round(time.time() - s, 1))
        if P.log:
            L = {k: np.concatenate([x[k] for x in P.log]) for k in P.log[0]}
            v, c, m = L["valid"], L["choice"], L["mean"]
            assert (np.nanargmax(np.where(v, m, -1), 1) == c)[c > 0].all() and (np.take_along_axis(m, c[:, None], 1)[:, 0] >= m[:, 0] - 1e-9).all() and np.isfinite(L["net"][v]).all() and ((L["net"][v] >= 0) & (L["net"][v] <= 1)).all()
            print("   log:", len(c), "decisions, 3 candidates", int(v[:, 2].sum()), "| chosen 1 / 2 / 3:", np.bincount(c, minlength=3).tolist(), "| 24 wide value known", round(float(np.isfinite(L["v24"][v]).mean()), 2), "| 16 lines", int((L["lines"] == 16).any(1).sum()))
            if arm == "refined":
                assert (np.nanmax(L["v32"], 1) - L["v32"][:, 1] <= .1 + 1e-6).all() and (L["v32"][:, 0] >= L["v32"][:, 1] - 1e-6).all()
    for r in (False, True):                                          # the player of the first test on the same games
        Q.rng, Q.moves, Q.close, Q.changed = np.random.default_rng(3), 0, 0, 0
        a = Q.play(S["rows"][ep], S["hold"][ep], S["bag"][ep], n, seq, r)
        k = "refined" if r else "base"
        print("first test's player,", k, "won", round(float(a.mean()), 3), "moves", Q.moves, "choices", Q.close, "changed", Q.changed, "| games with another result:", int((a != out[k]).sum()))
        assert (a == out[k]).mean() > .95
    print("TINY OK")


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(E_.opt("--gpu-gb", 2.8) / 16)
    torch.set_num_threads(1)
    os.makedirs(D, exist_ok=True)
    mode = sys.argv[1]
    if mode == "count":
        pool(Player())
    elif mode == "rule":
        if os.path.exists(OUT):
            sys.exit("the rule is written already")
        z = pool(Player())
        n = len(z["game"])
        k = np.sort(np.random.default_rng(2612).permutation(n)[:MOST])
        np.savez(START, **{a: b[k] for a, b in z.items()})
        json.dump({"time of the rule": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE, "arms (candidates, distance, leaves, lines, race)": ARMS, "positions": {"available": n, "number": len(k), "replay games": len(set(z["game"][k].tolist()))}},
                  open(OUT, "w", newline="\n"), indent=1)
    else:
        {"run": run, "score": score, "tiny": tiny}[mode]()
