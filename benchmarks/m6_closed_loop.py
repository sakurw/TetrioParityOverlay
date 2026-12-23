"""Does a search that re-chooses its moves after every revealed piece (closed loop), with leaves that still see five next pieces, beat the
fixed-plan beam over the six visible pieces? No training.

Search: placement depth D. Moves 1..D place pieces that are visible already (current + 5 next), so the reachable (board, hold, T-spins left)
nodes do not depend on the reveals: one shared graph per state, `width` nodes per level kept by the small ranking net (it sees the visible
pieces, the others hidden). After each of the moves 1..D-1 one piece enters the queue; every possible one is enumerated from the bag
remainder with its exact probability. Leaf = large net on (board, hold, five visible pieces: the rest of the known ones + the revealed ones).
  V_D(node, r1..r_(D-1)) = net                    U_k(node, r1..rk) = max over the kept children of V_(k+1)(child, r1..rk)
  V_k(node, r1..r_(k-1)) = mean over rk of U_k    shown value = max over first moves of V_1.
A finished aim is 1, a position without a legal move 0. A node whose children were all cut by the width takes no part in the maximum.

============================== RULES FIXED BEFORE SCORING (2026-12-23) ==============================
Reference: games of the vote player, 16 per state and aim (exact/fit-val-vote.pt: 1,000 undecided states, lowest column >= 6), the states and
  games of the J table. MSE = mean squared error minus the binomial noise of the reference. J = mean of the P_4 and P_5 RMSE.
Primary metric: MSE averaged over P_4 and P_5 of the MIXED value sigmoid(a + b logit(search) + c logit(net at the chosen move)); a, b, c by
  5-fold cross-validation over whole replay games, one set for both aims. Standard errors: bootstrap over replay games, paired.
KILL RULE: stop this direction if depth 4 (width 48, run15) cuts that MSE by less than 15% against run15 width 64 AND the depth-4 actor gains
  less than +.01 P_5 against the run15 width-64 actor. Both parts must fail to kill; the point estimates decide, SEs are reported.
Worst 10%: chosen by the baseline's error on 8 games, scored on the other 8, both ways (no selection of noise).
Secondary: no mix; mix fitted on training states as in the J table; depth 2, 3; width 128; run10-final; lowest column 10+ / 6-9.
====================================================================================================
Added AFTER the depth-4 values were seen (09:39, exploratory, no part of the rule): depths 5 and 6, width 48, run15, validation states only.
  Depth 6 places the same six pieces as the beam, so it isolates "re-choose after every reveal" from "look less far". Also a mix of the
  width-64 beam with the closed-loop value (one more coefficient).

Usage: <venv python> m6_closed_loop.py check | values | actor | extra | extra-actor | report"""
import json
import math  # noqa: F401
import os
import sys
import time

import numpy as np
import torch

import m6_common as C
import m6_evals as M
import m6_fast
import m6_fit as F_
from m6_common import NL, dev

X = os.path.join(C.M6, "exact")
D_ = os.path.join(C.M2, "closed-loop")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "closed-loop-20261223.json")
STOP = os.path.join(D_, "STOP")
NETS = {"run15": os.path.join(X, "run15-best-30min.pt"), "run10": os.path.join(C.M6, "run10", "final.pt")}
os.makedirs(D_, exist_ok=True)
torch.set_num_threads(1)


def stop():
    if os.path.exists(STOP):
        print("stop file", flush=True)
        sys.exit(0)


@torch.no_grad()
def closed(net, prox, R, H, G, W, need, depth, width, count=None):
    """R, H, G (bag set before the current piece), W [S, 6], need [S]. Returns index of the first move in C.children(R, H, W[:, 0]), value."""
    S = len(R)
    af, ar = F_.bags(G, W), torch.arange(S, device=dev)
    lev = [dict(rows=R, hold=H, need=need, st=ar)]
    edges = [None]
    first = None
    for k in range(1, depth + 1):
        p = lev[-1]
        if len(p["st"]):
            o, cr, ch, kd, _ = C.children(p["rows"], p["hold"], W[p["st"], k - 1])
        else:                                                      # every line of these states has ended already
            o, cr, ch, kd = p["st"], p["rows"], p["hold"], p["need"]
        m = p["need"][o] - (kd != 0).long()
        P = len(p["st"])
        p["dead"] = torch.bincount(o, minlength=P) == 0
        p["win"] = torch.zeros(P, dtype=torch.bool, device=dev).index_put_((o[m <= 0],), torch.tensor(True, device=dev))
        if k == 1:
            won = torch.full((S,), -1, dtype=torch.long, device=dev)
            z = torch.nonzero(m <= 0).squeeze(1)
            won[o[z]] = z
        z = torch.nonzero((m > 0) & ~p["win"][o]).squeeze(1)      # a node that can finish now is worth 1: no need to look further
        st = p["st"][o[z]]
        key = (cr[z].long() * C._HW[:20]).sum(1) + ch[z] * C._HW[20] + m[z] * C._HW[21]
        key ^= st * 0x9E3779B97F4A7C1
        u, inv = torch.unique(key, return_inverse=True)
        rep = torch.full((len(u),), len(z), dtype=torch.long, device=dev).scatter_reduce_(0, inv, torch.arange(len(z), device=dev), "amin")
        a = z[rep]
        us = st[rep]
        if len(a):
            q = torch.cat([W[:, k:], torch.full((S, k), 7, dtype=torch.long, device=dev)], 1)[:, :5]
            sc = C.child_values(prox, us, cr[a], ch[a], af[:, k - 1], q)[torch.arange(len(a), device=dev), m[a] - 1]
            y = torch.argsort(sc, descending=True, stable=True)
            y = y[torch.argsort(us[y], stable=True)]
            c = torch.bincount(us, minlength=S)
            y = y[torch.arange(len(y), device=dev) - (torch.cumsum(c, 0) - c)[us[y]] < width]
        else:
            y = torch.zeros(0, dtype=torch.long, device=dev)
        new = torch.full((len(u),), -1, dtype=torch.long, device=dev)
        new[y] = torch.arange(len(y), device=dev)
        e = torch.nonzero(new[inv] >= 0).squeeze(1)
        edges.append((o[z[e]], new[inv[e]]))
        if k == 1:
            first = a[y]
        lev.append(dict(rows=cr[a[y]], hold=ch[a[y]], need=m[a[y]], st=us[y]))
        if count is not None:
            count["children"] += len(o); count["nodes"] += len(y); count["small net"] += len(a)
    # reveal sequences of length 0..depth-1, grouped by state
    sq = [dict(st=ar, bag=af[:, 5], p=torch.zeros(S, 0, dtype=torch.long, device=dev), par=None, pr=None)]
    for _ in range(depth - 1):
        s = sq[-1]
        i, r = torch.nonzero((s["bag"][:, None] >> C.AR7) & 1, as_tuple=True)
        sq.append(dict(st=s["st"][i], bag=C.bag_after(s["bag"][i], r), p=torch.cat([s["p"][i], r[:, None]], 1), par=i, pr=1 / C.POP[s["bag"][i]].float()))
    for s in sq:
        s["n"] = torch.bincount(s["st"], minlength=S)
        s["at"] = torch.cumsum(s["n"], 0) - s["n"]

    def pairs(st, L):
        """(node, sequence of length L of its state) pairs: base of every node, node and sequence of every pair."""
        c = sq[L]["n"][st]
        base = torch.cumsum(c, 0) - c
        own = torch.repeat_interleave(torch.arange(len(st), device=dev), c)
        return base, own, sq[L]["at"][st[own]] + torch.arange(len(own), device=dev) - base[own]

    leaf = lev[depth]
    base, own, seq = pairs(leaf["st"], depth - 1)
    s = sq[depth - 1]
    V = torch.empty(len(own), device=dev)
    q = torch.cat([W[s["st"], depth:], s["p"]], 1)
    for i in torch.arange(len(own), device=dev).split(1 << 19) if len(own) else ():
        V[i] = C.child_values(net, seq[i], leaf["rows"][own[i]], leaf["hold"][own[i]], af[s["st"], depth - 1], q)[torch.arange(len(i), device=dev), leaf["need"][own[i]] - 1]
    if count is not None:
        count["leaves"] += len(leaf["st"]); count["large net"] += len(own); count["states"] += S
    for k in range(depth - 1, 0, -1):
        p = lev[k]
        bU, oU, sU = pairs(p["st"], k)
        U = torch.full((len(oU),), -1.0, device=dev)
        pa, c = edges[k + 1]
        n = sq[k]["n"][p["st"][pa]]
        e = torch.repeat_interleave(torch.arange(len(pa), device=dev), n)
        loc = torch.arange(len(e), device=dev) - (torch.cumsum(n, 0) - n)[e]
        U.scatter_reduce_(0, bU[pa[e]] + loc, V[base[c[e]] + loc], "amax")
        U = torch.where(p["win"][oU], 1.0, torch.where(p["dead"][oU], 0.0, U))
        base, own, seq = pairs(p["st"], k - 1)
        par = sq[k]["par"][sU] - sq[k - 1]["at"][p["st"][oU]]      # place of the shorter sequence inside its state
        V = torch.zeros(len(own), device=dev).index_add_(0, base[oU] + par, U * sq[k]["pr"][sU])
    v, st = V, lev[1]["st"]                                         # one value per kept first move
    b = C.argbest(st, v, S)
    val = torch.where(b >= 0, v[b.clamp(min=0)] if len(v) else torch.zeros(S, device=dev), torch.zeros(S, device=dev)).clamp(0, 1)
    ch_ = torch.where(b >= 0, first[b.clamp(min=0)] if len(v) else won, won)
    return torch.where(won >= 0, won, ch_), torch.where(won >= 0, 1.0, val)


def run(net, prox, T, n, spec, count=None):
    """(search value, net value of the chosen move) for aim n. spec: ("beam", w) = fixed plan w:5, ("loop", D, w)."""
    r, h, g, w = T["rows"], T["hold"], T["g0"], T["win"]
    chunk = {"beam": 256 if spec[1] <= 24 else 128}.get(spec[0]) or max({2: 256, 3: 128, 4: 48, 5: 10, 6: 3}[spec[1]] * 48 // max(spec[2], 48), 1)
    V, Q = [], []
    for i in torch.arange(len(r), device=dev).split(chunk):
        nd, af = torch.full((len(i),), n, device=dev), F_.bags(g[i], w[i])
        if spec[0] == "beam":
            b, (cr, ch, kd), v = C.pick_spec(net, r[i], h[i], nd, w[i], af, f"{spec[1]}:5", inner=prox)
        else:
            b, v = closed(net, prox, r[i], h[i], g[i], w[i], nd, spec[1], spec[2], count)
            _, cr, ch, kd, _ = C.children(r[i], h[i], w[i][:, 0])
        j = b.clamp(min=0)
        q = C.child_values(net, torch.arange(len(i), device=dev), cr[j], ch[j], af[:, 0], w[i][:, 1:6])
        V.append(v); Q.append(torch.where(kd[j] != 0, q[:, n - 2] if n > 1 else torch.ones_like(v), q[:, n - 1]) * (b >= 0))
    return torch.cat(V).float(), torch.cat(Q).float()


# ------------------------------------------------ check against a plain recursion ------------------------------------------------
def check():
    torch.cuda.set_per_process_memory_fraction(3 / 16)
    T = torch.load(os.path.join(X, "fit-cal.pt"), map_location=dev)
    pl = M.Player(NETS["run15"], F_.SPEC)

    def backup(rows, hold, g, q, need, depth):
        """W-form value with `depth` more placements after a reveal; plain recursion over C.children. depth 0 = net."""
        n = len(rows)
        if depth == 0:
            return C.child_values(pl.net, torch.arange(n, device=dev), rows, hold, g, q)[torch.arange(n, device=dev), need - 1]
        t = C.tail(g, q)
        s, p = torch.nonzero((t[:, None] >> C.AR7) & 1, as_tuple=True)
        o, cr, ch, kd, _ = C.children(rows[s], hold[s], q[s, 0])
        m = need[s][o] - (kd != 0).long()
        x = torch.ones(len(o), device=dev)
        z = torch.nonzero(m > 0).squeeze(1)
        so = s[o[z]]
        for i in z.new_tensor(range(len(z))).split(200_000):
            x[z[i]] = backup(cr[z[i]], ch[z[i]], C.bag_after(g[so[i]], q[so[i], 0]), torch.cat([q[so[i], 1:], p[o[z[i]], None]], 1), m[z[i]], depth - 1)
        u = torch.zeros(len(s), device=dev).scatter_reduce_(0, o, x, "amax")
        return torch.zeros(n, device=dev).index_add_(0, s, u) / C.POP[t].float()

    for depth, S in ((2, 40), (3, 3)):
        i = torch.arange(S, device=dev) + 7
        r, h, g, w = (T[k][i] for k in ("rows", "hold", "g0", "win"))
        for n in (2, 5):
            nd = torch.full((S,), n, device=dev)
            b, v = closed(pl.net, pl.prox, r, h, g, w, nd, depth, 10 ** 6)
            o, cr, ch, kd, _ = C.children(r, h, w[:, 0])
            m = nd[o] - (kd != 0).long()
            x = torch.ones(len(o), device=dev)
            z = torch.nonzero(m > 0).squeeze(1)
            x[z] = backup(cr[z], ch[z], C.bag_after(g, w[:, 0])[o[z]], w[o[z], 1:], m[z], depth - 1)
            ref = torch.zeros(S, device=dev).scatter_reduce_(0, o, x, "amax")
            print(f"depth {depth} aim {n}: {S} states, max |closed - recursion| {(v - ref).abs().max().item():.2e}, value of the chosen move {(x[b] - ref).abs().max().item():.2e}, mean {ref.mean().item():.3f}", flush=True)


# ------------------------------------------------ values ------------------------------------------------
VARIANTS = [("run15", ("beam", 24)), ("run15", ("beam", 64)), ("run15", ("loop", 2, 48)), ("run15", ("loop", 3, 48)), ("run15", ("loop", 4, 48)), ("run15", ("loop", 3, 128)), ("run15", ("loop", 4, 128)),
            ("run10", ("beam", 24)), ("run10", ("beam", 64)), ("run10", ("loop", 3, 48)), ("run10", ("loop", 4, 48))]


EXTRA = [("run15", ("loop", 5, 48)), ("run15", ("loop", 6, 48))]


def name(v):
    return v[0] + " " + (f"beam {v[1][1]}:5" if v[1][0] == "beam" else f"closed D{v[1][1]} w{v[1][2]}")


def values(extra=False):
    torch.cuda.set_per_process_memory_fraction(4 / 16)
    f = os.path.join(D_, "values.pt")
    A = torch.load(f) if os.path.exists(f) else {}
    T = {"val": torch.load(os.path.join(X, "fit-val-vote.pt"), map_location=dev)}
    K = torch.load(os.path.join(X, "fit-cal-vote.pt"), map_location=dev)
    s = torch.randperm(len(K["rows"]), generator=torch.Generator().manual_seed(23))[:4000].to(dev)
    T["cal"] = {k: K[k][s] for k in ("rows", "hold", "g0", "win", "label")}
    A["cal label"] = T["cal"]["label"].cpu()
    pl = None
    for v in EXTRA if extra else VARIANTS:
        for part, aims in (("val", (5, 4)), ("cal", () if extra else (5,))):
            for n in aims:
                if (name(v), part, n) in A:
                    continue
                stop()
                if pl is None or pl[0] != v[0]:
                    pl = (v[0], M.Player(NETS[v[0]], F_.SPEC))
                c, t, e = dict.fromkeys(("children", "nodes", "small net", "leaves", "large net", "states"), 0), time.time(), C.EVALS
                x = run(pl[1].net, pl[1].prox, T[part], n, v[1], c)
                S = len(x[0])
                A[name(v), part, n] = [y.cpu() for y in x]
                A[name(v), part, n, "cost"] = {**{k: round(q / S, 1) for k, q in c.items() if k != "states"}, "net evaluations of both nets": round((C.EVALS - e) / S), "ms per state on the shared GPU": round(1000 * (time.time() - t) / S, 1)}
                torch.save(A, f)
                print(name(v), part, n, "mean", round(x[0].mean().item(), 4), A[name(v), part, n, "cost"], flush=True)


# ------------------------------------------------ played strength ------------------------------------------------
def pick_loop(pl, depth, width):
    def pick(r, h, need, sq, af):
        n = len(r)
        o, cr, ch, kd, _ = C.children(r, h, sq[:, 0])
        cnt = torch.bincount(o, minlength=n)
        first = torch.cumsum(cnt, 0) - cnt
        b, v = torch.full((n,), -1, dtype=torch.long, device=dev), torch.zeros(n, device=dev)
        for i in torch.arange(n, device=dev).split(2000):
            j, _, x = C.pick_beam(pl.net, r[i], h[i], need[i], sq[i], af[i], 3, 8, inner=pl.prox)
            c = cnt[i]
            b[i], v[i] = torch.where(j >= 0, j - (torch.cumsum(c, 0) - c) + first[i], -1), x
        for i in torch.nonzero(v < .99).squeeze(1).split({3: 128, 4: 48, 5: 10, 6: 3}[depth]):
            # bag set before the current piece from the set after it (only its use before the first move matters)
            g = torch.where(af[i, 0] == 127, 0, af[i, 0]) | (1 << sq[i, 0])
            j, x = closed(pl.net, pl.prox, r[i], h[i], g, sq[i], need[i], depth, width)
            c = cnt[i]
            b[i], v[i] = torch.where(j >= 0, j - (torch.cumsum(c, 0) - c) + first[i], -1), x
        return b, (cr, ch, kd), v
    return pick


@torch.no_grad()
def play_luck(pick, pl, R, H, G, W, need, seed, K, cap=200):
    """Games with the piece luck subtracted (control sum of m6_fit.py: result - sum of (U - M)); every player gets the same pieces."""
    ep = torch.arange(len(R), device=dev).repeat_interleave(K)
    seq, aft = C.make_sequences(G[ep], W[ep], cap + 8, seed)
    r, h, g, nd = R[ep].clone(), H[ep].clone(), G[ep].clone(), torch.full((len(ep),), need, device=dev)
    res, luck, act = torch.zeros(len(ep), device=dev), torch.zeros(len(ep), device=dev), torch.arange(len(ep), device=dev)
    f, p, u8 = m6_fast.Frozen(C, pl.net), m6_fast.Frozen(C, pl.prox), torch.uint8
    M_ = None
    for t in range(cap):
        if not len(act):
            break
        stop()
        sq, af = seq[act][:, t:t + 6].long(), aft[act][:, t:t + 6].long()
        ar = torch.arange(len(act), device=dev)
        # U: best next move by the net for the six known pieces (same filter as deep_values)
        st, cnt, o, cr, ch, kd, ln = m6_fast.children(r[act].contiguous(), h[act].to(u8), sq[:, 0].to(u8))
        U = torch.zeros(len(act), device=dev)
        if len(o):
            q2 = sq[:, 1:].to(u8).contiguous()
            qf, mf = m6_fast.queue_step(af[:, 0].to(u8), q2)[2], C.move_feats(cr, ch, q2.index_select(0, o), 1)
            kp = m6_fast.prefilter(p(cr, ch, af[:, 0].to(u8), qf, o, mf, kd, ln), st, cnt, 3)[0]
            U = C.rowmax(o.index_select(0, kp).long(), f(cr, ch, af[:, 0].to(u8), qf, o, mf, kd, ln, kp), len(act))[ar, nd[act] - 1]
        if t:                                                      # the piece revealed after the last move is known now
            luck[act] += U - M_[act]
        nb, nr, nh, nk = [], [], [], []
        for i in ar.split(1024):
            b, c, _ = pick(r[act[i]], h[act[i]], nd[act[i]], sq[i], af[i])
            j = b.clamp(min=0)
            nb.append(b >= 0); nr.append(c[0][j]); nh.append(c[1][j]); nk.append(torch.where(b >= 0, c[2][j], 0))
        ok, kd = torch.cat(nb), torch.cat(nk)
        r[act], h[act] = torch.where(ok[:, None], torch.cat(nr), r[act]), torch.where(ok, torch.cat(nh), h[act])
        nd[act] -= (kd != 0).long()
        won = ok & (nd[act] <= 0)
        res[act[won]] = 1
        act = act[ok & ~won]
        if len(act):
            k = ok & ~won
            M_ = torch.zeros(len(ep), device=dev)
            M_[act] = m6_fast.deep_values(f, p, r[act].contiguous(), h[act].to(u8), af[k, 0].to(u8), sq[k, 1:].to(u8).contiguous(), 3, 1, NL)[torch.arange(len(act), device=dev), nd[act] - 1]
    return res.view(-1, K).cpu(), (res - luck).view(-1, K).cpu()


def actor(extra=False):
    torch.cuda.set_per_process_memory_fraction(4 / 16)
    f = os.path.join(D_, "actor.pt")
    A = torch.load(f) if os.path.exists(f) else {}
    T = torch.load(os.path.join(X, "fit-val-vote.pt"), map_location=dev)
    s = torch.randperm(len(T["rows"]), generator=torch.Generator().manual_seed(4))[:300]
    A["states"] = s
    a = [T[k][s.to(dev)] for k in ("rows", "hold", "g0", "win")]
    pl = M.Player(NETS["run15"], F_.SPEC)
    beam = lambda w: lambda r, h, n, q, af: C.pick_spec(pl.net, r, h, n, q, af, f"8:3+{w}:5", inner=pl.prox)  # noqa: E731
    P = {"beam 64:5": beam(64), "closed D3 w48": pick_loop(pl, 3, 48), "closed D4 w48": pick_loop(pl, 4, 48), "beam 24:5": beam(24)}
    if extra:                                                      # exploratory, added with depth 6: one round, same pieces as round 0
        P = {"closed D6 w48": pick_loop(pl, 6, 48)}
    for rnd in range(1 if extra else 4):                           # rounds of 4 games per state, so partial results are usable
        for k, pick in P.items():
            if (k, rnd) in A:
                continue
            t = time.time()
            A[k, rnd] = play_luck(pick, pl, *a, 5, 9100 + rnd, 4)
            torch.save(A, f)
            print("round", rnd, k, "won", round(A[k, rnd][0].mean().item(), 4), "luck subtracted", round(A[k, rnd][1].mean().item(), 4), round(time.time() - t), "s", flush=True)


# ------------------------------------------------ report ------------------------------------------------
def games_of_val():
    """Replay game number of every validation state (rebuilt in memory; numbers are not stored)."""
    P, ids, g, ok_rows = {c: i for i, c in enumerate("ijlostz")}, {}, [], []
    for line in open(os.path.join(C.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n = ids.setdefault(e["id"], len(ids))
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
            continue
        b, ok = sum(1 << P[c] for c in e["bag_rem"]) | (1 << P[e["cur"]]), True
        for c in [e["cur"], *e["next"][:5]]:
            ok &= bool(b >> P[c] & 1)
            b = (b & ~(1 << P[c])) or 127
        g.append(n); ok_rows.append(ok)
    N = len(ids)
    g, ok = np.array(g), np.array(ok_rows)
    test = np.isin(g, np.random.default_rng(1).permutation(N)[:max(N // 8, 1)])
    z = np.load(os.path.join(X, "fit-split.npz"))
    train = g[~test & ok]
    assert len(train) == len(np.load(os.path.join(C.M2, "m6-netstudy", "real.npz"))["train_rows"])
    return np.unique(train[z["val_rows"]], return_inverse=True)[1]


def report():
    A = torch.load(os.path.join(D_, "values.pt"))
    T = torch.load(os.path.join(X, "fit-val-vote.pt"), map_location="cpu")
    Y, low = {n: T["wins"][n].double() for n in (4, 5)}, M.lowest_column(T["rows"].to(dev)).cpu()
    game = torch.from_numpy(games_of_val())
    S, NG = len(low), int(game.max()) + 1
    fold = torch.from_numpy(np.random.default_rng(3).permutation(NG) % 5)[game]
    gen = torch.Generator().manual_seed(11)
    BG = torch.stack([torch.bincount(torch.randint(NG, (NG,), generator=gen), minlength=NG)[game].double() for _ in range(2000)])      # weight of every state per bootstrap sample
    lg = lambda x: torch.logit(x.double().clamp(1e-3, 1 - 1e-3))  # noqa: E731
    design = lambda v: torch.stack([torch.ones(len(v[0])).double(), lg(v[0]), lg(v[1])], 1)  # noqa: E731

    def fit(Q, y):
        pr = torch.tensor([0., .5, .5]).double()
        co, I = pr.clone(), 3 * torch.eye(3).double()
        for _ in range(40):
            p = torch.sigmoid(Q @ co)
            co = co + torch.linalg.solve((Q * (p * (1 - p))[:, None]).T @ Q + I, Q.T @ (y - p) - I @ (co - pr))
        return co

    names, val, coef = [name(v) for v in VARIANTS + EXTRA if (name(v), "val", 4) in A], {}, {}
    for k in names:
        d = {n: design(A[k, "val", n]) for n in (4, 5)}
        cv = {n: torch.zeros(S).double() for n in (4, 5)}
        for f in range(5):
            tr, te = fold != f, fold == f
            co = fit(torch.cat([d[4][tr], d[5][tr]]), torch.cat([Y[4][tr].mean(1), Y[5][tr].mean(1)]))
            for n in (4, 5):
                cv[n][te] = torch.sigmoid(d[n][te] @ co)
        val[k, "mix, cross-validated"] = cv
        coef[k] = {"all validation states": fit(torch.cat([d[4], d[5]]), torch.cat([Y[4].mean(1), Y[5].mean(1)])).tolist()}
        if (k, "cal", 5) in A:
            co = fit(design(A[k, "cal", 5]), A["cal label"].double())
            coef[k]["training states"] = co.tolist()
            val[k, "mix, fitted on training states"] = {n: torch.sigmoid(d[n] @ co) for n in (4, 5)}
        val[k, "no mix"] = {n: A[k, "val", n][0].double() for n in (4, 5)}
    for d_ in (4, 5, 6):                                           # exploratory: beam 64:5 + closed loop + net at the beam's move
        k, b = f"run15 closed D{d_} w48", "run15 beam 64:5"
        if k in names:
            d = {n: torch.cat([design(A[b, "val", n]), lg(A[k, "val", n][0])[:, None]], 1) for n in (4, 5)}
            cv = {n: torch.zeros(S).double() for n in (4, 5)}
            for f in range(5):
                tr, te = fold != f, fold == f
                Q, y = torch.cat([d[4][tr], d[5][tr]]), torch.cat([Y[4][tr].mean(1), Y[5][tr].mean(1)])
                pr = torch.tensor([0., .4, .2, .4]).double()
                co, I = pr.clone(), 3 * torch.eye(4).double()
                for _ in range(40):
                    p = torch.sigmoid(Q @ co)
                    co = co + torch.linalg.solve((Q * (p * (1 - p))[:, None]).T @ Q + I, Q.T @ (y - p) - I @ (co - pr))
                for n in (4, 5):
                    cv[n][te] = torch.sigmoid(d[n][te] @ co)
            m = f"run15 beam 64:5 + closed D{d_} w48"
            val[m, "mix, cross-validated"], coef[m] = cv, {"last fold: a, beam, net at the beam's move, closed loop": co.tolist()}
            A[m, "val", 5, "cost"] = "sum of both"
            names.append(m)
    err = lambda v, y: (v - y.mean(1)).square() - y.var(1) / y.shape[1]  # noqa: E731
    base, res = "run15 beam 64:5", {}
    mode0 = "mix, cross-validated"
    allq, parts = torch.ones(S, dtype=torch.bool), {"all": None, "lowest 10+": low >= 10, "lowest 6-9": low < 10}

    def ratio(k, mode, q, b=base):
        """Relative change of the MSE (mean of P_4 and P_5) against the baseline, with the bootstrap SE over replay games."""
        x = sum(err(val[k, mode][n], Y[n]) for n in (4, 5)) / 2
        z = sum(err(val[b, mode][n], Y[n]) for n in (4, 5)) / 2
        w = BG[:, q]
        bs = (w @ x[q]) / (w @ z[q]) - 1
        return round((x[q].sum() / z[q].sum() - 1).item(), 4), round(bs.std().item(), 4)

    for k in names:
        r = {"cost per state": A[k, "val", 5, "cost"], "coefficients a b c": coef[k]}
        for mode in (mode0, "mix, fitted on training states", "no mix"):
            if (k, mode) not in val:
                continue
            t = {}
            for pn, q in parts.items():
                q = allq if q is None else q
                o, J = {"states": int(q.sum())}, []
                for n in (4, 5):
                    x, e = err(val[k, mode][n], Y[n])[q], (val[k, mode][n] - Y[n].mean(1))[q]
                    w = BG[:, q]
                    bs = ((w @ x) / w.sum(1)).clamp(min=0).sqrt()
                    J.append(max(x.mean().item(), 0) ** .5)
                    o[f"P{n}"] = {"rmse": round(J[-1], 4), "se": round(bs.std().item(), 4), "mean signed error": round(e.mean().item(), 4), "se of it": round(((w @ e) / w.sum(1)).std().item(), 4), "mae": round(e.abs().mean().item(), 4)}
                o["J"] = round(sum(J) / 2, 4)
                o["MSE against " + base], o["se of it"] = ratio(k, mode, q)
                t[pn] = o
            # worst 10% of the baseline, chosen on 8 games and scored on the other 8
            a = {"base": 0.0, "this": 0.0}
            for c, s in ((slice(0, 8), slice(8, 16)), (slice(8, 16), slice(0, 8))):
                pick = sum((val[base, mode][n] - Y[n][:, c].mean(1)).square() for n in (4, 5)).topk(S // 10).indices
                for nm, kk in (("base", base), ("this", k)):
                    a[nm] += sum(err(val[kk, mode][n], Y[n][:, s])[pick].mean().item() for n in (4, 5)) / 4
            t["worst 10% of the baseline"] = {"rmse": round(max(a["this"], 0) ** .5, 4), "rmse of the baseline": round(max(a["base"], 0) ** .5, 4), "MSE change": round(a["this"] / a["base"] - 1, 4)}
            r[mode] = t
        for n in (4, 5) if (k, "val", 4) in A else ():
            r[f"P{n} search minus net at the chosen move"] = round((A[k, "val", n][0] - A[k, "val", n][1]).mean().item(), 4)
        res[k] = r
    if all(f"run15 closed D{d} w48" in names for d in (3, 4)):
        res["depth 4 against depth 3 (run15, w48, MSE)"] = ratio("run15 closed D4 w48", mode0, allq, "run15 closed D3 w48")
    act, B = {}, torch.load(os.path.join(D_, "actor.pt")) if os.path.exists(os.path.join(D_, "actor.pt")) else {}
    if B:
        gs = game[B["states"]]
        done = [r for r in range(4) if all((k, r) in B for k in ("beam 64:5", "closed D3 w48", "closed D4 w48"))]
        W = torch.stack([torch.bincount(torch.randint(NG, (NG,), generator=gen), minlength=NG)[gs].double() for _ in range(2000)])
        get = lambda k, i: torch.cat([B[k, r][i] for r in done if (k, r) in B], 1).double()  # noqa: E731
        for k in ("beam 64:5", "closed D3 w48", "closed D4 w48", "beam 24:5"):
            if not all((k, r) in B for r in done) or not done:
                continue
            d = {}
            for i, nm in ((0, "won"), (1, "luck subtracted")):
                x = get(k, i).mean(1)
                z = x - get("beam 64:5", i).mean(1)
                d[nm] = {"P5": round(x.mean().item(), 4), "minus beam 64:5": round(z.mean().item(), 4), "se": round(((W @ z) / W.sum(1)).std().item(), 4)}
            act[k] = {**d, "states": len(gs), "games per state": 4 * len(done)}
        if ("closed D6 w48", 0) in B and ("beam 64:5", 0) in B:
            d = {}
            for i, nm in ((0, "won"), (1, "luck subtracted")):
                x, y = (B[k, 0][i].double().mean(1) for k in ("closed D6 w48", "beam 64:5"))
                d[nm] = {"P5": round(x.mean().item(), 4), "beam 64:5, same games": round(y.mean().item(), 4), "minus beam 64:5": round((x - y).mean().item(), 4), "se": round(((W @ (x - y)) / W.sum(1)).std().item(), 4)}
            act["closed D6 w48 (exploratory, round 0 only)"] = {**d, "states": len(gs), "games per state": 4}
    v = {"rule": "stop if depth 4 cuts the MSE by < 15% against run15 width 64 AND the depth-4 actor gains < +.01"}
    k4 = "run15 closed D4 w48"
    if k4 in names:
        v["MSE cut of depth 4"] = -res[k4][mode0]["all"]["MSE against " + base]
        v["se"] = res[k4][mode0]["all"]["se of it"]
    if "closed D4 w48" in act:
        v["actor gain of depth 4"] = act["closed D4 w48"]["luck subtracted"]["minus beam 64:5"]
        v["actor se"] = act["closed D4 w48"]["luck subtracted"]["se"]
        v["decision"] = "STOP" if v["MSE cut of depth 4"] < .15 and v["actor gain of depth 4"] < .01 else "CONTINUE"
    json.dump({"task": __doc__.split("=====")[0].strip(), "states": S, "replay games": NG, "reference": "vote player, 16 games per state and aim", "kill rule": v, "values": res, "actor": act}, open(OUT, "w", encoding="utf-8"), indent=1)
    for k in names:
        for mode in (mode0, "mix, fitted on training states", "no mix"):
            if mode not in res[k]:
                continue
            a = res[k][mode]
            print(f"{k:24s} {mode:32s} J {a['all']['J']:.4f} P4 {a['all']['P4']['rmse']:.4f} P5 {a['all']['P5']['rmse']:.4f} gap {a['all']['P4']['mean signed error']:+.3f} {a['all']['P5']['mean signed error']:+.3f} | MSE vs {base}: {a['all']['MSE against ' + base]:+.3f} ± {a['all']['se of it']:.3f} | 10+ {a['lowest 10+']['MSE against ' + base]:+.3f} 6-9 {a['lowest 6-9']['MSE against ' + base]:+.3f} | worst 10% {a['worst 10% of the baseline']['MSE change']:+.3f}")
    print(json.dumps({"kill rule": v, "actor": act, "D4 vs D3": res.get("depth 4 against depth 3 (run15, w48, MSE)")}, indent=1))


if __name__ == "__main__":
    {"check": check, "values": values, "actor": actor, "report": report, "extra": lambda: values(True), "extra-actor": lambda: actor(True)}[sys.argv[1]]()
