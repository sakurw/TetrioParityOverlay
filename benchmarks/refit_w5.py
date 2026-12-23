"""W5: the shown P_4 and P_5 moved toward the results of a stronger player (docs/REFIT_W5_PLAN_20261224.md). CPU only; the games come from the player's own script
(m6_refit_w5_games.py).
    refit_w5.py states        calibration and test positions, by replay game apart from every set used for a check -> results/m2/refit-w5/{cal,play,playhold,held,heldplay,heldhold}.{npz,bin}
    refit_w5.py index         which positions are played -> index-<set>-P<n>.npy; needs the search values and bounds of all sets
    refit_w5.py freeze <arm>  rule, player and hashes -> results/refit-w5-frozen.json, before the first of these games
    refit_w5.py fit           shifts from the games -> results/m2/refit-w5/fit.json
    refit_w5.py report        checks (a) - (e) -> results/refit-w5.json
    refit_w5.py tiny          the same code on games already on file (P_4, P_5 on 1,000 positions, five folds) and on made-up games with a known answer; decides nothing
For the six sets, before the freeze: parts-<set>.tsv (search values, tools/ContinuationMixParts), dump-<set>.tsv (proof bounds, reliability-dump); after it the games
games-<arm>-<set>-P<n>-*.npz with ix (position) and won [positions, games]; for (e) refined-held-P<n>.npz with m1, m2, m4 (refined values as the engine gives them today) for all
positions of held, heldplay and heldhold, in this order.
W5 = a function of the value W45 shows (first value or refined value): logit + shift. The shift depends on P_n and on the value: the smallest one the games prove in each of four
ranges, nothing at .02 and below or .98 and above, never above a proof bound."""
import glob
import hashlib
import json
import os
import sys
from statistics import NormalDist

import numpy as np

import remix_test as R

HERE = os.path.dirname(os.path.abspath(__file__))
O, FROZEN = "results/m2/refit-w5/", "results/refit-w5-frozen.json"
W45, NS, GRID, RANGES, TAILS, FIT, HELD = R.VARIANTS["W45"], (4, 5), np.linspace(-1, 2, 301), (.05, .25, .5, .75, .95), 300, ("cal", "play", "playhold"), ("held", "heldplay", "heldhold")
BINS, HEIGHTS = (0, .05, .25, .5, .75, .95, 1.001), (6, 10, 14, 21)
RULE = """Positions: lowest column 6 or more. Fit on cal (undecided piece starts) and play (random tall displays, after HOLD as often as in play) and playhold (more displays after HOLD); test on
held (the 766), heldplay and heldhold (the same two kinds from other games). Eight games per fit position, 16 per test position. Both sides are weighted to the shares in play of the kind of position: six bins of the W45 value x three heights x HOLD used or not.
Fit. Per P_n (4 and 5) and range of the W45 value (.05 - .25 - .50 - .75 - .95) one shift of the logit: max(0, best - q x SE).
best = the shift that makes the weighted mean of the values in this range equal to the mean result of the stronger player; SE = its spread over 400 bootstrap draws of whole replay
games, x sqrt(G / (G - 1)); q = one-sided t quantile at 2.5% / number of ranges of this P_n, with the effective number of replay games (weights) - 1 degrees of freedom. Between the middles of two ranges the shift runs through the smaller of the
two at the border, so no value gets more than its own range proves. No shift at .02 and below or .98 and above (practically decided; .05 and .95 are the limits of "undecided"), a
straight line in the logit between .02 and .05 and between .95 and .98. A shift is lowered where its fall to the
next range would turn the order of two values around (at most 90% of the rise of the logit). P_1 - P_3 and positions with lowest column under 6 stay. The best fitting shifts are reported, not used.
Height: ranges are split at lowest column 10 only if that lowers the squared error on the fit positions, five folds by replay game, by more than 2 paired SE (decided per P_n by `fit`).
W5 replaces W45 if it passes everything, else W45 stays. P_3 is right on average against its exact values and is not touched.
(a) exact P_2 and P_3 of the 444 audit states, .02 - .98, all and label-unseen: mean signed error within +-.02 and mean abs error not above W45's by more than 1 paired SE.
(b) test positions, games of the stronger player, each P_n that moved, undecided ones: the squared error (noise removed) falls by more than 2 paired SE; the mean of shown - games is
    not above +.01; in no cell (value bins, tails included; heights x below/above .5; after HOLD) with 30 or more positions is the mean of shown - games above +.02 and beyond 2 SE.
(c) no new shown value more than .005 above a sound upper bound (audit, 10,354 solved positions, 1,200 acceptance states, the 1,000 and the 766).
(d) after a refit of the reliability classes: class A never off by more than .005, class B off by more than .05 in at most 2% (+ 2 SE), per P_n with 50 or more values; where P_4 and P_5
    have no exact value, the 5% - 95% range must hold the win rate of the stronger player as often as promised (90%, - 2 SE), whole and for the values that moved by more than .02.
(e) refined values (m = 1, 2, 4): the engine stays as it is, the same function is applied once to the averaged value; undecided test positions, weighted: mean of
    refined - first within +-.02 for every P_n and m, and refined values not above the games by more than .01. If (e) fails, neither the first nor the refined formula changes.
SE: whole replay games. A stronger player is still a lower bound: "shown is not above the games" proves that a mean is not too high, "above" does not prove that it is.""".split("\n")
low, sha, R_CLIP = R.lowest, R.sha, 1e-6
lg = lambda x: (lambda q: np.log(q / (1 - q)))(np.clip(x, R_CLIP, 1 - R_CLIP))      # noqa: E731


def curve(v, a):
    """Shift of the logit at the W45 value v for the four range shifts a."""
    e = np.minimum(a[:-1], a[1:])
    x = [.02, .05, .15, .25, .375, .5, .625, .75, .85, .95, .98]
    y = np.array([0, a[0], a[0], e[0], a[1], e[1], a[2], e[2], a[3], a[3], 0])
    # the function has to rise with v: a fall of the shift must stay below the rise of the logit
    assert (np.diff(y) > -np.diff(lg(np.array(x)))).all(), f"shifts {a} would turn the order of two values around"
    return np.interp(lg(v), lg(np.array(x)), y)


def ordered(a):
    """Range shifts, lowered where the fall to the next range (or to nothing at .98) would turn the order of two values around: at most 90% of the rise of the logit."""
    a, room = [float(x) for x in a], .9 * (lg(np.array([.25, .5, .75, .98])) - lg(np.array([.15, .375, .625, .95])))
    for k in range(3, -1, -1):
        a[k] = min(a[k], (a[k + 1] if k < 3 else 0.0) + float(room[k]))
    return a


def move(v, a, height):
    """W45 value (first or refined) -> W5 value, without the bounds; a = [heights: all, or 6-9 and 10+][4 ranges]."""
    a = np.atleast_2d(a)
    out = v.copy()
    for k, x in enumerate(a):
        q = (height >= 6) & (v > .02) & (v < .98) & ((height >= 10) == (k == 1) if len(a) > 1 else True)
        out[q] = 1 / (1 + np.exp(-(lg(v[q]) + curve(v[q], x))))
    return out


def w5(x, s):
    """x = shown(..., W45); s = {n: shifts}. Bounds of the display and P_1 >= ... >= P_5 hold afterwards."""
    v, hi, height = x[0].copy(), x[1], x[2]
    for n, a in s.items():
        v[:, n - 1] = np.maximum(np.minimum(move(v[:, n - 1], a, height), hi[:, n - 1]), x[0][:, n - 1])      # a value is never lowered
    return np.minimum.accumulate(v, 1)


def shown(name, own=False):
    """W45 value, upper bound of the display, lowest column."""
    old, R.O = R.O, O if own else R.O
    try:
        v, hi, _, _ = R.shown(name, W45)
        return v, hi, low(np.fromfile(R.O + name + ".bin", np.uint8).reshape(-1, 49))
    finally:
        R.O = old


def one_shift(e, w):
    """e = [grid, positions] value minus result; shift that makes the weighted mean zero."""
    return float(np.interp(0, e @ w, GRID))


def limit(best, x, w, g, ranges):
    """Lower limit of a shift: 2.5% for all ranges of a P_n together. x: bootstrap shifts, w, g: weights and replay games of the positions."""
    c = np.bincount(g, w)
    c = c[c > 0]
    z, f = NormalDist().inv_cdf(1 - .025 / ranges), max(c.sum() ** 2 / (c ** 2).sum() - 1, 3)
    q = z + (z ** 3 + z) / (4 * f) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * f * f)      # t quantile, series in 1 / f
    return max(0.0, best - q * float(x.std()) * (len(c) / (len(c) - 1)) ** .5)


def shifts(v, y, game, height, draws=400, seed=1, w=None, split=False):
    """v: W45 value, y: win rate; bootstrap over whole replay games. [heights][ranges] of the best shift, its lower limit (not below 0), its sd, positions and games."""
    w = np.ones(len(v)) if w is None else w
    g = np.unique(game, return_inverse=True)[1]
    rng, n = np.random.default_rng(seed), g.max() + 1
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]).astype(float)
    out = {k: [] for k in ("best", "used", "se", "positions", "games")}
    for part in ([height < 10, height >= 10] if split else [np.ones(len(v), bool)]):
        r = {k: [] for k in out}
        for a, b in zip(RANGES, RANGES[1:]):
            k = part & (v >= a) & (v < b) & (w > 0)
            few = len(np.unique(g[k])) < 10                          # no evidence, no shift
            e = None if few else 1 / (1 + np.exp(-(GRID[:, None] + lg(v[k])))) - y[k]
            x = np.zeros(1) if few else np.array([one_shift(e, w[k] * d[g[k]]) for d in W if d[g[k]].any()])
            best = 0.0 if few else one_shift(e, w[k])
            used = 0.0 if few else limit(best, x, w[k], g[k], (len(RANGES) - 1) * (2 if split else 1))
            for u, z in zip(r, (best, used, float(x.std()), int(k.sum()), len(np.unique(g[k])))):
                r[u].append(z)
        for u in out:
            out[u].append(ordered(r[u]) if u in ("best", "used") else r[u])
    return out


def folds(v, y, game, height, w, split, which="used", seed=2, draws=100):
    """W5 value of every position from shifts fitted on the other replay games."""
    g = np.unique(game, return_inverse=True)[1]
    f, new = np.random.default_rng(seed).permutation(g.max() + 1)[g] % 5, v.copy()
    for i in range(5):
        t, o = f != i, f == i
        new[o] = move(v[o], shifts(v[t], y[t], game[t], height[t], draws, w=w[t], split=split)[which], height[o])
    return new


def kind(v, b):
    """Cell of a position: shown value, lowest column, HOLD already used."""
    return (np.searchsorted(BINS[1:-1], v, side="right") * 3 + np.searchsorted(HEIGHTS[1:-1], low(b), side="right")) * 2 + (b[:, 40] >= 8)


def as_in_play(v, b, tv, tb, tw=None):
    """Weights that give the positions b the shares of the kinds in the sample tb of real play (tall positions). Kinds that b does not have are reported by their share."""
    t = low(tb) >= 6
    want = np.bincount(kind(tv, tb)[t], (np.ones(len(tb)) if tw is None else tw)[t], 36)
    c = kind(v, b)
    have = np.bincount(c, minlength=36)
    return (want / want.sum() / np.maximum(have, 1))[c], float(want[have == 0].sum() / want.sum())


def wse(x, w, game):
    g = np.unique(game, return_inverse=True)[1]
    m, n = (w * x).sum() / w.sum(), g.max() + 1
    return [float(m), float(np.sqrt((np.bincount(g, w * (x - m)) ** 2).sum() * n / max(n - 1, 1)) / w.sum())]


def load_games(arm, name, n):
    x = {}
    for f in sorted(glob.glob(f"{O}games-{arm}-{name}-P{n}-*.npz")):
        q = np.load(f)
        for i, r in zip(q["ix"], q["won"]):
            assert int(i) not in x, f"position {i} twice"
            x[int(i)] = r.astype(float)
    ix = np.array(sorted(x))
    return ix, np.stack([x[i] for i in ix]) if len(ix) else np.zeros((0, 1))


def squared(v, y):
    """Squared error with the noise of the games removed (0 noise removed for one game per position: only the difference of two values counts then)."""
    m, k = y.mean(1), y.shape[1]
    return (v - m) ** 2 - (m * (1 - m) / (k - 1) if k > 1 else 0)


def cells(old, b):
    h, c = low(b), {f"{a:.2f}-{min(e, 1):.2f}": (old >= a) & (old < e) for a, e in zip(BINS, BINS[1:])}
    for a, e in zip(HEIGHTS, HEIGHTS[1:]):
        c[f"lowest {a}-{e - 1}, .05-.50"] = (h >= a) & (h < e) & (old >= .05) & (old < .5)
        c[f"lowest {a}-{e - 1}, .50-.95"] = (h >= a) & (h < e) & (old >= .5) & (old < .95)
    c["after HOLD, .05-.95"] = (b[:, 40] >= 8) & (old >= .05) & (old < .95)
    return c


def held_check(old, new, y, game, b, w):
    """(b) for one P_n."""
    k, e0, e1 = (old > .05) & (old < .95), old - y.mean(1), new - y.mean(1)
    d = wse((squared(new, y) - squared(old, y))[k], w[k], game[k])
    s, t = (wse(e[k], w[k], game[k]) for e in (e0, e1))
    out, ok = {"signed W45": s, "signed new": t, "squared new - W45": d, "cells": {}}, d[0] < -2 * d[1] and t[0] <= .01
    for c, q in cells(old, b).items():
        q &= w > 0
        if q.sum() >= 30:
            e = wse(e1[q], w[q], game[q])
            bad = e[0] > .02 and e[0] > 2 * e[1]
            out["cells"][c] = [int(q.sum()), *e, bool(bad)]
            ok &= not bad
    return out | {"pass": bool(ok)}


def tall_play(taken):
    """Random displays with lowest column 6 or more, as often as in play: every piece start, and once more after HOLD where the player pressed it (HOLD not empty before).
    From games of the trainer's training split -> play, from its test split -> heldplay; no game of `taken`. The split is the one of m6_netstudy_data / m6_fit.make_val."""
    P, ids, S = "ijlostz", {}, []
    for line in open("results/m2/boards_full.jsonl", encoding="utf-8"):
        e = json.loads(line)
        k, r = ids.setdefault(e["id"], len(ids)), (list(e["rows"]) + [0] * 20)[:20]
        if len(e["next"]) < 5 or len([1 for x in r if x]) < 6 or any(x >= 1023 for x in r) or any(e["rows"][20:]):
            continue
        cur, hold, nx = P.index(e["cur"]), 7 if e["hold"] is None else P.index(e["hold"]), [P.index(c) for c in e["next"][:5]]
        g = before = sum(1 << P.index(c) for c in e["bag_rem"]) or 127
        ok = True
        for c in nx:
            ok &= bool(g >> c & 1)
            g = g & ~(1 << c) or 127
        if ok:
            S.append((k, r, hold, cur, nx, before))
            if e["hold_used"] and hold < 7:
                S.append((k, r, cur + 8, hold, nx, before))
    b = records(np.array([x[1] for x in S], np.uint16), np.array([x[2] for x in S]), np.array([x[5] for x in S]), np.array([[x[3], *x[4]] for x in S]))
    game = np.array([x[0] for x in S])
    keep = np.concatenate([low(x) for x in np.array_split(b, 40)]) >= 6
    test, rng = np.isin(game, np.random.default_rng(1).permutation(len(ids))[:max(len(ids) // 8, 1)]), np.random.default_rng(20261224)
    fit_, held_, done = keep & ~test & ~np.isin(game, taken["cal"]), keep & test & ~np.isin(game, taken["held"]), np.zeros(len(b), bool)
    # cal and held have no display after HOLD, so more of these: the weights bring them back to their share in play
    for name, k, n in (("play", fit_, 6000), ("heldplay", held_, 1500), ("playhold", fit_ & (b[:, 40] >= 8), 4000), ("heldhold", held_ & (b[:, 40] >= 8), 2000)):
        i = rng.permutation(np.nonzero(k & ~done)[0])[:n]
        done[i] = True
        b[i].tofile(O + name + ".bin")
        np.savez(O + name + ".npz", rows=np.ascontiguousarray(b[i, :40]).view("<u2"), hold=b[i, 40], bag=b[i, 48], win=b[i, 41:47], game=game[i])
        print(f"{name}: {len(i)} of {int(k.sum())} tall displays, {len(set(game[i]))} games, after HOLD {(b[i, 40] >= 8).mean():.3f}")


def keys():
    """Board, hold, current and five next -> replay game, from the old replays (file of 2026-12-14; nothing later is read)."""
    P, ids, key = "ijlostz", {}, {}
    for line in open("results/m2/boards_full.jsonl", encoding="utf-8"):
        e = json.loads(line)
        k = ids.setdefault(e["id"], len(ids))
        if len(e["next"]) >= 5:
            key[(tuple((list(e["rows"]) + [0] * 20)[:20]), 7 if e["hold"] is None else P.index(e["hold"]), P.index(e["cur"]), *[P.index(c) for c in e["next"][:5]])] = k
    return key


def of(key, rows, hold, win):
    return np.array([key.get((tuple(r), int(h), *w), -1) for r, h, w in zip(rows.astype(int).tolist(), hold, win.astype(int).tolist())])


def records(rows, hold, bag, win):
    b = np.zeros((len(rows), 49), np.uint8)
    b[:, :40] = np.ascontiguousarray(rows.astype("<u2")).view(np.uint8).reshape(-1, 40)
    b[:, 40], b[:, 41:47], b[:, 48] = hold, win, bag
    return b


def states():
    import torch
    os.makedirs(O, exist_ok=True)
    key, games = keys(), {}
    for n, f in (("1,000 validation", "remix/val"), ("audit", "remix/audit"), ("acceptance", "acceptance/states49"), ("acceptance-final", "acceptance-final/states49")):
        b = np.fromfile(f"results/m2/{f}.bin", np.uint8).reshape(-1, 49)
        games[n] = of(key, np.ascontiguousarray(b[:, :40]).view("<u2"), b[:, 40] & 7, b[:, 41:47])
    p = np.load("results/m2/m6/refine-player2/positions.npz")
    games["766 new"] = of(key, p["rows"], p["hold"], p["win"])
    z = np.load("results/m2/m6-netstudy/real.npz")
    for n, f in (("audit, trainer's list", "m6/exact/audit-games-rows"), ("acceptance-final, trainer's list", "acceptance-final/final-games-real-npz-train-rows")):
        i = np.load(f"results/m2/{f}.npz")["rows"]
        games[n] = of(key, z["train_rows"][i], z["train_hold"][i], z["train_win"][i])
    for n, g in games.items():
        print(f"{n}: {len(g)} positions, {len(set(g[g >= 0]))} games, without a game {(g < 0).sum()}")
    d = {k: v.numpy() for k, v in torch.load("results/m2/m6/exact/fit-cal-run15.pt", map_location="cpu", weights_only=False).items() if hasattr(v, "numpy")}
    rows, hold, win = d["rows"].astype(np.uint16), d["hold"].astype(int), d["win"].astype(int)
    g, left = of(key, rows, hold, win), d["g0"].astype(int) & ~(1 << win[:, 0])
    bag = np.where(left == 0, 127, left)
    used = {n: np.isin(g, x[x >= 0]) for n, x in games.items()}
    print("calibration source:", len(g), "positions,", len(set(g)), "games, without a game", int((g < 0).sum()), "| dropped for a shared game:", {n: int(x.sum()) for n, x in used.items()})
    checks = np.concatenate([x[x >= 0] for n, x in games.items() if n != "766 new"])
    tall_play({"cal": np.concatenate([checks, games["766 new"]]), "held": np.concatenate([checks, g])})
    boards = {tuple(r) for r in p["rows"].astype(int).tolist()} | {tuple(r) for f in ("val", "acc", "audit") for r in np.ascontiguousarray(np.fromfile(R.O + f + ".bin", np.uint8).reshape(-1, 49)[:, :40]).view("<u2").astype(int).tolist()}
    keep = (g >= 0) & ~np.any(list(used.values()), 0) & np.array([tuple(r) not in boards for r in rows.astype(int).tolist()])
    _, first = np.unique(np.c_[rows, hold, win][keep], axis=0, return_index=True)
    k = np.nonzero(keep)[0][np.sort(first)]
    np.savez(O + "cal.npz", rows=rows[k], hold=hold[k], bag=bag[k], win=win[k], game=g[k], source=k)
    records(rows[k], hold[k], bag[k], win[k]).tofile(O + "cal.bin")
    if os.path.exists(O + "source-parts.tsv"):                        # search values of all source positions, made before the choice
        p0 = np.loadtxt(O + "source-parts.tsv")
        p0 = p0[np.argsort(p0[:, 0])][k]
        p0[:, 0] = np.arange(len(k))
        np.savetxt(O + "parts-cal.tsv", p0, fmt=["%d"] + ["%.9g"] * (p0.shape[1] - 1), delimiter="\t")
    np.savez(O + "held.npz", **{x: p[x] for x in ("rows", "hold", "bag", "win")}, game=games["766 new"])
    records(p["rows"], p["hold"], p["bag"], p["win"]).tofile(O + "held.bin")
    print("calibration:", len(k), "positions,", len(set(g[k])), "games; lowest column 10 or more:", int((low(np.fromfile(O + "cal.bin", np.uint8).reshape(-1, 49)) >= 10).sum()), "| held out:", len(p["rows"]), "positions,", len(set(p["game"])), "games")


def index():
    rng = np.random.default_rng(5)
    for m in FIT + HELD:
        v = shown(m, True)[0]
        for n in NS:
            u = v[:, n - 1]
            k = np.nonzero((u > .05) & (u < .95))[0]
            t = np.nonzero(((u <= .05) & (u > 0)) | ((u >= .95) & (u < 1)))[0]
            i = np.sort(np.concatenate([k, rng.permutation(t)[:TAILS]])) if m == "heldplay" else k
            np.save(f"{O}index-{m}-P{n}.npy", i)
            print(f"{m} P_{n}: undecided {len(k)}, nearly decided {len(i) - len(k)}")


def freeze():
    arm = sys.argv[2]
    assert arm in ("refined", "B", "C") and not os.path.exists(FROZEN), "arm, or already frozen"
    assert not glob.glob(O + "games-*"), "games exist already"
    f = ["refit_w5.py", "remix_test.py", "m6_refit_w5_games.py", "m6_refine_player2.py", "m6_refine_player.py", "m6_refine.py", *(O + x for x in sorted(os.listdir(O)) if x.endswith((".npz", ".bin", ".npy")) or x.startswith(("parts-", "dump-")))]
    json.dump({"rule": RULE, "player": arm, "W45": W45, "sha256": {x: sha(x) for x in f}}, open(FROZEN, "w", newline="\n"), indent=1)
    print("frozen", sha(FROZEN))


def frozen():
    j = json.load(open(FROZEN))
    bad = [x for x, h in j["sha256"].items() if sha(x) != h]
    assert not bad and j["rule"] == RULE, bad
    return j["player"]


def join(names):
    """(value, bound, height), records and games of several sets, one after the other."""
    x = [shown(m, True) for m in names]
    return [np.concatenate([q[k] for q in x]) for k in range(3)], np.concatenate([np.fromfile(O + m + ".bin", np.uint8).reshape(-1, 49) for m in names]), np.concatenate([np.load(O + m + ".npz")["game"] for m in names])


def results(arm, names, n):
    """[positions, games], nan where nothing was meant to be played; all of the index has to be there."""
    ys, parts = [load_games(arm, m, n) for m in names], []
    for m, (ix, x) in zip(names, ys):
        want = np.load(f"{O}index-{m}-P{n}.npy")
        assert np.array_equal(ix, want), f"games of {m} P_{n}: {len(ix)} of {len(want)} positions"
        assert x.shape[1] == (8 if m in FIT else 16), f"{m} P_{n}: {x.shape[1]} games per position"
        y = np.full((len(np.load(O + m + ".npz")["game"]), x.shape[1]), np.nan)
        y[ix] = x
        parts.append(y)
    return np.concatenate(parts)


def fit():
    arm, out, (x, b, game), (t, tb, _) = frozen(), {}, join(FIT), join(("play",))
    for n in NS:
        y = results(arm, FIT, n)
        k = ~np.isnan(y).any(1)
        v, h = x[0][k, n - 1], x[2][k]
        o = (t[0][:, n - 1] > .05) & (t[0][:, n - 1] < .95)
        w, lost = as_in_play(v, b[k], t[0][o, n - 1], tb[o])
        y, g = y[k].mean(1), game[k]
        e = [(folds(v, y, g, h, w, s) - y) ** 2 for s in (False, True)]
        d = wse(e[1] - e[0], w, g)
        split = d[0] < -2 * d[1]
        out[f"P{n}"] = shifts(v, y, g, h, w=w, split=split) | {"split by height": bool(split), "squared error split - not split, folds": d, "share of play without a like position": lost}
        print(n, out[f"P{n}"])
    json.dump(out, open(O + "fit.json", "w", newline="\n"), indent=1)


def exact_checks(V):
    """(a) and (c) for {name: shifts}; W45 = {} has to be in V."""
    import acceptance as A
    z, q = np.load("results/m2/truth-audit/audit.npz"), np.load("results/m2/reliability-truth/pool.npz")
    three = lambda h: np.concatenate([h, h[:, 2:3], h[:, 2:3]], 1)      # noqa: E731
    up, T, S, out = {"audit": three(z["hi"]), "pool": three(q["hi"]), "acc": A.bounds(1200)[1]}, (z["lo"] + z["hi"]) / 2, {}, {}
    for s in ("audit", "pool", "acc", "val") + (("held",) if all(os.path.exists(O + f"{k}-held.tsv") for k in ("dump", "parts")) else ()):
        x = shown(s, s == "held")
        for m, c in V.items():
            S[s, m] = w5(x, c), np.minimum(x[1], up.get(s, x[1]))
    for m in V:
        r = out[m] = {"a": {}, "c": {}}
        for nm, k0 in (("all", np.ones(len(T), bool)), ("label not seen", ~z["in_v10"])):
            for n in (1, 2):
                k = z["mid"][:, n] & k0
                g = np.unique(z["cluster"][k], return_inverse=True)[1]
                e, f = (S["audit", x][0][k, n] - T[k, n] for x in (m, "W45"))
                a, d = R.se(e, g), R.se(np.abs(e) - np.abs(f), g)
                r["a"][f"{nm} P{n + 1}"] = {"values": int(k.sum()), "signed": a, "abs - W45": d, "pass": bool(abs(a[0]) <= .02 and d[0] <= d[1])}
        for s in {x for x, _ in S}:
            over, was = (S[s, x][0] > S[s, x][1] + .005 + 1e-6 for x in (m, "W45"))
            r["c"][s] = (over & ~was).sum(0).tolist()
        r["pass a"], r["pass c"] = all(x["pass"] for x in r["a"].values()), not any(map(sum, r["c"].values()))
    return out


def report():
    arm, J, names = frozen(), json.load(open(O + "fit.json")), HELD
    V = {"W5": {n: J[f"P{n}"]["used"] for n in NS if np.any(J[f"P{n}"]["used"])}}
    out = exact_checks({"W45": {}} | V)
    (x, b, game), (t, tb, _) = join(names), join(("play",))
    for m, s in V.items():
        new, r = w5(x, s), out[m]
        r["shifts"], r["b"], r["e"] = s, {}, {}
        for n in s:
            u, y = x[0][:, n - 1], results(arm, names, n)
            p = ~np.isnan(y).any(1)                                  # nearly decided values: only positions of heldplay that were played
            w, o = np.zeros(len(u)), (t[0][:, n - 1] > 0) & (t[0][:, n - 1] < 1)
            w[p], r[f"share of play without a like position, P{n}"] = as_in_play(u[p], b[p], t[0][o, n - 1], tb[o])
            y = np.nan_to_num(y)
            r["b"][f"P{n}"] = held_check(u, new[:, n - 1], y, game, b, w)
            f = f"{O}refined-held-P{n}.npz"
            if os.path.exists(f):
                k = p & (u > .05) & (u < .95)
                for a, z in np.load(f).items():
                    z = np.minimum(move(z.astype(float), s[n], x[2]), x[1][:, n - 1])
                    c, d = wse((z - new[:, n - 1])[k], w[k], game[k]), wse((z - y.mean(1))[k], w[k], game[k])
                    r["e"][f"P{n} {a}"] = {"refined - first": c, "refined - games": d, "pass": bool(abs(c[0]) <= .02 and d[0] <= .01)}
        r["pass b"] = bool(r["b"]) and all(q["pass"] for q in r["b"].values())
        r["pass e"] = len(r["e"]) == 3 * len(s) and all(q["pass"] for q in r["e"].values()) if r["e"] else None
        r["(d)"] = "not here: reliability_fit.py refit, then its checks"
        print(m, s, {k: r[k] for k in r if k.startswith("pass")}, {k: [q["signed W45"], q["signed new"], q["squared new - W45"], [c for c, z in q["cells"].items() if z[3]]] for k, q in r["b"].items()}, r["e"])
    json.dump(out, open("results/refit-w5.json", "w", newline="\n"), indent=1)


def tiny():
    game, b = np.load(R.O + "val.npz")["game"], np.fromfile(R.O + "val.bin", np.uint8).reshape(-1, 49)
    t, tb, tw = shown("acc"), np.fromfile(R.O + "acc.bin", np.uint8).reshape(-1, 49), np.load("results/m2/acceptance/states.npz")["w"]
    x = shown("val")
    h, rnd = x[2], lambda q: np.round(q, 3).tolist()      # noqa: E731
    print("made-up games: the true shift is known; all four used ones together must stay below it in about 97.5% of the cases")
    for true in (0.0, .4):
        rng, r, v = np.random.default_rng(5), [], x[0][:, 4]
        p = np.where((v > .05) & (v < .95), 1 / (1 + np.exp(-(true + lg(v)))), v)
        r = [shifts(v, rng.binomial(8, p) / 8, game, h, 100) for _ in range(40)]
        print(f"  true {true}: best {rnd(np.mean([q['best'][0] for q in r], 0))} used {rnd(np.mean([q['used'][0] for q in r], 0))}, any used one above the true one in {sum((np.array(q['used']) > true + 1e-9).any() for q in r)} of 40")
    Y, full = {}, {}
    for n in (4, 5):
        y = np.zeros((1000, 16))
        for f in glob.glob(f"results/m2/m6/refine-player/P{n}-*.npz"):
            q = np.load(f)
            y[q["ix"]] = q["refined"]
        v, Y[n] = x[0][:, n - 1], y
        w, _ = as_in_play(v, b, t[0][:, n - 1], tb, tw)
        full[n] = shifts(v, y.mean(1), game, h, w=w)
        print(f"P_{n}", {k: rnd(q[0]) for k, q in full[n].items()}, "| 6-9 and 10+ apart, used:", rnd(shifts(v, y.mean(1), game, h, w=w, split=True)["used"]))
        k, base = (v > .05) & (v < .95), None
        for nm, which, split in (("used", "used", False), ("best", "best", False), ("used, split by height", "used", True)):
            new = np.minimum(np.mean([folds(v, y.mean(1), game, h, w, split, which, s) for s in range(5)], 0), x[1][:, n - 1])
            r = held_check(v, new, y, game, b, w)
            base = new if base is None else base
            print(f"  out of fold, {nm}:", {a: rnd(q) if a != "squared new - W45" else np.round(q, 5).tolist() for a, q in r.items() if a not in ("cells", "pass")}, "W45 squared", round(wse(squared(v, y)[k], w[k], game[k])[0], 5),
                  "| against 'used':", np.round(wse((squared(new, y) - squared(base, y))[k], w[k], game[k]), 5).tolist(), "| pass (b):", r["pass"], {c: rnd(q[1:3]) for c, q in r["cells"].items() if q[3] or c.startswith("lowest 6-9, .50")})
    S = {n: full[n]["used"] for n in (4, 5)}
    for m, r in exact_checks({"W45": {}, "W5": S, "W5 best": {n: full[n]["best"] for n in (4, 5)}, "P_3 with the shifts of P_4": {3: S[4]} | S}).items():
        print(m, "| (a)", r["pass a"], {k: [rnd(q["signed"]), rnd(q["abs - W45"])] for k, q in r["a"].items() if k.endswith("P3")}, "| (c)", r["pass c"], r["c"])


if __name__ == "__main__":
    os.chdir(HERE)
    {"states": states, "index": index, "freeze": freeze, "fit": fit, "report": report, "tiny": tiny}[sys.argv[1]]()
