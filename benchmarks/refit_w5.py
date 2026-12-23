"""W5: the shown P_3 - P_5 moved toward the results of a stronger player (docs/REFIT_W5_PLAN_20261224.md). CPU only; the games come from the player's own script.
    refit_w5.py states     calibration and held-out positions, by replay game apart from every set used for a check -> results/m2/refit-w5/{cal,play,held,heldplay}.{npz,bin}
    refit_w5.py freeze     rule + hashes -> results/refit-w5-frozen.json, before the first game on the calibration positions
    refit_w5.py fit        shifts from the games -> results/m2/refit-w5/fit.json
    refit_w5.py report     checks (a) - (e) -> results/refit-w5.json
    refit_w5.py tiny       the same code on games already on file (P_4, P_5 on 1,000 positions, five folds) and on made-up games with a known answer; decides nothing
For the four sets, before freeze parts-<set>.tsv (search values, `mix-parts`), dump-<set>.tsv (proof bounds, `reliability-dump`); after freeze the games
games-<set>-P<n>-*.npz with ix (position) and won [positions, games]; for (e) refined-held-P<n>.npz with m1, m2, m4 (refined values as the engine gives them today, W45 at the leaves).
W5 = W45 plus one number per P_n, added to the logit of both formulas (24 and 64 wide): the smallest shift the games prove, not the best fitting one."""
import glob
import hashlib
import json
import os
import sys

import numpy as np

import remix_test as R

HERE = os.path.dirname(os.path.abspath(__file__))
O, FROZEN = "results/m2/refit-w5/", "results/refit-w5-frozen.json"
W45, NS, GRID = R.VARIANTS["W45"], (3, 4, 5), np.linspace(-.5, 1.5, 201)
BINS, HEIGHTS = (0, .05, .25, .5, .75, .95, 1.001), (6, 10, 14, 21)
RULE = """Positions: lowest column 6 or more. Fit on cal (undecided piece starts) and play (random tall displays, after HOLD as often as in play); test on held (the 766) and heldplay
(random tall displays of other games). Both are weighted to the shares in play of the kind of position: six bins of the W45 value x three heights x HOLD used or not.
Fit. Per P_n (3, 4, 5) one shift of the logit, added to both W45 formulas. shift = max(0, 2.5% point over 400 bootstrap draws of whole replay games of the shift that makes the
weighted mean shown value of the undecided ones (.05 - .95) equal to the mean result of the stronger player). P_1 and P_2 stay. The best fitting shift is reported, not used.
Variants: W5 (P_3, P_4, P_5) and W5-45 (P_4 and P_5 only). W5 is taken if it passes everything, else W5-45 if it passes everything, else W45 stays.
(a) exact P_2 and P_3 of the 444 audit states, .02 - .98, all and label-unseen: mean signed error within +-.02 and mean abs error not above W45's by more than 1 paired SE.
(b) test positions, games of the stronger player, each P_n that moved, undecided ones: the squared error (noise removed) falls by more than 2 paired SE; the mean of shown - games is
    not above +.01; in no cell (value bins, tails included; heights x below/above .5; after HOLD) with 30 or more positions is the mean of shown - games above +.02 and beyond 2 SE.
(c) no new shown value more than .005 above a sound upper bound (audit, 10,354 solved positions, 1,200 acceptance states, the 1,000 and the 766).
(d) after a refit of the reliability classes: class A never off by more than .005, class B off by more than .05 in at most 2% (+ 2 SE), per P_n with 50 or more values; where P_4 and P_5
    have no exact value, the 5% - 95% range must hold the win rate of the stronger player as often as promised (90%, - 2 SE), whole and for the values that moved by more than .02.
(e) refined values (m = 1, 2, 4): leaves keep the W45 formula, the same shift is added once to the logit of the averaged value; undecided test positions, weighted: mean of
    refined - first within +-.02 for every P_n and m, and refined values not above the games by more than .01. If (e) fails, neither the first nor the refined formula changes.
SE: whole replay games. A stronger player is still a lower bound: "shown is not above the games" proves that a mean is not too high, "above" does not prove that it is.""".split("\n")
low, sha, R_CLIP = R.lowest, R.sha, 1e-6
lg = lambda x: (lambda q: np.log(q / (1 - q)))(np.clip(x, R_CLIP, 1 - R_CLIP))      # noqa: E731


def moved(s):
    """W45 with the shifts s = {n: number}."""
    return tuple([[c[n][0] + s.get(n + 1, 0.0), *c[n][1:]] for n in range(5)] for c in W45)


def shown(name, coef, own=False):
    old, R.O = R.O, O if own else R.O
    try:
        return R.shown(name, coef)
    finally:
        R.O = old


def after_mean(v, a):
    """A refined value with the shift added once, after the average; certain values stay."""
    return np.where((v > 1e-9) & (v < 1 - 1e-9), 1 / (1 + np.exp(-(a + lg(v)))), v)


def one_shift(v, hi, y, w=None):
    """Shift of the logit of the W45 value (certain values stay, the display's bound holds) that makes the weighted mean error zero."""
    w = np.ones(len(v)) if w is None else w
    open_ = (v > 1e-9) & (v < 1 - 1e-9)
    e = [(w * (np.where(open_, np.minimum(1 / (1 + np.exp(-(a + lg(v)))), np.maximum(hi, v)), v) - y)).sum() for a in GRID]      # rises with a
    return float(np.interp(0, e, GRID))


def shifts(v, hi, y, game, draws=400, seed=1, w=None):
    """Undecided values only (.05 - .95), weighted; bootstrap over whole replay games."""
    k = (v > .05) & (v < .95)
    v, hi, y, w = v[k], hi[k], y[k], (np.ones(len(v)) if w is None else w)[k]
    g = np.unique(game[k], return_inverse=True)[1]
    rng, n = np.random.default_rng(seed), g.max() + 1
    b = [one_shift(v, hi, y, w * np.bincount(rng.integers(0, n, n), minlength=n)[g]) for _ in range(draws)]
    return {"best": one_shift(v, hi, y, w), "used": max(0.0, float(np.quantile(b, .025))), "se": float(np.std(b)), "undecided": int(k.sum()), "games": int(n)}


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


def load_games(name, n):
    x = {}
    for f in sorted(glob.glob(f"{O}games-{name}-P{n}-*.npz")):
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
    for name, k, n in (("play", keep & ~test & ~np.isin(game, taken["cal"]), 6000), ("heldplay", keep & test & ~np.isin(game, taken["held"]), 1500)):
        i = rng.permutation(np.nonzero(k)[0])[:n]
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


def freeze():
    assert not os.path.exists(FROZEN), "already frozen"
    assert not glob.glob(O + "games-*"), "games exist already"
    f = ["refit_w5.py", "remix_test.py", *(O + x for x in os.listdir(O) if x.endswith((".npz", ".bin")) or x.startswith(("parts-", "dump-")))]
    json.dump({"rule": RULE, "W45": W45, "sha256": {x: sha(x) for x in f}}, open(FROZEN, "w", newline="\n"), indent=1)
    print("frozen", sha(FROZEN))


def frozen():
    j = json.load(open(FROZEN))
    bad = [x for x, h in j["sha256"].items() if sha(x) != h]
    assert not bad and j["rule"] == RULE, bad


def join(names, coef):
    """Values, bounds, records and games of several sets, one after the other."""
    x = [shown(m, coef, True) for m in names]
    return (*(np.concatenate([q[k] for q in x]) for k in (0, 1)), np.concatenate([np.fromfile(O + m + ".bin", np.uint8).reshape(-1, 49) for m in names]), np.concatenate([np.load(O + m + ".npz")["game"] for m in names]))


def results(names, sizes, n, needed):
    """[positions, games] with nan where nothing was played; every position in `needed` has to have games."""
    ys, at = [load_games(m, n) for m in names], np.r_[0, np.cumsum(sizes)]
    y = np.full((at[-1], ys[0][1].shape[1]), np.nan)
    for (ix, x), a in zip(ys, at):
        y[a + ix] = x[:, :y.shape[1]]
    assert not np.isnan(y[needed]).any(), f"games of P_{n} are not complete: {int(np.isnan(y[needed]).any(1).sum())} positions missing"
    return y


def fit():
    frozen()
    names = ("cal", "play")
    v, hi, b, game = join(names, W45)
    tv, _, tb, _ = join(("play",), W45)
    out = {}
    for n in NS:
        u = v[:, n - 1]
        k = (u > .05) & (u < .95)
        w, lost = as_in_play(u, b, tv[:, n - 1], tb)
        y = results(names, [len(np.fromfile(O + m + ".bin", np.uint8)) // 49 for m in names], n, k)
        out[f"P{n}"] = shifts(u, hi[:, n - 1], np.nan_to_num(y).mean(1), game, w=w) | {"games per position": y.shape[1], "share of play without a like position": lost}
        print(n, out[f"P{n}"])
    json.dump(out, open(O + "fit.json", "w", newline="\n"), indent=1)


def variants(s):
    return {"W5": {n: s[n] for n in NS if s.get(n)}, "W5-45": {n: s[n] for n in (4, 5) if s.get(n)}}


def exact_checks(V):
    """(a) and (c) for {name: coefficients}; W45 has to be in V."""
    import acceptance as A
    z, q = np.load("results/m2/truth-audit/audit.npz"), np.load("results/m2/reliability-truth/pool.npz")
    three = lambda h: np.concatenate([h, h[:, 2:3], h[:, 2:3]], 1)      # noqa: E731
    up, T, S, out = {"audit": three(z["hi"]), "pool": three(q["hi"]), "acc": A.bounds(1200)[1]}, (z["lo"] + z["hi"]) / 2, {}, {}
    for s in ("audit", "pool", "acc", "val") + (("held",) if all(os.path.exists(O + f"{k}-held.tsv") for k in ("dump", "parts")) else ()):
        for m, c in V.items():
            v, hi, _, _ = shown(s, c, s == "held")
            S[s, m] = v, np.minimum(hi, up.get(s, hi))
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
    frozen()
    J, names = json.load(open(O + "fit.json")), ("held", "heldplay")
    V = variants({n: J[f"P{n}"]["used"] for n in NS})
    out = exact_checks({"W45": W45} | {m: moved(x) for m, x in V.items()})
    old, _, b, game = join(names, W45)
    tv, _, tb, _ = join(("play",), W45)
    sizes = [len(np.load(O + m + ".npz")["game"]) for m in names]
    for m, x in V.items():
        new, r = join(names, moved(x))[0], out[m]
        r["shifts"], r["b"], r["e"] = x, {}, {}
        for n in x:
            u = old[:, n - 1]
            y = results(names, sizes, n, (u > .05) & (u < .95))
            p = ~np.isnan(y).any(1)                                  # tails: only the positions of heldplay that were played
            w = np.zeros(len(u))
            w[p], r[f"share of play without a like position, P{n}"] = as_in_play(u[p], b[p], tv[:, n - 1], tb)
            r["b"][f"P{n}"] = held_check(u, new[:, n - 1], np.nan_to_num(y), game, b, w)
            f = f"{O}refined-held-P{n}.npz"                         # for all positions of held, then heldplay
            if os.path.exists(f):
                q, k = {a: after_mean(z, x[n]) for a, z in np.load(f).items()}, (u > .05) & (u < .95)
                for a in ("m1", "m2", "m4"):
                    c, d = wse((q[a] - new[:, n - 1])[k], w[k], game[k]), wse((q[a] - y.mean(1))[k], w[k], game[k])
                    r["e"][f"P{n} {a}"] = {"refined - first": c, "refined - games": d, "pass": bool(abs(c[0]) <= .02 and d[0] <= .01)}
        r["pass b"] = bool(r["b"]) and all(q["pass"] for q in r["b"].values())
        r["pass e"] = len(r["e"]) == 3 * len(x) and all(q["pass"] for q in r["e"].values()) if r["e"] else None
        r["(d)"] = "not here: reliability_fit.py refit, then its checks"
        print(m, x, {k: r[k] for k in r if k.startswith("pass")}, {k: q["cells"] for k, q in r["b"].items()})
    json.dump(out, open("results/refit-w5.json", "w", newline="\n"), indent=1)


def tiny():
    y0, h = np.load(R.O + "val.npz"), np.fromfile(R.O + "val.bin", np.uint8).reshape(-1, 49)
    tv, tb, tw = shown("acc", W45)[0], np.fromfile(R.O + "acc.bin", np.uint8).reshape(-1, 49), np.load("results/m2/acceptance/states.npz")["w"]
    game = y0["game"]
    v, hi, _, _ = shown("val", W45)
    G = np.unique(game, return_inverse=True)[1]
    fold = np.random.default_rng(2).permutation(G.max() + 1)[G] % 5
    print("made-up games: true rate = W45 value moved by a known amount in the logit; the used shift must stay below it in about 97.5% of the cases")
    for true in (0.0, .3, -.3):
        rng, r = np.random.default_rng(5), []
        for _ in range(40):
            s = v[:, 4]
            p = np.where((s > 1e-9) & (s < 1 - 1e-9), 1 / (1 + np.exp(-(true + lg(s)))), s)
            r.append(shifts(s, np.ones(len(s)), rng.binomial(4, p) / 4, game, 60))
        print(f"  true {true:+.1f}: best {np.mean([x['best'] for x in r]):+.3f} (sd {np.std([x['best'] for x in r]):.3f}), used {np.mean([x['used'] for x in r]):+.3f}, used above the true one in {sum(x['used'] > max(true, 0) + 1e-9 for x in r)} of 40")
    Y, full, Q = {}, {}, {}
    for n in (4, 5):
        y = np.zeros((1000, 16))
        for f in glob.glob(f"results/m2/m6/refine-player/P{n}-*.npz"):
            q = np.load(f)
            y[q["ix"]] = q["refined"]
        Y[n] = y
        Q[n], lost = as_in_play(v[:, n - 1], h, tv[:, n - 1], tb, tw)
        full[n] = shifts(v[:, n - 1], hi[:, n - 1], y.mean(1), game, 200, w=Q[n])
        print(f"P_{n} not weighted:", {k: round(x, 3) for k, x in shifts(v[:, n - 1], hi[:, n - 1], y.mean(1), game, 200).items()}, "share of play without a like position", round(lost, 4))
        print(f"P_{n} weighted as in play:", {k: round(x, 3) for k, x in full[n].items()})
    for kind in ("used", "best"):
        new = v.copy()
        for f in range(5):
            t, o = fold != f, fold == f
            s = {n: shifts(v[t, n - 1], hi[t, n - 1], Y[n][t].mean(1), game[t], 100, w=Q[n][t])[kind] for n in (4, 5)}
            new[o] = shown("val", moved(s))[0][o]
        for n in (4, 5):
            r = held_check(v[:, n - 1], new[:, n - 1], Y[n], game, h, Q[n])
            print(f"P_{n} out of fold, {kind}:", {k: np.round(x, 4).tolist() for k, x in r.items() if k not in ("cells", "pass")}, "pass (b):", r["pass"], "bad cells:", [c for c, x in r["cells"].items() if x[3]])
    V = {"W45": W45, "W5-45 used": moved({n: full[n]["used"] for n in (4, 5)}), "W5-45 best": moved({n: full[n]["best"] for n in (4, 5)}),
         "P_3 with the shift of P_4": moved({3: full[4]["used"], 4: full[4]["used"], 5: full[5]["used"]})}
    for m, r in exact_checks(V).items():
        print(m, "| (a)", r["pass a"], {k: (x["values"], [round(q, 4) for q in x["signed"]], [round(q, 4) for q in x["abs - W45"]]) for k, x in r["a"].items()}, "| (c)", r["pass c"], r["c"])


if __name__ == "__main__":
    os.chdir(HERE)
    {"states": states, "freeze": freeze, "fit": fit, "report": report, "tiny": tiny}[sys.argv[1]]()
