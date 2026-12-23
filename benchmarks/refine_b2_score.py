"""Scores results/refiner-b2-rule-20261224.json (committed before any of W5's games was read here) and compares three products on screen. CPU, numpy only.
    refine_b2_score.py              -> results/refiner-b2-20261224.json            ONCE, after W5's report (needs results/m2/refit-w5/games-B-* and fit.json)
    refine_b2_score.py made-up      the same code on made-up games (a known shift of the logit, drawn here); reads no game file -> results/m2/refiner-b2/made-up.json
Raw refined material: results/m2/refiner-b2/<set>_P<n>.npz (m6_refine_b2.py), held P_5 from results/m2/refiner-b/P5.npz. First values, bounds, weights, cells, standard errors: refit_w5.py.
Details the rule leaves open are in NOTES."""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np

MADE_UP = len(sys.argv) > 1 and sys.argv[1] == "made-up"
sys.argv = sys.argv[:1]
import refine_b_score as S
import refit_w5 as W

RAW, O = "results/m2/refiner-b2/", W.O
FIT, CONF, NS = ("cal", "play", "playhold"), ("heldplay", "heldhold"), (4, 5)
STRUCT = {"m1": (1, 16, 1), "m2": (1, 16, 2), "m4": (1, 16, 4), "m3x2": (2, 32, 3)}                # first moves, lines, depth
KINDS = ("shift", "line", "ends")
# time of an answer on this PC (ms after the position is known; docs/REFINER_ENGINE_20261223.md and results/refiner-b-20261224.json), first value 56 ms
T_FIRST, T_ANSWER = 56.0, {"m1": 57.0, "m2": 96.0, "m4": 182.0, "m3x2": 221.0}
NOTES = ["the first move of the two-move structure is chosen on the raw (W45) line values for every correction, so corrections change values only",
         "heldplay and heldhold are used here a second time: W5's own report used them first",
         "the first value 'W5' is refit_w5.w5 with the shifts of fit.json (used; best for the comparison row)",
         "taper: the change of the logit is multiplied by 0 at or below .02 and at or above .98, by 1 between .05 and .95, linear in the logit in between; for `ends` this is done per line end",
         "a corrected value is never below the raw one and never above the proof bound of the display; a shift below 0 is set to 0",
         "fit weights: refit_w5.as_in_play as in refit_w5.fit (kinds of the undecided positions of `play`); confirm weights as in refit_w5.report (played positions, tails included)",
         "cross-validation and fit use the win share of 8 games per position as a fractional label",
         "products: the screen shows the first value from 56 ms, then each refined answer from its time until the piece locks; lock intervals of old replays with lowest column 6 or more (results/m2/cpu-refine/locks.npz); "
         "refined answers used on screen: m1, m2, m4 (the engine as it is); 'together' = the refiner starts with the search, 'after' = it starts when the first value is out (+56 ms)",
         "product 2 applies the shift W5 fitted for the first value to the raw refined answer (W5's rule (e)); the cautious rule fitted on the refined answers themselves is reported as 2b"]
lg, SG = W.lg, S.SG


def taper(p):
    x, e = lg(np.clip(p, 1e-6, 1 - 1e-6)), lg(np.array([.02, .05, .95, .98]))
    return np.clip(np.minimum((x - e[0]) / (e[1] - e[0]), (e[3] - x) / (e[3] - e[2])), 0, 1)


def apply(p, co):
    """logit p' = a + b logit p with the taper, never below p. co = (a, b)."""
    x = lg(np.clip(p, 1e-6, 1 - 1e-6))
    return np.maximum(p, SG(x + taper(p) * (co[0] + (co[1] - 1) * x)))


class Set:
    """One set and aim: raw material in the order of W5's index, first value, bound, height, records, replay games, B's games."""

    def __init__(self, name, n, games):
        self.name, self.n = name, n
        ix = np.load(f"{O}index-{name}-P{n}.npy")
        if name == "held" and n == 5:
            R = S.Raw(S.D + "P5.npz")
            for k, v in R.z.items():
                if hasattr(v, "shape") and v.ndim and k not in ("lo", "hi"):
                    R.z[k] = v[:, ix] if k in ("PL", "NL") else v[ix]
            R.N = len(ix)
        else:
            R = S.Raw(f"{RAW}{name}_P{n}.npz")
            z = R.z                                                  # this material has two candidates and no second-move path: bring it to the shape of the first experiment
            pad = {"valid": False, "spin": False, "fin": False, "v128": np.nan, "P1": np.nan, "N1": -9, "A1": False}
            for k, fill in pad.items():
                z[k] = np.concatenate([z[k], np.full((z[k].shape[0], 1, *z[k].shape[2:]), fill, z[k].dtype)], 1)
            for k, fill in (("PL", np.nan), ("NL", -9)):
                x = np.concatenate([z[k], np.full((1, z[k].shape[1], 1, *z[k].shape[3:]), fill, z[k].dtype)], 2)
                z[k] = np.concatenate([x, x], 0)
        assert R.N == len(ix)
        v, hi, h = W.shown(name, True)
        self.R, self.ix, self.first, self.hi, self.height = R, ix, v[ix, n - 1], hi[ix, n - 1], h[ix]
        self.shown3 = (v, hi, h)
        self.b = np.fromfile(O + name + ".bin", np.uint8).reshape(-1, 49)[ix]
        self.game = np.load(O + name + ".npz")["game"][ix]
        self.y = games(self)                                         # [positions, games]
        self.parts = {s: self.structure(s) for s in STRUCT}

    def structure(self, s):
        """Line ends of the answer: values [N, E], T-spins left there, weights of the ends (sum 1)."""
        K, L, m = STRUCT[s]
        R, z = self.R, self.R.z
        C = R.cands(K)
        if m == 1:
            p, nd, ok = z["P1"][:, 0].astype(float), z["N1"][:, 0].astype(int), z["have"]
            w = ok / np.maximum(ok.sum(1, keepdims=True), 1)
            dead = ~(z["ok0"] & C[:, 0])
            return np.where(dead[:, None], z["p0"][:, None], np.where(ok, p, 0)), np.where(dead[:, None], -2, nd), np.where(dead[:, None], 1 / 7, w)
        v2, vm, nm = R.lines(2)[0][0], R.lines(m)[0][0], R.lines(m)[1][0]
        sel = np.where(C, v2[:, :, :L].mean(2), -np.inf)
        pick = np.where(sel.max(1) > sel[:, 0] + 1e-9, sel.argmax(1), 0)
        a = np.arange(R.N)
        p, nd = vm[a, pick, :L], nm[a, pick, :L]
        dead = ~(z["ok0"] & C[:, 0])
        return np.where(dead[:, None], z["p0"][:, None], p), np.where(dead[:, None], -2, nd), np.full(p.shape, 1 / L)

    def raw(self, s):
        p, _, w = self.parts[s]
        return (p * w).sum(1)

    def corrected(self, s, kind, co):
        p, nd, w = self.parts[s]
        if kind == "ends":
            q = np.where((nd == self.n) | (nd == self.n - 1), apply(p, co), p)
            v = np.maximum((q * w).sum(1), self.raw(s))
        else:
            v = apply(self.raw(s), co if kind == "line" else (co[0], 1.0))
        return np.maximum(np.minimum(v, np.maximum(self.hi, 0)), np.minimum(self.raw(s), self.hi)) if kind != "none" else v


def first_w5(J, shifts):
    """First value as W5 shows it (refit_w5.w5: shift, proof bound, order of P_n), for the shifts {n: [heights][ranges]} of both P_n."""
    return np.concatenate([W.w5(x.shown3, {n: a for n, a in shifts.items() if np.any(a)})[x.ix, x.n - 1] for x in J["sets"]])


def join(sets):
    J = {k: np.concatenate([getattr(s, k) for s in sets]) for k in ("first", "hi", "height", "b", "game")}
    J["y"] = np.concatenate([s.y for s in sets])
    J["sets"] = sets
    return J


def value(J, s, kind=None, co=None, fn=None):
    """Answer of structure s over the joined sets: raw, corrected, or raw passed through fn (references), inside the proof bound."""
    if fn is not None:
        return np.concatenate([np.minimum(np.maximum(fn(x.raw(s), x.height), x.raw(s)), np.maximum(x.hi, x.raw(s) * 0)) for x in J["sets"]])
    return np.concatenate([x.raw(s) if kind is None else x.corrected(s, kind, co) for x in J["sets"]])


def fit_co(x, y, w, kind):
    """Weighted logistic fit of logit y = a + b x; shift: b = 1; ridge 3 on b towards 1."""
    co = np.array([0.0, 1.0])
    A = np.c_[np.ones(len(x)), x]
    P = np.diag([0.0, 3.0 if kind != "shift" else 1e9])
    for _ in range(50):
        q = SG(A @ co)
        co = co + np.linalg.solve((A * (w * q * (1 - q) + 1e-9)[:, None]).T @ A + P, A.T @ (w * (y - q)) - P @ (co - np.array([0.0, 1.0])))
    return [max(float(co[0]), 0.0) if kind == "shift" else float(co[0]), float(co[1])]


def fit_kind(J, s, kind, k, w):
    """Coefficients of a correction from the positions k (bool over the joined sets) with weights w."""
    ym, w = J["y"].mean(1), w / w[k].mean()                         # weights with mean 1, so that the ridge has the size the rule means
    if kind != "ends":
        r = value(J, s)
        u = k & (r > .02) & (r < .98)
        return fit_co(lg(r[u]), ym[u], w[u], kind)
    p, nd, we = (np.concatenate([x.parts[s][i] for x in J["sets"]]) for i in range(3))
    n = J["sets"][0].n
    u = k[:, None] & ((nd == n) | (nd == n - 1)) & (p > .02) & (p < .98)
    return fit_co(lg(p[u]), np.broadcast_to(ym[:, None], p.shape)[u], (w[:, None] * we)[u], "line")


def play_weights(J, n, fit):
    t, tb, _ = W.join(("play",))
    tv = t[0][:, n - 1]
    o = (tv > .05) & (tv < .95) if fit else (tv > 0) & (tv < 1)
    return W.as_in_play(J["first"], J["b"], tv[o], tb[o])


def lock_weights(times, start=T_FIRST):
    """Share of the time on screen of each segment [times[i], times[i+1]) between `start` and the lock, over the lock intervals of tall positions; and P(lock after times[i])."""
    k = np.load("results/m2/cpu-refine/locks.npz")
    d = k["ms"][k["low"] >= 6].astype(float)
    edges = np.array([*times, np.inf])
    seg = np.array([np.clip(np.minimum(d, b) - a, 0, None).mean() for a, b in zip(edges[:-1], edges[1:])])
    return seg / np.clip(d - start, 0, None).mean(), np.array([(d > a).mean() for a in times])


def main():
    rule = json.load(open("results/refiner-b2-rule-20261224.json", encoding="utf-8"))
    rng = np.random.default_rng(7)
    if MADE_UP:
        true = {4: .5, 5: .8}

        def games(x):
            p = SG(lg(np.clip(S.Raw.answer(x.R, 1, "split", False, None, 16, 4)[0], .002, .998)) + true[x.n])
            return (rng.random((len(p), 8 if x.name in FIT else 16)) < p[:, None]).astype(float)
        w5fit = {f"P{n}": {"used": [[.3, .2, .3, .4]], "best": [[.5, .5, .5, .5]]} for n in NS}
    else:
        assert os.path.exists("results/refit-w5.json") and os.path.exists("results/reliability-w5.json"), "W5's two reports are not out yet: nothing is scored"

        def games(x):
            ix, y = W.load_games("B", x.name, x.n)
            assert np.array_equal(ix, x.ix), f"games of {x.name} P_{x.n} do not match the index"
            return y
        w5fit = json.load(open(O + "fit.json"))
    out = {"rule sha256": __import__("hashlib").sha256(open("results/refiner-b2-rule-20261224.json", "rb").read()).hexdigest(), "made-up games": MADE_UP, "notes": NOTES, "P": {}}
    for n in NS:
        F, Cn, H = join([Set(s, n, games) for s in FIT]), join([Set(s, n, games) for s in CONF]), join([Set("held", n, games)])
        wf, lost = play_weights(F, n, True)
        kf = (F["first"] > .05) & (F["first"] < .95)
        g = np.unique(F["game"], return_inverse=True)[1]
        fold = np.random.default_rng(20261224).permutation(g.max() + 1)[g] % 5
        r = {"fit positions (undecided)": int(kf.sum()), "share of play without a like fit position": round(lost, 4), "cross-validation": {}}
        # ---------------- choice of the correction on the fit sets ----------------
        votes = []
        for s in STRUCT:
            sq = {}
            for kind in KINDS:
                v = np.zeros(len(g))
                for f in range(5):
                    co = fit_kind(F, s, kind, kf & (fold != f), wf)
                    v[fold == f] = value(F, s, kind, co)[fold == f]
                sq[kind] = W.squared(v, F["y"])
            d = {a: W.wse((sq[a] - sq["shift"])[kf], wf[kf], F["game"][kf]) for a in ("line", "ends")}
            de = W.wse((sq["ends"] - sq["line"])[kf], wf[kf], F["game"][kf])
            better = [a for a in ("line", "ends") if d[a][0] < -2 * d[a][1]]
            pick = "shift" if not better else ("ends" if "ends" in better and de[0] < -2 * de[1] else ("line" if "line" in better else "shift"))
            votes.append(pick)
            r["cross-validation"][s] = {"squared error, weighted": {a: round(float((wf[kf] * sq[a][kf]).sum() / wf[kf].sum()), 5) for a in KINDS}, "line - shift": d["line"], "ends - shift": d["ends"], "ends - line": de, "pick": pick}
        kind = max(KINDS, key=lambda a: (votes.count(a), a == "shift"))
        r["correction used"] = kind
        co = {s: fit_kind(F, s, kind, kf, wf) for s in STRUCT}
        r["coefficients (a, b) per structure"] = {s: [round(x, 4) for x in c] for s, c in co.items()}
        r["all kinds fitted on the fit sets (a, b)"] = {a: {s: [round(x, 4) for x in fit_kind(F, s, a, kf, wf)] for s in STRUCT} for a in KINDS}
        # references: W5's rule on the raw answers of the fit sets, and W5's own shift of the first value
        caut = {s: W.shifts(value(F, s)[kf], F["y"].mean(1)[kf], F["game"][kf], F["height"][kf], w=wf[kf])["used"] for s in STRUCT}
        w5s = w5fit[f"P{n}"]["used"]
        w5best = w5fit[f"P{n}"].get("best", w5s)
        r["cautious rule on the raw answers (four ranges)"] = {s: [[round(x, 3) for x in a] for a in c] for s, c in caut.items()}
        r["W5 shift of the first value: used, best"] = [w5s, w5best]

        # ---------------- confirmation and the set apart ----------------
        def check(J, label, co=co):
            y, ym = np.nan_to_num(J["y"]), J["y"].mean(1)
            w, lost2 = play_weights(J, n, False)
            u = J["first"]
            k = (u > .05) & (u < .95)
            res = {"positions": int(len(u)), "undecided": int(k.sum()), "after HOLD (undecided)": int((k & (J["b"][:, 40] >= 8)).sum()), "share of play without a like position": round(lost2, 4), "answers": {}}
            band = k & (value(J, "m2") >= .3) & (value(J, "m2") <= .7)
            hold = k & (J["b"][:, 40] >= 8)
            for s in STRUCT:
                raw, new = np.minimum(value(J, s), np.maximum(J["hi"], 0)), value(J, s, kind, co[s])
                ref = {"cautious": value(J, s, fn=lambda v, h: W.move(v, caut[s], h)), "W5": value(J, s, fn=lambda v, h: W.move(v, w5s, h))}
                q0, q1 = W.squared(raw, y), W.squared(new, y)
                d, sg = W.wse((q1 - q0)[k], w[k], J["game"][k]), W.wse((new - ym)[k], w[k], J["game"][k])
                cells, bad = {}, False
                for c, q in W.cells(u, J["b"]).items():
                    q = q & (w > 0)
                    if q.sum() >= 30:
                        e = W.wse((new - ym)[q], w[q], J["game"][q])
                        b_ = e[0] > .02 and e[0] > 2 * e[1]
                        cells[c] = [int(q.sum()), round(e[0], 4), round(e[1], 4), bool(b_)]
                        bad |= b_
                wm = lambda x, q: round(float((w[q] * x[q]).sum() / max(w[q].sum(), 1e-12)), 5)  # noqa: E731
                a = {"squared error raw, corrected": [wm(q0, k), wm(q1, k)], "rmse raw, corrected": [round(float(np.sqrt(max(wm(q0, k), 0))), 4), round(float(np.sqrt(max(wm(q1, k), 0))), 4)],
                     "squared error corrected - raw": [round(d[0], 5), round(d[1], 5)], "difference / se": round(d[0] / max(d[1], 1e-12), 2), "change %": round(100 * d[0] / max(wm(q0, k), 1e-12), 1),
                     "bias raw, corrected (se)": [wm(raw - ym, k), round(sg[0], 4), round(sg[1], 4)], "cells": cells,
                     "better": bool(d[0] < -2 * d[1] and sg[0] <= .010 and not bad), "weak": bool(-2.5 * d[1] < d[0] < -2 * d[1]),
                     "after HOLD: rmse raw, corrected, bias": [round(float(np.sqrt(max(wm(q0, hold), 0))), 4), round(float(np.sqrt(max(wm(q1, hold), 0))), 4), wm(new - ym, hold)] if hold.sum() else None,
                     "band .3-.7: positions, rmse raw, corrected, bias": [int(band.sum()), round(float(np.sqrt(max(wm(q0, band), 0))), 4), round(float(np.sqrt(max(wm(q1, band), 0))), 4), wm(new - ym, band)],
                     "more than .10 above B: raw, corrected": [wm((raw - ym > .10) * 1.0, k), wm((new - ym > .10) * 1.0, k)]}
                for nm, v in ref.items():
                    dd = W.wse((W.squared(v, y) - q1)[k], w[k], J["game"][k])
                    a[f"reference {nm}: rmse, bias, squared error minus corrected (se)"] = [round(float(np.sqrt(max(wm(W.squared(v, y), k), 0))), 4), wm(v - ym, k), round(dd[0], 5), round(dd[1], 5)]
                res["answers"][s] = a
            # ---------------- the three products on screen ----------------
            f45 = u
            f5c, f5b = first_w5(J, {m_: w5fit[f"P{m_}"]["used"] for m_ in NS}), first_w5(J, {m_: w5fit[f"P{m_}"].get("best", w5fit[f"P{m_}"]["used"]) for m_ in NS})
            best = {s: value(J, s, kind, co[s]) for s in ("m1", "m2", "m4")}
            same = {s: value(J, s, fn=lambda v, h: W.move(v, w5s, h)) for s in ("m1", "m2", "m4")}
            c2b = {s: value(J, s, fn=lambda v, h, s=s: W.move(v, caut[s], h)) for s in ("m1", "m2", "m4")}
            prods = {"1: first W5 cautious, refined best fit": (f5c, best), "2: first W5 cautious, refined with W5's shift": (f5c, same), "2b: first W5 cautious, refined with the cautious rule fitted on refined values": (f5c, c2b),
                     "3: first W45, refined best fit": (f45, best), "for comparison: first W45, refined raw (today)": (f45, {s: np.minimum(value(J, s), np.maximum(J["hi"], 0)) for s in ("m1", "m2", "m4")}),
                     "for comparison: first W5 best fit, refined best fit": (f5b, best)}
            res["on screen"] = {}
            for mode, delay in (("together", 0.0), ("after the first value", T_FIRST)):
                times = [T_FIRST, *(max(T_ANSWER[s] + delay, T_FIRST) for s in ("m1", "m2", "m4"))]
                share, seen = lock_weights(times)
                tab = {"share of the time on screen: first, m1, m2, m4": [round(float(x), 3) for x in share]}
                for nm, (fv, rv) in prods.items():
                    seq = [fv, rv["m1"], rv["m2"], rv["m4"]]
                    e = sum(sh * W.squared(v, y) for sh, v in zip(share, seq))
                    jumps = [seen[i + 1] * np.abs(seq[i + 1] - seq[i]) for i in range(3)]
                    big = 1 - np.prod([1 - seen[i + 1] * (np.abs(seq[i + 1] - seq[i]) > .05) for i in range(3)], 0)
                    sj = [wm(seq[i + 1] - seq[i], k) for i in range(3)]
                    tab[nm] = {"error on screen (rmse over the life of the piece)": round(float(np.sqrt(max(wm(e, k), 0))), 4), "squared": wm(e, k), "bias on screen": wm(sum(sh * (v - ym) for sh, v in zip(share, seq)), k),
                               "sum of the jumps seen per piece (mean abs)": wm(sum(jumps), k), "pieces with a seen jump of more than .05": wm(big, k), "mean signed jump first -> m1, m1 -> m2, m2 -> m4": sj,
                               "mean signed jump first -> m1 by first value .05-.25-.50-.75-.95": [wm(seq[1] - seq[0], k & (u >= a) & (u < b)) for a, b in zip(W.RANGES, W.RANGES[1:])]}
                # paired differences of the three products
                E = {nm: sum(sh * W.squared(v, y) for sh, v in zip(share, [fv, rv["m1"], rv["m2"], rv["m4"]])) for nm, (fv, rv) in prods.items()}
                names = list(prods)[:4]
                tab["squared error on screen, paired differences (se)"] = {f"{a_[:2]} - {b_[:2]}": [round(x, 5) for x in W.wse((E[a_] - E[b_])[k], w[k], J["game"][k])] for i, a_ in enumerate(names) for b_ in names[i + 1:]}
                res["on screen"][mode] = tab
            return res

        r["confirm (heldplay + heldhold)"] = c = check(Cn, "confirm")
        # the same fit without the fit positions whose replay is also in a check or test set (twice recorded games included): results/m2/refit-w5-overlap/drop.npz. No part of the rule.
        dp = "results/m2/refit-w5-overlap/drop.npz"
        if os.path.exists(dp):
            dz = np.load(dp)
            drop = np.concatenate([dz[x.name][x.ix] for x in F["sets"]])
            co2 = {s: fit_kind(F, s, kind, kf & ~drop, wf) for s in STRUCT}
            c2 = check(Cn, "confirm", co2)
            r["without overlapping fit positions"] = {"fit positions left out (undecided)": int((kf & drop).sum()), "coefficients (a, b) per structure": {s: [round(x, 4) for x in v] for s, v in co2.items()},
                                                      "confirm": {s: {q: c2["answers"][s][q] for q in ("rmse raw, corrected", "change %", "difference / se", "bias raw, corrected (se)", "better")} for s in STRUCT}}
        r["passes"] = bool(all(c["answers"][s]["better"] for s in STRUCT))
        r["weak"] = bool(r["passes"] and any(c["answers"][s]["weak"] for s in STRUCT))
        r["held, apart"] = check(H, "held")
        out["P"][f"P{n}"] = r
        print(f"P_{n}: correction {kind}, coefficients {r['coefficients (a, b) per structure']}, passes {r['passes']}")
        for s in STRUCT:
            a = c["answers"][s]
            print("  ", s, {q: a[q] for q in ("rmse raw, corrected", "change %", "difference / se", "bias raw, corrected (se)", "better")}, "bad cells", [x for x, z in a["cells"].items() if z[3]])
        for mode, tab in c["on screen"].items():
            print("   on screen,", mode, {nm[:2]: (t["error on screen (rmse over the life of the piece)"], t["sum of the jumps seen per piece (mean abs)"]) for nm, t in tab.items() if isinstance(t, dict) and "squared" in t})
    f = RAW + "made-up.json" if MADE_UP else "results/refiner-b2-20261224.json"
    json.dump(out, open(f, "w", newline="\n"), indent=1, default=float)
    print("written", f)


if __name__ == "__main__":
    main()
