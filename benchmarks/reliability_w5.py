"""Trust classes and 90% ranges for the values shown by W5, and check (d) of the frozen rule of refit_w5.py. CPU only; every pinned file stays as it is.
    reliability_w5.py same      the fit below, without shift and with the old labels only, has to give the numbers of the installed W45 classes again
    reliability_w5.py tiny      the whole path on made-up games with a known answer; decides nothing
    reliability_w5.py freeze    this rule + hash -> results/reliability-w5-frozen.json, before the games of player B are read here
    reliability_w5.py fit       classes for the shifts of fit.json -> results/m2/refit-w5/reliability-w5.json
    reliability_w5.py check     check (d) -> results/reliability-w5.json
    reliability_w5.py folder    model folder candidates/next/final-W5, only if (a) - (e) all pass; installs nothing"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np

import refit_w5 as W
import reliability_fit as Q
import remix_test as R

O, OUT, FROZEN = W.O, "results/reliability-w5.json", "results/reliability-w5-frozen.json"
OLD, BASE, NEW = "results/m2/candidates/next/reliability-work-W45/", "results/m2/candidates/next/final-W45", "results/m2/candidates/next/final-W5"
RULE = """How (d) of refit-w5-frozen.json is measured.
Fit: method, features and limits of reliability_fit.py. Labels: P_1 - P_3 and nearly decided P_4, P_5 as for W45 (acceptance and anatomy states); undecided P_4 and P_5 (W45 value .05 - .95)
from the games of player B on the fit positions of W5, because the old labels are results of weaker players. Noise of k games: p (1 - p) / k, p = (k x win rate + 4 x shown value) / (k + 4).
Ends of the range for P_3 - P_5: the wider ones of (1) the quantiles where the noise is below half of the spread, as before, and (2) those of all undecided P_4 and P_5 of player B, noise included.
A for an unproven 1.00 stays allowed or forbidden as for W45: the shift does not touch such values.
Exact values: the 10,354 solved positions and the 444 of the audit apart; P_1 - P_3 where solved, P_4 and P_5 where P_3 is exactly 0. Per P_n with 50 or more values of a class:
class A never off by more than .005; class B off by more than .05 in at most 2% (+ 2 SE). Fewer than 50 values: reported, no verdict.
Player B: test positions of W5 with 16 games, P_4 and P_5 apart, values without class A, weighted to their shares in play: the 5% - 95% range holds the win rate in at least 90% - 2 SE, for all of
them and for those the shift moved by more than .02 (30 or more positions). The noise of the games is added to the distance to each end (1.645 sd, as in reliability_fit.py).
SE: whole replay games.""".split("\n")


def step_values(name):
    """W45 values of the three steps before the bounds, bounds, as shown, records: remix sets from the search values, the sets of W5 from the dump of W45."""
    own = name in W.FIT + W.HELD
    d = np.loadtxt((O if own else R.O) + f"dump-{name}.tsv")
    d = d[np.argsort(d[:, 0])]
    V, x = [d[:, 1 + 5 * k:6 + 5 * k] for k in range(3)], W.shown(name, own)
    b = np.fromfile((O if own else R.O) + name + ".bin", np.uint8).reshape(-1, 49)
    if not own:                                                      # these dumps are of W: the last step again with the numbers of W45
        p = np.loadtxt(R.O + f"parts-{name}.tsv")
        p = p[np.argsort(p[:, 0])][:, 1:].reshape(len(b), 5, 4)
        up = lambda z: np.maximum.accumulate(z[:, ::-1], 1)[:, ::-1]      # noqa: E731
        a, c = (up(np.stack([R.mix(p[:, n, 2 * k], p[:, n, 2 * k + 1], W.W45[k][n]) for n in range(5)], 1)) for k in (0, 1))
        V[2] = np.where(((x[2] >= 6) & ((a > .05) & (a < .95)).any(1))[:, None], c, a)
    return dict(V=V, lo=d[:, 16:21], hi=d[:, 21:26], x=x, rows=np.ascontiguousarray(b[:, :40]).view("<u2").astype(int), b=b)


def seen(d, step, s):
    """[N, 5] value on the screen after a step: only the full search gets the shift."""
    v = np.stack([np.clip(d["V"][step][:, n], d["lo"][:, n], np.maximum(d["hi"][:, n], d["lo"][:, n])) for n in range(5)], 1)
    if step == 2 and s:
        new = W.w5(d["x"], s)
        for n in s:
            v[:, n - 1] = np.maximum(new[:, n - 1], d["lo"][:, n - 1])
    return v


def noise(m, v, k):
    p = (k * m + 4 * v) / (k + 4)
    return p * (1 - p) / k


def games(arm, names):
    out = []
    for m in names:
        d = step_values(m)
        d["game"] = np.load(O + m + ".npz")["game"]
        d["y"] = {}
        for n in W.NS:
            ix, y = W.load_games(arm, m, n)
            assert np.array_equal(ix, np.load(f"{O}index-{m}-P{n}.npy")), f"games of {m} P_{n} are not complete"
            d["y"][n] = np.full(len(d["b"]), np.nan)
            d["y"][n][ix], d["k"] = y.mean(1), y.shape[1]
        out.append(d)
    return out


def old_labels():
    acc, ana = Q.labels()
    T = Q.anatomy().test_states()
    without = Q.trainer_states()
    ana["m"][np.array([r.astype(np.int32).tobytes() + bytes([int(h)]) + bytes(w.tolist()) in without for r, h, w in zip(T["rows"], T["hold"], T["win"].astype(np.uint8))])] = np.nan
    for d, s in ((acc, "acc"), (ana, "anat")):
        f = np.loadtxt(OLD + f"R-refit-{s}.tsv")
        f = f[np.argsort(f[:, 0])]
        d["V"], d["lo"], d["hi"] = Q.read(OLD + f"R-refit-{s}.tsv")
        d["x"] = f[:, 26:31], d["hi"], Q.shapes(d["rows"])[0]
    return acc, ana


def fit(s, new=()):
    """s: shifts {4: .., 5: ..} or {}; new: sets with games of player B."""
    acc, ana = old_labels()
    ids = np.unique(np.r_[acc["game"], ana["game"]])
    fold = dict(zip(ids.tolist(), (np.random.default_rng(20261223).permutation(len(ids)) % Q.FOLDS).tolist()))
    more = sorted({int(g) for d in new for g in d["game"]} - set(fold))
    fold |= dict(zip(more, (np.random.default_rng(20261224).permutation(len(more)) % Q.FOLDS).tolist()))
    out = {"features": Q.FEATURES, "top": Q.TOP, "top_allowed": None, "half_b": Q.HALF_B, "largest_s": .3, "least_s_n12": Q.LOW_N, "steps": []}
    for step in (0, 1, 2):
        C = []
        for d in (acc, ana, *new):
            v5, free, b = seen(d, step, s), Q.shapes(d["rows"])[1], "y" in d
            for n in range(5):
                if b and n + 1 not in W.NS:
                    continue
                raw, v, w45 = d["V"][step][:, n], v5[:, n], d["x"][0][:, n]
                m = d["y"][n + 1] if b else d["m"][:, n]
                use = ~np.isnan(m) & (np.maximum(v - d["lo"][:, n], d["hi"][:, n] - v) > .005)
                open_ = (w45 > .05) & (w45 < .95)
                if b:
                    use &= open_
                elif new and n + 1 in W.NS:
                    use &= ~open_
                if not b and not d["first"]:
                    use &= (n == 4) | (n >= 2) & (d["m"][:, 4] > .5)
                i = np.nonzero(use)[0]
                C.append(dict(F=Q.features(step, d["V"], n, free)[i], raw=raw[i], v=v[i], m=m[i], nv=noise(m[i], v[i], d["k"]) if b else np.nan_to_num(d["nv"][i, n]), n=np.full(len(i), n), b=np.full(len(i), b),
                              fold=np.array([fold[int(g)] for g in d["game"][i]], int)))
        c = {k: np.concatenate([x[k] for x in C]) for k in C[0]}
        e, mid = c["m"] - c["v"], c["raw"] < 1 - Q.TOP
        spread = np.empty(len(e))
        for f in range(Q.FOLDS):
            t, o = mid & (c["fold"] != f), c["fold"] == f
            spread[o] = Q.scale(c["F"][o], Q.fit_scale(c["F"][t], e[t] ** 2, c["nv"][t]))
        z, clear = e / np.sqrt(spread ** 2 + c["nv"]), np.sqrt(c["nv"]) < spread / 2
        w = Q.fit_scale(c["F"][mid], e[mid] ** 2, c["nv"][mid])
        q = [[Q.quantile(z[g], p) for g in (mid & clear & (c["n"] <= 1), mid & clear & (c["n"] >= 2))] for p in (.05, .95)]
        if new:
            z5 = z[mid & c["b"]]
            q[0][1], q[1][1] = min(q[0][1], Q.quantile(z5, .05), 0), max(q[1][1], Q.quantile(z5, .95), 0)
        out["steps"].append({"weights": [float(f"{x:.6g}") for x in w], "q05": [round(x, 4) for x in q[0]], "q95": [round(x, 4) for x in q[1]]})
        print(f"step {step}: cells {int(mid.sum())}, of player B {int((mid & c['b']).sum())}, clear {int((mid & clear).sum())}, q {out['steps'][-1]['q05']} {out['steps'][-1]['q95']}")
    out["top_allowed"] = json.load(open(BASE + "/reliability.json"))["top_allowed"]
    return out


def classes(J, d, s):
    """What the runtime does after a full search: value, class (0 proven, 1 unproven 1.00, 2 B, 3 C), range."""
    v5, (mh, free), st, out = seen(d, 2, s), Q.shapes(d["rows"]), J["steps"][2], [np.zeros((len(d["b"]), 5)) for _ in range(4)]
    for n in range(5):
        raw, v, l, h = d["V"][2][:, n], v5[:, n], d["lo"][:, n], np.maximum(d["hi"][:, n], d["lo"][:, n])
        a, b = Q.ranges(v, Q.scale(Q.features(2, d["V"], n, free), np.array(st["weights"])), (st["q05"][n >= 2], st["q95"][n >= 2]), l, h)
        top = np.array(J["top_allowed"][n])[np.digitize(mh, [6, 10])] & (raw >= 1 - J["top"]) & (h >= 1 - 1e-9) & (n > 0)
        k = np.where((v - l <= .005 + 1e-9) & (h - v <= .005 + 1e-9), 0, np.where(top, 1, np.where(np.maximum(v - a, b - v) <= J["half_b"], 2, 3)))
        for o, x in zip(out, (v, k, a, b)):
            o[:, n] = x
    return out[0], out[1].astype(int), out[2], out[3]


def exact(name):
    z = np.load("results/m2/reliability-truth/pool.npz" if name == "pool" else "results/m2/truth-audit/audit.npz")
    T, ok = (z["lo"] + z["hi"]) / 2, z["hi"] - z["lo"] <= 1e-5
    zero = ok[:, 2] & (T[:, 2] <= 0)
    return np.c_[T, np.zeros((len(T), 2))], np.c_[ok, zero, zero], np.unique(z["game" if name == "pool" else "cluster"], return_inverse=True)[1]


def on_exact(J, s, name):
    d, (T, ok, g), r, good = step_values(name), exact(name), {}, True
    v, k, _, _ = classes(J, d, s)
    for n in range(5):
        for c, ks, lim in (("A", (0, 1), .005), ("B", (2,), .05), ("C", (3,), .05)):
            u = ok[:, n] & np.isin(k[:, n], ks)
            if not u.any():
                continue
            off = np.abs(v[u, n] - T[u, n]) > lim + 1e-4
            m, e = W.wse(off.astype(float), np.ones(int(u.sum())), g[u]) if u.sum() > 1 else (float(off.mean()), 0.0)
            verdict = None if c == "C" or u.sum() < 50 else bool(not off.any()) if c == "A" else bool(m <= .02 + 2 * e)
            r[f"P{n + 1} {c}"] = {"values": int(u.sum()), f"off by more than {lim}": [m, e], "pass": verdict}
            good &= verdict is not False
    return r | {"pass": bool(good)}


def on_games(J, s, D):
    r, good = {}, True
    t = step_values("play")
    for n in W.NS:
        v, k, a, b = (np.concatenate(x)[:, n - 1] for x in zip(*(classes(J, d, s) for d in D)))
        y, g, w45 = np.concatenate([d["y"][n] for d in D]), np.concatenate([d["game"] for d in D]), np.concatenate([d["x"][0][:, n - 1] for d in D])
        p, o, w = ~np.isnan(y), (t["x"][0][:, n - 1] > 0) & (t["x"][0][:, n - 1] < 1), np.zeros(len(y))
        w[p], _ = W.as_in_play(w45[p], np.concatenate([d["b"] for d in D])[p], t["x"][0][o, n - 1], t["b"][o])
        far = 1.645 * np.sqrt(noise(np.nan_to_num(y), v, D[0]["k"]))
        e = np.nan_to_num(y) - v
        inside = (e >= -np.sqrt((v - a) ** 2 + far ** 2) - 1e-9) & (e <= np.sqrt((b - v) ** 2 + far ** 2) + 1e-9)
        use = p & (k >= 2) & (w > 0)
        for nm, u in (("all", use), ("moved by more than .02", use & (np.abs(v - w45) > .02)), ("undecided", use & (w45 > .05) & (w45 < .95)), ("class B", use & (k == 2)), ("class C", use & (k == 3))):
            if u.sum() < 2:
                continue
            m, q = W.wse(inside[u].astype(float), w[u], g[u])
            verdict = bool(m >= .9 - 2 * q) if nm in ("all", "moved by more than .02") and u.sum() >= 30 else None
            r[f"P{n} {nm}"] = {"positions": int(u.sum()), "range holds the win rate": [m, q], "win rate below / above it": [float((w * u * ~inside * (e < 0)).sum() / w[u].sum()), float((w * u * ~inside * (e > 0)).sum() / w[u].sum())],
                               "mean width": float((w * u * (b - a)).sum() / w[u].sum()), "pass": verdict}
            good &= verdict is not False
        r[f"P{n} share of the classes in tall play, nearly decided and undecided: A, B, C"] = [float((w * p * np.isin(k, c)).sum() / w[p].sum()) for c in ((0, 1), (2,), (3,))]
    return r | {"pass": bool(good)}


def show(r, pre=""):
    for k, x in r.items():
        print(pre + k, json.dumps(x, default=float) if not isinstance(x, dict) else {a: np.round(b, 4).tolist() if isinstance(b, (list, float)) else b for a, b in x.items()})


def shifts():
    J = json.load(open(O + "fit.json"))
    return {n: J[f"P{n}"]["used"] for n in W.NS if np.any(J[f"P{n}"]["used"])}


def frozen():
    j = json.load(open(FROZEN))
    assert j["sha256"] == {f: R.sha(f) for f in j["sha256"]} and j["rule"] == RULE, "this file or its inputs changed after the freeze"
    return W.frozen()


def same():
    J, K = fit({}), json.load(open(BASE + "/reliability.json"))
    assert J["steps"] == K["steps"] and all(J[k] == K[k] for k in ("top", "half_b", "largest_s", "least_s_n12", "top_allowed")), (J["steps"], K["steps"])
    print("the same numbers as the classes of W45")
    show(on_exact(J, {}, "pool"), "W45 pool ")


def tiny():
    s, sg = {4: [[.3, .39, .28, .16]], 5: [[.31, .4, .32, .24]]}, lambda q: 1 / (1 + np.exp(-q))
    for sd in (.25, .7):                                             # spread of the truth around W5, in the logit
        rng, D = np.random.default_rng(6), []
        for names, k in ((W.FIT, 8), (W.HELD, 16)):
            for m in names:
                d = step_values(m)
                d["game"], d["k"], d["y"], v = np.load(O + m + ".npz")["game"], k, {}, seen(d, 2, s)
                for n in W.NS:
                    i = np.load(f"{O}index-{m}-P{n}.npy")
                    p = np.clip(v[i, n - 1], 1e-4, 1 - 1e-4)
                    d["y"][n] = np.full(len(v), np.nan)
                    d["y"][n][i] = rng.binomial(k, sg(np.log(p / (1 - p)) + rng.normal(0, sd, len(i)))) / k
                D.append(d)
        print(f"\nmade-up truth, sd {sd} around W5")
        J = fit(s, D[:3])
        show(on_games(J, s, D[3:]), "  ")
        show({k: x for k, x in on_exact(J, s, "pool").items()}, "  pool ")


def freeze():
    assert not os.path.exists(FROZEN), "already frozen"
    f = ["reliability_w5.py", "reliability_fit.py", W.FROZEN, OLD + "R-refit-acc.tsv", OLD + "R-refit-anat.tsv", BASE + "/reliability.json", BASE + "/model.json", *(R.O + f"{k}-{m}.tsv" for k in ("parts", "dump") for m in ("pool", "audit"))]
    json.dump({"rule": RULE, "sha256": {x: R.sha(x) for x in f}}, open(FROZEN, "w", newline="\n"), indent=1)
    print("frozen", R.sha(FROZEN))


def run_fit():
    arm, s = frozen(), shifts()
    J = fit(s, games(arm, W.FIT))
    json.dump({"formatVersion": 1, "weights": json.load(open(BASE + "/model.json", encoding="utf-8"))["modelId"], **J}, open(O + "reliability-w5.json", "w", newline="\n"), indent=1)


def check():
    arm, s, J = frozen(), shifts(), json.load(open(O + "reliability-w5.json"))
    r = {"shifts": s, "W5": {"pool": on_exact(J, s, "pool"), "audit": on_exact(J, s, "audit"), "player B": on_games(J, s, D := games(arm, W.HELD))}}
    old = json.load(open(BASE + "/reliability.json"))
    r["for comparison, W45 with its classes"] = {"pool": on_exact(old, {}, "pool"), "audit": on_exact(old, {}, "audit"), "player B": on_games(old, {}, D)}
    r["pass d"] = all(r["W5"][k]["pass"] for k in ("pool", "audit", "player B"))
    for m in ("W5", "for comparison, W45 with its classes"):
        for k, x in r[m].items():
            show(x, f"{m[:14]} | {k} | ")
    print("pass (d):", r["pass d"])
    json.dump(r, open(OUT, "w", newline="\n"), indent=1, default=float)


def folder():
    frozen()
    a, d, s = json.load(open("results/refit-w5.json"))["W5"], json.load(open(OUT)), shifts()
    ok = {k: a.get(f"pass {k}") for k in "abce"} | {"d": d["pass d"]}
    assert all(x is True for x in ok.values()), f"not everything passes: {ok}"
    assert {int(k): x for k, x in a["shifts"].items()} == s == {int(k): x for k, x in d["shifts"].items()}, "the checks belong to other shifts"
    make(s, NEW)


def make(s, to):
    assert not os.path.exists(to), to
    shutil.copytree(BASE, to)
    f, rel = os.path.join(to, "model.json"), os.path.join(to, "reliability.json")
    j, J = json.load(open(f, encoding="utf-8")), json.load(open(O + "reliability-w5.json"))
    assert j["shownValue"]["formula"] == "logit-mix-1" and j["shownValue"]["coefficients"] == W.W45[0] and j["shownValue"]["wide"]["coefficients"] == W.W45[1]
    j["shownValue"] |= {"formula": "logit-mix-2", "shift": {"least_height": 6, "split_height": 10, "ranges": [s.get(n) for n in range(1, 6)]}}
    J["shownValue"] = j["shownValue"]
    json.dump(J, open(rel, "w", newline="\n"), indent=1)
    j["reliability"] = {"file": "reliability.json", "sha256": hashlib.sha256(open(rel, "rb").read()).hexdigest()}
    json.dump(j, open(f, "w", encoding="utf-8", newline="\n"), indent=1)
    print("made", to, "- not installed")


if __name__ == "__main__":
    {"same": same, "tiny": tiny, "freeze": freeze, "fit": run_fit, "check": check, "folder": folder}[sys.argv[1]]()
