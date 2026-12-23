"""Another mix ("shownValue") for the installed net W (run15, wider step on undecided tall states): W, W2 for every P_n, W2 for P_4 and P_5 only (W45).
    remix_test.py states     state files of the four sets -> results/m2/remix/*.bin
    remix_test.py freeze     rule + hashes -> results/remix-frozen.json, before any value of W2 on these states is looked at
    remix_test.py report     checks (a) - (c) and the tables -> results/remix-20261223.json; (d) follows only for a variant that passes them
Input of report, written after the freeze by the search itself: results/m2/remix/parts-<set>.tsv (maximum of the search and value of the chosen move, 24 and 64 wide,
P_1..P_5) and results/m2/remix/dump-<set>.tsv (proof bounds of the display and W as shown). The three variants differ in the mix only, so they are computed from the
same searches; W computed that way has to equal W as shown. The mix also decides which states get the wider step, as in the app. Old replays only."""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
O, FROZEN = "results/m2/remix/", "results/remix-frozen.json"
W24, W64 = [0.5255603790283203, 0.8047168254852295, 0.4780365824699402], [0.38123455891653235, 1.0140004155914257, 0.18320527305864096]
N24, N64 = [0.9117, 0.8265, 0.4960], [0.821, 1.242, 0.119]              # labels: games of run15 itself on the fit states (fit-cal-run15.pt)
VARIANTS = {"W": ([W24] * 5, [W64] * 5), "W2": ([N24] * 5, [N64] * 5), "W45": ([W24] * 3 + [N24] * 2, [W64] * 3 + [N64] * 2)}
RULE = """W2 or W45 replaces W only if all of this holds; otherwise W stays. If both pass, the lower mean abs error in (b) wins, W45 when the difference is within 2 paired SE.
(a) 444 states of the truth audit, exact values in .02-.98, P_2 and P_3 apart; once for all of them, once for the states whose label run15 never saw:
    mean signed error (shown - exact) within +-.02, and mean abs error not above W's by more than 1 paired SE.
(b) 1,000 held-out undecided states with 16 games of run15 per P_4 and P_5 (fit-val-run15.pt): for P_4 and for P_5 the mean signed error (shown - win rate) is
    closer to 0 than W's; the mean abs error (mean of P_4 and P_5) is below W's by more than 2 paired SE, and neither P_4 nor P_5 alone gets worse.
(c) no new shown value above a sound upper bound: a value more than .005 above it where W is not. Bounds: exact solver (P_1 - P_3; its bound of P_3 also holds for
    P_4 and P_5) on the 444 states and on the pool of 10,354 solved tall states; long proofs of the 1,200 acceptance states (all P_n); the proofs of the display itself.
(d) after a refit of the reliability classes: no value of class A off by more than .005, and class B off by more than .05 in at most 2% (+ 2 SE), per P_n with 50 or
    more values, on the solved pool.
SE: whole games. Known limits: win rates are lower bounds of the optimum; the games of (b) are by the same net that gives the value; run15's checkpoint was chosen on the
states of (b) (with games of other players); run15 learned from labels of many solved states.""".split("\n")
SETS = ("audit", "val", "acc", "pool")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def states():
    import torch
    os.makedirs(O, exist_ok=True)
    np.fromfile("results/m2/truth-audit/states49.bin", np.uint8).tofile(O + "audit.bin")
    np.fromfile("results/m2/acceptance/states49.bin", np.uint8).tofile(O + "acc.bin")
    np.fromfile("results/m2/reliability-truth/pool49.bin", np.uint8).tofile(O + "pool.bin")
    d = torch.load("results/m2/m6/exact/fit-val-run15.pt", map_location="cpu", weights_only=False)
    r, w, g = d["rows"].numpy().astype(np.uint16), d["win"].numpy().astype(int), d["g0"].numpy().astype(int)
    left, n = g & ~(1 << w[:, 0]), len(r)
    b = np.zeros((n, 49), np.uint8)
    b[:, :40] = np.ascontiguousarray(r).view(np.uint8).reshape(n, 40)
    b[:, 40], b[:, 41:47], b[:, 48] = d["hold"].numpy(), w, np.where(left == 0, 127, left)
    b.tofile(O + "val.bin")
    P, ids, key = "ijlostz", {}, {}
    for line in open("results/m2/boards_full.jsonl", encoding="utf-8"):      # game numbers stay in memory, only anonymous ones are written
        e = json.loads(line)
        k = ids.setdefault(e["id"], len(ids))
        if len(e["next"]) >= 5:
            key.setdefault((tuple((list(e["rows"]) + [0] * 20)[:20]), 7 if e["hold"] is None else P.index(e["hold"]), P.index(e["cur"]), *[P.index(c) for c in e["next"][:5]]), k)
    game = [key[(tuple(r[i].tolist()), int(d["hold"][i]), *w[i].tolist())] for i in range(n)]
    np.savez(O + "val.npz", game=np.unique(game, return_inverse=True)[1], P4=d["wins"][4].numpy().astype(float).mean(1), P5=d["wins"][5].numpy().astype(float).mean(1))
    print("states", n, "games", len(set(game)))


def freeze():
    assert not os.path.exists(FROZEN)
    f = [O + s + ".bin" for s in SETS] + [O + "val.npz", "remix_test.py", "results/m2/app-model/model.json", "results/m2/truth-audit/audit.npz", "results/m2/reliability-truth/pool.npz", "results/m2/m6/exact/fit-val-run15.pt", "results/m2/m6/exact/fit-cal-run15.pt"]
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE, "variants": VARIANTS, "sha256": {k: sha(k) for k in f}}, open(FROZEN, "w", newline="\n"), indent=1)
    print(sha(FROZEN))


def mix(v, w, c):
    lg = lambda x: (lambda q: np.log(q / (1 - q)))(np.clip(x, 1e-3, 1 - 1e-3))      # noqa: E731
    return np.where(v >= 1, 1, np.where(v <= 1e-3, 0, 1 / (1 + np.exp(-(c[0] + c[1] * lg(v) + c[2] * lg(w))))))


def lowest(b):
    r = np.ascontiguousarray(b[:, :40]).view("<u2").astype(int)
    return (((r[:, :, None] >> np.arange(10)) & 1) * np.arange(1, 21)[None, :, None]).max(1).min(1)


def shown(name, coef):
    """[N, 5] as the display shows it when no step is cut; bounds of the display; W as shown by the program."""
    b = np.fromfile(O + name + ".bin", np.uint8).reshape(-1, 49)
    p, d = np.loadtxt(O + f"parts-{name}.tsv"), np.loadtxt(O + f"dump-{name}.tsv")
    p, d = p[np.argsort(p[:, 0])][:, 1:].reshape(len(b), 5, 4), d[np.argsort(d[:, 0])]
    lo, hi, app = d[:, 16:21], d[:, 21:26], d[:, 26:31]
    up = lambda x: np.maximum.accumulate(x[:, ::-1], 1)[:, ::-1]      # noqa: E731
    a = up(np.stack([mix(p[:, n, 0], p[:, n, 1], coef[0][n]) for n in range(5)], 1))
    c = up(np.stack([mix(p[:, n, 2], p[:, n, 3], coef[1][n]) for n in range(5)], 1))
    wide = (lowest(b) >= 6) & ((a > .05) & (a < .95)).any(1)
    v = np.clip(np.where(wide[:, None], c, a), lo, np.maximum(hi, lo))
    return np.minimum.accumulate(v, 1), hi, app, wide


def se(x, g):
    x = np.asarray(x, float)
    r = np.bincount(g, x - x.mean())
    k = len(np.unique(g))
    return [float(x.mean()), float(np.sqrt((r ** 2).sum() * k / (k - 1)) / len(x))]


def report():
    j = json.load(open(FROZEN))
    bad = [k for k, h in j["sha256"].items() if sha(k) != h]
    assert not bad and j["variants"] == json.loads(json.dumps(VARIANTS)), bad
    V, B, R = {}, {}, {"frozen": sha(FROZEN), "wide": {}, "a": {}, "b": {}, "c": {}, "checks": {}}
    for s in SETS:
        for m, c in VARIANTS.items():
            v, hi, app, wide = shown(s, c)
            V[s, m], B[s] = v, hi
            R["wide"][f"{s} {m}"] = round(float(wide.mean()), 4)
            if m == "W":
                d = np.abs(v - app)
                print(s, len(v), "W computed against W as shown: max", d.max(), "values off by > .001:", int((d > 1e-3).sum()))
                R["wide"][s + " against the program"] = [float(d.max()), int((d > 1e-3).sum())]
    z, y, q = np.load("results/m2/truth-audit/audit.npz"), np.load(O + "val.npz"), np.load("results/m2/reliability-truth/pool.npz")
    T = (z["lo"] + z["hi"]) / 2
    import acceptance as A
    alo, ahi = A.bounds(1200)[:2]
    three = lambda h: np.concatenate([h, h[:, 2:3], h[:, 2:3]], 1)      # noqa: E731
    upper = {"audit": np.minimum(three(z["hi"]), B["audit"]), "pool": np.minimum(three(q["hi"]), B["pool"]), "acc": np.minimum(ahi, B["acc"]), "val": B["val"]}
    for m in VARIANTS:
        for nm, s in (("all", np.ones(len(T), bool)), ("label not seen", ~z["in_v10"])):
            for n in (0, 1, 2):
                k = z["mid"][:, n] & s
                e, f, g = V["audit", m][k, n] - T[k, n], V["audit", "W"][k, n] - T[k, n], z["cluster"][k]
                R["a"][f"{m} {nm} P{n + 1}"] = {"values": int(k.sum()), "signed": se(e, g), "abs": se(np.abs(e), g), "abs - W": se(np.abs(e) - np.abs(f), g)}
        for n in (3, 4):
            t = y[f"P{n + 1}"]
            e, f = V["val", m][:, n] - t, V["val", "W"][:, n] - t
            R["b"][f"{m} P{n + 1}"] = {"signed": se(e, y["game"]), "abs": se(np.abs(e), y["game"]), "abs - W": se(np.abs(e) - np.abs(f), y["game"]), "squared - W": se(e ** 2 - f ** 2, y["game"])}
        d = [np.abs(V["val", m][:, n] - y[f"P{n + 1}"]) - np.abs(V["val", "W"][:, n] - y[f"P{n + 1}"]) for n in (3, 4)]
        R["b"][m + " P4+P5 abs - W"] = se((d[0] + d[1]) / 2, y["game"])
        for s in SETS:
            over, was = V[s, m] > upper[s] + .005 + 1e-6, V[s, "W"] > upper[s] + .005 + 1e-6
            x = np.where(over, V[s, m] - upper[s], 0)
            R["c"][f"{m} {s}"] = {"above by P": over.sum(0).tolist(), "new by P": (over & ~was).sum(0).tolist(), "no longer by P": (was & ~over).sum(0).tolist(), "above by > .05": (x > .05).sum(0).tolist(), "bounded values (bound < .995)": (upper[s] < .995).sum(0).tolist()}
    for m in ("W2", "W45"):
        a = {k: bool(abs(R["a"][f"{m} {k}"]["signed"][0]) <= .02 and R["a"][f"{m} {k}"]["abs - W"][0] <= R["a"][f"{m} {k}"]["abs - W"][1]) for k in ("all P2", "all P3", "label not seen P2", "label not seen P3")}
        t = R["b"][m + " P4+P5 abs - W"]
        b = {f"P{n} signed": bool(abs(R["b"][f"{m} P{n}"]["signed"][0]) < abs(R["b"][f"W P{n}"]["signed"][0])) for n in (4, 5)} | {f"P{n} not worse": bool(R["b"][f"{m} P{n}"]["abs - W"][0] <= 0) for n in (4, 5)} | {"abs beyond 2 SE": bool(t[0] < -2 * t[1])}
        c = {s: sum(R["c"][f"{m} {s}"]["new by P"]) == 0 for s in SETS}
        R["checks"][m] = {"a": a, "b": b, "c": c, "passes a, b, c": all([*a.values(), *b.values(), *c.values()])}
    for k in "abc":
        print(f"\n({k})")
        for x, r in R[k].items():
            print(f"  {x:28s}", {u: ([round(t, 4) for t in w] if isinstance(w, list) else w) for u, w in r.items()} if isinstance(r, dict) else [round(t, 4) for t in r])
    print("\nwide", R["wide"], "\n", json.dumps(R["checks"], indent=1))
    json.dump(R, open("results/remix-20261223.json", "w", newline="\n"), indent=1)


if __name__ == "__main__":
    c = sys.argv[1]
    sys.argv = sys.argv[:1]
    {"states": states, "freeze": freeze, "report": report}[c]()
