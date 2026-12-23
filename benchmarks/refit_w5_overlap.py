"""Does it matter for W5 that some fit positions come from replays that are also in a check or test set? Written before any result of player B was read; decides nothing:
the verdict is that of the frozen refit_w5.py and reliability_w5.py. Here the same fit and checks run once more without those fit positions; every test position stays.
Left out: fit positions of a replay that is (1) in the row lists of the validation, acceptance and audit games (fit-split, final-games, audit-games-rows), or (2) in a test set of W5
under another id: a few games were recorded twice. Same game = 5 or more equal tall positions (board, HOLD, current and NEXT pieces).
    refit_w5_overlap.py count     how many positions -> results/m2/refit-w5-overlap/drop.npz
    refit_w5_overlap.py run       after both frozen reports -> results/refit-w5-overlap.json"""
import builtins
import glob
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np

import refit_w5 as W

SRC, T, OUT = W.O, "results/m2/refit-w5-overlap/", "results/refit-w5-overlap.json"


def replays():
    """Replay number of every training row of real.npz (as replay_games() of m6_metrics2.py) and the pairs of numbers that are one game."""
    P, ids, g, ok_, at = {c: i for i, c in enumerate("ijlostz")}, {}, [], [], defaultdict(set)
    for line in open("results/m2/boards_full.jsonl", encoding="utf-8"):
        e = json.loads(line)
        n, r = ids.setdefault(e["id"], len(ids)), list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
            continue
        b, ok = sum(1 << P[c] for c in e["bag_rem"]) | (1 << P[e["cur"]]), True
        for c in [e["cur"], *e["next"][:5]]:
            ok &= bool(b >> P[c] & 1)
            b = (b & ~(1 << P[c])) or 127
        g.append(n)
        ok_.append(ok)
        if len(r) >= 6:
            at[tuple(r), e["hold"], e["cur"], e["next"][:5]].add(n)
    same = defaultdict(int)
    for v in at.values():
        v = sorted(v)
        for i in range(len(v)):
            for j in range(i):
                same[v[j], v[i]] += 1
    g, ok = np.array(g), np.array(ok_)
    test = np.isin(g, np.random.default_rng(1).permutation(len(ids))[:max(len(ids) // 8, 1)])
    return g[~test & ok], [p for p, k in same.items() if k >= 5]


def count():
    train, twins = replays()
    one = {}

    def root(x):
        while one.get(x, x) != x:
            x = one[x]
        return x
    for a, b in twins:
        one[root(a)] = root(b)
    lists = {"validation and first acceptance": ("m6/exact/fit-split", "held_games_rows"), "last acceptance": ("acceptance-final/final-games-real-npz-train-rows", "rows"), "audit": ("m6/exact/audit-games-rows", "rows")}
    bad = {n: {root(int(x)) for x in np.unique(train[np.load(f"results/m2/{f}.npz")[k]])} for n, (f, k) in lists.items()}
    bad["test sets of W5"] = {root(int(x)) for m in W.HELD for x in np.unique(np.load(SRC + m + ".npz")["game"])}
    os.makedirs(T, exist_ok=True)
    drop = {}
    for m in W.FIT:
        g = np.array([root(int(x)) for x in np.load(SRC + m + ".npz")["game"]])
        drop[m] = np.isin(g, list(set().union(*bad.values())))
        played = {n: np.isin(np.load(f"{SRC}index-{m}-P{n}.npy"), np.nonzero(drop[m])[0]) for n in W.NS}
        print(m, "positions left out", int(drop[m].sum()), "of", len(g), {n: int(np.isin(g, list(b)).sum()) for n, b in bad.items()}, "| played ones", {f"P_{n}": f"{int(x.sum())} of {len(x)}" for n, x in played.items()})
    print("pairs of ids that are one game:", len(twins))
    np.savez(T + "drop.npz", **drop)


def run():
    assert os.path.exists("results/refit-w5.json") and os.path.exists("results/reliability-w5.json"), "the frozen reports come first"
    import reliability_w5 as C
    drop, work = dict(np.load(T + "drop.npz")), T + "work/"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(SRC, work)
    for m in W.FIT:
        for n in W.NS:
            i = np.load(f"{work}index-{m}-P{n}.npy")
            np.save(f"{work}index-{m}-P{n}.npy", i[~drop[m][i]])
            for f in glob.glob(f"{work}games-*-{m}-P{n}-*.npz"):
                z = np.load(f)
                k = ~drop[m][z["ix"]]
                ix, won = z["ix"][k], z["won"][k]
                z.close()
                np.savez(f, ix=ix, won=won)
    arm = W.frozen()
    W.O = C.O = work
    W.frozen = C.frozen = lambda: arm
    C.OUT = work + "reliability.json"
    plain = builtins.open
    builtins.open = lambda f, *a, **k: plain(work + "report.json" if f == "results/refit-w5.json" else f, *a, **k)
    try:
        W.fit()
        W.report()
        C.run_fit()
        C.check()
    finally:
        builtins.open = plain
    r, d = json.load(open(work + "report.json"))["W5"], json.load(open(work + "reliability.json"))
    a, b = json.load(open("results/refit-w5.json"))["W5"], json.load(open("results/reliability-w5.json"))
    out = {"what": __doc__.split("\n")[0], "all fit positions (frozen, decides)": {"shifts": a["shifts"], **{k: a[f"pass {k}"] for k in "abce"}, "d": b["pass d"]},
           "without the shared replays": {"shifts": r["shifts"], **{k: r[f"pass {k}"] for k in "abce"}, "d": d["pass d"]}}
    print(json.dumps(out, indent=1))
    json.dump(out, open(OUT, "w", newline="\n"), indent=1)


if __name__ == "__main__":
    os.chdir(W.HERE)
    {"count": count, "run": run}[sys.argv[1]]()
