"""CPU check for docs/NEXT_EXPERIMENT_20261223.md (hindsight-conditioned value): is the error of the value after the first reveal common to the reveals of a state?
Data: results/m2/error-anatomy (run9 player, 8:3 then 64:5; test states of games never used for training). For every game take the position after the first
move (t = 1): e = luck-corrected result from there - search value there. Games of one state share the first move, so they differ by the revealed piece (p_sq[5] at t = 1).
  cov(e, e') over pairs of games of a state with the SAME revealed piece      = variance of the value error at (state, piece)            [game noise drops out]
  cov(e, e') over pairs with DIFFERENT revealed pieces                        = the part of that error that is common to the state
rho = second / first. Averaging a value over K futures can only remove the share (1 - rho) (K-1)/K of the squared error.
    <python with numpy> next_rho_check.py   -> results/next-rho-check-20261223.json"""
import json
import os

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "m2", "error-anatomy")


def load(prefix):
    out, G = [], 0
    for f in sorted(os.listdir(D)):
        if not (f.startswith(prefix + "-") and f[len(prefix) + 1].isdigit() and f.endswith(".npz")):
            continue
        z = np.load(os.path.join(D, f))
        g, t, nd, n2 = z["p_game"].astype(np.int64), z["p_t"].astype(int), z["p_need"].astype(int), z["p_need2"].astype(int)
        U, M = z["p_U"].astype(np.float64), z["p_M"].astype(np.float64)
        u = U[np.arange(len(g)), nd - 1]
        m = np.where(n2 <= 0, 1.0, M[np.arange(len(g)), np.maximum(n2, 1) - 1])
        d = m - u
        o = np.lexsort((-t, g))
        c = np.cumsum(d[o])
        st = np.r_[True, g[o][1:] != g[o][:-1]]
        base = np.maximum.accumulate(np.where(st, np.arange(len(o)), 0))
        lab = np.empty(len(g))
        lab[o] = u[o] + (c - (c[base] - d[o][base]))
        k = t == 1
        out.append(dict(game=g[k] + G, state=z["state"][g[k]], lab=lab[k], v=z["p_v"][k].astype(np.float64), u=u[k], need=nd[k], sq=z["p_sq"][k], rows=z["p_rows"][k], hold=z["p_hold"][k]))
        G += len(z["y"])
    return {k: np.concatenate([a[k] for a in out]) for k in out[0]}


def main():
    J = {}
    for name, sets in (("run9 player", ("test", "more")), ("run10 player", ("p10",)), ("avg player", ("pavg",))):
        d = {k: np.concatenate([load(s)[k] for s in sets]) for k in ("state", "lab", "v", "u", "need", "sq", "rows", "hold")}
        ok = d["need"] == 5                                         # no T-spin by the first move: same layer for every game of the state
        res = {}
        for val in ("v", "u"):
            e = (d["lab"] - d[val])[ok]
            s, r = d["state"][ok], d["sq"][ok][:, 5].astype(int)
            brd = np.array([hash(x.tobytes()) for x in np.c_[d["rows"][ok], d["hold"][ok][:, None]]])
            same, diff, ns, nd_, per = 0.0, 0.0, 0, 0, []
            for q in np.unique(s):
                i = np.nonzero(s == q)[0]
                if len(i) < 2 or len(np.unique(brd[i])) > 1:        # the first move must be the same in every game
                    continue
                ee, rr = e[i], r[i]
                P = np.outer(ee, ee)
                eq = rr[:, None] == rr[None, :]
                off = ~np.eye(len(i), dtype=bool)
                a, b = P[eq & off], P[~eq]
                per.append((a.sum(), len(a), b.sum(), len(b)))
            per = np.array(per)
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(1000):
                j = rng.integers(0, len(per), len(per))
                t = per[j].sum(0)
                bs.append((t[2] / t[3]) / (t[0] / t[1]))
            t = per.sum(0)
            res[{"v": "search value", "u": "net alone"}[val]] = {"states": len(per), "pairs same piece": int(t[1]), "pairs other piece": int(t[3]), "error^2 at (state, piece)": t[0] / t[1],
                                                                "common to the state": t[2] / t[3], "rho": (t[2] / t[3]) / (t[0] / t[1]), "rho 95%": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        J[name] = res
        print(name, json.dumps(res, indent=1))
    json.dump(J, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "next-rho-check-20261223.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
