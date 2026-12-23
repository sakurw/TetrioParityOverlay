"""Collects the runs of scenario_bound -> results/scenario-bound-20261223.json.
95% bound per state: one-sided betting bound for the mean of independent values in [0, 1] (tree values only have to be independent and
have a mean >= the value sought). Capital K(m) = mean over fixed stakes l of prod(1 + l (m - x)), stakes in (0, 1]: under mean >= m it is a
non-negative supermartingale, so P(K(m) >= 20) <= 5%. The bound is the smallest m with K(m) < 20 above the mean, else 1."""
import glob
import json
import os
import re

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/..")
O = "results/m2/scenario-bound/"
STAKES = np.array([.05, .1, .2, .3, .45, .6, .8, .99])


def upper(x):
    """smallest m (grid .001) such that every larger mean is rejected"""
    g = np.arange(0, 1.0005, .001)
    k = np.exp(np.log1p(STAKES[:, None, None] * (g[None, :, None] - np.asarray(x)[None, None])).sum(2)).mean(0)
    ok = np.nonzero(k < 20)[0]
    return float(min(1, g[ok[-1]])) if len(ok) else 0.


def load(pattern):
    f = [x for x in glob.glob(O + "*.tsv") if re.fullmatch(pattern, os.path.basename(x))]
    r = np.concatenate([np.loadtxt(x, ndmin=2) for x in f if os.path.getsize(x)])
    assert len(np.unique(r[:, :3], axis=0)) == len(r)
    return r


def by_state(r):
    return {int(i): r[r[:, 0] == i] for i in np.unique(r[:, 0])}


def main():
    out = {"soundness": [], "gap": [], "big_tail": [], "independent_check": {}}
    for f in sorted(glob.glob(O + "s-*.tsv")):
        n, shape = re.fullmatch(r"s-(\d)-(.*)\.tsv", os.path.basename(f)).groups()
        t = np.load(O + f"truth{n}.npz")
        S = by_state(load(re.escape(os.path.basename(f))))
        e = np.array([t["exact"][i] for i in S])
        p = np.array([t["played"][i] for i in S])
        hi, ch = (np.array([s[:, c].mean() for s in S.values()]) for c in (4, 6))
        se = np.array([s[:, 4].std(ddof=1) / len(s) ** .5 for s in S.values()])
        ub = np.array([upper(s[:, 4]) for s in S.values()])
        d = hi - e
        r = dict(n=int(n), shape=shape, states=len(S), trees=int(sum(map(len, S.values()))), exact=e.mean(), played=p.mean(), tree=hi.mean(), clairvoyant=ch.mean(),
                 tree_minus_exact=d.mean(), se=d.std(ddof=1) / len(d) ** .5, clairvoyant_minus_exact=(ch - e).mean(),
                 clairvoyant_minus_tree=(ch - hi).mean(), clairvoyant_minus_tree_se=(ch - hi).std(ddof=1) / len(d) ** .5,
                 exact_above_95_bound=int((e > ub + 1e-6).sum()), mean_95_bound=ub.mean(),
                 below_exact_by_3se=int((d < -3 * se - 1e-5).sum()), open_leaves=float(sum(s[:, 8].sum() for s in S.values()) / sum(s[:, 7].sum() for s in S.values())),
                 seconds_per_tree=float(np.mean([s[:, 10].mean() for s in S.values()]) / 1000))
        out["soundness"].append(r)
        print(r)
    q = np.load(O + "gap.npz")
    for n in (3, 4, 5):
        for name, pat in (("big_tail", rf"big-\d\.tsv"), ("gap", rf"G-{n}-\d\.tsv")):
            try:
                a = load(pat)
            except ValueError:
                continue
            a = a[a[:, 1] == n]
            S = by_state(a)
            ub = [upper(s[:, 4]) for s in S.values()]
            r = dict(n=n, states=len(S), trees=len(a), trees_per_state=len(a) / len(S), leaves=int(a[:, 7].sum()), open_leaves=float(a[:, 8].sum() / a[:, 7].sum()),
                     clairvoyant_lo=float(np.mean([s[:, 5].mean() for s in S.values()])), clairvoyant_hi=float(np.mean([s[:, 6].mean() for s in S.values()])), tree_lo=float(np.mean([s[:, 3].mean() for s in S.values()])), leaf_open_mean_of_states=float(np.mean([s[:, 8].sum() / s[:, 7].sum() for s in S.values()])),
                     tree_hi=float(np.mean([s[:, 4].mean() for s in S.values()])), trees_with_bound_1=float((a[:, 4] > 1 - 1e-9).mean()),
                     states_with_all_bounds_1=int(sum((s[:, 4] > 1 - 1e-9).all() for s in S.values())), mean_95_bound=float(np.mean(ub)),
                     cpu_seconds_per_state=float(np.mean([s[:, 10].sum() for s in S.values()]) / 1000), trees_stopped=float(a[:, 11].mean()))
            if n > 3:
                p = np.array([q[f"p{n}"][i] for i in S])
                r["played"] = p.mean()
                r["gap"] = r["clairvoyant_hi"] - p.mean()
                r["gap_closed"] = (r["clairvoyant_hi"] - r["tree_hi"]) / r["gap"]
            out[name].append(r)
            print(name, r)
    for f in sorted(glob.glob(O + "c*.json")):
        out["independent_check"][os.path.basename(f)[:-5]] = json.load(open(f))
    if os.path.exists(O + "chk.out"):
        out["plain_recursion"] = json.loads("[" + open(O + "chk.out").read().rstrip().rstrip(",") + "]")
    print(out["independent_check"], out.get("plain_recursion"))
    json.dump(out, open("results/scenario-bound-20261223.json", "w"), indent=1, default=float)


main()
