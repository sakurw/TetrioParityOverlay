"""Error anatomy: correction of the shown value at the root from search values (search.npz), CPU, 4 threads.
Training: positions of training games, label = result minus control sum. Test: the 1,500 test states. 5 seeds, mean of the nets."""
import json
import os

import numpy as np

import error_anatomy as E
import error_anatomy_fit as F


def stats7(b):
    """by7 -> mean, min, sd, second lowest - lowest, share of pieces with a value below half of the median, exactly one such piece, pieces."""
    s = np.sort(np.where(np.isnan(b), 9, b), 1)
    n = (~np.isnan(b)).sum(1)
    med = np.nanmedian(b, 1)
    bad = (b < .5 * med[:, None]).sum(1)
    return np.stack([np.nanmean(b, 1), s[:, 0], np.nanstd(b, 1), np.where(n > 1, np.minimum(s[:, 1], 1) - s[:, 0], 0), bad / n, bad == 1, n / 7], 1).astype(np.float32)


def tables():
    z = F.load("train-1")
    t = F.load("test")
    q = dict(np.load(os.path.join(E.D, "search.npz")))
    i = q["index"]
    n = len(i)
    k0 = np.nonzero(t["t"] == 0)[0]
    _, k = np.unique(t["state"][k0], return_index=True)
    tr, te = {a: b[i] for a, b in z.items()}, {a: b[k0[k]] for a, b in t.items()}
    for d, s in ((tr, slice(0, n)), (te, slice(n, None))):
        L = lambda a: F.LG(q[a][s].astype(np.float64))[:, None]  # noqa: E731
        d["avg"] = q["avg"][s].astype(np.float64)
        d["mean3"] = (q["avg"][s].astype(np.float64) + q["run9"][s] + q["run10"][s]) / 3
        d["avg64"], d["mean7"] = q["avg_64"][s].astype(np.float64), np.nanmean(q["avg_by7"][s], 1).astype(np.float64)
        d["mir"] = (q["avg"][s].astype(np.float64) + q["avg_mirror"][s]) / 2
        d["x_self"], d["x_two"] = L("avg"), np.concatenate([L("run9"), L("run10")], 1)
        d["x_64"], d["x_mir"] = L("avg_64"), L("avg_mirror")
        st = stats7(q["avg_by7"][s])
        d["x_7"] = np.concatenate([F.LG(st[:, :2]), st], 1)
        d["n7"] = st
    return tr, te


def inputs(d, sets):
    x = [np.eye(5)[d["need"] - 1]] + [d["x_" + s] for s in sets if "x_" + s in d]
    if "layers" in sets:                                           # the large net alone, all five layers (run9)
        x += [F.LG(d["U"]), F.LG(d["u"])[:, None]]
    if "board" in sets:
        x += [d["shape"], d["move"]]
    return np.concatenate([np.asarray(y, np.float32) for y in x], 1)


def main():
    tr, te = tables()
    R = F.per_state()
    F.inputs = inputs
    J = {"train positions": len(tr["t"]), "raw": {k: F.score(te[k], R) for k in ("avg", "avg64", "mir", "mean7", "mean3")}, "corrected (base avg 24:5)": {}}
    print(json.dumps(J["raw"], indent=1), flush=True)
    P = {}
    for sets in (["self"], ["self", "mir"], ["self", "64"], ["self", "7"], ["self", "two"], ["self", "layers"], ["self", "board"], ["self", "two", "64", "mir", "7"], ["self", "two", "64", "mir", "7", "layers"],
                 ["self", "two", "64", "mir", "7", "layers", "board"]):
        (p,), v = F.fit(tr, [te], sets, base="avg", seeds=5, epochs=12, w=128)
        P["+".join(sets)] = p
        J["corrected (base avg 24:5)"]["+".join(sets)] = F.score(p, R) | {"val": v}
        print("+".join(sets), J["corrected (base avg 24:5)"]["+".join(sets)], flush=True)
    m = np.array([r.mean() for r in R])
    e0, rng = P["self"], np.random.default_rng(1)
    b = rng.integers(0, 1500, (2000, 1500))
    J["difference of the mean squared error to 'self' (paired, 95% interval)"] = {k: [float(x) for x in np.quantile((((p - m) ** 2 - (e0 - m) ** 2)[b]).mean(1), [.025, .5, .975])] for k, p in P.items()}
    print(J["difference of the mean squared error to 'self' (paired, 95% interval)"])
    n7 = te["n7"]
    v = np.array([r.var(ddof=1) / len(r) for r in R])
    q = (te["avg"] - m) ** 2 - v
    J["one bad next piece (search by7, avg)"] = {nm: {"states": int(s.sum()), "share of squared error": float(q[s].sum() / q.sum()), "rmse": float(np.sqrt(max(q[s].mean(), 0))) if s.any() else None}
                                                 for nm, s in (("exactly one piece below half of the median", n7[:, 5] == 1), ("gap lowest to second lowest > .1", n7[:, 3] > .1), ("gap > .05", n7[:, 3] > .05), ("sd over the pieces > .05", n7[:, 2] > .05), ("sd < .01", n7[:, 2] < .01))}
    print(json.dumps(J["one bad next piece (search by7, avg)"], indent=1))
    np.savez(os.path.join(E.D, "fit2.npz"), **{k.replace("+", "-"): p for k, p in P.items()})
    json.dump(J, open(os.path.join(E.D, "fit2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
