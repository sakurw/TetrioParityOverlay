"""Error anatomy: paired tests of the inputs, search width of the player, and the merged result file (CPU).
Reads the parts written by the other error_anatomy_*.py scripts; writes benchmarks/results/error-anatomy-20261222.json."""
import json
import os

import numpy as np

import error_anatomy as E
import error_anatomy_fit as F
import error_anatomy_fit2 as F2
import error_anatomy_report as Rp

N = 1500


def main():
    G = {"run9": F.per_state(("test", "more")), "avg": F.per_state(("pavg",)), "run10": F.per_state(("p10",)), "run9 256:5": F.per_state(("p9wide",))}
    ms = lambda R: (np.array([r.mean() if len(r) else np.nan for r in R]), np.array([r.var(ddof=1) / len(r) if len(r) > 2 else np.nan for r in R]))  # noqa: E731
    T = {k: ms(R) for k, R in G.items()}
    w = np.load(os.path.join(E.D, "wait.npz"))
    tr, te = F2.tables()
    n = len(tr["t"])
    s = lambda k: F.SHAPE.index(k)  # noqa: E731
    for d, sl in ((tr, slice(0, n)), (te, slice(n, None))):
        d["x_wait"] = np.stack([w["p_next"][sl], w["wait_max"][sl], w["mean_wait"][sl], (w["wait_max"] - w["mean_wait"])[sl]], 1).astype(np.float32)
        d["x_waitall"] = np.concatenate([w["ok"][sl], w["alive"][sl]], 1).astype(np.float32)
        d["x_room"] = d["shape"][:, [s("filled"), s("open_room"), s("need_pieces_to_T_need")]]
    F.inputs = F2.inputs
    P = {"avg 24:5": te["avg"], "avg 64:5": te["avg64"]}
    for sets in (["self"], ["self", "wait"], ["self", "room"], ["self", "room", "wait"], ["self", "layers"], ["self", "layers", "wait", "waitall"], ["self", "64"], ["self", "64", "layers"], ["self", "7", "layers"], ["self", "7", "layers", "wait", "waitall"]):
        (p,), _ = F.fit(tr, [te], sets, base="avg", seeds=8, epochs=12, w=128)
        P["+".join(sets)] = p.astype(np.float64)
    b = np.random.default_rng(2).integers(0, N, (4000, N))
    gid = np.unique(Rp.groups(), return_inverse=True)[1]                    # games resampled whole
    cnt = np.stack([np.bincount(x, minlength=gid.max() + 1) for x in np.random.default_rng(3).integers(0, gid.max() + 1, (2000, gid.max() + 1))])[:, gid]
    out = {}
    for ref in ("run9", "run10", "avg"):
        m, v = T[ref]
        q = {k: (p - m) ** 2 - v for k, p in P.items()}
        rm = {k: round(float(np.sqrt(max(x.mean(), 0))), 4) for k, x in q.items()}
        pair = {}
        for x, y in (("self", "avg 24:5"), ("self+wait", "self"), ("self+room", "self"), ("self+room+wait", "self+room"), ("self+layers", "self"), ("self+layers+wait+waitall", "self+layers"), ("self+64", "self"), ("self+64+layers", "self"), ("self+7+layers", "self"), ("self+7+layers+wait+waitall", "self+7+layers"), ("avg 64:5", "avg 24:5")):
            r = [np.sqrt(np.maximum((cnt * q[k]).sum(1) / cnt.sum(1), 0)) for k in (x, y)]
            pair[f"{x} - {y}"] = [round(rm[x] - rm[y], 4)] + [round(float(z), 4) for z in np.quantile(r[0] - r[1], [.025, .975])]
        out[ref] = {"rmse": rm, "difference of the rmse [value, 95% interval over games]": pair}
    J = json.load(open(os.path.join(E.HERE, "results", "error-anatomy-20261222.json")))
    J["paired tests of the inputs (trained on run9 games)"] = out
    wo, ra = np.load(os.path.join(E.D, "worst.npy")), np.load(os.path.join(E.D, "random.npy"))
    A = {}
    for nm, i in (("150 worst", wo), ("150 random others", ra)):
        A[nm] = {k: {"played": round(float(T[k][0][i].mean()), 3), "se": round(float(np.sqrt(np.nansum(T[k][1][i])) / len(i)), 3), "rms difference to run9": round(float(np.sqrt(max(((T[k][0] - T["run9"][0]) ** 2 - T[k][1] - T["run9"][1])[i].mean(), 0))), 3) if k != "run9" else 0} for k in T}
    J["players on the same states"] = A
    # does the waiting room say more about the size of the error than the value does
    m, v = T["run9"]
    sq = (te["avg"] - m) ** 2 - v
    va = te["avg"]
    X = {"value": np.stack([va, va * (1 - va)], 1)}
    X["value + waiting"] = np.concatenate([X["value"], te["x_wait"]], 1)
    X["value + filled, room"] = np.concatenate([X["value"], te["x_room"]], 1)
    J["size of the error, held out (avg 24:5)"] = {}
    for k, x in X.items():
        p, _ = Rp.folds(x, sq, gid, [f"f{i}" for i in range(x.shape[1])])
        t = np.argsort(-p)[:150]
        J["size of the error, held out (avg 24:5)"][k] = {"corr": round(float(np.corrcoef(p, sq)[0, 1]), 3), "share of squared error in the 10% predicted worst": round(float(sq[t].sum() / sq.sum()), 3)}
    J["correction nets, inputs of the board (base: run9 8:3+64:5)"] = json.load(open(os.path.join(E.D, "fit.json")))
    J["correction nets, search inputs (base: avg 24:5)"] = json.load(open(os.path.join(E.D, "fit2.json")))
    J["players and look-ahead"] = json.load(open(os.path.join(E.D, "players.json")))
    J.pop("correction nets", None)
    json.dump(J, open(os.path.join(E.HERE, "results", "error-anatomy-20261222.json"), "w"), indent=1)
    for k in ("paired tests of the inputs (trained on run9 games)", "players on the same states", "size of the error, held out (avg 24:5)"):
        print(json.dumps(J[k], indent=1))


if __name__ == "__main__":
    main()
