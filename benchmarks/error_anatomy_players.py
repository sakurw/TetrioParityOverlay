"""Error anatomy: how much of the "error" depends on who plays (CPU). Players on the same 1,500 test states:
run9 (beam 8:3 then 64:5), run10 and avg (same beam). best = per state the player that won more in one half of the games, scored on the
other half (unbiased for a player that exists, so still a lower bound of the optimum). Also: waiting features, look-ahead by play."""
import json
import os

import numpy as np

import error_anatomy as E
import error_anatomy_fit as F
import error_anatomy_fit2 as F2

N = 1500
rng = np.random.default_rng(0)
B = rng.integers(0, N, (1000, N))


def sc(p, m, v):
    """bias, rmse without noise, standard error."""
    q = (p - m) ** 2 - v
    f = lambda i: float(np.sqrt(max(q[i].mean(), 0)))  # noqa: E731
    return {"bias": round(float((p - m).mean()), 4), "rmse": round(f(np.arange(len(p))), 4), "se": round(float(np.std([f(i) for i in B])) if len(p) == N else 0, 4)}


def main():
    G = {"run9": F.per_state(("test", "more")), "avg": F.per_state(("pavg",)), "run10": F.per_state(("p10",))}
    ms = lambda R: (np.array([r.mean() for r in R]), np.array([r.var(ddof=1) / len(r) for r in R]))  # noqa: E731
    T = {k: ms(R) for k, R in G.items()}
    H = {k: [ms([r[h::2] for r in R]) for h in (0, 1)] for k, R in G.items()}
    names = list(G)
    best_m, best_v, pick = [], [], []
    for h in (0, 1):
        c = np.argmax(np.stack([H[k][h][0] for k in names]), 0)
        pick.append(c)
        best_m.append(np.stack([H[k][1 - h][0] for k in names])[c, np.arange(N)])
        best_v.append(np.stack([H[k][1 - h][1] for k in names])[c, np.arange(N)])
    T["best of 3"] = ((best_m[0] + best_m[1]) / 2, (best_v[0] + best_v[1]) / 4)
    # the noise of "best" (two halves, each scored on games it was not chosen with; independent only when the players differ, so v is approximate)
    J = {"games": {k: int(sum(map(len, R))) for k, R in G.items()}, "played": {k: round(float(t[0].mean()), 4) for k, t in T.items()}}
    J["true difference between players, rms over states"] = {f"{a} - {b}": {"mean": round(float((T[a][0] - T[b][0]).mean()), 4), "rms": round(float(np.sqrt(max(((T[a][0] - T[b][0]) ** 2 - T[a][1] - T[b][1]).mean(), 0))), 4)} for a, b in (("run9", "avg"), ("run9", "run10"), ("run10", "avg"), ("best of 3", "run9"), ("best of 3", "avg"))}
    q = dict(np.load(os.path.join(E.D, "search.npz")))
    V = {k: q[k][-N:].astype(np.float64) for k in ("run9", "run10", "avg", "avg_64")}
    V["mean of run9, run10, avg"] = (V["run9"] + V["run10"] + V["avg"]) / 3
    V["max of run9, run10, avg"] = np.maximum(np.maximum(V["run9"], V["run10"]), V["avg"])
    V["avg + mirror"] = (V["avg"] + q["avg_mirror"][-N:]) / 2
    V["avg, every next piece (mean7)"] = np.nanmean(q["avg_by7"][-N:], 1).astype(np.float64)
    J["values against each player"] = {k: {t: sc(v, *T[t]) for t in T} for k, v in V.items()}
    # share of the squared error that the choice of the player explains
    e = {t: (V["avg"] - T[t][0]) for t in names}
    J["cov of the errors of avg 24:5 against run9 and run10 players"] = round(float(np.sqrt(max((e["run9"] * e["run10"]).mean(), 0))), 4)
    J["states where the players differ by > .15 (3 se)"] = {}
    d = np.abs(T["run9"][0] - T["avg"][0])
    s = (d > .15) & (d > 3 * np.sqrt(T["run9"][1] + T["avg"][1]))
    qq = (V["avg"] - T["run9"][0]) ** 2 - T["run9"][1]
    J["states where the players differ by > .15 (3 se)"] = {"states": int(s.sum()), "share of the squared error of avg against the run9 player": round(float(qq[s].sum() / qq.sum()), 3)}
    # the 150 worst states of run10 24:5 (chosen on other games): players disagree, or all agree and the value is wrong
    A4 = {k: ms([R[j] for j in np.load(os.path.join(E.D, "worst.npy"))]) for k, R in (G | {"run9 256:5": F.per_state(("p9wide",))}).items() if min(len(R[j]) for j in np.load(os.path.join(E.D, "worst.npy"))) > 2}
    M4, S4 = np.stack([x[0] for x in A4.values()]), np.sqrt(np.stack([x[1] for x in A4.values()]))
    hi_, lo_ = M4.argmax(0), M4.argmin(0)
    c = np.arange(M4.shape[1])
    gap, gse = M4[hi_, c] - M4[lo_, c], np.sqrt(S4[hi_, c] ** 2 + S4[lo_, c] ** 2)
    split = (gap > .2) & (gap > 3 * gse)
    vv = V["avg"][np.load(os.path.join(E.D, "worst.npy"))]
    mid = M4.mean(0)
    J["worst 150"] = {"players": list(A4), "players split (gap > .2 and > 3 se)": int(split.sum()), "avg value inside the range of the players when split": int((split & (vv <= M4.max(0) + .1) & (vv >= M4.min(0) - .1)).sum()),
                      "no split, value too high by > .1": int((~split & (vv - mid > .1)).sum()), "no split, value too low by > .1": int((~split & (vv - mid < -.1)).sum()), "no split, within .1": int((~split & (np.abs(vv - mid) <= .1)).sum())}
    fit = dict(np.load(os.path.join(E.D, "fit2.npz")))
    J["corrections (trained on run9 games) against each player"] = {k: {t: sc(p.astype(np.float64), *T[t]) for t in T} for k, p in fit.items()}
    # waiting for the next unseen T
    w = np.load(os.path.join(E.D, "wait.npz"))
    tr, te = F2.tables()
    n = len(tr["t"])
    for dd, sl in ((tr, slice(0, n)), (te, slice(n, None))):
        dd["x_wait"] = np.concatenate([w["p_next"][sl][:, None], w["wait_max"][sl][:, None], w["mean_wait"][sl][:, None], (w["wait_max"] - w["mean_wait"])[sl][:, None]], 1).astype(np.float32)
        dd["x_waitall"] = np.concatenate([w["ok"][sl], w["alive"][sl]], 1).astype(np.float32)
        dd["x_bag"] = np.concatenate([w["L"][sl][:, None], w["has"][sl][:, None], w["mean_wait"][sl][:, None], np.eye(8)[np.minimum(dd["shape"][:, F.SHAPE.index("t1")].astype(int), 7)], np.eye(8)[np.minimum(dd["shape"][:, F.SHAPE.index("t2")].astype(int), 7)], dd["shape"][:, [F.SHAPE.index("t_visible")]]], 1).astype(np.float32)
    m9, v9 = T["run9"]
    ee, sq = V["avg"] - m9, (V["avg"] - m9) ** 2 - v9
    W = {"p_next": w["p_next"][-N:], "wait_max": w["wait_max"][-N:], "wait_max - mean wait for T": (w["wait_max"] - w["mean_wait"])[-N:], "mean wait for T": w["mean_wait"][-N:], "pieces left in the bag": w["L"][-N:].astype(float)}
    J["waiting"] = {}
    for k, x in W.items():
        c = np.quantile(x, [.2, .4, .6, .8])
        b = np.digitize(x, np.unique(c))
        J["waiting"][k] = {"corr with result": round(float(np.corrcoef(x, m9)[0, 1]), 3), "corr with squared error": round(float(np.corrcoef(x, sq)[0, 1]), 3), "corr with error": round(float(np.corrcoef(x, ee)[0, 1]), 3),
                           "bins [low, high, states, rmse, bias, result]": [[round(float(x[b == i].min()), 2), round(float(x[b == i].max()), 2), int((b == i).sum()), round(float(np.sqrt(max(sq[b == i].mean(), 0))), 3), round(float(ee[b == i].mean()), 3), round(float(m9[b == i].mean()), 3)] for i in np.unique(b)]}
    F.inputs = F2.inputs
    for sets in (["self"], ["self", "bag"], ["self", "wait"], ["self", "bag", "wait", "waitall"], ["self", "7", "layers"], ["self", "7", "layers", "bag", "wait", "waitall"]):
        (p,), val = F.fit(tr, [te], sets, base="avg", seeds=5, epochs=12, w=128)
        J.setdefault("corrections with waiting inputs", {})["+".join(sets)] = {t: sc(p.astype(np.float64), *T[t]) for t in T} | {"val": round(val, 5)}
        print("+".join(sets), J["corrections with waiting inputs"]["+".join(sets)], flush=True)
    # value after k moves of the same player, averaged over half of the games, against the results of the other half
    J["value after k moves (mean over games of one half) against the result of the other half"] = {}
    for tag, nm, ids in (("more", "run9", np.load(os.path.join(E.D, "more.npy"))), ("pavg-6", "avg", np.arange(N))):
        rows = [[] for _ in range(N)]
        for f in sorted(os.listdir(E.D)):
            if f.startswith(tag) and f.endswith(".npz") and "tmp" not in f and not f.startswith("more.npy"):
                z = np.load(os.path.join(E.D, f))
                v = np.full((len(z["y"]), 13), np.nan)
                t, g = z["p_t"].astype(int), z["p_game"]
                i = t < 13
                v[g[i], t[i]] = z["p_v"][i]
                won = z["spins"] >= 5
                for k in range(1, 13):
                    x = np.isnan(v[:, k])
                    v[x, k] = won[x]
                for s_, y, x in zip(z["state"], z["y"][:, 4], v):
                    rows[s_].append(np.r_[y, x])
        o = {}
        for k in range(0, 13, 1):
            q2, bi = [], []
            for j in ids:
                a = np.array(rows[j])
                for h in (0, 1):
                    p, y = a[h::2, 1 + k], a[1 - h::2, 0]
                    q2.append((p.mean() - y.mean()) ** 2 - y.var(ddof=1) / len(y) - (p.var(ddof=1) / len(p)))
                    bi.append(p.mean() - y.mean())
            o[k] = {"rmse": round(float(np.sqrt(max(np.mean(q2), 0))), 4), "bias": round(float(np.mean(bi)), 4)}
        J["value after k moves (mean over games of one half) against the result of the other half"][nm + (" (150 worst + 150 random)" if nm == "run9" else " (all)")] = o
    json.dump(J, open(os.path.join(E.D, "players.json"), "w"), indent=1)
    print(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
