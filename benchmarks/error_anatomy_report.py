"""Error anatomy: noise against error, what the bad states share, where on the way the error arises (CPU).
Writes benchmarks/results/error-anatomy-20261222.json (parts from fit.json are added when present). No replay identities are stored."""
import json
import os

import numpy as np
import torch

import error_anatomy as E
import error_anatomy_fit as F
from error_anatomy_feat import MOVE, SHAPE

N = 1500
rng = np.random.default_rng(0)


def groups():
    """Game number of every test state (in memory only; the split of make_real in m6_netstudy_data.py)."""
    P, ids, key = "ijlostz", {}, {}
    for line in open(os.path.join(E.HERE, "results", "m2", "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        g = ids.setdefault(e["id"], len(ids))
        if len(e["next"]) < 5:
            continue
        r = (list(e["rows"]) + [0] * 20)[:20]
        key.setdefault((tuple(r), 7 if e["hold"] is None else P.index(e["hold"]), P.index(e["cur"]), *[P.index(c) for c in e["next"][:5]]), g)
    S = E.test_states()
    return np.array([key[(tuple(S["rows"][i].tolist()), int(S["hold"][i]), *S["win"][i].tolist())] for i in range(N)])


# ------------------------------------------------ trees ------------------------------------------------
def tree(X, y, names, w=None, depth=3, leaf=60):
    """Regression tree (least squares). Returns nested dict."""
    node = {"n": len(y), "mean": float(y.mean())}
    if depth == 0 or len(y) < 2 * leaf:
        return node
    best = (0, None)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        x, c = X[o, j], np.cumsum(y[o])
        k = np.arange(1, len(y))
        ok = (x[1:] > x[:-1] + 1e-9) & (k >= leaf) & (len(y) - k >= leaf)
        if ok.any():
            g = np.where(ok, c[:-1] ** 2 / k + (c[-1] - c[:-1]) ** 2 / (len(y) - k) - c[-1] ** 2 / len(y), -1)
            i = g.argmax()
            if g[i] > best[0]:
                best = (g[i], j, (x[i] + x[i + 1]) / 2)
    if best[1] is None:
        return node
    s = X[:, best[1]] <= best[2]
    return node | {"split": names[best[1]], "at": float(best[2]), "le": tree(X[s], y[s], names, None, depth - 1, leaf), "gt": tree(X[~s], y[~s], names, None, depth - 1, leaf)}


def run(t, X, names):
    out = np.empty(len(X))
    for i, x in enumerate(X):
        n = t
        while "split" in n:
            n = n["le"] if x[names.index(n["split"])] <= n["at"] else n["gt"]
        out[i] = n["mean"]
    return out


def forest(X, y, Xt, names, trees=200, depth=5, leaf=20):
    p, imp = np.zeros(len(Xt)), {}
    for _ in range(trees):
        b = rng.integers(0, len(y), len(y))
        c = np.sort(rng.choice(X.shape[1], min(X.shape[1], max(3, X.shape[1] // 3)), replace=False))
        nm = [names[j] for j in c]
        t = tree(X[b][:, c], y[b], nm, None, depth, leaf)
        p += run(t, Xt[:, c], nm) / trees
        q = [t]
        while q:
            n = q.pop()
            if "split" in n:
                imp[n["split"]] = imp.get(n["split"], 0) + n["n"]
                q += [n["le"], n["gt"]]
    return p, imp


def folds(X, y, gid, names):
    """Cross-validated forest, games never shared between folds. Returns out-of-fold prediction and split counts."""
    f = rng.permutation(gid.max() + 1)[gid] % 5
    p, imp = np.zeros(len(y)), {}
    for k in range(5):
        p[f == k], i = forest(X[f != k], y[f != k], X[f == k], names)
        for a, b in i.items():
            imp[a] = imp.get(a, 0) + b
    s = sum(imp.values()) or 1
    return p, {k: round(v / s, 3) for k, v in sorted(imp.items(), key=lambda t: -t[1])[:15]}


def main():
    s = torch.load(os.path.join(E.X, "exact", "scat.pt"), map_location="cpu", weights_only=False)
    cal = torch.load(os.path.join(E.X, "exact", "cal-truth.pt"), map_location="cpu", weights_only=False)[5].numpy()
    raw = F.per_state(("test",))
    more = F.per_state(("more",))
    allr = [np.r_[a, b] for a, b in zip(raw, more)]
    m = np.array([r.mean() for r in allr])
    v = np.array([r.var(ddof=1) / len(r) for r in allr])
    J = {"states": N, "games": int(sum(map(len, allr))), "truth": "result of run9 final, beam 8:3 then 64:5 below .99, minus the control sum (unbiased for this player, a lower bound of the optimum)"}
    x = dict(np.load(os.path.join(E.D, "extra.npz")))
    pred = {"run9 24:5": x["run9_v"], "run10 24:5": x["run10_v"], "mean run9 run10 24:5": (x["run9_v"] + x["run10_v"]) / 2,
            "run9 24:5 + mirror": ((s[("run9", "24:5", 5)] + s[("run9", "24:5 mirror", 5)]) / 2).numpy(), "run10 24:5 + mirror": ((s[("run10", "24:5", 5)] + s[("run10", "24:5 mirror", 5)]) / 2).numpy(),
            "run10 64:5": s[("run10", "64:5", 5)].numpy(), "run10 256:5": s[("run10", "256:5", 5)].numpy(), "run9 net alone": x["run9_U"], "run10 net alone": x["run10_U"]}
    for k in ("roll4", "roll8"):
        if ("run10", k, 5) in s:
            pred["run10 " + k + " x16 (16:3 player, then 24:5)"] = s[("run10", k, 5)].mean(1).numpy()
    J["noise"] = {"raw variance of one game": float(np.mean([cal[i].var(ddof=1) for i in range(N)])), "variance with control sum": float(np.mean([r.var(ddof=1) for r in raw])),
                  "mean se per state": float(np.sqrt(v).mean()), "rmse of a perfect value against 8 raw games": float(np.sqrt(np.mean(cal.var(1, ddof=1) / 8))), "raw 8-game mean": float(cal.mean()), "control-sum mean": float(m.mean())}
    J["values"] = {k: F.score(p, allr) for k, p in pred.items()}
    half = [(r[::2].mean(), r[1::2].mean()) for r in allr]
    A, B = np.array(half).T
    J["concentration"] = {}
    for nm in ("run9 24:5", "run10 24:5"):
        p = pred[nm]
        q = ((p - A) * (p - B))
        conc = {}
        for share in (.05, .1, .2, .5):
            k = int(share * N)
            a, b = np.argsort(-np.abs(p - A))[:k], np.argsort(-np.abs(p - B))[:k]
            conc[str(share)] = round(float((((p - B) ** 2)[a].sum() + ((p - A) ** 2)[b].sum() - (np.array([r[1::2].var(ddof=1) / len(r[1::2]) for r in allr])[a].sum() + np.array([r[::2].var(ddof=1) / len(r[::2]) for r in allr])[b].sum())) / 2 / q.sum()), 3)
        J["concentration"][nm] = {"share of squared error in the worst states (chosen on one half of the games, measured on the other)": conc, "mean product of the halves": float(q.mean())}
    w, r_ = np.load(os.path.join(E.D, "worst.npy")), np.load(os.path.join(E.D, "random.npy"))
    nm_ = "run10 24:5"
    J["worst150_new_games"] = {t: F.score(pred[nm_][i], [more[j] for j in i]) | {"too high by > .1": int((pred[nm_][i] - np.array([more[j].mean() for j in i]) > .1).sum()), "too low by > .1": int((pred[nm_][i] - np.array([more[j].mean() for j in i]) < -.1).sum()),
                                                                              "mean se": float(np.mean([more[j].std(ddof=1) / len(more[j]) ** .5 for j in i]))} for t, i in (("worst", w), ("random of the rest", r_))}
    # features of the start positions
    z = F.load("test")
    i0 = np.nonzero(z["t"] == 0)[0]
    _, k = np.unique(z["state"][i0], return_index=True)
    i0 = i0[k]
    sh, mv = z["shape"][i0], z["move"][i0]
    net = {"value": x["run10_v"], "value(1-value)": x["run10_v"] * (1 - x["run10_v"]), "|run9 - run10|": np.abs(x["run9_v"] - x["run10_v"]), "|search - net alone|": np.abs(x["run10_v"] - x["run10_U"]),
           "|one backup - net|": np.abs(x["run10_TW"] - x["run10_W"]), "one backup - net": x["run10_TW"] - x["run10_W"], "sd over 6th piece": x["run10_sd6"], "sd over 7th piece": x["run10_sd7"],
           "|mirror difference|": np.abs((s[("run10", "24:5", 5)] - s[("run10", "24:5 mirror", 5)]).numpy()), "gap to second move": x["run10_U"] - x["run10_second"], "64:5 - 24:5": (s[("run10", "64:5", 5)] - s[("run10", "24:5", 5)]).numpy()}
    XN = np.stack(list(net.values()), 1)
    X, names = np.concatenate([sh, mv, XN], 1), SHAPE + MOVE + list(net)
    ns = len(SHAPE) + len(MOVE)
    gid = np.unique(groups(), return_inverse=True)[1]
    J["test games"] = int(gid.max() + 1)
    p10 = pred["run10 24:5"]
    e, sq = p10 - m, (p10 - m) ** 2 - v
    J["bins"] = {}
    for j, nme in enumerate(names):
        c = X[:, j]
        qs = np.unique(np.quantile(c, [0, .2, .4, .6, .8, 1]))
        if len(qs) < 3:
            qs = np.unique(c)
        b = np.clip(np.searchsorted(qs, c, "right") - 1, 0, max(len(qs) - 2, 0)) if len(qs) > 2 else (c > qs[0]).astype(int)
        J["bins"][nme] = {"rows": [[round(float(c[b == t].min()), 3), round(float(c[b == t].max()), 3), int((b == t).sum()), round(float(np.sqrt(max(sq[b == t].mean(), 0))), 3), round(float(e[b == t].mean()), 3)] for t in range(b.max() + 1) if (b == t).any()],
                          "corr with squared error": round(float(np.corrcoef(c, sq)[0, 1]) if c.std() > 0 else 0, 3), "corr with error": round(float(np.corrcoef(c, e)[0, 1]) if c.std() > 0 else 0, 3)}
    J["tree squared error"] = tree(X, sq, names)
    J["tree signed error"] = tree(X, e, names)
    J["held out"] = {}
    ceil_sq = float(np.mean((p10 - A) * (p10 - B)))
    for lab, cols in (("value(1-value) only", [ns + 1]), ("board and move features", range(ns)), ("net disagreement features", range(ns, len(names))), ("all", range(len(names)))):
        cols = list(cols)
        nm = [names[c] for c in cols]
        q, imp = folds(X[:, cols], sq, gid, nm)
        d, imd = folds(X[:, cols], e, gid, nm)
        t = np.argsort(-q)[:150]
        J["held out"][lab] = {"corr with squared error": round(float(np.corrcoef(q, sq)[0, 1]), 3), "share of squared error in the 10% predicted worst": round(float(sq[t].sum() / sq.sum()), 3),
                              "rmse after subtracting the predicted error": round(float(np.sqrt(max((((e - d) ** 2) - v).mean(), 0))), 4), "rmse before": round(float(np.sqrt(sq.mean())), 4), "splits squared": imp, "splits signed": imd}
    J["concentration"]["model-free ceiling: mean squared error"] = ceil_sq
    # where on the way the error of run9 arises: result = U_0 + sum of (M_t - U_t)
    u, mm, t, nd, g = z["u"], z["m"], z["t"], z["need"], z["game"]
    d = mm - u
    J["one-step errors"] = {"mean": float(d.mean()), "rms": float(np.sqrt((d ** 2).mean())), "share of positions with |d| > .02": float((np.abs(d) > .02).mean()), "share of sum d^2 in them": float((d ** 2)[np.abs(d) > .02].sum() / (d ** 2).sum()),
                            "share of |d| sum by move number 0-4 / 5-9 / 10-19 / 20+": [round(float(np.abs(d)[(t >= a) & (t < b)].sum() / np.abs(d).sum()), 3) for a, b in ((0, 5), (5, 10), (10, 20), (20, 999))]}
    fx, fn = np.concatenate([z["shape"], z["move"]], 1), SHAPE + MOVE
    i = rng.choice(len(d), min(200000, len(d)), replace=False)
    J["tree one-step squared error"] = tree(fx[i], (d ** 2)[i], fn, None, 4, 1000)
    J["tree one-step signed error"] = tree(fx[i], d[i], fn, None, 4, 1000)
    J["one-step bins"] = {}
    for f in ("min_h", "max_h", "open_room", "holes", "slot_covered", "t1", "t2", "bag_left_after5", "now_n", "makers", "keepers", "dead_pieces", "second_any", "hold_T"):
        c = fx[:, fn.index(f)]
        J["one-step bins"][f] = [[float(a), int((c == a).sum()), round(float(d[c == a].mean()), 4), round(float(np.sqrt((d[c == a] ** 2).mean())), 4), round(float((d[c == a] ** 2).sum() / (d ** 2).sum()), 3)] for a in np.unique(c) if (c == a).sum() > 500]
    fj = os.path.join(E.D, "fit.json")
    if os.path.exists(fj):
        J["correction nets"] = json.load(open(fj))
    np.savez(os.path.join(E.D, "scored.npz"), m=m, se=np.sqrt(v), n=np.array([len(r) for r in allr]), run10=p10, run9=pred["run9 24:5"], X=X, gid=gid)
    json.dump(J, open(os.path.join(E.HERE, "results", "error-anatomy-20261222.json"), "w"), indent=1)
    for k in ("noise", "values", "concentration", "worst150_new_games", "held out", "one-step errors"):
        print(k, json.dumps(J[k], indent=1))


if __name__ == "__main__":
    main()
