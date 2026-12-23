"""Free check before expert iteration (docs/EXPERT_ITERATION_20261224.md): can numbers known at the root predict what the refinement finds?
Read only: results/m2/m6/refine-player2/log-P5-new-*-B.npz (every refined decision of player B on new undecided positions: up to 3 candidate first moves; per candidate the search
value with 128 leaves and 24 wide, the net value after the move, mean of 8 lines 2 moves on; the choice) and positions.npz (replay game of every position).
  target 1  the refinement plays another move than the base player (AUC)
  target 2  refined value of candidate 2 minus candidate 1 (R^2), and its sign (AUC)
Noise: at the first move the 16 games of a position meet the same decision with other lines, so the spread inside a position is the noise of 8 lines; a predictor that knew the true
difference (mean of the other 15 games) gives the ceiling. 5 folds by replay game; ridge models with one fixed setting and one small net (torch, 3 seeds, fixed setting).
    <python with torch (cpu)> expert_auc_check.py   -> results/expert-auc-check-20261224.json        3 threads, logical CPUs 16-31, below normal"""
import ctypes
import glob
import json
import os
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "3"
if sys.platform == "win32":
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes, k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_size_t], [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFFFF0000)
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
import numpy as np
import torch

torch.set_num_threads(3)
D = "results/m2/m6/refine-player2/"
LG = lambda x: np.log(np.clip(x, 1e-3, 1 - 1e-3) / (1 - np.clip(x, 1e-3, 1 - 1e-3)))  # noqa: E731


def auc(s, y):
    o = np.argsort(s, kind="stable")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    # ties: mean rank
    u, inv, c = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / c)[inv]
    n1 = y.sum()
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / max(n1 * (len(y) - n1), 1))


def ridge_fit(X, y, logistic, lam=3.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = np.c_[np.ones(len(X)), (X - mu) / sd]
    P = lam * np.eye(A.shape[1]); P[0, 0] = 0
    if not logistic:
        co = np.linalg.solve(A.T @ A + P, A.T @ y)
        return lambda Z: np.c_[np.ones(len(Z)), (Z - mu) / sd] @ co
    co = np.zeros(A.shape[1])
    for _ in range(30):
        q = 1 / (1 + np.exp(-A @ co))
        co = co + np.linalg.solve((A * (q * (1 - q) + 1e-9)[:, None]).T @ A + P, A.T @ (y - q) - P @ co)
    return lambda Z: np.c_[np.ones(len(Z)), (Z - mu) / sd] @ co


def mlp_fit(X, y, logistic, seed):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    x, t = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    for ep in range(30):
        for i in torch.randperm(len(x)).split(512):
            out = net(x[i])[:, 0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, t[i]) if logistic else torch.nn.functional.mse_loss(out, t[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda Z: net(torch.tensor((Z - mu) / sd, dtype=torch.float32))[:, 0].detach().numpy()


def oof(X, y, folds, logistic, kind):
    p = np.zeros(len(y))
    for f in range(5):
        tr, te = folds != f, folds == f
        p[te] = ridge_fit(X[tr], y[tr], logistic)(X[te]) if kind == "ridge" else np.mean([mlp_fit(X[tr], y[tr], logistic, s)(X[te]) for s in range(3)], 0)
    return p


def main():
    files = sorted(glob.glob(D + "log-P5-new-*-B.npz"))
    L = [np.load(f) for f in files]
    P = np.load(D + "positions.npz")
    pos = np.concatenate([z["first_position"][z["game"] // int(z["games_per_position"])] for z in L])
    Z = {k: np.concatenate([z[k] for z in L]) for k in ("move", "need", "shown", "v128", "v24", "net", "mean", "spread", "spin", "valid", "choice")}
    rg = P["game"][pos]
    folds = np.random.default_rng(20261224).permutation(int(P["game"].max()) + 1)[rg] % 5
    n = len(pos)
    J = {"files": [os.path.basename(f) for f in files], "decisions": n, "positions": int(len(np.unique(pos))), "replay games": int(len(np.unique(rg))),
         "choice: base move, candidate 2, candidate 3": [round(float((Z["choice"] == k).mean()), 4) for k in range(3)], "decisions with 3 candidates": round(float(Z["valid"][:, 2].mean()), 4)}
    v128, v24, net, mean = Z["v128"], Z["v24"], Z["net"], Z["mean"]
    has3 = Z["valid"][:, 2]
    d = lambda a, j: np.where(np.isnan(a[:, j]) | np.isnan(a[:, 0]), 0.0, LG(np.nan_to_num(a[:, j], nan=.5)) - LG(np.nan_to_num(a[:, 0], nan=.5)))  # noqa: E731
    base = [LG(Z["shown"]), LG(v128[:, 0]), LG(net[:, 0]), np.minimum(Z["move"], 20) / 10, has3 * 1.0, Z["spin"][:, 0] * 1.0] + [(Z["need"] == k) * 1.0 for k in range(1, 5)] + [np.isnan(v24[:, 0]) * 1.0]
    sets = {"search values (128 leaves)": base + [d(v128, 1), d(v128, 2)],
            "+ 24 wide": base + [d(v128, 1), d(v128, 2), d(v24, 1), d(v24, 2), np.isnan(v24[:, 1]) * 1.0, np.isnan(v24[:, 2]) * 1.0],
            "+ net value after the move, T-spin flags": base + [d(v128, 1), d(v128, 2), d(v24, 1), d(v24, 2), np.isnan(v24[:, 1]) * 1.0, np.isnan(v24[:, 2]) * 1.0, d(net, 1), d(net, 2), Z["spin"][:, 1] * 1.0, Z["spin"][:, 2] * 1.0,
                                                           LG(np.nan_to_num(net[:, 1], nan=.5)), LG(np.nan_to_num(v128[:, 1], nan=.5))]}
    # ---------- target 1: another move than the base player ----------
    y1 = (Z["choice"] != 0) * 1.0
    r = {"share": round(float(y1.mean()), 4), "search value difference alone (candidate 2 - 1), AUC": round(auc(d(v128, 1), y1), 4), "net value difference alone, AUC": round(auc(d(net, 1), y1), 4)}
    keep = {}
    for nm, F in sets.items():
        X = np.stack(F, 1)
        for kind in ("ridge", "net"):
            p = oof(X, y1, folds, True, kind)
            r[f"{nm}, {kind}: AUC"] = round(auc(p, y1), 4)
            keep[nm, kind] = p
    # by fold, for a spread of the best model
    best = keep["+ net value after the move, T-spin flags", "net"]
    r["best model, AUC per fold"] = [round(auc(best[folds == f], y1[folds == f]), 3) for f in range(5)]
    J["target 1: the refinement plays another move"] = r
    # ---------- target 2: refined difference candidate 2 - candidate 1 ----------
    dl = mean[:, 1] - mean[:, 0]
    y2 = (dl > 0) * 1.0
    r = {"mean, sd of the refined difference": [round(float(dl.mean()), 4), round(float(dl.std()), 4)], "sd of the search value difference (128 leaves)": round(float((v128[:, 1] - v128[:, 0]).std()), 4),
         "correlation refined difference with: search difference, net difference": [round(float(np.corrcoef(dl, v128[:, 1] - v128[:, 0])[0, 1]), 3), round(float(np.corrcoef(dl, net[:, 1] - net[:, 0])[0, 1]), 3)]}
    for nm, F in sets.items():
        X = np.stack(F, 1)
        for kind in ("ridge", "net"):
            p = oof(X, dl, folds, False, kind)
            r[f"{nm}, {kind}: R^2, AUC of the sign"] = [round(float(1 - ((p - dl) ** 2).mean() / dl.var()), 4), round(auc(p, y2), 4)]
            keep["reg", nm, kind] = p
    J["target 2: refined value of candidate 2 minus candidate 1"] = r
    # ---------- noise: first moves, 16 games of a position ----------
    m0 = Z["move"] == 0
    p0, d0, c0 = pos[m0], dl[m0], y1[m0]
    u, inv, cnt = np.unique(p0, return_inverse=True, return_counts=True)
    full = cnt[inv] >= 8
    s, ss = np.bincount(inv, d0), np.bincount(inv, d0 ** 2)
    mu = s / cnt
    within = float(((ss - cnt * mu ** 2)[cnt >= 8]).sum() / (cnt[cnt >= 8] - 1).sum())
    between = float(mu[cnt >= 8].var() - within / np.mean(cnt[cnt >= 8]))
    loo = (s[inv] - d0) / np.maximum(cnt[inv] - 1, 1)                                   # mean of the other games: knows the true difference, not this game's lines
    cs = np.bincount(inv, c0)
    loo_c = (cs[inv] - c0) / np.maximum(cnt[inv] - 1, 1)
    N = {"first-move decisions": int(m0.sum()), "positions": int(len(u)), "noise variance of the refined difference (8 lines)": round(within, 6), "noise sd": round(within ** .5, 4), "variance of the true difference between positions": round(between, 5),
         "share of the variance that is not noise (ceiling of R^2)": round(between / (between + within), 4),
         "ceiling AUC of the sign (mean of the other games as predictor)": round(auc(loo[full], (d0[full] > 0) * 1.0), 4), "ceiling AUC of target 1 (share of the other games)": round(auc(loo_c[full], c0[full]), 4),
         "same position, two games: same choice": round(float(np.mean([(lambda x: (np.sum(x) * (np.sum(x) - 1) + np.sum(1 - x) * (np.sum(1 - x) - 1)) / (len(x) * (len(x) - 1)))(c0[inv == k]) for k in range(len(u)) if cnt[k] >= 8])), 4)}
    for nm in ("+ net value after the move, T-spin flags",):
        for kind in ("ridge", "net"):
            N[f"models at the first move, {kind}: AUC target 1, R^2 and sign AUC target 2"] = [round(auc(keep[nm, kind][m0], c0), 4), round(float(1 - ((keep['reg', nm, kind][m0] - d0) ** 2).mean() / d0.var()), 4), round(auc(keep["reg", nm, kind][m0], (d0 > 0) * 1.0), 4)]
    J["noise ceiling at the first move"] = N
    # ---------- how much of the played gain sits in the changes: by size of the refined margin ----------
    ch = Z["choice"] != 0
    best_other = np.nanmax(np.where(Z["valid"][:, 1:], mean[:, 1:], -1), 1) - mean[:, 0]
    J["changed decisions: refined margin over the base move, quartiles"] = [round(float(x), 4) for x in np.percentile(best_other[ch], [25, 50, 75])]
    J["changed decisions with margin > 2 noise sd (.037)"] = round(float((best_other[ch] > 2 * within ** .5).mean()), 4)
    J["sum of the margins of the changed decisions per game"] = round(float(best_other[ch].sum() / (len(np.unique(pos)) * 16)), 4)
    json.dump(J, open("results/expert-auc-check-20261224.json", "w", newline="\n"), indent=1)
    print(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
