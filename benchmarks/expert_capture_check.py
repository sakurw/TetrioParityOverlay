"""Addition to expert_auc_check.py: if a player chose between candidate 1 (base move) and candidate 2 by a root-side prediction of the refined difference instead of the lines,
how much of the refined margin would it keep? (ridge regression, 5 folds by replay game; margins are refined means, so this is the share of what the refinement sees, not of won games)
    <python with numpy> expert_capture_check.py  -> results/expert-capture-check-20261224.json"""
import glob
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

sys.argv = sys.argv[:1]
D = "results/m2/m6/refine-player2/"
LG = lambda x: np.log(np.clip(x, 1e-3, 1 - 1e-3) / (1 - np.clip(x, 1e-3, 1 - 1e-3)))  # noqa: E731
L = [np.load(f) for f in sorted(glob.glob(D + "log-P5-new-*-B.npz"))]
P = np.load(D + "positions.npz")
pos = np.concatenate([z["first_position"][z["game"] // int(z["games_per_position"])] for z in L])
Z = {k: np.concatenate([z[k] for z in L]) for k in ("move", "need", "shown", "v128", "v24", "net", "mean", "spin", "valid")}
rg = P["game"][pos]
folds = np.random.default_rng(20261224).permutation(int(P["game"].max()) + 1)[rg] % 5
v128, v24, net, mean = Z["v128"], Z["v24"], Z["net"], Z["mean"]
d = lambda a, j: np.where(np.isnan(a[:, j]) | np.isnan(a[:, 0]), 0.0, LG(np.nan_to_num(a[:, j], nan=.5)) - LG(np.nan_to_num(a[:, 0], nan=.5)))  # noqa: E731
X = np.stack([LG(Z["shown"]), LG(v128[:, 0]), LG(net[:, 0]), np.minimum(Z["move"], 20) / 10, Z["spin"][:, 0] * 1.0, Z["spin"][:, 1] * 1.0] + [(Z["need"] == k) * 1.0 for k in range(1, 5)] +
             [d(v128, 1), d(v24, 1), np.isnan(v24[:, 1]) * 1.0, np.isnan(v24[:, 0]) * 1.0, d(net, 1), LG(net[:, 1]), LG(v128[:, 1])], 1)
dl = mean[:, 1] - mean[:, 0]
p = np.zeros(len(dl))
for f in range(5):
    tr = folds != f
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    A = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]
    co = np.linalg.solve(A.T @ A + 3 * np.eye(A.shape[1]), A.T @ dl[tr])
    p[~tr] = np.c_[np.ones((~tr).sum()), (X[~tr] - mu) / sd] @ co
games = len(np.unique(pos)) * 16
oracle, model = np.maximum(dl, 0).sum() / games, (dl * (p > 0)).sum() / games
sv = (dl * (v128[:, 1] > v128[:, 0])).sum() / games
netpick = (dl * (net[:, 1] > net[:, 0])).sum() / games
J = {"decisions": len(dl), "games": games, "refined margin per game if the lines choose between candidates 1 and 2": round(float(oracle), 4), "if the ridge prediction chooses": round(float(model), 4),
     "share kept": round(float(model / oracle), 3), "predicted switches: share of decisions, share of them that the lines confirm": [round(float((p > 0).mean()), 4), round(float((dl[p > 0] > 0).mean()), 3) if (p > 0).any() else None],
     "if the net value after the move chooses (no search)": round(float(netpick), 4), "lines switch in": round(float((dl > 0).mean()), 4)}
json.dump(J, open("results/expert-capture-check-20261224.json", "w", newline="\n"), indent=1)
print(json.dumps(J, indent=1))
