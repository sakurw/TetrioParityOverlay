"""CPU checks for docs/STRONGER_PLAYER_PLAN_20261223.md, parts 1 and 2 (existing files only).
  a. refined player against run15 on the positions played so far (results/m2/m6/refine-player/P5-*.npz, same positions and pieces): where is the gain, how concentrated,
     and is it related to anything known at the root (shown value, spread of the look-ahead values, gap to the second first move)?
  b. how often a second / third first move is close at the root (leaf statistics of the validation states, 24 wide, P_5).
    <python with numpy> stronger_player_check.py   -> results/stronger-player-check-20261223.json"""
import glob
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

sys.argv = sys.argv[:1]
import remix_test as R

J = {}
Z = [np.load(f) for f in sorted(glob.glob("results/m2/m6/refine-player/P5-*.npz"))]
ix = np.concatenate([z["ix"] for z in Z])
B, F, Nw = (np.concatenate([z[k] for z in Z]).astype(float) for k in ("base", "refined", "narrow"))
g = np.load(R.O + "val.npz")["game"][ix]


def boot(x, B_=2000):
    u, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, x), np.bincount(inv)
    i = np.random.default_rng(0).integers(0, len(u), (B_, len(u)))
    return float(np.std(s[i].sum(1) / c[i].sum(1)))


d = F.mean(1) - B.mean(1)
J["positions"], J["replay games"] = len(ix), int(len(np.unique(g)))
J["P_5: base, refined, narrow"] = [round(B.mean(), 4), round(F.mean(), 4), round(Nw.mean(), 4)]
J["refined - base: mean, se over replay games"] = [round(d.mean(), 4), round(boot(d), 4)]
J["narrow - base: mean, se"] = [round((Nw.mean(1) - B.mean(1)).mean(), 4), round(boot(Nw.mean(1) - B.mean(1)), 4)]
# games are paired by pieces: halves of the 16 games give two independent looks at the same position
d1, d2 = F[:, ::2].mean(1) - B[:, ::2].mean(1), F[:, 1::2].mean(1) - B[:, 1::2].mean(1)
J["true variance of the gain between positions (product of halves - mean^2), sd"] = [round(float((d1 * d2).mean() - d1.mean() * d2.mean()), 5), round(float(np.sqrt(max((d1 * d2).mean() - d1.mean() * d2.mean(), 0))), 4)]
o = np.argsort(-d1)
k = len(o) // 10
J["share of the gain in the 10% / 20% of positions with the largest gain in the other half of the games"] = [round(float(d2[o[:k]].sum() / d2.sum()), 3), round(float(d2[o[:2 * k]].sum() / d2.sum()), 3)]
J["positions with any game changed"] = round(float((F != B).any(1).mean()), 3)
J["games changed: won instead of lost, lost instead of won (share of all games)"] = [round(float(((F == 1) & (B == 0)).mean()), 4), round(float(((F == 0) & (B == 1)).mean()), 4)]
# what is known at the root
root = np.load("results/m2/m6/rollout/w45-root.npy") if os.path.exists("results/m2/m6/rollout/w45-root.npy") else None
import torch
v5 = torch.cat(torch.load("results/m2/m6/rollout/validation-P5-64d5.pt", map_location="cpu", weights_only=False)["val"]).numpy().astype(float)
A, W = v5.mean(1), v5.var(1, ddof=1)
T = B.mean(1)
feats = {"base win rate T(1-T)": T * (1 - T), "variance of the value after 2 moves between lines": W[ix, 1], "variance after 4 moves": W[ix, 3], "mean value after 2 moves, A(1-A)": A[ix, 1] * (1 - A[ix, 1])}
files = sorted(glob.glob("results/m2/next-experiment/val24-?.npz"))
L = {k: np.concatenate([np.load(f)[k] for f in files]) for k in ("max_5_24", "second_5_24", "nf8_5_24", "top_5_24")}
gap2 = np.where(L["second_5_24"] >= 0, L["max_5_24"] - L["second_5_24"], 1.0)
feats["second first move within .10 at the root (24 wide)"] = (gap2[ix] <= .10) * 1.0
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
J["correlation of the gain (half 2 of the games) with"] = {k: round(corr(x, d2), 3) for k, x in feats.items()}
for lo, hi in ((0, .3), (.3, .7), (.7, .95), (.95, 1.01)):
    m = (A[ix, 1] >= lo) & (A[ix, 1] < hi)
    J.setdefault("gain by the look-ahead value at the root (m = 2)", {})[f"{lo}-{hi}"] = {"positions": int(m.sum()), "base": round(float(B[m].mean()), 4), "gain": round(float(d[m].mean()), 4), "share of the gain": round(float(d[m].sum() / d.sum()), 3)}
# b. close first moves at the root, all 1,000 validation states, P_5, 24 wide
mx, top = L["max_5_24"], L["top_5_24"].astype(float)
und = (mx > .05) & (mx < .95)
J["root, validation states"] = {"undecided (.05-.95)": round(float(und.mean()), 3),
                                "of the undecided: second first move within .02 / .05 / .10 / .20": [round(float((gap2[und] <= t).mean()), 3) for t in (.02, .05, .10, .20)],
                                "of the undecided: first moves among the 8 best leaves, share with 1 / 2 / 3+": [round(float((L["nf8_5_24"][und] == q).mean()), 3) for q in (1, 2)] + [round(float((L["nf8_5_24"][und] >= 3).mean()), 3)],
                                "median gap to the second first move (undecided)": round(float(np.median(gap2[und])), 4)}
out = [json.loads(l) for l in open("results/m2/m6/refine-player.out") if l.startswith("{")]
mv = {k: np.sum([o_["moves, close, changed, searches, s"][k] for o_ in out], 0).tolist() for k in ("base", "refined", "narrow")}
J["moves, close, changed, searches, seconds"] = mv
J["refined: close share of moves, changed share of moves, changed share of the close ones, searches per move against base"] = [round(mv["refined"][1] / mv["refined"][0], 4), round(mv["refined"][2] / mv["refined"][0], 4), round(mv["refined"][2] / mv["refined"][1], 3), round(mv["refined"][3] / mv["base"][3], 2)]
J["narrow: the same"] = [round(mv["narrow"][1] / mv["narrow"][0], 4), round(mv["narrow"][2] / mv["narrow"][0], 4), round(mv["narrow"][2] / max(mv["narrow"][1], 1), 3), round(mv["narrow"][3] / mv["base"][3], 2)]
games_n = B.size
J["gain in won games per changed move: narrow, the extra changes of refined"] = [round((Nw.sum() - B.sum()) / mv["narrow"][2], 4), round((F.sum() - Nw.sum()) / max(mv["refined"][2] - mv["narrow"][2], 1), 4)]
json.dump(J, open("results/stronger-player-check-20261223.json", "w", newline="\n"), indent=1, default=float)
print(json.dumps(J, indent=1, default=float))
