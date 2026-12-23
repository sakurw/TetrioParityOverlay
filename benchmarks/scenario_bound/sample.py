"""States for the scenario bound, all from old replay positions (none from 2026-12-15 or later). Needs torch (CPU).
  gap.bin     25 states of the validation set of m6_fit.py (lowest column >= 6), P_5 played by run15 .40 - .75 (16 games), one per board, drawn at random
  truth<n>.bin  the states of the truth audit whose exact P_n is known and lies in .02 - .98
Next to each .bin: .npz with what is known about the states."""
import os

import numpy as np
import torch

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../results/m2")
O = "scenario-bound/"
REC = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
V = torch.load("m6/exact/fit-val-run15.pt", map_location="cpu", weights_only=False)
wins = {n: V["wins"][n].numpy().mean(1) for n in (4, 5)}
rows, hold, g, w = (V[k].numpy() for k in ("rows", "hold", "g0", "win"))
bits = (rows[:, :, None].astype(int) >> np.arange(10)) & 1
low = np.where(bits.any(1), 20 - bits[:, ::-1].argmax(1), 0).min(1)
ok = np.nonzero((wins[5] >= .4) & (wins[5] <= .75))[0]
_, first = np.unique(rows[ok], axis=0, return_index=True)
ok = np.sort(ok[first])
i = np.sort(np.random.default_rng(20261223).permutation(ok)[:25])
S = np.zeros(len(i), REC)
S["rows"], S["hold"], S["w"] = rows[i], hold[i], w[i]
for k, j in enumerate(i):
    b = int(g[j])
    for p in w[j]:
        assert b >> int(p) & 1
        b = (b & ~(1 << int(p))) or 127
    S["bag"][k] = b
S.tofile(O + "gap.bin")
np.savez(O + "gap.npz", row=i, low=low[i], p4=wins[4][i], p5=wins[5][i])
print(V["player"], "in range", len(ok), "of", len(rows), "low", low[i].tolist(), "p4", wins[4][i].mean(), "p5", wins[5][i].mean())
a = np.load("truth-audit/audit.npz")
A = np.fromfile("truth-audit/states48.bin", REC)
p = np.load("truth-audit/play-run15b30@64.5.npz")
for n in (1, 2, 3):
    j = np.nonzero(a["mid"][:, n - 1] & (a["hi"][:, n - 1] - a["lo"][:, n - 1] < 1e-4))[0]
    A[j].tofile(O + f"truth{n}.bin")
    np.savez(O + f"truth{n}.npz", row=j, exact=a["lo"][j, n - 1], played=p["s1"][j, n - 1] / np.maximum(p["n"][j, n - 1], 1), low=a["low"][j])
    print("P", n, len(j), "exact mean", a["lo"][j, n - 1].mean(), "played", (p["s1"][j, n - 1] / np.maximum(p["n"][j, n - 1], 1)).mean())
