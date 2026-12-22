"""Worst and random test states for more games. The worst ones are chosen with the 8 games of cal-truth.pt and the games of seed 1 only;
their error is then measured on new games (seed 3), so the choice does not inflate it."""
import os

import numpy as np
import torch

import error_anatomy as E

s = torch.load(os.path.join(E.X, "exact", "scat.pt"), map_location="cpu", weights_only=False)
cal = torch.load(os.path.join(E.X, "exact", "cal-truth.pt"), map_location="cpu", weights_only=False)[5].numpy()
z = [np.load(os.path.join(E.D, f)) for f in sorted(os.listdir(E.D)) if f.startswith("test-1-")]
Y = np.concatenate([x["y"][:, 4] for x in z]).reshape(1500, 8)
pv = lambda x, prior: (x.var(1, ddof=1) * 7 + 4 * prior) / 11 / 8      # noqa: E731  pooled variance of the mean
vc, vy = pv(cal, .08), pv(Y, .03)
m = (cal.mean(1) / vc + Y.mean(1) / vy) / (1 / vc + 1 / vy)
v = 1 / (1 / vc + 1 / vy)
e = s[("run10", "24:5", 5)].numpy() - m
real = max((e ** 2 - v).mean(), 1e-4)
z_ = np.abs(e) * real / (real + v)                                     # shrunk to 0 where the games say little
worst = np.argsort(-z_)[:150]
rest = np.setdiff1d(np.arange(1500), worst)
rand = np.random.default_rng(0).choice(rest, 150, replace=False)
np.save(os.path.join(E.D, "worst.npy"), worst); np.save(os.path.join(E.D, "random.npy"), rand)
np.save(os.path.join(E.D, "more.npy"), np.concatenate([worst, rand]))
print("too high", (e[worst] > 0).sum(), "too low", (e[worst] < 0).sum(), "mean |e|", np.abs(e[worst]).mean(), np.abs(e[rand]).mean())
