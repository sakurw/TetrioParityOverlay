"""The training pilot m6_expert.py with its positions from data/expert.npz instead of the replay files of the PC.      job_expert.py check | smoke | run | confirm"""
import os
import shutil
import sys

MODE, sys.argv = sys.argv[1], sys.argv[:1]
import prelude
import numpy as np
import torch

import m6_expert as X

Z = np.load(os.path.join(prelude.ROOT, "data", "expert.npz"))
part = lambda p: {k[len(p) + 1:]: Z[k] for k in Z.files if k.startswith(p + ".")}  # noqa: E731
X.D = os.path.join(prelude.ROOT, "out")
RULE, X.OUT = X.OUT, os.path.join(X.D, "expert-pilot.json")            # the committed rule; the result is added to a copy in the results folder
if not os.path.exists(X.OUT):
    os.makedirs(X.D, exist_ok=True)
    shutil.copyfile(RULE, X.OUT)
X.starts = lambda: (part("check"), part("undecided"), Z["held"])
X.random_starts = lambda held: part("random")
X.bounds = lambda held: ("bounds of the bundle", part("bounds"))
X.excluded_games = lambda: frozenset()                              # sorted out on the PC, where the games are known (colab/build_bundle.py checks it)


def confirmation(P2):
    c, P = part("confirm"), P2.Player()
    p = P.search(c["rows"], c["hold"], c["bag"], c["win"], np.full(len(c["rows"]), 5))[0][0]
    k = (p > P2.LOW) & (p < P2.HIGH)
    return {a: v[k] for a, v in c.items()}


X.confirmation = confirmation
if __name__ == "__main__":
    c, T, held = X.starts()
    print({p: len(part(p)["rows"]) for p in ("check", "undecided", "random", "bounds", "confirm")}, "games of the checkpoint positions", len(held))
    assert not set(T["game"].tolist()) & set(held.tolist()) and set(c["game"].tolist()) <= set(held.tolist())
    if MODE != "check":
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        {"smoke": X.smoke, "run": X.run, "confirm": X.confirm}[MODE]()
