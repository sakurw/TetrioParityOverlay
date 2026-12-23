"""Retraining of the metrics net, m6_metrics2.py unchanged (it checks its own frozen hashes), with positions from the bundle.      job_metrics.py check | all [--hours 3]"""
import os
import sys

MODE, REST = sys.argv[1], sys.argv[2:]
sys.argv = [sys.argv[0], "all", "metrics2", *REST]
import prelude
import numpy as np
import torch

import m6_common as C
import m6_metrics2 as Q
from m6_common import dev

Z = np.load(os.path.join(prelude.ROOT, "data", "metrics.npz"))
Q.replay_games = lambda: (Z["train_game"], Z["test_game"])
Q.train_states = lambda: {k: torch.from_numpy(Z["train." + k].astype(np.int16 if k == "rows" else np.int64)).to(dev) for k in ("rows", "hold", "g0", "win")}
if __name__ == "__main__":
    print("training positions", len(Z["train.rows"]), "| test positions", len(np.load(os.path.join(C.M2, "m6-netstudy", "real.npz"))["test_rows"]))
    if MODE != "check":
        Q.main()                                                    # results in benchmarks/results/m2/m6/metrics2
