"""Writes results/m2/m6/starts.npz: the evaluation starts of e1_root_value_vs_mc.py (real / pool_high / pool_easy, same
selection code and seeds) and the training reset boards (states tagged split == "train"). Replay ids stay in memory only.
Usage: <venv python> m6_make_starts.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(HERE, "results", "m2")
os.makedirs(os.path.join(M2, "m6"), exist_ok=True)
path = os.path.join(HERE, "e1_root_value_vs_mc.py")
src = open(path, encoding="utf-8").read()
ns = {"__file__": path, "__name__": "e1"}
sys.argv = [path, os.path.join(M2, "m5c2-models", "A_m5c2_final_seed0.pt"), "unused.json", "--threads", "2", "--ckpt-dir", os.path.join(M2, "m6")]
exec(compile(src[:src.rindex("\ntry:\n    main()")], path, "exec"), ns)
DP, FS2, SEED, PER_CELL, HOLD_EMPTY = ns["DP"], ns["FS2"], ns["SEED"], ns["PER_CELL"], ns["HOLD_EMPTY"]
torch = ns["torch"]
sd = torch.load(ns["MODEL"], map_location=DP.dev)
model = DP.MLP(sd["net.0.weight"].shape[1]).to(DP.dev)
model.load_state_dict(sd)
model.eval()

rng = np.random.default_rng(SEED)
D = ns["load_real"]()
L = np.nonzero(D["ok"])[0]
hb = np.digitize(DP.heights_np(D["R"][L]).min(1), [3, 6, 10])
hc = np.where(D["HD"][L] == HOLD_EMPTY, 0, np.where(D["HD"][L] == 5, 1, 2))
cell = hb * 3 + hc
pop = np.bincount(cell, minlength=12)
picks = []
for c in range(12):
    cand = np.nonzero(cell == c)[0]
    picks.append(np.sort(rng.choice(cand, min(PER_CELL, len(cand)), replace=False)))
P = np.concatenate(picks)
rI = L[P]
npick = np.bincount(cell[P], minlength=12)
out = {"real_rows": D["R"][rI], "real_hold": D["HD"][rI], "real_bag0": D["BR"][rI] | (1 << D["CUR"][rI]),
       "real_win": np.concatenate([D["CUR"][rI][:, None], D["NX"][rI]], 1), "real_w": pop[cell[P]] / npick[cell[P]], "real_cell": cell[P]}
pools = ns["deep_pool_starts"](model)
wrng = np.random.default_rng([SEED, 3])
for name in ("pool_high", "pool_easy"):
    rows, diff, _, _ = pools[name]
    n = len(rows)
    wseq, _ = FS2.gen_seq_forced(np.full(n, 127), np.full((n, 6), -1), 6, wrng)
    out |= {f"{name}_rows": rows, f"{name}_hold": np.full(n, HOLD_EMPTY), f"{name}_bag0": np.full(n, 127), f"{name}_win": wseq.astype(np.int64), f"{name}_w": np.ones(n)}
    print(name, n, "max pred diff vs the stored run", round(diff, 5))
# check against the starts used by the E1 run (its checkpoint signature hashes rows, hold, bag, window)
import hashlib  # noqa: E402
g = ["real", "pool_high", "pool_easy"]
cat = lambda k: np.concatenate([out[f"{x}_{k}"] for x in g]).astype(np.int64)  # noqa: E731
for epis in (32, 16, 64):
    sig = hashlib.sha256(np.concatenate([cat("rows").ravel(), cat("hold"), cat("bag0"), cat("win").ravel(), [epis, 300, SEED]]).tobytes()).hexdigest()[:16]
    print("signature", epis, sig)
import json  # noqa: E402
tr = []
for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    if e.get("split") == "train":
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) <= 20 and all(0 <= v < 1023 for v in r):
            tr.append(r + [0] * (20 - len(r)))
out["train_rows"] = np.unique(np.array(tr, np.int64), axis=0)
print("train reset boards", len(out["train_rows"]), "real starts", len(P))
np.savez(os.path.join(M2, "m6", "starts.npz"), **out)
