"""Collects the outputs of `EdgeVerify pilot-v5` and pilot_v5_train.py into one json (docs/PILOT_V5_20261222.md).
Run once per world; each run replaces that world's part of <out.json>.

Usage: python pilot_v5_report.py <world dir> <train.jsonl> <out.json>
"""
import json
import os
import re
import sys

import numpy as np

D, RUNS, OUT = sys.argv[1:4]
N = 5
BANDS = [0, .05, .2, .5, .8, 1.0001]
world = json.load(open(os.path.join(D, "world.json")))
S, HT = world["shapes"], world["heights"]


def stat(p, t):
    e = p - t
    return {"count": int(len(t)), "bias": round(float(e.mean()), 5), "mae": round(float(np.abs(e).mean()), 5), "p99": round(float(np.quantile(np.abs(e), .99)), 4),
            "max": round(float(np.abs(e).max()), 4), "same2": round(float((np.floor(p * 100 + .5) == np.floor(t * 100 + .5)).mean()), 4),
            "within_0.005": round(float((np.abs(e) <= .005).mean()), 4)}


# 1. V*_k by k: every (shape, hold) at the lowest height with a fresh bag, plus the shapes the player keeps visiting
curve, sat = {}, {}
ev = {}
for k in range(6):
    f = os.path.join(D, f"EV{k}.f32")
    ev[k] = np.memmap(f, np.float32, "r").reshape(N, 127, HT * S * 8)[:, 126]          # fresh bag
low = np.arange(S) * 8 + 7                                                             # lowest height, hold empty
low3 = np.concatenate([(h * S + np.arange(S)) * 8 + 7 for h in range(3)])
for name, idx in (("lowest_height_hold_empty", low), ("lowest3_heights_hold_empty", low3)):
    v = np.stack([ev[k][:, idx] for k in range(6)])                                    # k, n, state
    curve[name] = {f"P{n + 1}": [round(float(v[k, n].mean()), 5) for k in range(6)] for n in range(N)}
    top = v[5, 4] >= np.quantile(v[5, 4], .9)
    curve[name + "_top10pct_by_P5"] = {f"P{n + 1}": [round(float(v[k, n][top].mean()), 5) for k in range(6)] for n in range(N)}
    sat[name] = {f"P{n + 1}": {f"V{k + 1}-V{k}": {"mean": round(float((v[k + 1, n] - v[k, n]).mean()), 5), "max": round(float((v[k + 1, n] - v[k, n]).max()), 4),
                                                 "share_gt_0.005": round(float((v[k + 1, n] - v[k, n] > .005).mean()), 4)} for k in range(5)} for n in range(N)}

# 2. formulas on decision states
m = json.load(open(os.path.join(D, "eval.json")))
NE, NP, C = m["states"], m["play_states"], m["columns"]
raw = open(os.path.join(D, "eval.bin"), "rb").read()
val = np.frombuffer(raw, np.float32, offset=NE * 12).reshape(NE, len(C), N).astype(np.float64)
form = {}
for name, sl in (("play", slice(0, NP)), ("uniform", slice(NP, NE))):
    t = val[sl, 0]
    o = {"truth_mean": [round(float(x), 5) for x in t.mean(0)], "truth_share_by_band": {f"P{n + 1}": [round(float(((t[:, n] >= a) & (t[:, n] < b)).mean()), 4) for a, b in zip(BANDS[:-1], BANDS[1:])] for n in range(N)}}
    for c in range(1, len(C)):
        q = {}
        for n in range(N):
            p, tt = val[sl, c, n], t[:, n]
            d = stat(p, tt)
            d["bands"] = {f"{a:g}-{min(b, 1):g}": stat(p[s], tt[s]) for a, b in zip(BANDS[:-1], BANDS[1:]) if (s := (tt >= a) & (tt < b)).any()}
            q[f"P{n + 1}"] = d
        o[C[c]] = q
    form[name] = o

runs = [json.loads(x) for x in open(RUNS, encoding="utf-8")] if os.path.exists(RUNS) else []
log = os.path.join(os.path.dirname(D.rstrip("/\\")), "b3-check.log")
check = [{"k": int(a), "n": int(b), "starts": int(c), "max_abs_diff": float(d)} for a, b, c, d in re.findall(r"check k=(\d) P(\d): starts=(\d+) max abs diff=(\S+)", open(log).read())] if os.path.exists(log) else None
res = {
    "date": "2026-12-22",
    "world": world,
    "definitions": {
        "V_k": "optimal P(>= n T-spins before a dead end) for a player who sees the current piece + k next pieces (hold, 7-bag); stored before the current piece's successor reveal as in NextInfo.cs",
        "truth": "V*_5 at the decision state (board, hold, current, 5 next, bag remainder)",
        "F_j": "best play of the 6 known pieces, leaf = mean over j further reveals of V*_j (F0 = plain expectimax with V*_0 leaves)",
        "G_j": "best play of the first 6-j known pieces, leaf = V*_j with the remaining j known pieces",
        "H_t": "best play of the first t known pieces, leaf = mean over t-1 reveals of V*_5 (one plan for all reveals)",
        "R_r": "mean over r further reveals of the best play of 6+r pieces, leaf V*_0",
        "N0": "current piece only, leaf V*_0 (ignores the visible next pieces)",
    },
    "solver_check_against_next_info_B3": check,
    "solve": {f"k{k}": json.load(open(os.path.join(D, f"solve-k{k}.json"))) for k in range(6)},
    "curve_mean_by_k": curve, "gain_per_piece": sat,
    "mean_reachable_set_size_by_known_pieces": m["mean_set_size_by_depth"],
    "formulas": form,
    "training": runs,
}
allw = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {"worlds": {}}
allw["worlds"][{"w": "wide10_b5_subset2000", "f64": "narrow6_b4_holes_filled"}.get(os.path.basename(D.rstrip("/\\")), os.path.basename(D.rstrip("/\\")))] = res
json.dump(allw, open(OUT, "w", encoding="utf-8"), indent=1)

for name in curve:
    print(name); [print("  ", k, v) for k, v in curve[name].items()]
for name in form:
    print(name, "truth", form[name]["truth_mean"], "sizes", m["mean_set_size_by_depth"])
    for c in C[1:]:
        print(f"  {c:3s}", " | ".join(f"{form[name][c][f'P{n}']['bias']:+.4f} {form[name][c][f'P{n}']['mae']:.4f} {form[name][c][f'P{n}']['max']:.2f} {form[name][c][f'P{n}']['same2']:.2f}" for n in range(1, 6)))
