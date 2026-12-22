"""Collects the proof-scaling measurement into one JSON.

    python report.py <dir with the run files> <out.json>
Files used (all optional except S-all.bin): base10.tsv (old solver), bag_*.tsv (certificates + games), S_free.tsv,
S_relax.tsv (upper bounds), B_*.tsv + brute_B.json + the exact values of the tall set for the cross-check.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

import summ

d, out = sys.argv[1], sys.argv[2]
J = lambda *a: os.path.join(d, *a)
top = summ.tops(J("S-all.bin"))
bag_files = sorted(glob.glob(J("bag_*.tsv")))
states = sorted({int(l.split("\t")[0]) for f in bag_files for l in open(f)})
# only states whose certificate run is complete (n = 2..5)
full = [i for i in states if sum(1 for f in bag_files for l in open(f) if int(l.split("\t")[0]) == i) >= 4]


def keep(v):
    return {k: x for k, x in v.items() if k[0] in set(full)}


res = {"sample": {"source": "uniform random replay decision states, all heights (S-all.bin)", "states": len(full),
                  "highest_column_histogram": np.bincount(top[full], minlength=21).tolist()}}
base = keep(summ.load([J("base10.tsv")]))
res["old_solver_10s_per_layer"] = summ.table(top, base)
ups = [f for f in (J("S_free.tsv"), J("S_relax.tsv")) if os.path.exists(f)]
new_lo = keep(summ.load(bag_files))
res["certificates_only"] = summ.table(top, new_lo)
allv = keep(summ.load([J("base10.tsv")] + bag_files + ups))
res["combined"] = summ.table(top, allv)
if ups:
    res["upper_bounds_only"] = summ.table(top, keep(summ.load(ups)))
# share by time of the certificate search
rows = [l.rstrip("\n").split("\t") for f in bag_files for l in open(f)]
rows = [r for r in rows if int(r[0]) in set(full)]
bytime = {}
for n in range(2, 6):
    r = [x for x in rows if int(x[1]) == n]
    bytime[f"P{n}"] = {"states": len(r), **{f"lo_ge_0.995_within_{t}s": round(sum(float(x[2]) >= 0.995 and float(x[4]) <= t for x in r) / max(len(r), 1), 4) for t in (1, 10, 30, 60, 90, 120)},
                       "lo_ge_0.99": round(sum(float(x[2]) >= 0.99 for x in r) / max(len(r), 1), 4), "lo_ge_0.98": round(sum(float(x[2]) >= 0.98 for x in r) / max(len(r), 1), 4),
                       "mean_lo": round(float(np.mean([float(x[2]) for x in r])), 4), "time_limit_s": 60 * (max(n, 3) - 1) / 2}
res["certificate_share_by_time"] = bytime
# self-check by games of the certificate policy
chk = {"values": 0, "games": 0, "wins": 0, "illegal_moves": 0, "lost_proofs": 0, "failures": [], "value_one": {"values": 0, "games": 0, "losses": 0},
       "below_one": {"values": 0, "mean_lo": 0.0, "mean_win_share": 0.0}}
below = []
for x in rows + [l.rstrip("\n").split("\t") for l in (open(J("B_bag.tsv")) if os.path.exists(J("B_bag.tsv")) else [])]:
    lo, g, w, l, il, lp = float(x[2]), int(x[5]), int(x[6]), int(x[7]), int(x[8]), int(x[9])
    chk["values"] += 1
    chk["games"] += g
    chk["wins"] += w
    chk["illegal_moves"] += il
    chk["lost_proofs"] += lp
    why = []
    if il:
        why.append("illegal move")
    if lo >= 1 - 1e-9:
        chk["value_one"]["values"] += 1
        chk["value_one"]["games"] += g
        chk["value_one"]["losses"] += l
        if l:
            why.append("a certified 1 was lost")
    elif lo > 0:
        below.append((lo, w / g))
        se = max((lo * (1 - lo) / g) ** 0.5, 0.5 / g)
        if (w + lp) / g < lo - 4.5 * se:
            why.append("policy below its certified value")
    if why:
        chk["failures"].append({"index": int(x[0]), "layer": int(x[1]), "lo": lo, "games": g, "wins": w, "why": why})
if below:
    chk["below_one"] = {"values": len(below), "mean_lo": round(float(np.mean([b[0] for b in below])), 4), "mean_win_share": round(float(np.mean([b[1] for b in below])), 4)}
res["self_check_games"] = chk
# cross-check against exact values on the tall set
if os.path.exists(J("B_bag.tsv")):
    args = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "crosscheck.py"), J("..", "exact-fullboard", "B.tsv"), J("brute_B.json"), "lower:" + J("B_bag.tsv")]
    args += ["upper:" + J(f) for f in ("B_free.tsv", "B_relax.tsv") if os.path.exists(J(f))]
    p = subprocess.run(args, capture_output=True, text=True)
    res["cross_check_tall_set"] = [" ".join(os.path.basename(w) if os.sep in w or "/" in w else w for w in l.split(" ")) for l in p.stdout.strip().splitlines()]
# longer search for P_5 on states that were not certified in the standard time
if os.path.exists(J("S-p5.idx.json")):
    idx = json.load(open(J("S-p5.idx.json")))
    std = {int(x[0]): float(x[2]) for x in rows if int(x[1]) == 5}
    lr = [l.rstrip("\n").split("\t") for f in sorted(glob.glob(J("p5long_*.tsv"))) for l in open(f)]
    pairs = [(idx[int(x[0])], std.get(idx[int(x[0])]), float(x[2]), float(x[4]), int(x[6]), int(x[5])) for x in lr]
    res["P5_longer_search"] = {"selection": "first 16 sample states with P_5 bound < 0.995 and P_4 bound >= 0.9 after the standard run", "time_limit_s": 300,
                                "states_done": len(pairs), "lo_120s_mean": round(float(np.mean([p[1] for p in pairs])), 4) if pairs else None,
                                "lo_300s_mean": round(float(np.mean([max(p[1], p[2]) for p in pairs])), 4) if pairs else None,
                                "ge_0.995_at_300s": sum(max(p[1], p[2]) >= 0.995 for p in pairs),
                                "rows": [{"state": p[0], "lo_120s": p[1], "lo_300s": p[2], "seconds": p[3], "wins": p[4], "games": p[5]} for p in pairs]}
if os.path.exists(J("notes.json")):
    res.update(json.load(open(J("notes.json"))))
if os.path.exists(J("play40.tsv")):
    pl = [l.split("\t") for l in open(J("play40.tsv"))]
    cmp5 = [(int(x[0]), int(x[6]) / int(x[1]), allv.get((int(x[0]), 5), (0, 1))[0]) for x in pl]
    res["strong_player_vs_certificate_P5"] = {"states": len(cmp5), "mean_play_share": round(float(np.mean([c[1] for c in cmp5])), 4), "mean_certified_lo": round(float(np.mean([c[2] for c in cmp5])), 4),
                                               "states_play_32_of_32": sum(c[1] == 1 for c in cmp5), "of_those_certified_ge_0.995": sum(c[1] == 1 and c[2] >= 0.995 for c in cmp5)}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: res[k] for k in ("sample", "certificate_share_by_time", "self_check_games")}, indent=1)[:3000])
for k in ("old_solver_10s_per_layer", "combined"):
    print(k)
    for a, b in res[k].items():
        if a.endswith("0-20") or "16-20" in a:
            print(" ", a, b)
print(res.get("cross_check_tall_set"))
