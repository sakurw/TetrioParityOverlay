"""Numbers for docs/EXACT_FULLBOARD_20261222.md: python report.py <out.json> [score.json]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "m2", "exact-fullboard")
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def empties(name):
    a = np.fromfile(os.path.join(OUT, name + ".bin"), D)
    return 200 - np.unpackbits(a["rows"].view("u1").reshape(-1, 40), axis=1).sum(1)


def table(tsv, name):
    """state -> layer -> (lo, hi, seconds, status)"""
    p = os.path.join(OUT, tsv)
    r = {}
    if os.path.exists(p):
        for line in open(p):
            x = line.rstrip("\n").split("\t")
            if x[1] != "end":
                r.setdefault(int(x[0]), {})[int(x[1])] = (float(x[2]), float(x[3]), float(x[7]), x[8])
    return r, empties(name)


def solved(t, e, limits, layers, edges):
    out = {}
    for lo, hi in edges:
        ids = [i for i in t if lo <= e[i] < hi]
        if not ids:
            continue
        row = {"states": len(ids)}
        for n in layers:
            # a layer counts at limit s only if it and the layers below it were finished (a skipped layer is open)
            sec = np.array([t[i][n][2] if t[i][n][3] == "exact" else np.inf for i in ids if n in t[i]])
            row[f"P{n}"] = {f"{s}s": round(float((sec <= s).mean()), 3) for s in limits}
            v = [t[i][n] for i in ids if n in t[i] and t[i][n][1] - t[i][n][0] <= 1e-4]
            row[f"P{n}"].update(zero=sum(x[1] < 1e-4 for x in v), between=sum(1e-4 < x[0] < 1 - 1e-4 for x in v), one=sum(x[0] > 1 - 1e-4 for x in v))
        out[f"{lo}-{hi - 1}"] = row
    return out


def play(tsv, ids=None):
    p = os.path.join(OUT, tsv)
    if not os.path.exists(p):
        return None
    r = np.array([[int(v) for v in l.split("\t")[:7]] for l in open(p)])
    g, w = r[:, 1], r[:, 2:]
    q = w / g[:, None]
    return {"states": len(r), "games_per_state": int(g[0]), "mean": q.mean(0).round(4).tolist(), "se_over_states": (q.std(0, ddof=1) / len(r) ** 0.5).round(4).tolist(),
            "states_with_all_games_won": (w == g[:, None]).mean(0).round(3).tolist(), "states_with_no_game_won": (w == 0).mean(0).round(3).tolist()}


A, ea = table("A.tsv", "A-population")
L, _ = table("A-long.tsv", "A-population")
B, eb = table("B.tsv", "B-tall")
wide = [(0, 201)]
fine = [(20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 100), (100, 110), (110, 130), (130, 201)]
res = {"date": "2026-12-22", "meta": json.load(open(os.path.join(OUT, "meta.json"))),
       "A_population_60s": solved(A, ea, (1, 10, 60), (1, 2, 3), wide + fine),
       "A_first_states_600s": solved(L, ea, (60, 600), (1, 2, 3, 4), wide),
       "B_little_room_30s": solved(B, eb, (1, 10, 30), (1, 2, 3, 4, 5), wide + fine),
       "A_strong_player": play("A-play.tsv"), "B_strong_player": play("B-play.tsv")}
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    res["nets"] = json.load(open(sys.argv[2]))
for t in ("A", "B", "low"):                             # game-based self-check of the solved values
    p = os.path.join(OUT, f"check-{t}.json")
    if os.path.exists(p):
        res[f"self_check_{t}"] = json.load(open(p))
res["bug_effect_on_300_fresh_low_boards"] = {"values_with_upper_bound_below_1": {"old": [1, 1, 31, 157, 204], "fixed": [1, 1, 1, 1, 1]}}
res["correction"] = ("room() bug (highest column <= 12: at most 18 non-T pieces) made some P_3..P_5 zeros, values below 1 and upper bounds false; "
                     "every published entry it could touch was solved again with the fixed solver (see correction_check)")
res["correction_check"] = json.load(open(os.path.join(OUT, "correction.json")))
extra = os.path.join(OUT, "verify.json")
if os.path.exists(extra):
    res["verification"] = json.load(open(extra))
json.dump(res, open(sys.argv[1], "w"), indent=1)
for k in ("A_population_60s", "A_first_states_600s", "B_little_room_30s"):
    print(k)
    for b, r in res[k].items():
        print("  empty", b, r["states"], {n: list(v.values()) for n, v in r.items() if n != "states"})
print(res["A_strong_player"], res["B_strong_player"])
