"""The pre-search prototype (check program, command presearch): hit rate and what is ready after the lock.
pre_report.py [output = pre-k5.jsonl] -> prints; with a second argument writes the numbers as json there."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
R = []
for l in open(os.path.join(D, sys.argv[1] if len(sys.argv) > 1 else "pre-k5.jsonl")):
    try: R.append(json.loads(l))
    except json.JSONDecodeError: break  # the run is still writing
M = json.load(open(os.path.join(D, "pre-pairs.json")))
n = len(R)
out = {"pairs": n}
some = [r for r in R if r["firsts"] > 0]
garb = sum(M[r["j"]]["garbage_before_next"] > 0 for r in R)
print("pairs %d | a T-spin way within the search in %d (%.1f%%) | garbage before the next position in %d" % (n, len(some), 100 * len(some) / n, garb))
out["with_ways"] = len(some); out["garbage"] = garb
print("first placements per position with ways: median %d, 90%% %d" % (np.median([r["firsts"] for r in some]), np.quantile([r["firsts"] for r in some], .9)))
hits = {}
for top in (1, 3, 10, 10 ** 9):
    h = sum(0 <= r["hit"] < top for r in R)
    hits[top] = h
    print("  the player's placement is among the first %s shown first placements: %d = %.1f%% of all pairs, %.1f%% of those with ways"
          % (top if top < 10 ** 9 else "all", h, 100 * h / n, 100 * h / max(1, len(some))))
out["hit"] = {"top1": hits[1], "top3": hits[3], "top10": hits[10], "any": hits[10 ** 9]}
# by what the player then did
tsp = [r for r in R if M[r["j"]]["spin"] not in ("none", None) and M[r["j"]]["placed"] == "t"]
print("  pairs where the player's placement itself is a T-spin: %d, hit among 3: %d" % (len(tsp), sum(0 <= r["hit"] < 3 for r in tsp)))
now = np.array([r["now_ms"] for r in R]); real = np.array([r["real_ms"] for r in R])
print("search of the position: median %.1f ms, 90%% %.0f | of the real next position: median %.1f, 90%% %.0f" % (np.median(now), np.quantile(now, .9), np.median(real), np.quantile(real, .9)))
out["now_ms"] = [float(np.median(now)), float(np.quantile(now, .9))]; out["next_ms"] = [float(np.median(real)), float(np.quantile(real, .9))]
out["ready"] = {}
for name, life in (("0.9 s per piece", lambda r: 900.0), ("0.3 s per piece", lambda r: 300.0), ("the real pace of each pair", lambda r: M[r["j"]]["life_frames"] * 1000 / 60)):
    for top in (3, 10):
        ready = []
        for r in R:
            budget = life(r) - r["now_ms"]
            t, got = 0.0, False
            for i, p in enumerate(r["pre"][:top]):
                t += p[0]
                if t > budget: break
                if i == r["hit"]: got = True; break
            ready.append(0.0 if got else r["real_ms"])
        ready = np.array(ready)
        line = "%s, first %d placements searched ahead: ready at the lock %.1f%%" % (name, top, 100 * (ready == 0).mean())
        for ms in (50, 100):
            line += ", within %d ms %.1f%% (without pre-search %.1f%%)" % (ms, 100 * (ready <= ms).mean(), 100 * (real <= ms).mean())
        print(" ", line)
        out["ready"]["%s top %d" % (name, top)] = {"at_lock": float((ready == 0).mean()), "50ms": float((ready <= 50).mean()), "100ms": float((ready <= 100).mean()),
                                                   "fresh_50ms": float((real <= 50).mean()), "fresh_100ms": float((real <= 100).mean())}
H = [r for r in R if 0 <= r["hit"] < 10 and r["pre_units"] >= 0]
if H:
    full = sum(r["pre_units_in_real"] == r["real_units"] for r in H)
    share = sum(r["pre_units_in_real"] for r in H) / max(1, sum(r["real_units"] for r in H))
    wrong = sum(r["pre_units"] - r["pre_units_in_real"] for r in H)
    print("hits searched ahead: %d | all units of the real next position already there in %d (%.1f%%) | units there %.1f%% | units of the pre-search that the real one does not have: %d"
          % (len(H), full, 100 * full / len(H), 100 * share, wrong))
    out["ahead"] = {"hits": len(H), "all_units_there": full, "unit_share": share, "units_not_in_real": wrong}
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
