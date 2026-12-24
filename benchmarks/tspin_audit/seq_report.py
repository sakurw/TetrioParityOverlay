"""What is complete when the next piece appears, on consecutive positions of real games: seq_report.py
-> ../results/tspin-reuse-20261224.json
Input: seq-units.jsonl = time to be complete up to k (native unit enumerator, 8 threads, every k its own run, limit 2.7 s per run)
for pairs (position, next position of the same game); seq-pairs.json = frames each piece lived.
Model: while a piece is on the board the search of its position runs on; when it locks, the next position is the old one after its
first placement, so everything with one placement fewer is known at once, unless garbage came in between (then nothing is carried).
After that the next position's own search goes on from the carried depth. Two paces: the games' own (60 frames per second) and
3 times slower (the user's median of 0.9 s per piece is about 3 times the 0.3 s of these games)."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "results", "m2", "tspin-audit")
R = [json.loads(l) for l in open(os.path.join(D, "seq-units.jsonl"))]
P = json.load(open(os.path.join(D, "seq-pairs.json")))
T = {r["i"]: [e[0] for e in r["k"]] for r in R}   # ms to be complete up to k = 1.. (missing = over the limit)


def depth(times, ms):
    """Largest k complete within ms (0 = not even k = 1)."""
    d = 0
    for k, t in enumerate(times, 1):
        if t <= ms:
            d = k
    return d


J = {"pairs": len(P), "threads": 8, "cores": "efficiency cores 24-31, below normal priority, the user's game probably running", "limit per run ms": 2700,
     "garbage before the next position, pairs": sum(p["garbage_before_next"] > 0 for p in P)}
for pace, label in ((1.0, "pace of the games (median life of a piece 0.31 s)"), (3.0, "3 times slower (about the user's 0.9 s)")):
    life = np.array([p["life_frames"] / 60 * 1000 * pace for p in P])
    carried, fresh, with_carry = [], {0: [], 100: [], 300: []}, {0: [], 100: [], 300: []}
    for j, p in enumerate(P):
        a, b = T[2 * j], T[2 * j + 1]
        # the search of the old position had its whole life; its depth minus one is known for the new one
        c = 0 if p["garbage_before_next"] > 0 else max(depth(a, life[j]) - 1, 0)
        carried.append(c)
        for ms in (0, 100, 300):
            f = depth(b, ms) if ms > 0 else 0
            fresh[ms].append(f)
            with_carry[ms].append(max(c, f))
    carried = np.array(carried)
    t = {"life of a piece ms: median, 10%, 90%": [round(float(np.median(life))), round(float(np.quantile(life, .1))), round(float(np.quantile(life, .9)))],
         "old position complete within its life up to k >= 4 / 5 / 6, % of pairs": [round(100 * float(np.mean([depth(T[2 * j], life[j]) >= k for j in range(len(P))])), 1) for k in (4, 5, 6)]}
    for ms in (0, 100, 300):
        t[f"at {ms} ms after the piece appears: complete up to k >= 3 / 4 / 5, % of pairs: fresh search"] = [round(100 * float(np.mean(np.array(fresh[ms]) >= k)), 1) for k in (3, 4, 5)]
        t[f"at {ms} ms after the piece appears: complete up to k >= 3 / 4 / 5, % of pairs: with carry-over"] = [round(100 * float(np.mean(np.array(with_carry[ms]) >= k)), 1) for k in (3, 4, 5)]
    J[label] = t
json.dump(J, open(os.path.join(HERE, "..", "results", "tspin-reuse-20261224.json"), "w", newline="\n"), indent=1)
print(json.dumps(J, indent=1))
ms5 = np.array([T[i][4] if len(T[i]) > 4 else 2700 for i in T]); ms6 = np.array([T[i][5] if len(T[i]) > 5 else 2700 for i in T])
print("these 240 positions: k<=5 median %.0f ms, 90%% %.0f; complete within the limit %.2f | k<=6 median %.0f, within 2.7 s %.2f" % (np.median(ms5), np.quantile(ms5, .9), np.mean([len(T[i]) > 4 for i in T]), np.median(ms6), np.mean([len(T[i]) > 5 for i in T])))
