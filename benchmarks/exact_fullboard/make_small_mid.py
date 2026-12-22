"""Small states whose value lies strictly between 0 and 1, for the brute-force check: random play from tall real boards.
    python make_small_mid.py <exe> <out.bin> <tries> <keep>"""
import importlib.util
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv, args = ["brute.py", "none"], sys.argv[1:]
src = open(os.path.join(HERE, "brute.py"), encoding="utf-8").read().replace("\nmain()\n", "\n")
ns = {"__file__": os.path.join(HERE, "brute.py"), "__name__": "brute"}
exec(compile(src, "brute.py", "exec"), ns)
exe, out, tries, keep = args[0], args[1], int(args[2]), int(args[3])
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
pop = np.fromfile(os.path.join(os.path.dirname(HERE), "results", "m2", "exact-fullboard", "population.bin"), D)
empty = 200 - np.unpackbits(pop["rows"].view("u1").reshape(-1, 40), axis=1).sum(1)
pop = pop[(empty >= 35) & (empty < 62)]
rng = np.random.default_rng(11)
res = []
for t in range(tries):
    s = pop[rng.integers(len(pop))]
    rows, hold, w, bag = tuple(int(x) for x in s["rows"]), int(s["hold"]), [int(x) for x in s["w"]], int(s["bag"])
    for _ in range(int(rng.integers(2, 6))):
        c = w[0]
        acts = [(x, hold) for x in ns["placements"](rows, c)]
        if hold < 7 and hold != c:
            acts += [(x, c) for x in ns["placements"](rows, hold)]
        if not acts:
            break
        # prefer moves without new holes (more states stay alive)
        k = [sum(bin(((acts[i][0][y + 1]) & ~acts[i][0][y]) & 1023).count("1") for y in range(19)) for i in range(len(acts))]
        good = [i for i in range(len(acts)) if k[i] <= min(k) + 1]
        rows, hold = acts[int(rng.choice(good))]
        p = int(rng.choice([p for p in range(7) if bag >> p & 1]))
        w, bag = w[1:] + [p], ns["bag_after"](bag, p)
    res.append((rows, hold, tuple(w), bag))
a = np.array(res, D)
a.tofile(out)
tsv = out + ".tsv"
if os.path.exists(tsv):
    os.remove(tsv)
subprocess.run([exe, "solve", out, tsv, "2", "256", "0.3", "5"], check=True)
cost, mid = {}, set()
for line in open(tsv):
    f = line.rstrip("\n").split("\t")
    if f[1] == "end":
        continue
    i = int(f[0])
    cost[i] = cost.get(i, 0) + int(f[4]) + int(f[5]) + (10 ** 9 if f[8] != "exact" else 0)
    if f[8] == "exact" and 1e-4 < float(f[2]) < 1 - 1e-4:
        mid.add(i)
pick = sorted(mid, key=lambda i: cost[i])[:keep]
print(len(mid), "states with a value between 0 and 1; kept", len(pick), "largest solver cost", cost[pick[-1]] if pick else None)
a[pick].tofile(out)
os.remove(tsv)
