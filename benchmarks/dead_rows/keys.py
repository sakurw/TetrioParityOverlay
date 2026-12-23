"""How often a (board, hold) key of a tall replay state is found in other games, with whole boards and with cropped ones.

    python keys.py <work folder>
Needs there: tall.bin / tall.npz / tall3.tsv (the two old samples, lowest column >= 6), pool.bin / pool.tsv (all states of the old replays
with lowest column >= 6) and games.json (game numbers; states of the same game are left out of the pool)."""
import collections
import json
import sys

import numpy as np

W = sys.argv[1]
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
P, T = np.fromfile(W + "/pool.bin", D), np.fromfile(W + "/tall.bin", D)
pl, tl = np.loadtxt(W + "/pool.tsv", dtype=int), np.loadtxt(W + "/tall3.tsv", dtype=int)
P = P[:len(pl)]
J, mh = json.load(open(W + "/games.json")), np.load(W + "/tall.npz")["minh"]
game = J["pool_game"]
out = {"pool_states": len(P), "test_states": len(T), "layers": {}}


def index(keys):
    d = collections.defaultdict(set)
    for g, k in zip(game, keys):
        d[k].add(g)
    return d


def hits(d, keys):
    return np.array([bool(d.get(k, set()) - set(g)) for k, g in zip(keys, J["test_games"])])


rows = lambda a: [tuple(x) for x in a["rows"].tolist()]
pr, tr, ph, th = rows(P), rows(T), P["hold"].tolist(), T["hold"].tolist()
fd = index(list(zip(pr, ph)))
full = hits(fd, list(zip(tr, th)))
bands = {">=6": mh >= 6, ">=10": mh >= 10, ">=14": mh >= 14}
out["full_key"] = {b: float(full[m].mean()) for b, m in bands.items()}
out["full_distinct_pool"] = len(fd)
for n in range(1, 6):
    pc, tc = np.maximum(pl[:, n] - 1, 0).tolist(), np.maximum(tl[:, n] - 1, 0).tolist()
    pk, tk = [(r[c:], h) for r, c, h in zip(pr, pc, ph)], [(r[c:], h) for r, c, h in zip(tr, tc, th)]
    d = index(pk)
    cut = hits(d, tk)
    # content only (rows without the empty ones on top), ceiling not higher than here: a lower bound could be reused
    e = collections.defaultdict(list)
    strip = lambda r: r[:max((i + 1 for i, v in enumerate(r) if v), default=0)]
    for g, (r, h), c in zip(game, pk, pc):
        e[strip(r), h].append((c, g))
    low = np.array([any(c2 >= c and g not in gs for c2, g in e.get((strip(r), h), ())) for (r, h), c, gs in zip(tk, tc, J["test_games"])])
    out["layers"][f"P{n}"] = dict(distinct_pool=len(d), distinct_tests=len(set(tk)), **{b: dict(cropped=float(cut[m].mean()), cropped_lower_ceiling=float(low[m].mean()), rows=float(np.mean(np.array(tc)[m]))) for b, m in bands.items()})
out["distinct_tests_full"] = len(set(zip(tr, th)))
json.dump(out, open(W + "/keys.json", "w"), indent=1)
print(json.dumps(out, indent=1))
