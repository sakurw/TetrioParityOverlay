"""Which training inputs contain games of the one-shot sample? Exact game identity; ids stay in memory, only row numbers are written.
Output: results/m2/acceptance-final/final-games-real-npz-train-rows.npz (row numbers of real.npz train_* that belong to the sample's games)
and independence.json."""
import inspect
import json
import os
import shutil
import tempfile

import numpy as np

import acceptance as A
import acceptance_final as F

# 1. the same draw again, this time keeping the game ids; it must give the same bytes
src = inspect.getsource(F.sample)
a1 = "    fresh = [g for k, g in games.items() if k not in bad]"
assert src.count(a1) == 1
src = src.replace(a1, "    global IDS\n    IDS = [k for k in games if k not in bad]\n" + a1)
a2 = '    _, game = np.unique([S[k][4] for k in i], return_inverse=True)\n'
assert src.count(a2) == 1
src = src.replace(a2, a2 + "    global GI\n    GI = np.array([S[k][4] for k in i])\n")
tmp, real = tempfile.mkdtemp(), F.D
shutil.copy(os.path.join(real, "frozen.json"), tmp)
ns = dict(vars(F))
ns["D"] = tmp
exec(compile(src, "sample", "exec"), ns)
ns["sample"]()
same = open(os.path.join(tmp, "states49.bin"), "rb").read() == open(os.path.join(real, "states49.bin"), "rb").read()
assert same, "the draw was not reproduced"
state_game = np.array(ns["IDS"], object)[ns["GI"]]
final = set(state_game)
shutil.rmtree(tmp)

# 2. games behind every training input
P = {c: i for i, c in enumerate("ijlostz")}
key = lambda r, h, w: np.asarray(r, np.uint16).tobytes() + bytes([int(h)]) + bytes(int(x) for x in w)      # noqa: E731
st = np.load(os.path.join(A.M2, "m6", "starts.npz"))
boards = {r.astype(np.uint16).tobytes() for r in st["train_rows"]}
pop = np.fromfile(os.path.join(A.XF, "population.bin"), A.REC)
top = 20 - (pop["rows"][:, ::-1] != 0).argmax(1) * pop["rows"].any(1)
popk = {key(r["rows"], r["hold"], r["w"]) for r in pop[top >= 8]}
num, rec, gid, split_train, supply, in_pop = {}, [], [], set(), set(), set()
for line in open(os.path.join(A.M2, "boards_full.jsonl"), encoding="utf-8"):
    e = json.loads(line)
    num.setdefault(e["id"], len(num))
    r = list(e["rows"])
    while r and r[-1] == 0:
        r.pop()
    ok20 = len(r) <= 20 and all(0 <= v < 1023 for v in r)
    if e["split"] == "train":
        split_train.add(e["id"])
        if ok20:
            assert np.array(r + [0] * (20 - len(r)), np.uint16).tobytes() in boards
            supply.add(e["id"])
    if not ok20 or len(e["next"]) < 5:
        continue
    rows, h, w = r + [0] * (20 - len(r)), 7 if e["hold"] is None else P[e["hold"]], [P[e["cur"]]] + [P[c] for c in e["next"][:5]]
    if key(rows, h, w) in popk:
        in_pop.add(e["id"])
    rec.append(rows + [h] + w + [sum(1 << P[c] for c in e["bag_rem"])])
    gid.append(e["id"])
print("games", len(num), "| final sample", len(final), "| games that supplied train_rows", len(supply), "| overlap", len(final & supply), "| with any training-split row", len(final & split_train))

# 3. rows of real.npz train_* (built as m6_netstudy_data.make_real does)
t, n = np.array(rec, np.int32), len(num)
g = np.array([num[x] for x in gid])
test = np.isin(g, np.random.default_rng(1).permutation(n)[:max(n // 8, 1)])
b, ok = t[:, 27] | (1 << t[:, 21]), np.ones(len(t), bool)
for k in range(6):
    ok &= (b >> t[:, 21 + k] & 1) == 1
    b = b & ~(1 << t[:, 21 + k])
    b[b == 0] = 127
z = np.load(os.path.join(A.M2, "m6-netstudy", "real.npz"))
k = ~test & ok
assert (t[k, :20] == z["train_rows"]).all() and (t[k, 21:27] == z["train_win"]).all() and (t[k, 20] == z["train_hold"]).all(), "real.npz not reproduced"
fin = np.array([x in final for x in gid])
rows = np.nonzero(fin[k])[0]
np.savez_compressed(os.path.join(real, "final-games-real-npz-train-rows.npz"), rows=rows)
print("real.npz train rows", int(k.sum()), "of the sample's games", len(rows), "| sample games with training rows there", len({x for x, m in zip(np.array(gid, object)[k], fin[k]) if m}), "| games in its test part", len({x for x, m in zip(np.array(gid, object)[test & ok], fin[test & ok]) if m}))
other = os.path.join(A.M2, "exact-labels", "final-sample-games-rows.npz")
if os.path.exists(other):
    o = np.load(other)["rows"]
    print("list made by exact_fullboard2/labels_select.py:", len(o), "| missing from it", len(np.setdiff1d(rows, o)), "| too many", len(np.setdiff1d(o, rows)))

# 4. per state
S = np.fromfile(os.path.join(real, "states48.bin"), A.REC)
zz = np.load(os.path.join(real, "states.npz"))
stop = 20 - (S["rows"][:, ::-1] != 0).argmax(1) * S["rows"].any(1)
twin = np.array([r["rows"].tobytes() in boards for r in S])
order = np.array([x in in_pop for x in state_game])
np.savez(os.path.join(real, "independence.npz"), same_board_as_a_training_start=twin, game_in_order_net_data=order, board_in_order_net_range=stop >= 8)
out = {"draw_reproduced": same, "final_games": len(final), "games_supplying_train_rows": len(supply), "overlap_train_rows": len(final & supply), "states_with_a_board_equal_to_a_training_start": int(twin.sum()),
       "of_these_empty": int((twin & ~S["rows"].any(1)).sum()), "order_net": {"games_in_population_bin": len(final & in_pop), "states_of_these_games": int(order.sum()), "states_with_top_8_or_more": int((stop >= 8).sum()), "population_share_top_under_8": round(float(zz["w"][stop < 8].sum()), 4)}}
json.dump(out, open(os.path.join(real, "independence.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
