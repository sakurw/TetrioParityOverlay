"""Which states of the formal test v3 come from games played under other rules than all-mini+ (rooms with 'all+' or 'handheld').

Written while the games of v3 were still being played and before any result was visible. It reads the replays' options only, repeats the draw to link
states to games, and stores one flag per state plus the weights of the population without those games. It prints counts only and changes no v3 file.
    python acceptance_v3_rulesets.py        (TETRIO_REPLAYS = replay folder)
"""
import hashlib
import json
import os
import re

import numpy as np

import acceptance as A
import acceptance_v3 as V

D = os.path.join(A.M2, "acceptance-v3")
root, target = os.environ["TETRIO_REPLAYS"], set()
for n in sorted(os.listdir(root)):
    if not n.endswith(".ttrm") or (re.findall(r"20\d\d-\d\d-\d\d", n) or [""])[-1] < V.CUT:
        continue
    for ri, rd in enumerate(json.load(open(os.path.join(root, n), encoding="utf-8"))["replay"]["rounds"]):
        for p in rd:
            o = (p.get("replay") or {}).get("options")
            if o and o.get("spinbonuses", "all-mini+") == "all-mini+" and o.get("kickset", "SRS+") == "SRS+":
                target.add(hashlib.sha256(f"{n}#{ri}#{o['gameid']}".encode()).hexdigest()[:12])

keep = set(json.load(open(os.path.join(D, "fresh.json"))))
games = [(k, g) for k, g in sorted(V.positions(os.path.join(D, "boards.jsonl")).items()) if k in keep]
S = []                                                      # (rows, game, turn), in the order of V.draw
for gi, (_, g) in enumerate(games):
    g.sort(key=lambda x: x[0])
    for k, (i, nx, held, s) in enumerate(g):
        if s is None:
            continue
        S.append((s["rows"], gi, i))
        if held and (s["hold"] != 7 or k + 1 < len(g) and g[k + 1][1][:3] == nx[2:]):
            S.append((s["rows"], gi, i))
h = np.concatenate([A.min_height(x) for x in np.array_split(np.array([s[0] for s in S], np.uint16), 40)])
q = json.load(open(os.path.join(V.ROOT, "benchmarks", "results", "acceptance-v3-frozen.json"), encoding="utf-8"))["plan"]
seed = json.load(open(os.path.join(D, "draw.done.json")))["seed_from"]
rng = np.random.default_rng(int(seed[:15], 16))
part = [rng.choice(len(S), min(q["uniform"], len(S)), replace=False)]
for lo, hi, n in q["extra"]:
    c = np.setdiff1d(np.nonzero((h >= lo) & (h <= hi))[0], np.concatenate(part))
    part.append(rng.choice(c, min(n, len(c)), replace=False))
i = rng.permutation(np.concatenate(part))
z = np.load(os.path.join(D, "states.npz"))
assert (z["minh"] == h[i]).all() and (z["turn"] == np.array([S[k][2] for k in i])).all() and (z["game"] == np.unique([S[k][1] for k in i], return_inverse=True)[1]).all()
ok_game = np.array([k in target for k, _ in games])
ok_pos, ok = ok_game[[s[1] for s in S]], ok_game[[S[k][1] for k in i]]
band = z["band"]
share = np.bincount(np.digitize(h[ok_pos], [6, 10]), minlength=3) / ok_pos.sum()
w = np.where(ok, (share / np.maximum(np.bincount(band[ok], minlength=3), 1))[band], 0)
np.savez(os.path.join(A.M2, "acceptance-v3-rulesets.npz"), target=ok, w=w)
print("games", len(games), "of other rules", int((~ok_game).sum()), "| states", len(ok), "of other rules", int((~ok).sum()), "per height class", np.bincount(band[~ok], minlength=3).tolist())
print("weight of those states in the headline:", round(float(z["w"][~ok].sum() / z["w"].sum()), 4), "| population by height class without them", share.round(4).tolist())
