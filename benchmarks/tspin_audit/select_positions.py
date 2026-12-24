"""Positions of the T-spin suggestion audit: 500 drawn as in play (probability = the weight of v3's draw) and 300 more with the lowest
column at 6 or higher, from v3's 1,600 positions (development data since v3's report). Output: the lines of states.tsv (the index stays
v3's) and positions.json (index, height band, after HOLD, group)."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2")
OUT = os.path.join(D, "tspin-audit")
s = np.load(os.path.join(D, "acceptance-v3", "states.npz"))
lines = open(os.path.join(D, "acceptance-v3", "states.tsv")).read().split("\n")[:1600]
rng = np.random.default_rng(20261224)
play = rng.choice(1600, 500, replace=False, p=s["w"] / s["w"].sum())
rest = np.setdiff1d(np.flatnonzero(s["minh"] >= 6), play)
tall = rng.choice(rest, 300, replace=False)
pick = np.concatenate([play, tall])
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "states.tsv"), "w", newline="\n").write("\n".join(lines[i] for i in pick) + "\n")
json.dump([{"i": int(i), "minh": int(s["minh"][i]), "after_hold": int(s["after_hold"][i]), "group": "play" if j < 500 else "tall"} for j, i in enumerate(pick)],
          open(os.path.join(OUT, "positions.json"), "w"))
print(len(pick), "positions;", "play: 6+", int((s["minh"][play] >= 6).sum()), "after HOLD", int(s["after_hold"][play].sum()), "| tall: after HOLD", int(s["after_hold"][tall].sum()))
