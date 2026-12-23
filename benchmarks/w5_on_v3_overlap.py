"""No position of the formal test v3 was used to fit or choose W5: checked with replay_real_games.py on real games, not ids. Boards only. -> results/w5-on-v3-overlap.json"""
import json
import os

import numpy as np

import replay_real_games as G

G.quiet()
os.chdir(G.HERE)
D = "results/m2/acceptance-v3/"
fresh = json.load(open(D + "fresh.json"))
z = G.build([G.SRC, D + "boards.jsonl"])
old = G.table()["ids"]
at = {x: i for i, x in enumerate(z["ids"])}
v3 = np.array([at[x] for x in fresh])
S = {m: np.unique(np.load(f"results/m2/refit-w5/{m}.npz")["game"]) for m in ("cal", "play", "playhold", "held", "heldplay", "heldhold")}      # numbers = order of the ids in the old data
J = {"ids of v3": len(v3), "sets of W5 (fit and test)": {}}
assert (z["ids"][:len(old)] == old).all()
b3 = np.fromfile(D + "states49.bin", np.uint8).reshape(-1, 49)
boards = {x.tobytes() for x in b3[:, :40]}
for m, g in S.items():
    b = np.fromfile(f"results/m2/refit-w5/{m}.bin", np.uint8).reshape(-1, 49)
    J["sets of W5 (fit and test)"][m] = {"games": len(g), "real games shared with v3": int(len(np.intersect1d(z["real"][g], z["real"][v3]))), "rounds shared": int(len(np.intersect1d(z["round"][g], z["round"][v3]))),
                                         "boards that are also a board of v3": int(sum(x.tobytes() in boards for x in b[:, :40])), "same position": int(len(set(map(bytes, b)) & set(map(bytes, b3))))}
json.dump(J, open("results/w5-on-v3-overlap.json", "w", newline="\n"), indent=1)
print(json.dumps(J, indent=1))
