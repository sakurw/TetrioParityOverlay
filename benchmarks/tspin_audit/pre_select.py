"""Pairs of consecutive positions from the development games (v3's boards.jsonl; not the reserved files) for the pre-search prototype:
pre_select.py [pairs = 600] -> results/m2/tspin-audit/pre-pairs.tsv (line 2j = position, 2j + 1 = the next one of the same game) and
pre-pairs.json (frames the piece lived, garbage before the next position, the piece that was placed, whether HOLD was used)."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
P = "ijlostz"
games = {}
for l in open(os.path.join(D, "acceptance-v3", "boards.jsonl")):
    r = json.loads(l)
    games.setdefault(r["id"], []).append(r)
rng = np.random.default_rng(2026122402)
ids = sorted(games)
rng.shuffle(ids)
lines, pairs = [], []
for g in ids:
    seq = games[g]
    ok = [t for t in range(8, len(seq) - 1) if seq[t + 1]["i"] == seq[t]["i"] + 1 and len(seq[t]["next"]) == 5 and len(seq[t + 1]["next"]) == 5
          and max(len(seq[t]["rows"]), len(seq[t + 1]["rows"])) <= 18]
    if not ok:
        continue
    t = int(rng.choice(ok))
    for j, s in enumerate((seq[t], seq[t + 1])):
        rows = s["rows"] + [0] * (20 - len(s["rows"]))
        hold = P.index(s["hold"]) if s["hold"] else 7
        lines.append(f"{2 * len(pairs) + j}\t{','.join(map(str, rows))}\t{P.index(s['cur'])}\t{hold}\t0\t{','.join(str(P.index(c)) for c in s['next'])}\t0\t-")
    pairs.append({"life_frames": seq[t + 1]["f"] - seq[t]["f"], "garbage_before_next": seq[t + 1]["gIn"], "placed": seq[t]["placed"], "hold_used": seq[t]["hold_used"],
                  "spin": seq[t]["spin"], "lines": seq[t]["lines"], "height": len(seq[t]["rows"])})
    if len(pairs) == N:
        break
out = os.path.join(D, "tspin-audit")
open(os.path.join(out, "pre-pairs.tsv"), "w", newline="\n").write("\n".join(lines) + "\n")
json.dump(pairs, open(os.path.join(out, "pre-pairs.json"), "w"))
f = np.array([p["life_frames"] for p in pairs])
print(len(pairs), "pairs; life of a piece in frames: median", np.median(f), "10%", np.quantile(f, .1), "90%", np.quantile(f, .9),
      "| garbage before the next position in", sum(p["garbage_before_next"] > 0 for p in pairs))
