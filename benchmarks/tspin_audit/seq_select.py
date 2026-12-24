"""Pairs of consecutive positions from the development games (v3's boards.jsonl; not the reserved files), for the measurement of
what is ready when the next piece appears: seq_select.py -> results/m2/tspin-audit/seq-states.tsv (line 2j = position, 2j + 1 = the
next one of the same game) and seq-pairs.json (frames from the appearance of the piece to its lock, garbage in between)."""
import json, os
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2")
P = "ijlostz"
games = {}
for l in open(os.path.join(D, "acceptance-v3", "boards.jsonl")):
    r = json.loads(l)
    games.setdefault(r["id"], []).append(r)
rng = np.random.default_rng(20261224)
ids = sorted(games)
rng.shuffle(ids)
lines, pairs = [], []
for g in ids:
    seq = games[g]
    ok = [t for t in range(8, len(seq) - 2) if seq[t + 1]["i"] == seq[t]["i"] + 1 and seq[t + 2]["i"] == seq[t]["i"] + 2 and len(seq[t]["next"]) == 5 and len(seq[t + 1]["next"]) == 5
          and max(len(seq[t]["rows"]), len(seq[t + 1]["rows"])) <= 18]
    if not ok:
        continue
    t = int(rng.choice(ok))
    for j, s in enumerate((seq[t], seq[t + 1])):
        rows = s["rows"] + [0] * (20 - len(s["rows"]))
        hold = P.index(s["hold"]) if s["hold"] else 7
        lines.append(f"{2 * len(pairs) + j}\t{','.join(map(str, rows))}\t{P.index(s['cur'])}\t{hold}\t0\t{','.join(str(P.index(c)) for c in s['next'])}\t0\t-")
    # the piece of position t is on the board from its appearance (the lock before) to its own lock = the frame of position t + 1
    pairs.append({"life_frames": seq[t + 1]["f"] - seq[t]["f"], "next_life_frames": seq[t + 2]["f"] - seq[t + 1]["f"], "garbage_before_next": seq[t + 1]["gIn"], "height": len(seq[t]["rows"])})
    if len(pairs) == 120:
        break
out = os.path.join(D, "tspin-audit")
open(os.path.join(out, "seq-states.tsv"), "w", newline="\n").write("\n".join(lines) + "\n")
json.dump(pairs, open(os.path.join(out, "seq-pairs.json"), "w"))
f = np.array([p["life_frames"] for p in pairs])
print(len(pairs), "pairs; life of a piece in frames: median", np.median(f), "10%", np.quantile(f, .1), "90%", np.quantile(f, .9), "| garbage arrives before the next position in", sum(p["garbage_before_next"] > 0 for p in pairs))
