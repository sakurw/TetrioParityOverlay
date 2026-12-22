"""One-off: drops what the room() bug of 2026-12-22 could have touched from the solver output (old files: unsound-20261222/).

The bug capped the room at 18 non-T pieces on boards whose highest column is <= 12. Up to 18 such pieces can come before the
2nd T, so P_1, P_2 and every lower bound are right. P_3 is touched only if the start itself has highest column <= 12
(stacks do not get lower before the first T-spin). P_4, P_5 can be touched on any board, except where P_3 = 0 decides them.
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "m2", "exact-fullboard")
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
for tsv, name in (("A", "A-population"), ("B", "B-tall"), ("A-long", "A-population")):
    r = np.fromfile(os.path.join(OUT, name + ".bin"), D)["rows"]
    top = 20 - (r[:, ::-1] != 0).argmax(1)
    st = {}
    for line in open(os.path.join(OUT, "unsound-20261222", tsv + ".tsv")):
        x = line.rstrip("\n").split("\t")
        st.setdefault(int(x[0]), {})[x[1]] = x
    keep, again = [], 0
    for i, v in st.items():
        if "end" not in v:
            continue
        lo3, hi3 = float(v["3"][2]), float(v["3"][3])
        dead = hi3 < 1e-4
        higher = "4" in v
        if top[i] <= 12 or (higher and not dead and hi3 - lo3 <= 1e-4):
            again += 1                                    # P_3 touched, or P_4 / P_5 were really searched: solve again
            continue
        for k in "12345":
            if k in v:
                x = list(v[k])
                if k in "45" and not dead:                # only skimmed after an open P_3: forget the upper bound
                    x[3], x[8] = v["3"][3], "open"
                keep.append("\t".join(x))
        keep.append(f"{i}\tend")
    open(os.path.join(OUT, tsv + ".tsv"), "w", newline="\n").write("\n".join(keep) + "\n")
    print(tsv, "states", len(st), "kept", sum(l.endswith("end") for l in keep), "to solve again", again)
