"""Error anatomy: prints the worst test states for reading by hand (CPU): board, pieces, values, and for every player (net and
search) the result, the board after its first moves (most frequent one) and where its lost games ended.
    error_anatomy_states.py <from> <to>       places in the list of the worst states of run10 24:5"""
import os
import sys
from collections import Counter

import numpy as np

import error_anatomy as E

P = "IJLOSTZ.-"
TAGS = {"more": "run9 64:5", "pavg": "avg 64:5", "p10": "run10 64:5", "p9wide": "run9 256:5"}


def board(rows, lo=0):
    h = max([i for i in range(20) if rows[i]] + [0]) + 1
    return [f"{y + 1:2d} " + "".join("#" if int(rows[y]) >> x & 1 else "." for x in range(10)) for y in range(min(20, h + 1) - 1, lo - 1, -1)]


def side(blocks):
    n = max(map(len, blocks))
    return "\n".join("   ".join(f"{y:24s}" for y in r) for r in zip(*[[""] * (n - len(x)) + x for x in blocks]))


def main():
    s = np.load(os.path.join(E.D, "scored.npz"))
    q = np.load(os.path.join(E.D, "search.npz"))
    m, se, e = s["m"], s["se"], s["run10"] - s["m"]
    w = np.load(os.path.join(E.D, "worst.npy"))
    w = w[np.argsort(-(np.abs(e[w]) - 1.5 * se[w]))]
    S = E.test_states()
    Z = {t: [dict(np.load(os.path.join(E.D, f))) for f in sorted(os.listdir(E.D)) if f.startswith(t + "-") and f.endswith(".npz") and "tmp" not in f] for t in TAGS}
    for k in range(int(sys.argv[1]), int(sys.argv[2])):
        i = w[k]
        r0 = S["rows"][i]
        occ = (r0[:, None].astype(int) >> np.arange(10)) & 1
        h = (occ * np.arange(1, 21)[:, None]).max(0)
        lo = max(0, int(h.min()) - 5)
        print(f"\n===== {k}: state {i}  hold {P[S['hold'][i]]}  pieces {' '.join(P[x] for x in S['win'][i])}  bag before {''.join(P[p] for p in range(7) if S['g0'][i] >> p & 1)}  filled {occ.sum()}  "
              f"values run9 {q['run9'][-1500 + i]:.2f} run10 {q['run10'][-1500 + i]:.2f} avg {q['avg'][-1500 + i]:.2f} avg64 {q['avg_64'][-1500 + i]:.2f} by7 " + " ".join(f"{P[p]}{v:.2f}" for p, v in enumerate(q["avg_by7"][-1500 + i]) if v == v))
        blocks = [["root"] + board(r0, lo)]
        for t, z0 in Z.items():
            y, sp, first, ln, vals = [], [], [], [], []
            for z in z0:
                g = np.nonzero(z["state"] == i)[0]
                if not len(g):
                    continue
                y += z["y"][g, 4].tolist(); sp += z["spins"][g].tolist()
                for a in g:
                    p = np.nonzero(z["p_game"] == a)[0]
                    p = p[np.argsort(z["p_t"][p])]
                    first.append((z["p_rows"][p[1]].tobytes() if len(p) > 1 else b"", int(z["p_hold"][p[1]]) if len(p) > 1 else 9, z["p_rows"][p[6]].tobytes() if len(p) > 6 else b"", int(z["p_hold"][p[6]]) if len(p) > 6 else 9, int(z["p_need"][p[6]]) if len(p) > 6 else 0))
                    ln.append(len(p)); vals.append(float(z["p_v"][p[6]]) if len(p) > 6 else 0)
            if not y:
                continue
            y = np.array(y)
            print(f"  {TAGS[t]:11s} {y.mean():.2f} ± {y.std(ddof=1) / len(y) ** .5:.2f}  T-spins {np.bincount(sp, minlength=6).tolist()}  value after 6 moves {np.mean(vals):.2f}")
            a1, a6 = Counter((f[0], f[1]) for f in first).most_common(1)[0], Counter((f[2], f[3], f[4]) for f in first).most_common(1)[0]
            for (b, hd, *nd), c, nm in ((a1[0], a1[1], "1"), (a6[0], a6[1], "6")):
                if b:
                    blocks.append([f"{TAGS[t].replace(' ', '/')} m{nm} {c}/{len(y)}", f"hold {P[hd & 7]}" + (f" left {nd[0]}" if nd else "")] + board(np.frombuffer(b, np.int16), lo))
        print(side(blocks))


if __name__ == "__main__":
    main()
