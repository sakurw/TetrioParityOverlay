"""Raw refined material for the W5 game sets (docs/REFINER_B2_20261224.md): 1 and 2 first moves, 32 lines, m = 1 .. 4, no second-move choice; P_4 and P_5; positions after HOLD included
(hold 8 + piece = the piece that may not be swapped now). The same generator as m6_refine_b.py; nothing is scored here and no result of any player is read.
    m6_refine_b2.py gen <data.npz> <out folder>      every set of data.npz (<set>_P<n>_rows, _hold, _bag, _win), chunks are kept, the same command goes on; STOP file in the out folder ends it
    m6_refine_b2.py tiny <data.npz>"""
import os
import sys
import time

import numpy as np

import m6_refine_b as G

a = sys.argv[1:]


def sets(z):
    return sorted({k[:-5] for k in z.files if k.endswith("_rows")})


def gen():
    z, out = np.load(a[1]), a[2]
    os.makedirs(out, exist_ok=True)
    Sx, stop = G.S(), os.path.join(out, "STOP")
    for name in sets(z):
        f = os.path.join(out, name + ".npz")
        if os.path.exists(f):
            continue
        r, h, g, w, n = z[name + "_rows"].astype(np.int16), z[name + "_hold"].astype(np.int64), z[name + "_bag"].astype(np.int64), z[name + "_win"].astype(np.int64), int(name[-1])
        parts = []
        for s in range(0, len(r), 64):
            p = f"{f}.{s:05d}.npz"
            if not os.path.exists(p):
                if os.path.exists(stop):
                    sys.exit("stop file")
                t, e = time.time(), min(s + 64, len(r))
                o = G.generate(Sx, r[s:e], h[s:e], g[s:e], w[s:e], n, K=2, L=32, second=False, seed=s)
                o["PL"], o["NL"] = o["PL"][:1], o["NL"][:1]
                np.savez_compressed(p + ".tmp.npz", **o)
                os.replace(p + ".tmp.npz", p)
                print(name, s, e, round(time.time() - t, 1), "s", flush=True)
            parts.append(np.load(p))
        np.savez_compressed(f, **{k: np.concatenate([q[k] for q in parts], 1 if k in ("PL", "NL") else 0) for k in parts[0].files})
        print("written", f, flush=True)
    print("ALLDONE", flush=True)


def tiny():
    z = np.load(a[1])
    Sx = G.S()
    for name in sets(z):
        k = np.nonzero(z[name + "_hold"] >= 8)[0][:3] if (z[name + "_hold"] >= 8).any() else np.arange(3)
        r, h, g, w = z[name + "_rows"][k].astype(np.int16), z[name + "_hold"][k].astype(np.int64), z[name + "_bag"][k].astype(np.int64), z[name + "_win"][k].astype(np.int64)
        o = G.generate(Sx, r, h, g, w, int(name[-1]), K=2, L=32, second=False)
        y = [list(Sx.E.lines(r[p], int(h[p]), int(g[p]), w[p], need=(int(name[-1]),), max_m=1, skip=2.0)) for p in range(len(k))]
        print(name, "hold", h.tolist(), "root", np.round(o["p0"], 4).tolist(), [round(q[0][1][int(name[-1]) - 1], 4) for q in y], "m 1", np.round(np.nanmean(np.where(o["have"], o["P1"][:, 0], np.nan), 1), 4).tolist(),
              [round(q[1][1][int(name[-1]) - 1], 4) for q in y], flush=True)
    print("ok")


if __name__ == "__main__":
    {"gen": gen, "tiny": tiny}[a[0]]()
