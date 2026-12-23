"""Search and refined values of this machine against those of the PC (reference.npz). Every job runs it first and does not start when it fails.
    selfcheck.py              exit code 0 = passed; also prints positions per second
    selfcheck.py reference    on the PC only: writes reference.npz (GPU, under a minute)"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAKE = sys.argv[1:] == ["reference"]
if MAKE:
    sys.path.insert(0, os.path.dirname(HERE))
else:
    import prelude  # noqa: F401
import numpy as np
import torch

import m6_refine as E_
import m6_refine_player2 as P2

REF = os.path.join(HERE, "reference.npz")


def values(S):
    """Search values, first moves, refined values (m = 1, 2, 4) and B's choices; seconds of the parts."""
    n, t = len(S["rows"]), [time.time()]
    P = P2.Player()
    out = {}
    v, mv = [], []
    for need in (3, 4, 5):
        a = P.search(S["rows"], S["hold"], S["bag"], S["win"], np.full(n, need))[0]
        v.append(np.stack([a[5], a[0]], 1))
        mv.append(np.concatenate([a[1], a[2][:, None], a[3][:, None]], 1))
    out["search"], out["moves"] = np.stack(v), np.stack(mv).astype(np.int16)
    t.append(time.time())
    E, m = P.E, np.zeros((n, 5, 5))
    E.cache.clear()
    for i in range(n):
        for k, p, _, _ in E.lines(S["rows"][i], S["hold"][i], S["bag"][i], S["win"][i], max_m=4, lines=16):
            m[i, k] = p
    out["refined"] = m[:, [1, 2, 4]]
    t.append(time.time())
    base, first = P.search(S["rows"], S["hold"], S["bag"], S["win"], np.full(n, 5), True)
    k = np.nonzero(base[4] & (base[0] > .05) & (base[0] < .95))[0]
    back = np.full(n, -1)
    back[k] = np.arange(len(k))
    f = back[first[0]] >= 0
    P.rng, P.log = np.random.default_rng(5), None
    r, h, s, _, _ = P.choose(P2.ARMS["B"], S["rows"][k], S["hold"][k], S["bag"][k], S["win"][k], np.full(len(k), 5), [x[k] for x in base], [back[first[0][f]], *(x[f] for x in first[1:])])
    out["B"] = np.concatenate([r, h[:, None], s[:, None]], 1).astype(np.int16)
    torch.cuda.synchronize()
    t.append(time.time())
    return out, np.diff(t)


def main():
    if MAKE:
        torch.cuda.set_per_process_memory_fraction(2.8 / 16)
        z = np.load(os.path.join(E_.C.M2, "refit-w5", "play.npz"))     # displays of old replays, 30% after HOLD; only boards and pieces are kept
        i = np.random.default_rng(8).permutation(np.load(os.path.join(E_.C.M2, "refit-w5", "index-play-P5.npy")))[:96]
        S = {k: z[k][i].astype(np.int16 if k == "rows" else np.int64) for k in ("rows", "hold", "bag", "win")}
        out, t = values(S)
        again = values(S)[0]
        np.savez_compressed(REF, **S, **{"ref_" + k: v for k, v in out.items()}, seconds=t)
        print("written", len(i), "positions; the same machine twice: search", np.abs(out["search"] - again["search"]).max(), "refined", np.abs(out["refined"] - again["refined"]).max(), "s", t.round(1))
        return 0
    q = np.load(REF)
    S = {k: q[k] for k in ("rows", "hold", "bag", "win")}
    out, t = values(S)
    out, t = values(S)                                              # the first pass also compiles and warms up
    d, r = np.abs(out["search"] - q["ref_search"]), np.abs(out["refined"] - q["ref_refined"])
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda, "search: largest, share over .01": [round(float(d.max()), 4), round(float((d > .01).mean()), 4)],
           "refined: median, share over .05, mean signed": [round(float(np.median(r)), 5), round(float((r > .05).mean()), 4), round(float((out["refined"] - q["ref_refined"]).mean()), 4)],
           "first moves equal": round(float((out["moves"] == q["ref_moves"]).all(2).mean()), 4), "choices of B equal": round(float((out["B"].shape == q["ref_B"].shape) and (out["B"] == q["ref_B"]).all(1).mean()), 4),
           "seconds here / PC: search, refined, B": [round(float(a / b), 2) for a, b in zip(t, q["seconds"])]}
    # bfloat16 products differ a little between GPUs. A search value may move by a few thousandths; now and then another line wins. A wrong kernel or bag moves many values by much more.
    ok = (d > .01).mean() <= .01 and np.median(r) <= .003 and (r > .05).mean() <= .04 and abs((out["refined"] - q["ref_refined"]).mean()) <= .004 and res["first moves equal"] >= .95 and res["choices of B equal"] >= .9
    print(json.dumps(res | {"passed": bool(ok)}, indent=1), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
