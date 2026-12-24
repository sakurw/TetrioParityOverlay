"""Games of the formal test v4 (docs/ACCEPTANCE_V4_PLAN_20261224.md): a fixed number per position and player, aiming at 5 T-spins. The same folder runs on the rented GPU and on the PC.
    job_v4.py [--back] [--theirs <folder>]      --back: from the last part to the first one; --theirs: parts that are there already are not played
    job_v4.py check                             loads the data and stops
Prints which parts are finished, never a result. Stop: file STOP in out/."""
import json
import os
import sys
import time

import prelude
import numpy as np

import m6_common as C
import m6_refine_player2 as P2
from m6_refine_player import bags

OUT = os.path.join(prelude.ROOT, "out")
PLAN, S = json.load(open(os.path.join(prelude.ROOT, "data", "plan.json"))), dict(np.load(os.path.join(prelude.ROOT, "data", "states.npz")))
PER = 8                                                                      # positions per part


def parts():
    """(file, player, positions, seed), the same list everywhere."""
    out = []
    for a, p in enumerate(PLAN["players"]):
        i = np.array(p["index"], int)
        for k, x in enumerate(np.array_split(i, -(-len(i) // PER)) if len(i) else []):
            out.append((f"part-{p['name']}-{k:03d}.npz", p, x, 100_000 * (4 + a) + k))
    return out


def play(P, arm, rows, hold, bag, seq):
    """T-spins reached (0..5) by run15 at 64:5 (arm None) or by a refining player of m6_refine_player2.ARMS."""
    cfg, N = P2.ARMS[arm] if arm else None, len(rows)
    rows, hold, g, left, act = rows.copy(), hold.copy(), bag.copy(), np.full(N, 5), np.arange(N)
    for t in range(P2.CAP):
        if not len(act):
            break
        if os.path.exists(os.path.join(OUT, "STOP")):
            sys.exit(3)
        sq = seq[act, t:t + 6].astype(np.int64)
        b, first = P.search(rows[act], hold[act], g[act], sq, left[act], cfg is not None)
        nr, nh, spin, ok = b[1].copy(), b[2].copy(), b[3].copy(), b[4]
        k = np.nonzero(ok & (b[0] > P2.LOW) & (b[0] < P2.HIGH))[0] if cfg else []
        if len(k):
            back = np.full(len(act), -1)
            back[k] = np.arange(len(k))
            f, a = back[first[0]] >= 0, act[k]
            nr[k], nh[k], spin[k], _, _ = P.choose(cfg, rows[a], hold[a], g[a], sq[k], left[a], [x[k] for x in b], [back[first[0][f]], *(x[f] for x in first[1:])])
        g[act] = bags(g[act], sq[:, 1:2])[:, 0]
        rows[act], hold[act] = np.where(ok[:, None], nr, rows[act]), np.where(ok, nh, hold[act])
        left[act] -= spin & ok
        act = act[ok & (left[act] > 0)]
    return 5 - left


def main():
    import torch
    a = sys.argv[1:]
    theirs = a[a.index("--theirs") + 1] if "--theirs" in a else ""
    os.makedirs(OUT, exist_ok=True)
    T, player = lambda x: torch.from_numpy(x.astype(np.int64)).to(C.dev), P2.Player()  # noqa: E731
    for f, p, i, seed in parts()[::-1 if "--back" in a else 1]:
        q = os.path.join(OUT, f)
        if os.path.exists(q) or theirs and os.path.exists(os.path.join(theirs, f)):
            continue
        t, G, ep = time.time(), p["games"], np.repeat(i, p["games"])
        seq = np.concatenate([S["win"][ep][:, :1], C.make_sequences(T(S["bag"][ep]), T(S["win"][ep][:, 1:]), P2.CAP + 8, seed)[0].cpu().numpy()], 1)
        player.rng = np.random.default_rng(seed)
        k = play(player, p["arm"], S["rows"][ep].astype(np.int16), S["hold"][ep].astype(np.int64), S["bag"][ep].astype(np.int64), seq).reshape(len(i), G)
        np.savez(q + ".tmp.npz", index=i, reached=k.astype(np.uint8))
        os.replace(q + ".tmp.npz", q)
        print(json.dumps({"time": time.strftime("%H:%M"), "part": f, "positions": len(i), "ms per game": round(1000 * (time.time() - t) / k.size, 1), "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    print("positions", len(S["rows"]), {p["name"]: [len(p["index"]), p["games"]] for p in PLAN["players"]}, "parts", len(parts()), flush=True)
    if sys.argv[1:] != ["check"]:
        main()
