"""Supplement of the formal test v3 with the stronger player B: `games` games per state, aiming at 5 T-spins; how many T-spins every game reached. Finished parts are kept.
    job_supplement.py [check]      check: loads the data and stops"""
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
GAMES, PER = PLAN["games per state"], 8                             # states per part


def play(P, rows, hold, bag, seq):
    """As m6_refine_player2.Player.play for player B aiming at 5; returns the number of T-spins reached (0..5)."""
    cfg, N = P2.ARMS["B"], len(rows)
    rows, hold, g, left, act = rows.copy(), hold.copy(), bag.copy(), np.full(N, 5), np.arange(N)
    for t in range(P2.CAP):
        if not len(act):
            break
        if os.path.exists(os.path.join(OUT, "STOP")):
            sys.exit("stop file")
        sq = seq[act, t:t + 6].astype(np.int64)
        b, first = P.search(rows[act], hold[act], g[act], sq, left[act], True)
        nr, nh, spin, ok = b[1].copy(), b[2].copy(), b[3].copy(), b[4]
        k = np.nonzero(ok & (b[0] > P2.LOW) & (b[0] < P2.HIGH))[0]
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
    n = len(S["rows"])
    P, t = lambda x: torch.from_numpy(x.astype(np.int64)).to(C.dev), time.time()  # noqa: E731
    player = P2.Player()
    for part, i in enumerate(np.array_split(np.arange(n), -(-n // PER))):
        f = os.path.join(OUT, f"part-{part:03d}.npz")
        if os.path.exists(f):
            continue
        ep = np.repeat(i, GAMES)
        seq = np.concatenate([S["win"][ep][:, :1], C.make_sequences(P(S["bag"][ep]), P(S["win"][ep][:, 1:]), P2.CAP + 8, 260_000 + part)[0].cpu().numpy()], 1)
        player.rng = np.random.default_rng([26, part])
        k = play(player, S["rows"][ep].astype(np.int16), S["hold"][ep].astype(np.int64), S["bag"][ep].astype(np.int64), seq).reshape(len(i), GAMES)
        np.savez(f + ".tmp.npz", index=i, reached=k.astype(np.uint8))
        os.replace(f + ".tmp.npz", f)
        print(json.dumps({"part": part, "states": len(i), "ms per game": round(1000 * (time.time() - t) / k.size, 1)}), flush=True)
        t = time.time()
    r = [np.load(os.path.join(OUT, x)) for x in sorted(os.listdir(OUT)) if x.startswith("part-") and ".tmp" not in x]
    x = np.concatenate([q["reached"] for q in r])
    assert (np.concatenate([q["index"] for q in r]) == np.arange(n)).all() and x.shape == (n, GAMES)
    np.savez(os.path.join(OUT, "result.npz"), number=S["number"], wins=np.stack([(x >= k).sum(1) for k in range(1, 6)], 1), games=np.full(n, GAMES))
    print("done", flush=True)


if __name__ == "__main__":
    print("states", len(S["rows"]), "games per state", GAMES, "after HOLD", int((S["hold"] > 7).sum()))
    if sys.argv[1:] != ["check"]:
        main()
