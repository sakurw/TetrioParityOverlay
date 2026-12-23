"""Formal test v3, AFTER its report: are its standard errors too small because some games were recorded twice, or because the two players of a round get the same pieces?
The report resamples whole replay ids. Here the headline lines once more with standard errors over ids, real games, rounds and replay files, and with only one recording of every game.
Decides nothing. (docs/DUPLICATE_GAMES_20261224.md)
    acceptance_v3_clusters.py [--test]     -> results/acceptance-v3-clusters.json     (TETRIO_REPLAYS: also over files)"""
import json
import os
import sys

import numpy as np

import acceptance_v3_extra as X
import replay_real_games as G

z = X.ready()                                                  # stops before the official report is complete
D, V = X.D, X.V
s, v, lo, hi, L = X.judged(z)
k = V.judge(v, L, lo, hi)
out = V.left_out(k, v, hi)
fresh = sorted(json.load(open(os.path.join(D, "fresh.json"))))
t = G.build(os.path.join(D, "boards.jsonl"))
at = {x: i for i, x in enumerate(t["ids"])}


def game_ids():
    """Replay id of every state: the draw is repeated from its seed (as in acceptance_v3_extra.link)."""
    keep, S = set(fresh), []
    for gi, (_, g) in enumerate([(a, g) for a, g in sorted(V.positions(os.path.join(D, "boards.jsonl")).items()) if a in keep]):
        g.sort(key=lambda x: x[0])
        for j, (i, nx, held, p) in enumerate(g):
            if p is not None:
                S.append((p["rows"], gi, i))
                if held and (p["hold"] != 7 or j + 1 < len(g) and g[j + 1][1][:3] == nx[2:]):
                    S.append((p["rows"], gi, i))
    h = np.concatenate([X.A.min_height(x) for x in np.array_split(np.array([x[0] for x in S], np.uint16), 40)])
    rng = np.random.default_rng(int(json.load(open(V.marker("draw")))["seed_from"][:15], 16))
    part = [rng.choice(len(S), min(z["plan"]["uniform"], len(S)), replace=False)]
    for a, b, n in z["plan"]["extra"]:
        c = np.setdiff1d(np.nonzero((h >= a) & (h <= b))[0], np.concatenate(part))
        part.append(rng.choice(c, min(n, len(c)), replace=False))
    i = rng.permutation(np.concatenate(part))
    assert (s["minh"] == h[i]).all() and (s["turn"] == [S[j][2] for j in i]).all(), "the repeated draw differs"
    return np.array([at[fresh[S[j][1]]] for j in i])


n = game_ids()
assert (np.unique(n, return_inverse=True)[1].max() == s["game"].max()) and len(set(zip(n.tolist(), s["game"].tolist()))) == len(set(n.tolist()))
groups = {"replay ids (as in the report)": n, "real games": t["real"][n], "rounds": t["round"][n]}
folder = os.environ.get("TETRIO_REPLAYS", "")
if os.path.isdir(folder):
    groups["replay files"] = X.link(z, folder)[0]
b = np.fromfile(os.path.join(D, "states49.bin"), np.uint8).reshape(-1, 49)
first = np.zeros(len(n), bool)
first[np.unique(b, axis=0, return_index=True)[1]] = True
J = {"states": len(n), **{f"number of {a}": int(len(np.unique(g))) for a, g in groups.items()}, "states of games that are in the sample under two ids": int(sum(len(np.unique(n[t["real"][n] == g])) > 1 for g in t["real"][n])), "states drawn twice": int((~first).sum()), "lines": {}}
good = ((k != 1) & (k != 5)).all(1)
for m, (x, d) in {"goal": (((k == 0) | (k == 2)).all(1), first | True), "1a": (good, ~out), "1b": (good, first | True), "some value wrong": ((k == 1).any(1), first | True), "some value wrong, min height 0-5": ((k == 1).any(1), s["band"] == 0)}.items():
    w = s["w"] * d
    r = J["lines"][m] = {"%": round(100 * float((w * x).sum() / w.sum()), 2), "% with every state once": round(100 * float((w * x * first).sum() / (w * first).sum()), 2)}
    for a, g in groups.items():
        u, i = np.unique(g, return_inverse=True)
        B = np.random.default_rng(0).multinomial(len(u), np.full(len(u), 1 / len(u)), 4000)
        r["se over " + a] = round(100 * float(np.std((B @ np.bincount(i, w * x)) / np.maximum(B @ np.bincount(i, w), 1e-12))), 2)
V.write(os.path.join(X.RES, "acceptance-v3-clusters.json"), J)
print(json.dumps(J, indent=1))
