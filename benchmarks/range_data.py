"""Values, references and real games of v3 and v4 for the shown ranges of undecided values (docs/SHOWN_RANGES_20261224.md). Development data since both reports. CPU only."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "results", "m2", "acceptance-v4", "pack", "benchmarks"))
sys.path.append(HERE)
_argv, sys.argv = sys.argv, ["acceptance_v4.py"]
import acceptance_v4 as Q
sys.argv = _argv
M2 = os.path.join(HERE, "results", "m2")


def rows(path):
    return [x.rstrip("\n").split("\t") for x in open(path)]


def bounds(d, n):
    old, Q.V.F.D = Q.V.F.D, d
    try:
        return Q.R.bounds(n, True)[:2]
    finally:
        Q.V.F.D = old


def best(players, n):
    """Win rate and games of the strongest player that played a position."""
    r, g = np.full((n, 5), np.nan), np.zeros(n, int)
    for q in players:                                         # weakest first
        i = q["games"] > 0
        r[i], g[i] = q["wins"][i] / q["games"][i][:, None], q["games"][i]
    return r, g


def v4():
    d = os.path.join(M2, "acceptance-v4")
    s, X = dict(np.load(os.path.join(d, "states.npz"))), rows(os.path.join(d, "shown-candidate.tsv"))
    c = lambda a: np.array([[float(y) for y in x[a:a + 5]] for x in X])      # noqa: E731
    lo, hi = bounds(d, len(X))
    r, g = best([np.load(os.path.join(d, f"play-{p}.npz")) for p in ("run15", "B")], len(X))
    return dict(v=c(3), cert=c(18) > 0, low=c(31), high=c(36), lo=lo, hi=hi, rate=r, games=g, band=s["band"], w=s["w"], game=s["game"], cut=np.array([x[23] == "1" for x in X]), player=np.ones(len(X), bool))


def v3():
    """W5 on the searches of v3 (as acceptance_v4_forecast.py). Ranges low, high: of the program with W5 and no time limit. player: run15 or B played, not only the weak v2."""
    import refit_w5 as W
    d, f = os.path.join(M2, "acceptance-v3"), os.path.join(M2, "acceptance-v4-forecast", "job", "out")
    s, X = dict(np.load(os.path.join(d, "states.npz"))), rows(os.path.join(d, "shown-candidate.tsv"))
    n = len(X)
    c = lambda a: np.array([[float(y) for y in x[a:a + 5]] for x in X])      # noqa: E731
    t = np.loadtxt(os.path.join(M2, "w5-on-v3", "dev-W5.tsv"))
    m = json.load(open(os.path.join(M2, "candidates", "next", "final-W5", "model.json"), encoding="utf-8"))["shownValue"]["shift"]
    v0, cut = c(3), np.array([x[23] == "1" for x in X])
    v = np.where(cut[:, None], v0, W.w5((v0, np.maximum(np.minimum(t[:, 13:18], 1), v0), s["minh"]), {k: np.array(m["ranges"][k - 1][0]) for k in (4, 5)}))
    lo, hi = bounds(d, n)
    new = dict(wins=np.zeros((n, 5)), games=np.zeros(n, int))
    newB = dict(wins=np.zeros((n, 5)), games=np.zeros(n, int))
    for q in os.listdir(f):
        if q.startswith("part-") and ".tmp" not in q:
            x, to = np.load(os.path.join(f, q)), newB if "-B-" in q else new
            to["wins"][x["index"]], to["games"][x["index"]] = np.stack([(x["reached"] >= k).sum(1) for k in range(1, 6)], 1), x["reached"].shape[1]
    r, g = best([np.load(os.path.join(d, "play-v2-b16d5.npz")), np.load(os.path.join(d, "play-run15-b64d5.npz")), new, np.load(os.path.join(M2, "colab", "supplement-play.npz")), newB], n)
    return dict(v=v, cert=c(18) > 0, low=t[:, 23:28], high=t[:, 28:33], lo=lo, hi=hi, rate=r, games=g, band=s["band"], w=s["w"], game=s["game"], cut=cut, player=(s["band"] > 0) | (new["games"] > 0) | (newB["games"] > 0))


def both():
    """One row per position of v3 and v4; ref = exact value where proven, else the win rate inside the proven bounds; se = its sampling error; mid = undecided value."""
    a, b = v3(), v4()
    b["game"] = b["game"] + a["game"].max() + 1
    z = {k: np.concatenate([a[k], b[k]]) for k in a}
    z["set"] = np.repeat([3, 4], [len(a["v"]), len(b["v"])])
    ex = z["hi"] - z["lo"] <= 1e-4
    z["ref"] = np.where(ex, (z["lo"] + z["hi"]) / 2, np.clip(z["rate"], z["lo"], np.maximum(z["hi"], z["lo"])))
    p = (z["ref"] * z["games"][:, None] + .5) / (z["games"][:, None] + 1)
    z["se"], z["exact"] = np.where(ex, 0, np.sqrt(p * (1 - p) / z["games"][:, None])), ex
    z["mid"] = (z["v"] > .005) & (z["v"] < .995) & ~z["cert"]
    return z
