"""How often the words of the overlay about the next T-spin come true in played games (docs/patches/README_METRICS_DISPLAY_20261222.md).
Reads results/m2/m6/evals1/test-final-states.npz (m6_evals.py test: 1,200 states x 32 games, root move by the training player) and
app-root-games.txt (1,600 states x 8 games, root move by the search of the app without its time limit, then the training player;
2 of the 8 games are played on to 10 T-spins); app-model-root-games.txt: the
first 1,000 of these states with the root move by the net in results/m2/app-model. Bands: lowest column 0-2, 3-5, 6-9, 10+. "shown" and "right" are weighted with the replay mix."""
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "m2", "m6", "evals1")
SHARE = np.array([.4802, .2056, .1933, .1210])


def row(name, band, sel, hit):
    part = [sel & (band == k) for k in range(4)]
    shown = np.array([p.sum() / (band == k).sum() for k, p in enumerate(part)])
    right = np.array([hit[p].mean() if p.any() else np.nan for p in part])
    w = SHARE * shown
    print(f"{name:10s} shown {w.sum():.3f} right {np.nansum(w * right) / max(w.sum(), 1e-9):.3f} | " + " ".join(f"{s:.2f}/{r:.2f}({p.sum()})" for s, r, p in zip(shown, right, part)))


def table(title, band, kinds, next_t, now, t_on_move, kind_rate, t_rate):
    print(title, "(per band: shown/right(states))")
    for k, n in enumerate(("mini", "TSS", "TSD", "TST")):
        for t in (.6, .7, .75, .8, .9):
            row(f"{n} >= {t}", band, (kinds[:, k] >= t) & ~now, kind_rate[:, k])
    for t in (.6, .7, .75, .8, .9):
        row(f"D1 >= {t}", band, (next_t >= t) & ~t_on_move, t_rate)
    for t in (.4, .3, .25, .2, .1):
        row(f"D1 <= {t}", band, (next_t <= t) & ~t_on_move, 1 - t_rate)


z = np.load(os.path.join(D, "test-final-states.npz"))
p, y = z["pred"], z["played"]
table("final check, training player", z["band"], p[:, 20:24], p[:, 40], p[:, 24] >= 1 - 1e-9, z["pieces"][:, 0] == 5, y[:, 20:24], y[:, 40])
def app(title, name):
    rows = [x.rstrip().split(";") for x in open(os.path.join(D, name))]      # state;band;current is T;T-spin now;kinds;next T;F7;Q1;spins;games
    games = [[list(map(int, g.split(","))) for g in r[9].split("|")] for r in rows]          # kind, turn of it, next T spun, played on, spins, full double or triple
    band, f = np.array([int(r[1]) for r in rows]), lambda k: np.array([float(r[k]) for r in rows])
    table(title, band, np.array([[float(x) for x in r[4].split(",")] for r in rows]), f(5), f(3) == 1, f(2) == 1,
          np.array([[np.mean([g[0] == k for g in s]) for k in (1, 2, 3, 4)] for s in games]), np.array([np.mean([g[2] == 1 for g in s]) for s in games]))
    if not any(g[3] for g in games[0]):
        return
    long = [[g for g in s if g[3]] for s in games]
    for n, a, b in (("F7", f(6), [np.mean([0 < g[1] <= 7 for g in s]) for s in games]), ("Q1", f(7), [np.mean([g[5] for g in s]) for s in long]), ("spins", f(8), [np.mean([g[4] for g in s]) for s in long])):
        e, b = a - np.array(b), np.array(b)
        m = [(a[band == k].mean(), b[band == k].mean(), 1.96 * e[band == k].std(ddof=1) / (band == k).sum() ** .5) for k in range(4)]
        print(f"{n:6s} predicted/played: mix {SHARE @ [x[0] for x in m]:.3f}/{SHARE @ [x[1] for x in m]:.3f} | " + " ".join("%.3f/%.3f+-%.3f" % x for x in m))


app("root move by the app, run9-b", "app-root-games.txt")
app("root move by the app, average of run 9 / 10 / 11", "app-model-root-games.txt")
