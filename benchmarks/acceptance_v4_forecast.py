"""What the formal test v4 would say about W5 on the 1,600 positions of v3 (development data, not a result). docs/ACCEPTANCE_V4_PLAN_20261224.md.
    acceptance_v4_forecast.py prepare     positions that need new games -> results/m2/acceptance-v4-forecast/job (then: python job/job_v4.py)
    acceptance_v4_forecast.py score       -> results/acceptance-v4-forecast.json
Values: W5 on the searches of v3, as in w5_on_v3.py ("same search"). Games: run15 at 6+ and player B on the 116 positions of the supplement are those of v3; new ones are
run15 on every position with lowest column 0-5 where v2 lost a game or a value was open, on 100 random ones of the rest, and B on positions of the v4 rule outside the supplement."""
import json
import os
import shutil
import sys

import numpy as np

a = sys.argv[1:]
sys.argv = sys.argv[:1]
import acceptance_v4 as Q
import refit_w5 as W

M2 = os.path.join(Q.HERE, "results", "m2")
D3, F, JOB = os.path.join(M2, "acceptance-v3"), os.path.join(M2, "acceptance-v4-forecast"), os.path.join(M2, "acceptance-v4-forecast", "job")
Q.V.F.D = D3
s = dict(np.load(os.path.join(D3, "states.npz")))
N, band = len(s["w"]), s["band"]
lo, hi, _, _ = Q.R.bounds(N, True)
X = [x.rstrip("\n").split("\t") for x in open(os.path.join(D3, "shown-candidate.tsv"))]
v0, proven, cut = np.array([[float(y) for y in x[3:8]] for x in X]), np.array([[y == "1" for y in x[18:23]] for x in X]), np.array([x[23] == "1" for x in X])
t = np.loadtxt(os.path.join(M2, "w5-on-v3", "dev-W5.tsv"))
m = json.load(open(os.path.join(M2, "candidates", "next", "final-W5", "model.json"), encoding="utf-8"))["shownValue"]["shift"]
v = np.where(cut[:, None], v0, W.w5((v0, np.maximum(np.minimum(t[:, 13:18], 1), v0), s["minh"]), {n: np.array(m["ranges"][n - 1][0]) for n in (4, 5)}))
B = np.nonzero(((v > .05) & (v < .95) & ~proven)[:, 2:].any(1))[0]          # the rule of v4
v2, r15 = (np.load(os.path.join(D3, f"play-{n}.npz")) for n in ("v2-b16d5", "run15-b64d5"))
sup = np.load(os.path.join(M2, "colab", "supplement-play.npz"))
need = np.nonzero((band == 0) & (((v2["wins"] < 600) & (hi > .995) | (hi - lo > 1e-4) & (v < .995)).any(1)))[0]
rest = np.setdiff1d(np.nonzero(band == 0)[0], need)
rest = np.sort(np.random.default_rng(4).choice(rest, 100, replace=False))
newB = np.array([i for i in B if sup["games"][i] == 0], int)


def prepare():
    shutil.rmtree(F, ignore_errors=True)
    src = Q.HERE_JOB if os.path.exists(Q.HERE_JOB) else os.path.join(M2, "acceptance-v4-test", "here", "v4test")
    shutil.copytree(src, JOB, ignore=shutil.ignore_patterns("out", "data", "__pycache__"))
    shutil.copyfile(os.path.join(Q.HERE, "colab", "job_v4.py"), os.path.join(JOB, "job_v4.py"))
    os.makedirs(os.path.join(JOB, "data"))
    x = np.fromfile(os.path.join(D3, "states49.bin"), np.uint8).reshape(-1, 49)
    np.savez_compressed(os.path.join(JOB, "data", "states.npz"), rows=np.ascontiguousarray(x[:, :40]).view("<u2").astype(np.int16), hold=x[:, 40], win=x[:, 41:47], bag=x[:, 48])
    json.dump({"players": [{"name": "B", "arm": "B", "games": 650, "index": newB.tolist()}, {"name": "run15", "arm": None, "games": 600, "index": need.tolist()}, {"name": "run15r", "arm": None, "games": 600, "index": rest.tolist()}]}, open(os.path.join(JOB, "data", "plan.json"), "w"))
    print("B by the rule of v4", len(B), "per height", np.bincount(band[B], minlength=3).tolist(), "| not in the supplement", len(newB), "| 0-5 to play", len(need), "and", len(rest), "random ones")


def score():
    P = {"run15": dict(wins=r15["wins"].copy(), games=r15["games"].copy()), "B": dict(wins=np.zeros((N, 5), int), games=np.zeros(N, int))}
    i = np.nonzero(band == 0)[0]
    P["run15"]["wins"][i] = np.round(v2["wins"][i])                          # positions without new games: v2 (it lost none of them)
    P["run15"]["games"][i] = 600
    i = B[sup["games"][B] > 0]
    P["B"]["wins"][i], P["B"]["games"][i] = np.round(sup["wins"][i] * 650 / 600), 650       # as if 650 games had been played at the same rate
    for f in sorted(os.listdir(os.path.join(JOB, "out"))):
        if f.startswith("part-") and ".tmp" not in f:
            x, p = np.load(os.path.join(JOB, "out", f)), "B" if "-B-" in f else "run15"
            P[p]["wins"][x["index"]], P[p]["games"][x["index"]] = np.stack([(x["reached"] >= k).sum(1) for k in range(1, 6)], 1), x["reached"].shape[1]
    assert (P["B"]["games"][B] == 650).all()
    mix = [.6536, .2133, .1331]
    T, k, share, _ = Q.tables(mix, s, v, lo, hi, P)
    z = {"criteria": {"rules": [["1a: all five right or within .02, positions with a testable upper side", ">=", 95.0], ["some value wrong, all positions", "<=", 2.0], ["some value wrong, min height 0-5", "<=", 0.5]]}}
    r = (hi > .995) & (lo < .995)
    lost = lambda q, i: int(((q[i] < 600) & r[i]).any(1).sum())      # noqa: E731
    J = {"what": "forecast of v4 for W5 from the positions of v3; development data, not a result", "positions for B": {"all": len(B), "per height": np.bincount(band[B], minlength=3).tolist()}, "criteria": Q.measured(T, z), "tables": T,
         "0-5: positions with a lost game although no proof excludes 1.00": {"positions": [len(need), len(rest)], "v2: where it lost or a value was open, random others": [lost(v2["wins"], need), lost(v2["wins"], rest)], "run15 on the same": [lost(P["run15"]["wins"], need), lost(P["run15"]["wins"], rest)]},
         "0-5: win rate of P_5 where v2 was below .95: shown, v2, run15, B": [[round(float(v[i, 4]), 3), round(v2["wins"][i, 4] / 600, 3), round(P["run15"]["wins"][i, 4] / 600, 3), round(P["B"]["wins"][i, 4] / 650, 3) if P["B"]["games"][i] else None] for i in need if v2["wins"][i, 4] < 570 and hi[i, 4] > .01]}
    Q.write(os.path.join(Q.HERE, "results", "acceptance-v4-forecast.json"), J)
    print(json.dumps({k: J[k] for k in J if k != "tables"}, indent=1))
    for title, t in T.items():
        print("\n" + title)
        for g, x in t.items():
            if "all five" in x:
                print(f" {g:18s} {x['states']:5d} " + " | ".join(f"{k[:30]} {y[0]}+-{y[1]}" for k, y in x["all five"].items()))


{"prepare": prepare, "score": score}[a[0]]()
