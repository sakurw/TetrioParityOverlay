"""Later, better P_4 / P_5 from the CPU (docs/CPU_REFINE_20261223.md): the shown value after one or two more moves, in the C# runtime. Tables from the files that the
prototype (private copy of tools/ContinuationRuntime, "refine" of ContinuationRuntime.Bench) wrote into results/m2/cpu-refine -> results/cpu-refine-20261223.json.
    cpu_refine.py
und.bin / und.npz: the 479 undecided ones (shown P_4 or P_5 between .05 and .95) of the 1,000 validation positions, in random order. t-*: time, 200 of them, normal
affinity; f-*: 24 wide root and then one move, next to a proof, for the present 80 ms; a-*: accuracy, all of them, logical CPUs 16-31.
Reference: 16 games of run15 per position and n (fit-val-run15.pt); squared errors without the noise of 16 games; standard errors over whole replay games."""
import glob
import json
import os

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import remix_test as R      # noqa: E402

O = "results/m2/cpu-refine/"
COL = ["root ms", "ms", "searches", "root evaluations", "evaluations", "new boards", "root boards", "load"]


def read(path, need=2):
    t = np.atleast_2d(np.loadtxt(path))
    t = t[np.argsort(t[:, 0])]
    d = {c: t[:, 1 + 2 * need + i] for i, c in enumerate(COL)}
    return dict(root=t[:, 1 + need - 2:1 + need], value=t[:, 1 + 2 * need - 2:1 + 2 * need], **d)


def main():
    z = np.load(O + "und.npz")
    y, g, u = np.stack([z["P4"], z["P5"]], 1), z["game"], z["u"]
    noise = np.maximum(y * (1 - y), 0) / 15
    J = {"positions": len(g), "games": int(len(np.unique(g))), "undecided values P_4, P_5": u.sum(0).tolist()}
    B = np.stack([np.bincount(x, minlength=g.max() + 1) for x in np.random.default_rng(1).integers(0, g.max() + 1, (2000, g.max() + 1))])[:, g].astype(float)
    app = R.shown("val", R.VARIANTS["W45"])[0][z["i"]]
    assert np.abs(app - z["shown"]).max() < 1e-9
    d = np.loadtxt(R.O + "dump-val.tsv")
    d = d[np.argsort(d[:, 0])][z["i"]]
    lo, hi = d[:, 19:21], d[:, 24:26]
    now = app[:, 3:5]

    def fit(v, base):
        """v: refined [N, 2], used where that P_n is undecided; inside the proven bounds, P_5 <= P_4."""
        x = np.where(u, np.clip(v, lo, np.maximum(lo, hi)), base)
        x[:, 1] = np.minimum(x[:, 1], np.maximum(x[:, 0], np.where(u[:, 0], 0, x[:, 1])))
        return x

    def score(x, base):
        e, f = ((x - y) ** 2 - noise).mean(1), ((base - y) ** 2 - noise).mean(1)
        ratio = B @ e / (B @ f) - 1
        return {"rmse P_4, P_5": [round(float(max(((x[:, n] - y[:, n]) ** 2 - noise[:, n]).mean(), 0) ** .5), 4) for n in (0, 1)], "bias P_4, P_5": [round(float((x[:, n] - y[:, n]).mean()), 4) for n in (0, 1)],
                "squared error, change %": [round(100 * float(e.mean() / f.mean() - 1), 1), round(100 * float(ratio.std()), 1)], "difference": [round(q, 6) for q in R.se(e - f, g)], "abs error, change": [round(q, 4) for q in R.se(np.abs(x - y).mean(1) - np.abs(base - y).mean(1), g)]}

    J["accuracy"] = {"now (W45, no step cut)": score(now, now)}
    V = {}
    for f in sorted(glob.glob(O + "a-*.tsv")):
        if sum(1 for _ in open(f)) < len(g):                             # still being written
            continue
        t = read(f)
        name = os.path.basename(f)[2:-4]
        V[name] = t
        J["accuracy"][name] = score(fit(t["value"], now), now) | {"searches": round(float(t["searches"].mean()), 1)}
    if "r64-w64-m1x0" in V:
        J["accuracy"]["differences"] = {k: score(fit(V[a]["value"], now), fit(V[b]["value"], now))["difference"] for k, a, b in (("w24 - w64, one move", "r64-w24-m1x0", "r64-w64-m1x0"), ("2 x 4 - one move, 64", "r64-w64-m2x4", "r64-w64-m1x0"),
                                        ("all of two moves - 2 x 4, 64", "r64-w64-m2x0", "r64-w64-m2x4")) if a in V and b in V}
    # the same positions by the GPU rollouts (m6_rollout_value.py, player 64:5), whose first move is that of the reference games
    import torch
    G = np.stack([torch.cat(torch.load(f"results/m2/m6/rollout/validation-P{n}-64d5.pt", map_location="cpu", weights_only=False)["val"]).double().numpy()[z["i"]] for n in (4, 5)], 1)
    for m in (1, 2):
        J["accuracy"][f"GPU, {m} moves, mean of 64 lines"] = score(fit(G[..., m - 1].mean(2), now), now)
    four = [score(fit(G[:, :, i:i + 4, 1].mean(2), now), now)["squared error, change %"][0] for i in range(0, 64, 4)]
    J["accuracy"]["GPU, 2 moves, 4 lines"] = {"squared error, change %, mean / lowest / highest of 16 blocks": [round(float(np.mean(four)), 1), min(four), max(four)]}
    for name, m in (("r64-w64-m1x0", 1), ("r64-w64-m2x0", 2)):
        if name in V:
            x = np.abs(V[name]["value"] - G[..., m - 1].mean(2))[u]
            J["accuracy"][f"CPU - GPU, {m} moves"] = {"median": round(float(np.median(x)), 4), "p95": round(float(np.quantile(x, .95)), 3), "more than .05 %": round(100 * float((x > .05).mean()), 1)}
    J["time"] = {}
    q = lambda x: [round(float(v), 1) for v in np.quantile(x, [.5, .95])]      # noqa: E731
    for f in sorted(glob.glob(O + "t-*.tsv")):
        n = 5 if "-nall" in f else 2
        t = read(f, n)
        J["time"][os.path.basename(f)[2:-4]] = {"ms p50, p95": q(t["ms"]), "mean": round(float(t["ms"].mean()), 1), "searches": round(float(t["searches"].mean()), 1), "evaluations": int(t["evaluations"].mean()), "new boards": int(t["new boards"].mean()), "boards of the root": int(t["root boards"].mean()), "load %": round(float(t["load"].mean()))}
    # inside the present 80 ms: what is ready then is shown, else the 24 wide root value
    c = np.loadtxt(R.O + "check45-val.tsv")
    c = c[np.argsort(c[:, 0])][z["i"]]
    timed = c[:, [13, 17]]
    J["inside 80 ms"] = {"now, as timed on 12-23": score(timed, timed)}
    for f in sorted(glob.glob(O + "f-*.tsv")):
        t = read(f)
        total = t["root ms"] + t["ms"]
        for limit in (78, 1e9):
            ok = total <= limit
            root = np.clip(t["root"], lo, np.maximum(lo, hi))
            x = np.where(u, np.where(ok[:, None], np.clip(t["value"], lo, np.maximum(lo, hi)), root), now)
            J["inside 80 ms"][os.path.basename(f)[2:-4] + (" within 78 ms" if limit < 1e8 else " without a limit")] = score(x, timed) | {"ready %": round(100 * float(ok.mean()), 1), "root ms": q(t["root ms"]), "total ms": q(total), "load %": round(float(t["load"].mean()))}
    # how long the value is of use
    k = np.load(O + "locks.npz")
    J["ms between locks in the old replays"] = {}
    for nm, s in (("all", k["low"] >= 0), ("lowest column 0-5", k["low"] < 6), ("6-9", (k["low"] >= 6) & (k["low"] < 10)), ("10+", k["low"] >= 10)):
        x = k["ms"][s]
        J["ms between locks in the old replays"][nm] = {"intervals": int(s.sum()), "p5, 25, 50, 75, 95": np.quantile(x, [.05, .25, .5, .75, .95]).round().tolist(), "longer than ms: %": {str(t): round(100 * float((x > t).mean()), 1) for t in (100, 150, 200, 250, 300, 400, 500)}}
    tall = k["ms"][k["low"] >= 6]
    J["still 100 ms on screen, lowest column 6+, first value after 80 ms"] = {}
    for name, t in J["time"].items():
        if "-n45" in name and "cold" not in name:
            ms = read(O + f"t-{name}.tsv")["ms"]
            J["still 100 ms on screen, lowest column 6+, first value after 80 ms"][name] = round(100 * float(np.mean([(tall > 80 + m + 100).mean() for m in ms])), 1)
    # how often in play
    v = R.shown("acc", R.VARIANTS["W45"])[0]
    import acceptance as A
    s = A.load()
    w = s["w"] / s["w"].sum()
    need = ((v[:, 3:5] > .05) & (v[:, 3:5] < .95)).any(1) & (R.lowest(np.fromfile(R.O + "acc.bin", np.uint8).reshape(-1, 49)) >= 6)
    J["positions of play that need it %"] = {"all": round(100 * float((w * need).sum()), 1)} | {n: round(100 * float((w * need)[s["band"] == b].sum() / w[s["band"] == b].sum()), 1) for b, n in enumerate(("lowest column 0-5", "6-9", "10+"))}
    json.dump(J, open("results/cpu-refine-20261223.json", "w", newline="\n"), indent=1)
    for a, b in J.items():
        print(a) if isinstance(b, dict) else print(a, b)
        if isinstance(b, dict):
            for n, x in b.items():
                print("   ", n, x)


main()
