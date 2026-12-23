"""CPU check for docs/NEXT_EXPERIMENT_20261223.md: do the statistics of the leaves (next_stats.py stats, 24 wide, computed on the CPU for the 1,000 validation
states) predict the residual of the shown value out of sample? Labels: 16 games of run15 per state for P_4 and for P_5; five folds by game; ridge logistic
regression with one fixed setting; base = the installed value W45 with the proof bounds of the display (results/m2/remix). Predictions get the same bounds.
    <python with numpy> next_leaf_check.py [parts of val24-*.npz are merged first]   -> results/next-leaf-check-20261223.json"""
import glob
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

sys.argv = sys.argv[:1]
import next_mix_check as N
import next_stats as S
import remix_test as R

D = "results/m2/next-experiment/"


def main():
    files = sorted(glob.glob(D + "val24-?.npz"))
    files += [f for f in sorted(glob.glob(D + "val24-?.npz.??????.npz")) if f[:-11] not in files]      # chunks of a part that has not finished
    Z = [np.load(f) for f in files]
    idx = np.concatenate([np.arange(int(z["lo"]), int(z["hi"])) if "lo" in z.files else np.arange(int(z["start"]), int(z["end"])) for z in Z])
    Z = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k not in ("lo", "hi", "net", "start", "end")}
    o = np.argsort(idx)
    idx, Z = idx[o], {k: v[o] for k, v in Z.items()}
    V, y = N.load("val"), np.load(R.O + "val.npz")
    for n in (4, 5):                                               # the 64 wide parts and the other layers come from the file of the display search
        Z[f"max_{n}_64"], Z[f"chosen_{n}_64"] = V["p"][idx, n - 1, 2], V["p"][idx, n - 1, 3]
    for n in (1, 2, 3):
        Z[f"max_{n}_64"], Z[f"chosen_{n}_64"] = V["p"][idx, n - 1, 2], V["p"][idx, n - 1, 3]
    agree = {n: float(np.abs(Z[f"max_{n}_24"] - V["p"][idx, n - 1, 0]).mean()) for n in (4, 5)}
    w45 = R.shown("val", R.VARIANTS["W45"])[0][idx]
    lo, hi = V["lo"][idx], np.maximum(V["hi"][idx], V["lo"][idx])
    g = y["game"][idx]
    folds = np.random.default_rng(20261223).permutation(int(y["game"].max()) + 1)[g] % 5
    b = np.fromfile(R.O + "val.bin", np.uint8).reshape(-1, 49)[idx]
    rows = np.ascontiguousarray(b[:, :40]).view("<u2").astype(np.int64)
    g0 = np.where(b[:, 48] == 127, 0, b[:, 48]).astype(np.int64) | (1 << b[:, 41].astype(np.int64))
    brd = S.board_feats(rows, b[:, 40].astype(np.int64), g0, b[:, 41:47].astype(np.int64))
    J = {"states": len(idx), "games": int(len(np.unique(g))), "mean abs difference of the 24 wide maximum to the display search": agree, "sets": S.SETS, "layers": {}}
    for n in (4, 5):
        t = y[f"P{n}"][idx]
        out, keep = {}, {}
        for kind in ("mix", "parts", "leaves", "layers", "board"):
            X = S.features(Z, n, kind, [1, 2, 3, 4, 5], [24, 64], brd)
            pr = np.zeros(len(t))
            for f in range(5):
                pr[folds == f] = S.fit_logit(X[folds != f], t[folds != f])[0](X[folds == f])
            keep[kind] = np.clip(pr, lo[:, n - 1], hi[:, n - 1])
            out[kind] = S.score(keep[kind], w45[:, n - 1], t, 16, g)
        noise = t * (1 - t) / 15
        for u, v in (("leaves", "parts"), ("layers", "leaves"), ("layers", "parts")):
            d = S.se_game((keep[u] - t) ** 2 - (keep[v] - t) ** 2, g)
            out[f"{u} against {v}, mse change %"] = [100 * d[0] / ((keep[v] - t) ** 2 - noise).mean(), 100 * d[1] / ((keep[v] - t) ** 2 - noise).mean()]
        J["layers"][f"P{n}"] = out
        print(f"P{n}")
        for k, r in out.items():
            print(f"  {k:34s}", {a: ([round(q, 4) for q in c] if isinstance(c, list) else round(c, 4)) for a, c in r.items()} if isinstance(r, dict) else [round(q, 2) for q in r])
    json.dump(J, open("results/next-leaf-check-20261223.json", "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
