"""CPU check for docs/NEXT_EXPERIMENT_20261223.md: does a second search of the left-right mirror image (same true value) cut the error of the shown value of run15?
Mirror searches: next_stats.py stats val-mirror.pt ... --widths 24 --cpu (1,000 validation states, P_4 and P_5). Labels: 16 games of run15 per state and layer.
Compared, all with the proof bounds of the display:
  W45          the installed value (24 wide, 64 wide on undecided tall states)
  fixed24      the installed 24 wide mix on the plain search                         fixed24+m    the same coefficients on the mean of the logits of both searches
  parts        ridge logistic regression on max/chosen of 24 and 64 (5 folds by game) parts+m      the same with max/chosen of the mirror search added
    <python with numpy> next_mirror_check.py   -> results/next-mirror-check-20261223.json"""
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


def merged(prefix):
    files = sorted(glob.glob(D + prefix + "-?.npz"))
    files += [f for f in sorted(glob.glob(D + prefix + "-?.npz.??????.npz")) if f[:-11] not in files]
    Z = [np.load(f) for f in files]
    idx = np.concatenate([np.arange(int(z["lo"]), int(z["hi"])) if "lo" in z.files else np.arange(int(z["start"]), int(z["end"])) for z in Z])
    Z = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k not in ("lo", "hi", "net", "start", "end")}
    o = np.argsort(idx)
    return idx[o], {k: v[o] for k, v in Z.items()}


def main():
    i1, A = merged("val24")
    i2, M = merged("valmir24")
    idx = np.intersect1d(i1, i2)
    A, M = {k: v[np.searchsorted(i1, idx)] for k, v in A.items()}, {k: v[np.searchsorted(i2, idx)] for k, v in M.items()}
    V, y = N.load("val"), np.load(R.O + "val.npz")
    w45 = R.shown("val", R.VARIANTS["W45"])[0][idx]
    lo, hi = V["lo"][idx], np.maximum(V["hi"][idx], V["lo"][idx])
    g = y["game"][idx]
    folds = np.random.default_rng(20261223).permutation(int(y["game"].max()) + 1)[g] % 5
    J = {"states": len(idx), "games": int(len(np.unique(g))), "layers": {}}
    for n in (4, 5):
        t = y[f"P{n}"][idx]
        noise = t * (1 - t) / 15
        clip = lambda p: np.clip(p, lo[:, n - 1], hi[:, n - 1])  # noqa: E731
        m0, c0, m1, c1 = S.LG(A[f"max_{n}_24"]), S.LG(A[f"chosen_{n}_24"]), S.LG(M[f"max_{n}_24"]), S.LG(M[f"chosen_{n}_24"])
        co = S.W45[0][n - 1]
        P = {"W45": w45[:, n - 1], "fixed24": clip(S.SG(co[0] + co[1] * m0 + co[2] * c0)), "fixed24+m": clip(S.SG(co[0] + co[1] * (m0 + m1) / 2 + co[2] * (c0 + c1) / 2))}
        X0 = np.stack([m0, c0, S.LG(V["p"][idx, n - 1, 2]), S.LG(V["p"][idx, n - 1, 3])], 1)
        for nm, X in (("parts", X0), ("parts+m", np.c_[X0, m1, c1])):
            pr = np.zeros(len(t))
            for f in range(5):
                pr[folds == f] = S.fit_logit(X[folds != f], t[folds != f])[0](X[folds == f])
            P[nm] = clip(pr)
        e = {k: (p - t) ** 2 - noise for k, p in P.items()}
        out = {k: {"rmse": float(np.sqrt(max(v.mean(), 0))), "signed": float((P[k] - t).mean())} for k, v in e.items()}
        for u, v in (("fixed24+m", "fixed24"), ("parts+m", "parts"), ("parts+m", "W45"), ("fixed24+m", "W45")):
            d = S.se_game(e[u] - e[v], g)
            out[f"{u} against {v}, mse change %"] = [100 * d[0] / e[v].mean(), 100 * d[1] / e[v].mean()]
        out["rms difference of the logit of the maximum, plain against mirror"] = float(np.sqrt(((m0 - m1) ** 2).mean()))
        out["rms difference of the value, plain against mirror"] = float(np.sqrt(((A[f"max_{n}_24"] - M[f"max_{n}_24"]) ** 2).mean()))
        J["layers"][f"P{n}"] = out
        print(f"P{n}")
        for k, r in out.items():
            print(f"  {k:44s}", {a: round(b, 4) for a, b in r.items()} if isinstance(r, dict) else ([round(q, 2) for q in r] if isinstance(r, list) else round(r, 4)))
    json.dump(J, open("results/next-mirror-check-20261223.json", "w", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
