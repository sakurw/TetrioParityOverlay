"""CPU check for docs/NEXT_EXPERIMENT_20261223.md: how much of (shown - played) on held-out undecided states is predictable from the search statistics that are
already on file (results/m2/remix: maximum and chosen-move value of the 24 and 64 wide search for P_1..P_5, proof bounds, board), out of sample by game split.
Labels: 16 games of run15 (64:5) per state for P_4 and for P_5 (lower bounds of the optimum, same net as the value). Fixed in advance: 5 folds by game,
no tuning on the scores, three model families with one setting each. Also: the bias of every variant on the exact middle values of the truth audit (P_2, P_3).
    <python with numpy> next_mix_check.py        -> results/next-mix-check-20261223.json
Runs on logical CPUs 16-31, below normal priority, 4 threads."""
import ctypes
import json
import os
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "4"
if sys.platform == "win32":
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes, k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_size_t], [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFFFF0000)
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)

import numpy as np

import remix_test as R

O = R.O
LG = lambda x: np.log(np.clip(x, 1e-3, 1 - 1e-3) / (1 - np.clip(x, 1e-3, 1 - 1e-3)))  # noqa: E731
SG = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def load(name):
    b = np.fromfile(O + name + ".bin", np.uint8).reshape(-1, 49)
    p, d = np.loadtxt(O + f"parts-{name}.tsv"), np.loadtxt(O + f"dump-{name}.tsv")
    p, d = p[np.argsort(p[:, 0])][:, 1:].reshape(len(b), 5, 4), d[np.argsort(d[:, 0])]
    rows = np.ascontiguousarray(b[:, :40]).view(np.uint16).reshape(len(b), 20)
    cells = (rows[:, :, None] >> np.arange(10)) & 1
    h = (cells * np.arange(1, 21)[None, :, None]).max(1)
    return {"p": p, "lo": d[:, 16:21], "hi": d[:, 21:26], "app": d[:, 26:31], "low": h.min(1), "high": h.max(1), "filled": cells.sum((1, 2)), "bump": np.abs(np.diff(h, axis=1)).sum(1),
            "hold": b[:, 40], "bagleft": np.array([bin(int(x)).count("1") for x in b[:, 48]])}


def feats(D, n, kind):
    """n = layer index 0..4. kind: 'mix' (the 2 numbers the app mixes, width as the app picks it), 'parts' (all 4 parts of the layer), 'layers' (+ the parts of the
    layers below and above), 'board' (+ height, filled cells, bumpiness, bag), 'bounds' (+ proof bounds of the display)."""
    p = D["p"]
    x = [LG(p[:, n, 2]), LG(p[:, n, 3])] if kind == "mix" else [LG(p[:, n, k]) for k in range(4)]
    if kind in ("layers", "board", "bounds"):
        for m in range(5):
            if m != n:
                x += [LG(p[:, m, 2]), LG(p[:, m, 3])]
        x += [LG(p[:, n, 2]) - LG(p[:, n, 0]), np.abs(LG(p[:, n, 2]) - LG(p[:, n, 3]))]
    if kind in ("board", "bounds"):
        x += [D["low"] / 10, D["high"] / 10, D["filled"] / 100, D["bump"] / 10, D["bagleft"] / 7, (D["hold"] == 5) * 1.0, (D["hold"] == 7) * 1.0]
    if kind == "bounds":
        x += [D["hi"][:, n], D["lo"][:, n], D["hi"][:, max(n - 1, 0)], D["hi"][:, 1]]
    return np.stack(x, 1).astype(np.float64)


def fit_logit(X, y, w, ridge):
    """Ridge logistic regression on fractional labels (Newton). Returns predict()."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = np.c_[np.ones(len(X)), (X - mu) / sd]
    co, P = np.zeros(A.shape[1]), ridge * np.eye(A.shape[1])
    P[0, 0] = 0
    for _ in range(30):
        q = SG(A @ co)
        co = co + np.linalg.solve((A * (w * q * (1 - q) + 1e-9)[:, None]).T @ A + P, A.T @ (w * (y - q)) - P @ co)
    return lambda Z: SG(np.c_[np.ones(len(Z)), (Z - mu) / sd] @ co)


def fit_mlp(X, y, w, seed, hidden=32, epochs=300, wd=1e-2):
    """One small net (numpy, full batch Adam), start = ridge logistic solution as offset. Fixed setting, no tuning."""
    base = fit_logit(X, y, w, 3.0)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A, off = np.clip((X - mu) / sd, -6, 6), LG(base(X))
    r = np.random.default_rng(seed)
    W1, b1, W2, b2 = r.normal(0, 1 / np.sqrt(A.shape[1]), (A.shape[1], hidden)), np.zeros(hidden), np.zeros(hidden), 0.0
    par = [W1, b1, W2, np.array([b2])]
    m_, v_ = [np.zeros_like(q) for q in par], [np.zeros_like(q) for q in par]
    for t in range(1, epochs + 1):
        H = np.maximum(A @ par[0] + par[1], 0)
        q = SG(off + H @ par[2] + par[3][0])
        g = w * (q - y) / w.sum()
        gW2, gb2 = H.T @ g + wd * par[2] / len(y), np.array([g.sum()])
        gH = np.outer(g, par[2]) * (H > 0)
        gr = [A.T @ gH + wd * par[0] / len(y), gH.sum(0), gW2, gb2]
        for i in range(4):
            m_[i] = .9 * m_[i] + .1 * gr[i]
            v_[i] = .999 * v_[i] + .001 * gr[i] ** 2
            par[i] = par[i] - 3e-3 * (m_[i] / (1 - .9 ** t)) / (np.sqrt(v_[i] / (1 - .999 ** t)) + 1e-8)
    return lambda Z: SG(LG(base(Z)) + np.maximum(np.clip((Z - mu) / sd, -6, 6) @ par[0] + par[1], 0) @ par[2] + par[3][0])


def se_game(x, g, B=2000, seed=0):
    """mean and game-bootstrap standard error."""
    u, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, x), np.bincount(inv)
    r = np.random.default_rng(seed)
    i = r.integers(0, len(u), (B, len(u)))
    return float(x.mean()), float(np.std(s[i].sum(1) / c[i].sum(1)))


def main():
    V, y = load("val"), np.load(O + "val.npz")
    g = y["game"]
    w45 = R.shown("val", R.VARIANTS["W45"])[0]
    w = R.shown("val", R.VARIANTS["W"])[0]
    folds = np.random.default_rng(20261223).permutation(g.max() + 1)[g] % 5
    J = {"states": len(g), "games": int(g.max() + 1), "note": "errors against the win rate of run15's own 16 games; noise of the 16 games removed (y(1-y)/15)", "layers": {}}
    und = (V["low"] >= 6)
    J["undecided share with lowest column >= 6"] = float(und.mean())
    keep = {}
    for n in (3, 4):
        t = y[f"P{n + 1}"]
        noise = t * (1 - t) / 15
        e0 = (w45[:, n] - t) ** 2 - noise
        out = {"W45": {"mse": se_game(e0, g), "rmse": float(np.sqrt(max(e0.mean(), 0))), "signed": se_game(w45[:, n] - t, g), "abs": se_game(np.abs(w45[:, n] - t), g)},
               "W": {"rmse": float(np.sqrt(max(((w[:, n] - t) ** 2 - noise).mean(), 0)))}}
        for kind in ("mix", "parts", "layers", "board", "bounds"):
            X = feats(V, n, kind)
            for fam in ("logit", "mlp"):
                if fam == "mlp" and kind in ("mix",):
                    continue
                pr = np.zeros(len(t))
                for f in range(5):
                    tr, te = folds != f, folds == f
                    if fam == "logit":
                        pr[te] = fit_logit(X[tr], t[tr], np.ones(tr.sum()), 3.0)(X[te])
                    else:
                        pr[te] = np.mean([fit_mlp(X[tr], t[tr], np.ones(tr.sum()), s)(X[te]) for s in range(3)], 0)
                pr = np.clip(pr, V["lo"][:, n], np.maximum(V["hi"][:, n], V["lo"][:, n]))
                e = (pr - t) ** 2 - noise
                d = se_game(e - e0, g)
                out[f"{kind} {fam}"] = {"rmse": float(np.sqrt(max(e.mean(), 0))), "mse - W45": d, "mse change %": [100 * d[0] / e0.mean(), 100 * d[1] / e0.mean()], "signed": se_game(pr - t, g),
                                        "abs - W45": se_game(np.abs(pr - t) - np.abs(w45[:, n] - t), g)}
                keep[n, kind, fam] = pr
        J["layers"][f"P{n + 1}"] = out
        print(f"P{n + 1}")
        for k, r in out.items():
            print(f"  {k:14s}", {a: ([round(z, 5) for z in b] if isinstance(b, (list, tuple)) else round(b, 5)) for a, b in r.items()})
    json.dump(J, open("results/next-mix-check-20261223.json", "w", newline="\n"), indent=1)
    np.savez("results/m2/next-experiment/next-mix-check-oof.npz", **{f"P{n + 1} {k} {f}": v for (n, k, f), v in keep.items()})


if __name__ == "__main__":
    main()
