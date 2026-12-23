"""Why does the value after m strong moves beat the root value? (docs/LOOKAHEAD_ANALYSIS_20261223.md) CPU only, existing files only.

Data: results/m2/m6/rollout/validation-P{4,5}-64d5.pt  val[state, game, m-1] = value W45 would show after m moves of run15 (8:3+64:5) with new pieces, 64 games per
state with reveals spread by a Sobol net; fit-val-run15.pt / fit-val-vote.pt = 16 games per state by run15 / by the vote player (plain results); remix parts = root
search; truth audit = exact P_2, P_3 with rollouts audit-P{2,3}-64d5.pt.
Notation: V0 root value (W45, no proof bounds), A_m = mean over the games of the value after m moves, T = win rate of the 16 games.
    e_0 = V0 - T = (V0 - A_1) + (A_1 - A_2) + ... + (A_5 - A_6) + (A_6 - T) = D_0 + ... + D_5 + rest
D_k is the mean one-step inconsistency of the search at depth k: value now minus the mean of the values after one more move and reveal.
All second moments are free of sampling noise: products use two disjoint halves of the 64 games (Sobol blocks of 32) and the binomial noise of T is removed.
    <python with torch (cpu) and numpy> lookahead_analysis.py   -> results/lookahead-analysis-20261223.json
Runs with 4 threads on logical CPUs 16-31 below normal priority."""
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
import torch

sys.argv = sys.argv[:1]
import next_mix_check as N
import next_stats as S
import remix_test as R

torch.set_num_threads(4)
RO = "results/m2/m6/rollout/"
X = "results/m2/m6/exact/"
rnd = lambda x, k=4: [round(float(v), k) for v in np.atleast_1d(x)]  # noqa: E731


def games(name):
    d = torch.load(RO + name, map_location="cpu", weights_only=False)
    return torch.cat(d["val"]).numpy().astype(np.float64), torch.cat(d["luck"]).numpy().astype(np.float64)


def boot(x, g, B=1000):
    u, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, x), np.bincount(inv)
    i = np.random.default_rng(0).integers(0, len(u), (B, len(u)))
    return float(np.std(s[i].sum(1) / c[i].sum(1)))


def root_values():
    V = N.load("val")
    Z = {}
    for n in range(1, 6):
        Z[f"max_{n}_24"], Z[f"chosen_{n}_24"], Z[f"max_{n}_64"], Z[f"chosen_{n}_64"] = (V["p"][:, n - 1, k] for k in range(4))
    v, wide = S.shown_w45(Z, V["low"], [1, 2, 3, 4, 5])
    return np.minimum.accumulate(S.UP(v), 1), V, Z


def main():
    J = {}
    v0, V, Z = root_values()
    y = np.load(R.O + "val.npz")
    g = y["game"]
    ref = {"run15": torch.load(X + "fit-val-run15.pt", map_location="cpu", weights_only=False)["wins"], "vote": torch.load(X + "fit-val-vote.pt", map_location="cpu", weights_only=False)["wins"]}
    keep = {}
    for n in (4, 5):
        val, luck = games(f"validation-P{n}-64d5.pt")
        A = val.mean(1)                                             # [1000, 6]
        h1, h2 = val[:, :32].mean(1), val[:, 32:].mean(1)           # two balanced halves of the Sobol net
        V0 = v0[:, n - 1]
        out = {"states": len(A), "root value against the first value of the file": rnd(np.abs(V0 - A[:, 0]).mean())}
        # ---------------- 1. error of the mean after m moves, R -> infinity ----------------
        for who, W in ref.items():
            T = W[n].numpy().astype(np.float64).mean(1)
            nz = T * (1 - T) / 15
            b = [(V0 - T) ** 2 - nz] + [(h1[:, m] - T) * (h2[:, m] - T) - nz for m in range(6)]
            out[f"squared error of A_m against {who}, m = 0..6"] = rnd([x.mean() for x in b], 5)
            out[f"  as rmse"] = rnd([np.sqrt(max(x.mean(), 0)) for x in b]) if who == "run15" else out["  as rmse"]
            out[f"  rmse against {who}"] = rnd([np.sqrt(max(x.mean(), 0)) for x in b])
            out[f"  change to m = 0, % (se) against {who}"] = [[round(100 * (x - b[0]).mean() / b[0].mean(), 1), round(100 * boot(x - b[0], g) / b[0].mean(), 1)] for x in b[1:]]
            out[f"  signed A_m - T against {who}"] = rnd([(V0 - T).mean()] + [(A[:, m] - T).mean() for m in range(6)])
        T = ref["run15"][n].numpy().astype(np.float64).mean(1)
        nz = T * (1 - T) / 15
        # ---------------- 2. spread of the end values between the games ----------------
        Wm = val.var(1, ddof=1)                                     # [1000, 6]
        out["variance of the value between the games of a state, m = 1..6"] = rnd(Wm.mean(0), 5)
        out["variance of the result of a whole game, T(1-T) (noise-corrected)"] = rnd((T * (1 - T) * 16 / 15).mean(), 5)
        out["share of the result variance already in the values at m"] = rnd(Wm.mean(0) / (T * (1 - T) * 16 / 15).mean(), 3)
        Sm = {}
        for Rr in (4, 8, 16, 32):
            bm = val.reshape(len(val), 64 // Rr, Rr, 6).mean(2)     # block means
            Sm[Rr] = bm.var(1, ddof=1).mean(0)
            out[f"sampling variance of the mean of R = {Rr} games (Sobol blocks), m = 1..6"] = rnd(Sm[Rr], 6)
            out[f"  ratio to independent games, R = {Rr}"] = rnd(Sm[Rr] / (Wm.mean(0) / Rr), 2)
        # ---------------- 3. the root error as a sum of one-step inconsistencies ----------------
        def parts(h):
            return np.stack([V0 - h[:, 0]] + [h[:, k] - h[:, k + 1] for k in range(5)] + [h[:, 5] - T], 1)      # [1000, 7]
        P1, P2 = parts(h1), parts(h2)
        M = (P1[:, :, None] * P2[:, None, :] + P2[:, :, None] * P1[:, None, :]) / 2
        M[:, 6, 6] -= nz
        Mm = M.mean(0)
        e0 = ((V0 - T) ** 2 - nz).mean()
        sd = np.sqrt(np.clip(np.diag(Mm), 1e-12, None))
        out["decomposition e_0 = D_0 + .. + D_5 + rest"] = {
            "mean of D_k and of the rest": rnd(np.stack([V0 - A[:, 0]] + [A[:, k] - A[:, k + 1] for k in range(5)] + [A[:, 5] - T], 1).mean(0)),
            "mean square of D_k and of the rest": rnd(np.diag(Mm), 5), "as share of e_0^2": rnd(np.diag(Mm) / e0, 3), "sum of the diagonal / e_0^2": round(float(np.diag(Mm).sum() / e0), 3),
            "sum of all terms / e_0^2 (must be 1)": round(float(Mm.sum() / e0), 3), "correlations": [rnd(r, 2) for r in Mm / np.outer(sd, sd)]}
        # remaining error after m steps as the sum of the later terms, and what independence of the steps would predict
        out["decomposition e_0 = D_0 + .. + D_5 + rest"]["error^2 after m steps from the later terms / e_0^2, m = 0..6"] = rnd([Mm[m:, m:].sum() / e0 for m in range(7)], 3)
        # ---------------- 4. by the shown root value ----------------
        bins = {}
        for lo, hi in ((0, .3), (.3, .7), (.7, .95), (.95, 1.01)):
            k = (V0 >= lo) & (V0 < hi)
            b = [((V0 - T) ** 2 - nz)[k].mean()] + [((h1[:, m] - T) * (h2[:, m] - T) - nz)[k].mean() for m in range(6)]
            bins[f"{lo}-{hi}"] = {"states": int(k.sum()), "share of the squared error at m = 0": round(float(((V0 - T) ** 2 - nz)[k].sum() / ((V0 - T) ** 2 - nz).sum()), 3), "squared error m = 0..6": rnd(b, 5),
                                  "variance between games m = 1..6": rnd(Wm[k].mean(0), 5), "games already decided (value < .02 or > .98) at m = 1..6": rnd(((val[k] < .02) | (val[k] > .98)).mean((0, 1)), 3)}
        out["by root value"] = bins
        out["games already decided at m = 1..6, all states"] = rnd(((val < .02) | (val > .98)).mean((0, 1)), 3)
        # ---------------- 5. budget: squared error = bias^2(m) + sampling variance(m, R) ----------------
        B2 = np.array([((h1[:, m] - T) * (h2[:, m] - T) - nz).mean() for m in range(6)])
        eff = np.mean([Sm[Rr] / (Wm.mean(0) / Rr) for Rr in (8, 16)], 0)
        first = np.array([len(np.unique(np.round(v[:, 0], 6))) for v in val])          # distinct first reveals seen among the 64 games (lower bound of the possible ones)
        pre2 = np.array([len({(round(a, 6), round(b, 6)) for a, b in v[:, :2]}) for v in val])
        out["distinct first reveals per state: mean, share with <= 4"] = [round(float(first.mean()), 2), round(float((first <= 4).mean()), 3)]
        out["distinct first two reveals per state among 64 games: mean"] = round(float(pre2.mean()), 1)
        bud = {}
        for Nn in (8, 16, 40, 80):
            rows = []
            for m in range(1, 7):
                Rr = Nn // m
                if Rr < 1:
                    continue
                var = Wm.mean(0)[m - 1] * eff[m - 1] / Rr if Rr > 1 else Wm.mean(0)[m - 1]
                rows.append({"m": m, "R": Rr, "squared error": round(float(B2[m - 1] + var), 5), "change %": round(100 * float((B2[m - 1] + var) / e0 - 1), 1), "bias part": round(float(B2[m - 1]), 5), "sampling part": round(float(var), 5)})
            bud[str(Nn)] = sorted(rows, key=lambda r: r["squared error"])
        out["budget (searches = m R, independent games)"] = bud
        out["exact enumeration of the first reveal: searches (mean), squared error, change %"] = [round(float(first.mean()), 2), round(float(B2[0]), 5), round(100 * float(B2[0] / e0 - 1), 1)]
        # spend by value: sampling part per state ~ W_m(state) / R; optimal R ~ sqrt(W): gain against equal R at the same total
        for m in (2, 3):
            w = Wm[:, m - 1] * eff[m - 1]
            Rbar = 8
            alloc = np.sqrt(w) / np.sqrt(w).mean() * Rbar
            out[f"m = {m}, mean R = 8: sampling part with equal R and with R ~ sqrt(variance of the first 4 games)"] = rnd([(w / Rbar).mean(), (w / np.maximum(alloc, 1)).mean()], 6)
        # maximisation bias of choosing the better of 2 root moves with equal true value: E max - mean = sd_diff / sqrt(pi), sd of one estimate = sqrt(S_m(R))
        out["upward bias of the max over 2 equal root moves, m = 2: R = 4, 8, 16"] = rnd([np.sqrt(2 * Sm[Rr][1]) / np.sqrt(np.pi) for Rr in (4, 8, 16)], 4)
        keep[n] = (V0, A, T, nz, h1, h2, Wm)
        J[f"P{n}"] = out
    # ---------------- 6. can the root statistics predict the low-noise look-ahead value? (label noise or generalisation) ----------------
    import glob
    files = sorted(glob.glob("results/m2/next-experiment/val24-?.npz"))
    if len(files) == 3:
        L = [np.load(f) for f in files]
        Zl = {k: np.concatenate([z[k] for z in L]) for k in L[0].files if k not in ("lo", "hi", "net")}
        Z |= {k: v for k, v in Zl.items() if k.split("_")[0] in ("top", "second", "nf8", "nf32", "early")}
        b = np.fromfile(R.O + "val.bin", np.uint8).reshape(-1, 49)
        rows = np.ascontiguousarray(b[:, :40]).view("<u2").astype(np.int64)
        g0 = np.where(b[:, 48] == 127, 0, b[:, 48]).astype(np.int64) | (1 << b[:, 41].astype(np.int64))
        brd = S.board_feats(rows, b[:, 40].astype(np.int64), g0, b[:, 41:47].astype(np.int64))
        folds = np.random.default_rng(20261223).permutation(int(g.max()) + 1)[g] % 5
        Q = {}
        for n in (4, 5):
            V0, A, T, nz, h1, h2, Wm = keep[n]
            for m in (2, 4):
                # target: half 1 of the games (noise W/32); scored against half 2, so the noise of the target does not enter
                t1, t2 = h1[:, m - 1], h2[:, m - 1]
                base = (V0 - t1) * (V0 - t2)
                res = {"label noise of the target (variance of a 32-game mean)": round(float(Wm[:, m - 1].mean() / 32 * .5), 6), "squared distance of the root value to A_m": round(float(base.mean()), 5)}
                for kind in ("parts", "leaves", "layers", "board"):
                    Xf = S.features(Z, n, kind, [1, 2, 3, 4, 5], [24, 64], brd)
                    pr = np.zeros(len(t1))
                    for f in range(5):
                        pr[folds == f] = S.fit_logit(Xf[folds != f], t1[folds != f])[0](Xf[folds == f])
                    d = (pr - t1) * (pr - t2) - base
                    res[kind] = {"change of the squared distance %": round(100 * float(d.mean() / base.mean()), 1), "se": round(100 * boot(d, g) / float(base.mean()), 1)}
                Q[f"P{n} target A_{m}"] = res
        J["root statistics against the low-noise look-ahead value (5 folds by game, ridge logistic)"] = Q
    # ---------------- 7. exact values: floor against the optimum where it is known ----------------
    z = np.load("results/m2/truth-audit/audit.npz")
    exact = (z["lo"] + z["hi"]) / 2
    AU = {}
    for n in (2, 3):
        val, luck = games(f"audit-P{n}-64d5.pt")
        k = z["mid"][:, n - 1]
        E, cl = exact[k, n - 1], z["cluster"][k]
        v, l = val[k], luck[k]
        r = {"values": int(k.sum())}
        for nm, x in (("plain", v), ("luck subtracted", v - l)):
            a1, a2, A = x[:, :32].mean(1), x[:, 32:].mean(1), x.mean(1)
            r[nm] = {"signed A_m - exact, m = 1..6": rnd((A - E[:, None]).mean(0)), "rmse (noise-free), m = 1..6": rnd(np.sqrt(np.clip(((a1 - E[:, None]) * (a2 - E[:, None])).mean(0), 0, None))),
                     "mean abs with 64 games, m = 1..6": rnd(np.abs(A - E[:, None]).mean(0)), "share of states more than .05 below the exact value at m = 6": round(float((A[:, 5] - E < -.05).mean()), 3),
                     "share more than .05 above at m = 6": round(float((A[:, 5] - E > .05).mean()), 3)}
        r["variance between games m = 1..6"] = rnd(v.var(1, ddof=1).mean(0), 5)
        r["games decided at m = 1..6"] = rnd(((v < .02) | (v > .98)).mean((0, 1)), 3)
        AU[f"P{n}"] = r
    J["truth audit (exact middle values, tall states that end soon)"] = AU
    json.dump(J, open("results/lookahead-analysis-20261223.json", "w", newline="\n"), indent=1, default=float)
    print(json.dumps(J, indent=1, default=float))


if __name__ == "__main__":
    main()
