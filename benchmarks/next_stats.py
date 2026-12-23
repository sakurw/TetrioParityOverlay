"""Next experiment (docs/NEXT_EXPERIMENT_20261223.md): search statistics beyond "maximum" and "value of the chosen move", and a regressor on top of them.

The display search values the 32 best leaves of the last ply with the large net and shows a mix of their maximum and of the net value of the chosen move.
This script keeps what the search already has in memory at that moment and costs nothing more at display time:
    max      value of the best leaf                         chosen   net value of the chosen move (P_(n-1) when that move scores a T-spin)
    top      the values of the 32 best leaves, best first (-1 = no such leaf)
    first    for each of them the number of the first move it descends from
    early    1 when the search stopped before the last ply (the n-th T-spin is inside the visible pieces)
From these: the best leaf under another first move ("second"), the number of first moves among the best 8 / 32 leaves, the 2nd, 4th, 8th, 16th and 32nd leaf value.

    next_stats.py stats <states.pt> <out.npz> [--layers 3,4,5] [--widths 24,64] [--from 0] [--to N] [--net <pt>] [--cpu] [--mirror]
    next_stats.py games <states.pt> <out.pt> [--layers 3,4] [--games 4] [--from 0] [--to N] [--net <pt>]            GPU only (C.play with the fused kernels)
    next_stats.py fresh <out.pt> [--states 2000] [--seed 20261223] [--cpu]      new held-out undecided states (lowest column >= 6): games never used as starts, none of the validation states' games
    next_stats.py audit <out.pt>                                                 the 444 states of the truth audit as a state file (CPU, no net)
    next_stats.py same <gpu.npz> <cpu.npz> ...                                    first step of the GPU run: the GPU path against the CPU files of the validation states
    next_stats.py mirror <config.json>                                           CPU: installed mix on the plain search against the same mix on plain + mirror search; the three rules
    next_stats.py fit   <config.json>                                                                                CPU, numpy only; see fit() for the config
states.pt: dict with rows [N, 20], hold [N], g0 [N], win [N, 6] (fit-cal-run15.pt, fit-val-run15.pt, or one written by `pool`).
--cpu imports m6_cpu first (C# move generator, two threads on logical CPUs 16-31, below normal priority): tiny scale and the check of the validation states only.
Stop a GPU run with the file STOP next to the output, never by killing it; the same command resumes (chunks are saved one by one)."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NET = os.path.join(HERE, "results", "m2", "m6", "exact", "run15-best-30min.pt")
TOP = 32
a = sys.argv[1:]


def opt(n, d):
    return type(d)(a[a.index(n) + 1]) if n in a else d


# ------------------------------------------------------------------ search with statistics ------------------------------------------------------------------
def beam_stats(C, net, inner, rows, hold, need, sq, af, depth, beam):
    """m6_common.pick_beam (inner net ranks, `net` values the TOP best leaves of the last ply), returning the statistics as well. Same move and value as pick_beam."""
    import torch
    dev = rows.device
    n = len(rows)
    fr, fh, froot, frem, ffirst = rows, hold, torch.arange(n, device=dev), need, None
    choice = torch.full((n,), -1, dtype=torch.long, device=dev)
    val = torch.zeros(n, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    top = torch.full((n, TOP), -1.0, device=dev)
    tfirst = torch.full((n, TOP), -1, dtype=torch.long, device=dev)
    c0 = None
    for k in range(depth + 1):
        if len(froot) == 0:
            break
        o, cr, ch, kd, _ = C.children(fr, fh, sq[froot, k])
        if len(o) == 0:
            break
        root = froot[o]
        crem = frem[o] - (kd != 0).long()
        q = torch.cat([sq[:, k + 1:6], torch.full((n, k), 7, dtype=torch.long, device=dev)], 1)
        mf = C.move_feats(cr, ch, q[root], net.look)
        v = C.child_values(inner, root, cr, ch, af[:, k], q, False, mf)[:, :C.NL]
        sc = torch.where(crem <= 0, 1.0, v.gather(1, (crem - 1).clamp(min=0)[:, None]).squeeze(1))
        first = torch.arange(len(o), device=dev) if k == 0 else ffirst[o]
        if k == 0:
            c0 = (cr, ch, kd)
        if k == depth:
            z = torch.argsort(sc, descending=True, stable=True)
            z = z[torch.argsort(root[z], stable=True)]
            c = torch.bincount(root, minlength=n)
            z = z[torch.arange(len(z), device=dev) - (torch.cumsum(c, 0) - c)[root[z]] < TOP]
            w = C.child_values(net, root[z], cr[z], ch[z], af[:, k], q, False, mf[z])[:, :C.NL]
            w = torch.where(crem[z] <= 0, 1.0, w.gather(1, (crem[z] - 1).clamp(min=0)[:, None]).squeeze(1))
            sc = torch.full_like(sc, -1.0)
            sc[z] = w
            y = torch.argsort(w, descending=True, stable=True)
            y = y[torch.argsort(root[z[y]], stable=True)]
            y = y[~done[root[z[y]]]]
            ry = root[z[y]]
            cy = torch.bincount(ry, minlength=n)
            rank = torch.arange(len(ry), device=dev) - (torch.cumsum(cy, 0) - cy)[ry]
            top[ry, rank] = w[y]
            tfirst[ry, rank] = first[z[y]]
        b = C.argbest(root, sc, n)
        upd = (b >= 0) & ~done
        choice[upd] = first[b[upd]]
        val[upd] = sc[b[upd]]
        hit = torch.zeros(n, dtype=torch.bool, device=dev)
        hit[root[crem <= 0]] = True
        done |= hit
        if k == depth:
            break
        sub = torch.nonzero(~done[root]).squeeze(1)
        if len(sub) == 0:
            break
        key = (cr[sub].long() * C._HW[:20]).sum(1) + ch[sub] * C._HW[20] + crem[sub] * C._HW[21]
        key = key ^ (root[sub] * 0x9E3779B97F4A7C1)
        i = torch.argsort(key)
        kk = key[i]
        sub = sub[i[torch.cat([torch.ones(1, dtype=torch.bool, device=dev), kk[1:] != kk[:-1]])]]
        sub = sub[torch.argsort(sc[sub], descending=True, stable=True)]
        sub = sub[torch.argsort(root[sub], stable=True)]
        rs = root[sub]
        cnt = torch.bincount(rs, minlength=n)
        sub = sub[(torch.arange(len(rs), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rs]) < beam]
        fr, fh, froot, frem, ffirst = cr[sub], ch[sub], root[sub], crem[sub], first[sub]
    return choice, c0, val, top, tfirst, done


def bags(C, g, w):
    import torch
    out = []
    for k in range(6):
        g = C.bag_after(g, w[:, k])
        out.append(g)
    return torch.stack(out, 1)


def setup(cpu):
    if cpu:
        import m6_cpu  # noqa: F401
    import torch
    import m6_common as C
    path = opt("--net", NET)
    ck = torch.load(path, map_location=C.dev, weights_only=False)
    net, prox = C.load_net(path), C.Net(**ck["pcfg"]).to(C.dev).eval()
    prox.load_state_dict(ck["proxy"])
    if not cpu:                                                    # the fused kernels of the GPU runs (m6_evals.Player patches the functions of m6_common)
        import m6_evals as M
        pl = M.Player(path, "8:3+64:5")
        net, prox = pl.net, pl.prox
        torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 4.0) / 16)
    return torch, C, net, prox, path


def stats():
    cpu = "--cpu" in a
    torch, C, net, prox, path = setup(cpu)
    S = torch.load(a[1], map_location="cpu", weights_only=False)
    lo, hi = opt("--from", 0), min(opt("--to", len(S["rows"])), len(S["rows"]))
    layers, widths = [int(x) for x in opt("--layers", "3,4,5").split(",")], [int(x) for x in opt("--widths", "24,64").split(",")]
    out, stop = a[2], os.path.join(os.path.dirname(os.path.abspath(a[2])), "STOP")
    chunk = opt("--chunk", 64 if cpu else 512)
    t0 = time.time()
    for s in range(lo, hi, chunk):
        part = f"{out}.{s:06d}.npz"
        if os.path.exists(part):
            continue
        if os.path.exists(stop):
            sys.exit("stopped")
        e = min(s + chunk, hi)
        r, h, g, w = (S[k][s:e].to(C.dev) for k in ("rows", "hold", "g0", "win"))
        r, h, g, w = r.short(), h.long(), g.long(), w.long()
        if "--mirror" in a:                                        # left-right mirror image: same true value, partly independent net error, a second search at display time
            r, h, g, w = C.mirror(r, h, g, w)
        af, R = bags(C, g, w), {}
        with torch.no_grad():
            for n in layers:
                for wd in widths:
                    b, (cr, ch, kd), v, top, tf, done = beam_stats(C, net, prox, r, h, torch.full((e - s,), n, device=C.dev), w, af, 5, wd)
                    j = b.clamp(min=0)
                    q = C.child_values(net, torch.arange(e - s, device=C.dev), cr[j], ch[j], af[:, 0], w[:, 1:6])
                    cv = torch.where(kd[j] != 0, q[:, n - 2] if n > 1 else torch.ones_like(v), q[:, n - 1]) * (b >= 0)
                    sec = torch.where((tf != b[:, None]) & (tf >= 0), top, torch.full_like(top, -1.0)).amax(1)
                    nf = lambda m: torch.tensor([len(set(x[:m][x[:m] >= 0].tolist())) for x in tf.cpu()])  # noqa: E731
                    R |= {f"max_{n}_{wd}": v.float().cpu().numpy(), f"chosen_{n}_{wd}": cv.float().cpu().numpy(), f"top_{n}_{wd}": top.float().cpu().numpy().astype(np.float16),
                          f"second_{n}_{wd}": sec.float().cpu().numpy(), f"nf8_{n}_{wd}": nf(8).numpy().astype(np.int8), f"nf32_{n}_{wd}": nf(32).numpy().astype(np.int8),
                          f"early_{n}_{wd}": done.cpu().numpy()}
        np.savez(part + ".tmp.npz", start=s, end=e, **R)
        os.replace(part + ".tmp.npz", part)
        print(s, e, round(time.time() - t0), "s", flush=True)
    parts = [f"{out}.{s:06d}.npz" for s in range(lo, hi, chunk)]
    Z = [np.load(p) for p in parts]
    np.savez(out, lo=lo, hi=hi, net=os.path.basename(path), **{k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k not in ("start", "end")})
    print("written", out, hi - lo, "states", round(time.time() - t0), "s")


def games():
    """Plain results of run15 at 8:3+64:5 aiming at n (as m6_fit.make_val): wins[n] [N, K] in {0, 1}. Lower bounds of the optimum."""
    torch, C, net, prox, path = setup("--cpu" in a)
    S = {k: (v.to(C.dev) if hasattr(v, "to") else v) for k, v in torch.load(a[1], map_location="cpu", weights_only=False).items()}
    S["rows"], S["hold"], S["g0"], S["win"] = S["rows"].short(), S["hold"].long(), S["g0"].long(), S["win"].long()
    lo, hi = opt("--from", 0), min(opt("--to", len(S["rows"])), len(S["rows"]))
    K, layers = opt("--games", 4), [int(x) for x in opt("--layers", "3,4").split(",")]
    out, stop = a[2], os.path.join(os.path.dirname(os.path.abspath(a[2])), "STOP")
    T = torch.load(out, weights_only=False) if os.path.exists(out) else {"from": lo, "to": hi, "games": K, "wins": {}, "player": "8:3+64:5 of " + os.path.basename(path), "seed": "9900 + n"}
    ep = torch.arange(lo, hi, device=C.dev).repeat_interleave(K)
    for n in layers:
        if n in T["wins"]:
            continue
        if os.path.exists(stop):
            sys.exit("stopped")
        t0 = time.time()
        sq, at = C.make_sequences(S["g0"][ep], S["win"][ep], 308, 9900 + n)
        res = C.play(lambda *q: C.pick_spec(net, *q, "8:3+64:5", inner=prox), S["rows"][ep], S["hold"][ep], torch.full((len(ep),), n, device=C.dev), sq, at, 300, 1024)[0]
        T["wins"][n] = res.float().view(-1, K).cpu()
        torch.save(T, out)
        print("P", n, "played", T["wins"][n].mean().item(), round(time.time() - t0), "s", flush=True)


def fresh():
    """Like m6_fit.make_val, from the same held-out games (fit-split.npz: validation and old acceptance games, never a start of run9..run17), but without the
    games of the 1,000 validation states, which chose run15's checkpoint and the feature sets of the CPU check. Undecided = P_5 of the 4:3 search in (.03, .97)."""
    cpu = "--cpu" in a
    torch, C, net, prox, path = setup(cpu)
    z, sp = np.load(os.path.join(HERE, "results", "m2", "m6-netstudy", "real.npz")), np.load(os.path.join(HERE, "results", "m2", "m6", "exact", "fit-split.npz"))
    R = {q: torch.from_numpy(z[f"train_{q}"].astype(np.int16 if q == "rows" else np.int64)) for q in ("rows", "hold", "g0", "win")}
    held = sp["held_games_rows"]
    g = game_ids({q: R[q][held] for q in R})
    bad = np.unique(g[np.isin(held, sp["val_rows"])])
    cells = (R["rows"][held].numpy().astype(np.int64)[:, :, None] >> np.arange(10)) & 1
    low = (cells * np.arange(1, 21)[None, :, None]).max(1).min(1)
    cand = np.nonzero(~np.isin(g, bad) & (low >= 6))[0]
    cand = cand[np.random.default_rng(opt("--seed", 20261223)).permutation(len(cand))]
    want, keep, block = opt("--states", 2000), [], opt("--chunk", 64 if cpu else 4096)
    for s in range(0, len(cand), block):
        i = torch.from_numpy(held[cand[s:s + block]])
        r, h, g0, w = R["rows"][i].to(C.dev), R["hold"][i].to(C.dev), R["g0"][i].to(C.dev), R["win"][i].to(C.dev)
        with torch.no_grad():
            v = C.pick_spec(net, r, h, torch.full((len(i),), 5, device=C.dev), w, bags(C, g0, w), "4:3", inner=prox)[2].float().cpu().numpy()
        keep += cand[s:s + block][(v > .03) & (v < .97)].tolist()
        print(s + len(i), "searched", len(keep), "undecided", flush=True)
        if len(keep) >= want:
            break
    k = np.array(keep[:want])
    i = torch.from_numpy(held[k])
    torch.save({"rows": R["rows"][i], "hold": R["hold"][i], "g0": R["g0"][i], "win": R["win"][i], "game": torch.from_numpy(np.unique(g[k], return_inverse=True)[1]),
                "note": "held-out undecided states; games disjoint from every start and from the 1,000 validation states"}, a[1])
    print("written", a[1], len(k), "states", len(np.unique(g[k])), "games; candidate states", len(cand), "validation games left out", len(bad))


def audit_states():
    import torch
    b = np.fromfile(os.path.join(HERE, "results", "m2", "truth-audit", "states49.bin"), np.uint8).reshape(-1, 49)
    z = np.load(os.path.join(HERE, "results", "m2", "truth-audit", "audit.npz"))
    r, w = np.ascontiguousarray(b[:, :40]).view("<u2").astype(np.int16), b[:, 41:47].astype(np.int64)
    assert (r == z["rows"]).all() and (w == z["win"]).all() and (b[:, 40] == z["hold"]).all()
    g0 = np.where(b[:, 48] == 127, 0, b[:, 48]).astype(np.int64) | (1 << w[:, 0])
    torch.save({"rows": torch.from_numpy(r), "hold": torch.from_numpy(b[:, 40].astype(np.int64)), "g0": torch.from_numpy(g0), "win": torch.from_numpy(w), "game": torch.from_numpy(z["cluster"].astype(np.int64))}, a[1])
    print("written", a[1], len(r), "states")


# ------------------------------------------------------------------ regressor (numpy) ------------------------------------------------------------------
LG = lambda x: np.log(np.clip(x, 1e-3, 1 - 1e-3) / (1 - np.clip(x, 1e-3, 1 - 1e-3)))  # noqa: E731
SG = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
SETS = {"mix": "maximum and chosen value of the width the display uses (what the mix has today)",
        "mirror": "mean of the logits of the plain search and of the search of the mirror image (maximum, chosen), width as the display uses it: a second search at display time",
        "parts": "maximum and chosen value of both widths",
        "leaves": "parts + 2nd/4th/8th/16th/32nd leaf, best leaf under another first move, number of first moves among the best 8 and 32 leaves, early stop (both widths)",
        "layers": "leaves + maximum and chosen value (64 wide) of the other layers",
        "board": "layers + lowest and highest column, filled cells, bumpiness, pieces left in the bag, hold is T / empty"}


def board_feats(rows, hold, g0, win):
    cells = (rows.astype(np.int64)[:, :, None] >> np.arange(10)) & 1
    h = (cells * np.arange(1, 21)[None, :, None]).max(1)
    left = g0.astype(np.int64) & ~(1 << win[:, 0].astype(np.int64))
    return np.stack([h.min(1) / 10, h.max(1) / 10, cells.sum((1, 2)) / 100, np.abs(np.diff(h, axis=1)).sum(1) / 10, np.array([bin(int(x)).count("1") for x in left]) / 7,
                     (hold == 5) * 1.0, (hold == 7) * 1.0], 1)


def features(Z, n, kind, layers, widths, board=None, wide=None):
    """Z: arrays of `stats`. wide [N] bool: the display uses the wide search there (None: the widest for all)."""
    wd = widths[-1]
    pick = (lambda k: Z[f"{k}_{n}_{wd}"]) if wide is None or len(widths) == 1 else (lambda k: np.where(wide, Z[f"{k}_{n}_{widths[-1]}"], Z[f"{k}_{n}_{widths[0]}"]))
    x = [LG(pick("max")), LG(pick("chosen"))]
    if kind == "mix":
        return np.stack(x, 1)
    if kind == "mirror":
        mp = (lambda k: Z[f"mir_{k}_{n}_{wd}"]) if wide is None or len(widths) == 1 else (lambda k: np.where(wide, Z[f"mir_{k}_{n}_{widths[-1]}"], Z[f"mir_{k}_{n}_{widths[0]}"]))
        return np.stack([(x[0] + LG(mp("max"))) / 2, (x[1] + LG(mp("chosen"))) / 2], 1)
    x = [LG(Z[f"{k}_{n}_{w}"]) for w in widths for k in ("max", "chosen")]
    if kind == "parts":
        return np.stack(x, 1)
    for w in widths:
        if f"top_{n}_{w}" not in Z:                              # leaf statistics exist for some widths only (CPU check: 24)
            continue
        t, m = Z[f"top_{n}_{w}"].astype(np.float64), Z[f"max_{n}_{w}"]
        last = np.where(t >= 0, t, np.nan)
        fill = np.nanmin(np.where(np.isnan(last), np.inf, last), 1)
        fill = np.where(np.isfinite(fill), fill, m)
        for r in (1, 3, 7, 15, 31):
            x.append(LG(np.where(t[:, r] >= 0, t[:, r], fill)) - LG(m))
        s = Z[f"second_{n}_{w}"]
        x += [LG(np.where(s >= 0, s, 0.0)) - LG(m), (s < 0) * 1.0, Z[f"nf8_{n}_{w}"] / 8, Z[f"nf32_{n}_{w}"] / 32, (t >= 0).sum(1) / 32, Z[f"early_{n}_{w}"] * 1.0]
    if kind == "leaves":
        return np.stack(x, 1)
    for m_ in layers:
        if m_ != n:
            x += [LG(Z[f"max_{m_}_{wd}"]), LG(Z[f"chosen_{m_}_{wd}"])]
    if kind == "layers":
        return np.stack(x, 1)
    return np.c_[np.stack(x, 1), board]


def fit_logit(X, y, ridge=3.0):
    """Ridge logistic regression on labels in [0, 1] (Newton). Returns (predict, coefficients on standardised inputs)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = np.c_[np.ones(len(X)), np.clip((X - mu) / sd, -8, 8)]
    co, P = np.zeros(A.shape[1]), ridge * np.eye(A.shape[1])
    P[0, 0] = 0
    for _ in range(40):
        q = SG(A @ co)
        co = co + np.linalg.solve((A * (q * (1 - q) + 1e-9)[:, None]).T @ A + P, A.T @ (y - q) - P @ co)
    return (lambda Z: SG(np.c_[np.ones(len(Z)), np.clip((Z - mu) / sd, -8, 8)] @ co)), {"mu": mu.tolist(), "sd": sd.tolist(), "co": co.tolist()}


def se_game(x, g, B=2000):
    u, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, x), np.bincount(inv)
    i = np.random.default_rng(0).integers(0, len(u), (B, len(u)))
    return [float(x.mean()), float(np.std(s[i].sum(1) / c[i].sum(1)))]


def score(pred, base, y, K, g):
    """Errors against the win rate of K games, binomial noise removed; differences to the base value with game-bootstrap standard errors."""
    noise = y * (1 - y) / max(K - 1, 1) if K > 1 else 0 * y
    e, e0 = (pred - y) ** 2 - noise, (base - y) ** 2 - noise
    d = se_game(e - e0, g)
    return {"rmse": float(np.sqrt(max(e.mean(), 0))), "base rmse": float(np.sqrt(max(e0.mean(), 0))), "mse change %": [100 * d[0] / e0.mean(), 100 * d[1] / e0.mean()],
            "signed": se_game(pred - y, g), "abs - base": se_game(np.abs(pred - y) - np.abs(base - y), g)}


W24, W64 = [0.5255603790283203, 0.8047168254852295, 0.4780365824699402], [0.38123455891653235, 1.0140004155914257, 0.18320527305864096]
N24, N64 = [0.9117, 0.8265, 0.4960], [0.821, 1.242, 0.119]
W45 = ([W24] * 3 + [N24] * 2, [W64] * 3 + [N64] * 2)             # the mix of the installed model (remix_test.py), P_1..P_5, 24 and 64 wide
UP = lambda x: np.maximum.accumulate(x[:, ::-1], 1)[:, ::-1]  # noqa: E731


def mix(v, w, c):
    return np.where(v >= 1, 1, np.where(v <= 1e-3, 0, SG(c[0] + c[1] * LG(v) + c[2] * LG(w))))


def shown_w45(Z, low, layers, mirror=False):
    """The installed value without proof bounds, for the layers that were computed: [N, len(layers)], and the states that get the wide search.
    mirror: the same coefficients on the mean of the logits of the plain search and of the search of the mirror image (keys mir_*); the wide step is
    chosen by the plain 24 wide search, as now."""
    a = np.stack([mix(Z[f"max_{n}_24"], Z[f"chosen_{n}_24"], W45[0][n - 1]) for n in layers], 1)
    has64 = f"max_{layers[0]}_64" in Z
    c = np.stack([mix(Z[f"max_{n}_64"], Z[f"chosen_{n}_64"], W45[1][n - 1]) for n in layers], 1) if has64 else a
    wide = (low >= 6) & ((UP(a) > .05) & (UP(a) < .95)).any(1)
    if mirror:
        def both(n, w, co):
            v, m = Z[f"max_{n}_{w}"], Z[f"mir_max_{n}_{w}"]
            p = SG(co[0] + co[1] * (LG(v) + LG(m)) / 2 + co[2] * (LG(Z[f"chosen_{n}_{w}"]) + LG(Z[f"mir_chosen_{n}_{w}"])) / 2)
            return np.where((v >= 1) | (m >= 1), 1, np.where((v <= 1e-3) & (m <= 1e-3), 0, p))
        a = np.stack([both(n, 24, W45[0][n - 1]) for n in layers], 1)
        c = np.stack([both(n, 64, W45[1][n - 1]) for n in layers], 1) if has64 else a
    return np.where(wide[:, None], c, a), wide


def game_ids(S):
    """Anonymous game number of every state (the replay ids stay in memory): the key is board, hold, current piece and five next pieces."""
    P, ids, key = "ijlostz", {}, {}
    for line in open(os.path.join(HERE, "results", "m2", "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        k = ids.setdefault(e["id"], len(ids))
        if len(e["next"]) >= 5:
            key.setdefault((tuple((list(e["rows"]) + [0] * 20)[:20]), 7 if e["hold"] is None else P.index(e["hold"]), P.index(e["cur"]), *[P.index(c) for c in e["next"][:5]]), k)
    r, h, w = S["rows"].numpy().astype(int), S["hold"].numpy().astype(int), S["win"].numpy().astype(int)
    g = [key[(tuple(r[i].tolist()), int(h[i]), *w[i].tolist())] for i in range(len(r))]
    return np.unique(g, return_inverse=True)[1]


def load_set(c, layers):
    """One set of the config: {"states": pt, "stats": npz, ["mirror": npz of stats --mirror,] "labels": pt of `games` or npz with P<n> (win rates) [, "games": K], "label5": true -> label of fit-cal (one game)}."""
    import torch
    S = torch.load(c["states"], map_location="cpu", weights_only=False)
    Z = dict(np.load(c["stats"]))
    lo, hi = int(Z.get("lo", 0)), int(Z.get("hi", len(S["rows"])))
    if c.get("mirror"):                                            # statistics of the mirror images (stats --mirror), same states
        M = np.load(c["mirror"])
        assert int(M["lo"]) == lo and int(M["hi"]) == hi
        Z |= {"mir_" + k: M[k] for k in M.files if k not in ("lo", "hi", "net")}
    cut = {k: v.numpy()[lo:hi] for k, v in S.items() if hasattr(v, "numpy") and len(v) == len(S["rows"])}
    brd = board_feats(cut["rows"], cut["hold"], cut["g0"], cut["win"])
    y, K, g = {}, {}, None
    if not c.get("labels"):
        pass
    elif c["labels"].endswith(".npz"):
        L = np.load(c["labels"])
        for n in layers:
            if f"P{n}" in L:
                y[n], K[n] = L[f"P{n}"][lo:hi].astype(np.float64), c.get("games", 16)
        g = L["game"][lo:hi] if "game" in L else None
    else:
        L = torch.load(c["labels"], map_location="cpu", weights_only=False)
        for n, x in L["wins"].items():
            assert L.get("from", 0) == lo and len(x) == hi - lo, "games and statistics cover different states"
            y[int(n)], K[int(n)] = x.numpy().astype(np.float64).mean(1), x.shape[1]
    if c.get("label5") and "label" in S:
        y[5], K[5] = S["label"].numpy()[lo:hi].astype(np.float64), 1
    if g is None:
        g = cut["game"] if "game" in cut else game_ids({k: v[lo:hi] for k, v in S.items() if hasattr(v, "numpy") and len(v) == len(S["rows"])})
    return {"Z": Z, "brd": brd, "low": brd[:, 0] * 10, "y": y, "K": K, "g": np.asarray(g)}


def fit():
    """config (json): {"layers": [3, 4, 5], "widths": [24, 64], "sets": ["mix", "parts", "leaves", "layers", "board"], "train": <set>, "test": <set> or null, "out": json}
    Fixed before any score is seen: ridge logistic regression (ridge 3) per layer; five folds by game inside the train set; the feature set is the FIRST of the list
    whose cross-validated squared error is not above the best one by more than 1 standard error of the difference; then one fit on the whole train set and one
    evaluation on the test set, against the installed mix W45 computed from the same searches (no proof bounds on either side)."""
    cfg = json.load(open(a[1]))
    layers, widths = cfg["layers"], cfg["widths"]
    T = load_set(cfg["train"], layers)
    E = load_set(cfg["test"], layers) if cfg.get("test") else None
    J = {"config": cfg, "sets": {k: SETS[k] for k in cfg["sets"]}, "train": {"states": len(T["g"]), "games": int(len(np.unique(T["g"])))}, "cv": {}, "chosen": {}, "test": {}, "coef": {}}
    b0, wide = shown_w45(T["Z"], T["low"], layers)
    folds = np.random.default_rng(20261223).permutation(int(T["g"].max()) + 1)[T["g"]] % 5
    if E:
        e0, ewide = shown_w45(E["Z"], E["low"], layers)
        new = e0.copy()
    for li, n in enumerate(layers):
        if n not in T["y"]:
            continue
        y, oof = T["y"][n], {}
        for kind in cfg["sets"]:
            X = features(T["Z"], n, kind, layers, widths, T["brd"], wide)
            pr = np.zeros(len(y))
            for f in range(5):
                pr[folds == f] = fit_logit(X[folds != f], y[folds != f])[0](X[folds == f])
            oof[kind] = pr
        sq = {k: (p - y) ** 2 for k, p in oof.items()}
        best = min(sq, key=lambda k: sq[k].mean())
        pick = next(k for k in cfg["sets"] if (lambda d: d[0] <= d[1])(se_game(sq[k] - sq[best], T["g"])))
        J["cv"][f"P{n}"] = {k: score(oof[k], b0[:, li], y, T["K"][n], T["g"]) for k in oof}
        J["chosen"][f"P{n}"] = pick
        print(f"P{n}  cross-validation on the train set (K = {T['K'][n]}), chosen: {pick}")
        for k, r in J["cv"][f"P{n}"].items():
            print(f"  {k:8s}", {u: ([round(t, 4) for t in v] if isinstance(v, list) else round(v, 4)) for u, v in r.items()})
        f, co = fit_logit(features(T["Z"], n, pick, layers, widths, T["brd"], wide), y)
        J["coef"][f"P{n}"] = co
        if E:
            new[:, li] = f(features(E["Z"], n, pick, layers, widths, E["brd"], ewide))
    if E:
        new = np.minimum.accumulate(UP(new), 1)
        old = np.minimum.accumulate(UP(e0), 1)
        ch = []
        for li, n in enumerate(layers):
            if n in E["y"]:
                J["test"][f"P{n}"] = r = score(new[:, li], old[:, li], E["y"][n], E["K"][n], E["g"])
                noise = E["y"][n] * (1 - E["y"][n]) / max(E["K"][n] - 1, 1)
                ch.append((((new[:, li] - E["y"][n]) ** 2 - noise) - ((old[:, li] - E["y"][n]) ** 2 - noise)) / max(((old[:, li] - E["y"][n]) ** 2 - noise).mean(), 1e-9))
                print(f"P{n} test", {u: ([round(t, 4) for t in v] if isinstance(v, list) else round(v, 4)) for u, v in r.items()})
        m = se_game(100 * np.mean(ch, 0), E["g"])
        J["test"]["mean relative change of the squared error, %"] = m
        J["test"]["states"], J["test"]["games"] = len(E["g"]), int(len(np.unique(E["g"])))
        J["rule 1 (gain)"] = bool(m[0] <= -10 and m[0] + 2 * m[1] < 0 and all(J["test"][f"P{n}"]["mse change %"][0] <= 0 for n in layers if n in E["y"]))
        print("mean change %", [round(t, 2) for t in m], "rule 1:", J["rule 1 (gain)"])
        np.savez(os.path.splitext(cfg["out"])[0] + "-test-values.npz", new=new, old=old, layers=np.array(layers))
    if cfg.get("audit"):
        # exact middle values of the truth audit (P_1..P_3) with the proof bounds of the display (remix dump): bias of P_2 and P_3, values above a sound upper bound
        A, z = load_set(cfg["audit"], layers), np.load(os.path.join(HERE, "results", "m2", "truth-audit", "audit.npz"))
        d = np.loadtxt(os.path.join(HERE, "results", "m2", "remix", "dump-audit.tsv"))
        cut = slice(int(A["Z"].get("lo", 0)), int(A["Z"].get("hi", len(d))))      # a part of the states: tiny-scale test only
        d, z = d[np.argsort(d[:, 0])][cut], {k: z[k][cut] for k in z.files}
        lo, hi, exact = d[:, 16:21], d[:, 21:26], (z["lo"] + z["hi"]) / 2
        need = [n for n in (1, 2, 3, 4, 5) if f"max_{n}_24" in A["Z"]]
        assert need == [1, 2, 3, 4, 5], "the audit statistics need all five layers (--layers 1,2,3,4,5)"
        o5, w5 = shown_w45(A["Z"], A["low"], need)
        n5 = o5.copy()
        for n in layers:
            if f"P{n}" in J["coef"]:
                c = J["coef"][f"P{n}"]
                X = features(A["Z"], n, J["chosen"][f"P{n}"], layers, widths, A["brd"], w5)
                n5[:, n - 1] = SG(np.c_[np.ones(len(X)), np.clip((X - np.array(c["mu"])) / np.array(c["sd"]), -8, 8)] @ np.array(c["co"]))
        fin = lambda v: np.minimum.accumulate(np.clip(UP(v), lo, np.maximum(hi, lo)), 1)  # noqa: E731
        o5, n5 = fin(o5), fin(n5)
        R = {}
        for nm, s in (("all", np.ones(len(exact), bool)), ("label not seen", ~z["in_v10"])):
            for n in (2, 3):
                k = z["mid"][:, n - 1] & s
                if k.sum() < 2:                                    # tiny-scale test only
                    continue
                e, f = n5[k, n - 1] - exact[k, n - 1], o5[k, n - 1] - exact[k, n - 1]
                R[f"{nm} P{n}"] = {"values": int(k.sum()), "signed": se_game(e, z["cluster"][k]), "signed W45": float(f.mean()), "abs": se_game(np.abs(e), z["cluster"][k]),
                                   "abs - W45": se_game(np.abs(e) - np.abs(f), z["cluster"][k])}
        ub = np.minimum(np.concatenate([z["hi"], z["hi"][:, 2:3], z["hi"][:, 2:3]], 1), hi)
        over, was = n5 > ub + .005 + 1e-6, o5 > ub + .005 + 1e-6
        J["rule 2 (exact P_2, P_3)"] = bool(all(abs(r["signed"][0]) <= .02 and r["abs - W45"][0] <= r["abs - W45"][1] for r in R.values()))
        J["rule 3 (upper bounds)"] = bool((over & ~was).sum() == 0)
        for k, r in R.items():
            print("audit", k, r)
        R["above a sound upper bound by > .005, new by P"] = (over & ~was).sum(0).tolist()
        print("audit: new values above a sound upper bound, by P", R["above a sound upper bound by > .005, new by P"])
        J["audit"] = R
        print("rule 2:", J["rule 2 (exact P_2, P_3)"], "rule 3:", J["rule 3 (upper bounds)"])
    json.dump(J, open(cfg["out"], "w", newline="\n"), indent=1, default=float)


def mirror_eval():
    """config (json): {"layers": [3, 4, 5], "test": <set with "mirror">, "audit": <set with "mirror", all five layers> or null, "out": json}
    No parameter is fitted: the installed mix W45 on the plain search against the same mix on the mean of the logits of the plain and the mirror search.
    Rule 1 (gain) on the test set, rules 2 and 3 on the exact middle values of the truth audit with the proof bounds of the display."""
    cfg = json.load(open(a[1]))
    layers = cfg["layers"]
    E = load_set(cfg["test"], layers)
    chain = lambda v: np.minimum.accumulate(UP(v), 1)  # noqa: E731
    old, new = chain(shown_w45(E["Z"], E["low"], layers)[0]), chain(shown_w45(E["Z"], E["low"], layers, True)[0])
    J, ch = {"config": cfg, "test": {"states": len(E["g"]), "games": int(len(np.unique(E["g"])))}}, []
    for li, n in enumerate(layers):
        if n not in E["y"]:
            continue
        y, K = E["y"][n], E["K"][n]
        J["test"][f"P{n}"] = r = score(new[:, li], old[:, li], y, K, E["g"])
        noise = y * (1 - y) / max(K - 1, 1)
        ch.append((((new[:, li] - y) ** 2) - ((old[:, li] - y) ** 2)) / max(((old[:, li] - y) ** 2 - noise).mean(), 1e-9))
        print(f"P{n} test", {u: ([round(t, 4) for t in v] if isinstance(v, list) else round(v, 4)) for u, v in r.items()})
    m = se_game(100 * np.mean(ch, 0), E["g"])
    J["test"]["mean relative change of the squared error, %"] = m
    J["rule 1 (gain)"] = bool(m[0] <= -10 and m[0] + 2 * m[1] < 0 and all(J["test"][f"P{n}"]["mse change %"][0] <= 0 for n in layers if n in E["y"]))
    print("mean change %", [round(t, 2) for t in m], "rule 1:", J["rule 1 (gain)"])
    if cfg.get("audit"):
        five = [1, 2, 3, 4, 5]
        A, z = load_set(cfg["audit"], five), np.load(os.path.join(HERE, "results", "m2", "truth-audit", "audit.npz"))
        d = np.loadtxt(os.path.join(HERE, "results", "m2", "remix", "dump-audit.tsv"))
        cut = slice(int(A["Z"].get("lo", 0)), int(A["Z"].get("hi", len(d))))
        d, z = d[np.argsort(d[:, 0])][cut], {k: z[k][cut] for k in z.files}
        lo, hi, exact = d[:, 16:21], d[:, 21:26], (z["lo"] + z["hi"]) / 2
        fin = lambda v: np.minimum.accumulate(np.clip(UP(v), lo, np.maximum(hi, lo)), 1)  # noqa: E731
        o5, n5 = fin(shown_w45(A["Z"], A["low"], five)[0]), fin(shown_w45(A["Z"], A["low"], five, True)[0])
        R = {}
        for nm, s in (("all", np.ones(len(exact), bool)), ("label not seen", ~z["in_v10"])):
            for n in (2, 3):
                k = z["mid"][:, n - 1] & s
                if k.sum() < 2:
                    continue
                e, f = n5[k, n - 1] - exact[k, n - 1], o5[k, n - 1] - exact[k, n - 1]
                R[f"{nm} P{n}"] = {"values": int(k.sum()), "signed": se_game(e, z["cluster"][k]), "signed W45": float(f.mean()), "abs": se_game(np.abs(e), z["cluster"][k]),
                                   "abs - W45": se_game(np.abs(e) - np.abs(f), z["cluster"][k])}
        ub = np.minimum(np.concatenate([z["hi"], z["hi"][:, 2:3], z["hi"][:, 2:3]], 1), hi)
        over, was = n5 > ub + .005 + 1e-6, o5 > ub + .005 + 1e-6
        J["audit"] = R
        J["audit"]["above a sound upper bound by > .005, new by P"] = (over & ~was).sum(0).tolist()
        J["rule 2 (exact P_2, P_3)"] = bool(all(abs(r["signed"][0]) <= .02 and r["abs - W45"][0] <= r["abs - W45"][1] for r in R.values() if isinstance(r, dict)))
        J["rule 3 (upper bounds)"] = bool((over & ~was).sum() == 0)
        for k, r in R.items():
            print("audit", k, r)
        print("rule 2:", J["rule 2 (exact P_2, P_3)"], "rule 3:", J["rule 3 (upper bounds)"])
    json.dump(J, open(cfg["out"], "w", newline="\n"), indent=1, default=float)


def same():
    """next_stats.py same <gpu.npz> <cpu.npz> [<cpu.npz> ...]: largest difference of the statistics both sides have (GPU run against the CPU files of the validation states)."""
    G = np.load(a[1])
    worst = 0.0
    for f in a[2:]:
        Z = np.load(f)
        sl = slice(int(Z["lo"]) - int(G["lo"]), int(Z["hi"]) - int(G["lo"]))
        for k in Z.files:
            if k in G.files and k.split("_")[0] in ("max", "chosen", "top", "second"):
                d = np.abs(G[k][sl].astype(np.float64) - Z[k].astype(np.float64))
                worst = max(worst, float(np.quantile(d, .99)))
                print(os.path.basename(f), k, "mean abs diff", round(float(d.mean()), 5), "99%", round(float(np.quantile(d, .99)), 5), "max", round(float(d.max()), 5))
    print("OK" if worst < .01 else "DIFFERENT: stop and look before the long steps")
    sys.exit(0 if worst < .01 else 1)


if __name__ == "__main__":
    {"stats": stats, "games": games, "fresh": fresh, "audit": audit_states, "fit": fit, "mirror": mirror_eval, "same": same}[a[0]]()
