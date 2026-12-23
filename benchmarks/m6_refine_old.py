"""The refined value on old positions that chose nothing (docs/REFINER_ENGINE_20261223.md): the undecided P_4 / P_5 of the first and the last acceptance set, against games of other players that
were played before; and the exact P_2 / P_3 of the truth audit inside the proof bounds of the app. All sets are old (before 2026-12-15) and were used up by earlier tests of other nets.
    m6_refine_old.py run      engine: 16 lines, own first moves, m = 1..6 -> results/m2/m6/rollout/old-sets.npz        (--gpu-gb 2.8, STOP file as in m6_refine.py)
    m6_refine_old.py hold     positions right after HOLD (swap / first HOLD): the engine against a separate calculation with m6_common.pick_beam and an own enumeration of the next piece
    m6_refine_old.py score    -> results/refiner-old-sets-20261223.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
OUT, NPZ = "results/refiner-old-sets-20261223.json", "results/m2/m6/rollout/old-sets.npz"
SETS = {"first acceptance set": "acceptance", "last acceptance set": "acceptance-final"}


def records(folder):
    """rows, hold (8 + p = HOLD used), pieces, bag before next[0] (byte 48)."""
    b = np.fromfile(f"results/m2/{folder}/states49.bin", np.uint8).reshape(-1, 49)
    hold = b[:, 40].astype(int)
    assert (hold <= 14).all()
    return np.ascontiguousarray(b[:, :40]).view("<u2").astype(int), hold, b[:, 41:47].astype(int), b[:, 48].astype(int)


def lowest(r):
    return (((r[:, :, None] >> np.arange(10)) & 1) * np.arange(1, 21)[None, :, None]).max(1).min(1)


def now(name):
    """W45 as the app shows it, without a time limit [N, 5]."""
    if name == "first acceptance set":
        import remix_test as R
        return R.shown("acc", R.VARIANTS["W45"])[0]
    import metrics_audit as M
    return M.load("final", "W45")["P"]


def undecided(name, r):
    p = now(name)
    return p, (p[:, 3:] > .05) & (p[:, 3:] < .95) & (lowest(r) >= 6)[:, None]


def run():
    import torch
    import m6_refine as E_
    torch.cuda.set_per_process_memory_fraction(E_.opt("--gpu-gb", 2.8) / 16)
    torch.set_num_threads(1)
    E, out = E_.Engine(E_.NET, E_.SHOWN), {}
    for name, folder in SETS.items():
        r, h, w, b = records(folder)
        ix = np.nonzero(undecided(name, r)[1].any(1))[0]
        V = np.zeros((7, 5, len(ix)))
        for k, i in enumerate(ix):
            E.cache.clear()
            for m, p, _, _ in E.lines(r[i], h[i], b[i], w[i], lines=16):
                V[m, :, k] = p
        out[folder + " index"], out[folder] = ix, V
        print(name, len(ix), "positions", flush=True)
    np.savez(NPZ, **out)


def after_hold():
    """Positions of old replays one key press later: HOLD instead of a placement. Returns (kind, rows, hold, pieces, bag)."""
    P, out, prev, rng = {c: i for i, c in enumerate("ijlostz")}, {"swap": [], "swap, current kind still in the bag": [], "first HOLD": []}, None, np.random.default_rng(3)
    for line in open("results/m2/boards_full.jsonl", encoding="utf-8"):
        e = json.loads(line)
        a, prev = prev, e
        if a is None or len(a["next"]) < 5 or len(a["rows"]) > 20 or len(a["rows"]) < 6:
            continue
        rows = [int(x) for x in a["rows"]] + [0] * (20 - len(a["rows"]))
        if max(rows) > 1022 or rng.random() > .02 or lowest(np.array([rows]))[0] < 6:
            continue
        cur, nxt, bag = P[a["cur"]], [P[c] for c in a["next"][:5]], sum(1 << P[c] for c in a["bag_rem"])
        if a["hold"] is None:
            continue
        h = P[a["hold"]]
        if h != cur and rng.random() < .6:
            kind, x = "swap, current kind still in the bag" if bag >> h & 1 else "swap", (rows, cur + 8, [h, *nxt], bag)
        else:                                                       # the same board as if HOLD had been empty: tall boards with an empty HOLD hardly occur in the replays
            g = bag
            for c in nxt:
                g = g & ~(1 << c) or 127
            six = int(rng.choice([c for c in range(7) if g >> c & 1]))
            kind, x = "first HOLD", (rows, cur + 8, [*nxt, six], bag & ~(1 << nxt[0]) or 127)
        g, ok = x[3], True
        for c in x[2][1:]:
            ok &= bool(g >> c & 1)
            g = g & ~(1 << c) or 127
        if ok and len(x[2]) == 6:
            out[kind].append(x)
    return {k: [v[i] for i in rng.permutation(len(v))[:40]] for k, v in out.items()}


def hold():
    import torch
    import m6_common as C
    import m6_evals as M
    import m6_refine as E_
    torch.cuda.set_per_process_memory_fraction(2.5 / 16)
    pl, E, dev = M.Player(E_.NET), E_.Engine(E_.NET, E_.SHOWN), C.dev

    def left(g, ps):                                                # own bag rule: a list of kinds, refilled when it is empty
        s = [p for p in range(7) if g >> p & 1]
        for p in ps:
            s.remove(p)
            s = s or list(range(7))
        return s

    def beam(states, n):
        """states: (rows, hold, six pieces, list of the kinds left before piece 2). Shown value and first move of the reference search, bag given directly for every ply."""
        mask = lambda s: sum(1 << p for p in s)  # noqa: E731
        af = torch.tensor([[mask(left(s[3], s[2][1:k + 1])) for k in range(6)] for s in states], device=dev)
        r, h, w = torch.tensor([s[0] for s in states], dtype=torch.int16, device=dev), torch.tensor([s[1] for s in states], device=dev), torch.tensor([s[2] for s in states], device=dev)
        nd = torch.tensor(n, device=dev)
        b, c, v = C.pick_beam(pl.net, r, h, nd, w, af, 5, 64, inner=pl.prox, top=32)
        j = b.clamp(min=0)
        q = C.child_values(pl.net, torch.arange(len(states), device=dev), c[0][j], c[1][j], af[:, 0], w[:, 1:6]).cpu().numpy()
        out = []
        for k in range(len(states)):
            sp = int(c[2][j[k]] != 0)
            if b[k] < 0:
                out.append((0.0, None))
                continue
            a, x = n[k] - 1 - sp, float(v[k])
            y = 1.0 if a < 0 else float(q[k, a])
            lg = lambda z: (lambda t: np.log(t / (1 - t)))(min(max(z, E.clip), 1 - E.clip))  # noqa: E731
            co = E.co[n[k] - 1]
            out.append((0.0 if x <= E.clip else 1 / (1 + np.exp(-(co[0] + co[1] * lg(x) + co[2] * lg(y)))), (c[0][j[k]].tolist(), int(c[1][j[k]]), sp)))
        return out

    res = {}
    for kind, S in after_hold().items():
        d0, d1, wrong = [], [], []
        for n in (4, 5):
            root = beam([(*s[:3], s[3]) for s in S], [n] * len(S))
            jobs, own = [], []
            for k, (s, (p, mv)) in enumerate(zip(S, root)):
                if mv is None or n - mv[2] <= 0:
                    continue
                for c in left(s[3], s[2][1:]):
                    g = left(s[3], s[2][1:2])
                    jobs.append((mv[0], mv[1], [*s[2][1:], c], sum(1 << p for p in g)))
                    own.append((k, n - mv[2]))
            val = [x for i in range(0, len(jobs), 60) for x in beam(jobs[i:i + 60], [o[1] for o in own[i:i + 60]])]
            for k, s in enumerate(S):
                mine = [x[0] for x, o in zip(val, own) if o[0] == k]
                if not mine:
                    continue
                got = [p[n - 1] for _, p, _, _ in E.lines(s[0], s[1], s[3], s[2], need=(n,), max_m=1, skip=2)]
                d0.append(got[0] - root[k][0])
                d1.append(got[1] - float(np.mean(mine)))
                g0 = (0 if s[3] == 127 else s[3]) | 1 << s[2][0]    # what the engine did before the repair
                was = g0 & ~(1 << s[2][0]) or 127
                wrong.append(0.0 if was == s[3] else 1.0)
        res[kind] = {"positions": len(S), "values": len(d0), "largest difference, root": round(float(np.abs(d0).max()), 4), "m = 1: mean abs, largest": [round(float(np.abs(d1).mean()), 5), round(float(np.abs(d1).max()), 4)],
                     "bag was wrong before the repair": round(float(np.mean(wrong)), 3)}
        print(kind, res[kind], flush=True)
        assert np.abs(d0).max() < .02 and np.abs(d1).max() < .02
    print("HOLD TEST OK")
    J = json.load(open(OUT)) if os.path.exists(OUT) else {}
    J["after HOLD: engine - separate calculation"] = res
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)


def boot(g):
    g = np.unique(g, return_inverse=True)[1]
    rng, k = np.random.default_rng(1), g.max() + 1
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k)[g] for _ in range(4000)]).astype(float)


def score():
    import remix_test as R
    Z, J = np.load(NPZ), json.load(open(OUT)) if os.path.exists(OUT) else {}
    parts = []
    for name, folder in SETS.items():
        r, h, _, _ = records(folder)
        p, u = undecided(name, r)
        ix = Z[folder + " index"]
        assert (ix == np.nonzero(u.any(1))[0]).all()
        st = np.load(f"results/m2/{folder}/states.npz")
        if folder == "acceptance":
            q = np.load("results/m2/acceptance/reference-first-set-20261223.npz")
            y, noise = q["ref"][ix, 3:], q["se"][ix, 3:] ** 2
        else:
            q = np.load("results/m2/acceptance-final/play-run10f@64.5-bands12-g190.npz")
            c = np.maximum(q["games"][ix], 1)[:, None]
            y = q["wins"][ix, 3:] / c
            noise = y * (1 - y) / np.maximum(c - 1, 1)
            assert (q["games"][ix] >= 190).all()
        parts.append((name, p[ix, 3:], u[ix], y, noise, Z[folder][:, 3:].transpose(0, 2, 1), st["game"][ix], h[ix] > 7))

    def table(base, u, y, noise, V, game):
        B, res = boot(game), {"positions": len(u), "values": int(u.sum()), "replay games": int(len(np.unique(game)))}
        e = lambda x: (((x - y) ** 2 - noise) * u).sum(1)  # noqa: E731
        n, f = u.sum(1), e(base)
        res["W45 now"] = {"rmse": round(max(f.sum() / n.sum(), 0) ** .5, 4), "signed": round(float(((base - y) * u).sum() / n.sum()), 4)}
        for m in (1, 2, 4, 6):
            x, g = V[m], e(V[m])
            nearer = ((np.abs(x - y) < np.abs(base - y)) & u).sum() / n.sum()
            res[f"m {m}"] = {"rmse": round(max(g.sum() / n.sum(), 0) ** .5, 4), "signed": round(float(((x - y) * u).sum() / n.sum()), 4), "squared distance, change %": round(100 * float(g.sum() / f.sum() - 1), 1),
                             "se": round(100 * float(np.std(B @ g / (B @ f) - 1)), 1), "nearer to the win rate %": round(100 * float(nearer), 1)}
        for a, b in ((4, 2), (6, 2)):
            d, t = e(V[a]) - e(V[b]), B @ n
            res[f"m {a} - m {b}, squared distance / W45's"] = [round(100 * float(d.sum() / f.sum()), 1), round(100 * float(np.std((B @ d / t) / (f.sum() / n.sum()))), 1)]
        return res

    J["old positions, undecided P_4 / P_5"] = {q[0]: table(*q[1:7]) for q in parts}
    cat = [np.concatenate([q[k] for q in parts], 1 if k == 5 else 0) for k in range(1, 6)] + [np.concatenate([parts[0][6], parts[1][6] + 10 ** 6]), np.concatenate([q[7] for q in parts])]
    J["old positions, undecided P_4 / P_5"]["both sets"] = table(*cat[:6])
    for nm, k in (("both sets, HOLD used", cat[6]), ("both sets, HOLD free", ~cat[6])):
        J["old positions, undecided P_4 / P_5"][nm] = table(cat[0][k], cat[1][k], cat[2][k], cat[3][k], cat[4][:, k], cat[5][k])

    a = np.load("results/m2/truth-audit/audit.npz")                 # exact values, both sides inside the 60 ms bounds of the app
    base = R.shown("audit", R.VARIANTS["W45"])[0]
    d = np.loadtxt(R.O + "dump-audit.tsv")
    d = d[np.argsort(d[:, 0])]
    lo, hi = d[:, 16:21], d[:, 21:26]
    A = np.load("results/m2/m6/rollout/lines-16ties.npz")["A"][:, 0]      # [m, P_2 / P_3, 444]
    ex = J["exact P_2 / P_3 inside the proof bounds of the app"] = {}
    for n in (2, 3):
        k = (a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1]
        t, g = a["lo"][k, n - 1].astype(float), boot(a["cluster"][k])
        w = lambda x: (g @ x) / g.sum(1)  # noqa: E731,B023
        e0 = base[k, n - 1] - t
        ex[f"P_{n}"] = {"values": int(k.sum()), "W45 now": {"signed": round(float(e0.mean()), 4), "abs": round(float(np.abs(e0).mean()), 4), "wrong by > .02 %": round(100 * float((np.abs(e0) > .02).mean()), 1), "by > .05 %": round(100 * float((np.abs(e0) > .05).mean()), 1)}}
        for m in (1, 2, 4, 6):
            e = np.clip(A[m, n - 2], lo[:, n - 1], np.maximum(lo, hi)[:, n - 1])[k] - t
            ex[f"P_{n}"][f"m {m}"] = {"signed": [round(float(e.mean()), 4), round(float(w(e).std()), 4)], "abs": round(float(np.abs(e).mean()), 4), "abs - W45": [round(float((np.abs(e) - np.abs(e0)).mean()), 4), round(float(w(np.abs(e) - np.abs(e0)).std()), 4)],
                                      "squared, change %": [round(100 * float((e ** 2).mean() / (e0 ** 2).mean() - 1), 1), round(100 * float((w(e ** 2) / w(e0 ** 2)).std()), 1)],
                                      "wrong by > .02: became / repaired": [int(((np.abs(e0) <= .02) & (np.abs(e) > .02)).sum()), int(((np.abs(e0) > .02) & (np.abs(e) <= .02)).sum())],
                                      "by > .05: became / repaired": [int(((np.abs(e0) <= .05) & (np.abs(e) > .05)).sum()), int(((np.abs(e0) > .05) & (np.abs(e) <= .05)).sum())]}
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    for a, b in J.items():
        print(a)
        for x, y in b.items():
            print("  ", x)
            for p, q in y.items():
                print("      ", p, q)


if __name__ == "__main__":
    {"run": run, "hold": hold, "score": score}[sys.argv[1]]()
