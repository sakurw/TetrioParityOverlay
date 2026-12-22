"""How much of the per-state error of the shown P_n could more search at display time remove? (docs/ACCEPTANCE_20261222.md)
Tall states (min height >= 10) of acceptance.py. Every option gives a value per state; it is moved into the bounds the app proves
in 60 ms and compared with the reference of acceptance_report.py (proven, else played = lower bound of the optimum).
    acceptance_display.py run <net A> <net B> [--gpu-gb 1.4]      nets in results/m2/acceptance/nets; one file per option, finished ones are skipped
    acceptance_display.py report <shown name> [--out <json>]
Options: beam B x depth 5 (small net ranks, large net values the best leaves, as in the app); mean of two nets; "r1": the K best
leaves are valued by the exact mean over the next unseen piece (small net ranks its plays, large net values the 4 best);
"roll": games of a fast player (small net only) from the state, with the control sum of acceptance.py.
Noise-corrected: E d^2 = error^2 + se^2 of the reference; the mean absolute error is scaled by the same factor."""
import json
import os
import sys
import time

import numpy as np

import acceptance as A

OUT = os.path.join(A.D, "display")
a = sys.argv[1:]
opt = A.opt


def run(names):
    import m6_common as C
    import m6_fast
    torch, dev = C.torch, C.dev
    C.move_feats = m6_fast.move_feats
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 1.4) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    z = A.load()
    idx = np.nonzero(z["band"] == 2)[0]
    r = z["rec"][idx]
    S = len(idx)
    rows, hold = torch.from_numpy(r["rows"].astype(np.int16)).to(dev), torch.from_numpy(r["hold"].astype(np.int64)).to(dev)
    sq = torch.from_numpy(r["w"].astype(np.int64)).to(dev)
    b0 = torch.from_numpy(z["before"][idx].astype(np.int64)).to(dev)
    bag0 = torch.where(b0 == 127, 1 << sq[:, 0], b0 | (1 << sq[:, 0]))
    g, af = bag0, []
    for i in range(6):
        g = C.bag_after(g, sq[:, i])
        af.append(g)
    af = torch.stack(af, 1)
    nets = {}
    for n in names:
        ck = torch.load(os.path.join(A.D, "nets", n + ".pt"), map_location=dev, weights_only=False)
        small = C.Net(**ck["pcfg"]).to(dev).eval()
        small.load_state_dict(ck["proxy"])
        nets[n] = (C.load_net(os.path.join(A.D, "nets", n + ".pt")), small)
    count = {"large": 0, "small": 0}
    base = C.child_values

    def counted(net, owner, *x, **k):
        count["small" if any(net is s for _, s in nets.values()) else "large"] += len(owner)
        return base(net, owner, *x, **k)

    C.child_values = counted

    def value(net, root, cr, ch, g1, q, cn, mf=None):
        v = C.child_values(net, root, cr, ch, g1, q, mf=mf)[:, :5]
        return torch.where(cn <= 0, 1.0, v.gather(1, (cn - 1).clamp(min=0)[:, None]).squeeze(1))

    def best(group, score, k):
        i = torch.argsort(score, descending=True, stable=True)
        i = i[torch.argsort(group[i], stable=True)]
        x = group[i]
        c = torch.bincount(x)
        return i[(torch.arange(len(x), device=dev) - (torch.cumsum(c, 0) - c)[x]) < k]

    @torch.no_grad()
    def reveal(large, small, lr, lh, ln, bag):
        """Mean over the next unseen piece of the best play of it. [leaves]"""
        s, p = torch.nonzero((bag[:, None] >> C.AR7) & 1, as_tuple=True)
        o, cr, ch, kd, _ = C.children(lr[s], lh[s], p)
        cn = ln[s][o] - (kd != 0).long()
        g1 = C.bag_after(bag[s], p)
        q = torch.full((len(s), 5), 7, dtype=torch.long, device=dev)
        i = best(o, value(small, o, cr, ch, g1, q, cn), 4)
        m = torch.zeros(len(s), device=dev).scatter_reduce_(0, o[i], value(large, o[i], cr[i], ch[i], g1, q, cn[i]), "amax")
        return torch.zeros(len(lr), device=dev).index_add_(0, s, m) / C.POP[bag]

    @torch.no_grad()
    def search(net, ix, n, beam, top, r1=0):
        """Root value of P_n, the search of the app (depth 5)."""
        large, small = nets[net]
        R = len(ix)
        need = torch.full((R,), n, device=dev)
        fr, fh, fo, fn = rows[ix], hold[ix], torch.arange(R, device=dev), need
        val, done = torch.zeros(R, device=dev), torch.zeros(R, dtype=torch.bool, device=dev)
        for k in range(6):
            if len(fo) == 0:
                break
            o, cr, ch, kd, _ = C.children(fr, fh, sq[ix][fo, k])
            root, cn = fo[o], fn[o] - (kd != 0).long()
            done[root[cn <= 0]] = True
            j = torch.nonzero(~done[root]).squeeze(1)
            if len(j) == 0:
                break
            key = (cr[j].long() * C._HW[:20]).sum(1) + ch[j] * C._HW[20] + cn[j] * C._HW[21] ^ root[j] * 0x9E3779B97F4A7C1
            i = torch.argsort(key, stable=True)
            j = j[i[torch.cat([torch.ones(1, dtype=torch.bool, device=dev), key[i][1:] != key[i][:-1]])]]
            root, cr, ch, cn = root[j], cr[j], ch[j], cn[j]
            q = torch.cat([sq[ix][:, k + 1:6], torch.full((R, k), 7, dtype=torch.long, device=dev)], 1)
            mf = C.move_feats(cr, ch, q[root], large.look)
            v = value(small, root, cr, ch, af[ix][:, k], q, cn, mf)
            if k == 5:
                i = best(root, v, top)
                root, cr, ch, cn = root[i], cr[i], ch[i], cn[i]
                v = value(large, root, cr, ch, af[ix][:, 5], q, cn, mf[i])
                if r1:
                    i = best(root, v, r1)
                    root = root[i]
                    v = torch.cat([reveal(large, small, cr[t], ch[t], cn[t], af[ix][root[t2], 5]) for t, t2 in zip(i.split(1500), torch.arange(len(i), device=dev).split(1500))])
                val = torch.zeros(R, device=dev).scatter_reduce_(0, root, v, "amax")
            else:
                # a position whose lines all die keeps the last value the search saw
                i = best(root, v, beam)
                fr, fh, fo, fn = cr[i], ch[i], root[i], cn[i]
        return torch.where(done, 1.0, val)

    @torch.no_grad()
    def rollouts(net, games, beam, depth, control_large, seed):
        """Mean result (control sum subtracted) of a player that uses the small net only, aiming at 5. [S, 5]"""
        large, small = nets[net]
        ctl_net = large if control_large else small
        E = S * games
        e = torch.arange(S, device=dev).repeat_interleave(games)
        seq, aft = C.make_sequences(bag0[e], sq[e], 308, seed)
        br, bh, need = rows[e].clone(), hold[e].clone(), torch.full((E,), 5, device=dev)
        ctl, act = torch.zeros(E, 5, device=dev), torch.arange(E, device=dev)
        for t in range(300):
            if len(act) == 0:
                break
            nxt = []
            for x in act.split(2048 // max(1, beam // 4)):
                if os.path.exists(A.STOP):
                    torch.cuda.synchronize()
                    sys.exit("stopped")
                w = t + torch.arange(7, device=dev)
                s7, a7 = seq[x][:, w].long(), aft[x][:, w].long()
                b, c, _ = C.pick_beam(small, br[x], bh[x], need[x], s7[:, :6], a7[:, :6], depth, beam)
                ok = b >= 0
                x, b, s7, a7 = x[ok], b[ok], s7[ok], a7[ok]
                if len(x) == 0:
                    continue
                br[x], bh[x] = c[0][b], c[1][b]
                need[x] -= (c[2][b] != 0).long()
                al = need[x] > 0
                x, s7, a7 = x[al], s7[al], a7[al]
                nxt.append(x)
                for u in torch.arange(len(x), device=dev).split(1024):
                    y, s_, a_ = x[u], s7[u], a7[u]
                    o, cr, ch, kd, ln = C.children(br[y], bh[y], s_[:, 1])
                    s, p = torch.nonzero((a_[:, 5][:, None] >> C.AR7) & 1, as_tuple=True)
                    cnt = C.POP[a_[:, 5]]
                    first = torch.cumsum(cnt, 0) - cnt
                    kk = cnt[o]
                    rep = torch.repeat_interleave(torch.arange(len(o), device=dev), kk)
                    pair = first[o[rep]] + torch.arange(len(rep), device=dev) - (torch.cumsum(kk, 0) - kk)[rep]
                    v = C.shift(C.child_values(ctl_net, pair, cr[rep], ch[rep], a_[s, 1], torch.cat([s_[s, 2:6], p[:, None]], 1))[:, :5], kd[rep], ln[rep])
                    m = C.rowmax(pair, v, len(s))
                    d = m[torch.nonzero(p == s_[s, 6]).squeeze(1)] - torch.zeros(len(y), 5, device=dev).index_add_(0, s, m) / cnt[:, None]
                    j = torch.arange(5, device=dev)[None] - (5 - need[y])[:, None]
                    ctl[y] += torch.where(j >= 0, d.gather(1, j.clamp(min=0)), 0.0)
            act = torch.cat(nxt) if nxt else act[:0]
        y = ((5 - need)[:, None] > torch.arange(5, device=dev)[None]).float() - ctl
        return y.view(S, games, 5).mean(1), y.view(S, games, 5).std(1)

    def save(name, f):
        path = os.path.join(OUT, name + ".npz")
        if os.path.exists(path):
            return
        if os.path.exists(A.STOP):
            sys.exit("stopped")
        count.update(large=0, small=0)
        t = time.time()
        d = f()
        np.savez(path, idx=idx, large=count["large"] / S, small=count["small"] / S, seconds=time.time() - t, **{k: v.cpu().numpy() for k, v in d.items()})
        print(f"{time.strftime('%H:%M')} {name}: evals per state large {count['large'] / S:.0f} small {count['small'] / S:.0f}, {time.time() - t:.0f}s, mean {d['v'].mean(0).cpu().numpy().round(4)}, peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB", flush=True)

    def beams(net, beam, top, r1=0):
        def f():
            v = torch.zeros(S, 5, device=dev)
            for n in range(1, 6):
                for ix in torch.arange(S, device=dev).split(max(4, 6000 // beam)):
                    v[ix, n - 1] = search(net, ix, n, beam, top, r1)
            v = torch.cummax(v.flip(1), 1).values.flip(1)                                      # as the app: raise P_n to P_{n+1}
            return {"v": v}
        return f

    os.makedirs(OUT, exist_ok=True)
    for n in names:
        for beam, top in ((8, 32), (24, 32), (64, 32), (64, 128), (256, 128), (256, 512)):
            save(f"{n}--b{beam}-top{top}", beams(n, beam, top))
        for beam, top, r1 in ((24, 32, 8), (24, 32, 32), (64, 128, 128)):
            save(f"{n}--b{beam}-top{top}-r1x{r1}", beams(n, beam, top, r1))
    n = names[0]
    for games in (16, 64):
        for nm, beam, depth in (("b4d2", 4, 2), ("b16d3", 16, 3)):
            for cl in (False, True):
                def f():
                    m, s = rollouts(n, games, beam, depth, cl, 31 + games)
                    return {"v": m, "sd": s}
                save(f"{n}--roll{games}-{nm}-ctl{'L' if cl else 'S'}", f)


def report(name):
    import acceptance_report
    z = A.load()
    N = len(z["rec"])
    R = acceptance_report.reference(N)
    ex = R["hi"] - R["lo"] <= 1e-4
    ref = np.where(ex, (R["lo"] + R["hi"]) / 2, np.clip(R["m"], R["lo"], R["hi"]))
    se = np.where(ex, 0, R["se"])
    t = A.table(os.path.join(A.D, f"shown-{name}.tsv"))
    X = np.array([t[i] for i in range(N)])
    F = {f[:-4]: dict(np.load(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.endswith(".npz")}
    idx = next(iter(F.values()))["idx"]
    lo, hi, r, s, game = X[idx, 10:15], X[idx, 15:20], ref[idx], se[idx], z["game"][idx]
    V = {"app (shown)": (X[idx, :5], 0, 0)} | {k: (np.clip(d["v"], lo, hi), float(d["large"]), float(d["small"])) for k, d in F.items()}
    nets = sorted({k.split("--")[0] for k in F})
    if len(nets) == 2:
        for k in [k for k in F if k.startswith(nets[0]) and nets[1] + k[len(nets[0]):] in F]:
            k2 = nets[1] + k[len(nets[0]):]
            V["mean of 2 nets" + k[len(nets[0]):]] = (np.clip((F[k]["v"] + F[k2]["v"]) / 2, lo, hi), V[k][1] + V[k2][1], V[k][2] + V[k2][2])
    rng = np.random.default_rng(0)
    half = rng.integers(0, 2, game.max() + 1)[game]                                               # weights are fitted on one half of the games and used on the other
    for k in [k for k in F if "--roll" in k]:
        for b in [x for x in V if x.endswith("--b24-top32") and x.startswith(k.split("--")[0])] + [x for x in V if x == "mean of 2 nets--b64-top128"]:
            v = np.zeros_like(r)
            for h in (0, 1):
                f, u = half != h, half == h
                for n in range(5):
                    x, y = V[k][0][f, n] - V[b][0][f, n], r[f, n] - V[b][0][f, n]
                    c = np.clip((x * y).sum() / max((x * x).sum(), 1e-9), 0, 1)
                    v[u, n] = V[b][0][u, n] + c * (V[k][0][u, n] - V[b][0][u, n])
            V[f"{b} + {k.split('--')[1]}"] = (np.clip(v, lo, hi), V[b][1] + V[k][1], V[b][2] + V[k][2])
    out = {"states": len(idx), "shown": name, "note": "too_low / too_high: parts of mae_corrected below and above the reference (too high may also mean that the reference player is weak); tall states (min height >= 10); mae_corrected = mean |d| scaled by sqrt(1 - mean se^2 / mean d^2); reference where not proven = played rate (lower bound)", "options": {}}
    boots = rng.integers(0, game.max() + 1, (500, game.max() + 1))
    mult = np.stack([np.bincount(b, minlength=game.max() + 1) for b in boots])[:, game]
    for k, (v, large, small) in V.items():
        row = {"evals_large": round(large), "evals_small": round(small)}
        for n in range(5):
            d, w = v[:, n] - r[:, n], np.concatenate([np.ones((1, len(idx))), mult])
            ab, sq, nn = (w * np.abs(d)).sum(1), (w * d ** 2).sum(1), (w * s[:, n] ** 2).sum(1)
            f = np.sqrt(np.clip(1 - nn / np.maximum(sq, 1e-12), 0, 1))
            c = ab / w.sum(1) * f
            row[f"P{n + 1}"] = {"bias": round(float(d.mean()), 4), "mae": round(float(np.abs(d).mean()), 4), "mae_corrected": round(float(c[0]), 4), "mae_corrected_se": round(float(c[1:].std()), 4), "rmse_corrected": round(float(np.sqrt(max((sq[0] - nn[0]) / len(d), 0))), 4),
                                 "too_low": round(float(np.maximum(-d, 0).mean() * f[0]), 4), "too_high": round(float(np.maximum(d, 0).mean() * f[0]), 4)}
        out["options"][k] = row
        print(f"{k:58s} L {large:7.0f} S {small:8.0f} | " + " | ".join(f"P{n} {row[f'P{n}']['bias']:+.4f} mae {row[f'P{n}']['mae']:.4f} corr {row[f'P{n}']['mae_corrected']:.4f}±{row[f'P{n}']['mae_corrected_se']:.4f} low {row[f'P{n}']['too_low']:.4f} high {row[f'P{n}']['too_high']:.4f}" for n in (3, 4, 5)))
    # sampling error alone of a played rate by the strong player with few games (measured spread per state, no other error)
    q = dict(np.load(os.path.join(A.D, "play-run9n@64.5.npz")))
    n = np.maximum(q["n"][idx], 1)
    var = np.maximum(q["s2"][idx] / n - (q["s1"][idx] / n) ** 2, 0) * n / np.maximum(n - 1, 1) * ~ex[idx]
    out["games_of_the_strong_player"] = {str(g): {f"P{k + 1}": round(float((.798 * np.sqrt(var[:, k] / g)).mean()), 4) for k in range(5)} for g in (4, 16, 64, 256)}
    print("mean sampling error with N games of run9n@64:5", out["games_of_the_strong_player"])
    out["reference_players"] = R["info"]
    p = opt("--out", os.path.join(A.HERE, "results", "acceptance-display-20261222.json"))
    json.dump(out, open(p, "w"), indent=1)


if __name__ == "__main__":
    if a[0] == "run":
        run(a[1:3])
    else:
        report(a[1])
