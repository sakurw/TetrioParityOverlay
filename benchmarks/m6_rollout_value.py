"""Shown value from short games of the strong player: root play, then m moves with new pieces, R games per position; value = mean of the value W45 would show at the end
(T-spins on the way credited, dead end 0). Question: is it so much better than the value at the root that a GPU display is worth building? docs/ROLLOUT_VALUE_20261223.md

    m6_rollout_value.py rule       writes the rule into results/rollout-value-20261223.json (before anything is scored)
    m6_rollout_value.py latency    ms per move step for ONE position (batch = its R games), next to whatever else uses the GPU
    m6_rollout_value.py run        games for 1,000 validation positions (P_4, P_5) and 444 truth-audit positions (P_2, P_3); every part is kept, the same command goes on
    m6_rollout_value.py score      tables and decision
    m6_rollout_value.py whole      check of the variants that passed: whole sequence for one position timed, and the accuracy of exactly that (single-stage 64:5, R = 8, 16)
Stop: file STOP in results/m2/m6/rollout (never kill it). GPU memory: --gpu-gb 3.

A search of a position gives its value AND its move, so m moves cost m searches after the root search (the root play itself is known from the root search):
    root play -> reveal 1 -> search (value for m = 1, move) -> reveal 2 -> search (value for m = 2, move) ...
Reveals: a Sobol net per position (random digital shift), so the first R = 4, 8, .. of the 64 games are spread evenly over the bag at every step; every block of R games is one estimate.
Luck subtraction: for every reveal minus (value of the best move by the net for the piece that came - its mean over all pieces that could come)."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import m6_closed_loop
import m6_common as C
import m6_evals as M
import m6_fast
from m6_common import NL, dev

X = os.path.join(C.M6, "exact")
NET = os.path.join(X, "run15-best-30min.pt")
D = os.path.join(C.M6, "rollout")
OUT = os.path.join(C.HERE, "results", "rollout-value-20261223.json")
MS, RS, G = 6, (4, 8, 16, 32, 64), 64
# name: (search that moves, search that gives the value at the end; None = the same search)
PLAYERS = {"64:5": ("8:3+64:5", None), "24:5": ("8:3+24:5", None), "16:3, end 64:5": ("16:3", "8:3+64:5")}
u8 = torch.uint8
RULE = {
    "fixed": "before any accuracy number was computed",
    "estimate": "x = w root + (1 - w) rollout mean; root = the value W45 shows now (search + mix, without proof bounds); one w per variant for P_4 and P_5 together, fitted on the other four fifths of the replay "
                "games (5 folds). Rollout mean with and without luck subtraction are separate variants.",
    "error": "squared error against 16 games of run15 with other random pieces on 1,000 undecided positions of 158 replay games, noise of the finite number of games removed, mean of P_4 and P_5; "
             "ratio to the root value; standard errors paired, bootstrap over replay games",
    "worth building": "some variant with (total time of one position <= 80 ms and squared error at least 20% lower) or (<= 400 ms and at least 35% lower), the reduction more than 2 SE from 0, and on the truth audit "
                      "(positions with a middle exact P_2) |mean error of P_2| <= .02 and mean absolute error of P_2 not higher than that of the root value. Time: median, P_4 and P_5 together (batch 2 R), "
                      "GPU shared as measured; the root search is not counted.",
    "limits": "the reference is the play of run15 itself, so weaknesses of run15 do not show there; vote games and the exact positions are the independent checks. The best of many variants looks a little too good.",
}


def coefficients():
    J = json.load(open(os.path.join(C.M2, "app-model", "reliability.json")))["shownValue"]
    return J["clip"], {"24": torch.tensor(J["coefficients"], device=dev).double(), "64": torch.tensor(J["wide"]["coefficients"], device=dev).double()}


class Searcher:
    def __init__(self, load=16000):
        self.pl, self.load = M.Player(NET), load
        self.net, self.prox = self.pl.net, self.pl.prox
        self.f, self.p = self.pl.fast[id(self.net)], self.pl.fast[id(self.prox)]
        self.clip, self.co = coefficients()

    def search(self, spec, r, h, g, sq, need):
        """Shown value for `need` more T-spins and the move. Returns value, rows, hold, kind of the chosen move (dead end: value 0)."""
        n = len(r)
        af, a = [], g
        for k in range(6):
            a = C.bag_after(a, sq[:, k])
            af.append(a)
        af = torch.stack(af, 1)
        b, c, v = C.pick_spec(self.net, r, h, need, sq, af, spec, inner=self.prox, load=self.load)
        if c is None or not len(c[0]):
            return torch.zeros(n, device=dev), r, h, torch.zeros(n, dtype=u8, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        j, ok = b.clamp(min=0), b >= 0
        kd = c[2][j]
        n2 = need - (kd != 0).long()
        q = C.child_values(self.net, torch.arange(n, device=dev), c[0][j], c[1][j], af[:, 0], sq[:, 1:6])
        q = torch.where(n2 > 0, q.gather(1, (n2 - 1).clamp(min=0)[:, None]).squeeze(1), 1.0)
        co = self.co["24" if "24:5" in spec or spec == "16:3" else "64"][need - 1]
        lg = lambda x: torch.logit(x.double().clamp(self.clip, 1 - self.clip))  # noqa: E731
        p = torch.where(ok & (v > self.clip), torch.sigmoid(co[:, 0] + co[:, 1] * lg(v) + co[:, 2] * lg(q)), 0.0)
        return p.float(), torch.where(ok[:, None], c[0][j], r), torch.where(ok, c[1][j].long(), h), torch.where(ok, kd, 0), ok

    def luck(self, r, h, g, q, x6, need):
        """(mean over every reveal, value for the piece that came) of the best next move by the net, for the layer `need`."""
        n, h, g, q, x6 = len(r), h.to(u8), g.to(u8), q.to(u8).contiguous(), x6.to(u8)
        r, at = r.contiguous(), (need - 1)[:, None]
        mean = m6_fast.deep_values(self.f, self.p, r, h, g, q, 3, 1, NL)
        start, cnt, o, cr, ch, kd, ln = m6_fast.children(r, h, q[:, 0].contiguous())
        if not len(o):
            return torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        g1, q2 = C.bag_after(g.long(), q[:, 0].long()).to(u8), torch.cat([q[:, 1:], x6[:, None]], 1).contiguous()
        qf, mf = m6_fast.queue_step(g1, q2)[2], m6_fast.move_feats(cr, ch, q2.index_select(0, o), 1)
        kp = m6_fast.prefilter(self.p(cr, ch, g1, qf, o, mf, kd, ln), start, cnt, 3)[0]
        came = C.rowmax(o.index_select(0, kp).long(), self.f(cr, ch, g1, qf, o, mf, kd, ln, kp), n)
        return mean.gather(1, at).squeeze(1), came.gather(1, at).squeeze(1)


def spread(n, seed):
    """[n positions, 64 games, 6 reveals] numbers in [0, 1): Sobol net, one random digital shift per position and step."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    s = (torch.quasirandom.SobolEngine(MS).draw(G) * G).floor().long().to(dev)
    shift = torch.randint(0, G, (n, 1, MS), device=dev, generator=gen)
    return ((s[None] ^ shift) + torch.rand(n, G, MS, device=dev, generator=gen)) / G


@torch.no_grad()
def rollouts(S, name, r, h, g, w, n, u, luck=True):
    """Values [N, 64, 6] at m = 1..6 and the luck that came until then, after the root play of the 64:5 search."""
    move, end = PLAYERS[name]
    N = len(r)
    _, r1, h1, kd, ok = S.search("8:3+64:5", r, h, g, w, torch.full((N,), n, device=dev))
    ep = torch.arange(N, device=dev).repeat_interleave(G)
    rows, hold, bag, q = r1[ep].clone(), h1[ep].clone(), C.bag_after(g, w[:, 0])[ep], w[ep, 1:].clone()
    need = (n - (kd != 0).long())[ep]
    val, lk = torch.zeros(N * G, MS, device=dev), torch.zeros(N * G, MS, device=dev)
    won = ok[ep] & (need <= 0)
    val[won] = 1
    act = torch.nonzero(ok[ep] & ~won).squeeze(1)
    uu = u.reshape(N * G, MS)
    for m in range(MS):
        if not len(act):
            break
        t = C.tail(bag[act], q[act])
        k = torch.minimum((uu[act, m] * C.POP[t]).long(), C.POP[t] - 1)
        x6 = C.NTH[t, k]
        if luck:
            for i in torch.arange(len(act), device=dev).split(4096):
                a = act[i]
                mean, came = S.luck(rows[a], hold[a], bag[a], q[a], x6[i], need[a])
                lk[a, m:] += (came - mean)[:, None]
        sq = torch.cat([q[act], x6[:, None]], 1)
        out = [S.search(move, rows[act[i]], hold[act[i]], bag[act[i]], sq[i], need[act[i]]) for i in torch.arange(len(act), device=dev).split(4096)]
        v, r2, h2, kd, ok = (torch.cat([o[i] for o in out]) for i in range(5))
        if end:
            v = torch.cat([S.search(end, rows[act[i]], hold[act[i]], bag[act[i]], sq[i], need[act[i]])[0] for i in torch.arange(len(act), device=dev).split(4096)])
        val[act, m] = v
        bag[act], q[act], rows[act], hold[act] = C.bag_after(bag[act], q[act, 0]), sq[:, 1:], r2, h2
        need[act] -= (kd != 0).long()
        w1 = ok & (need[act] <= 0)
        val[act[w1], m + 1:] = 1
        act = act[ok & ~w1]
    return val.view(N, G, MS), lk.view(N, G, MS)


def positions():
    V = torch.load(os.path.join(X, "fit-val-run15.pt"), map_location=dev)
    a = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
    t = lambda k, d=np.int64: torch.from_numpy(a[k].astype(d)).to(dev)  # noqa: E731
    # "before" of the audit is the set after the current piece was drawn; g0 is the set it was drawn from
    cur, left = t("win")[:, 0], t("before")
    g0 = torch.where(left == 127, 0, left) | (1 << cur)
    assert bool((C.tail(g0, t("win")) == t("bag")).all())
    return {"validation": ((V["rows"], V["hold"].long(), V["g0"].long(), V["win"].long()), (4, 5)), "audit": ((t("rows", np.int16), t("hold"), g0, t("win")), (2, 3))}


def run(A):
    S, P = Searcher(), positions()
    for name in PLAYERS:
        for part, (x, ns) in P.items():
            for n in ns:
                f = os.path.join(D, f"{part}-P{n}-{name.replace(':', 'd').replace(', ', '-').replace(' ', '')}.pt")
                old = torch.load(f) if os.path.exists(f) else {"val": [], "luck": []}
                u = spread(len(x[0]), 1000 * n + (part == "audit"))
                for i in torch.arange(len(x[0]), device=dev).split(125)[len(old["val"]):]:
                    if os.path.exists(os.path.join(D, "STOP")):
                        print("stop file", flush=True)
                        return
                    t = time.time()
                    v, l = rollouts(S, name, *(y[i] for y in x), n, u[i])
                    m6_fast.check()
                    old["val"].append(v.cpu()); old["luck"].append(l.cpu())
                    torch.save(old, f + ".tmp")
                    os.replace(f + ".tmp", f)
                    print(json.dumps({"player": name, "part": part, "P": n, "positions": sum(map(len, old["val"])), "s": round(time.time() - t, 1), "mean at m = 1..6": [round(z, 3) for z in v.mean((0, 1)).tolist()],
                                      "mean luck": round(l[..., -1].mean().item(), 4), "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}), flush=True)
    print("done", flush=True)


# ------------------------------------------------ time for one position ------------------------------------------------
@torch.no_grad()
def latency(A):
    S = Searcher(load=1 << 20)
    (r, h, g, w), _ = positions()["validation"]
    gen = torch.Generator(device=dev).manual_seed(3)
    P5 = torch.load(os.path.join(X, "fit-val-run15.pt"), map_location=dev)["wins"][5].float().mean(1)
    pick = torch.nonzero((P5 > .2) & (P5 < .9)).squeeze(1)
    pick = pick[torch.randperm(len(pick), device=dev, generator=gen)[:A.reps]]
    res = {"positions": len(pick), "gpu": os.popen("nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader").read().strip(), "ms per step": {}, "note": "one step = one search of the whole batch; batch 2 R = P_4 and P_5"}
    for spec in ("64:5", "24:5", "16:3", "64:3", "24:3", "luck"):
        for B in (1, 8, 16, 32, 64, 128):
            T, cpu = [], []
            for k, p in enumerate([pick[0], *pick]):
                i = p.repeat(B)
                q = C.draw_queue(g[i], gen)
                sq = torch.cat([q, C.draw(C.tail(g[i], q), gen)[:, None]], 1)        # same board, new pieces: as in the games of one position
                nd = torch.where(torch.arange(B, device=dev) % 2 == 0, 5, 4)
                torch.cuda.synchronize()
                t, c = time.perf_counter(), time.process_time()
                if spec == "luck":
                    S.luck(r[i], h[i], g[i], q, sq[:, 5], nd)
                else:
                    S.search(spec, r[i], h[i], g[i], sq, nd)
                torch.cuda.synchronize()
                if k:
                    T.append(1000 * (time.perf_counter() - t)); cpu.append(1000 * (time.process_time() - c))
            res["ms per step"].setdefault(spec, {})[str(B)] = {"median": round(float(np.median(T)), 1), "p95": round(float(np.percentile(T, 95)), 1), "least": round(min(T), 1), "cpu": round(float(np.mean(cpu)), 1)}
        print(spec, res["ms per step"][spec], flush=True)
    # how much of a step is launching and waiting: number of torch operations and host reads in one search
    from torch.profiler import ProfilerActivity, profile
    i = pick[1].repeat(32)
    q = C.draw_queue(g[i], gen)
    sq = torch.cat([q, C.draw(C.tail(g[i], q), gen)[:, None]], 1)
    with profile(activities=[ProfilerActivity.CPU]) as pr:
        S.search("64:5", r[i], h[i], g[i], sq, torch.full((32,), 5, device=dev))
    ev = {e.key: e.count for e in pr.key_averages()}
    res["one 64:5 search, batch 32"] = {"torch operations": int(sum(v for k, v in ev.items() if k.startswith("aten::"))), "reads by the host (item, nonzero, tolist)": int(sum(ev.get(k, 0) for k in ("aten::item", "aten::nonzero", "aten::_local_scalar_dense")))}
    J = json.load(open(OUT))
    J["latency" + A.suffix] = res
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "ms per step"}), flush=True)


@torch.no_grad()
def whole(A):
    """latency() times single steps of the plain 64:5 search, run() used the two-stage search 8:3 + 64:5. Here both are the same: plain 64:5, one position at a time, P_4 and P_5 in one batch."""
    global G, MS
    S, res = Searcher(load=1 << 20), {"gpu": os.popen("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader").read().strip(), "ms": {}, "accuracy, rollout mean alone": {}}
    x, _ = positions()["validation"]
    V = torch.load(os.path.join(X, "fit-val-run15.pt"), map_location=dev)["wins"]
    PLAYERS["plain"] = ("64:5", None)
    for layers in ((4, 5), (1, 2, 3, 4, 5)):
        for R, m in ((8, 1), (8, 2), (16, 2), (32, 2), (8, 3), (16, 3), (8, 4)):
            T = []
            for k in range(A.reps + 1):
                r, h, g, w = (y[(37 * k) % 1000][None] for y in x)
                r1, h1, kd, ok = S.search("64:5", r, h, g, w, torch.full((1,), 5, device=dev))[1:]      # root play: known before the clock starts
                N, need = R * len(layers), (torch.tensor(layers, device=dev).repeat_interleave(R) - int(kd[0] != 0)).clamp(min=1)
                rows, hold, bag, q = r1.repeat(N, 1), h1.repeat(N), C.bag_after(g, w[:, 0]).repeat(N), w[:, 1:].repeat(N, 1)
                torch.cuda.synchronize()
                t = time.perf_counter()
                val, act = torch.zeros(N, device=dev), torch.arange(N, device=dev)
                for j in range(m):
                    x6 = C.draw(C.tail(bag[act], q[act]))
                    sq = torch.cat([q[act], x6[:, None]], 1)
                    v, r2, h2, kd, ok = S.search("64:5", rows[act], hold[act], bag[act], sq, need[act])
                    val[act] = v
                    bag[act], q[act], rows[act], hold[act] = C.bag_after(bag[act], q[act, 0]), sq[:, 1:], r2, h2
                    need[act] -= (kd != 0).long()
                    act = act[ok & (need[act] > 0)]
                    if not len(act):
                        break
                val.view(len(layers), R).mean(1).tolist()
                if k:
                    T.append(1000 * (time.perf_counter() - t))
            res["ms"][f"P_{layers[0]}..P_{layers[-1]}, R {R}, m {m}"] = {"median": round(float(np.median(T)), 1), "p95": round(float(np.percentile(T, 95)), 1)}
            print(layers, R, m, res["ms"][f"P_{layers[0]}..P_{layers[-1]}, R {R}, m {m}"], flush=True)
    S.load, MS = 16000, 4
    for G in (8, 16):
        e = []
        for n in (4, 5):
            v = torch.cat([rollouts(S, "plain", *(y[i] for y in x), n, spread(len(x[0]), 7000 + n)[i], False)[0] for i in torch.arange(len(x[0]), device=dev).split(400 // G)]).mean(1)
            y = V[n].float()
            e.append((v - y.mean(1, keepdim=True)).square().mean(0) - (y.var(1) / y.shape[1]).mean())
        res["accuracy, rollout mean alone"][f"R {G}"] = {f"m {m + 1}": {"P4": round(e[0][m].item() ** .5, 4), "P5": round(e[1][m].item() ** .5, 4)} for m in range(MS)}
        print(G, res["accuracy, rollout mean alone"][f"R {G}"], flush=True)
    J = json.load(open(OUT))
    J["whole sequence, plain 64:5"] = res
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)


# ------------------------------------------------ score ------------------------------------------------
def score(A):
    import m6_metrics2 as Q
    J = json.load(open(OUT))
    S = Searcher()
    P = positions()
    V, Vv = (torch.load(os.path.join(X, f), map_location="cpu") for f in ("fit-val-run15.pt", "fit-val-vote.pt"))
    game = torch.from_numpy(m6_closed_loop.games_of_val())
    NG = int(game.max()) + 1
    gen = torch.Generator().manual_seed(11)
    B = torch.stack([torch.bincount(torch.randint(NG, (NG,), generator=gen), minlength=NG)[game].double() for _ in range(2000)])
    B /= B.sum(1, keepdim=True)
    fold = torch.from_numpy(np.random.default_rng(3).permutation(NG) % 5)[game]
    root = {}
    for part, (x, _) in P.items():
        root[part] = Q.shown_p(S.pl, dict(zip(("rows", "hold", "g0", "win"), x))).cpu().double()
    y = {n: V["wins"][n].double() for n in (4, 5)}
    yv = {n: Vv["wins"][n].double() for n in (4, 5)}
    a = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
    aud = {n: (torch.from_numpy(a["lo"][:, n - 1]).double(), torch.from_numpy((a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1])) for n in (2, 3)}
    ag = torch.unique(torch.from_numpy(a["cluster"].astype(np.int64)), return_inverse=True)[1]
    r0 = {n: root["validation"][:, n - 1] for n in (4, 5)}
    mid = torch.stack([(r0[n] >= .3) & (r0[n] <= .7) for n in (4, 5)])
    noise = {id(z): {n: z[n].var(1) / z[n].shape[1] for n in (4, 5)} for z in (y, yv)}

    def errors(x, ref):                                              # [2, positions] squared error without game noise, mean over the blocks of R games; x[n] [positions, blocks]
        return torch.stack([(x[n] - ref[n].mean(1, keepdim=True)).square().mean(1) - noise[id(ref)][n] for n in (4, 5)])

    base, basev = errors({n: r0[n][:, None] for n in (4, 5)}, y), errors({n: r0[n][:, None] for n in (4, 5)}, yv)
    rm = lambda e: round(max(e.mean().item(), 0) ** .5, 4)  # noqa: E731

    def audit_of(x2):
        out = {}
        for n in (2, 3):
            ex, k = aud[n]
            d = x2[n][k] - ex[k][:, None]
            out[f"P{n}"] = {"n": int(k.sum()), "signed": round(d.mean().item(), 4), "mean abs": round(d.abs().mean().item(), 4)}
        return out

    J["root value now"] = {"P4": rm(base[0]), "P5": rm(base[1]), "bias": [round((r0[n] - y[n].mean(1)).mean().item(), 4) for n in (4, 5)], "squared error": round(base.mean().item(), 6), "shown .3-.7": {"P4": rm(base[0][mid[0]]), "P5": rm(base[1][mid[1]]),
                           "positions": mid.sum(1).tolist()}, "against vote games": {"P4": rm(basev[0]), "P5": rm(basev[1])}, "audit": audit_of({n: root["audit"][:, n - 1][:, None] for n in (2, 3)})}
    rows = []
    for name in PLAYERS:
        f = lambda part, n: os.path.join(D, f"{part}-P{n}-{name.replace(':', 'd').replace(', ', '-').replace(' ', '')}.pt")  # noqa: B023,E731
        if not all(os.path.exists(f(p, n)) for p, (_, ns) in P.items() for n in ns):
            continue
        T = {(p, n): {k: torch.cat(v).double() for k, v in torch.load(f(p, n)).items()} for p, (_, ns) in P.items() for n in ns}
        for cv in (False, True):
            for m in range(1, MS + 1):
                for R in RS:
                    def est(p, n):
                        t = T[p, n]                                  # noqa: B023
                        z = t["val"][:, :, m - 1] - (t["luck"][:, :, m - 1] if cv else 0)      # noqa: B023
                        return z.view(len(z), G // R, R).mean(2).clamp(0, 1)                  # noqa: B023
                    x = {n: est("validation", n) for n in (4, 5)}
                    w = torch.zeros(len(game), dtype=torch.float64)  # weight of the root value, fitted without the fold
                    ws = []

                    def weight(k):
                        num = den = 0.0
                        for n in (4, 5):
                            d, t = r0[n][k, None] - x[n][k], y[n].mean(1)[k, None] - x[n][k]      # noqa: B023
                            num, den = num + (d * t).sum(), den + d.square().sum()
                        return (num / den.clamp(min=1e-12)).clamp(0, 1)
                    for q in range(5):
                        ws.append(weight(fold != q).item())
                        w[fold == q] = ws[-1]
                    allw = weight(torch.ones(len(game), dtype=torch.bool)).item()
                    bl = {n: w[:, None] * r0[n][:, None] + (1 - w[:, None]) * x[n] for n in (4, 5)}
                    e, ep, ev = errors(bl, y), errors(x, y), errors(bl, yv)
                    ratio = lambda e_, b_: (e_.mean() / b_.mean() - 1).item()  # noqa: E731
                    bt = ((e.mean(0) @ B.T) / (base.mean(0) @ B.T) - 1).std().item()
                    btv = ((ev.mean(0) @ B.T) / (basev.mean(0) @ B.T) - 1).std().item()
                    pa = audit_of({n: allw * root["audit"][:, n - 1][:, None] + (1 - allw) * est("audit", n) for n in (2, 3)})
                    rows.append({"player": name, "luck subtracted": cv, "m": m, "R": R, "root weight": round(allw, 3), "P4": rm(e[0]), "P5": rm(e[1]), "bias": [round((bl[n].mean(1) - y[n].mean(1)).mean().item(), 4) for n in (4, 5)],
                                 "squared error change": round(ratio(e, base), 4), "se": round(bt, 4), "rollout alone": {"P4": rm(ep[0]), "P5": rm(ep[1]), "change": round(ratio(ep, base), 4)},
                                 "shown .3-.7": {"P4": rm(e[0][mid[0]]), "P5": rm(e[1][mid[1]]), "change": round((e[mid].mean() / base[mid].mean() - 1).item(), 4)},
                                 "against vote games": {"change": round(ratio(ev, basev), 4), "se": round(btv, 4)}, "audit": pa, "audit, rollout alone": audit_of({n: est("audit", n) for n in (2, 3)})})
    J["variants"] = rows
    L = J.get("latency", {}).get("ms per step", {})

    def ms(v, rounds=1):
        b = str(2 * v["R"])
        if b not in L.get("64:5", {}):
            return None
        g_ = lambda s: L[s][b]["median"]  # noqa: E731
        t = v["m"] * g_("64:5" if v["player"] == "64:5" else "24:5") if not v["player"].startswith("16:3") else (v["m"] - 1) * g_("16:3") + g_("64:5")
        return round(t + (v["m"] * g_("luck") if v["luck subtracted"] else 0), 1)

    ok = []
    for v in rows:
        v["ms, one position, P4 and P5"] = t = ms(v)
        a2, b2 = v["audit"]["P2"], J["root value now"]["audit"]["P2"]
        acc = v["squared error change"] + 2 * v["se"] < 0 and abs(a2["signed"]) <= .02 and a2["mean abs"] <= b2["mean abs"]
        v["passes"] = [bool(acc and t is not None and t <= 80 and v["squared error change"] <= -.20), bool(acc and t is not None and t <= 400 and v["squared error change"] <= -.35)]
        ok += [v] if any(v["passes"]) else []
    J["decision"] = {"worth building": bool(ok), "variants that pass": len(ok), "best within 80 ms": min((v for v in rows if (v["ms, one position, P4 and P5"] or 1e9) <= 80), key=lambda v: v["squared error change"], default=None),
                     "best within 400 ms": min((v for v in rows if (v["ms, one position, P4 and P5"] or 1e9) <= 400), key=lambda v: v["squared error change"], default=None), "best at any time": min(rows, key=lambda v: v["squared error change"])}
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    print("root now", json.dumps(J["root value now"]))
    for v in rows:
        if v["R"] in (8, 16, 64) and v["m"] in (1, 2, 4, 6):
            print(f"{v['player']:15s} luck {int(v['luck subtracted'])} m {v['m']} R {v['R']:2d} | w {v['root weight']:.2f} P4 {v['P4']:.4f} P5 {v['P5']:.4f} change {100 * v['squared error change']:+.1f} +- {100 * v['se']:.1f}% (alone {100 * v['rollout alone']['change']:+.0f}%) | "
                  f"mid {100 * v['shown .3-.7']['change']:+.0f}% | vote {100 * v['against vote games']['change']:+.0f} +- {100 * v['against vote games']['se']:.0f}% | exact P2 {v['audit']['P2']['signed']:+.3f} / {v['audit']['P2']['mean abs']:.3f} P3 {v['audit']['P3']['signed']:+.3f} / {v['audit']['P3']['mean abs']:.3f} | {v['ms, one position, P4 and P5']} ms {v['passes']}")
    print(json.dumps(J["decision"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("--gpu-gb", type=float, default=2.8); ap.add_argument("--reps", type=int, default=30); ap.add_argument("--suffix", default="")
    A = ap.parse_args()
    os.makedirs(D, exist_ok=True)
    if A.mode == "rule":
        if os.path.exists(OUT):
            sys.exit("the rule is written already")
        json.dump({"time of the rule": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE}, open(OUT, "w", newline="\n"), indent=1)
        return
    if "rule" not in json.load(open(OUT)):
        sys.exit("write the rule first")
    torch.cuda.set_per_process_memory_fraction(A.gpu_gb / 16)
    torch.set_num_threads(1)
    {"latency": latency, "run": run, "whole": whole, "score": score}[A.mode](A)


if __name__ == "__main__":
    main()
