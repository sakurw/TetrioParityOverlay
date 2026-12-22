"""M6 fine-tuning for the error of single states: value learning of one FIXED strong player with low-variance labels.

Player: frozen net(s), staged search (8:3, then for every value < .99 the strong stage: beam 64:5 of one net, or a team of m6_team.py,
e.g. vote:64 of two nets), counts down from n T-spins; only the layer it aims at is trained.
Label of W(s) (state before the reveal) at the aimed layer (idea and measurement: error_anatomy.py, "control sum"):
    L_t = M_t + lam (Y_t - U_t),  M_t = mean over EVERY reveal of the best next move by the net, U_t = the same value for the piece that
    came, Y_t = L_(t+1) of the state after the player's move (1 after the last T-spin, 0 after a dead end).
E[U_t] = M_t, so for lam = 1 the label is unbiased for the player's true rate; the luck of the pieces is subtracted move by move.
Held-out check in the process: every --val-min minutes the shown value (24:5 search) is scored on validation states from games that are
never used as starts; best.pt = lowest error; two bad checks in a row -> back to best.pt with half the learning rate; 3 times -> end.

Usage: <venv python> m6_fit.py val <player.pt> [--states 1000] [--games 16]     -> m6/exact/fit-val.pt, fit-split.npz (row numbers only)
       <venv python> m6_fit.py wins <out.pt> <player.pt>[,...] [--team vote:64] [--games 16]     the same states and pieces played by another player
       <venv python> m6_fit.py train <tag> --init <net.pt> --actor <net.pt>[,<net.pt>] [--team vote:64] [--hours 8] ...   (STOP file ends it, same command resumes)"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import m6_common as C
import m6_evals as M
import m6_fast
import m6_team
from m6_common import NL, dev

X = os.path.join(C.M6, "exact")
VAL, SPLIT = os.path.join(X, "fit-val.pt"), os.path.join(X, "fit-split.npz")
SPEC = "8:3+64:5"
u8 = torch.uint8


def bags(g, w):
    out = []
    for k in range(6):
        g = C.bag_after(g, w[:, k])
        out.append(g)
    return torch.stack(out, 1)


def search(pl, net, prox, r, h, g, w, n, spec, chunk=256):
    pl.fast[id(net)], pl.fast[id(prox)] = m6_fast.Frozen(C, net), m6_fast.Frozen(C, prox)
    af = bags(g, w)
    return torch.cat([C.pick_spec(net, r[i], h[i], torch.full((len(i),), n, device=dev), w[i], af[i], spec, inner=prox)[2]
                      for i in torch.arange(len(r), device=dev).split(chunk)]).float()


def score(T, pl, net, prox):
    low, out = M.lowest_column(T["rows"]), {}
    for n in (4, 5):
        y = T["wins"][n].to(dev)
        m, nz, v = y.mean(1), y.var(1) / y.shape[1], search(pl, net, prox, T["rows"], T["hold"], T["g0"], T["win"], n, "24:5")
        e = v - m
        f = lambda q: round(max((e[q].square().mean() - nz[q].mean()).item(), 0) ** 0.5, 4)  # noqa: E731
        out[f"P{n}"] = {"gap": round(e.mean().item(), 4), "rmse": f(low >= 0), "mae": round(e.abs().mean().item(), 4), "rmse_10+": f(low >= 10), "rmse_6-9": f(low < 10)}
    out["J"] = round((out["P4"]["rmse"] + out["P5"]["rmse"]) / 2, 5)
    return out


# ------------------------------------------------ validation states ------------------------------------------------
def make_val():
    a = sys.argv[2:]
    opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
    torch.cuda.set_per_process_memory_fraction(1.8 / 16)
    # the rows of real.npz with their game number, exactly as m6_netstudy_data.make_real builds them (numbers stay in memory)
    P, ids, rec = {c: i for i, c in enumerate("ijlostz")}, {}, []
    up = lambda c: P[c]  # noqa: E731
    for line in open(os.path.join(C.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        g = ids.setdefault(e["id"], len(ids))
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
            continue
        rec.append([g] + r + [0] * (20 - len(r)) + [7 if e["hold"] is None else up(e["hold"]), up(e["cur"]), sum(1 << up(c) for c in e["bag_rem"])] + [up(c) for c in e["next"][:5]])
    n = len(ids)
    del ids
    t = np.array(rec, np.int32)
    test = np.isin(t[:, 0], np.random.default_rng(1).permutation(n)[:max(n // 8, 1)])
    g0 = t[:, 23] | (1 << t[:, 22])
    win = np.concatenate([t[:, 22:23], t[:, 24:29]], 1)
    ok, g = np.ones(len(t), bool), g0.copy()
    for k in range(6):
        ok &= (g >> win[:, k] & 1) == 1
        g &= ~(1 << win[:, k])
        g[g == 0] = 127
    z = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz"))
    k = ~test & ok
    assert (t[k, 1:21] == z["train_rows"]).all() and (win[k] == z["train_win"]).all(), "the rebuilt rows differ from real.npz"
    game = t[k, 0]
    games = np.unique(game)
    # games with a state of the acceptance test (acceptance.py): never a start, never a validation state
    acc = np.fromfile(os.path.join(C.M2, "acceptance", "states48.bin"), np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")]))
    key = lambda r, h, w: np.concatenate([r.astype(np.int32), h[:, None].astype(np.int32), w.astype(np.int32)], 1)  # noqa: E731
    want = {x.tobytes() for x in key(acc["rows"], acc["hold"], acc["w"])}
    hit = np.array([x.tobytes() in want for x in key(t[:, 1:21], t[:, 21], win)])
    print("acceptance states", len(want), "found in the replay rows", int(hit.sum()), flush=True)
    accept = np.isin(game, np.unique(t[hit, 0]))
    held = np.isin(game, np.random.default_rng(77).permutation(games)[:len(games) // 12]) & ~accept
    pl = M.Player(a[0], SPEC)
    R = {q: torch.from_numpy(z[f"train_{q}"].astype(np.int16 if q == "rows" else np.int64)) for q in ("rows", "hold", "g0", "win")}
    low = M.lowest_column(R["rows"].to(dev)).cpu()
    i = torch.nonzero(torch.from_numpy(held) & (low >= 6)).squeeze(1)
    i = i[torch.randperm(len(i), generator=torch.Generator().manual_seed(9))[:16000]]
    r, h, g, w = (R[q][i].to(dev) for q in ("rows", "hold", "g0", "win"))
    v = search(pl, pl.net, pl.prox, r, h, g, w, 5, "4:3", 2048)
    u = torch.nonzero((v > .03) & (v < .97)).squeeze(1)[:opt("--states", 1000)]
    np.savez(SPLIT, held_games_rows=np.nonzero(held | accept)[0], val_rows=i[u.cpu()].numpy())
    r, h, g, w = r[u], h[u], g[u], w[u]
    print("games", len(games), "held-out rows", int(held.sum()), "acceptance-game rows", int(accept.sum()), "undecided", len(u), "of", len(i), flush=True)
    K = opt("--games", 16)
    ep = torch.arange(len(u), device=dev).repeat_interleave(K)
    T = {"rows": r, "hold": h, "g0": g, "win": w, "wins": {}, "player": SPEC, "seed": "8800 + n"}
    for n in (5, 4):
        s, t0 = time.time(), None
        sq, at = C.make_sequences(g[ep], w[ep], 308, 8800 + n)
        res = C.play(lambda *q: C.pick_spec(pl.net, *q, SPEC, inner=pl.prox), r[ep], h[ep], torch.full((len(ep),), n, device=dev), sq, at, 300, 1024)[0]
        T["wins"][n] = res.float().view(-1, K).cpu()
        torch.save(T, VAL)
        print("P", n, "played", T["wins"][n].mean().item(), round(time.time() - s), "s", flush=True)


def make_wins():
    """fit-val.pt with the games of another player; same pieces, so the difference is paired."""
    a = sys.argv[2:]
    opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
    torch.cuda.set_per_process_memory_fraction(4 / 16)
    kind, w = opt("--team", "vote:64").split(":")
    team = m6_team.Team(a[1].split(","), kind, int(w))
    V = torch.load(VAL, map_location=dev)
    K, low = opt("--games", 16), M.lowest_column(V["rows"]).cpu()
    ep = torch.arange(len(V["rows"]), device=dev).repeat_interleave(K)
    old, V["wins"], V["player"] = V["wins"], {}, f"{kind}:{w} of {a[1]}"
    for n in (5, 4):
        t = time.time()
        sq, at = C.make_sequences(V["g0"][ep], V["win"][ep], 308, 8800 + n)
        x = C.play(team.pick, V["rows"][ep], V["hold"][ep], torch.full((len(ep),), n, device=dev), sq, at, 300, 1024)[0].float().view(-1, K).cpu()
        V["wins"][n] = x
        torch.save(V, a[0])
        d = x.mean(1) - old[n].cpu().mean(1)
        f = lambda q: f"{d[q].mean().item():+.4f} +- {(d[q].std() / q.sum() ** .5).item():.4f}"  # noqa: E731
        print(f"P{n} played {x.mean():.4f}, minus the player of fit-val.pt: all {f(low >= 0)} | lowest 10+ {f(low >= 10)} | 6-9 {f(low < 10)}", round(time.time() - t), "s", flush=True)


# ------------------------------------------------ training ------------------------------------------------
def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("--init", required=True); ap.add_argument("--actor", required=True)
    ap.add_argument("--team", default="one:64"); ap.add_argument("--val", default=VAL)
    ap.add_argument("--hours", type=float, default=8.0); ap.add_argument("--wall", type=float, default=9.9)
    ap.add_argument("--envs", type=int, default=16384); ap.add_argument("--group", type=int, default=2048); ap.add_argument("--seg", type=int, default=24)
    ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--topk", type=int, default=3); ap.add_argument("--max-moves", type=int, default=90)
    ap.add_argument("--ring", type=int, default=1 << 21); ap.add_argument("--batch", type=int, default=16384); ap.add_argument("--reuse", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--lr-end", type=float, default=0.01); ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--hard", type=float, default=0.3); ap.add_argument("--anchor", type=float, default=0.1, help="weight of the start net's values on the layers without a label")
    ap.add_argument("--val-min", type=float, default=30.0); ap.add_argument("--save-min", type=float, default=3.0); ap.add_argument("--gpu-gb", type=float, default=6.0)
    A = ap.parse_args(sys.argv[2:])
    torch.cuda.set_per_process_memory_fraction(A.gpu_gb / 16)
    torch.set_num_threads(1)
    D = os.path.join(C.M6, A.tag)
    os.makedirs(D, exist_ok=True)
    CK, STOP, BEST = (os.path.join(D, x) for x in ("ckpt.pt", "STOP", "best.pt"))
    open(os.path.join(D, "pid"), "w").write(str(os.getpid()))
    old = torch.load(CK, map_location=dev) if os.path.exists(CK) else None
    torch.manual_seed(old["iters"] if old else 0)
    kind, width = A.team.split(":")
    team = m6_team.Team(A.actor.split(","), kind, int(width))
    pl = team.pl
    ini = torch.load(A.init, map_location=dev)

    def fresh_nets(ck):
        n, e = C.Net(**ini["cfg"]).to(dev), C.Net(**ini["cfg"]).to(dev).eval().requires_grad_(False)
        p, pe = C.Net(**ini["pcfg"]).to(dev), C.Net(**ini["pcfg"]).to(dev).eval().requires_grad_(False)
        n.load_state_dict(ck.get("net", ck["ema"])); e.load_state_dict(ck["ema"])
        p.load_state_dict(ck.get("prox", ck["proxy"])); pe.load_state_dict(ck["proxy"])
        return n, e, p, pe

    net, ema, prox, pema = fresh_nets(old or ini)
    start = C.Net(**ini["cfg"]).to(dev).eval().requires_grad_(False)       # anchor for the layers without a label
    start.load_state_dict(ini["ema"])
    make_opt = lambda: torch.optim.AdamW([*net.parameters(), *prox.parameters()], lr=A.lr, weight_decay=1e-5, fused=True)  # noqa: E731
    opt = make_opt()
    if old:
        opt.load_state_dict(old["opt"])
    s0 = dict(spent=0.0, iters=0, updates=0, samples=0, scale=1.0, best=None, bad=0, rollbacks=0, val_at=0.0)
    s = {k: old[k] for k in s0} if old else s0
    json.dump({**vars(A), "init": os.path.basename(A.init), "actor": A.actor.replace("\\", "/").split("results/m2/m6/")[-1], "val": os.path.basename(A.val)}, open(os.path.join(D, "config.json"), "w"), indent=1)
    T0, spent0 = time.time(), s["spent"]
    V = torch.load(A.val, map_location=dev)

    def emit(r):
        r = {"min": round((spent0 + time.time() - T0) / 60, 1), **r}
        with open(os.path.join(D, "log.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    def save(path, full=True):
        c = {"cfg": ini["cfg"], "pcfg": ini["pcfg"], "ema": ema.state_dict(), "proxy": pema.state_dict(), **s, "spent": spent0 + time.time() - T0}
        if full:
            c |= {"net": net.state_dict(), "prox": prox.state_dict(), "opt": opt.state_dict()}
        torch.save(c, path + ".tmp")
        os.replace(path + ".tmp", path)

    # starts: replay states of training games without the validation games; undecided ones (error_anatomy.py select) are oversampled
    z, sp = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz")), np.load(SPLIT)
    keep = np.ones(len(z["train_rows"]), bool)
    keep[sp["held_games_rows"]] = False
    pack = lambda f, k: [torch.from_numpy(f[p + q][k].astype(np.int16 if q == "rows" else np.uint8)).to(dev) for p, q in ((k_, q_) for k_ in [pre] for q_ in ("rows", "hold", "g0", "win"))]  # noqa: E731
    pre = "train_"
    R = pack(z, keep)
    tz = np.load(os.path.join(C.M2, "error-anatomy", "train-states.npz"))
    key = lambda f, p: np.concatenate([f[p + "rows"].astype(np.int32), f[p + "hold"][:, None].astype(np.int32), f[p + "win"].astype(np.int32)], 1)  # noqa: E731
    bad = {x.tobytes() for x in key(z, "train_")[~keep]}
    ku = np.array([x.tobytes() not in bad for x in key(tz, "")])
    pre = ""
    U_ = pack(tz, ku)
    weight = torch.ones(len(U_[0]), device=dev)
    if len(team.nets) > 1:                                         # states on which the members disagree are the best starts
        x = [U_[0], U_[1].long(), U_[2].long(), U_[3].long()]
        v = [search(pl, *m, *x, 5, "24:5", 512) for m in team.nets[:2]]
        weight = 0.03 + (v[0] - v[1]).abs()
        emit({"mean difference of the members on the undecided starts": round((v[0] - v[1]).abs().mean().item(), 4), "share above .1": round(((v[0] - v[1]).abs() > .1).float().mean().item(), 3)})
    emit({"starts": len(R[0]), "undecided starts": len(U_[0]), "undecided dropped (validation games)": int((~ku).sum())})
    HM = 1 << 16
    H, hn, hp = [torch.zeros(HM, 20, dtype=torch.int16, device=dev), torch.zeros(HM, dtype=u8, device=dev), torch.zeros(HM, dtype=u8, device=dev), torch.zeros(HM, 5, dtype=u8, device=dev)], 0, 0

    def fresh(n):
        """50% undecided replay states, 50% any replay state (own hold and queue, new pieces after it); --hard of all: earlier undecided states of the games."""
        x = []
        i, j, k = torch.randint(len(R[0]), (n,), device=dev), torch.multinomial(weight, n, replacement=True), torch.rand(n, device=dev) < 0.5
        for a, b in zip(R, U_):
            a, b = a[i], b[j]
            x.append(torch.where(k.view(-1, *[1] * (a.ndim - 1)), b, a))
        x[3] = x[3][:, :5].contiguous()
        if hn:
            m = torch.nonzero(torch.rand(n, device=dev) < A.hard).squeeze(1)
            c = torch.randint(hn, (len(m),), device=dev)
            for a, b in zip(x, H):
                a[m] = b[c]
        need = torch.where(torch.rand(n, device=dev) < 0.6, NL, torch.randint(1, NL + 1, (n,), device=dev))
        return [*x, need, torch.zeros(n, dtype=torch.long, device=dev)]

    E = fresh(A.envs)
    ring = [torch.zeros(A.ring, 20, dtype=torch.int16, device=dev), torch.zeros(A.ring, dtype=u8, device=dev), torch.zeros(A.ring, dtype=u8, device=dev),
            torch.zeros(A.ring, 5, dtype=u8, device=dev), torch.zeros(A.ring, dtype=u8, device=dev), torch.zeros(A.ring, device=dev)]
    rp = rn = 0
    st = torch.zeros(10, dtype=torch.float64, device=dev)

    def w_values(f, r, h, g, q):
        n = len(r)
        return f(r, h, g, m6_fast.queue_step(g, q)[2], torch.arange(n, dtype=torch.int32, device=dev), m6_fast.move_feats(r, h, q, 1), None, None)

    def root_values(f, p, r, h, g, q, x6):
        """Best move by the net for the six known pieces: the quantity whose mean over the reveal is m6_fast.deep_values."""
        start_, cnt, o, cr, ch, kd, ln = m6_fast.children(r, h, q[:, 0].contiguous())
        if not len(o):
            return torch.zeros(len(r), NL, device=dev)
        g1, q2 = C.bag_after(g.long(), q[:, 0].long()).to(u8), torch.cat([q[:, 1:], x6[:, None]], 1).contiguous()
        qf, mf = m6_fast.queue_step(g1, q2)[2], m6_fast.move_feats(cr, ch, q2.index_select(0, o), 1)
        kp = m6_fast.prefilter(p(cr, ch, g1, qf, o, mf, kd, ln), start_, cnt, A.topk)[0]
        return C.rowmax(o.index_select(0, kp).long(), f(cr, ch, g1, qf, o, mf, kd, ln, kp), len(r))

    @torch.no_grad()
    def segment(ix):
        nonlocal hn, hp
        r, h, g, q, need, age = (x[ix].contiguous() for x in E)
        n, f, p = len(ix), m6_fast.Frozen(C, ema), m6_fast.Frozen(C, pema)
        ar, S_, tr = torch.arange(n, device=dev), [], []
        for _ in range(A.seg):
            S_.append((r, h, g, q, need))
            nl = need - 1
            Mt = m6_fast.deep_values(f, p, r, h, g, q, A.topk, 1, NL)
            x6 = C.draw(C.tail(g.long(), q.long())).to(u8)
            Ut = root_values(f, p, r, h, g, q, x6)
            sq = torch.cat([q, x6[:, None]], 1).long()
            af = bags(g.long(), sq)
            r2, h2, kd, ok = torch.empty_like(r), torch.empty_like(h), torch.zeros(n, dtype=u8, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
            for i in ar.split(1024):
                b, c, _v = team.pick(r[i], h[i].long(), need[i], sq[i], af[i])
                j = b.clamp(min=0)
                ok[i] = b >= 0
                if c is not None and len(c[0]):
                    r2[i], h2[i], kd[i] = c[0][j], c[1][j].to(u8), torch.where(b >= 0, c[2][j], 0).to(u8)
            r2, h2 = torch.where(ok[:, None], r2, r), torch.where(ok, h2, h)
            g2, q2 = af[:, 0].to(u8), sq[:, 1:].to(u8).contiguous()
            n2 = need - (kd != 0).long()
            won = ok & (n2 <= 0)
            v2 = w_values(f, r2, h2, g2, q2)[ar, (n2 - 1).clamp(min=0)]
            age = age + 1
            end, cut = ~ok | won, age >= A.max_moves
            tr.append((Mt[ar, nl], Ut[ar, nl], ok, won, v2, end | cut))
            m = torch.nonzero((Mt[:, NL - 1] > .05) & (Mt[:, NL - 1] < .95)).squeeze(1)[:HM]
            at = (hp + torch.arange(len(m), device=dev)) % HM
            for a, b in zip(H, (r, h, g, q)):
                a[at] = b[m]
            hp, hn = (hp + len(m)) % HM, min(HM, hn + len(m))
            st[0] += n; st[1] += len(m); st[2] += (Ut[ar, nl] - Mt[ar, nl]).sum(); st[3] += (Ut[ar, nl] - Mt[ar, nl]).square().sum(); st[4] += (~ok).sum()
            r, h, g, q, need = r2, h2, g2, q2, n2
            k = torch.nonzero(end | cut).squeeze(1)
            if len(k):
                r, h, g, q, need, age = (a.index_copy(0, k, b.to(a.dtype)) for a, b in zip((r, h, g, q, need, age), fresh(len(k))))
        for a, b in zip(E, (r, h, g, q, need, age)):
            a[ix] = b
        L, nxt = [None] * A.seg, None
        for t in range(A.seg - 1, -1, -1):
            Mt, Ut, ok, won, v2, stop = tr[t]
            y = v2 if nxt is None else torch.where(stop, v2, nxt)
            y = torch.where(won, 1.0, torch.where(ok, y, 0.0))
            nxt = L[t] = Mt + A.lam * (y - Ut)
        L = torch.cat(L)
        st[5] += (L - torch.cat([x[0] for x in tr])).square().sum()
        return [torch.cat([x[i] for x in S_]) for i in range(5)] + [L.clamp(-.5, 1.5)]

    def validate():
        r = score(V, pl, ema, pema)
        b = s["best"]
        good = b is None or r["J"] < b
        act = "best" if good else ""
        if good:
            s["best"], s["bad"] = r["J"], 0
            save(BEST, False)
        elif r["J"] > 1.02 * b:
            s["bad"] += 1
            if s["bad"] >= 2:
                c = torch.load(BEST, map_location=dev)
                for a, w in ((net, "ema"), (ema, "ema"), (prox, "proxy"), (pema, "proxy")):
                    a.load_state_dict(c[w])
                opt.__init__([*net.parameters(), *prox.parameters()], lr=A.lr, weight_decay=1e-5, fused=True)
                s["bad"], s["scale"], s["rollbacks"] = 0, s["scale"] / 2, s["rollbacks"] + 1
                act = "rollback"
        else:
            s["bad"] = 0
        emit({"val": r, "best_J": s["best"], "act": act, "rollbacks": s["rollbacks"]})

    order, debt, tl, ts, ls, mark = None, 0.0, time.time(), time.time(), torch.zeros(2, device=dev), (s["samples"], s["updates"], time.time())
    emit({"start": "resume" if old else "new", "pid": os.getpid()})
    while True:
        now = spent0 + time.time() - T0
        prog = now / 3600 / A.hours
        if prog >= 1 or time.time() - T0 > A.wall * 3600 or os.path.exists(STOP) or s["rollbacks"] >= 3:
            break
        if now / 60 >= s["val_at"]:
            validate()
            s["val_at"] = now / 60 + A.val_min
            save(CK)
        if order is None or s["iters"] % len(order) == 0:
            order = torch.randperm(A.envs, device=dev).view(-1, A.group)
        *x, L = segment(order[s["iters"] % len(order)])
        s["iters"] += 1
        k = ~C.held_out(x[0]) | (x[0] == 0).all(1)
        i = (rp + torch.arange(int(k.sum()), device=dev)) % A.ring
        for a, b in zip(ring, [*x, L]):
            a[i] = b[k].to(a.dtype)
        rp, rn = (rp + len(i)) % A.ring, min(A.ring, rn + len(i))
        s["samples"] += len(i)
        debt = min(debt + len(i) * A.reuse / A.batch, 60.0)
        if rn >= 400_000:
            lr = A.lr * s["scale"] * min(1.0, (s["updates"] + 1) / 200) * (A.lr_end + (1 - A.lr_end) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0))))
            while debt >= 1:
                i = torch.randint(rn, (A.batch,), device=dev)
                b, h, g, q, nl, y = (a[i] for a in ring)
                h, g, q, nl = h.long(), g.long(), q.long(), nl.long() - 1
                vis = torch.where(torch.rand(A.batch, device=dev) < 0.4, torch.randint(0, 5, (A.batch,), device=dev), 5)
                q = torch.where(torch.arange(5, device=dev) < vis[:, None], q, 7)
                j = A.batch // 2
                b, h, g, q = (torch.cat([u[:j], w]) for u, w in zip((b, h, g, q), C.mirror(b[j:], h[j:], g[j:], q[j:])))
                mf = m6_fast.move_feats(b, h, q, 1)
                with torch.no_grad():
                    t = torch.sigmoid(start(b, h, g, q, mf=mf))
                w = torch.full_like(t, A.anchor)
                hit = torch.arange(NL, device=dev)[None] == nl[:, None]
                t, w = torch.where(hit, y[:, None], t), torch.where(hit, 1.0, w)
                loss = [(w * F.binary_cross_entropy_with_logits(m(b, h, g, q, mf=mf), t, reduction="none")).sum(1).mean() for m in (net, prox)]
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                (loss[0] + loss[1]).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                ls += torch.stack(loss).detach()
                s["updates"] += 1
                debt -= 1
                w = min(A.ema, (s["updates"] + 1) / (s["updates"] + 20))
                with torch.no_grad():
                    torch._foreach_lerp_([*ema.parameters(), *pema.parameters()], [*net.parameters(), *prox.parameters()], 1 - w)
        if time.time() - tl > 180:
            dt, du, v = time.time() - mark[2], max(s["updates"] - mark[1], 1), st.tolist()
            m6_fast.check()
            emit({"samples_M": round(s["samples"] / 1e6, 2), "updates": s["updates"], "samples_s": round((s["samples"] - mark[0]) / dt), "loss": [round(z / du, 4) for z in ls.tolist()],
                  "undecided": round(v[1] / v[0], 3), "luck_mean": round(v[2] / v[0], 5), "luck_sd": round((v[3] / v[0]) ** .5, 4), "label_minus_net_sd": round((v[5] / v[0]) ** .5, 4),
                  "dead": round(v[4] / v[0], 4), "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)})
            st.zero_(); ls.zero_()
            mark, tl = (s["samples"], s["updates"], time.time()), time.time()
        if time.time() - ts > A.save_min * 60:
            save(CK)
            ts = time.time()
    validate()
    save(CK)
    save(os.path.join(D, "final.pt"), False)
    emit({"end": "stop file" if os.path.exists(STOP) else "rollbacks" if s["rollbacks"] >= 3 else "time", "best_J": s["best"]})


if __name__ == "__main__":
    {"train": train, "val": make_val, "wins": make_wins}[sys.argv[1]]()
