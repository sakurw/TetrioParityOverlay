"""Other T-spin evaluations (docs/TSPIN_EVALS_20261222.md) for the queue-aware state, as a SEPARATE net: P_1..P_5 cannot change.

Every output is a value UNDER ONE FIXED WAY OF PLAYING ("P_5 play"): every move is the choice of the beam search of a frozen M6 net that
aims at five more T-spins from here (at three, then at one, where that value is below 0.02). No output is the optimum of its own quantity.
State W(board, hold, bag g0, q1..q5) as in m6_gpu_fvi.py; same input layout (row net 1024x4, T inputs, deadline inputs).

Outputs (41), in this order; value = decode(raw outputs):
  S 0..9    P(at least n T-spins before the dead end), n = 1..10        S_n = prod_{i<=n} sig(z_i)
  A 10..19  expected attack of the next n T-spins (mini 0, mini double 1, single 2, double 4, triple 6; no B2B / combo),
            n = 1..10                                                   A_n = 6 n sig(z)
  K 20..23  P(the next T-spin exists and is mini / single / double / triple)   K_j = S_1 softmax(z)_j
  F 24..37  P(a T-spin within k turns), k = 1..14 (a turn = one piece drawn; storing it counts)
                                                                        F_14 = S_1 sig(z_14), F_k = F_{k+1} sig(z_k)
  Q 38..39  P(at least 1 / 2 full doubles or triples before the dead end)      Q_1 = S_1 sig(z), Q_2 = Q_1 sig(z)
  D 40      P(the next T drawn is spun on the turn it is drawn)          sig(z)
Shown: spins = sum S (expected T-spins, counted up to 10), attack = A_10 (attack of at most the next 10 T-spins).
Move values: `after_move` turns the value of the state after a move into the value of the move.

Learning: games of the fixed player only, no exploration; TD(lambda) returns, so unbiased apart from the bootstrap at the cuts.
Usage: <venv python> m6_evals.py train <tag> --policy <m6 ckpt.pt> [--hours 4] ...      (stop: file STOP in results/m2/m6/<tag>; same command resumes)
       <venv python> m6_evals.py export <ckpt.pt> <folder>  |  fixture <ckpt.pt> <out.bin> [n]      for the C# runtime
       <venv python> m6_evals.py test <ckpt.pt> <out.json> [--starts 150] [--games 32]   real states of unseen games, by height
"""
import argparse
import json
import math
import os
import sys
import time

# While this file exists another side job has the GPU: the trainer saves, exits (its supervisor restarts it) and waits here.
PAUSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "m2", "m6", "PAUSE-side")
while sys.argv[1:2] == ["train"] and os.path.exists(PAUSE) and not os.path.exists(os.path.join(os.path.dirname(PAUSE), sys.argv[2], "STOP")):
    time.sleep(10)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import m6_common as C
import m6_fast
from m6_common import EMPTY, dev

NS, NA, NK, NF, NQ = 10, 10, 4, 14, 2
S_, A_, K_, F_, Q_, D_ = 0, 10, 20, 24, 38, 40
NOUT = 41
NAMES = [f"S{n}" for n in range(1, 11)] + [f"A{n}" for n in range(1, 11)] + ["K_mini", "K_single", "K_double", "K_triple"] \
    + [f"F{k}" for k in range(1, 15)] + ["Q1", "Q2", "D1"]
ASCALE = 6.0 * torch.arange(1, 11, device=dev)


def decode_log(z):
    """Raw outputs -> (log p, log(1 - p)) of the 41 values, attack divided by 6 n."""
    ls = F.logsigmoid
    s = torch.cumsum(ls(z[:, :10]), 1)
    a = ls(z[:, 10:20])
    k = s[:, :1] + F.log_softmax(z[:, 20:24], 1)
    f = s[:, :1] + torch.cumsum(ls(z[:, 24:38]).flip(1), 1).flip(1)
    q = s[:, :1] + torch.cumsum(ls(z[:, 38:40]), 1)
    lp = torch.cat([s, a, k, f, q, ls(z[:, 40:41])], 1).clamp(max=-1e-7)
    return lp, torch.log(-torch.expm1(lp))


def after_move(v, kind, lines, drawn_t):
    """Values [N, 41] (attack divided by 6 n) of the states after a move -> values of the moves."""
    spin, big = (kind != 0)[:, None], (kind >= 3)[:, None]
    one, zero = torch.ones(len(v), 1, device=dev), torch.zeros(len(v), 1, device=dev)
    att = torch.where(kind == 1, (lines == 2).float(), torch.tensor([0., 0., 2., 4., 6.], device=dev)[kind.long()])[:, None]
    a = v[:, A_:A_ + NA] * ASCALE
    out = [torch.where(spin, torch.cat([one, v[:, :NS - 1]], 1), v[:, :NS]),
           torch.where(spin, att + torch.cat([zero, a[:, :-1]], 1), a) / ASCALE,
           torch.where(spin, F.one_hot(kind.long(), 5)[:, 1:].float(), v[:, K_:K_ + NK]),
           torch.where(spin, 1.0, torch.cat([zero, v[:, F_:F_ + NF - 1]], 1)),
           torch.where(big, torch.cat([one, v[:, Q_:Q_ + 1]], 1), v[:, Q_:Q_ + NQ]),
           torch.where(drawn_t[:, None], spin.float(), v[:, D_:])]
    return torch.cat(out, 1)


class EvalNet(C.Net):
    def __init__(self, cfg):
        super().__init__(**{**cfg, "mono": "none"})
        self.out = nn.Linear(cfg["width"], NOUT)

    def warm(self, sd):
        """Trunk and S_1..S_5 of a P_n net (product outputs); the rest starts at rough constants."""
        own = self.state_dict()
        with torch.no_grad():
            for k, v in sd.items():
                if not k.startswith("out."):
                    own[k].copy_(v)
            self.out.weight.zero_()
            self.out.bias.fill_(1.0)
            self.out.weight[:5], self.out.bias[:5] = sd["out.weight"][:5], sd["out.bias"][:5]
            self.out.weight[5:10], self.out.bias[5:10] = sd["out.weight"][4], sd["out.bias"][4]
            self.out.bias[10:20] = -1.0
            self.out.bias[20:24] = torch.tensor([0., -1.5, 0., -4.], device=dev)

    @torch.no_grad()
    def values(self, rows, hold, g0, q):
        out = []
        for i in range(0, len(rows), 32768):
            p = slice(i, i + 32768)
            out.append(decode_log(self(rows[p], hold[p], g0[p], q[p]))[0].exp())
        return torch.cat(out)


# ------------------------------------------------ the player ------------------------------------------------
HOPELESS = 0.02


class Player:
    """Beam search of a frozen M6 net over the six visible pieces, aiming at P_5 (five more T-spins from here);
    where the value of its best move is below HOPELESS it aims at P_3, and where that is hopeless too at P_1."""

    def __init__(self, path, spec="4:3>16:5", top=32, block=1024, lo=-1.0, hi=0.99):
        ck = torch.load(path, map_location=dev)
        self.net = C.load_net(path)
        self.prox = C.Net(**ck["pcfg"]).to(dev).eval()
        self.prox.load_state_dict(ck["proxy"])
        self.spec, self.gate = spec, dict(lo=lo, hi=hi)          # gate: see m6_common.pick_spec
        self.top, self.block = top, block
        self.fast = {id(n): m6_fast.Frozen(C, n) for n in (self.net, self.prox)}
        slow = C.child_values

        def child_values(net, owner, rows, hold, g1, q, sym=False, mf=None):
            f = self.fast.get(id(net))
            if f is None or sym or not len(owner):
                return slow(net, owner, rows, hold, g1, q, sym, mf)
            C.EVALS += len(owner)
            u8 = torch.uint8
            o, h, q8 = owner.to(torch.int32), hold.to(u8), q.to(u8).contiguous()
            if mf is None:
                mf = C.move_feats(rows, h, q8.index_select(0, o), net.look)
            return f(rows.contiguous(), h, g1.to(u8), m6_fast.queue_step(g1.to(u8), q8)[2], o, mf, None, None)

        def children(rows, hold, cur):
            _, _, o, r, h, k, ln = m6_fast.children(rows.contiguous(), hold.to(torch.uint8), cur.to(torch.uint8))
            return o.long(), r, h.long(), k, ln

        C.move_feats, C.children, C.child_values = m6_fast.move_feats, children, child_values

    @torch.no_grad()
    def move(self, rows, hold, g0, sq):
        """g0 = set the first piece was drawn from, sq [N, 6]. Returns ok, rows, hold, kind, lines of the chosen move."""
        res = []
        for i in range(0, len(rows), self.block):
            r, h, g, s = rows[i:i + self.block], hold[i:i + self.block], g0[i:i + self.block], sq[i:i + self.block]
            a, af = g, []
            for k in range(6):
                a = C.bag_after(a, s[:, k])
                af.append(a)
            af = torch.stack(af, 1)
            b, c, x = C.pick_spec(self.net, r, h, torch.full((len(r),), 5, device=dev), s, af, self.spec, inner=self.prox, top=self.top, **self.gate)
            ok, j = b >= 0, b.clamp(min=0)
            if c is None or len(c[0]) == 0:
                res.append((ok, r, h, torch.zeros(len(r), dtype=torch.uint8, device=dev), torch.zeros(len(r), dtype=torch.long, device=dev)))
                continue
            kd, cr, ch = torch.where(ok, c[2][j], 0), c[0][j], c[1][j]
            for n in (3, 1):                                       # P_5 is hopeless: aim at P_3, then at P_1
                k = torch.nonzero(ok & (x < HOPELESS)).squeeze(1)
                if len(k) == 0:
                    break
                b, c, y = C.pick_spec(self.net, r[k], h[k], torch.full((len(k),), n, device=dev), s[k], af[k], self.spec, inner=self.prox, top=self.top, **self.gate)
                j = b.clamp(min=0)
                kd[k], cr[k], ch[k], x[k] = c[2][j], c[0][j], c[1][j], y
            # cleared lines from the cell count: before + 4 = after + 10 lines (only T-spins clear)
            n = lambda x: C.POP10[x.long()].sum(1)  # noqa: E731
            res.append((ok, cr, ch, kd, torch.where(kd != 0, (n(r) + 4 - n(cr)) // 10, 0)))
        return [torch.cat([x[i] for x in res]) for i in range(5)]


C.POP10 = ((torch.arange(1024, device=dev)[:, None] >> torch.arange(10, device=dev)) & 1).sum(1)


# ------------------------------------------------ training ------------------------------------------------
def lowest_column(rows):
    """Height of the lowest column [N]."""
    return torch.cat([((b.int()[:, :, None] >> C.BITS & 1) * C.YS[None, :, None]).amax(1).amin(1) for b in rows.split(20000)])


def real_states(split):
    z = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz"))
    return {k: torch.from_numpy(z[f"{split}_{k}"].astype(np.int16 if k == "rows" else np.int64)).to(dev) for k in ("rows", "hold", "g0", "win")}


def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--spec", default="4:3>16:5"); ap.add_argument("--hours", type=float, default=4.0); ap.add_argument("--wall", type=float, default=9.9)
    ap.add_argument("--envs", type=int, default=16384); ap.add_argument("--group", type=int, default=2048); ap.add_argument("--seg", type=int, default=24)
    ap.add_argument("--lam", type=float, default=0.97); ap.add_argument("--max-moves", type=int, default=100)
    ap.add_argument("--ring", type=int, default=1 << 20); ap.add_argument("--batch", type=int, default=4096); ap.add_argument("--reuse", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--save-min", type=float, default=3.0); ap.add_argument("--gpu-gb", type=float, default=2.3)
    A = ap.parse_args(sys.argv[2:])
    torch.cuda.set_per_process_memory_fraction(A.gpu_gb / 16)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    D = os.path.join(C.M6, A.tag)
    os.makedirs(D, exist_ok=True)
    CK, STOP = os.path.join(D, "ckpt.pt"), os.path.join(D, "STOP")
    open(os.path.join(D, "pid"), "w").write(str(os.getpid()))
    old = torch.load(CK, map_location=dev) if os.path.exists(CK) else None
    torch.manual_seed(old["iters"] if old else 0)
    player = Player(A.policy, A.spec)
    cfg = torch.load(A.policy, map_location=dev)["cfg"]
    net, ema = EvalNet(cfg).to(dev), EvalNet(cfg).to(dev).eval().requires_grad_(False)
    if old:
        net.load_state_dict(old["net"]); ema.load_state_dict(old["ema"])
    else:
        net.warm(player.net.state_dict()); ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=1e-5, fused=True)
    if old:
        opt.load_state_dict(old["opt"])
    spent, iters, updates, samples = (old[k] for k in ("spent", "iters", "updates", "samples")) if old else (0.0, 0, 0, 0)
    json.dump({**vars(A), "policy": "/".join(A.policy.replace("\\", "/").split("/")[-2:]), "outputs": NAMES}, open(os.path.join(D, "config.json"), "w"), indent=1)
    T0 = time.time()

    def emit(r):
        r = {"min": round((spent + time.time() - T0) / 60, 1), **r}
        with open(os.path.join(D, "log.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    def save():
        torch.save({"kind": "evals41", "cfg": cfg, "outputs": NAMES, "ema": ema.state_dict(), "net": net.state_dict(), "opt": opt.state_dict(), "policy": os.path.basename(A.policy),
                    "spec": A.spec, "iters": iters, "updates": updates, "samples": samples, "spent": spent + time.time() - T0}, CK + ".tmp")
        os.replace(CK + ".tmp", CK)

    R = real_states("train")
    height = lowest_column(R["rows"])
    hi = torch.nonzero(height >= 6).squeeze(1)

    def fresh(n):
        """Replay states of the train games with their own hold and queue; 40% are drawn from min height >= 6; 15% of all lifted by garbage."""
        i = torch.where(torch.rand(n, device=dev) < 0.4, hi[torch.randint(len(hi), (n,), device=dev)], torch.randint(len(height), (n,), device=dev))
        b = R["rows"][i].int()
        lift = torch.where(torch.rand(n, device=dev) < 0.15, torch.randint(1, 9, (n,), device=dev), 0)
        hole = torch.randint(0, 10, (n, 1), device=dev).expand(-1, 20)
        src = torch.arange(20, device=dev) - lift[:, None]
        b = torch.where(src < 0, 1023 & ~(1 << hole), b.gather(1, src.clamp(min=0)))
        return [b.short(), R["hold"][i], R["g0"][i], R["win"][i, :5], torch.randint(0, A.max_moves // 2, (n,), device=dev)]

    E = fresh(A.envs)
    ring = [torch.zeros(A.ring, 20, dtype=torch.int16, device=dev), torch.zeros(A.ring, dtype=torch.uint8, device=dev), torch.zeros(A.ring, dtype=torch.uint8, device=dev),
            torch.zeros(A.ring, 5, dtype=torch.uint8, device=dev), torch.zeros(A.ring, NOUT, dtype=torch.float16, device=dev)]
    rp = rn = 0
    stat = torch.zeros(4, dtype=torch.float64, device=dev)

    @torch.no_grad()
    def segment(ix):
        rows, hold, g0, q, age = (x[ix] for x in E)
        n, st, tr = len(ix), [], []
        for _ in range(A.seg):
            st.append((rows, hold, g0, q))
            p = C.draw(C.tail(g0, q))
            sq = torch.cat([q, p[:, None]], 1)
            ok, r2, h2, kd, ln = player.move(rows, hold, g0, sq)
            g2, q2, dt = C.bag_after(g0, q[:, 0]), sq[:, 1:], q[:, 0] == 5
            v = ema.values(r2, h2, g2, q2)                             # value of the state after the move
            age = age + 1
            cut = age >= A.max_moves                                   # the game is left here: bootstrap from the net
            tr.append((ok, kd, ln, dt, v, cut))
            stat[0] += n; stat[1] += (~ok).sum(); stat[2] += (kd != 0).sum(); stat[3] += (kd >= 3).sum()
            rows, hold, g0, q = r2, h2, g2, q2
            k = torch.nonzero(~ok | cut).squeeze(1)
            if len(k):
                f = fresh(len(k))
                f[4] = torch.zeros_like(f[4])
                rows, hold, g0, q, age = (x.index_copy(0, k, y) for x, y in zip((rows, hold, g0, q, age), f))
        for x, y in zip(E, (rows, hold, g0, q, age)):
            x[ix] = y
        ys, y = [None] * A.seg, None
        for t in range(A.seg - 1, -1, -1):
            ok, kd, ln, dt, v, cut = tr[t]
            nxt = v if y is None else torch.where(cut[:, None], v, v + A.lam * (y - v))
            y = after_move(nxt, kd, ln, dt) * ok[:, None]
            ys[t] = y
        return [torch.cat([s[i] for s in st]) for i in range(4)] + [torch.cat(ys)]

    order, debt, t_log, t_save, loss_sum, mark = None, 0.0, time.time(), time.time(), torch.zeros(NOUT, device=dev), (samples, updates, time.time())
    emit({"start": "resume" if old else "new", "pid": os.getpid()})
    while True:
        if os.path.exists(PAUSE):
            save()
            emit({"pause": 1})
            sys.exit(3)
        prog = (spent + time.time() - T0) / 3600 / A.hours
        if prog >= 1 or time.time() - T0 > A.wall * 3600 or os.path.exists(STOP):
            break
        if iters % (A.envs // A.group) == 0 or order is None:
            order = torch.randperm(A.envs, device=dev).view(-1, A.group)
        *x, y = segment(order[iters % len(order)])
        iters += 1
        k = ~C.held_out(x[0]) | (x[0] == 0).all(1)
        x, y = [a[k] for a in x], y[k]
        i = (rp + torch.arange(len(y), device=dev)) % A.ring
        for a, b in zip(ring, [*x, y]):
            a[i] = b.to(a.dtype)
        rp, rn = (rp + len(y)) % A.ring, min(A.ring, rn + len(y))
        samples += len(y)
        debt += len(y) * A.reuse / A.batch
        if rn >= 150_000:
            lr = A.lr * min(1.0, (updates + 1) / 300) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0))))
            for _ in range(int(min(debt, 100))):
                i = torch.randint(rn, (A.batch,), device=dev)
                b, h, g, q = ring[0][i], ring[1][i].long(), ring[2][i].long(), ring[3][i].long()
                j = A.batch // 2
                b, h, g, q = (torch.cat([u[:j], w]) for u, w in zip((b, h, g, q), C.mirror(b[j:], h[j:], g[j:], q[j:])))
                lp, lq = decode_log(net(b, h, g, q))
                t = ring[4][i].float()
                ls = -(t * lp + (1 - t) * lq).mean(0)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                ls.sum().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                loss_sum += ls.detach()
                updates += 1
                debt -= 1
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - min(A.ema, (updates + 1) / (updates + 20)))
            debt = min(debt, 100.0)
        if time.time() - t_log > 180:
            dt, du = time.time() - mark[2], max(updates - mark[1], 1)
            s = stat.tolist()
            m6_fast.check()
            emit({"samples_M": round(samples / 1e6, 2), "updates": updates, "samples_s": round((samples - mark[0]) / dt), "loss": round(loss_sum.sum().item() / du, 4), "dead": round(s[1] / s[0], 4),
                  "spin": round(s[2] / s[0], 4), "tsd": round(s[3] / s[0], 4), "ring_mean": {k: round(v, 3) for k, v in zip(NAMES, ring[4][:rn:7].float().mean(0).tolist()) if k in ("S1", "S5", "S10", "A10", "F7", "Q1", "D1")},
                  "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)})
            stat.zero_(); loss_sum.zero_()
            mark, t_log = (samples, updates, time.time()), time.time()
        if time.time() - t_save > A.save_min * 60:
            save()
            t_save = time.time()
    save()
    if not os.path.exists(STOP):                                   # the planned time is over: small file without optimizer state
        c = torch.load(CK, map_location="cpu")
        torch.save({k: v for k, v in c.items() if k not in ("net", "opt")}, os.path.join(D, "final.pt"))
    emit({"end": "stop file" if os.path.exists(STOP) else "time", "updates": updates})


# ------------------------------------------------ check by play ------------------------------------------------
@torch.no_grad()
def test():
    a = sys.argv[2:]
    opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 2.3) / 16)
    torch.set_num_threads(1)
    ck = torch.load(a[0], map_location=dev)
    net = EvalNet(ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["ema"])
    player = Player(opt("--policy", ""), opt("--spec", ck["spec"]), lo=opt("--lo", -1.0), hi=opt("--hi", 0.99))
    R = real_states("test")
    h = lowest_column(R["rows"])
    band = torch.bucketize(h, torch.tensor([3, 6, 10], device=dev), right=True)          # lowest column 0-2, 3-5, 6-9, 10+
    gen = torch.Generator(device=dev).manual_seed(11)
    M, G = opt("--starts", 150), opt("--games", 32)
    pick = []
    for b in range(4):
        i = torch.nonzero(band == b).squeeze(1)
        pick.append(i[torch.randperm(len(i), device=dev, generator=gen)[:M]])
    share = [(band == b).float().mean().item() for b in range(4)]
    s = torch.cat(pick)
    bd = band[s]
    rows, hold, g0, win = R["rows"][s], R["hold"][s], R["g0"][s], R["win"][s]
    ok, r2, h2, kd, ln = player.move(rows, hold, g0, win)
    pred = after_move(net.values(r2, h2, C.bag_after(g0, win[:, 0]), win[:, 1:]), kd, ln, win[:, 0] == 5) * ok[:, None]
    ep = torch.arange(len(s), device=dev).repeat_interleave(G)
    N = len(ep)
    seq, _ = C.make_sequences(g0[ep], win[ep], 310, 12345)
    out = torch.zeros(N, NOUT, device=dev)
    rows, hold, g = rows[ep], hold[ep], g0[ep].clone()
    spins, att, big = (torch.zeros(N, device=dev) for _ in range(3))
    seen_t = torch.zeros(N, dtype=torch.bool, device=dev)
    act = torch.arange(N, device=dev)
    att_of = torch.tensor([0., 0., 2., 4., 6.], device=dev)
    for t in range(300):
        if len(act) == 0:
            break
        sq = seq[act][:, t:t + 6].long()
        ok, r2, h2, kd, ln = player.move(rows[act], hold[act], g[act], sq)
        g[act] = C.bag_after(g[act], sq[:, 0])
        rows[act], hold[act] = r2, h2
        sp = (kd != 0) & ok
        first = sp & (spins[act] == 0)
        i = act[first]
        out[i, K_ + kd[first].long() - 1] = 1
        if t < 14:
            out[i, F_ + t:F_ + NF] = 1
        d = (sq[:, 0] == 5) & ~seen_t[act]
        out[act[d], D_] = sp[d].float()
        seen_t[act] |= sq[:, 0] == 5
        n = spins[act].long()
        w = sp & (n < 10)
        out[act[w], n[w]] = 1
        at = torch.where(kd == 1, (ln == 2).float(), att_of[kd.long()]) * w
        for m in range(10):
            out[act, A_ + m] += at * (n <= m)
        spins[act] += sp
        z = sp & (kd >= 3) & (big[act] < 2)
        out[act[z], Q_ + big[act[z]].long()] = 1
        big[act] += sp & (kd >= 3)
        done = ~ok | ((spins[act] >= 10) & (big[act] >= 2) & seen_t[act] & (t >= 13))
        act = act[~done]
    cap = len(act) / N
    play = out.view(len(s), G, NOUT)
    pred = pred.clone()
    pred[:, A_:A_ + NA] *= ASCALE
    if opt("--dump", ""):                                          # per state: inputs, move values at the root, mean of the games
        np.savez(opt("--dump", ""), rows=R["rows"][s].cpu().numpy().astype(np.uint16), hold=R["hold"][s].cpu().numpy(), g0=g0.cpu().numpy(), pieces=win.cpu().numpy(), band=bd.cpu().numpy(),
                 band_share=np.array(share), pred=pred.cpu().numpy(), played=play.mean(1).cpu().numpy(), names=np.array(NAMES), games=G)
    cols = {"T-spin within 7": F_ + 6, "T-spin within 14": F_ + 13, "Q1 (1+ TSD/TST)": Q_, "Q2 (2+ TSD/TST)": Q_ + 1, "D1 (next T spun)": D_,
            "K mini": K_, "K single": K_ + 1, "K double": K_ + 2, "K triple": K_ + 3, "S1": 0, "S5": 4, "S10": 9, "attack next 10 T-spins": A_ + 9}
    res = {"checkpoint_updates": ck["updates"], "policy": ck["policy"], "spec": opt("--spec", ck["spec"]), "starts_per_band": M, "games": G, "share_at_300_moves": round(cap, 4),
           "band_share": [round(x, 4) for x in share], "bands": ["lowest column 0-2", "3-5", "6-9", "10+"], "values": {}}

    def row(p, y):                                                   # p [starts], y [starts, games]
        m = y.mean(1)
        e = p - m
        noise = (y.var(1) / G)
        c = lambda i: {"pred": round(p[i].mean().item(), 4), "played": round(m[i].mean().item(), 4), "diff": round(e[i].mean().item(), 4),  # noqa: E731
                       "ci95": round(1.96 * (e[i].std() / len(e[i]) ** 0.5).item(), 4), "mae": round(e[i].abs().mean().item(), 4),
                       "rmse_without_game_noise": round(max(e[i].square().mean().item() - noise[i].mean().item(), 0) ** 0.5, 4)}
        r = {b: c(bd == k) for k, b in enumerate(res["bands"])}
        d = [r[b]["diff"] for b in res["bands"]]
        r["real mix"] = {"pred": round(sum(w * r[b]["pred"] for w, b in zip(share, res["bands"])), 4), "played": round(sum(w * r[b]["played"] for w, b in zip(share, res["bands"])), 4),
                         "diff": round(sum(w * x for w, x in zip(share, d)), 4)}
        r["corr"] = round(torch.corrcoef(torch.stack([p, m]))[0, 1].item(), 3)
        return r

    for nm, c in cols.items():
        res["values"][nm] = row(pred[:, c], play[:, :, c])
    res["values"]["expected T-spins, counted up to 10"] = row(pred[:, :10].sum(1), play[:, :, :10].sum(2))
    json.dump(res, open(a[1], "w"), indent=1)
    for nm, r in res["values"].items():
        print(f"{nm:36s}", " | ".join(f"{r[b]['pred']:.3f}/{r[b]['played']:.3f}" for b in res["bands"]), "| mix", r["real mix"]["pred"], r["real mix"]["played"], "corr", r["corr"])
    print("cap share", cap)


# ------------------------------------------------ for the C# runtime ------------------------------------------------
def export():
    """Same folder format as export_queue_net.py (model.json + one raw float32 file per tensor); outputRule "evals41"."""
    import hashlib
    import export_queue_net as X
    src, out = sys.argv[2:4]
    ck = torch.load(src, map_location="cpu")
    cfg, tensors = X.convert({"cfg": {**ck["cfg"], "heads": ["any"], "mono": "none"}, "ema": ck["ema"]})
    os.makedirs(out, exist_ok=True)
    entries = []
    for name, v in tensors.items():
        data = v.detach().float().contiguous().numpy().astype("<f4").tobytes()
        with open(os.path.join(out, name + ".f32"), "wb") as f:
            f.write(data)
        entries.append({"name": name, "file": name + ".f32", "shape": list(v.shape), "sha256": hashlib.sha256(data).hexdigest()})
    with open(src, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    json.dump({"formatVersion": 1, "modelId": os.path.basename(os.path.abspath(out)), "rulesId": X.RULES["tetrio"], "encoding": cfg["encoding"], "arch": cfg["arch"],
               "width": cfg["width"], "depth": cfg["depth"], "heads": [{"name": "evals41", "layers": NOUT}], "outputRule": "evals41", "outputs": NAMES,
               "playedBy": f"beam {ck['spec']} of {ck['policy']}, always aiming at P_5", "source": os.path.basename(src), "sourceSha256": h, "tensors": entries},
              open(os.path.join(out, "model.json"), "w"), indent=1)
    print(cfg["encoding"], len(entries), "tensors")


@torch.no_grad()
def fixture():
    """fixture <ckpt> <out.bin> [n]: records rows u16[20], hold u8, g0 u8, queue u8[5], raw f32[41], decoded f32[41]; fp32, no autocast.
    Decoded attack = expected attack (not divided)."""
    src, out = sys.argv[2:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    ck = torch.load(src, map_location=dev)
    net = EvalNet(ck["cfg"]).to(dev).eval()
    net.load_state_dict(ck["ema"])
    R = real_states("test")
    torch.manual_seed(4)
    i = torch.randperm(len(R["rows"]), device=dev)[:n]
    b, h, g, q = R["rows"][i], R["hold"][i].clone(), R["g0"][i], R["win"][i, :5].clone()
    lock = torch.rand(n, device=dev) < 0.15
    h = torch.where(lock & (h < 7), h + 8, h)
    hide = torch.where(torch.rand(n, device=dev) < 0.15, torch.randint(1, 5, (n,), device=dev), 5)
    q = torch.where(torch.arange(5, device=dev) < hide[:, None], q, 7)
    mf = C.move_feats(b, h, q, net.look)
    x = C.board_feat(b, h, g).float()
    r = b.long()
    y = torch.arange(20, device=dev)
    low = (x[:, :10] * 20).round().amin(1).long()
    a = F.embedding_bag(r + y * 1024, net.abs.weight, mode="sum")
    yy = low[:, None] - 1 + torch.arange(10, device=dev)
    rr = torch.where(yy < 0, 1023, torch.where(yy > 19, 0, r.gather(1, yy.clamp(0, 19))))
    # exact fp32 values of the inputs that are rounded in bfloat16: heights / 20, differences / 10, holes / 20, bag count / 7
    hh = (x[:, :10] * 20).round()
    x[:, :10], x[:, 10:19], x[:, 19:29] = hh / 20, (hh[:, 1:] - hh[:, :-1]) / 10, (x[:, 19:29] * 20).round() / 20
    cnt = lambda s: C.POP[s].float() / 7  # noqa: E731
    x[:, C.NB - 1] = cnt(g)
    qf = C.queue_feat(g, q).float()
    qf[:, -1] = cnt(C.tail(g, q))
    m = mf.float()
    m[:, 48:51] = (m[:, 48:51] * 6).exp2().round().log2() / 6
    x = torch.cat([x, a, F.embedding_bag(rr + torch.arange(10, device=dev) * 1024, net.rel.weight, mode="sum"), m], 1)
    x = net.inb(x) + net.inq(qf)
    for l, k in zip(net.mid, net.norm):
        x = x + l(F.relu(k(x)))
    z = net.out(F.relu(net.norm[-1](x)))
    v = decode_log(z)[0].exp()
    auto = net.values(b, h, g, q)
    v[:, A_:A_ + NA] *= ASCALE
    auto[:, A_:A_ + NA] *= ASCALE
    print("fp32 against the bfloat16 forward: max difference of a probability", (v - auto)[:, [k for k in range(NOUT) if not 10 <= k < 20]].abs().max().item())
    rec = np.zeros(n, np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("g0", "u1"), ("queue", "u1", 5), ("raw", "<f4", NOUT), ("decoded", "<f4", NOUT)]))
    for k, t in (("rows", b), ("hold", h), ("g0", g), ("queue", q), ("raw", z), ("decoded", v)):
        rec[k] = t.cpu().numpy()
    rec.tofile(out)
    print(n, "records of", rec.itemsize, "bytes")


if __name__ == "__main__":
    {"train": train, "test": test, "export": export, "fixture": fixture}[sys.argv[1]]()
