"""M6: value learning entirely on the GPU (docs/M6_GPU_FVI_20261222.md). Quantity and rules: m6_common.py.

Self-play: `--envs` persistent games, played in groups for `--seg` moves with the EMA net. In each state one unknown 6th
piece is drawn (unbiased: the max over plays is taken after the reveal), all children are valued once, and that single
evaluation gives both the move and the training target:
    m_t = max over children per layer;   y_t = m_t + lam * c_t * (y_{t+1}[same line] - value of the chosen child)
c_t = 1 for the layers in which the chosen move is a best move (within --tol), else 0 (then y_t is the plain one-step
target). lam = 0 is one-step fitted value iteration; lam > 0 carries what happened later on the greedy line back over
many moves, which fixes the level that one-step backups leave open, and corrects the optimism of the max.
Dead end: y = 0. A state whose board (or its mirror image) has a test shape is played through but never trained on.
Training: a ring of the last `--ring` states, `--reuse` passes, BCE, AdamW, EMA net = actor + target net.

Usage: <venv python> m6_gpu_fvi.py <tag> [--hours 9.8] [--init m5e.pt | --init-ckpt ckpt.pt] [--arch mlp --width 1024 --depth 4] ...
Files in results/m2/m6/<tag>/: ckpt.pt (resume point, every --save-min), net-hXX.pt (snapshots), log.jsonl, pid, config.json.
Stop: create the file STOP in that folder (saves and ends). Resume: run the same command again.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import m6_common as C
from m6_common import EMPTY, NL, dev

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--hours", type=float, default=9.8, help="total training time (also the LR schedule); one process never runs longer than 10 h")
ap.add_argument("--wall", type=float, default=9.95, help="hours this process may run")
ap.add_argument("--init", default=""); ap.add_argument("--init-ckpt", default="")
ap.add_argument("--arch", default="mlp"); ap.add_argument("--width", type=int, default=1024); ap.add_argument("--depth", type=int, default=4)
ap.add_argument("--heads", default="any")
ap.add_argument("--deep", type=float, default=0.5, help="share of the games that choose moves one ply deeper: the --deep-k best moves within "
                "--deep-margin (layer `need`) are valued by a full backup over every reveal; these values replace the net values")
ap.add_argument("--deep-k", type=int, default=4); ap.add_argument("--deep-margin", type=float, default=0.05); ap.add_argument("--deep-topk", type=int, default=3)
ap.add_argument("--beam", type=float, default=0.35, help="share of the games played by a beam search over the visible queue; their target is "
                "the value of that policy (own move, lambda return, no max over the net's other moves)")
ap.add_argument("--beam-net", default="", help="old m5c2 net for the beam (default: the target net itself, needs --mask > 0)")
ap.add_argument("--actor", default="", help="checkpoint of a frozen net for the beam: the trained net then only learns the value of this fixed player")
ap.add_argument("--beam-spec", default="8:4", help="width:depth, or stages 4:3>16:5 (C.pick_spec)"); ap.add_argument("--beam-top", type=int, default=32, help="leaves valued by the target net; the proxy ranks the rest")
ap.add_argument("--need5", type=float, default=0.0, help="share of the games that start aiming at 5 T-spins (the rest: uniform 1..5)")
ap.add_argument("--hard", type=float, default=0.0, help="share of the restarts that continue from an earlier state with an undecided P_5 (new pieces)")
ap.add_argument("--off-layer", type=float, default=1.0, help="weight of the targets of the layers the player did not aim at (these are one-step maxima, "
                "not outcomes of the player); the rest of their target is the net's present value")
ap.add_argument("--fast", type=int, default=1, help="move features by one kernel (m6_fast.py)")
ap.add_argument("--look", type=int, default=1, help="deadline inputs (C.look_feat)")
ap.add_argument("--init-proxy", default="", help="pretrained proxy net (m6_arch_bench.py fit mlp:384:3 --save)")
ap.add_argument("--topk", type=int, default=8, help="the best k children of every layer by a small proxy net get a full evaluation (0 = all)")
ap.add_argument("--sym", type=int, default=0, help="targets average the board and its mirror image")
ap.add_argument("--mask", type=float, default=0.0, help="share of training states whose last 1..5 queue pieces are hidden (leaves of the queue search)")
ap.add_argument("--max-moves", type=int, default=70, help="a game restarts after this many moves or after 5 T-spins")
ap.add_argument("--proxy", default="512:3")
ap.add_argument("--mono", default="prod", help="P_1 >= P_2 >= ...: none | min | prod (m6_common.monotone)")
ap.add_argument("--tfeat", type=int, default=1)
ap.add_argument("--mirror", type=int, default=1, help="half of every batch is replaced by its mirror image")
ap.add_argument("--envs", type=int, default=65536); ap.add_argument("--group", type=int, default=4096); ap.add_argument("--seg", type=int, default=16)
ap.add_argument("--lam", type=float, default=0.9); ap.add_argument("--tol", type=float, default=0.001)
ap.add_argument("--eps-soft", type=float, default=0.15); ap.add_argument("--eps-uni", type=float, default=0.02); ap.add_argument("--tau", type=float, default=0.5)
ap.add_argument("--reset", type=float, default=0.01)
ap.add_argument("--ring", type=int, default=1 << 20); ap.add_argument("--reuse", type=float, default=3.0); ap.add_argument("--batch", type=int, default=8192)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--lr-end", type=float, default=0.03); ap.add_argument("--wd", type=float, default=1e-5)
ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--save-min", type=float, default=3); ap.add_argument("--log-min", type=float, default=3)
ap.add_argument("--eval-min", type=float, default=45); ap.add_argument("--eval-eps", type=int, default=32); ap.add_argument("--snap-min", type=float, default=60)
ap.add_argument("--gpu-gb", type=float, default=6.0); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()

T0 = time.time()
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(A.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
D = os.path.join(C.M6, A.tag)
os.makedirs(D, exist_ok=True)
CK, STOP = os.path.join(D, "ckpt.pt"), os.path.join(D, "STOP")
if os.path.exists(STOP) and A.wall > 9.9:
    os.remove(STOP)
open(os.path.join(D, "pid"), "w").write(str(os.getpid()))
HEADS = A.heads.split(",")
NOUT = sum(C.HEAD_DEFS[h][0] for h in HEADS)


def emit(row):
    row = {"min": round((spent + time.time() - T0) / 60, 1), **row}
    with open(os.path.join(D, "log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


# ------------------------------------------------ nets ------------------------------------------------
resume = torch.load(CK, map_location=dev) if os.path.exists(CK) else None
torch.manual_seed(A.seed + (resume["iters"] if resume else 0))
np.random.seed(A.seed)
net = C.Net(A.arch, A.width, A.depth, HEADS, mono=A.mono, tfeat=A.tfeat, look=A.look).to(dev)
spent, iters, updates, samples = 0.0, 0, 0, 0
eval_at, snap_at = 20.0, A.snap_min                                      # training minutes of the next evaluation / snapshot
if resume:
    net.load_state_dict(resume["net"])
    spent, iters, updates, samples = (resume[k] for k in ("spent", "iters", "updates", "samples"))
    eval_at, snap_at = resume.get("eval_at", 0.0), resume.get("snap_at", 0.0)
elif A.init:
    net.load_m5e(A.init)
elif A.init_ckpt:
    x = C.load_net(A.init_ckpt)
    net.load_state_dict(C.add_look(x.state_dict()) if A.look and not x.look else x.state_dict())
ema = C.Net(A.arch, A.width, A.depth, HEADS, mono=A.mono, tfeat=A.tfeat, look=A.look).to(dev).eval().requires_grad_(False)
ema.load_state_dict(resume["ema"] if resume else net.state_dict())
prox = C.Net("mlp", *map(int, A.proxy.split(":")), HEADS, mono=A.mono, tfeat=A.tfeat, look=A.look).to(dev)
popt = torch.optim.AdamW(prox.parameters(), lr=1e-3, weight_decay=A.wd, fused=True)
if resume and "prox" in resume:
    prox.load_state_dict(resume["prox"]); popt.load_state_dict(resume["popt"])
elif A.init_proxy:
    x = C.load_net(A.init_proxy)
    prox.load_state_dict(C.add_look(x.state_dict()) if A.look and not x.look else x.state_dict())
BEAM = C.OldNet(A.beam_net) if A.beam_net else None
ACTOR = None
if A.actor:
    x = torch.load(A.actor, map_location=dev)
    ACTOR = C.load_net(A.actor), C.Net(**x["pcfg"]).to(dev).eval()
    ACTOR[1].load_state_dict(x["proxy"])
opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=A.wd, fused=True)
if resume:
    opt.load_state_dict(resume["opt"])
json.dump({**vars(A), "init": os.path.basename(A.init), "init_ckpt": "/".join(A.init_ckpt.replace("\\", "/").split("/")[-2:]), "init_proxy": os.path.basename(A.init_proxy), "actor": "/".join(A.actor.replace("\\", "/").split("/")[-2:]), "params": sum(p.numel() for p in net.parameters())},
          open(os.path.join(D, "config.json"), "w"), indent=1)

# ------------------------------------------------ reset boards ------------------------------------------------
base = torch.from_numpy(np.load(os.path.join(C.M2, "m5b-pool-1000000-root.npy"))).to(dev)
base = base[~torch.cat([C.held_out(b) for b in base.split(100_000)])]
starts = C.load_starts()
real = torch.from_numpy(starts["train_rows"].astype(np.int16)).to(dev)


def fresh_boards(n):
    """60% replay boards of the train split, 8% empty, 32% base pool (43% of it with min height >= 8); 15% of all are lifted
    by garbage rows (one hole each), 20% get a few flipped cells."""
    k = torch.rand(n, device=dev)
    b = base[torch.randint(len(base), (n,), device=dev)].clone()
    r = real[torch.randint(len(real), (n,), device=dev)]
    b = torch.where((k < 0.60)[:, None], r, b)
    b[k > 0.92] = 0
    b = b.int()
    lift = torch.where(torch.rand(n, device=dev) < 0.15, torch.randint(1, 13, (n,), device=dev), 0)
    hole = torch.randint(0, 10, (n, 20), device=dev)
    same = torch.rand(n, 20, device=dev) < 0.6                     # clean garbage: runs with the same hole
    for y in range(1, 20):
        hole[:, y] = torch.where(same[:, y], hole[:, y - 1], hole[:, y])
    y = torch.arange(20, device=dev)
    src = y - lift[:, None]
    b = torch.where(src < 0, 1023 & ~(1 << hole), b.gather(1, src.clamp(min=0))).int()
    flip = torch.where(torch.rand(n, device=dev) < 0.2, torch.randint(1, 5, (n,), device=dev), 0)
    top = ((b != 0) * (y + 1)).amax(1)
    for i in range(4):
        fy = (torch.rand(n, device=dev) * (top + 1)).long().clamp(max=19)
        bit = 1 << torch.randint(0, 10, (n,), device=dev)
        b.scatter_(1, fy[:, None], torch.where(flip > i, b.gather(1, fy[:, None]).squeeze(1) ^ bit, b.gather(1, fy[:, None]).squeeze(1))[:, None].int())
    full = b == 1023
    return torch.where(full, b & ~(1 << hole), b).short()


def fresh(n):
    g0 = torch.randint(1, 128, (n,), device=dev)
    hold = torch.where(torch.rand(n, device=dev) < 0.1, EMPTY, torch.randint(0, 8, (n,), device=dev))
    z = torch.zeros(n, dtype=torch.long, device=dev)
    need = torch.where(torch.rand(n, device=dev) < A.need5, NL, torch.randint(1, NL + 1, (n,), device=dev))
    x = [fresh_boards(n), hold, g0, C.draw_queue(g0), need, z, z.clone()]
    if A.hard and HN[0]:
        h = torch.nonzero(torch.rand(n, device=dev) < A.hard).squeeze(1)
        j = torch.randint(HN[0], (len(h),), device=dev)
        for a, b in zip(x, H):
            a[h] = b[j].to(a.dtype)
        x[4][h] = NL
    return x


HMAX, HN = 1 << 16, [0, 0]                                          # undecided states: filled, write position
H = [torch.zeros(HMAX, 20, dtype=torch.int16, device=dev), torch.zeros(HMAX, dtype=torch.uint8, device=dev), torch.zeros(HMAX, dtype=torch.uint8, device=dev),
     torch.zeros(HMAX, 5, dtype=torch.uint8, device=dev)] if A.hard else []


def note_hard(rows, hold, g0, q, y):
    """Keeps states with an undecided P_5 for later restarts."""
    k = torch.nonzero((y[:, NL - 1] > 0.05) & (y[:, NL - 1] < 0.95)).squeeze(1)[:HMAX]
    i = (HN[1] + torch.arange(len(k), device=dev)) % HMAX
    for a, b in zip(H, (rows, hold, g0, q)):
        a[i] = b[k].to(a.dtype)
    HN[0], HN[1] = min(HMAX, HN[0] + len(k)), (HN[1] + len(k)) % HMAX
    S["hard"] += len(k)


# ------------------------------------------------ self-play ------------------------------------------------
E = [x for x in fresh(A.envs)]                                      # rows, hold, g0, q, need, T-spins and moves since the reset
if resume and "env" in resume and len(resume["env"][0]) == A.envs:
    E = [x.to(dev) for x in resume["env"]]
order = torch.randperm(A.envs, device=dev).view(-1, A.group)
R = {"rows": torch.zeros(A.ring, 20, dtype=torch.int16, device=dev), "hold": torch.zeros(A.ring, dtype=torch.uint8, device=dev),
     "g0": torch.zeros(A.ring, dtype=torch.uint8, device=dev), "q": torch.zeros(A.ring, 5, dtype=torch.uint8, device=dev),
     "y": torch.zeros(A.ring, NOUT, device=dev)}
rp, rn = 0, 0
kept = [0, 0]
S = {k: torch.zeros((), device=dev, dtype=torch.float64) for k in ("n", "dead", "won", "reset", "cut", "loss", "mean1", "mean5", "adj", "ploss", "miss", "miss_n", "deep_n", "deep_gain", "beam_n", "beam_loss", "beam_bad", "hard")}


@torch.no_grad()
def deep_values(rows, hold, g0, q, chunk=8192):
    """One exact backup with the target net: mean over every reveal of the max over the moves of q1 (moves filtered by the proxy)."""
    out = []
    for i in range(0, len(rows), chunk):
        r_, h_, g_, q_ = rows[i:i + chunk], hold[i:i + chunk], g0[i:i + chunk], q[i:i + chunk]
        n = len(r_)
        t = C.tail(g_, q_)
        s, p = torch.nonzero((t[:, None] >> C.AR7) & 1, as_tuple=True)
        g1, q2 = C.bag_after(g_, q_[:, 0]), torch.cat([q_[s, 1:], p[:, None]], 1)
        o0, cr, ch, kd, ln = C.children(r_, h_, q_[:, 0])               # the moves of q1 do not depend on the reveal
        k = C.POP[t].long()
        first = torch.cumsum(k, 0) - k
        rep = k[o0]
        src = torch.repeat_interleave(torch.arange(len(o0), device=dev), rep)
        j = torch.arange(len(src), device=dev) - (torch.cumsum(rep, 0) - rep)[src]
        own = first[o0[src]] + j
        cr, ch, kd, ln = cr[src], ch[src], kd[src], ln[src]
        mf = C.move_feats(cr, ch, q2[own], A.look)
        kp = C.prefilter(prox, own, cr, ch, kd, ln, g1[s], q2, len(s), A.deep_topk, HEADS, mf)[0]
        own = own[kp]
        v = C.shift(C.child_values(ema, own, cr[kp], ch[kp], g1[s], q2, False, mf[kp]), kd[kp], ln[kp], HEADS)
        m = C.rowmax(own, v, len(s))
        out.append(torch.zeros(n, m.shape[1], device=dev).index_add_(0, s, m) / k[:, None])
    return torch.cat(out) if out else torch.zeros(0, NOUT, device=dev)


@torch.no_grad()
def segment(ix):
    """Plays the games ix for --seg moves; returns the states and their targets (flattened)."""
    n = len(ix)
    rows, hold, g0, q, need, done, age = (x[ix] for x in E)
    ar = torch.arange(n, device=dev)
    st, ms, cs, vs, ks = [], [], [], [], []
    aims = []
    for t in range(A.seg):
        st.append((rows, hold, g0, q))
        aims.append(need)
        q1 = q[:, 0]
        p = C.draw(C.tail(g0, q))
        q2 = torch.cat([q[:, 1:], p[:, None]], 1)
        g1 = C.bag_after(g0, q1)
        o, cr, ch, kd, ln = C.children(rows, hold, q1)
        rnd = None
        bi = bz = None
        if A.beam:                                                   # the beam's move, as an index into the children
            bi = torch.nonzero(ix >= A.envs * (1 - A.beam)).squeeze(1)
            sq, a_, af = torch.cat([q[bi], p[bi, None]], 1), g0[bi], []
            for k in range(6):
                a_ = C.bag_after(a_, sq[:, k])
                af.append(a_)
            pick = C.pick_spec(ACTOR[0] if ACTOR else BEAM or ema, rows[bi], hold[bi], need[bi], sq, torch.stack(af, 1), A.beam_spec, inner=ACTOR[1] if ACTOR else None if BEAM else prox, top=A.beam_top)[0]
            inb = torch.zeros(n, dtype=torch.bool, device=dev); inb[bi] = True
            bi = bi[pick >= 0]
            bz = torch.nonzero(inb[o]).squeeze(1)[pick[pick >= 0]]   # children() keeps the order of the states
            S["beam_bad"] += (o[bz] != bi).sum()
        mf = C.move_feats(cr, ch, q2[o], A.look) if A.tfeat else None
        if A.topk and (updates > 1500 or A.init_proxy):              # an untrained proxy is trained from step 0, used from step 1500
            kp, rnd = C.prefilter(prox, o, cr, ch, kd, ln, g1, q2, n, A.topk, HEADS, mf)
            if t == 0 and iters % 50 == 0:                           # what the filter loses, on a sample
                f = C.rowmax(o, C.shift(C.child_values(ema, o, cr, ch, g1, q2, A.sym, mf), kd, ln, HEADS), n)
                S["miss_n"] += 1
                S["miss"] += (f - C.rowmax(o[kp], C.shift(C.child_values(ema, o[kp], cr[kp], ch[kp], g1, q2, A.sym, mf[kp] if mf is not None else None), kd[kp], ln[kp], HEADS), n))[:, :NL].mean()
            if bi is not None:                                       # the beam's move always gets a full evaluation
                old = kp
                kp = torch.unique(torch.cat([kp, bz]))
                rnd = torch.where(rnd >= 0, torch.searchsorted(kp, old[rnd.clamp(min=0)]), -1)
                bz = torch.searchsorted(kp, bz)
            kept[0] += len(kp); kept[1] += n
            o, cr, ch, kd, ln, mf = o[kp], cr[kp], ch[kp], kd[kp], ln[kp], mf[kp] if mf is not None else None
        v = C.shift(C.child_values(ema, o, cr, ch, g1, q2, A.sym, mf), kd, ln, HEADS)
        sc = v.gather(1, need[o][:, None] - 1).squeeze(1)
        if A.deep:
            best = torch.zeros(n, device=dev).scatter_reduce_(0, o, sc, "amax")
            z = torch.nonzero((ix < A.envs * A.deep)[o] & (sc >= best[o] - A.deep_margin) & (best[o] < 1)).squeeze(1)
            z = z[torch.argsort(sc[z], descending=True, stable=True)]
            z = z[torch.argsort(o[z], stable=True)]
            cnt = torch.bincount(o[z], minlength=n)
            z = z[torch.arange(len(z), device=dev) - (torch.cumsum(cnt, 0) - cnt)[o[z]] < A.deep_k]
            w = C.shift(deep_values(cr[z], ch[z], g1[o[z]], q2[o[z]]), kd[z], ln[z], HEADS)
            S["deep_n"] += len(z); S["deep_gain"] += (w - v[z])[:, :NL].mean(1).sum()
            v[z] = w
            has = torch.zeros(n, dtype=torch.bool, device=dev); has[o[z]] = True
            isz = torch.zeros(len(o), dtype=torch.bool, device=dev); isz[z] = True
            only = has[o] & ~isz                                       # layer `need`: only the searched moves compete
            nl = need[o] - 1
            v[only, nl[only]] = torch.minimum(v[only, nl[only]], torch.zeros((), device=dev))
            sc = v.gather(1, nl[:, None]).squeeze(1)
        if bi is not None:                                           # layer `need`: only the beam's move counts
            only = torch.zeros(n, dtype=torch.bool, device=dev); only[bi] = True
            only = only[o]; only[bz] = False
            nl = need[o] - 1
            S["beam_loss"] += (C.rowmax(o, sc[:, None], n)[bi, 0] - sc[bz]).sum(); S["beam_n"] += len(bi)
            v[only, nl[only]] = 0.0
            sc = v.gather(1, nl[:, None]).squeeze(1)
        m = C.rowmax(o, v, n)
        lg = torch.logit(sc.clamp(1e-6, 1 - 1e-6))
        u = torch.rand(n, device=dev)
        gum = -torch.log(-torch.log(torch.rand(len(o), device=dev).clamp(1e-12, 1 - 1e-7)))
        uni = u < A.eps_uni
        lg = torch.where((u > 1 - A.eps_soft)[o], lg + A.tau * gum, lg)
        b = C.argbest(o, lg, n)
        if bi is not None:
            b[bi] = bz
        b = torch.where(uni, C.argbest(o, gum, n) if rnd is None else rnd, b)
        dead = b < 0
        bb = b.clamp(min=0)
        vc = v[bb]
        c = ((vc >= m - A.tol) & ~dead[:, None]).float()
        spin = (kd[bb] != 0) & ~dead
        need2 = need - spin.long()
        won = need2 <= 0
        done, age = done + spin.long(), age + 1
        re = dead | (torch.rand(n, device=dev) < A.reset) | (done >= NL) | (age >= A.max_moves)
        c[re] = 0.0
        S["cut"] += (c.gather(1, need[:, None] - 1) == 0).sum()
        ms.append(m); cs.append(c); vs.append(vc); ks.append((kd[bb], ln[bb]))
        need = torch.where(won, 1 + (torch.rand(n, device=dev) * (NL - done).clamp(min=1)).long(), need2)
        rows, hold, g0, q = cr[bb], ch[bb], g1, q2
        S["n"] += n; S["dead"] += dead.sum(); S["won"] += won.sum(); S["reset"] += re.sum()
        k = torch.nonzero(re).squeeze(1)
        if len(k):
            f = fresh(len(k))
            rows, hold, g0, q, need, done, age = (x.index_copy(0, k, y) for x, y in zip((rows, hold, g0, q, need, done, age), f))
    for x, y in zip(E, (rows, hold, g0, q, need, done, age)):
        x[ix] = y
    ys = [None] * A.seg
    y = None
    for t in range(A.seg - 1, -1, -1):
        if y is None:
            y = ms[t]
        else:
            y = (ms[t] + A.lam * cs[t] * (C.shift(y, *ks[t], HEADS) - vs[t])).clamp(0, 1)
        ys[t] = y
    ys = torch.cat(ys)
    globals()["AIMS"] = torch.cat(aims)
    S["adj"] += (ys - torch.cat(ms))[:, :NL].mean().double() * len(ys)
    S["mean1"] += ys[:, 0].sum(); S["mean5"] += ys[:, NL - 1].sum()
    return [torch.cat([s[i] for s in st]) for i in range(4)] + [ys]


def store(rows, hold, g0, q, y):
    global rp, rn
    k = ~C.held_out(rows) | (rows == 0).all(1)                     # the empty board has a test shape but is every game start: train on it
    rows, hold, g0, q, y = rows[k], hold[k], g0[k], q[k], y[k]
    i = (rp + torch.arange(len(rows), device=dev)) % A.ring
    R["rows"][i], R["hold"][i], R["g0"][i], R["q"][i], R["y"][i] = rows, hold.byte(), g0.byte(), q.byte(), y
    rp, rn = (rp + len(rows)) % A.ring, min(A.ring, rn + len(rows))
    return len(rows)


def train_step(lr):
    i = torch.randint(rn, (A.batch,), device=dev)
    x = [R["rows"][i], R["hold"][i].long(), R["g0"][i].long(), R["q"][i].long()]
    if A.mask:
        vis = torch.where(torch.rand(A.batch, device=dev) < A.mask, torch.randint(0, 5, (A.batch,), device=dev), 5)
        x[3] = torch.where(torch.arange(5, device=dev) < vis[:, None], x[3], 7)      # same target: the net learns the mean over hidden pieces
    if A.mirror:
        h = A.batch // 2
        x = [torch.cat([u[:h], w]) for u, w in zip(x, C.mirror(*[u[h:] for u in x]))]
    mf = C.move_feats(x[0], x[1], x[3], A.look) if A.tfeat else None
    ploss = F.binary_cross_entropy_with_logits(prox(*x, mf=mf), R["y"][i])
    popt.zero_grad(set_to_none=True)
    ploss.backward()
    popt.step()
    S["ploss"] += ploss.detach()
    logits = net(*x, mf=mf)
    loss = F.binary_cross_entropy_with_logits(logits, R["y"][i])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for pg in opt.param_groups:
        pg["lr"] = lr
    opt.step()
    d = min(A.ema, (updates + 1) / (updates + 20))
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - d)
    return loss.detach()


# fixed probe: states with a train or test shape, never trained on in this form; the residual is against the exact one-step backup
gp = torch.Generator(device=dev).manual_seed(5)
pi = torch.randint(len(base), (4096,), device=dev, generator=gp)
PB = [base[pi], torch.randint(0, 8, (4096,), device=dev, generator=gp), torch.randint(1, 128, (4096,), device=dev, generator=gp)]
PB.append(C.draw_queue(PB[2], gp))


def start_values():
    """Shown value at the evaluation starts (no play), per group."""
    out = {}
    for g in ("real", "pool_high", "pool_easy"):
        d = {k: torch.from_numpy(starts[f"{g}_{k}"]).to(dev) for k in ("rows", "hold", "bag0", "win", "w")}
        c = d["win"][:, 0]
        o, cr, ch, kd, ln = C.children(d["rows"].short(), d["hold"], c)
        v = C.shift(C.child_values(ema, o, cr, ch, C.bag_after(d["bag0"], c), d["win"][:, 1:6], A.sym), kd, ln, HEADS)
        m = C.rowmax(o, v, len(c))[:, :NL].double()
        out[g] = [round(x, 4) for x in ((m * d["w"][:, None]).sum(0) / d["w"].sum()).tolist()]
    return out


def save(path, full=True):
    d = {"cfg": net.cfg, "ema": ema.state_dict(), "pcfg": prox.cfg, "proxy": prox.state_dict(), "iters": iters, "updates": updates, "samples": samples, "spent": spent + time.time() - T0, "eval_at": eval_at, "snap_at": snap_at}
    if full:
        d |= {"net": net.state_dict(), "opt": opt.state_dict(), "prox": prox.state_dict(), "popt": popt.state_dict(), "env": [x.cpu() for x in E]}
    torch.save(d, path + ".tmp")
    os.replace(path + ".tmp", path)


def evaluate():
    t = time.time()
    r = C.evaluate(lambda *a: C.pick_greedy(ema, *a, sym=A.sym), starts, A.eval_eps, seed=1)
    emit({"eval": "greedy", "sec": round(time.time() - t), **{g: {k: [v[f"P{n}"][k] for n in range(1, 6)] for k in ("pred", "played", "se")} for g, v in r.items()}})


if A.fast:
    import m6_fast
    m6_fast.install(globals())                                          # segment, store, train_step, move features as single kernels
last = {k: time.time() for k in ("log", "save", "snap")}
debt, mark = 0.0, (samples, updates, C.EVALS, time.time())
loss = torch.zeros((), device=dev)
emit({"start": "resume" if resume else "new", "pid": os.getpid(), "probe": start_values()})
while True:
    now = time.time()
    el = spent + now - T0
    prog = el / (A.hours * 3600)
    if prog >= 1 or now - T0 > A.wall * 3600 or os.path.exists(STOP):
        break
    if iters % len(order) == 0:
        order = torch.randperm(A.envs, device=dev).view(-1, A.group)
    sg = segment(order[iters % len(order)])
    if A.off_layer < 1:
        with torch.no_grad():
            now_v = torch.cat([torch.sigmoid(ema(sg[0][i], sg[1][i].long(), sg[2][i].long(), sg[3][i].long())) for i in torch.arange(len(sg[4]), device=dev).split(16384)])
            aim = torch.arange(NL, device=dev)[None] == AIMS.long()[:, None] - 1
            sg[4] = torch.where(aim, sg[4], now_v + A.off_layer * (sg[4] - now_v))
    if A.hard:
        note_hard(*sg)
    k = store(*sg)
    iters += 1
    samples += k
    debt += k * A.reuse / A.batch
    if rn >= min(A.ring, 200_000):
        lr = A.lr * min(1.0, (updates + 1) / 1000) * (A.lr_end + (1 - A.lr_end) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
        for _ in range(int(min(debt, 200))):
            loss = train_step(lr)
            S["loss"] += loss
            updates += 1
            debt -= 1
    if now - last["log"] > A.log_min * 60:
        if A.fast:
            m6_fast.check()
        last["log"] = now
        s = {k: v.item() for k, v in S.items()}
        dt = now - mark[3]
        du = max(updates - mark[1], 1)
        with torch.no_grad():
            pv = torch.sigmoid(ema(*PB))[:, :NL]
            bk = C.backup_full(ema, *PB, HEADS, sym=A.sym)[:, :NL]
        emit({"samples_M": round(samples / 1e6, 1), "updates": updates, "samples_s": round((samples - mark[0]) / dt), "evals_M_s": round((C.EVALS - mark[2]) / dt / 1e6, 2),
              "loss": round(s["loss"] / du, 5), "ploss": round(s["ploss"] / du, 5), "miss": round(s["miss"] / max(s["miss_n"], 1), 5), "dead": round(s["dead"] / s["n"], 4), "won": round(s["won"] / s["n"], 4), "cut": round(s["cut"] / s["n"], 3),
              "deep_n": round(s["deep_n"] / s["n"], 2), "deep_gain": round(s["deep_gain"] / max(s["deep_n"], 1), 5), "beam_loss": round(s["beam_loss"] / max(s["beam_n"], 1), 5), "beam_bad": s["beam_bad"], "hard": round(s["hard"] / s["n"], 3), "y1": round(s["mean1"] / s["n"], 4), "y5": round(s["mean5"] / s["n"], 4), "adj": round(s["adj"] / s["n"], 5),
              "probe_mean": [round(x, 4) for x in pv.mean(0).tolist()], "probe_res": [round(x, 4) for x in (bk - pv).mean(0).tolist()],
              "probe_abs": [round(x, 4) for x in (bk - pv).abs().mean(0).tolist()], "min_height_ge10": round((((R["rows"][:rn:16].int()[:, :, None] >> C.BITS & 1) * C.YS[None, :, None]).amax(1).amin(1) >= 10).float().mean().item(), 3), "kept": round(kept[0] / max(kept[1], 1), 2),
              "mono": {k: round(v, 5) for k, v in C.violations(pv).items()}, "y_mono": {k: round(v, 5) for k, v in C.violations(R["y"][:rn]).items()},
              "starts": start_values(), "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)})
        for v in S.values():
            v.zero_()
        mark = (samples, updates, C.EVALS, time.time())
    ev, sn = el > eval_at * 60, el > snap_at * 60         # training minutes, kept in the checkpoint: a restart does not shift them
    if ev:
        eval_at = el / 60 + A.eval_min
    if sn:
        snap_at = el / 60 + A.snap_min
        save(os.path.join(D, f"net-m{int(el / 60):04d}.pt"), full=False)
    if ev or now - last["save"] > A.save_min * 60:
        save(CK)
        last["save"] = now
    if ev:
        evaluate()
save(CK)
save(os.path.join(D, "final.pt"), full=False)
evaluate()
emit({"end": "stop file" if os.path.exists(STOP) else "time", "updates": updates, "samples_M": round(samples / 1e6, 1)})
