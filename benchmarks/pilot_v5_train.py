"""Queue-aware value learning in the small exact world of `EdgeVerify pilot-v5` (docs/PILOT_V5_20261222.md).

Net W(board, hold, q1..q5, b) = P_1..P_5 of a player who always sees the current piece + 5 next pieces, stored at the
pre-reveal state: q1 is played next, b is the bag remainder after q5 (NextInfo.cs conventions).
Bellman: W(x, hold, q1..q5, b) = mean over p in b of max over plays of q1 of W(child, hold', q2..q5 + p, b - p);
a spin child reads P_{n-1}. Exact values are used only for evaluation (and by the supervised reference --target exact).

Targets
  samp   one sampled reveal p, max over plays by the frozen copy
  all    mean over every reveal p (|b| times the net evaluations)
  dbl    samp, but the play is chosen by the newest copy and valued by the copy before it (double Q)
  nstep  play M greedy steps (frozen copy, one random output n per state), then the max of the frozen copy
  mc     play greedily until n spins or a dead end; every visited state gets the 0/1 result of its game (value of the
         greedy player of the start net, no bootstrap)
  exact  supervised on exact labels (reference)

Usage: <venv python> pilot_v5_train.py <world dir> <out.jsonl> --tag T --target samp --steps N [--width 1024] [--depth 4]
  [--sync 500] [--batch 4096] [--nstep 8] [--walk 0.5] [--lr 1e-3] [--init model.pt] [--holdout 0] [--seed 0]
"""
import argparse
import copy
import json
import math
import os
import sys
import time

STOP = os.path.join(sys.argv[1] if len(sys.argv) > 1 else ".", "STOP")
if os.path.exists(STOP):                                      # create <world dir>/STOP to end runs at the next copy step
    sys.exit(0)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("world"); ap.add_argument("out")
ap.add_argument("--tag", required=True); ap.add_argument("--target", default="samp")
ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--width", type=int, default=1024)
ap.add_argument("--depth", type=int, default=4); ap.add_argument("--sync", type=int, default=500)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--emb", type=int, default=0, help="size of a learned vector per shape")
ap.add_argument("--nstep", type=int, default=4); ap.add_argument("--walk", type=float, default=0.5)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--init", default="")
ap.add_argument("--holdout", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--probe", type=int, default=5000); ap.add_argument("--final-only", action="store_true")
ap.add_argument("--gpu-gb", type=float, default=1.4)
ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=8)
A = ap.parse_args()

dev = torch.device(A.device)
CUDA = A.device == "cuda"
if CUDA:
    torch.cuda.set_per_process_memory_fraction(A.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    torch.backends.cuda.matmul.allow_tf32 = True
torch.set_num_threads(2 if CUDA else A.threads)
N, NONE = 5, 7
D = A.world
T = lambda a, dt=torch.long: torch.from_numpy(np.ascontiguousarray(a)).to(dev, dt)

hdr = np.fromfile(os.path.join(D, "world.bin"), np.int32, 3)
S, H0, HT = (int(x) for x in hdr)
SH = S * HT                                                # state index tri = (h * S + s) * 8 + hold
shp = np.fromfile(os.path.join(D, "shapes.bin"), np.dtype([("h", "i1", 10), ("roof", "<i2")]))
off = np.fromfile(os.path.join(D, "off.i32"), np.int32)
child = np.fromfile(os.path.join(D, "child.i32"), np.int32)
# padded child table: KID[sh, piece, slot] = child * 2 + spin, -1 = none
cnt = off[2::2] - off[:-1:2]
DEG = int(cnt.max())
kid = np.full((SH * 7, DEG), -1, np.int32)
row = np.repeat(np.arange(SH * 7), cnt)
slot = np.arange(len(child)) - np.repeat(off[:-1:2], cnt)
kid[row, slot] = child * 2 + (np.arange(len(child)) >= np.repeat(off[1::2], cnt))
KID = T(kid, torch.int32).view(SH, 7, DEG)
q5 = np.fromfile(os.path.join(D, "q5.i32"), np.int32).reshape(-1, 9)
QN = T(q5[:, 2:])                                          # [qi, p] -> next qi or -1
QP = T(np.stack([q5[:, 0] >> (3 * i) & 7 for i in range(5)], 1))
QB = T(q5[:, 1] + 1)                                       # remaining set bits after q5
CNT = (QN >= 0).sum(1)
NQ = len(q5)
bits = ((QB[:, None] >> torch.arange(7, device=dev)) & 1).float()
QFEAT = torch.cat([F.one_hot(QP, 7).float().flatten(1), bits, bits.sum(1, keepdim=True) / 7], 1)
hh = T(shp["h"], torch.float32)
roof = ((T(shp["roof"])[:, None] >> torch.arange(10, device=dev)) & 1).float()
SFEAT = torch.cat([hh / 10, (hh[:, 1:] - hh[:, :-1]) / 5, roof], 1)
HF = torch.eye(HT, device=dev); HOLDF = torch.eye(8, device=dev)
NF = SFEAT.shape[1] + HT + 8 + QFEAT.shape[1]
key = (shp["h"].astype(np.int64) * (31 ** np.arange(10))).sum(1) + shp["roof"].astype(np.int64) * 7919
HELD = T((key * 2654435761 % 1000) < 200, torch.bool)      # 20% of the shapes, used with --holdout 1
TRAIN_S = torch.nonzero(~HELD).squeeze(1) if A.holdout else torch.arange(S, device=dev)
# stationary q-state distribution (same as PilotV5.Uni): uniform bag phase, then 5 reveals
w0 = np.zeros(128)
for s in range(1, 128):
    c = bin(s).count("1"); w0[s] = 1 / 7 / math.comb(7, c)
prob = np.zeros(NQ); qi_of = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(q5[:, 0], q5[:, 1]))}


def _dfs(q, n, st, pr):
    if n == 5:
        prob[qi_of[(q, st - 1)]] += pr; return
    c = bin(st).count("1")
    for p in range(7):
        if st >> p & 1:
            _dfs(q | p << (3 * n), n + 1, (st & ~(1 << p)) or 127, pr / c)


for s in range(1, 128):
    _dfs(0, 0, s, w0[s])
QCUM = T(np.cumsum(prob / prob.sum()), torch.float64)


class MLP(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.emb = nn.Embedding(S, A.emb) if A.emb else None
        self.inp = nn.Linear(NF + A.emb, width)
        self.mid = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 1))
        self.out = nn.Linear(width, N)

    def forward(self, tri, qi):
        s = tri >> 3
        x = [SFEAT[s % S], HF[s // S], HOLDF[tri & 7], QFEAT[qi]]
        x = torch.cat(x + ([self.emb(s % S)] if A.emb else []), 1)
        with torch.autocast(A.device, dtype=torch.bfloat16, enabled=CUDA):
            x = F.relu(self.inp(x))
            for m in self.mid:
                x = F.relu(m(x))
        return self.out(x.float())


@torch.no_grad()
def value(net, tri, qi, chunk=49152):
    return torch.cat([torch.sigmoid(net(tri[i:i + chunk], qi[i:i + chunk])) for i in range(0, len(tri), chunk)]) if len(tri) else torch.zeros(0, N, device=dev)


def children(tri, piece):
    """row, child tri, spin for playing `piece` (place / swap with hold / store in an empty hold)."""
    sh, hold = tri >> 3, tri & 7
    a = KID[sh, piece]
    e = torch.where((hold == NONE) | (hold == piece), 0, hold)
    b = torch.where(((hold != NONE) & (hold != piece))[:, None], KID[sh, e], -1)
    r1, c1 = torch.nonzero(a >= 0, as_tuple=True)
    r2, c2 = torch.nonzero(b >= 0, as_tuple=True)
    r3 = torch.nonzero(hold == NONE).squeeze(1)
    k1, k2 = a[r1, c1].long(), b[r2, c2].long()
    return (torch.cat([r1, r2, r3]), torch.cat([(k1 >> 1) * 8 + hold[r1], (k2 >> 1) * 8 + piece[r2], sh[r3] * 8 + piece[r3]]),
            torch.cat([k1 & 1, k2 & 1, torch.zeros_like(r3)]))


def shift(v, spin):
    """child P_1..P_N -> value for the parent: a spin child reads P_{n-1} (P_0 = 1)."""
    full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
    return torch.where(spin[:, None] == 1, full[:, :N], full[:, 1:])


def rowmax(rows, v, n):
    return torch.zeros(n, v.shape[1], device=dev).scatter_reduce_(0, rows[:, None].expand(-1, v.shape[1]), v, "amax")


EVALS = 0


def decide(net, tri, qi, p, live=None):
    """Decision value after revealing p: max over plays (all n). Returns value, and the candidate lists for reuse."""
    global EVALS
    r, c, sp = children(tri, QP[qi, 0])
    qn = QN[qi, p]
    v = shift(value(net, c, qn[r]), sp); EVALS += len(c)
    if live is None:
        return rowmax(r, v, len(tri)), (r, c, sp, qn, v)
    u = shift(value(live, c, qn[r]), sp); EVALS += len(c)
    m = rowmax(r, u, len(tri))
    pick = torch.where(u >= m[r], v, torch.zeros_like(v))
    return rowmax(r, pick, len(tri)), (r, c, sp, qn, v)


def draw(qi):
    return torch.multinomial((QN[qi] >= 0).float(), 1).squeeze(1)


def backup_all(net, tri, qi):
    r, p = torch.nonzero(QN[qi] >= 0, as_tuple=True)
    out = torch.zeros(len(tri), N, device=dev)
    for i in range(0, len(r), 32768):
        v, _ = decide(net, tri[r[i:i + 32768]], qi[r[i:i + 32768]], p[i:i + 32768])
        out.index_add_(0, r[i:i + 32768], v)
    return out / CNT[qi][:, None]


def argplay(r, v, n_rows, out_n):
    """Greedy play for output index out_n (per row): index into the candidate list, -1 if no play."""
    x = v.gather(1, out_n[r][:, None]).squeeze(1)
    m = torch.full((n_rows,), -1.0, device=dev).scatter_reduce_(0, r, x, "amax")
    hit = torch.nonzero(x >= m[r]).squeeze(1)
    best = torch.full((n_rows,), -1, dtype=torch.long, device=dev)
    best[r[hit]] = hit
    return best


def rollout(net, tri, qi, need, steps, visits=None):
    """Greedy play with sampled reveals. need = 1..N per row. Returns 0/1, or the last greedy max when `steps` run out.
    visits: list that receives (game, tri, qi, need) of every visited state."""
    y = torch.zeros(len(tri), device=dev)
    act = torch.arange(len(tri), device=dev)
    tri, qi, need = tri.clone(), qi.clone(), need.clone()
    for t in range(steps):
        if len(act) == 0:
            break
        if visits is not None:
            visits.append((act, tri, qi, need))
        v, (r, c, sp, qn, cv) = decide(net, tri, qi, draw(qi))
        if t == steps - 1:
            y[act] = v.gather(1, need[:, None] - 1).squeeze(1); break
        b = argplay(r, cv, len(tri), need - 1)
        ok = b >= 0
        if len(c) == 0:
            break
        tri2, need2, qi2 = c[b.clamp(min=0)], need - sp[b.clamp(min=0)], qn
        win = ok & (need2 == 0)
        y[act[win]] = 1.0
        go = ok & ~win
        act, tri, qi, need = act[go], tri2[go], qi2[go], need2[go]
    return y


def rand_states(n):
    s = TRAIN_S[torch.randint(len(TRAIN_S), (n,), device=dev)]
    tri = (s + S * torch.randint(HT, (n,), device=dev)) * 8 + torch.randint(8, (n,), device=dev)
    qi = torch.searchsorted(QCUM, torch.rand(n, device=dev, dtype=torch.float64)).clamp(max=NQ - 1)
    return tri, qi


# ---------- evaluation data ----------
meta = json.load(open(os.path.join(D, "eval.json")))
raw = open(os.path.join(D, "eval.bin"), "rb").read()
NE, NP, COLS = meta["states"], meta["play_states"], meta["columns"]
es = np.frombuffer(raw, np.int32, NE * 3).reshape(NE, 3)
ev = np.frombuffer(raw, np.float32, offset=NE * 12).reshape(NE, len(COLS), N)
E_TRI, E_QI, E_P = (T(es[:, i]) for i in range(3))
E_V = T(ev[:, 0], torch.float32)
NS = meta["samples"]
sm = np.memmap(os.path.join(D, "samples.bin"), np.uint8, "r")
SI = sm[:NS * 8].view(np.int32).reshape(NS, 2)
SV = sm[NS * 8:].view(np.uint16).reshape(N, NS)
S_TRI, S_QI = T(SI[:100_000, 0]), T(SI[:100_000, 1])
S_V = T(SV[:, :100_000].T.astype(np.float32) / 65535, torch.float32)
if A.target == "exact":
    X_TRI, X_QI = T(SI[100_000:, 0], torch.int32), T(SI[100_000:, 1], torch.int32)
    X_V = torch.from_numpy((SV[:, 100_000:].T).astype(np.int32)).to(dev, torch.int32)

BANDS = [0, .05, .2, .5, .8, 1.0001]


def stats(pred, true, bands=False):
    res = {}
    for n in range(N):
        e = pred[:, n] - true[:, n]
        same = torch.floor(pred[:, n] * 100 + .5) == torch.floor(true[:, n] * 100 + .5)
        d = {"bias": round(e.mean().item(), 5), "mae": round(e.abs().mean().item(), 5), "p99": round(e.abs().quantile(.99).item(), 4) if len(e) < 1_000_000 else None,
             "max": round(e.abs().max().item(), 4), "same2": round(same.float().mean().item(), 4), "within_0.005": round((e.abs() <= .005).float().mean().item(), 4)}
        if bands:
            d["bands"] = {}
            for lo, hi in zip(BANDS[:-1], BANDS[1:]):
                m = (true[:, n] >= lo) & (true[:, n] < hi)
                if m.any():
                    d["bands"][f"{lo:g}-{min(hi, 1):g}"] = {"count": int(m.sum()), "bias": round(e[m].mean().item(), 5), "mae": round(e[m].abs().mean().item(), 5), "same2": round(same[m].float().mean().item(), 4)}
        res[f"P{n + 1}"] = d
    return res


def searched(net, tri, qi, plies):
    """W by an exact expectimax of `plies` further moves (every reveal averaged) with the net at the leaves."""
    if plies == 0:
        return value(net, tri, qi)
    if len(tri) > 8192:
        return torch.cat([searched(net, tri[i:i + 8192], qi[i:i + 8192], plies) for i in range(0, len(tri), 8192)])
    r, p = torch.nonzero(QN[qi] >= 0, as_tuple=True)
    out = torch.zeros(len(tri), N, device=dev)
    return out.index_add_(0, r, decision(net, tri[r], qi[r], p, plies - 1)) / CNT[qi][:, None]


def decision(net, tri, qi, p, plies):
    """Value of a decision state: max over the plays, children valued by `searched`."""
    r, c, sp = children(tri, QP[qi, 0])
    return rowmax(r, shift(searched(net, c, QN[qi, p][r], plies), sp), len(tri))


@torch.no_grad()
def evaluate(net, full):
    net.eval()
    res = {"W_samples": stats(value(net, S_TRI, S_QI), S_V)}
    sets = {"play": slice(0, NP), "uniform": slice(NP, NE)}
    if A.holdout:
        held = HELD[E_TRI // 8 % S]
        sets = {"play_trainshapes": torch.nonzero(~held[:NP]).squeeze(1), "play_heldshapes": torch.nonzero(held[:NP]).squeeze(1)}
    for name, sl in sets.items():
        for plies in ((0, 1, 2, 3) if full else (0,)):
            m = [None, 5000, 5000, 2000][plies]
            a = [x[sl][:m] for x in (E_TRI, E_QI, E_P, E_V)]
            res[f"{name}/ply{plies}"] = stats(decision(net, *a[:3], plies), a[3], bands=full)
    if full and not A.holdout:
        # real success rate of the greedy player (ply 0) from the play states: loss against the exact optimum
        reps = 4; loss = {}
        for n in range(1, N + 1):
            tri, qi, p = E_TRI[:NP], E_QI[:NP], E_P[:NP]
            v, (r, c, sp, qn, cv) = decide(net, tri, qi, p)
            need = torch.full_like(tri, n); b = argplay(r, cv, len(tri), need - 1); ok = b >= 0; bb = b.clamp(min=0)
            nd = need - sp[bb]; y = torch.zeros(len(tri), device=dev); y[ok & (nd == 0)] = 1.0; go = torch.nonzero(ok & (nd > 0)).squeeze(1)
            for _ in range(reps):
                y[go] += rollout(net, c[bb[go]], qn[go], nd[go], 400) / reps
            d = (y - E_V[:NP, n - 1]).double()
            loss[f"P{n}"] = {"played": round(y.mean().item(), 5), "optimal": round(E_V[:NP, n - 1].mean().item(), 5), "played_minus_optimal": round(d.mean().item(), 5), "ci95_half": round(1.96 * d.std().item() / math.sqrt(NP), 5)}
        res["greedy_player"] = loss
    net.train()
    return res


def low(tri):
    """The same shapes at one of the 3 lowest heights with an empty hold."""
    return ((tri >> 3) % S + S * torch.randint(min(3, HT), (len(tri),), device=dev)) * 8 + NONE


@torch.no_grad()
def make_pool(net, older, count):
    """States and targets for the steps until the next copy: tri, qi, output index or None, y."""
    global walk
    if A.target == "exact":
        i = torch.randint(len(X_TRI), (count,), device=dev)
        return X_TRI[i].long(), X_QI[i].long(), None, X_V[i].float() / 65535
    if A.target == "mc":
        got, parts = 0, []
        while got < count:
            g_tri, g_qi = rand_states(32768); half = len(g_tri) // 2           # half the games start low with an empty hold
            g_tri[:half] = low(g_tri[:half])
            vis = []; y = rollout(net, g_tri, g_qi, torch.randint(1, N + 1, (len(g_tri),), device=dev), 400, vis)
            gm, a, b, c = (torch.cat(z) for z in zip(*vis))
            parts.append((a, b, c, y[gm])); got += len(a)
        o = torch.randperm(got, device=dev)[:count]
        return tuple(torch.cat(z)[o] for z in zip(*parts))
    nw = int(count * A.walk); tri, qi = rand_states(count - nw)
    if nw:
        tt, qq = [], []
        for _ in range(math.ceil(nw / WALKERS)):                               # greedy walkers of the frozen net
            t, q, need = walk
            tt.append(t); qq.append(q)
            _, (r, c, sp, qn, cv) = decide(net, t, q, draw(q))
            b = argplay(r, cv, len(t), need - 1); ok = b >= 0; bb = b.clamp(min=0)
            left = need - sp[bb]
            re = ~ok | (left == 0) | (torch.rand(len(t), device=dev) < 0.01)   # restart low after success, a dead end, or by chance
            nt, nq = rand_states(len(t))
            walk = (torch.where(re, low(nt), c[bb]), torch.where(re, nq, qn), torch.where(re, torch.randint(1, N + 1, (len(t),), device=dev), left))
        tri, qi = torch.cat([tri, torch.cat(tt)[:nw]]), torch.cat([qi, torch.cat(qq)[:nw]])
    out_n = torch.randint(1, N + 1, (len(tri),), device=dev) if A.target == "nstep" else None
    y = []
    for i in range(0, len(tri), 32768):
        t, q = tri[i:i + 32768], qi[i:i + 32768]
        if A.target == "samp":
            y.append(decide(net, t, q, draw(q))[0])
        elif A.target == "dbl":
            y.append(decide(older, t, q, draw(q), net)[0])
        elif A.target == "all":
            y.append(backup_all(net, t, q))
        else:
            y.append(rollout(net, t, q, out_n[i:i + 32768], A.nstep))
    o = torch.randperm(len(tri), device=dev)
    return tri[o], qi[o], None if out_n is None else out_n[o], torch.cat(y)[o]


torch.manual_seed(A.seed)
model = MLP(A.width, A.depth).to(dev)
if A.init:
    model.load_state_dict(torch.load(A.init))
target = copy.deepcopy(model).eval(); older = copy.deepcopy(model).eval()
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-5, fused=True)
WALKERS = 16384
walk = (*rand_states(WALKERS), torch.randint(1, N + 1, (WALKERS,), device=dev))
log, t0, t_eval, t_pool, ev_train = [], time.time(), 0.0, 0.0, 0
CK = os.path.join(D, "models", A.tag + ".ck")
os.makedirs(os.path.join(D, "models"), exist_ok=True)
start, restarts = 0, 0
if os.path.exists(CK):                                        # resume after a crash (saved right before a copy step)
    c = torch.load(CK, weights_only=False)
    model.load_state_dict(c["model"]); target.load_state_dict(c["target"]); opt.load_state_dict(c["opt"])
    walk, log, start, ev_train, t_pool, restarts = c["walk"], c["log"], c["step"], c["ev"], c["t_pool"], c["restarts"] + 1
    t0 -= c["train_s"]
for step in range(start, A.steps + 1):
    if step % A.sync == 0 and step > start and step % max(A.sync, 1000) == 0:
        torch.save({"model": model.state_dict(), "target": target.state_dict(), "opt": opt.state_dict(), "walk": walk, "log": log, "step": step, "ev": ev_train,
                    "t_pool": t_pool, "restarts": restarts, "train_s": time.time() - t0 - t_eval}, CK + ".tmp")
        os.replace(CK + ".tmp", CK)
        if os.path.exists(STOP):
            print("stopped by the STOP file, checkpoint kept", flush=True); sys.exit(0)
    if step % A.probe == 0 or step == A.steps:
        t1 = time.time(); r = evaluate(model, step == A.steps); t_eval += time.time() - t1
        row = {"step": step, "train_min": round((time.time() - t0 - t_eval) / 60, 2), "target_min": round(t_pool / 60, 2), "evals_M": round(ev_train / 1e6),
               **{k: {f: [r[k][f"P{n}"][f] for n in range(1, N + 1)] for f in ("bias", "mae", "same2")} for k in r if k != "greedy_player"}}
        log.append(row)
        kk = "play/ply0" if not A.holdout else "play_heldshapes/ply0"
        print(json.dumps({"tag": A.tag, "step": step, "min": row["train_min"], "evals_M": row["evals_M"], "play_bias": row[kk]["bias"], "play_mae": row[kk]["mae"], "same2": row[kk]["same2"], "W_bias": row["W_samples"]["bias"], "W_mae": row["W_samples"]["mae"]}), flush=True)
        if step == A.steps:
            break
    if step % A.sync == 0:
        older.load_state_dict(target.state_dict())
        # an mc run always plays with the start net (value of one fixed greedy player)
        if A.target != "mc":
            target.load_state_dict(model.state_dict())
        ev0 = EVALS; t1 = time.time()
        P_TRI, P_QI, P_N, P_Y = make_pool(target, older, A.sync * A.batch)
        t_pool += time.time() - t1; ev_train += EVALS - ev0
    for pg in opt.param_groups:
        pg["lr"] = A.lr * min(1.0, (step + 1) / 500) * 0.5 * (1 + math.cos(math.pi * step / A.steps)) + 1e-6
    k = step % A.sync * A.batch; sl = slice(k, k + A.batch)
    logits = model(P_TRI[sl], P_QI[sl])
    if P_N is None:
        loss = F.binary_cross_entropy_with_logits(logits, P_Y[sl])
    else:
        loss = F.binary_cross_entropy_with_logits(logits.gather(1, P_N[sl][:, None] - 1).squeeze(1), P_Y[sl])
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

torch.save(model.state_dict(), os.path.join(D, "models", A.tag + ".pt"))
rec = {"tag": A.tag, "args": {k: v for k, v in vars(A).items() if k not in ("world", "out", "init")}, "init": os.path.basename(A.init), "crash_restarts": restarts, "params": sum(p.numel() for p in model.parameters()),
       "train_minutes": log[-1]["train_min"], "target_net_evals_M": round(ev_train / 1e6), "gpu_peak_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if CUDA else 0, "final": r, "log": log}
with open(A.out, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec) + "\n")
if os.path.exists(CK):
    os.remove(CK)
