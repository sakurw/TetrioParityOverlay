"""M5e prototype: a next-queue-aware value net (design note docs/M5E_NEXT_AWARE_20261214.md).

Usage:
  <venv python> m5e_next_aware.py train <work dir> <out.json> --resume <m5c2 model.pt> [--minutes M] [--steps N]
        [--sync K] [--lr LR] [--warmup K] [--pre-walks K] [--walk-every K] [--walkers W] [--walk-len L] [--eps E]
        [--new-cap C] [--batch B] [--probe-every K] [--save-every K] [--seed S] [--threads T] [--models DIR] [--tmp DIR]
  <venv python> m5e_next_aware.py eval <m5e model.pt> <out.json> --v2 <m5c2 model.pt> [--starts 200] [--episodes 16]
        [--modes 0,1] [--beam 8] [--cap 300] [--threads T] [--check-v2 1] [--ref <m5c2-mc-lookahead json>]

State and value (the m5c2 net is the special case with no queue):
  A(board, hold, g0, q1..q5)[n-1] = P(at least n more T-spins before a dead end | optimal play of a player who always
  sees the current piece and 5 next pieces), for the AFTERSTATE in which q1 is the next current piece, q1..q5 are
  known, and g0 is the 7-bag set q1 was drawn from (the m5c2 `bag` input, so the same input slots keep their meaning).
  The bag set B5 after q5 follows from (g0, q) and is the law of the unknown 6th piece.
  Bellman backup (exact for the 5-next player, same cost as the m5c2 backup: children x |B5| net calls):
      A(b, h, g0, q) = mean_{n in B5} max_{a in moves(b, h, q1)} A'(child_a, h_a, g1, q2..q5, n)
      (A' = layer n-1 for a T-spin child, 1 if n-1 = 0; no child for a (draw) -> 0)
  Display for a real state (board, hold, current c, next n1..n5, bag B): max over the moves of c of A(child, B_c, n1..n5)
  (mode 0, ~35 net calls), or one more backup below a beam of children (mode 1, legal: averages over the unknown
  7th piece instead of looking at it).
Training: fitted value iteration exactly as m5c2 (pool of base + visited boards, hold uniform 0..7, g0 uniform 1..127,
  q drawn by the 7-bag law, target sync every 250 steps, constant LR), walkers play 1-ply greedy on A with their own
  queue. Warm start: the m5c2 weights with zero weights for the 43 new inputs (35 one-hot queue + B5 bits + |B5|/7),
  so step 0 equals the m5c2 value (the value of a player without preview) and each sync can only add queue knowledge.
Eval: the start groups, start subsets and piece sequences of m5c_mc_lookahead.py are reproduced (same seeds and rng
  call order; the selection model must be the model of the reference run = --v2). The played rates are therefore
  paired with the d0..d3 rates stored in --ref.
New files only. Temp files are per process in --tmp / results/m2 and removed at exit.
"""
import copy
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

MODE = sys.argv[1]
args = sys.argv[2:]


def opt_arg(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
EXE = opt_arg("--exe", os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe"))
THREADS = opt_arg("--threads", 6)
MAXN, HOLD_EMPTY, CEIL, QLEN = 5, 7, 20, 5
NV_CHUNK = opt_arg("--nv-chunk", 65536)  # rows per net call (smaller = less GPU memory)
torch.set_num_threads(THREADS)
torch.backends.cuda.matmul.allow_tf32 = True
dev = torch.device("cuda")
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88
TMPD = opt_arg("--tmp", os.path.join(M2, "m5e-tmp"))
os.makedirs(TMPD, exist_ok=True)
TMP_IN, TMP_OUT = os.path.join(TMPD, f"m5e-expand-in-{os.getpid()}.bin"), os.path.join(TMPD, f"m5e-expand-out-{os.getpid()}.bin")


def run_expand(recs):
    """fullboard-expand on structured REC records; returns (owner index per child, child records). Same as m5c2."""
    recs.tofile(TMP_IN)
    subprocess.run([EXE, "fullboard-expand", TMP_IN, TMP_OUT, str(THREADS)], check=True, capture_output=True)
    data = np.fromfile(TMP_OUT, np.uint8)
    head = np.frombuffer(data[:16].tobytes(), "<i4")
    assert data[:4].tobytes() == b"FBX1" and head[1] == 1 and head[2] == len(recs) and head[3] == 88
    cnt = np.zeros(len(recs), np.int64)
    hdr = np.zeros(len(recs), np.int64)
    pos = 16
    for k in range(len(recs)):
        i_, c_ = struct.unpack_from("<ii", data, pos)
        assert i_ == k
        cnt[k], hdr[k] = c_, pos
        pos += 8 + 88 * c_
    assert pos == len(data)
    keep = np.ones(len(data), bool)
    keep[:16] = False
    keep[hdr[:, None] + np.arange(8)] = False
    ch = data[keep].view(CH).reshape(-1)
    assert len(ch) == cnt.sum() and (ch["rows"][:, 20:] == 0).all()
    return np.repeat(np.arange(len(recs)), cnt), ch


# ---------------- shape split (identical to m5b / m5c2) ----------------
def abstract_np(rows):
    occ = ((rows[:, :, None].astype(np.int32) >> np.arange(10)) & 1).astype(bool)
    ys = np.arange(1, 21)[None, :, None]
    heights = (occ * ys).max(1)
    mn = heights.min(1)
    roof = np.zeros(len(rows), np.int64)
    for x in range(10):
        hx = heights[:, x]
        below = occ[np.arange(len(rows)), np.maximum(hx - 2, 0), x]
        roof |= ((hx >= 2) & ~below).astype(np.int64) << x
    return heights, mn, heights - mn[:, None], roof


def shape_hash(rel, roof):
    k = np.zeros(len(rel), np.uint64)
    for x in range(10):
        k = k * np.uint64(1000003) + rel[:, x].astype(np.uint64)
    k = k * np.uint64(1000003) + roof.astype(np.uint64)
    k ^= k >> np.uint64(29)
    k *= np.uint64(0xBF58476D1CE4E5B9)
    k ^= k >> np.uint64(32)
    return k


def is_test(rows):
    _, _, rel, roof = abstract_np(rows)
    return (shape_hash(rel, roof) % np.uint64(1000)) < 100


def board_hash(rows):
    w = np.ascontiguousarray(rows.astype(np.int16)).view(np.uint64)
    k = np.zeros(len(rows), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(w.shape[1]):
            k = (k ^ w[:, j]) * np.uint64(0x9E3779B97F4A7C15)
            k ^= k >> np.uint64(31)
    return k


# ---------------- encoding A (identical to m5c2) + queue features ----------------
BITS = torch.arange(10, device=dev)
YS = torch.arange(1, 21, device=dev)
AR7 = torch.arange(7, device=dev)
POP_L = [bin(i).count("1") for i in range(128)]
POP = torch.tensor(POP_L, device=dev)
NTH_NP = np.full((128, 7), 0, np.int64)  # NTH[g, j] = j-th member of the set g
for g_ in range(128):
    mem = [p_ for p_ in range(7) if (g_ >> p_) & 1]
    NTH_NP[g_, :len(mem)] = mem
NTH = torch.from_numpy(NTH_NP).to(dev)


def hold_bag(hold, bag):
    bits = ((bag[:, None] >> AR7) & 1).float()
    return torch.cat([nn.functional.one_hot(hold.long(), 8).float(), bits, bits.sum(1, keepdim=True) / 7], 1)


def feat_a(rows, hold, bag):
    occ = ((rows.int()[:, :, None] >> BITS) & 1)
    h = (occ * YS[None, :, None]).amax(1)
    holes = h - occ.sum(1)
    mn = h.amin(1)
    ywin = mn[:, None] + torch.arange(-1, 8, device=dev)[None, :]
    win = torch.gather(occ, 1, ywin.clamp(0, 19)[:, :, None].expand(-1, -1, 10)).float()
    win = torch.where((ywin < 0)[:, :, None], torch.ones_like(win), torch.where((ywin > 19)[:, :, None], torch.zeros_like(win), win))
    hf = h.float()
    return torch.cat([hf / 20, (hf[:, 1:] - hf[:, :-1]) / 10, holes.float() / 20, win.flatten(1),
                      nn.functional.one_hot(mn.clamp(0, 19).long(), 20).float(), hold_bag(hold, bag)], 1)


def bag_after(g, p):
    rest = g & ~(1 << p)
    return torch.where(rest == 0, torch.full_like(rest, 127), rest)


def bag_after_np(g, p):
    rest = g & ~(1 << p)
    return np.where(rest == 0, 127, rest)


def queue_tail(g0, q):
    g = g0
    for i in range(q.shape[1]):
        g = bag_after(g, q[:, i])
    return g


def qfeat(g0, q):
    bits = ((queue_tail(g0, q)[:, None] >> AR7) & 1).float()
    return torch.cat([nn.functional.one_hot(q.long(), 7).float().flatten(1), bits, bits.sum(1, keepdim=True) / 7], 1)


NF = feat_a(torch.zeros(2, 20, dtype=torch.int16, device=dev), torch.zeros(2, dtype=torch.long, device=dev),
            torch.ones(2, dtype=torch.long, device=dev)).shape[1]
QF = QLEN * 7 + 8


class MLP(nn.Module):
    """m5c2 net (no queue)."""

    def __init__(self, d, width=1024, depth=4):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers.append(nn.Linear(d, MAXN))
        self.net = nn.Sequential(*layers)

    def forward(self, rows, hold, bag, q=None):
        return self.net(feat_a(rows, hold, bag))


class MLPQ(MLP):
    """m5e net: m5c2 inputs + queue features."""

    def __init__(self):
        super().__init__(NF + QF)

    def forward(self, rows, hold, bag, q=None):
        return self.net(torch.cat([feat_a(rows, hold, bag), qfeat(bag, q)], 1))


def load_v2(path):
    sd = torch.load(path, map_location=dev)
    m = MLP(sd["net.0.weight"].shape[1]).to(dev)
    m.load_state_dict(sd)
    return m.eval()


def mlpq_from_v2(path):
    sd = torch.load(path, map_location=dev)
    assert sd["net.0.weight"].shape[1] == NF
    m = MLPQ().to(dev)
    new = m.state_dict()
    for k, v in sd.items():
        if k == "net.0.weight":
            w = torch.zeros_like(new[k])
            w[:, :NF] = v
            new[k] = w
        else:
            new[k] = v
    m.load_state_dict(new)
    return m


def load_q(path):
    m = MLPQ().to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    return m.eval()


@torch.no_grad()
def net_value(model, rows, hold, bag, q=None):
    out = torch.empty(len(rows), MAXN, device=dev)
    for k in range(0, len(rows), NV_CHUNK):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[k:k + NV_CHUNK] = torch.sigmoid(model(rows[k:k + NV_CHUNK], hold[k:k + NV_CHUNK], bag[k:k + NV_CHUNK],
                                                    None if q is None else q[k:k + NV_CHUNK]).float())
    return out


def t_(x, dt=np.int64):
    return torch.from_numpy(np.ascontiguousarray(x.astype(dt))).to(dev)


def value_np(model, rows20, hold, bag, q=None):
    return net_value(model, t_(rows20, np.int16), t_(hold), t_(bag), None if q is None else t_(q)).cpu().numpy()


# =====================================================================================================
#                                              TRAIN
# =====================================================================================================
if MODE == "train":
    WORK, OUTJ = args[0], args[1]
    STEPS, MINUTES, SYNC = opt_arg("--steps", 1_000_000), opt_arg("--minutes", 80.0), opt_arg("--sync", 250)
    LR, WARMUP, PRE_WALKS = opt_arg("--lr", 3e-4), opt_arg("--warmup", 500), opt_arg("--pre-walks", 4)
    WALK_EVERY, WALKERS, WALK_LEN, EPS = opt_arg("--walk-every", 2000), opt_arg("--walkers", 2048), opt_arg("--walk-len", 30), opt_arg("--eps", 0.1)
    NEW_CAP, BATCH, SEED = opt_arg("--new-cap", 1_200_000), opt_arg("--batch", 4096), opt_arg("--seed", 0)
    PROBE_EVERY, SAVE_EVERY = opt_arg("--probe-every", 2500), opt_arg("--save-every", 5000)
    RESUME = opt_arg("--resume", "")
    RESUME_Q = opt_arg("--resume-q", "")
    MDIR = opt_arg("--models", os.path.join(M2, "m5e-models"))
    os.makedirs(MDIR, exist_ok=True)
    result = {"config": dict(steps=STEPS, minutes=MINUTES, sync=SYNC, lr=LR, warmup=WARMUP, pre_walks=PRE_WALKS, walk_every=WALK_EVERY,
                             walkers=WALKERS, walk_len=WALK_LEN, eps=EPS, new_cap=NEW_CAP, batch=BATCH, seed=SEED, resume=RESUME,
                             resume_q=RESUME_Q, threads=THREADS, queue_len=QLEN)}

    def save():
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)

    # ---------------- growable GPU pool (identical to m5c2) ----------------
    root_np = np.load(os.path.join(WORK, "m5b-pool-1000000-root.npy"))
    N0 = len(root_np)
    test_np = is_test(root_np)
    mkind_np = np.load(os.path.join(WORK, "m5b-pool-1000000-mkind.npy"))
    off_np = np.load(os.path.join(WORK, "m5b-pool-1000000-off.npy"))
    mcells_np = np.load(os.path.join(WORK, "m5b-pool-1000000-mcells.npy"))
    spin_idx_np = np.nonzero(mkind_np != 0)[0]
    spin_rows_np = np.load(os.path.join(WORK, "m5b-pool-1000000-mrows.npy"), mmap_mode="r")[spin_idx_np, :20].astype(np.int16)
    M0 = len(mkind_np)
    CAP_B = N0 + NEW_CAP
    CAP_M = M0 + NEW_CAP * 140
    ROOT_ROWS = torch.zeros(CAP_B, 20, dtype=torch.int16, device=dev)
    ROOT_ROWS[:N0] = torch.from_numpy(root_np).to(dev)
    OFF = torch.zeros(CAP_B * 7 + 1, dtype=torch.int64, device=dev)
    OFF[:N0 * 7 + 1] = torch.from_numpy(off_np).to(dev)
    MCELLS = torch.zeros(CAP_M, 4, dtype=torch.uint8, device=dev)
    MCELLS[:M0] = torch.from_numpy(mcells_np).to(dev)
    MKIND = torch.zeros(CAP_M, dtype=torch.uint8, device=dev)
    MKIND[:M0] = torch.from_numpy(mkind_np).to(dev)
    SPIN_IDX = torch.from_numpy(spin_idx_np).to(dev)
    SPIN_ROWS = torch.from_numpy(spin_rows_np).to(dev)
    del mcells_np, mkind_np
    pool = {"n": N0, "m": M0}
    hash_np = board_hash(root_np)
    index_of = dict(zip(hash_np.tolist()[::-1], range(N0 - 1, -1, -1)))
    TRAIN_BASE = torch.from_numpy(np.nonzero(~test_np)[0]).to(dev)
    TRAIN_BASE_NP = np.nonzero(~test_np)[0]
    visited_train, visited_test = [], []
    VISITED_T = torch.zeros(0, dtype=torch.long, device=dev)
    log("base pool", N0, "boards", M0, "moves", f"gpu alloc {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB")

    def add_boards(rows20):
        global SPIN_IDX, SPIN_ROWS, VISITED_T
        k = len(rows20)
        if k == 0:
            return np.zeros(0, np.int64)
        room = min(k, CAP_B - pool["n"])
        recs = np.zeros(k, REC)
        recs["rows"][:, :20] = rows20.astype(np.uint16)
        recs["hold"], recs["bag"] = HOLD_EMPTY, 127
        owner, ch = run_expand(recs[:room])
        play = ch["action"] == 0
        assert (ch["action"] <= 1).all() and (ch["maxy"][play] < CEIL).all()
        owner, ch = owner[play], ch[play]
        key = owner * 7 + ch["drawn"]
        assert (np.diff(key) >= 0).all()
        m = len(ch)
        if pool["m"] + m > CAP_M:
            return np.full(k, -1, np.int64)
        counts = np.bincount(key, minlength=room * 7)
        rows_c = ch["rows"][:, :20].astype(np.int16)
        kind = ch["kind"].copy()
        cells = np.zeros((m, 4), np.uint8)
        ns = kind == 0
        base = rows20[owner].astype(np.int16)
        diff = (rows_c[ns] ^ base[ns]).astype(np.int32)
        bits = ((diff[:, :, None] >> np.arange(10)) & 1).astype(bool).reshape(-1, 200)
        assert (bits.sum(1) == 4).all() and not (base[ns] & ~rows_c[ns]).any()
        cells[ns] = np.nonzero(bits)[1].reshape(-1, 4).astype(np.uint8)
        n0, m0 = pool["n"], pool["m"]
        ROOT_ROWS[n0:n0 + room] = torch.from_numpy(rows20[:room].astype(np.int16)).to(dev)
        OFF[n0 * 7 + 1:(n0 + room) * 7 + 1] = m0 + torch.from_numpy(np.cumsum(counts)).to(dev)
        MCELLS[m0:m0 + m] = torch.from_numpy(cells).to(dev)
        MKIND[m0:m0 + m] = torch.from_numpy(kind).to(dev)
        sp = np.nonzero(~ns)[0]
        if len(sp):
            SPIN_IDX = torch.cat([SPIN_IDX, torch.from_numpy(m0 + sp).to(dev)])
            SPIN_ROWS = torch.cat([SPIN_ROWS, torch.from_numpy(rows_c[sp]).to(dev)])
        idx = np.arange(n0, n0 + room)
        pool["n"] += room
        pool["m"] += m
        it = is_test(rows20[:room])
        visited_train.extend(idx[~it].tolist())
        visited_test.extend(idx[it].tolist())
        VISITED_T = torch.tensor(visited_train, dtype=torch.long, device=dev)
        return np.concatenate([idx, np.full(k - room, -1, np.int64)])

    def successors(bi, hold, bag):
        """Children of states (board bi, hold, bag) under full hold (identical to m5c2). With bag = 1 << piece this
        gives the children for one known piece per state."""
        ar = torch.arange(len(bi), device=dev)
        R, P, MI, RB, H, B, S = [], [], [], [], [], [], []
        for p in range(7):
            has = ((bag >> p) & 1) == 1
            rest = bag & ~(1 << p)
            bn = torch.where(rest == 0, torch.full_like(rest, 127), rest)

            def add(sel, piece, hold_after):
                rs = ar[sel]
                lo = OFF[bi[sel] * 7 + piece[sel]]
                cnt = OFF[bi[sel] * 7 + piece[sel] + 1] - lo
                rep = torch.repeat_interleave(torch.arange(len(rs), device=dev), cnt)
                m = torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(len(rep), device=dev)
                R.append(rs[rep]); P.append(torch.full_like(m, p)); MI.append(m); RB.append(torch.full_like(m, -1))
                H.append(hold_after[sel][rep]); B.append(bn[sel][rep]); S.append(MKIND[m] != 0)

            pv = torch.full_like(hold, p)
            add(has, pv, hold)
            empty = has & (hold == HOLD_EMPTY)
            rs = ar[empty]
            R.append(rs); P.append(torch.full_like(rs, p)); MI.append(torch.full_like(rs, -1)); RB.append(bi[empty])
            H.append(torch.full_like(rs, p)); B.append(bn[empty]); S.append(torch.zeros_like(rs, dtype=torch.bool))
            swap = has & (hold != HOLD_EMPTY) & (hold != p)
            add(swap, hold.clamp(max=6), pv)
        R, P, MI, RB, H, B, S = (torch.cat(x) for x in (R, P, MI, RB, H, B, S))
        rows = ROOT_ROWS[bi[R]].int()
        add_ = (MI >= 0) & ~S
        k = torch.nonzero(add_).squeeze(1)
        c = MCELLS[MI[k]].long()
        rows.index_put_((k[:, None].expand(-1, 4).reshape(-1), (c // 10).reshape(-1)), (1 << (c % 10)).int().reshape(-1), accumulate=True)
        k = torch.nonzero(S).squeeze(1)
        rows[k] = SPIN_ROWS[torch.searchsorted(SPIN_IDX, MI[k])].int()
        return R, P, rows.short(), H, B, S

    @torch.no_grad()
    def backup_q(model, bi, hold, g0, q, chunk=4096):
        """Bellman backup for the 5-next player (see header). Returns [N, MAXN]."""
        out = torch.empty(len(bi), MAXN, device=dev)
        for k in range(0, len(bi), chunk):
            b_, h_, g_, q_ = bi[k:k + chunk], hold[k:k + chunk], g0[k:k + chunk], q[k:k + chunk]
            g1 = bag_after(g_, q_[:, 0])
            g5 = queue_tail(g_, q_)
            r, _, rows, ch, _, spin = successors(b_, h_, 1 << q_[:, 0])
            cnt = POP[g5[r]]
            rep = torch.repeat_interleave(torch.arange(len(r), device=dev), cnt)
            j = torch.arange(len(rep), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rep]
            rr = r[rep]
            n = NTH[g5[rr], j]
            cq = torch.cat([q_[rr, 1:], n[:, None]], 1)
            v = net_value(model, rows[rep], ch[rep], g1[rr], cq)
            full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
            cand = torch.where(spin[rep][:, None], full[:, :MAXN], full[:, 1:])
            best = torch.zeros(len(b_) * 7, MAXN, device=dev)
            best.scatter_reduce_(0, (rr * 7 + n)[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
            out[k:k + chunk] = best.view(len(b_), 7, MAXN).sum(1) / POP[g5][:, None].float()
        return out

    def draw_t(g, gen):
        """One 7-bag draw per element (torch). Returns piece, bag after."""
        j = (torch.rand(len(g), device=dev, generator=gen) * POP[g]).long().clamp(max=6)
        j = torch.minimum(j, POP[g] - 1)
        p = NTH[g, j]
        return p, bag_after(g, p)

    def sample_queue(g0, gen):
        g, qs = g0, []
        for _ in range(QLEN):
            p, g = draw_t(g, gen)
            qs.append(p)
        return torch.stack(qs, 1)

    # ---------------- self-play walkers with their own queue ----------------
    gw = np.random.default_rng(700 + SEED)
    walk = None
    walk_stats = {"phases": 0, "moves": 0, "dead_ends": 0, "completed": 0, "added": 0, "added_test_shape": 0, "cap_hit": 0, "eps_moves": 0, "siblings": 0}

    def draw_np(g):
        j = np.minimum((gw.random(len(g)) * np.array(POP_L)[g]).astype(np.int64), np.array(POP_L)[g] - 1)
        p = NTH_NP[g, j]
        return p, bag_after_np(g, p)

    def walker_reset(sel):
        nv = len(visited_train)
        from_v = (gw.random(len(sel)) < 0.5) & (nv > 0)
        b = TRAIN_BASE_NP[gw.integers(0, len(TRAIN_BASE_NP), len(sel))]
        if nv:
            vb = np.asarray(visited_train)[gw.integers(0, nv, len(sel))]
            b = np.where(from_v, vb, b)
        walk["b"][sel] = b
        walk["hold"][sel] = gw.integers(0, 8, len(sel))
        walk["r"][sel] = gw.integers(1, 6, len(sel))  # 1..5 (m5c2 used 1..4)
        g = gw.integers(1, 128, len(sel))
        for i in range(QLEN + 1):
            p, g = draw_np(g)
            walk["pq"][sel, i] = p
            if i == 0:
                walk["g1"][sel] = g
        walk["tail"][sel] = g

    def lookup_or_add(rows20):
        h = board_hash(rows20)
        idx = np.array([index_of.get(x, -1) for x in h.tolist()], np.int64)
        new = np.nonzero(idx < 0)[0]
        if len(new):
            uh, first, inv = np.unique(h[new], return_index=True, return_inverse=True)
            got = add_boards(rows20[new[first]])
            for x, g in zip(uh.tolist(), got.tolist()):
                if g >= 0:
                    index_of[x] = g
            idx[new] = got[inv]
            walk_stats["added"] += int((got >= 0).sum())
            walk_stats["cap_hit"] += int((got < 0).sum())
            walk_stats["added_test_shape"] += int(is_test(rows20[new[first]])[got >= 0].sum())
        return idx

    @torch.no_grad()
    def walk_phase(model):
        global walk
        model.eval()
        if walk is None:
            walk = {k: np.zeros(WALKERS, np.int64) for k in ("b", "hold", "r", "g1", "tail")}
            walk["pq"] = np.zeros((WALKERS, QLEN + 1), np.int64)
            walker_reset(np.arange(WALKERS))
        t0 = time.time()
        for _ in range(WALK_LEN):
            p = walk["pq"][:, 0]
            bi_t = torch.from_numpy(walk["b"]).to(dev)
            r, _, rows, ch, _, spin = successors(bi_t, torch.from_numpy(walk["hold"]).to(dev), torch.from_numpy(1 << p).to(dev))
            r_np = r.cpu().numpy()
            cnt = np.bincount(r_np, minlength=WALKERS)
            v = net_value(model, rows, ch, torch.from_numpy(walk["g1"]).to(dev)[r], torch.from_numpy(walk["pq"][:, 1:]).to(dev)[r])
            need = torch.from_numpy(walk["r"]).to(dev)[r] - spin.long()
            score = torch.cat([torch.ones(len(v), 1, device=dev), v], 1).gather(1, need[:, None]).squeeze(1).cpu().numpy()
            tot = len(r_np)
            order = np.lexsort((-score, r_np))
            firsts = order[np.r_[0, np.nonzero(np.diff(r_np[order]))[0] + 1]] if tot else np.zeros(0, np.int64)
            has = cnt > 0
            srt = np.argsort(r_np, kind="stable")
            start = np.cumsum(cnt) - cnt
            choice = np.full(WALKERS, -1, np.int64)
            choice[has] = firsts
            rnd = has & (gw.random(WALKERS) < EPS)
            choice[rnd] = srt[start[rnd] + gw.integers(0, np.maximum(cnt[rnd], 1))]
            sib = has & (gw.random(WALKERS) < 0.5)
            sib_c = srt[start[sib] + gw.integers(0, np.maximum(cnt[sib], 1))]
            assert (r_np[choice[has]] == np.nonzero(has)[0]).all() and (r_np[sib_c] == np.nonzero(sib)[0]).all()
            walk_stats["eps_moves"] += int(rnd.sum())
            walk_stats["siblings"] += int(sib.sum())
            rows_np = rows.cpu().numpy()
            spin_np, ch_np = spin.cpu().numpy(), ch.cpu().numpy()
            mv = np.nonzero(has)[0]
            c = choice[mv]
            idx = lookup_or_add(np.concatenate([rows_np[c], rows_np[sib_c]]))
            idx_c = idx[:len(c)]
            ok = idx_c >= 0
            walk_stats["moves"] += int(ok.sum())
            dead = np.nonzero(~has)[0]
            walk_stats["dead_ends"] += len(dead)
            m_ = mv[ok]
            walk["b"][m_] = idx_c[ok]
            walk["hold"][m_] = ch_np[c[ok]]
            walk["r"][m_] -= spin_np[c[ok]].astype(np.int64)
            # shift the queue: the piece after pq[5] is drawn from `tail`
            n, ntail = draw_np(walk["tail"][m_])
            walk["g1"][m_] = bag_after_np(walk["g1"][m_], walk["pq"][m_, 1])
            walk["pq"][m_] = np.concatenate([walk["pq"][m_, 1:], n[:, None]], 1)
            walk["tail"][m_] = ntail
            done = m_[walk["r"][m_] <= 0]
            walk_stats["completed"] += len(done)
            reset = np.concatenate([dead, done, mv[~ok]])
            if len(reset):
                walker_reset(reset)
        walk_stats["phases"] += 1
        return round(time.time() - t0, 1)

    # ---------------- training ----------------
    torch.manual_seed(SEED)
    v2 = load_v2(RESUME)
    model = load_q(RESUME_Q) if RESUME_Q else mlpq_from_v2(RESUME)
    target = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    gtr = torch.Generator(device=dev); gtr.manual_seed(100 + SEED)
    curve = []
    result["curve"] = curve

    def sample_batch(n, gen):
        nv = len(VISITED_T)
        nb = n if nv == 0 else n // 2
        bi = TRAIN_BASE[torch.randint(0, len(TRAIN_BASE), (nb,), device=dev, generator=gen)]
        if nv:
            bi = torch.cat([bi, VISITED_T[torch.randint(0, nv, (n - nb,), device=dev, generator=gen)]])
        hold = torch.randint(0, 8, (n,), device=dev, generator=gen)
        g0 = torch.randint(1, 128, (n,), device=dev, generator=gen)
        return bi, hold, g0, sample_queue(g0, gen)

    for k in range(PRE_WALKS):
        sec = walk_phase(model)
        log(f"pre-walk {k}: {sec}s, pool {pool['n']} boards / {pool['m']} moves, visited train {len(visited_train)}")

    gp = torch.Generator(device=dev); gp.manual_seed(5)
    PROBE = {}
    for label, src in (("base", TRAIN_BASE), ("visited", VISITED_T.clone())):
        if len(src):
            bi = src[torch.randint(0, len(src), (8192,), device=dev, generator=gp)]
            hold = torch.randint(0, 8, (8192,), device=dev, generator=gp)
            g0 = torch.randint(1, 128, (8192,), device=dev, generator=gp)
            PROBE[label] = (bi, hold, g0, sample_queue(g0, gp))
    # warm-start identity: the queue inputs have zero weights, so the m5e net equals the m5c2 net at step 0
    if not RESUME_Q:
        bi, hold, g0, q = PROBE["base"]
        d0 = (net_value(model, ROOT_ROWS[bi], hold, g0, q) - net_value(v2, ROOT_ROWS[bi], hold, g0)).abs().max().item()
        result["warm_start_max_abs_diff_vs_v2"] = d0
        log("warm start max |m5e - m5c2| on the probe:", d0)
        assert d0 < 1e-3
    result["v2_probe_mean"] = {label: [round(x, 4) for x in net_value(v2, ROOT_ROWS[bi], hold, g0).mean(0).tolist()]
                               for label, (bi, hold, g0, q) in PROBE.items()}
    log("m5c2 value on the probe states", json.dumps(result["v2_probe_mean"]))

    def probe(step):
        model.eval()
        row = {"step": step, "minutes": round((time.time() - t_start) / 60, 1), "pool_boards": pool["n"], "pool_moves": pool["m"],
               "visited_train": len(visited_train), "syncs": syncs, "walk": dict(walk_stats)}
        for label, (bi, hold, g0, q) in PROBE.items():
            pv = net_value(model, ROOT_ROWS[bi], hold, g0, q)
            bk = backup_q(model, bi, hold, g0, q)
            row[f"{label}_mean"] = [round(x, 4) for x in pv.mean(0).tolist()]
            row[f"{label}_minus_v2"] = [round(a - b, 4) for a, b in zip(row[f"{label}_mean"], result["v2_probe_mean"][label])]
            row[f"{label}_residual_abs"] = [round(x, 5) for x in (pv - bk).abs().mean(0).tolist()]
            row[f"{label}_residual_signed"] = [round(x, 5) for x in (pv - bk).mean(0).tolist()]
            if curve and f"{label}_mean" in curve[-1]:
                row[f"{label}_delta"] = [round(a - b, 4) for a, b in zip(row[f"{label}_mean"], curve[-1][f"{label}_mean"])]
        row["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        curve.append(row)
        log(json.dumps(row))
        model.train()

    deadline = t_start + MINUTES * 60
    syncs = 0
    probe(0)
    save()
    t0 = time.time()
    t_train = 0.0
    s = 0
    try:
        for s in range(STEPS):
            if s % SYNC == 0:
                target.load_state_dict(model.state_dict())
                syncs += 1
            if s % WALK_EVERY == 0 and s > 0:
                sec = walk_phase(model)
                log(f"walk phase at step {s}: {sec}s, pool {pool['n']} boards / {pool['m']} moves, visited train {len(visited_train)}")
                model.train()
            if s % PROBE_EVERY == 0 and s > 0:
                probe(s)
                save()
            if s % SAVE_EVERY == 0 and s > 0:
                torch.save(model.state_dict(), os.path.join(MDIR, f"Q_m5e_s{s}_seed{SEED}.pt"))
            if time.time() > deadline:
                log(f"time budget reached at step {s}")
                break
            ts = time.time()
            lr = LR * min(1.0, (s + 1) / WARMUP)
            bi, hold, g0, q = sample_batch(BATCH, gtr)
            y = backup_q(target, bi, hold, g0, q, chunk=BATCH)
            for pg in opt.param_groups:
                pg["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ROOT_ROWS[bi], hold, g0, q).float()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if s % 200 == 199:
                torch.cuda.synchronize()
            t_train += time.time() - ts
            if s == 199:
                log(f"200 steps in {time.time() - t0:.0f}s")
        final_step = s + 1 if s == STEPS - 1 else s
        result["final_step"], result["syncs"] = final_step, syncs
        result["train_seconds_per_step"] = round(t_train / max(final_step, 1), 4)
        probe(final_step)
        torch.save(model.state_dict(), os.path.join(MDIR, f"Q_m5e_final_seed{SEED}.pt"))
        result["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        result["total_minutes"] = round((time.time() - t_start) / 60, 1)
        save()
        log("done")
    finally:
        for f in (TMP_IN, TMP_OUT):
            if os.path.exists(f):
                os.remove(f)

# =====================================================================================================
#                                               EVAL
# =====================================================================================================
if MODE == "eval":
    MODEL, OUTJ = args[0], args[1]
    V2 = opt_arg("--v2", os.path.join(M2, "m5c2-models", "A_m5c2_final_seed0.pt"))
    STARTS, EPIS, CAP = opt_arg("--starts", 200), opt_arg("--episodes", 16), opt_arg("--cap", 300)
    SEL_STARTS, SEED = opt_arg("--sel-starts", 500), opt_arg("--seed", 20261214)
    MODES = [int(x) for x in opt_arg("--modes", "0,1").split(",") if x.strip().isdigit()]
    BEAM, BLOCK = opt_arg("--beam", 8), opt_arg("--block", 2000)
    CHECK_V2 = opt_arg("--check-v2", 1)
    ONLY = opt_arg("--groups", "")
    REF = opt_arg("--ref", os.path.join(ROOT, "benchmarks", "results", "m5c2-mc-lookahead-20261214.json"))
    LATE_W, LATE_LEN, LATE_MIN = 2000, 60, 20
    SEQ_LEN = CAP + 3 + 8  # the reference run used --depths 0,1,2,3 -> CAP + max depth + 8
    TARGETS = (1, 2, 3, 4, 5)
    STAT = {"expanded_states": 0, "net_calls": 0, "decisions": 0}

    def play(model, rows0, hold0, bag0, tgt, cap, rng, record=False):
        """Greedy episodes with the m5c2 net (identical to m5c_mc_lookahead.py; used for the start selection only)."""
        NE = len(rows0)
        rows = np.zeros((NE, 40), np.uint16)
        rows[:, :20] = rows0.astype(np.uint16)
        hold, bag = hold0.astype(np.int64).copy(), bag0.astype(np.int64).copy()
        spins = np.zeros(NE, np.int64)
        pieces = np.zeros(NE, np.int64)
        end = np.zeros(NE, np.int8)
        rec = []
        while (end == 0).any():
            act = np.nonzero(end == 0)[0]
            if record:
                rec.append((act.copy(), pieces[act].copy(), rows[act, :20].copy(), hold[act].copy(), bag[act].copy()))
            members = ((bag[act, None] >> np.arange(7)) & 1).astype(np.float64)
            u = rng.random(len(act))[:, None] * members.sum(1, keepdims=True)
            p = (np.cumsum(members, 1) <= u).sum(1)
            rest = bag[act] & ~(1 << p)
            nbag = np.where(rest == 0, 127, rest)
            recs = np.zeros(len(act), REC)
            recs["rows"], recs["hold"], recs["bag"] = rows[act], hold[act], 1 << p
            owner, ch = run_expand(recs)
            tot = len(ch)
            cnt = np.bincount(owner, minlength=len(act))
            assert (ch["drawn"] == p[owner]).all()
            v = value_np(model, ch["rows"][:, :20], ch["hold"], nbag[owner])
            spin = ch["kind"] != 0
            rr = np.minimum(tgt[act] - spins[act], MAXN)[owner] - spin.astype(np.int64)
            score = np.concatenate([np.ones((tot, 1), np.float32), v], 1)[np.arange(tot), rr]
            order = np.lexsort((-score, owner))
            firsts = order[np.r_[0, np.nonzero(np.diff(owner[order]))[0] + 1]] if tot else np.zeros(0, np.int64)
            has = cnt > 0
            end[act[~has]] = 2
            sel, c = act[has], firsts
            rows[sel] = ch["rows"][c]
            hold[sel] = ch["hold"][c]
            bag[sel] = nbag[has]
            spins[sel] += spin[c]
            pieces[sel] += (ch["action"][c] != 1)
            end[sel[spins[sel] >= tgt[sel]]] = 1
            end[sel[(spins[sel] < tgt[sel]) & (pieces[sel] >= cap)]] = 3
        return spins, pieces, end, rec

    def heights_np(rows20):
        occ = ((rows20[:, :, None].astype(np.int32) >> np.arange(10)) & 1)
        return (occ * np.arange(1, 21)[None, :, None]).max(1)

    def dedup(rows20, hold, bag):
        key = np.concatenate([rows20.astype(np.int64), hold[:, None], bag[:, None]], 1)
        _, first = np.unique(key, axis=0, return_index=True)
        return np.sort(first)

    def gen_seq(bag0, length, rng):
        ne = len(bag0)
        seq = np.zeros((ne, length), np.int8)
        after = np.zeros((ne, length), np.int16)
        bag = bag0.astype(np.int64).copy()
        for t in range(length):
            members = ((bag[:, None] >> np.arange(7)) & 1).astype(np.float64)
            u = rng.random(ne)[:, None] * members.sum(1, keepdims=True)
            p = (np.cumsum(members, 1) <= u).sum(1)
            rest = bag & ~(1 << p)
            bag = np.where(rest == 0, 127, rest)
            seq[:, t], after[:, t] = p, bag
        return seq, after

    def select_groups(model, rng):
        """Identical start selection to m5c_mc_lookahead.py (same rng call order)."""
        reps = []
        for line in open(os.path.join(M2, "boards.jsonl"), encoding="utf-8"):
            rws = json.loads(line)["rows"]  # rows only; the replay tag (usernames) is never read
            while rws and rws[-1] == 0:
                rws = rws[:-1]
            if len(rws) > 20 or any(v < 0 or v >= 1023 for v in rws):
                continue
            reps.append(rws + [0] * (20 - len(rws)))
        rep = np.unique(np.array(reps, np.int64), axis=0)
        rep_sel = np.sort(rng.choice(len(rep), min(SEL_STARTS, len(rep)), replace=False))
        groups = [("replay", rep[rep_sel], np.full(len(rep_sel), HOLD_EMPTY), np.full(len(rep_sel), 127))]
        root_np = np.load(os.path.join(M2, "m5b-pool-1000000-root.npy"))
        test_np = is_test(root_np)
        mn = heights_np(root_np).min(1)
        cand = np.nonzero(test_np & (mn >= 8))[0]
        hi = np.sort(rng.choice(cand, SEL_STARTS, replace=False))
        groups.append(("pool_high", root_np[hi], np.full(SEL_STARTS, HOLD_EMPTY), np.full(SEL_STARTS, 127)))
        ws = rng.choice(np.nonzero(test_np)[0], LATE_W, replace=False)
        spins, pieces, end, rec = play(model, root_np[ws], np.full(LATE_W, HOLD_EMPTY), np.full(LATE_W, 127),
                                       np.full(LATE_W, 99), LATE_LEN, rng, record=True)
        E = np.concatenate([r[0] for r in rec]); PC = np.concatenate([r[1] for r in rec])
        RW = np.concatenate([r[2] for r in rec]); HD = np.concatenate([r[3] for r in rec]); BG = np.concatenate([r[4] for r in rec])
        late = np.nonzero(PC >= LATE_MIN)[0]
        pick = []
        for w in rng.permutation(np.unique(E[late])):
            cands = late[E[late] == w]
            pick.append(rng.choice(cands))
        pick = np.array(pick)
        pick = pick[dedup(RW[pick], HD[pick], BG[pick])]
        pick = np.sort(rng.choice(pick, min(SEL_STARTS, len(pick)), replace=False))
        groups.append(("selfplay_late", RW[pick], HD[pick], BG[pick]))
        mc_rng = np.random.default_rng(1234)
        easy = np.sort(mc_rng.choice(np.nonzero(test_np)[0], 300, replace=False))
        groups.append(("pool_easy", root_np[easy], np.full(300, HOLD_EMPTY), np.full(300, 127)))
        return groups

    HASH_W = np.random.default_rng(7).integers(1, 2 ** 62, 22, dtype=np.uint64) | np.uint64(1)

    def group_argmax(root, score, n_root):
        out = np.full(n_root, -1, np.int64)
        if len(root):
            order = np.lexsort((-score, root))
            firsts = order[np.r_[0, np.nonzero(np.diff(root[order]))[0] + 1]]
            out[root[firsts]] = firsts
        return out

    @torch.no_grad()
    def draw_value(model, rows20, hold, g, qpre, B, crem2, owner2, nb, Bb):
        """Value of nb beam children = mean over the unknown piece n in B of the max over their children (owner2)
        of the net value with queue (qpre, n). Dead child = 0."""
        best = torch.zeros(nb * 7, device=dev)
        for k in range(0, len(rows20), 16384):
            sl = slice(k, k + 16384)
            r_, h_, g_, qp, b_, cr, ow = t_(rows20[sl], np.int16), t_(hold[sl]), t_(g[sl]), t_(qpre[sl]), t_(B[sl]), t_(crem2[sl]), t_(owner2[sl])
            cnt = POP[b_]
            rep = torch.repeat_interleave(torch.arange(len(r_), device=dev), cnt)
            j = torch.arange(len(rep), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rep]
            n = NTH[b_[rep], j]
            v = net_value(model, r_[rep], h_[rep], g_[rep], torch.cat([qp[rep], n[:, None]], 1))
            STAT["net_calls"] += len(rep)
            c = cr[rep]
            sc = torch.where(c <= 0, torch.ones(len(rep), device=dev), v.gather(1, (c - 1).clamp(0, MAXN - 1)[:, None]).squeeze(1))
            best.scatter_reduce_(0, ow[rep] * 7 + n, sc, "amax", include_self=True)
        return (best.view(nb, 7).sum(1) / POP[t_(Bb)].float()).cpu().numpy()

    def decide_q(model, rows, hold, rem, seqs, afters, mode, beam):
        """One decision for a block of roots. seqs/afters [R, 6] = positions pos..pos+5 (current + 5 known next).
        mode -1: m5c2 net, greedy (= d0 of m5c_mc_lookahead.py). mode -2: m5c2 net, same beam, one expectimax
        level over the UNKNOWN next piece (no-peek depth 1; --check-v2 2). mode 0: m5e net on the children with the queue
        seq[pos+1..pos+5]. mode 1: mode 0 beam, then one backup below each beam child (the unknown piece after
        seq[pos+5] is averaged over the bag set afters[:, 5], never looked at)."""
        R = len(rows)
        recs = np.zeros(R, REC)
        recs["rows"], recs["hold"], recs["bag"] = rows, hold, 1 << seqs[:, 0].astype(np.int64)
        owner, ch = run_expand(recs)
        STAT["expanded_states"] += R
        STAT["decisions"] += R
        tot = len(ch)
        best_score = np.zeros(R, np.float32)
        if tot == 0:
            return np.zeros(R, bool), None, best_score
        spin = ch["kind"] != 0
        crem = rem[owner] - spin.astype(np.int64)
        g1 = afters[owner, 0].astype(np.int64)
        if mode < 0:
            v = value_np(model, ch["rows"][:, :20], ch["hold"], g1)
        else:
            v = value_np(model, ch["rows"][:, :20], ch["hold"], g1, seqs[owner, 1:6])
        STAT["net_calls"] += tot
        score = np.where(crem <= 0, np.float32(1), v[np.arange(tot), np.clip(crem - 1, 0, MAXN - 1)]).astype(np.float32)
        if mode == 1 or mode == -2:
            sub = np.arange(tot)
            key = (ch["rows"][sub, :20].astype(np.uint64) * HASH_W[None, :20]).sum(1) + ch["hold"][sub].astype(np.uint64) * HASH_W[20] \
                + crem[sub].astype(np.uint64) * HASH_W[21]
            o = np.lexsort((key, owner))
            rs, ks = owner[o], key[o]
            uniq = np.r_[True, (rs[1:] != rs[:-1]) | (ks[1:] != ks[:-1])]
            sub = sub[o[uniq]]
            o = np.lexsort((-score[sub], owner[sub]))
            rs = owner[sub][o]
            rank = np.arange(len(rs)) - np.searchsorted(rs, rs, side="left")
            keep = sub[o[rank < beam]]
            val = np.full(tot, -1, np.float32)
            val[keep] = 1
            need = keep[crem[keep] > 0]
            if len(need) and mode == -2:
                # no-peek baseline with the m5c2 net: the next piece is NOT looked at; it is averaged over the bag
                # set after the current piece (expectimax depth 1 below the same beam)
                rt = owner[need]
                gset = afters[rt, 0].astype(np.int64)
                recs2 = np.zeros(len(need), REC)
                recs2["rows"], recs2["hold"], recs2["bag"] = ch["rows"][need], ch["hold"][need], gset
                owner2, gc = run_expand(recs2)
                STAT["expanded_states"] += len(need)
                drawn = gc["drawn"].astype(np.int64)
                crem2 = crem[need][owner2] - (gc["kind"] != 0).astype(np.int64)
                v2v = value_np(model, gc["rows"][:, :20], gc["hold"], bag_after_np(gset[owner2], drawn))
                STAT["net_calls"] += len(gc)
                sc = np.where(crem2 <= 0, np.float32(1), v2v[np.arange(len(gc)), np.clip(crem2 - 1, 0, MAXN - 1)]).astype(np.float32)
                bestd = np.zeros((len(need), 7), np.float32)
                np.maximum.at(bestd, (owner2, drawn), sc)
                val[need] = bestd.sum(1) / np.array(POP_L)[gset]
            elif len(need):
                rt = owner[need]
                recs2 = np.zeros(len(need), REC)
                recs2["rows"], recs2["hold"], recs2["bag"] = ch["rows"][need], ch["hold"][need], 1 << seqs[rt, 1].astype(np.int64)
                owner2, gc = run_expand(recs2)
                STAT["expanded_states"] += len(need)
                rt2 = rt[owner2]
                crem2 = crem[need][owner2] - (gc["kind"] != 0).astype(np.int64)
                val[need] = draw_value(model, gc["rows"][:, :20], gc["hold"], afters[rt2, 1], seqs[rt2, 2:6], afters[rt2, 5],
                                       crem2, owner2, len(need), afters[rt, 5])
            # ties (e.g. several children reach the target) are broken by the mode-0 score
            score = val + 1e-6 * score * (val >= 0)
        best = group_argmax(owner, score, R)
        has = best >= 0
        c = best[has]
        best_score[has] = np.minimum(score[c], 1)
        return has, (ch["rows"][c], ch["hold"][c].astype(np.int64), spin[c], ch["action"][c] != 1), best_score

    def play_q(model, rows0, hold0, tgt, cap, seq, after, mode, beam):
        NE = len(rows0)
        rows = np.zeros((NE, 40), np.uint16)
        rows[:, :20] = rows0.astype(np.uint16)
        hold = hold0.astype(np.int64).copy()
        spins = np.zeros(NE, np.int64); pieces = np.zeros(NE, np.int64); pos = np.zeros(NE, np.int64)
        end = np.zeros(NE, np.int8)
        first = np.zeros(NE, np.float32)  # value of the start decision = the displayed value for that queue
        ks = np.arange(6)
        while (end == 0).any():
            act_all = np.nonzero(end == 0)[0]
            for b in range(0, len(act_all), BLOCK):
                act = act_all[b:b + BLOCK]
                idx = pos[act, None] + ks[None, :]
                has, c, bs = decide_q(model, rows[act], hold[act], np.minimum(tgt[act] - spins[act], MAXN),
                                      seq[act[:, None], idx], after[act[:, None], idx], mode, beam)
                at0 = pos[act] == 0
                first[act[at0]] = bs[at0]
                end[act[~has]] = 2
                sel = act[has]
                if len(sel):
                    rows[sel], hold[sel] = c[0], c[1]
                    spins[sel] += c[2]
                    pieces[sel] += c[3]
                    pos[sel] += 1
                    end[sel[spins[sel] >= tgt[sel]]] = 1
                    end[sel[(spins[sel] < tgt[sel]) & (pieces[sel] >= cap)]] = 3
        return spins, pieces, end, first

    def ci95(x):
        return round(float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), 4)

    def rel(p):
        try:
            return os.path.relpath(p, ROOT)
        except ValueError:
            return os.path.basename(p)

    def main():
        v2 = load_v2(V2)
        model = load_q(MODEL)
        ref = json.load(open(REF, encoding="utf-8"))
        groups = select_groups(v2, np.random.default_rng(SEED))
        log("selection reproduced", [(g[0], len(g[1])) for g in groups])
        result = {"config": {"model": rel(MODEL), "v2": rel(V2), "ref": rel(REF),
                             "starts": STARTS, "episodes": EPIS, "cap": CAP, "seed": SEED, "modes": MODES, "beam": BEAM,
                             "note": "mode 0 = 1-ply greedy on the m5e net (current + 5 next used); mode 1 = beam + one backup "
                                     "(unknown 7th piece averaged); v2_d0 = m5c2 greedy re-run here; d0..d3 of the reference "
                                     "are read from ref (same starts and piece sequences)"},
                  "groups": {}}
        sub_rng = np.random.default_rng(SEED + 1)
        for gi, (name, r20, hd, bg) in enumerate(groups):
            r20, hd, bg = r20.astype(np.int64), np.asarray(hd, np.int64), np.asarray(bg, np.int64)
            sub = np.sort(sub_rng.choice(len(r20), min(STARTS, len(r20)), replace=False))
            if ONLY and name not in ONLY.split(","):
                continue
            rps = ref["per_start"][name]
            same_sub = rps["start_index_in_ref"] == sub.tolist()
            r20, hd, bg = r20[sub], hd[sub], bg[sub]
            pred_v2 = value_np(v2, r20, hd, bg).astype(np.float64)
            dmax = float(np.abs(pred_v2 - np.array(rps["pred"])).max()) if same_sub else None
            S = len(sub)
            res = {"starts": S, "episodes_per_start_per_n": EPIS,
                   "selection_check": {"same_start_subset_as_ref": bool(same_sub), "max_abs_v2_pred_diff_vs_ref": dmax}}
            log(name, "selection check", json.dumps(res["selection_check"]))
            tgt = np.repeat(np.array(TARGETS), S * EPIS)
            ep = np.tile(np.repeat(np.arange(S), EPIS), len(TARGETS))
            seq, after = gen_seq(bg[ep], SEQ_LEN, np.random.default_rng([SEED, 77, gi]))
            ref_ep = ref["groups"][name]["episodes_per_start_per_n"]
            res["ref_episodes"] = ref_ep
            refp = {d: np.array(rps[f"played_d{d}"]) for d in (0, 1, 2, 3) if f"played_d{d}" in rps}
            runs = ([("v2_d0", v2, -1)] if CHECK_V2 else []) + ([("v2_nopeek1", v2, -2)] if CHECK_V2 >= 2 else []) + [(f"m5e_mode{m}", model, m) for m in MODES]
            for label, mdl, mode in runs:
                t0 = time.time()
                st0 = dict(STAT)
                spins, pieces, end, first = play_q(mdl, r20[ep], hd[ep], tgt, CAP, seq, after, mode, BEAM)
                ev = np.stack([(spins[tgt == n] >= n).reshape(S, EPIS).mean(1) for n in TARGETS], 1)
                pv = np.stack([first[tgt == n].reshape(S, EPIS).mean(1) for n in TARGETS], 1).astype(np.float64)
                dec = STAT["decisions"] - st0["decisions"]
                dres = {"minutes": round((time.time() - t0) / 60, 2), "decisions": dec,
                        "net_calls_per_decision": round((STAT["net_calls"] - st0["net_calls"]) / max(dec, 1), 1),
                        "expanded_states_per_decision": round((STAT["expanded_states"] - st0["expanded_states"]) / max(dec, 1), 2)}
                for j, n in enumerate(TARGETS):
                    m = tgt == n
                    g = pv[:, j] - ev[:, j]
                    e = {"pred_mean": round(float(pv[:, j].mean()), 4), "played_mean": round(float(ev[:, j].mean()), 4),
                         "played_ci95": ci95(ev[:, j]), "pred_minus_played": round(float(g.mean()), 4), "pred_minus_played_ci95": ci95(g),
                         "end_target_dead_cap": [int(((end == k) & m).sum()) for k in (1, 2, 3)],
                         "pieces_mean": round(float(pieces[m].mean()), 2), "v2_pred_mean": round(float(pred_v2[:, j].mean()), 4)}
                    for d, rp in refp.items():
                        e[f"ref_d{d}_played"] = round(float(rp[:, j].mean()), 4)
                        e[f"played_minus_ref_d{d}"] = round(float((ev[:, j] - rp[:, j]).mean()), 4)
                        e[f"played_minus_ref_d{d}_ci95"] = ci95(ev[:, j] - rp[:, j])
                        e[f"pred_minus_ref_d{d}"] = round(float((pv[:, j] - rp[:, j]).mean()), 4)
                        e[f"pred_minus_ref_d{d}_ci95"] = ci95(pv[:, j] - rp[:, j])
                    dres[f"P{n}"] = e
                res[label] = dres
                log(name, label, " ".join(f"P{n} pred {dres[f'P{n}']['pred_mean']:.3f} played {dres[f'P{n}']['played_mean']:.3f}" for n in TARGETS),
                    f"({dres['minutes']} min, {dres['net_calls_per_decision']} net calls/decision)")
                result["groups"][name] = res
                json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
        result["minutes"] = round((time.time() - t_start) / 60, 2)
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
        log("done", OUTJ)

    try:
        main()
    finally:
        for f in (TMP_IN, TMP_OUT):
            if os.path.exists(f):
                os.remove(f)
