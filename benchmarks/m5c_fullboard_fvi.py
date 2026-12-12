"""M5c: fitted value iteration on FULL boards with a pool that grows with self-play (research doc §10.10b).

Usage: <venv python> m5c_fullboard_fvi.py <work dir> <out.json> [--steps N] [--minutes M] [--sync K] [--walk-every K]
                                          [--walkers W] [--walk-len L] [--eps E] [--new-cap C] [--batch B]
                                          [--mc-every K] [--mc-starts S] [--mc-episodes E] [--mc-cap C]
                                          [--seed S] [--threads T] [--mc-only <model.pt>]

Why: m5b (m5b_fullboard_fvi.py) trained only on 1M sampled boards. Children of those boards were valued by the
network but never trained on, and near-dead-end boards were missing, so the max over children was unanchored
and the iteration collapsed to ~1 (MC with the greedy policy: P1 0.43, P2 0.089, P3 0.011).

Fix:
  * Base pool = the cached m5b pool (<work dir>/m5b-pool-1000000-*.npy, same rules, same 10% test split by shape).
  * Every `walk-every` steps, W persistent self-play walkers play `walk-len` pieces each, epsilon-greedy on the
    current network (r = T-spins still needed, score P_{r-1}(child) for a T-spin child, P_r otherwise). Walkers
    restart from a random train board (base or visited) at a dead end or when r reaches 0. Every board a walker
    moves to, plus one random sibling child with probability 0.5, is expanded once with `EdgeVerify
    fullboard-expand` (hold 7, bag 127 -> full per-piece move lists) and appended to the pool. So the children
    the greedy max actually selects, and the boards near dead ends, become training states.
    Dead ends: a board whose drawn piece has no move gets backup 0 exactly; such boards are in the pool now.
  * Training batches: half base train boards, half visited boards (when present); hold/bag uniform.
    Visited boards whose pilot shape is a test shape are kept in the pool (as children) but never trained on.
  * Every `mc-every` steps (and at the end): MC check on held-out test-shape starts (hold empty, bag 127).
    Separate greedy runs per target n = 1, 2, 3 (policy greedy on P_{n - done}); empirical P_n = fraction of the
    target-n episodes reaching n T-spins. Same expansion and rules as m5b_mc_check.py. MC is a lower bound
    (the greedy policy is not optimal), predicted >= empirical is expected.
Model: encoding A only (m5b A: hand features + relative window), 1024 x 4 MLP, BCE on P_1..P_5.
"""
import copy
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

args = sys.argv[1:]


def opt_arg(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


WORK, OUTJ = args[0], args[1]
STEPS, MINUTES, SYNC = opt_arg("--steps", 40_000), opt_arg("--minutes", 175.0), opt_arg("--sync", 2000)
WALK_EVERY, WALKERS, WALK_LEN, EPS = opt_arg("--walk-every", 2000), opt_arg("--walkers", 2048), opt_arg("--walk-len", 30), opt_arg("--eps", 0.1)
NEW_CAP, BATCH, SEED = opt_arg("--new-cap", 2_000_000), opt_arg("--batch", 4096), opt_arg("--seed", 0)
MC_EVERY, MC_STARTS, MC_EPIS, MC_CAP = opt_arg("--mc-every", 10_000), opt_arg("--mc-starts", 300), opt_arg("--mc-episodes", 32), opt_arg("--mc-cap", 300)
THREADS = opt_arg("--threads", 8)
MC_ONLY = opt_arg("--mc-only", "")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN, HOLD_EMPTY, CEIL = 5, 7, 20
torch.set_num_threads(THREADS)
torch.backends.cuda.matmul.allow_tf32 = True
dev = torch.device("cuda")
t_start = time.time()
result = {"config": {k: v for k, v in (("steps", STEPS), ("minutes", MINUTES), ("sync", SYNC), ("walk_every", WALK_EVERY),
                                       ("walkers", WALKERS), ("walk_len", WALK_LEN), ("eps", EPS), ("new_cap", NEW_CAP),
                                       ("batch", BATCH), ("seed", SEED), ("mc_every", MC_EVERY), ("mc_starts", MC_STARTS),
                                       ("mc_episodes", MC_EPIS), ("mc_cap", MC_CAP), ("threads", THREADS), ("mc_only", MC_ONLY))}}


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


def save():
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88
TMP_IN, TMP_OUT = os.path.join(WORK, "m5c-expand-in.bin"), os.path.join(WORK, "m5c-expand-out.bin")


def run_expand(recs):
    """fullboard-expand on structured REC records; returns (owner index per child, child records)."""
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


# ---------------- shape split (identical to m5b) ----------------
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
    """64-bit hash of [N,20] int16 rows (dedup key)."""
    w = np.ascontiguousarray(rows.astype(np.int16)).view(np.uint64)  # N x 5
    k = np.zeros(len(rows), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(w.shape[1]):
            k = (k ^ w[:, j]) * np.uint64(0x9E3779B97F4A7C15)
            k ^= k >> np.uint64(31)
    return k


# ---------------- encoding A + model (identical to m5b) ----------------
BITS = torch.arange(10, device=dev)
YS = torch.arange(1, 21, device=dev)


def hold_bag(hold, bag):
    bits = ((bag[:, None] >> torch.arange(7, device=dev)) & 1).float()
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


class MLP(nn.Module):
    def __init__(self, d, width=1024, depth=4):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers.append(nn.Linear(d, MAXN))
        self.net = nn.Sequential(*layers)

    def forward(self, rows, hold, bag):
        return self.net(feat_a(rows, hold, bag))


NF = feat_a(torch.zeros(2, 20, dtype=torch.int16, device=dev), torch.zeros(2, dtype=torch.long, device=dev),
            torch.ones(2, dtype=torch.long, device=dev)).shape[1]


@torch.no_grad()
def net_value(model, rows, hold, bag):
    out = torch.empty(len(rows), MAXN, device=dev)
    for k in range(0, len(rows), 65536):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[k:k + 65536] = torch.sigmoid(model(rows[k:k + 65536], hold[k:k + 65536], bag[k:k + 65536]).float())
    return out


# ---------------- base pool (held-out starts need only the roots) ----------------
root_np = np.load(os.path.join(WORK, "m5b-pool-1000000-root.npy"))
N0 = len(root_np)
test_np = is_test(root_np)
mc_rng = np.random.default_rng(1234)
MC_START_B = np.sort(mc_rng.choice(np.nonzero(test_np)[0], MC_STARTS, replace=False))


def mc_check(model, label):
    """Greedy MC from the held-out starts, separate runs per target n = 1..3 (see header)."""
    t0 = time.time()
    model.eval()
    rng = np.random.default_rng(4242)
    start_rows = root_np[MC_START_B].astype(np.uint16)
    pred = net_value(model, torch.from_numpy(start_rows.astype(np.int16)).to(dev), torch.full((MC_STARTS,), HOLD_EMPTY, device=dev),
                     torch.full((MC_STARTS,), 127, device=dev)).cpu().numpy()
    targets = (1, 2, 3)
    NE = MC_STARTS * MC_EPIS * len(targets)
    tgt = np.repeat(np.array(targets), MC_STARTS * MC_EPIS)
    ep_start = np.tile(np.repeat(np.arange(MC_STARTS), MC_EPIS), len(targets))
    rows = np.zeros((NE, 40), np.uint16)
    rows[:, :20] = start_rows[ep_start]
    hold = np.full(NE, HOLD_EMPTY, np.int64)
    bag = np.full(NE, 127, np.int64)
    spins = np.zeros(NE, np.int64)
    pieces = np.zeros(NE, np.int64)
    end = np.zeros(NE, np.int8)  # 0 running, 1 target, 2 dead end, 3 cap
    traj_v, traj_ok_ep, traj_r = [], [], []
    while (end == 0).any():
        act = np.nonzero(end == 0)[0]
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
        v = net_value(model, torch.from_numpy(ch["rows"][:, :20].astype(np.int16)).to(dev), torch.from_numpy(ch["hold"].astype(np.int64)).to(dev),
                      torch.from_numpy(nbag[owner]).to(dev)).cpu().numpy()
        spin = ch["kind"] != 0
        rr = (tgt[act] - spins[act])[owner] - spin.astype(np.int64)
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
        traj_v.append(score[c]); traj_ok_ep.append(sel); traj_r.append(rr[c])
        end[sel[spins[sel] >= tgt[sel]]] = 1
        end[sel[(spins[sel] < tgt[sel]) & (pieces[sel] >= MC_CAP)]] = 3
    res = {"label": label, "starts": MC_STARTS, "episodes_per_start_per_target": MC_EPIS}
    for n in targets:
        m = tgt == n
        ev = (spins[m] >= n).reshape(MC_STARTS, MC_EPIS).mean(1)
        pv = pred[:, n - 1]
        d = pv - ev
        res[f"P{n}"] = {"pred_mean": round(float(pv.mean()), 4), "emp_mean": round(float(ev.mean()), 4),
                        "emp_ci95": round(float(1.96 * ev.std(ddof=1) / np.sqrt(MC_STARTS)), 4),
                        "gap_mean": round(float(d.mean()), 4), "gap_ci95": round(float(1.96 * d.std(ddof=1) / np.sqrt(MC_STARTS)), 4),
                        "corr": round(float(np.corrcoef(pv, ev)[0, 1]), 3) if pv.std() > 0 and ev.std() > 0 else None,
                        "end_target_dead_cap": [int(((end == k) & m).sum()) for k in (1, 2, 3)],
                        "pieces_mean": round(float(pieces[m].mean()), 2)}
    te, tv, tr = np.concatenate(traj_ok_ep), np.concatenate(traj_v), np.concatenate(traj_r)
    inner = tr > 0
    ok = (spins[te] >= tgt[te]).astype(np.float64)
    res["trajectory_children"] = {"count": int(inner.sum()), "pred": round(float(tv[inner].mean()), 4), "emp": round(float(ok[inner].mean()), 4)}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    log("MC", json.dumps(res))
    return res


if MC_ONLY:
    sd = torch.load(MC_ONLY, map_location=dev)
    m_ = MLP(sd["net.0.weight"].shape[1]).to(dev)
    m_.load_state_dict(sd)
    result["mc_only"] = mc_check(m_, os.path.basename(MC_ONLY))
    save()
    for f in (TMP_IN, TMP_OUT):
        if os.path.exists(f):
            os.remove(f)
    sys.exit(0)

# ---------------- growable GPU pool ----------------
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
index_of = dict(zip(hash_np.tolist()[::-1], range(N0 - 1, -1, -1)))  # first index wins for duplicate boards
TRAIN_BASE = torch.from_numpy(np.nonzero(~test_np)[0]).to(dev)
visited_train = []  # pool indices of visited (added) boards with a train shape
VISITED_T = torch.zeros(0, dtype=torch.long, device=dev)
POP = torch.tensor([bin(i).count("1") for i in range(128)], device=dev)
result["base_pool"] = {"boards": N0, "moves": M0, "test_boards": int(test_np.sum()), "spin_moves": int(len(spin_idx_np)), "distinct_boards": len(index_of)}
log("base pool", json.dumps(result["base_pool"]), f"gpu alloc {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB")


def add_boards(rows20):
    """Expands new boards (hold 7, bag 127) and appends them with their per-piece move lists. Returns their pool
    indices (or -1 where the capacity is exhausted)."""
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
    tr = idx[~is_test(rows20[:room])]
    visited_train.extend(tr.tolist())
    VISITED_T = torch.tensor(visited_train, dtype=torch.long, device=dev)
    return np.concatenate([idx, np.full(k - room, -1, np.int64)])


def successors(bi, hold, bag):
    """Children of states (board bi, hold, bag) under BagValue full hold (identical to m5b)."""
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
def backup(model, bi, hold, bag, chunk=8192):
    out = torch.empty(len(bi), MAXN, device=dev)
    for k in range(0, len(bi), chunk):
        b_, h_, g_ = bi[k:k + chunk], hold[k:k + chunk], bag[k:k + chunk]
        r, p, rows, ch, cb, spin = successors(b_, h_, g_)
        prob = torch.zeros(len(b_), 7, device=dev)
        for q in range(7):
            prob[:, q] = ((g_ >> q) & 1).float() / POP[g_].float()
        v = net_value(model, rows, ch, cb)
        full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
        cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])
        best = torch.zeros(len(b_) * 7, MAXN, device=dev)
        best.scatter_reduce_(0, (r * 7 + p)[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
        out[k:k + chunk] = (best.view(len(b_), 7, MAXN) * prob[:, :, None]).sum(1)
    return out


# ---------------- self-play walkers ----------------
gw = np.random.default_rng(700 + SEED)
walk = {"b": None, "hold": None, "bag": None, "r": None}
walk_stats = {"phases": 0, "moves": 0, "dead_ends": 0, "completed": 0, "added": 0, "added_test_shape": 0, "added_siblings": 0, "cap_hit": 0}


def walker_reset(sel):
    nv = len(visited_train)
    base = TRAIN_BASE.cpu().numpy() if not hasattr(walker_reset, "tb") else walker_reset.tb
    walker_reset.tb = base
    from_v = (gw.random(len(sel)) < 0.5) & (nv > 0)
    b = base[gw.integers(0, len(base), len(sel))]
    if nv:
        vb = np.asarray(visited_train)[gw.integers(0, nv, len(sel))]
        b = np.where(from_v, vb, b)
    walk["b"][sel] = b
    walk["hold"][sel] = gw.integers(0, 8, len(sel))
    walk["bag"][sel] = gw.integers(1, 128, len(sel))
    walk["r"][sel] = gw.integers(1, 5, len(sel))


def lookup_or_add(rows20):
    """Pool index for each board (int16 [K,20]); new boards are expanded and appended (deduplicated)."""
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
        n_ok = int((got >= 0).sum())
        walk_stats["added"] += n_ok
        walk_stats["cap_hit"] += int((got < 0).sum())
        walk_stats["added_test_shape"] += int(is_test(rows20[new[first]])[got >= 0].sum())
    return idx


@torch.no_grad()
def walk_phase(model):
    model.eval()
    if walk["b"] is None:
        for k in walk:
            walk[k] = np.zeros(WALKERS, np.int64)
        walker_reset(np.arange(WALKERS))
    t0 = time.time()
    for _ in range(WALK_LEN):
        bag = walk["bag"]
        members = ((bag[:, None] >> np.arange(7)) & 1).astype(np.float64)
        u = gw.random(WALKERS)[:, None] * members.sum(1, keepdims=True)
        p = (np.cumsum(members, 1) <= u).sum(1)
        rest = bag & ~(1 << p)
        nbag = np.where(rest == 0, 127, rest)
        bi_t = torch.from_numpy(walk["b"]).to(dev)
        r, _, rows, ch, _, spin = successors(bi_t, torch.from_numpy(walk["hold"]).to(dev), torch.from_numpy(1 << p).to(dev))
        r_np = r.cpu().numpy()
        cnt = np.bincount(r_np, minlength=WALKERS)
        v = net_value(model, rows, ch, torch.from_numpy(nbag).to(dev)[r])
        need = torch.from_numpy(walk["r"]).to(dev)[r] - spin.long()
        score = torch.cat([torch.ones(len(v), 1, device=dev), v], 1).gather(1, need[:, None]).squeeze(1).cpu().numpy()
        tot = len(r_np)
        order = np.lexsort((-score, r_np))
        firsts = order[np.r_[0, np.nonzero(np.diff(r_np[order]))[0] + 1]] if tot else np.zeros(0, np.int64)
        has = cnt > 0
        start = np.cumsum(cnt) - cnt
        choice = np.full(WALKERS, -1, np.int64)
        choice[has] = firsts
        rnd = has & (gw.random(WALKERS) < EPS)
        choice[rnd] = start[rnd] + gw.integers(0, np.maximum(cnt[rnd], 1))
        sib = has & (gw.random(WALKERS) < 0.5)
        sib_c = start[sib] + gw.integers(0, np.maximum(cnt[sib], 1))
        rows_np = rows.cpu().numpy()
        spin_np, ch_np = spin.cpu().numpy(), ch.cpu().numpy()
        mv = np.nonzero(has)[0]
        c = choice[mv]
        idx = lookup_or_add(np.concatenate([rows_np[c], rows_np[sib_c]]))
        walk_stats["added_siblings"] += 0  # counted inside `added`
        idx_c = idx[:len(c)]
        ok = idx_c >= 0
        walk_stats["moves"] += int(ok.sum())
        dead = np.nonzero(~has)[0]
        walk_stats["dead_ends"] += len(dead)
        walk["b"][mv[ok]] = idx_c[ok]
        walk["hold"][mv[ok]] = ch_np[c[ok]]
        walk["bag"][mv[ok]] = nbag[mv[ok]]
        walk["r"][mv[ok]] -= spin_np[c[ok]].astype(np.int64)
        done = mv[ok][walk["r"][mv[ok]] <= 0]
        walk_stats["completed"] += len(done)
        reset = np.concatenate([dead, done, mv[~ok]])
        if len(reset):
            walker_reset(reset)
    walk_stats["phases"] += 1
    return round(time.time() - t0, 1)


# ---------------- training ----------------
torch.manual_seed(SEED)
model = MLP(NF).to(dev)
target = copy.deepcopy(model).eval()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
mdir = os.path.join(WORK, "m5c-models")
os.makedirs(mdir, exist_ok=True)
gtr = torch.Generator(device=dev); gtr.manual_seed(100 + SEED)
curve, mcs = [], []
result["curve"], result["mc"] = curve, mcs


def sample_batch(n):
    nv = len(VISITED_T)
    nb = n if nv == 0 else n // 2
    bi = TRAIN_BASE[torch.randint(0, len(TRAIN_BASE), (nb,), device=dev, generator=gtr)]
    if nv:
        bi = torch.cat([bi, VISITED_T[torch.randint(0, nv, (n - nb,), device=dev, generator=gtr)]])
    return bi, torch.randint(0, 8, (n,), device=dev, generator=gtr), torch.randint(1, 128, (n,), device=dev, generator=gtr)


def probe(step):
    model.eval()
    row = {"step": step, "minutes": round((time.time() - t_start) / 60, 1), "pool_boards": pool["n"], "pool_moves": pool["m"],
           "visited_train": len(visited_train), "walk": dict(walk_stats)}
    g = torch.Generator(device=dev); g.manual_seed(5)
    for label, src in (("base", TRAIN_BASE), ("visited", VISITED_T)):
        if len(src) == 0:
            continue
        bi = src[torch.randint(0, len(src), (8192,), device=dev, generator=g)]
        hold, bag = torch.randint(0, 8, (8192,), device=dev, generator=g), torch.randint(1, 128, (8192,), device=dev, generator=g)
        pv = net_value(model, ROOT_ROWS[bi], hold, bag)
        bk = backup(model, bi, hold, bag)
        row[f"{label}_mean"] = [round(x, 4) for x in pv.mean(0).tolist()]
        row[f"{label}_residual"] = [round(x, 5) for x in (pv - bk).abs().mean(0).tolist()]
    row["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    curve.append(row)
    log(json.dumps(row))
    model.train()


deadline = t_start + MINUTES * 60
t0 = time.time()
s = 0
for s in range(STEPS):
    if s % SYNC == 0:
        target.load_state_dict(model.state_dict())
    if s % WALK_EVERY == 0:
        sec = walk_phase(model)
        log(f"walk phase at step {s}: {sec}s, pool {pool['n']} boards / {pool['m']} moves, visited train {len(visited_train)}, {json.dumps(walk_stats)}")
        model.train()
    if s % MC_EVERY == 0 and s > 0:
        probe(s)
        mcs.append(dict(step=s, **mc_check(model, f"step{s}")))
        torch.save(model.state_dict(), os.path.join(mdir, f"A_m5c_s{s}_seed{SEED}.pt"))
        model.train()
        save()
    elif s % 2000 == 0:
        probe(s)
        save()
    if time.time() > deadline - 12 * 60:
        log(f"time budget reached at step {s}")
        break
    lr = 1e-3 * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / STEPS)) + 1e-6
    bi, hold, bag = sample_batch(BATCH)
    y = backup(target, bi, hold, bag, chunk=BATCH)
    for pg in opt.param_groups:
        pg["lr"] = lr
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ROOT_ROWS[bi], hold, bag).float()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if s == 199:
        torch.cuda.synchronize()
        log(f"200 steps in {time.time() - t0:.0f}s (incl. first walk phase)")
final_step = s + 1 if s == STEPS - 1 else s
result["final_step"] = final_step
probe(final_step)
torch.save(model.state_dict(), os.path.join(mdir, f"A_m5c_final_seed{SEED}.pt"))
mcs.append(dict(step=final_step, **mc_check(model, "final")))
result["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
result["total_minutes"] = round((time.time() - t_start) / 60, 1)
save()
for f in (TMP_IN, TMP_OUT):
    if os.path.exists(f):
        os.remove(f)
log("done")
