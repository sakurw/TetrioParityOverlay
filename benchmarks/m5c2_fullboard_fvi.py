"""M5c2: m5c (m5c_fullboard_fvi.py, research doc §10.10c) with the review fixes.

Usage: <venv python> m5c2_fullboard_fvi.py <work dir> <out.json> [--tmp DIR] [--models DIR] [--resume model.pt]
                     [--steps N] [--minutes M] [--reserve M] [--sync K] [--lr LR] [--warmup K] [--pre-walks K]
                     [--walk-every K] [--walkers W] [--walk-len L] [--eps E] [--new-cap C] [--batch B]
                     [--probe-every K] [--mc-every K] [--mc-starts S] [--mc-episodes E] [--mc-cap C]
                     [--fresh-starts S] [--fresh-seed S] [--calib-states K] [--seed S] [--threads T]
                     [--eval-model model.pt]   (eval only: rebuild the fresh set of the run with --resume/--seed,
                                                then evaluate model.pt on it; writes no model)

Changes from m5c (review §10.10c):
  1. More Bellman iterations: target sync every `sync` (1000) steps, constant LR after a linear warmup, optional
     resume from the m5c model, run until `minutes - reserve`. Every `probe-every` steps: P1..P5 pred means on a FIXED
     sample of base and visited train states (+ 1-ply residual) and the max change vs the previous probe.
     Since the m5c visited pool is not saved, `pre-walks` walk phases regrow it before training.
  2. Walker fix: successors() orders children by drawn piece / block / walker, so the eps-random move and the
     sibling are now drawn from the walker's own children (stable argsort by walker), asserted.
  3. Final report on a FRESH held-out start set (other seed, disjoint from the m5c MC starts): half base test-shape
     boards, half visited test-shape boards; hold uniform in 0..7 (7 = empty), bag uniform in 1..127 (mid-bag).
     Per-target greedy MC for n = 1..5. The in-training checks keep the m5c start set, now for n = 1..5.
  4. Calibration not relying on greedy ranking: on random test-shape states, net P_n vs a 1-ply backup from the net
     (Bellman residual) and, on the fresh set, vs MC with the net policy. Gate per n: mean |residual| < 0.02 and
     MC <= pred within the 95% CI (MC is a lower bound for the greedy policy).
     REVISED gate (coordinator, layer diagnosis 2026-12-14): a flat ~0.5 layer is nearly self-consistent, so the
     residual is reported but NOT gating. Gate per n = convergence (|change of the P_n mean| < 0.01 on both fixed
     probe sets over the last probe interval, which must span >= 5 target syncs) AND MC <= pred within the CI.
     Default sync is 250 (each frozen target is fitted in < 500 steps).
  Temp files are per process (pid in the name) in `--tmp`.
--- m5c header follows ---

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
STEPS, MINUTES, SYNC = opt_arg("--steps", 1_000_000), opt_arg("--minutes", 150.0), opt_arg("--sync", 250)
RESERVE, LR, WARMUP, PRE_WALKS = opt_arg("--reserve", 22.0), opt_arg("--lr", 3e-4), opt_arg("--warmup", 500), opt_arg("--pre-walks", 6)
WALK_EVERY, WALKERS, WALK_LEN, EPS = opt_arg("--walk-every", 2000), opt_arg("--walkers", 2048), opt_arg("--walk-len", 30), opt_arg("--eps", 0.1)
NEW_CAP, BATCH, SEED = opt_arg("--new-cap", 2_000_000), opt_arg("--batch", 4096), opt_arg("--seed", 0)
PROBE_EVERY = opt_arg("--probe-every", 2500)
MC_EVERY, MC_STARTS, MC_EPIS, MC_CAP = opt_arg("--mc-every", 10_000), opt_arg("--mc-starts", 300), opt_arg("--mc-episodes", 32), opt_arg("--mc-cap", 300)
FRESH_STARTS, FRESH_SEED, CALIB_STATES = opt_arg("--fresh-starts", 600), opt_arg("--fresh-seed", 98765), opt_arg("--calib-states", 8192)
THREADS = opt_arg("--threads", 6)
RESUME = opt_arg("--resume", "")
EVAL_MODEL = opt_arg("--eval-model", "")  # eval only (no training): see the block before the training loop
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMPD = opt_arg("--tmp", os.path.join(WORK, "m5c2-tmp"))
MDIR = opt_arg("--models", os.path.join(ROOT, "benchmarks", "results", "m2", "m5c2-models"))
os.makedirs(TMPD, exist_ok=True)
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN, HOLD_EMPTY, CEIL = 5, 7, 20
torch.set_num_threads(THREADS)
torch.backends.cuda.matmul.allow_tf32 = True
dev = torch.device("cuda")
t_start = time.time()
result = {"config": {k: v for k, v in (("steps", STEPS), ("minutes", MINUTES), ("sync", SYNC), ("walk_every", WALK_EVERY),
                                       ("walkers", WALKERS), ("walk_len", WALK_LEN), ("eps", EPS), ("new_cap", NEW_CAP),
                                       ("batch", BATCH), ("seed", SEED), ("mc_every", MC_EVERY), ("mc_starts", MC_STARTS),
                                       ("mc_episodes", MC_EPIS), ("mc_cap", MC_CAP), ("threads", THREADS), ("resume", RESUME),
                                       ("reserve", RESERVE), ("lr", LR), ("warmup", WARMUP), ("pre_walks", PRE_WALKS),
                                       ("probe_every", PROBE_EVERY), ("fresh_starts", FRESH_STARTS), ("fresh_seed", FRESH_SEED),
                                       ("calib_states", CALIB_STATES))}}


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


def save():
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88
TMP_IN, TMP_OUT = os.path.join(TMPD, f"m5c2-expand-in-{os.getpid()}.bin"), os.path.join(TMPD, f"m5c2-expand-out-{os.getpid()}.bin")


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
MC_START_B = np.sort(mc_rng.choice(np.nonzero(test_np)[0], MC_STARTS, replace=False))  # m5c start set (in-training checks)


def mc_check(model, label, start_rows, start_hold, start_bag, targets=(1, 2, 3, 4, 5), seed=4242, groups=None):
    """Greedy MC from given start states (rows uint16 [S,20], hold, bag), separate runs per target n (see header).
    Returns (summary dict, pred [S,MAXN], emp [S,len(targets)])."""
    t0 = time.time()
    model.eval()
    rng = np.random.default_rng(seed)
    S = len(start_rows)
    start_rows = start_rows.astype(np.uint16)
    pred = net_value(model, torch.from_numpy(start_rows.astype(np.int16)).to(dev), torch.from_numpy(start_hold.astype(np.int64)).to(dev),
                     torch.from_numpy(start_bag.astype(np.int64)).to(dev)).cpu().numpy()
    NE = S * MC_EPIS * len(targets)
    tgt = np.repeat(np.array(targets), S * MC_EPIS)
    ep_start = np.tile(np.repeat(np.arange(S), MC_EPIS), len(targets))
    rows = np.zeros((NE, 40), np.uint16)
    rows[:, :20] = start_rows[ep_start]
    hold = start_hold.astype(np.int64)[ep_start].copy()
    bag = start_bag.astype(np.int64)[ep_start].copy()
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
        assert (owner[c] == np.nonzero(has)[0]).all()
        rows[sel] = ch["rows"][c]
        hold[sel] = ch["hold"][c]
        bag[sel] = nbag[has]
        spins[sel] += spin[c]
        pieces[sel] += (ch["action"][c] != 1)
        traj_v.append(score[c]); traj_ok_ep.append(sel); traj_r.append(rr[c])
        end[sel[spins[sel] >= tgt[sel]]] = 1
        end[sel[(spins[sel] < tgt[sel]) & (pieces[sel] >= MC_CAP)]] = 3
    emp = np.stack([(spins[tgt == n] >= n).reshape(S, MC_EPIS).mean(1) for n in targets], 1)
    res = {"label": label, "starts": S, "episodes_per_start_per_target": MC_EPIS}

    def stats(n, ev, pv):
        d = pv - ev
        k = len(ev)
        return {"pred_mean": round(float(pv.mean()), 4), "emp_mean": round(float(ev.mean()), 4),
                "emp_ci95": round(float(1.96 * ev.std(ddof=1) / np.sqrt(k)), 4) if k > 1 else None,
                "gap_mean": round(float(d.mean()), 4), "gap_ci95": round(float(1.96 * d.std(ddof=1) / np.sqrt(k)), 4) if k > 1 else None,
                "corr": round(float(np.corrcoef(pv, ev)[0, 1]), 3) if k > 1 and pv.std() > 0 and ev.std() > 0 else None}

    for j, n in enumerate(targets):
        m = tgt == n
        res[f"P{n}"] = dict(stats(n, emp[:, j], pred[:, n - 1]), end_target_dead_cap=[int(((end == k) & m).sum()) for k in (1, 2, 3)],
                            pieces_mean=round(float(pieces[m].mean()), 2))
    if groups is not None:
        res["groups"] = {}
        for gname, gm in groups.items():
            if gm.sum() > 1:
                res["groups"][gname] = {"starts": int(gm.sum()), **{f"P{n}": stats(n, emp[gm, j], pred[gm, n - 1]) for j, n in enumerate(targets)}}
    te, tv, tr = np.concatenate(traj_ok_ep), np.concatenate(traj_v), np.concatenate(traj_r)
    inner = tr > 0
    ok = (spins[te] >= tgt[te]).astype(np.float64)
    res["trajectory_children"] = {"count": int(inner.sum()), "pred": round(float(tv[inner].mean()), 4), "emp": round(float(ok[inner].mean()), 4)}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    log("MC", json.dumps(res))
    return res, pred, emp


def mc_check_m5c_set(model, label):
    rows_ = root_np[MC_START_B]
    return mc_check(model, label, rows_, np.full(MC_STARTS, HOLD_EMPTY), np.full(MC_STARTS, 127))[0]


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
visited_test = []  # pool indices of visited (added) boards with a test shape (never trained on)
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
    it = is_test(rows20[:room])
    visited_train.extend(idx[~it].tolist())
    visited_test.extend(idx[it].tolist())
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
        # FIX (review 3): children are ordered by drawn piece / block / walker, not contiguous per walker.
        # Index the walker's own children through a stable sort by walker.
        srt = np.argsort(r_np, kind="stable")
        start = np.cumsum(cnt) - cnt
        choice = np.full(WALKERS, -1, np.int64)
        choice[has] = firsts
        rnd = has & (gw.random(WALKERS) < EPS)
        choice[rnd] = srt[start[rnd] + gw.integers(0, np.maximum(cnt[rnd], 1))]
        sib = has & (gw.random(WALKERS) < 0.5)
        sib_c = srt[start[sib] + gw.integers(0, np.maximum(cnt[sib], 1))]
        assert (r_np[choice[has]] == np.nonzero(has)[0]).all() and (r_np[sib_c] == np.nonzero(sib)[0]).all()
        walk_stats["eps_moves"] = walk_stats.get("eps_moves", 0) + int(rnd.sum())
        walk_stats["siblings"] = walk_stats.get("siblings", 0) + int(sib.sum())
        old_c = start[sib] + gw.integers(0, np.maximum(cnt[sib], 1))  # m5c indexing, for the record only
        walk_stats["m5c_index_wrong_walker"] = walk_stats.get("m5c_index_wrong_walker", 0) + int((r_np[np.minimum(old_c, tot - 1)] != np.nonzero(sib)[0]).sum())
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
if RESUME:
    model.load_state_dict(torch.load(RESUME, map_location=dev))
    log(f"resumed from {RESUME}")
target = copy.deepcopy(model).eval()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
os.makedirs(MDIR, exist_ok=True)
gtr = torch.Generator(device=dev); gtr.manual_seed(100 + SEED)
curve, mcs = [], []
result["curve"], result["mc_m5c_set"] = curve, mcs


def sample_batch(n):
    nv = len(VISITED_T)
    nb = n if nv == 0 else n // 2
    bi = TRAIN_BASE[torch.randint(0, len(TRAIN_BASE), (nb,), device=dev, generator=gtr)]
    if nv:
        bi = torch.cat([bi, VISITED_T[torch.randint(0, nv, (n - nb,), device=dev, generator=gtr)]])
    return bi, torch.randint(0, 8, (n,), device=dev, generator=gtr), torch.randint(1, 128, (n,), device=dev, generator=gtr)


# Regrow the visited pool with the starting model before training (the m5c visited pool was not saved).
for k in range(PRE_WALKS):
    sec = walk_phase(model)
    log(f"pre-walk {k}: {sec}s, pool {pool['n']} boards / {pool['m']} moves, visited train {len(visited_train)}, visited test {len(visited_test)}")
result["pre_walk"] = {"phases": PRE_WALKS, "pool_boards": pool["n"], "visited_train": len(visited_train), "visited_test": len(visited_test),
                      "walk": dict(walk_stats)}

# Fixed probe samples (convergence of P1..P5 means is measured on the same states every time).
gp = torch.Generator(device=dev); gp.manual_seed(5)
PROBE = {}
for label, src in (("base", TRAIN_BASE), ("visited", VISITED_T.clone())):
    if len(src):
        PROBE[label] = (src[torch.randint(0, len(src), (8192,), device=dev, generator=gp)],
                        torch.randint(0, 8, (8192,), device=dev, generator=gp), torch.randint(1, 128, (8192,), device=dev, generator=gp))

# Fresh held-out start set (review 3) and calibration states (review 4): test shapes only, other seed.
fr = np.random.default_rng(FRESH_SEED)
base_test_pool = np.setdiff1d(np.nonzero(test_np)[0], MC_START_B)
vt = np.asarray(visited_test, np.int64)
nb_ = FRESH_STARTS // 2 if len(vt) else FRESH_STARTS
FRESH_B = np.concatenate([fr.choice(base_test_pool, nb_, replace=False), fr.choice(vt, FRESH_STARTS - nb_, replace=False) if len(vt) else np.zeros(0, np.int64)])
FRESH_SRC = np.r_[np.zeros(nb_, bool), np.ones(FRESH_STARTS - nb_, bool)]  # True = visited board
FRESH_H = fr.integers(0, 8, FRESH_STARTS)
FRESH_G = fr.integers(1, 128, FRESH_STARTS)
nc_ = CALIB_STATES // 2 if len(vt) else CALIB_STATES
CAL_B = np.concatenate([fr.choice(base_test_pool, nc_, replace=True), fr.choice(vt, CALIB_STATES - nc_, replace=True) if len(vt) else np.zeros(0, np.int64)])
CAL_SRC = np.r_[np.zeros(nc_, bool), np.ones(CALIB_STATES - nc_, bool)]
CAL_H = fr.integers(0, 8, CALIB_STATES)
CAL_G = fr.integers(1, 128, CALIB_STATES)
result["fresh_set"] = {"starts": FRESH_STARTS, "base_test": int((~FRESH_SRC).sum()), "visited_test": int(FRESH_SRC.sum()),
                       "hold_empty": int((FRESH_H == HOLD_EMPTY).sum()), "bag_full": int((FRESH_G == 127).sum()),
                       "overlap_with_m5c_starts": int(np.isin(FRESH_B, MC_START_B).sum()), "seed": FRESH_SEED,
                       "calib_states": CALIB_STATES, "rule": "hold uniform 0..7 (7 = empty), bag uniform 1..127"}
log("fresh set", json.dumps(result["fresh_set"]))
if EVAL_MODEL:
    import hashlib
    hsh = hashlib.sha256()
    for a in (root_np[FRESH_B[~FRESH_SRC]], ROOT_ROWS[torch.from_numpy(FRESH_B).to(dev)].cpu().numpy(), FRESH_H, FRESH_G):
        hsh.update(np.ascontiguousarray(a).astype(np.int64).tobytes())
    result["fresh_set"]["sha256"] = hsh.hexdigest()
    result["fresh_set"]["walk_model"], result["fresh_set"]["walk_seed"] = RESUME, SEED
    log("fresh set sha256", result["fresh_set"]["sha256"])

def residual_stats(pv, bk, mask=None):
    if mask is not None:
        pv, bk = pv[mask], bk[mask]
    d = pv - bk
    return {"pred_mean": [round(float(x), 4) for x in pv.mean(0)], "backup_mean": [round(float(x), 4) for x in bk.mean(0)],
            "residual_abs_mean": [round(float(x), 5) for x in np.abs(d).mean(0)], "residual_signed_mean": [round(float(x), 5) for x in d.mean(0)],
            "residual_abs_p95": [round(float(x), 4) for x in np.quantile(np.abs(d), 0.95, axis=0)]}


def final_eval(label):
    """Review 3 + 4: fresh-set MC P1..P5, 1-ply Bellman residual on test states, and the gate."""
    model.eval()
    t0 = time.time()
    out = {"label": label}
    bi = torch.from_numpy(CAL_B).to(dev)
    h, g = torch.from_numpy(CAL_H).to(dev), torch.from_numpy(CAL_G).to(dev)
    pv = net_value(model, ROOT_ROWS[bi], h, g).cpu().numpy()
    bk = backup(model, bi, h, g).cpu().numpy()
    out["calib_residual"] = {"all": residual_stats(pv, bk), "base_test": residual_stats(pv, bk, ~CAL_SRC), "visited_test": residual_stats(pv, bk, CAL_SRC),
                             "hold_empty": residual_stats(pv, bk, CAL_H == HOLD_EMPTY), "hold_set": residual_stats(pv, bk, CAL_H != HOLD_EMPTY)}
    groups = {"base_test": ~FRESH_SRC, "visited_test": FRESH_SRC, "hold_empty": FRESH_H == HOLD_EMPTY, "hold_set": FRESH_H != HOLD_EMPTY}
    mc, pred, emp = mc_check(model, f"fresh-{label}", ROOT_ROWS[torch.from_numpy(FRESH_B).to(dev)].cpu().numpy().astype(np.uint16),
                             FRESH_H, FRESH_G, seed=FRESH_SEED + 1, groups=groups)
    fb = torch.from_numpy(FRESH_B).to(dev)
    bkf = backup(model, fb, torch.from_numpy(FRESH_H).to(dev), torch.from_numpy(FRESH_G).to(dev)).cpu().numpy()
    out["fresh_mc"] = mc
    out["fresh_residual"] = residual_stats(pred, bkf)
    out["fresh_backup_vs_mc_gap"] = [round(float((bkf[:, n - 1] - emp[:, n - 1]).mean()), 4) for n in range(1, MAXN + 1)]
    gate = {}
    last = curve[-1] if curve else None
    older = [c for c in curve if last and c["syncs"] <= last["syncs"] - 5]
    prev = older[-1] if older else None
    if prev is None:
        last = None
    span = (last["syncs"] - prev["syncs"]) if last else 0
    for n in range(1, MAXN + 1):
        r = out["calib_residual"]["all"]["residual_abs_mean"][n - 1]
        p = mc[f"P{n}"]
        lb = p["gap_mean"] + p["gap_ci95"] >= 0
        ch = [abs(last[f"{k}_mean"][n - 1] - prev[f"{k}_mean"][n - 1]) for k in ("base", "visited") if last and f"{k}_mean" in prev] if last else []
        conv = bool(ch) and max(ch) < 0.01 and span >= 5
        gate[f"P{n}"] = {"residual_abs_mean (not gating)": r, "mean_change_last_interval": round(max(ch), 4) if ch else None,
                         "interval_syncs": span, "converged": conv, "mc_gap": p["gap_mean"], "mc_gap_ci95": p["gap_ci95"],
                         "mc_le_pred_ok": bool(lb), "pass": bool(conv and lb)}
    out["gate"] = gate
    out["minutes"] = round((time.time() - t0) / 60, 2)
    log("EVAL", json.dumps({"label": label, "gate": gate, "fresh_backup_vs_mc_gap": out["fresh_backup_vs_mc_gap"]}))
    model.train()
    return out


def probe(step):
    model.eval()
    row = {"step": step, "minutes": round((time.time() - t_start) / 60, 1), "pool_boards": pool["n"], "pool_moves": pool["m"],
           "visited_train": len(visited_train), "visited_test": len(visited_test), "walk": dict(walk_stats), "syncs": syncs}
    for label, (bi, hold, bag) in PROBE.items():
        pv = net_value(model, ROOT_ROWS[bi], hold, bag)
        bk = backup(model, bi, hold, bag)
        row[f"{label}_mean"] = [round(x, 4) for x in pv.mean(0).tolist()]
        row[f"{label}_residual"] = [round(x, 5) for x in (pv - bk).abs().mean(0).tolist()]
        if curve and f"{label}_mean" in curve[-1]:
            row[f"{label}_delta"] = [round(a - b, 4) for a, b in zip(row[f"{label}_mean"], curve[-1][f"{label}_mean"])]
    deltas = [abs(x) for k in ("base_delta", "visited_delta") for x in row.get(k, [])]
    row["max_abs_delta"] = round(max(deltas), 4) if deltas else None
    row["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    curve.append(row)
    log(json.dumps(row))
    model.train()


if EVAL_MODEL:
    # Eval only: the pool, visited boards and fresh set come from the pre-walks with --resume and --seed (same as the
    # training run with those arguments); then EVAL_MODEL is evaluated on that fresh set and on the m5c start set.
    # EVAL_MODEL may be a comma-separated list; each model is evaluated on the same sets.
    result["config"]["eval_model"] = EVAL_MODEL
    result["eval"] = {}
    for em in EVAL_MODEL.split(","):
        model.load_state_dict(torch.load(em, map_location=dev))
        log(f"eval model {em}")
        result["eval"][em] = {"mc_m5c_set": mc_check_m5c_set(model, "eval"), "eval_final": final_eval("eval")}
        save()
    result["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    result["total_minutes"] = round((time.time() - t_start) / 60, 1)
    del result["curve"]
    save()
    for f in (TMP_IN, TMP_OUT):
        if os.path.exists(f):
            os.remove(f)
    log("done (eval only)")
    sys.exit(0)

deadline = t_start + MINUTES * 60
syncs = 0
probe(0)
mcs.append(dict(step=0, **mc_check_m5c_set(model, "step0")))
result["eval_start"] = final_eval("start")
save()
t0 = time.time()
s = 0
for s in range(STEPS):
    if s % SYNC == 0:
        target.load_state_dict(model.state_dict())
        syncs += 1
    if s % WALK_EVERY == 0 and s > 0:
        sec = walk_phase(model)
        log(f"walk phase at step {s}: {sec}s, pool {pool['n']} boards / {pool['m']} moves, visited train {len(visited_train)}, visited test {len(visited_test)}")
        model.train()
    if s % PROBE_EVERY == 0 and s > 0:
        probe(s)
        save()
    if s % MC_EVERY == 0 and s > 0:
        mcs.append(dict(step=s, **mc_check_m5c_set(model, f"step{s}")))
        torch.save(model.state_dict(), os.path.join(MDIR, f"A_m5c2_s{s}_seed{SEED}.pt"))
        model.train()
        save()
    if time.time() > deadline - RESERVE * 60:
        log(f"time budget reached at step {s}")
        break
    lr = LR * min(1.0, (s + 1) / WARMUP)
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
        log(f"200 steps in {time.time() - t0:.0f}s")
final_step = s + 1 if s == STEPS - 1 else s
result["final_step"] = final_step
result["syncs"] = syncs
probe(final_step)
torch.save(model.state_dict(), os.path.join(MDIR, f"A_m5c2_final_seed{SEED}.pt"))
mcs.append(dict(step=final_step, **mc_check_m5c_set(model, "final")))
save()
result["eval_final"] = final_eval("final")
result["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
result["total_minutes"] = round((time.time() - t_start) / 60, 1)
save()
for f in (TMP_IN, TMP_OUT):
    if os.path.exists(f):
        os.remove(f)
log("done")
