"""Deeper / wider version of m5c_mc_lookahead.py (d up to 5, beams 8/16/32) on a paired subset.

Usage: <venv python> m5c_mc_lookahead_deep.py <model.pt> <out.json> [--starts 100] [--episodes 16]
           [--configs 8:4,8:5,16:3,32:3] [--verify 8:0,8:1] [--reuse <m5c_mc_lookahead result json>]
           [--threads 8] [--seed 20261214] [--budget-min 170] [--profile beam:depth]

Starts: the 200-start subsets of m5c_mc_lookahead.py are reproduced exactly (same selection, same subset rng), then a
fixed random subset of --starts of those 200 is used (rng seed + 2). Piece sequences: generated exactly as in
m5c_mc_lookahead.py for all 200 starts x episodes x targets (the extra columns needed for d5 are appended after the
original ones, so the first CAP+11 pieces of every episode are identical), then the episodes of the chosen starts are
taken. So every config here, and the d0..d3 beam-8 runs of the --reuse file, are paired on the same starts and pieces.
--verify re-runs configs that exist in the --reuse file and records the per-start difference (reproduction check);
the curve uses the re-runs (same code for every config); the reuse-file rows are kept as b8d*_reuse for reference.
Policy (unchanged from m5c_mc_lookahead.py): depth d = current piece + d known next pieces, beam of distinct states per
root ranked by the net value, leaf = net P_remaining, target reached inside the horizon is taken at once.
Speed changes only (same decisions up to bf16/tie effects): 8 expand threads, vectorised output parsing, larger blocks.
--budget-min: a config is not started if the elapsed time plus its estimated time exceeds the budget (skipped configs are
listed in the result). New temp files only: m5c-mclad-<pid>-in/out.bin in results/m2 (removed at exit).
"""
import json
import os
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

args = sys.argv[1:]


def opt_arg(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


def parse_cfgs(s):
    return [tuple(int(v) for v in x.split(":")) for x in s.split(",") if x]


MODEL, OUTJ = args[0], args[1]
STARTS, EPIS, CAP = opt_arg("--starts", 100), opt_arg("--episodes", 16), opt_arg("--cap", 300)
SEL_STARTS, STARTS_ORIG = opt_arg("--sel-starts", 500), opt_arg("--starts-orig", 200)
CONFIGS = parse_cfgs(opt_arg("--configs", "8:4,8:5,16:3,32:3"))
VERIFY = parse_cfgs(opt_arg("--verify", "8:0,8:1,8:2,8:3"))
MAXD_SEQ = 5  # sequences are generated for depth <= 5
BLOCK_STATES = opt_arg("--block-states", 160000)
BUDGET = opt_arg("--budget-min", 170.0)
PROFILE = opt_arg("--profile", "")
RESUME = opt_arg("--resume", "")  # earlier output of this script: its configs are loaded, not re-run
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = opt_arg("--ref", os.path.join(ROOT, "benchmarks", "results", "m5c-mc-replay-20261214.json"))
REUSE = opt_arg("--reuse", os.path.join(ROOT, "benchmarks", "results", "m5c2-mc-lookahead-20261214.json"))
THREADS, SEED = opt_arg("--threads", 8), opt_arg("--seed", 20261214)
LATE_W, LATE_LEN, LATE_MIN = opt_arg("--late-walkers", 2000), opt_arg("--late-len", 60), opt_arg("--late-min", 20)
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN, HOLD_EMPTY, TARGETS = 5, 7, (1, 2, 3, 4, 5)
torch.set_num_threads(1)
dev = torch.device("cuda")
t_start = time.time()
TM = {"exe": 0.0, "parse": 0.0, "net": 0.0, "select": 0.0}


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88


def run_expand(recs):
    """fullboard-expand (identical to m5c_fullboard_fvi.py)."""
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


# ---------------- shape split + encoding A + model (identical to m5c_fullboard_fvi.py) ----------------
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


@torch.no_grad()
def net_value(model, rows, hold, bag):
    out = torch.empty(len(rows), MAXN, device=dev)
    for k in range(0, len(rows), 65536):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[k:k + 65536] = torch.sigmoid(model(rows[k:k + 65536], hold[k:k + 65536], bag[k:k + 65536]).float())
    return out


def value_np(model, rows20, hold, bag):
    return net_value(model, torch.from_numpy(rows20.astype(np.int16)).to(dev), torch.from_numpy(hold.astype(np.int64)).to(dev),
                     torch.from_numpy(bag.astype(np.int64)).to(dev)).cpu().numpy()


def play(model, rows0, hold0, bag0, tgt, cap, rng, record=False):
    """Greedy episodes (vectorised). rows0 [N,20]; tgt per episode (>= 1; above MAXN means 'keep spinning',
    scored with P_MAXN). Returns spins, pieces, end (1 target, 2 dead end, 3 cap) and optionally the visited
    decision states (episode, pieces placed so far, rows, hold, bag)."""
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
    """Piece sequence per episode (uniform from the remaining bag set, refill at empty) and the bag set after each draw."""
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


# ---------------- faster expand (same output records) ----------------
TMP_IN, TMP_OUT = os.path.join(M2, f"m5c-mclad-{os.getpid()}-in.bin"), os.path.join(M2, f"m5c-mclad-{os.getpid()}-out.bin")
GPU_LOCK = threading.Lock()
EXE_LOCK = threading.Lock()  # one EdgeVerify process at a time (EXE_THREADS threads) + the Python threads: <= THREADS cores
EXE_THREADS = max(1, THREADS - 1)
TMP_ALL = set()


def tmp_names():
    t = threading.get_ident()
    a, b = os.path.join(M2, f"m5c-mclad-{os.getpid()}-{t}-in.bin"), os.path.join(M2, f"m5c-mclad-{os.getpid()}-{t}-out.bin")
    TMP_ALL.update((a, b))
    return a, b


def run_expand_fast(recs):
    fin, fout = tmp_names()
    recs.tofile(fin)
    with EXE_LOCK:
        t0 = time.time()
        subprocess.run([EXE, "fullboard-expand", fin, fout, str(EXE_THREADS)], check=True, capture_output=True)
        t1 = time.time()
    data = np.fromfile(fout, np.uint8)
    head = np.frombuffer(data[:16].tobytes(), "<i4")
    assert data[:4].tobytes() == b"FBX1" and head[1] == 1 and head[2] == len(recs) and head[3] == 88
    n = len(recs)
    cnt = np.zeros(n, np.int64)
    mv = memoryview(data)
    tot = (len(data) - 16 - 8 * n) // 88
    ch = np.empty(tot, CH)
    chb = memoryview(ch.view(np.uint8).reshape(-1))
    pos, o = 16, 0
    for k in range(n):
        i_ = int.from_bytes(mv[pos:pos + 4], "little", signed=True)
        c_ = int.from_bytes(mv[pos + 4:pos + 8], "little", signed=True)
        assert i_ == k
        L = 88 * c_
        chb[o:o + L] = mv[pos + 8:pos + 8 + L]
        cnt[k] = c_
        pos += 8 + L
        o += L
    assert pos == len(data) and o == tot * 88
    assert (ch["rows"][:, 20:] == 0).all()
    TM["exe"] += t1 - t0
    TM["parse"] += time.time() - t1
    return np.repeat(np.arange(n), cnt), ch


def value_t(model, ch, bag):
    """net value of every child record; the 88-byte records are decoded on the GPU (same inputs as value_np)."""
    t0 = time.time()
    with GPU_LOCK:  # one thread on the GPU at a time
        raw = torch.from_numpy(ch.view(np.uint8).reshape(-1, 88)).to(dev)
        rows = raw[:, 8:48].contiguous().view(torch.int16)
        hold = raw[:, 5].to(torch.int8).long()
        v = net_value(model, rows, hold, torch.from_numpy(bag).to(dev)).cpu().numpy()
        del raw, rows, hold
    TM["net"] += time.time() - t0
    return v


HASH_W = np.random.default_rng(7).integers(1, 2 ** 62, 22, dtype=np.uint64) | np.uint64(1)
STAT = {"expanded_states": 0, "children": 0, "expand_calls": 0}


HASH5 = np.random.default_rng(8).integers(1, 2 ** 62, 7, dtype=np.uint64) | np.uint64(1)


def group_argmax_sorted(root, score, n_root):
    """root is non-decreasing: index of the first max-score element per root (-1 if none)."""
    out = np.full(n_root, -1, np.int64)
    if len(root):
        starts = np.r_[0, np.nonzero(np.diff(root))[0] + 1]
        gmax = np.maximum.reduceat(score, starts)
        is_max = score == np.repeat(gmax, np.diff(np.r_[starts, len(root)]))
        cand = np.nonzero(is_max)[0]
        first = np.r_[True, root[cand][1:] != root[cand][:-1]]
        out[root[cand[first]]] = cand[first]
    return out


def state_key(ch, sub, crem):
    w = np.ascontiguousarray(ch["rows"][sub, :20]).view(np.uint64)  # 40 bytes = 5 words
    k = (w * HASH5[None, :5]).sum(1) + ch["hold"][sub].astype(np.uint64) * HASH5[5] + crem[sub].astype(np.uint64) * HASH5[6]
    k ^= k >> np.uint64(31)
    return k


def decide(model, rows, hold, rem, seqs, afters, depth, beam):
    """Identical policy to m5c_mc_lookahead.py decide()."""
    R = len(rows)
    f_rows, f_hold, f_root, f_rem, f_first = rows, hold, np.arange(R), rem, None
    choice = np.full(R, -1, np.int64)
    done = np.zeros(R, bool)
    c0 = None
    for k in range(depth + 1):
        if len(f_root) == 0:
            break
        recs = np.zeros(len(f_root), REC)
        recs["rows"], recs["hold"], recs["bag"] = f_rows, f_hold, 1 << seqs[f_root, k].astype(np.int64)
        owner, ch = run_expand_fast(recs)
        STAT["expanded_states"] += len(recs); STAT["children"] += len(ch); STAT["expand_calls"] += 1
        tot = len(ch)
        if tot == 0:
            break
        root = f_root[owner]
        spin = ch["kind"] != 0
        crem = f_rem[owner] - spin.astype(np.int64)
        v = value_t(model, ch, afters[root, k].astype(np.int64))
        t0 = time.time()
        score = np.where(crem <= 0, np.float32(1), v[np.arange(tot), np.clip(crem - 1, 0, MAXN - 1)]).astype(np.float32)
        if k == 0:
            c0 = (ch["rows"].copy(), ch["hold"].astype(np.int64), spin.copy(), ch["action"] != 1)
            first = np.arange(tot)
        else:
            first = f_first[owner]
        assert (np.diff(root) >= 0).all()
        best = group_argmax_sorted(root, score, R)
        upd = (best >= 0) & ~done
        choice[upd] = first[best[upd]]
        hit = np.zeros(R, bool)
        hit[root[crem <= 0]] = True
        done |= hit
        if k == depth:
            TM["select"] += time.time() - t0
            break
        sub = np.nonzero(~done[root])[0]
        if len(sub) == 0:
            TM["select"] += time.time() - t0
            break
        # one stable sort by (root asc, score desc); duplicates of a state (same rows, hold, remaining) have the same
        # score and become adjacent; keep the first, then the top `beam` per root (same set as m5c_mc_lookahead.py,
        # tie order between different states may differ)
        bits = score[sub].astype(np.float32).view(np.uint32).astype(np.int64)
        comp = (root[sub].astype(np.int64) << 32) | (np.int64(0xFFFFFFFF) - bits)
        o = np.argsort(comp, kind="stable")
        sub, comp = sub[o], comp[o]
        key = state_key(ch, sub, crem)
        dup = np.r_[False, (comp[1:] == comp[:-1]) & (key[1:] == key[:-1])]
        sub = sub[~dup]
        rs = root[sub]
        rank = np.arange(len(rs)) - np.searchsorted(rs, rs, side="left")
        keep = sub[rank < beam]
        f_rows, f_hold, f_root, f_rem, f_first = ch["rows"][keep], ch["hold"][keep].astype(np.int64), root[keep], crem[keep], first[keep]
        TM["select"] += time.time() - t0
    has = choice >= 0
    c = choice[has]
    return has, (c0[0][c], c0[1][c], c0[2][c], c0[3][c]) if c0 is not None else None


def play_la(model, rows0, hold0, tgt, cap, seq, after, depth, beam, block):
    NE = len(rows0)
    rows = np.zeros((NE, 40), np.uint16)
    rows[:, :20] = rows0.astype(np.uint16)
    hold = hold0.astype(np.int64).copy()
    spins = np.zeros(NE, np.int64); pieces = np.zeros(NE, np.int64); pos = np.zeros(NE, np.int64)
    end = np.zeros(NE, np.int8)
    ks = np.arange(depth + 1)
    def one(act):
        idx = pos[act, None] + ks[None, :]
        return decide(model, rows[act], hold[act], np.minimum(tgt[act] - spins[act], MAXN),
                      seq[act[:, None], idx], after[act[:, None], idx], depth, beam)

    with ThreadPoolExecutor(2) as pool:
        while (end == 0).any():
            act_all = np.nonzero(end == 0)[0]
            nb = max(2, -(-len(act_all) // block)) if len(act_all) >= 2000 else 1   # >= 2 blocks so expand and Python overlap
            parts = np.array_split(act_all, nb)
            for act, (has, c) in zip(parts, pool.map(one, parts)):
                end[act[~has]] = 2
                sel = act[has]
                if len(sel):
                    rows[sel], hold[sel] = c[0], c[1]
                    spins[sel] += c[2]
                    pieces[sel] += c[3]
                    pos[sel] += 1
                    end[sel[spins[sel] >= tgt[sel]]] = 1
                    end[sel[(spins[sel] < tgt[sel]) & (pieces[sel] >= cap)]] = 3
    return spins, pieces, end


def block_for(depth, beam):
    # roots per decide() call: about BLOCK_STATES expanded states per EdgeVerify call (process start ~0.15 s per call)
    return int(max(2000, min(40000, BLOCK_STATES // max(1, depth and beam))))


def ci95(x):
    return round(float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), 4)


def select_groups(model, rng):
    """Identical start selection to m5c_mc_replay.py main() (same rng call order, STARTS -> SEL_STARTS)."""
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




def summarize(ev, pred, base):
    out = {}
    for j, n in enumerate(TARGETS):
        e = {"played_mean": round(float(ev[:, j].mean()), 4), "played_ci95": ci95(ev[:, j]),
             "pred_mean": round(float(pred[:, j].mean()), 4)}
        if base is not None:
            df = ev[:, j] - base[:, j]
            e["minus_b8d0"], e["minus_b8d0_ci95"] = round(float(df.mean()), 4), ci95(df)
        out[f"P{n}"] = e
    return out


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    reuse = json.load(open(REUSE, encoding="utf-8"))
    groups = select_groups(model, np.random.default_rng(SEED))
    log("selection reproduced", [(g[0], len(g[1])) for g in groups])
    sub_rng = np.random.default_rng(SEED + 1)
    pick_rng = np.random.default_rng(SEED + 2)
    G = []
    for gi, (name, r20, hd, bg) in enumerate(groups):
        r20, hd, bg = r20.astype(np.int64), np.asarray(hd, np.int64), np.asarray(bg, np.int64)
        sub = np.sort(sub_rng.choice(len(r20), min(STARTS_ORIG, len(r20)), replace=False))
        old = reuse["per_start"][name]
        assert sub.tolist() == old["start_index_in_ref"], name
        pred200 = value_np(model, r20[sub], hd[sub], bg[sub]).astype(np.float64)
        pred_diff = float(np.abs(pred200 - np.array(old["pred"])).max())
        S0 = len(sub)
        ep0 = np.tile(np.repeat(np.arange(S0), EPIS), len(TARGETS))
        tgt0 = np.repeat(np.array(TARGETS), S0 * EPIS)
        seq0, after0 = gen_seq(bg[sub][ep0], CAP + MAXD_SEQ + 8, np.random.default_rng([SEED, 77, gi]))
        pk = np.sort(pick_rng.choice(S0, min(STARTS, S0), replace=False))
        m = np.isin(ep0, pk)
        remap = np.full(S0, -1); remap[pk] = np.arange(len(pk))
        G.append(dict(name=name, pk=pk, idx200=sub[pk], rows=r20[sub][pk][remap[ep0[m]]], hold=hd[sub][pk][remap[ep0[m]]],
                      tgt=tgt0[m], seq=seq0[m], after=after0[m], pred=pred200[pk], S=len(pk), pred_diff=pred_diff,
                      old={k: np.array(v)[pk] for k, v in old.items() if k.startswith("played_d")}))
        log(name, "starts", len(pk), "episodes", int(m.sum()), "max |pred - reuse pred| over 200", round(pred_diff, 5))
    A = {k: np.concatenate([g[k] for g in G]) for k in ("rows", "hold", "tgt", "seq", "after")}
    off = np.cumsum([0] + [len(g["tgt"]) for g in G])
    if PROFILE:
        beam, depth = (int(v) for v in PROFILE.split(":"))
        n = block_for(depth, beam)
        sel = np.random.default_rng(0).permutation(len(A["tgt"]))[:n]
        t0 = time.time()
        def one(ss):
            return decide(model, np.pad(A["rows"][ss], ((0, 0), (0, 20))).astype(np.uint16), A["hold"][ss], np.full(len(ss), 5),
                          A["seq"][ss, :depth + 1], A["after"][ss, :depth + 1], depth, beam)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(one, np.array_split(np.r_[sel, sel], 4)))
        dt = time.time() - t0
        log("profile", PROFILE, "roots", len(sel), "x2", f"{dt:.1f}s", {k: round(v, 2) for k, v in TM.items()}, STAT,
            f"states/s {STAT['expanded_states'] / dt:.0f}")
        return
    result = {"config": {"model": os.path.relpath(MODEL, ROOT), "starts_per_group": STARTS, "of_orig_starts": STARTS_ORIG,
                         "episodes": EPIS, "cap": CAP, "seed": SEED, "targets": list(TARGETS), "configs_run": [], "verify": VERIFY,
                         "reuse": os.path.relpath(REUSE, ROOT), "threads": THREADS,
                         "note": "config b{beam}d{depth}; same starts and piece sequences for every config (paired) and for the reused "
                                 "beam-8 d0..d3 results of the reuse file; played = lower bound of the 5-next optimum"},
              "groups": {g["name"]: {"starts": g["S"], "pred_vs_reuse_max_abs": round(g["pred_diff"], 5), "configs": {}} for g in G},
              "per_start": {g["name"]: {"start_index_in_reuse_list": g["pk"].tolist(), "pred": np.round(g["pred"], 4).tolist()} for g in G},
              "verify": {}, "skipped": [], "timing": {}}
    played = {g["name"]: {} for g in G}
    reused = {g["name"]: {} for g in G}
    # reused beam-8 results (d <= 3)
    for g in G:
        for k, v in g["old"].items():
            played[g["name"]][(8, int(k[len("played_d"):]))] = v
    if RESUME:
        prev = json.load(open(RESUME, encoding="utf-8"))
        for g in G:
            for t, gs in prev["groups"][g["name"]]["configs"].items():
                result["groups"][g["name"]]["configs"][t] = gs
                b_, d_ = (int(x) for x in t[1:].split("d"))
                played[g["name"]][(b_, d_)] = np.array(prev["per_start"][g["name"]][f"played_{t}"])
                result["per_start"][g["name"]][f"played_{t}"] = prev["per_start"][g["name"]][f"played_{t}"]
            assert prev["per_start"][g["name"]]["start_index_in_reuse_list"] == g["pk"].tolist()
        for k in ("verify", "timing"):
            result[k].update(prev[k])
        result["config"]["configs_run"] = prev["config"]["configs_run"]
        result["config"]["resumed_from"] = {"file": os.path.basename(RESUME), "minutes_before": prev["minutes"],
                                            "reason": "CUDA launch failure (shared GPU) during the next config"}
        done_tags = set(prev["timing"])
        VERIFY[:] = [c for c in VERIFY if f"b{c[0]}d{c[1]}" not in done_tags]
        CONFIGS[:] = [c for c in CONFIGS if f"b{c[0]}d{c[1]}" not in done_tags]
        log("resumed", sorted(done_tags), "todo", CONFIGS)
    rate = 0.0025  # minutes per (1 + depth*beam) unit for all groups together (updated after each config)
    todo = [("verify", c) for c in VERIFY] + [("run", c) for c in CONFIGS]
    for kind, (beam, depth) in todo:
        units = 1 + depth * beam
        est = rate * units * len(A["tgt"]) / 1000
        el = (time.time() - t_start) / 60
        tag = f"b{beam}d{depth}"
        if kind == "run" and el + est > BUDGET:
            result["skipped"].append({"config": tag, "estimated_minutes": round(est, 1), "elapsed": round(el, 1)})
            log("skip", tag, f"est {est:.1f} min, elapsed {el:.1f}")
            continue
        t0 = time.time(); st0 = dict(STAT); tm0 = dict(TM)
        spins, pieces, end = play_la(model, A["rows"], A["hold"], A["tgt"], CAP, A["seq"], A["after"], depth, beam, block_for(depth, beam))
        mins = (time.time() - t0) / 60
        rate = mins / units / (len(A["tgt"]) / 1000)
        tag_store = tag
        result["timing"][tag_store] = {"minutes": round(mins, 2), "expanded_states": STAT["expanded_states"] - st0["expanded_states"],
                                       "children": STAT["children"] - st0["children"], "expand_calls": STAT["expand_calls"] - st0["expand_calls"],
                                       "time_split_s": {k: round(TM[k] - tm0[k], 1) for k in TM}}
        for gi, g in enumerate(G):
            sl = slice(off[gi], off[gi + 1])
            sp, pc, en, tg = spins[sl], pieces[sl], end[sl], g["tgt"]
            ev = np.stack([(sp[tg == n] >= n).reshape(g["S"], EPIS).mean(1) for n in TARGETS], 1)
            name = g["name"]
            if kind == "verify":
                ref = played[name][(beam, depth)]
                reused[name][(beam, depth)] = ref
                result["verify"].setdefault(tag, {})[name] = {
                    "mean_diff_vs_reuse": [round(float((ev[:, j] - ref[:, j]).mean()), 4) for j in range(MAXN)],
                    "mean_diff_ci95": [ci95(ev[:, j] - ref[:, j]) for j in range(MAXN)],
                    "max_abs_start_diff": round(float(np.abs(ev - ref).max()), 4),
                    "share_starts_identical": round(float((np.abs(ev - ref) < 1e-9).all(1).mean()), 3)}
            played[name][(beam, depth)] = ev   # the curve uses the re-run (same code for every config)
            gs = summarize(ev, g["pred"], played[name].get((8, 0)))
            gs.update({"end_target_dead_cap": [int((en == k).sum()) for k in (1, 2, 3)], "pieces_mean": round(float(pc.mean()), 2)})
            result["groups"][name]["configs"][tag_store] = gs
            result["per_start"][name][f"played_{tag_store}"] = np.round(ev, 4).tolist()
            log(name, tag_store, " ".join(f"P{n} {gs[f'P{n}']['played_mean']:.3f}" for n in TARGETS))
        log(tag_store, f"{mins:.2f} min", result["timing"][tag_store])
        if kind == "run":
            result["config"]["configs_run"].append(tag)
        result["minutes"] = round((time.time() - t_start) / 60, 2)
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    # reused beam-8 rows of the reuse file (subset of its starts), for reference
    for g in G:
        for k, ev in g["old"].items():
            tag = "b8d" + k[len("played_d"):] + "_reuse"
            gs = summarize(ev, g["pred"], None)
            gs["reused_from"] = os.path.basename(REUSE)
            result["groups"][g["name"]]["configs"][tag] = gs
    result["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("done", OUTJ)


try:
    main()
finally:
    for f in list(TMP_ALL) + [TMP_IN, TMP_OUT]:
        if os.path.exists(f):
            os.remove(f)
