"""M5b/M5d prototype: fitted value iteration on FULL boards (research doc §10.8, §10.9).

Usage: <venv python> m5b_fullboard_fvi.py <work dir> <out.json> [--boards N] [--steps N] [--sync K]
                                          [--batch B] [--seed S] [--selfcheck-only]

Pool (built once, cached in <work dir>):
  EdgeVerify fullboard-sample <B7 pilot graph> -> N boards (pilot shape lifted to a random height, filler rows
  below with one covered hole). Every board is expanded ONCE by `EdgeVerify fullboard-expand` with hold=7 and
  bag=127, which yields the full per-piece move list of the board (FastReach, pilot rules: non-T line clears
  forbidden, T only as a T-spin that clears, cells at row >= 20 = dead end). A state is (board, hold 0..7, bag
  remaining set 1..127); its BagValue full-hold successors are recombined from the board's move lists:
    drawn p in bag, bag' = bag - p (refill 127):  play p (hold kept) | hold empty: p -> hold, board kept |
    hold h != p: play h, p -> hold.
  This equals running fullboard-expand on the state itself; checked at start (`selfcheck`).
  Moves are kept in RAM as rows 0..19 (int16) + spin kind, CSR by (board, piece).
  10% of boards are test, split by a hash of the board's pilot shape (relative heights + roof bit).
Model: 1024 x 4 MLP, logits + BCE, outputs P_1..P_5; two input encodings trained side by side on the same
  batches: A = hand features + relative window, B = raw 20x10 occupancy (+ hold, bag).
Target: P_n(s) = sum_p prob(p | bag) * max over the successors of p of value(child), value = P_{n-1}(child)
  for a T-spin child (P_0 = 1), P_n(child) otherwise, no successor = 0; children valued by a frozen copy of
  the network, synced every `sync` steps.
Evaluation (no exact truth on full boards):
  Bellman residual |net(s) - backup_net(s)| on fixed test-shape states, per n, every 10k steps.
  Lower bound: pool boards that are exactly a B4 pilot state (shape with bump <= 4, rows above the lowest
  column equal to the representative) vs the exact B4 bag values (layers-bag, P_1..P_3);
  the full-board value should be >= the B4 value.
  A vs B: |A - B| on test states.
"""
import copy
import json
import math
import os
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
NBOARDS, STEPS, SYNC = opt_arg("--boards", 1_000_000), opt_arg("--steps", 50_000), opt_arg("--sync", 2000)
BATCH, SEED = opt_arg("--batch", 4096), opt_arg("--seed", 0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
GRAPH = os.path.join(ROOT, "benchmarks", "results", "m2", "pilot4-trans.bin")
B4DIR = os.path.join(ROOT, "benchmarks", "results", "m2", "layers-bag")
THREADS = 16
MAXN, HOLD_EMPTY, CEIL = 5, 7, 20
torch.backends.cuda.matmul.allow_tf32 = True
dev = torch.device("cuda")
t_start = time.time()
result = {"config": {"boards": NBOARDS, "steps": STEPS, "sync": SYNC, "batch": BATCH, "seed": SEED, "threads": THREADS}}


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


def save():
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)


# ---------------- pool: sample, expand once, parse ----------------
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
assert REC.itemsize == 83
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert CH.itemsize == 88


def read_children(path, keep_hold_child=False):
    """Yields (block index array, structured child records) per chunk of the fullboard-expand output."""
    mm = np.memmap(path, np.uint8, "r")
    head = np.frombuffer(mm[:16].tobytes(), "<i4")
    assert mm[:4].tobytes() == b"FBX1" and head[1] == 1 and head[3] == 88
    n = int(head[2])
    pos, b = 16, 0
    while b < n:
        b1 = min(n, b + 20000)
        starts, cnts = [], []
        for k in range(b, b1):
            idx, cnt = np.frombuffer(mm[pos:pos + 8].tobytes(), "<i4")
            assert idx == k
            starts.append(pos + 8); cnts.append(int(cnt))
            pos += 8 + 88 * int(cnt)
        starts, cnts = np.array(starts, np.int64), np.array(cnts, np.int64)
        tot = int(cnts.sum())
        first = np.repeat(np.cumsum(cnts) - cnts, cnts)
        off = np.repeat(starts, cnts) + 88 * (np.arange(tot) - first)
        raw = mm[off[:, None] + np.arange(88)]
        recs = np.ascontiguousarray(raw).view(CH).reshape(-1)
        yield np.repeat(np.arange(b, b1), cnts), recs
        b = b1


def build_pool():
    tag = f"m5b-pool-{NBOARDS}"
    paths = {k: os.path.join(WORK, f"{tag}-{k}.npy") for k in ("root", "mrows", "mkind", "off")}
    if all(os.path.exists(p) for p in paths.values()):
        return [np.load(paths[k], mmap_mode=None) for k in ("root", "mrows", "mkind", "off")]
    states = os.path.join(WORK, f"{tag}-states.bin")
    boards = os.path.join(WORK, f"{tag}-boards.bin")
    children = os.path.join(WORK, f"{tag}-children.bin")
    t0 = time.time()
    subprocess.run([EXE, "fullboard-sample", GRAPH, states, str(NBOARDS), "12"], check=True)
    a = np.fromfile(states, REC)
    a["hold"] = HOLD_EMPTY
    a["bag"] = 127
    a.tofile(boards)
    subprocess.run([EXE, "fullboard-expand", boards, children, str(THREADS)], check=True)
    result["pool_expand_seconds"] = round(time.time() - t0, 1)
    assert (a["rows"][:, 20:] == 0).all()
    root = a["rows"][:, :20].astype(np.int16)
    mrows, mkind, counts = [], [], np.zeros(NBOARDS * 7, np.int64)
    for blk, recs in read_children(children):
        play = recs["action"] == 0
        assert (recs["action"] <= 1).all() and (recs["maxy"][play] < CEIL).all() and (recs["rows"][:, 20:] == 0).all()
        blk, recs = blk[play], recs[play]
        # records arrive sorted by (board, drawn piece)
        key = blk * 7 + recs["drawn"]
        assert (np.diff(key) >= 0).all()
        counts += np.bincount(key, minlength=NBOARDS * 7)
        mrows.append(recs["rows"][:, :20].astype(np.int16))
        mkind.append(recs["kind"].copy())
    mrows, mkind = np.concatenate(mrows), np.concatenate(mkind)
    off = np.zeros(NBOARDS * 7 + 1, np.int64)
    off[1:] = np.cumsum(counts)
    for k, v in zip(("root", "mrows", "mkind", "off"), (root, mrows, mkind, off)):
        np.save(paths[k], v)
    os.remove(children)  # 10+ GB; the compact arrays above are the cache
    result["pool_build_seconds"] = round(time.time() - t0, 1)
    return root, mrows, mkind, off


def abstract_np(rows):
    """Pilot Abstract on [N,20] rows: absolute heights, min, relative heights, roof bits."""
    occ = ((rows[:, :, None].astype(np.int32) >> np.arange(10)) & 1).astype(bool)  # N,20,10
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


def compact_moves(root, mrows, mkind, off):
    """Non-spin moves add exactly 4 cells to the board: keep them as 4 cell indices (y*10+x, uint8). T-spin
    moves (line clears) keep their full rows 0..19."""
    path = os.path.join(WORK, f"m5b-pool-{NBOARDS}-mcells.npy")
    spin_idx = np.nonzero(mkind != 0)[0]
    spin_rows = mrows[spin_idx].copy()
    if os.path.exists(path):
        return np.load(path), spin_idx, spin_rows
    board_of = np.repeat(np.arange(len(off) - 1) // 7, np.diff(off))
    cells = np.zeros((len(mrows), 4), np.uint8)
    for a in range(0, len(mrows), 4_000_000):
        b = min(len(mrows), a + 4_000_000)
        diff = (mrows[a:b] ^ root[board_of[a:b]]).astype(np.int32)
        bits = ((diff[:, :, None] >> np.arange(10)) & 1).astype(bool).reshape(b - a, 200)
        ns = mkind[a:b] == 0
        assert (bits[ns].sum(1) == 4).all() and not (root[board_of[a:b]][ns] & ~mrows[a:b][ns]).any()
        r_, c_ = np.nonzero(bits[ns])
        cells[a:b][ns] = c_.reshape(-1, 4).astype(np.uint8)
    np.save(path, cells)
    return cells, spin_idx, spin_rows


root_np, mrows_np, mkind_np, off_np = build_pool()
N, M = len(root_np), len(mrows_np)
mcells_np, spin_idx_np, spin_rows_np = compact_moves(root_np, mrows_np, mkind_np, off_np)
del mrows_np
heights_np, min_np, rel_np, roof_np = abstract_np(root_np)
test_np = (shape_hash(rel_np, roof_np) % np.uint64(1000)) < 100
result["pool"] = {"boards": N, "moves": M, "moves_per_board": round(M / N, 1), "test_boards": int(test_np.sum()),
                  "distinct_shapes": int(len(np.unique(shape_hash(rel_np, roof_np)))),
                  "spin_moves": int(len(spin_idx_np)),
                  "gpu_moves_GB": round((mcells_np.nbytes + mkind_np.nbytes + off_np.nbytes + spin_rows_np.nbytes + 8 * len(spin_idx_np)) / 2 ** 30, 2)}
log("pool", json.dumps(result["pool"]))

MCELLS = torch.from_numpy(mcells_np).to(dev)  # M x 4 cell indices of non-spin moves
SPIN_IDX = torch.from_numpy(spin_idx_np).to(dev)  # sorted move indices of T-spin moves
SPIN_ROWS = torch.from_numpy(spin_rows_np).to(dev)
ROOT_ROWS = torch.from_numpy(root_np).to(dev)
MKIND = torch.from_numpy(mkind_np).to(dev)
OFF = torch.from_numpy(off_np).to(dev)
TEST_B = torch.from_numpy(np.nonzero(test_np)[0]).to(dev)
TRAIN_B = torch.from_numpy(np.nonzero(~test_np)[0]).to(dev)
POP = torch.tensor([bin(i).count("1") for i in range(128)], device=dev)


def successors(bi, hold, bag):
    """Children of states (board bi, hold, bag): returns root, drawn piece, child rows [K,20] (GPU), child hold,
    child bag, spin flag. Rules = EdgeVerify BagValue full hold (see header)."""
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
    rows = ROOT_ROWS[bi[R]].int()  # board of the root; non-spin moves add 4 cells, T-spins replace the rows
    add_ = (MI >= 0) & ~S
    k = torch.nonzero(add_).squeeze(1)
    c = MCELLS[MI[k]].long()  # K x 4
    rows.index_put_((k[:, None].expand(-1, 4).reshape(-1), (c // 10).reshape(-1)), (1 << (c % 10)).int().reshape(-1), accumulate=True)
    k = torch.nonzero(S).squeeze(1)
    rows[k] = SPIN_ROWS[torch.searchsorted(SPIN_IDX, MI[k])].int()
    return R, P, rows.short(), H, B, S


# ---------------- encodings ----------------
BITS = torch.arange(10, device=dev)
YS = torch.arange(1, 21, device=dev)


def occupancy(rows):
    return ((rows.int()[:, :, None] >> BITS) & 1)  # N,20,10


def hold_bag(hold, bag):
    bits = ((bag[:, None] >> torch.arange(7, device=dev)) & 1).float()
    return torch.cat([nn.functional.one_hot(hold.long(), 8).float(), bits, bits.sum(1, keepdim=True) / 7], 1)


def feat_a(rows, hold, bag):
    occ = occupancy(rows)
    h = (occ * YS[None, :, None]).amax(1)  # N,10
    holes = h - occ.sum(1)
    mn = h.amin(1)
    ywin = mn[:, None] + torch.arange(-1, 8, device=dev)[None, :]  # N,9
    win = torch.gather(occ, 1, ywin.clamp(0, 19)[:, :, None].expand(-1, -1, 10)).float()
    win = torch.where((ywin < 0)[:, :, None], torch.ones_like(win), torch.where((ywin > 19)[:, :, None], torch.zeros_like(win), win))
    hf = h.float()
    return torch.cat([hf / 20, (hf[:, 1:] - hf[:, :-1]) / 10, holes.float() / 20, win.flatten(1),
                      nn.functional.one_hot(mn.clamp(0, 19).long(), 20).float(), hold_bag(hold, bag)], 1)


def feat_b(rows, hold, bag):
    return torch.cat([occupancy(rows).flatten(1).float(), hold_bag(hold, bag)], 1)


FEATS = {"A": feat_a, "B": feat_b}


class MLP(nn.Module):
    def __init__(self, feat, width=1024, depth=4):
        super().__init__()
        self.feat = feat
        d = feat(ROOT_ROWS[:2], torch.zeros(2, dtype=torch.long, device=dev), torch.ones(2, dtype=torch.long, device=dev)).shape[1]
        self.nf = d
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers.append(nn.Linear(d, MAXN))
        self.net = nn.Sequential(*layers)

    def forward(self, rows, hold, bag):
        return self.net(self.feat(rows, hold, bag))


@torch.no_grad()
def net_value(model, rows, hold, bag):
    out = torch.empty(len(rows), MAXN, device=dev)
    for k in range(0, len(rows), 65536):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[k:k + 65536] = torch.sigmoid(model(rows[k:k + 65536], hold[k:k + 65536], bag[k:k + 65536]).float())
    return out


@torch.no_grad()
def backup(models, bi, hold, bag, chunk=8192):
    """1-ply expectimax of states with each model at the children; returns list of [n, MAXN]."""
    outs = [torch.empty(len(bi), MAXN, device=dev) for _ in models]
    for k in range(0, len(bi), chunk):
        b_, h_, g_ = bi[k:k + chunk], hold[k:k + chunk], bag[k:k + chunk]
        r, p, rows, ch, cb, spin = successors(b_, h_, g_)
        prob = torch.zeros(len(b_), 7, device=dev)
        for q in range(7):
            prob[:, q] = ((g_ >> q) & 1).float() / POP[g_].float()
        for o, m in zip(outs, models):
            v = net_value(m, rows, ch, cb)
            full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
            cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])
            best = torch.zeros(len(b_) * 7, MAXN, device=dev)
            best.scatter_reduce_(0, (r * 7 + p)[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
            o[k:k + chunk] = (best.view(len(b_), 7, MAXN) * prob[:, :, None]).sum(1)
    return outs


def sample(boards, n, gen):
    bi = boards[torch.randint(0, len(boards), (n,), device=dev, generator=gen)]
    return bi, torch.randint(0, 8, (n,), device=dev, generator=gen), torch.randint(1, 128, (n,), device=dev, generator=gen)


# ---------------- self-check: recombination == fullboard-expand on the states themselves ----------------
def selfcheck(n=300):
    rng = np.random.default_rng(5)
    bi = rng.choice(N, n, replace=False)
    hold = rng.integers(0, 8, n)
    bag = rng.integers(1, 128, n)
    recs = np.zeros(n, REC)
    recs["rows"][:, :20] = root_np[bi]
    recs["hold"], recs["bag"] = hold, bag
    inp, outp = os.path.join(WORK, "m5b-selfcheck-in.bin"), os.path.join(WORK, "m5b-selfcheck-out.bin")
    recs.tofile(inp)
    subprocess.run([EXE, "fullboard-expand", inp, outp, "4"], check=True, capture_output=True)
    exp = [[] for _ in range(n)]
    for blk, ch in read_children(outp):
        for b_, c in zip(blk, ch):
            exp[b_].append((int(c["drawn"]), int(c["hold"]), int(c["bag"]), int(c["kind"] != 0), c["rows"][:20].astype(np.int16).tobytes()))
    r, p, rows, ch, cb, spin = successors(torch.from_numpy(bi).to(dev), torch.from_numpy(hold).to(dev), torch.from_numpy(bag).to(dev))
    r, p, rows, ch, cb, spin = (x.cpu().numpy() for x in (r, p, rows, ch, cb, spin))
    got = [[] for _ in range(n)]
    for k in range(len(r)):
        got[r[k]].append((int(p[k]), int(ch[k]), int(cb[k]), int(spin[k]), rows[k].astype(np.int16).tobytes()))
    same = sum(sorted(a) == sorted(b) for a, b in zip(exp, got))
    os.remove(inp); os.remove(outp)
    return {"states": n, "identical_child_multisets": same, "children_expand": sum(map(len, exp)), "children_recombined": sum(map(len, got))}


result["selfcheck"] = selfcheck()
log("selfcheck", json.dumps(result["selfcheck"]))
assert result["selfcheck"]["identical_child_multisets"] == result["selfcheck"]["states"], "recombination differs from fullboard-expand"
save()
if "--selfcheck-only" in args:
    sys.exit(0)

# ---------------- B4 lower-bound set ----------------
b4meta = json.load(open(os.path.join(B4DIR, "meta.json")))
b4shp = np.fromfile(os.path.join(B4DIR, "shapes.bin"), np.dtype([("h", "i1", 10), ("roof", "<i2"), ("bump", "i1")]))
b4key = {(bytes(h.astype(np.int8)), int(rf)): i for i, (h, rf) in enumerate(zip(b4shp["h"], b4shp["roof"]))}
b4s = np.array([b4key.get((bytes(rel_np[i].astype(np.int8)), int(roof_np[i])), -1) for i in range(N)])
cand = np.nonzero((b4s >= 0) & (min_np < b4meta["heights"]))[0]
# exact: rows above the lowest column equal the pilot representative of that shape
exact = []
for i in cand:
    rep = np.zeros(20, np.int64)
    for x in range(10):
        for y in range(rel_np[i, x]):
            if not ((roof_np[i] >> x) & 1 and y == rel_np[i, x] - 2):
                rep[y] |= 1 << x
    mn = min_np[i]
    exact.append(all(int(root_np[i, mn + y]) == rep[y] for y in range(20 - mn)) and not rep[20 - mn:].any())
lb_boards = cand[np.array(exact, bool)] if len(cand) else cand
rng = np.random.default_rng(9)
lb_b = np.repeat(lb_boards, 4)
lb_hold = rng.integers(0, 8, len(lb_b))
lb_bag = rng.integers(1, 128, len(lb_b))
size = b4meta["size"]
L = np.memmap(os.path.join(B4DIR, "layers.f32"), np.float32, "r", shape=(b4meta["max_n"], size))
bidx = (((b4s[lb_b] * 20 + min_np[lb_b]) * 8 + lb_hold) * 127 + (lb_bag - 1)).astype(np.int64)
order = np.argsort(bidx)
lb_exact = np.empty((len(bidx), b4meta["max_n"]), np.float32)
for n in range(b4meta["max_n"]):
    lb_exact[order, n] = L[n][bidx[order]]
LB = (torch.from_numpy(lb_b).to(dev), torch.from_numpy(lb_hold).to(dev), torch.from_numpy(lb_bag).to(dev))
LB_EX = torch.from_numpy(lb_exact).to(dev)
LB_TEST = torch.from_numpy(test_np[lb_b]).to(dev)
result["lower_bound_set"] = {"b4_shape_boards": int(len(cand)), "b4_exact_boards": int(len(lb_boards)),
                             "states": int(len(lb_b)), "test_states": int(LB_TEST.sum().item()),
                             "mean_B4_P1": round(float(lb_exact[:, 0].mean()), 4)}
log("lower bound set", json.dumps(result["lower_bound_set"]))


def lower_bound(models):
    res = {}
    vals = {name: [net_value(m, ROOT_ROWS[LB[0]], LB[1], LB[2]), bk] for (name, m), bk in zip(models.items(), backup(list(models.values()), *LB))}
    for name, (v0, v1) in vals.items():
        for label, v in (("depth0", v0), ("depth1", v1)):
            row = {}
            for n in range(LB_EX.shape[1]):
                gap = v[:, n] - LB_EX[:, n]
                row[f"P{n + 1}"] = {"violation_pct": round(100 * (gap < -0.01).float().mean().item(), 2),
                                    "violation_pct_test": round(100 * (gap[LB_TEST] < -0.01).float().mean().item(), 2),
                                    "mean_gap": round(gap.mean().item(), 4), "mean_full": round(v[:, n].mean().item(), 4),
                                    "mean_B4": round(LB_EX[:, n].mean().item(), 4)}
            res[f"{name}/{label}"] = row
    return res


# ---------------- training ----------------
gte = torch.Generator(device=dev); gte.manual_seed(77)
TEST_S = sample(TEST_B, 20_000, gte)
TRAIN_S = sample(TRAIN_B, 20_000, gte)
torch.manual_seed(SEED)
models = {k: MLP(f).to(dev) for k, f in FEATS.items()}
result["input_features"] = {k: m.nf for k, m in models.items()}
targets = {k: copy.deepcopy(m).eval() for k, m in models.items()}
opts = {k: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-5) for k, m in models.items()}
mdir = os.path.join(WORK, "m5b-models")
os.makedirs(mdir, exist_ok=True)
curve = []


def probe(step, t0):
    for m in models.values():
        m.eval()
    row = {"step": step, "minutes": round((time.time() - t0) / 60, 1)}
    names = list(models)
    for label, st in (("test", TEST_S), ("train", TRAIN_S)):
        preds = {k: net_value(m, ROOT_ROWS[st[0]], st[1], st[2]) for k, m in models.items()}
        bks = dict(zip(names, backup([models[k] for k in names], *st)))
        for k in names:
            res = (preds[k] - bks[k]).abs().mean(0)
            row[f"{label}_{k}_residual"] = [round(x, 5) for x in res.tolist()]
            row[f"{label}_{k}_mean"] = [round(x, 4) for x in preds[k].mean(0).tolist()]
        row[f"{label}_AB_absdiff"] = [round(x, 5) for x in (preds["A"] - preds["B"]).abs().mean(0).tolist()]
    row["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    curve.append(row)
    log(json.dumps(row))
    for m in models.values():
        m.train()


t0 = time.time()
gtr = torch.Generator(device=dev); gtr.manual_seed(100 + SEED)
children_seen = 0
for s in range(STEPS):
    if s % SYNC == 0:
        for k in models:
            targets[k].load_state_dict(models[k].state_dict())
    if s % 10_000 == 0:
        probe(s, t0)
        result["curve"] = curve; save()
    lr = 1e-3 * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / STEPS)) + 1e-6
    bi, hold, bag = sample(TRAIN_B, BATCH, gtr)
    ys = backup([targets[k] for k in models], bi, hold, bag, chunk=BATCH)
    rows = ROOT_ROWS[bi]
    for (k, m), y in zip(models.items(), ys):
        for pg in opts[k].param_groups:
            pg["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(rows, hold, bag).float()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        opts[k].zero_grad(set_to_none=True)
        loss.backward()
        opts[k].step()
    if s == 199:
        torch.cuda.synchronize()
        log(f"200 steps in {time.time() - t0:.0f}s; est total {(time.time() - t0) / 200 * STEPS / 60:.0f} min")
probe(STEPS, t0)
result["train_minutes"] = round((time.time() - t0) / 60, 1)
for k, m in models.items():
    torch.save(m.state_dict(), os.path.join(mdir, f"{k}_s{STEPS}_seed{SEED}.pt"))
    m.eval()
result["curve"] = curve
result["lower_bound"] = lower_bound(models)
log("lower bound", json.dumps(result["lower_bound"]))
result["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
result["total_minutes"] = round((time.time() - t_start) / 60, 1)
save()
log("done")
