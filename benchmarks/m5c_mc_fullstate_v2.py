"""M5c MC check on REAL full replay states, v2 (fixes the 5 statistical problems of m5c_mc_fullstate.py, research doc
§10.10c "独立の見直し（Fable）: 状態の組み立て").

Usage: <venv python> m5c_mc_fullstate_v2.py <model.pt> <out.json> [--per-cell 100] [--episodes 32] [--cap 300]
                                           [--threads 6] [--seed 20261214] [--beam 8] [--boot 1000] [--boot-human 300]
                                           [--gpu-gb 2.5]

Data: benchmarks/results/m2/boards_full.jsonl (replay_full_state.py). Its "id" is already an anonymized round hash;
it is mapped to an integer game index at load and never printed or written. Legal states only (<= 20 rows, no full
row). Held-out: the M5c nets are trained only on synthetic pool boards (pilot graph, m5b/m5c pools), never on replay
states, so every replay round is held out. As a split-by-replay-id robustness check, the main mean gaps are also
reported separately for the two halves of the rounds (sha256(id) parity, computed in memory).

What changed against m5c_mc_fullstate.py (numbering = review items):
 1. Per-start metrics (MAE, Spearman, Pearson, share |diff| > 0.05, calibration) are computed ONLY in draw mode "bag"
    (later draws random from the real bag state), where the matched prediction (expectation over future pieces) is the
    quantity each start's played rate estimates. Mode "queue" (real next 5 pieces forced) reports mean gaps only.
    Every per-start metric has a noise-only reference (played replaced by Binomial(E, pred) / E).
 2. Population weighting: stratified sample (min-height bucket x hold class, --per-cell states drawn from ALL legal
    states of the cell, duplicates included, i.e. by real frequency); each estimate is the stratified estimator
    sum_c (N_c / N) * mean_c, N_c = number of legal real states in cell c. Subgroups use the shares of their cells.
 3. Spearman uses tie-averaged (weighted mid-) ranks.
 4. CIs come from a cluster bootstrap over games (round ids): games are resampled with replacement (multinomial over
    all rounds), every start / state of a game gets the game's multiplicity; stratum shares stay fixed. Human labels:
    states whose round has < k pieces left are reported three ways: complete windows only (old), censored states
    whose outcome is unknown counted as negative (= game end is a failure) and as positive (bounds). Censored states
    with a T-spin inside the remaining pieces are known positives in both bound variants.
 5. AUC stratified by hold class (empty / T / other) x "T still in the bag state incl. cur" (pooled stratified AUC =
    pair-weighted mean of within-stratum AUCs), and for P1_cur additionally x (cur == T).

Policies (lookahead logic of m5c_mc_lookahead.py, reused): d0 = greedy (cur known), d1 = cur + 1 known next piece
(beam --beam). Both use the SAME piece sequence per episode (paired). Sequences: first piece = cur; mode queue: draws
2..6 = real next 5, then random from the bag state; mode bag: draws 2.. random from the real bag remainder, then fresh
bags. pred_cur = net value with cur known (max over cur's children of the greedy step score) = matched prediction.
New temp files only: m5c-mcfs2-<pid>-in/out.bin in results/m2 (removed at exit).
"""
import hashlib
import json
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


MODEL, OUTJ = args[0], args[1]
PER_CELL, EPIS, CAP = opt_arg("--per-cell", 100), opt_arg("--episodes", 32), opt_arg("--cap", 300)
THREADS, SEED, BEAM = opt_arg("--threads", 6), opt_arg("--seed", 20261214), opt_arg("--beam", 8)
NBOOT, NBOOT_H, BLOCK = opt_arg("--boot", 1000), opt_arg("--boot-human", 300), opt_arg("--block", 4000)
GPU_GB = opt_arg("--gpu-gb", 2.5)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN, HOLD_EMPTY, TARGETS, TIDX = 5, 7, (1, 2, 3, 4, 5), 5
PIECES = "ijlostz"  # 0..6 = I J L O S T Z (FullBoard.cs)
HBUCKETS = [(0, 2), (3, 5), (6, 9), (10, 20)]
HOLDCLS = ["empty", "T", "other"]
KS = (7, 14)
DEPTHS = (0, 1)
torch.set_num_threads(THREADS)
dev = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88
TMP_IN, TMP_OUT = os.path.join(M2, f"m5c-mcfs2-{os.getpid()}-in.bin"), os.path.join(M2, f"m5c-mcfs2-{os.getpid()}-out.bin")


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


# ---------------- encoding A + model (identical to m5c_fullboard_fvi.py) ----------------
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
    out = np.empty((len(rows20), MAXN), np.float32)
    for k in range(0, len(rows20), 1 << 20):  # bounded host->device chunks (GPU budget)
        sl = slice(k, k + (1 << 20))
        out[sl] = net_value(model, torch.from_numpy(rows20[sl].astype(np.int16)).to(dev), torch.from_numpy(hold[sl].astype(np.int64)).to(dev),
                            torch.from_numpy(bag[sl].astype(np.int64)).to(dev)).cpu().numpy()
    return out


def q_cur(model, rows20, hold, cur, bagrem):
    """(identical to m5c_mc_fullstate.py) Net value with the current piece known: max over cur's children of the greedy
    step score for each target n (spin child -> P_{n-1}, 1 for n = 1; else P_n). Dead start -> 0."""
    S = len(rows20)
    out = np.zeros((S, MAXN), np.float64)
    nbag = np.where(bagrem == 0, 127, bagrem)
    for k0 in range(0, S, 40000):
        sl = slice(k0, min(S, k0 + 40000))
        recs = np.zeros(sl.stop - sl.start, REC)
        recs["rows"][:, :20], recs["hold"], recs["bag"] = rows20[sl], hold[sl], 1 << cur[sl]
        owner, ch = run_expand(recs)
        assert (ch["drawn"] == cur[sl][owner]).all()
        v = value_np(model, ch["rows"][:, :20], ch["hold"], nbag[sl][owner]).astype(np.float64)
        spin = (ch["kind"] != 0)[:, None]
        sc = np.where(spin, np.concatenate([np.ones((len(ch), 1)), v[:, :-1]], 1), v)
        part = np.zeros((sl.stop - sl.start, MAXN))
        np.maximum.at(part, owner, sc)
        out[sl] = part
        del ch, v, sc
    return out


# ---------------- lookahead play (decide / play_la identical to m5c_mc_lookahead.py) ----------------
def gen_seq_forced(bag0, forced, length, rng):
    """Piece sequence per episode and the bag set after each draw. forced [NE, F]: piece per draw index (-1 = random,
    uniform from the bag state; refill 127 at empty). A forced piece must be in the bag state (checked)."""
    ne = len(bag0)
    F = forced.shape[1]
    seq = np.zeros((ne, length), np.int8)
    after = np.zeros((ne, length), np.int16)
    bag = bag0.astype(np.int64).copy()
    for t in range(length):
        members = ((bag[:, None] >> np.arange(7)) & 1).astype(np.float64)
        u = rng.random(ne)[:, None] * members.sum(1, keepdims=True)
        p = (np.cumsum(members, 1) <= u).sum(1)
        if t < F:
            p = np.where(forced[:, t] >= 0, forced[:, t], p)
        assert ((bag >> p) & 1).all(), "forced piece not in bag state"
        rest = bag & ~(1 << p)
        bag = np.where(rest == 0, 127, rest)
        seq[:, t], after[:, t] = p, bag
    return seq, after


HASH_W = np.random.default_rng(7).integers(1, 2 ** 62, 22, dtype=np.uint64) | np.uint64(1)
STAT = {"expanded_states": 0, "children": 0, "expand_calls": 0}


def group_argmax(root, score, n_root):
    out = np.full(n_root, -1, np.int64)
    if len(root):
        order = np.lexsort((-score, root))
        firsts = order[np.r_[0, np.nonzero(np.diff(root[order]))[0] + 1]]
        out[root[firsts]] = firsts
    return out


def decide(model, rows, hold, rem, seqs, afters, depth, beam):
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
        owner, ch = run_expand(recs)
        STAT["expanded_states"] += len(recs); STAT["children"] += len(ch); STAT["expand_calls"] += 1
        tot = len(ch)
        if tot == 0:
            break
        root = f_root[owner]
        spin = ch["kind"] != 0
        crem = f_rem[owner] - spin.astype(np.int64)
        v = value_np(model, ch["rows"][:, :20], ch["hold"], afters[root, k].astype(np.int64))
        score = np.where(crem <= 0, np.float32(1), v[np.arange(tot), np.clip(crem - 1, 0, MAXN - 1)]).astype(np.float32)
        if k == 0:
            c0 = (ch["rows"].copy(), ch["hold"].astype(np.int64), spin.copy(), ch["action"] != 1)
            first = np.arange(tot)
        else:
            first = f_first[owner]
        best = group_argmax(root, score, R)
        upd = (best >= 0) & ~done
        choice[upd] = first[best[upd]]
        hit = np.zeros(R, bool)
        hit[root[crem <= 0]] = True
        done |= hit
        if k == depth:
            break
        sub = np.nonzero(~done[root])[0]
        if len(sub) == 0:
            break
        key = (ch["rows"][sub, :20].astype(np.uint64) * HASH_W[None, :20]).sum(1) + ch["hold"][sub].astype(np.uint64) * HASH_W[20] \
            + crem[sub].astype(np.uint64) * HASH_W[21]
        o = np.lexsort((key, root[sub]))
        rs, ks = root[sub][o], key[o]
        uniq = np.r_[True, (rs[1:] != rs[:-1]) | (ks[1:] != ks[:-1])]
        sub = sub[o[uniq]]
        o = np.lexsort((-score[sub], root[sub]))
        rs = root[sub][o]
        rank = np.arange(len(rs)) - np.searchsorted(rs, rs, side="left")
        keep = sub[o[rank < beam]]
        f_rows, f_hold, f_root, f_rem, f_first = ch["rows"][keep], ch["hold"][keep].astype(np.int64), root[keep], crem[keep], first[keep]
    has = choice >= 0
    c = choice[has]
    return has, (c0[0][c], c0[1][c], c0[2][c], c0[3][c]) if c0 is not None else None


def play_la(model, rows0, hold0, tgt, cap, seq, after, depth, beam):
    NE = len(rows0)
    rows = np.zeros((NE, 40), np.uint16)
    rows[:, :20] = rows0.astype(np.uint16)
    hold = hold0.astype(np.int64).copy()
    spins = np.zeros(NE, np.int64); pieces = np.zeros(NE, np.int64); pos = np.zeros(NE, np.int64)
    end = np.zeros(NE, np.int8)
    ks = np.arange(depth + 1)
    while (end == 0).any():
        act_all = np.nonzero(end == 0)[0]
        for b in range(0, len(act_all), BLOCK):
            act = act_all[b:b + BLOCK]
            idx = pos[act, None] + ks[None, :]
            has, c = decide(model, rows[act], hold[act], np.minimum(tgt[act] - spins[act], MAXN),
                            seq[act[:, None], idx], after[act[:, None], idx], depth, beam)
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


def heights_np(rows20):
    occ = ((rows20[:, :, None].astype(np.int32) >> np.arange(10)) & 1)
    return (occ * np.arange(1, 21)[None, :, None]).max(1)


# ---------------- statistics ----------------
def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def ci_pair(boot):
    boot = np.asarray(boot, np.float64)
    boot = boot[np.isfinite(boot)]
    return [r4(np.percentile(boot, 2.5)), r4(np.percentile(boot, 97.5))] if len(boot) > 10 else None


def wmidrank(x, w):
    """Weighted mid-ranks (ties averaged): cumulative weight below + half the weight of the tie group."""
    u, inv = np.unique(x, return_inverse=True)
    wg = np.bincount(inv, w, minlength=len(u))
    below = np.cumsum(wg) - wg
    return (below + wg / 2)[inv]


def wpearson(a, b, w):
    sw = w.sum()
    if sw <= 0:
        return np.nan
    ma, mb = (w * a).sum() / sw, (w * b).sum() / sw
    va, vb = (w * (a - ma) ** 2).sum(), (w * (b - mb) ** 2).sum()
    return (w * (a - ma) * (b - mb)).sum() / np.sqrt(va * vb) if va > 0 and vb > 0 else np.nan


def wspearman(a, b, w):
    return wpearson(wmidrank(a, w), wmidrank(b, w), w)


class Strat:
    """Stratified estimator over sampled starts with game-cluster bootstrap. cell [S] in 0..C-1, game [S]."""

    def __init__(self, cell, game, n_games, pop_counts, nboot, rng):
        self.cell, self.game, self.C = cell, game, len(pop_counts)
        self.pop = pop_counts.astype(np.float64)
        M = rng.multinomial(n_games, np.full(n_games, 1.0 / n_games), size=nboot).astype(np.float64)
        self.mult = M[:, game]                      # [B, S]
        self.onehot = np.zeros((len(cell), self.C))
        self.onehot[np.arange(len(cell)), cell] = 1

    def weights(self, mask, pop=None):
        """Per-start population weight N_c / n_c (within mask)."""
        pop = self.pop if pop is None else pop
        n_c = np.bincount(self.cell[mask], minlength=self.C).astype(np.float64)
        w = np.zeros(len(self.cell))
        w[mask] = (pop / np.maximum(n_c, 1))[self.cell[mask]]
        return w

    def est(self, X, mask, pop=None):
        """X [S, K]. Returns point [K], boot [B, K] of sum_c share_c * mean_c(X) over cells present in mask."""
        pop = self.pop if pop is None else pop
        oh = self.onehot * mask[:, None]
        present = oh.sum(0) > 0
        share = np.where(present, pop, 0)
        share = share / share.sum()
        num = oh.T @ X                                  # [C, K]
        den = oh.sum(0)
        mean_c = num / np.maximum(den, 1)[:, None]
        point = (share[:, None] * mean_c).sum(0)
        bnum = np.stack([self.mult @ (oh[:, c, None] * X) for c in range(self.C)], 1)  # [B, C, K]
        bden = self.mult @ oh                           # [B, C]
        bmean = np.where(bden[:, :, None] > 0, bnum / np.maximum(bden, 1e-12)[:, :, None], mean_c[None])  # empty cell -> full-sample mean
        boot = (share[None, :, None] * bmean).sum(1)
        return point, boot


def weighted_auc(inv, ngrp, y, w):
    """AUC with score tie groups inv (sorted ascending by score), y bool, weights w. Returns (auc, numerator, pairs)."""
    wp = np.bincount(inv, w * y, minlength=ngrp)
    wn = np.bincount(inv, w * (~y), minlength=ngrp)
    below = np.cumsum(wn) - wn
    num = (wp * (below + 0.5 * wn)).sum()
    pairs = wp.sum() * wn.sum()
    return (num / pairs if pairs > 0 else np.nan), num, pairs


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    rng = np.random.default_rng(SEED)

    # ---------------- load real states (round ids -> integer index in memory only) ----------------
    gid_of, half_of, G, I, R, HD, CUR, BR, NX, SPIN = {}, [], [], [], [], [], [], [], [], []
    n_lines, n_illegal = 0, 0
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n_lines += 1
        rws = list(e["rows"])
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        if e["id"] not in gid_of:
            gid_of[e["id"]] = len(gid_of)
            half_of.append(hashlib.sha256(("m5c-fs2-split:" + e["id"]).encode()).digest()[0] & 1)
        g = gid_of[e["id"]]
        tspin = e["placed"] == "t" and e["spin"] in ("normal", "mini") and e["lines"] >= 1
        legal = len(rws) <= 20 and all(0 <= v < 1023 for v in rws)
        n_illegal += not legal
        G.append(g); I.append(e["i"]); SPIN.append(tspin)
        R.append((rws + [0] * (20 - len(rws))) if legal else [-1] * 20)
        HD.append(HOLD_EMPTY if e["hold"] is None else PIECES.index(e["hold"]))
        CUR.append(PIECES.index(e["cur"]))
        BR.append(sum(1 << PIECES.index(c) for c in e["bag_rem"]))
        NX.append([PIECES.index(c) for c in e["next"]])
    n_games = len(gid_of)
    del gid_of  # nothing derived from the ids leaves this function except the integer index and the split parity
    G, I, SPIN, HALF = np.array(G), np.array(I), np.array(SPIN), np.array(half_of)
    R, HD, CUR, BR, NX = np.array(R, np.int64), np.array(HD, np.int64), np.array(CUR, np.int64), np.array(BR, np.int64), np.array(NX, np.int64)
    legal = R[:, 0] >= 0
    assert ((BR >> CUR) & 1 == 0).all() and NX.shape[1] == 5
    order_ok = bool(np.all((G[1:] != G[:-1]) | (I[1:] == I[:-1] + 1)))
    log("loaded", n_lines, "illegal", n_illegal, "games", n_games, "order_ok", order_ok)
    assert order_ok

    L = np.nonzero(legal)[0]
    mnh = heights_np(R[L]).min(1)
    hb = np.digitize(mnh, [3, 6, 10])
    hc = np.where(HD[L] == HOLD_EMPTY, 0, np.where(HD[L] == TIDX, 1, 2))
    cellL = hb * 3 + hc
    pop = np.bincount(cellL, minlength=12)
    pop_half = [np.bincount(cellL[HALF[G[L]] == h], minlength=12) for h in (0, 1)]
    gL = G[L]

    pre_all = value_np(model, R[L], HD[L], BR[L] | (1 << CUR[L])).astype(np.float64)
    log("pre-draw values done")
    cur_all = q_cur(model, R[L], HD[L], CUR[L], BR[L])
    log("cur-conditioned values done")

    result = {"config": {"model": os.path.relpath(MODEL, ROOT), "per_cell": PER_CELL, "episodes": EPIS, "cap": CAP, "seed": SEED,
                         "beam": BEAM, "depths": list(DEPTHS), "boot": NBOOT, "boot_human": NBOOT_H, "threads": THREADS,
                         "notes": ["pred = pred_cur (net value with cur known) = matched prediction for both draw modes",
                                   "d0 = greedy, d1 = cur + 1 known next piece (beam); both lower bounds of the optimum; same sequences (paired)",
                                   "estimates: stratified (min-height bucket x hold class), shares = real legal-state frequencies",
                                   "CIs: 95% percentile, game(round)-cluster bootstrap, stratum shares fixed",
                                   "mode queue: mean gaps only (review item 1); per-start metrics only in mode bag",
                                   "held-out: the net never trained on replay states (synthetic pool only); split_half = round-id hash halves",
                                   "garbage is ignored; no normal line clears in the net's world"]},
              "source": {"lines": n_lines, "illegal_dropped": n_illegal, "legal": int(len(L)), "games": n_games},
              "population_cells": {f"h{a}-{b}_{cn}": {"legal_states": int(pop[j * 3 + c]), "share": r4(pop[j * 3 + c] / pop.sum())}
                                   for j, (a, b) in enumerate(HBUCKETS) for c, cn in enumerate(HOLDCLS)}}

    # ---------------- Part B: human labels (whole population, cluster bootstrap) ----------------
    hrng = np.random.default_rng([SEED, 5])
    Mh = hrng.multinomial(n_games, np.full(n_games, 1.0 / n_games), size=NBOOT_H).astype(np.float64)
    last = np.zeros(n_games, np.int64)
    np.maximum.at(last, G, np.arange(len(G)))  # last index per game
    cs = np.r_[0, np.cumsum(SPIN)]
    bagT = (((BR[L] | (1 << CUR[L])) >> TIDX) & 1).astype(np.int64)   # T still in the bag state incl. cur
    curT = (CUR[L] == TIDX).astype(np.int64)
    strat_hb = hc * 2 + bagT                       # hold class x T in bag   (6)
    strat_hbc = strat_hb * 2 + curT                # x cur == T               (12)
    strat_names_hb = [f"hold_{HOLDCLS[s // 2]}_bagT{s % 2}" for s in range(6)]
    strat_names_hbc = [f"hold_{HOLDCLS[s // 4]}_bagT{(s // 2) % 2}_curT{s % 2}" for s in range(12)]
    scores = {"P1_cur": cur_all[:, 0], "P1_pre": pre_all[:, 0],
              "baseline_cur_or_hold_is_T": ((CUR[L] == TIDX) | (HD[L] == TIDX)).astype(np.float64),
              "baseline_neg_min_height": -mnh.astype(np.float64)}

    def auc_block(m, y, strata, snames, nm):
        """overall + per-stratum + pooled stratified AUC, point and cluster bootstrap."""
        sc_all = scores[nm]
        idx = np.nonzero(m)[0]
        st_ = strata[idx] if strata is not None else None
        parts = [("overall", idx)] + ([(snames[s], idx[st_ == s]) for s in range(len(snames))] if st_ is not None else [])
        prep = []
        for pn, ix in parts:  # compact tie groups per part (computed once, reused by every bootstrap replicate)
            u, inv = np.unique(sc_all[ix], return_inverse=True)
            prep.append((pn, inv, len(u), y[ix], gL[ix]))

        def compute(wfun):
            o, nums, prs = {}, 0.0, 0.0
            for pn, inv, ng, yy, gg in prep:
                a, nu, pr = weighted_auc(inv, ng, yy, wfun(gg))
                o[pn] = a
                if pn != "overall":
                    nums += nu; prs += pr
            if st_ is not None:
                o["stratified_pooled"] = nums / prs if prs > 0 else np.nan
            return o

        point = compute(lambda gg: np.ones(len(gg)))
        boots = [compute(lambda gg, b=b: Mh[b, gg]) for b in range(NBOOT_H)]
        out = {}
        for key_, v in point.items():
            out[key_] = {"auc": r4(v), "ci95": ci_pair([bb[key_] for bb in boots])}
        for pn, inv, ng, yy, gg in prep:
            if pn != "overall":
                out[pn]["states"], out[pn]["positives"] = int(len(yy)), int(yy.sum())
        return out

    def rate_ci(y, m):
        idx = np.nonzero(m)[0]
        yy, gg = y[idx].astype(np.float64), gL[idx]
        bs = [(Mh[b, gg] * yy).sum() / max(Mh[b, gg].sum(), 1e-12) for b in range(NBOOT_H)]
        return {"states": int(len(idx)), "rate": r4(yy.mean()) if len(idx) else None, "ci95": ci_pair(bs)}

    human = {"label": "human placed a T-spin (T, normal/mini, lines >= 1) within the next k pieces incl. this one",
             "variants": {"complete": "states whose round has >= k pieces left (old analysis)",
                          "censored_neg": "all states; unknown outcome at round end = no T-spin (lower bound)",
                          "censored_pos": "all states; unknown outcome at round end = T-spin (upper bound)"},
             "stratifications": {"hold_x_bagT": "hold class (empty/T/other) x T in bag state incl. cur",
                                 "hold_x_bagT_x_curT": "additionally cur == T (P1_cur and baselines only)"}}
    for kk in KS:
        full = (L + kk - 1) <= last[gL]
        avail_end = np.minimum(L + kk, last[gL] + 1)
        seen = (cs[avail_end] - cs[L]) > 0          # T-spin within the observed part of the window
        var = {"complete": (full, seen), "censored_neg": (np.ones(len(L), bool), seen),
               "censored_pos": (np.ones(len(L), bool), seen | ~full)}
        ent = {"states_total": int(len(L)), "censored": int((~full).sum()), "censored_known_positive": int((~full & seen).sum()),
               "censored_by_height_bucket": {f"{a}-{b}": int((~full & (hb == j)).sum()) for j, (a, b) in enumerate(HBUCKETS)}}
        for vn, (m, y) in var.items():
            ve = {"base_rate": rate_ci(y, m),
                  "base_rate_by_height_bucket": {f"{a}-{b}": rate_ci(y, m & (hb == j)) for j, (a, b) in enumerate(HBUCKETS)},
                  "base_rate_by_hold_x_bagT": {strat_names_hb[s]: rate_ci(y, m & (strat_hb == s)) for s in range(6)}}
            for nm in scores:
                ve[nm] = {"pred_mean": r4(scores[nm][m].mean()), "hold_x_bagT": auc_block(m, y, strat_hb, strat_names_hb, nm)}
                if vn == "complete" and nm != "P1_pre":
                    ve[nm]["hold_x_bagT_x_curT"] = auc_block(m, y, strat_hbc, strat_names_hbc, nm)
                if vn == "complete":
                    ve[nm]["by_height_bucket"] = {f"{a}-{b}": auc_block(m & (hb == j), y, None, None, nm)["overall"]
                                                  for j, (a, b) in enumerate(HBUCKETS)}
            ent[vn] = ve
            log(f"human k={kk} {vn}", json.dumps({nm: [ve[nm]["hold_x_bagT"]["overall"]["auc"], ve[nm]["hold_x_bagT"]["stratified_pooled"]["auc"]]
                                                  for nm in scores}))
        human[f"k{kk}"] = ent
    result["human_labels"] = human
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)

    # ---------------- Part A: stratified sample from ALL legal states (frequency) ----------------
    picks, cells = [], {}
    for j, (a, b) in enumerate(HBUCKETS):
        for c, cn in enumerate(HOLDCLS):
            cand = np.nonzero(cellL == j * 3 + c)[0]
            sel = np.sort(rng.choice(cand, min(PER_CELL, len(cand)), replace=False))
            cells[f"h{a}-{b}_{cn}"] = {"legal_states": int(len(cand)), "picked": int(len(sel)),
                                       "picked_games": int(len(np.unique(gL[sel])))}
            picks.append(sel)
    P = np.concatenate(picks)
    S = len(P)
    log("picked", S, json.dumps({k: v["picked"] for k, v in cells.items()}))
    result["cells"] = cells
    rows_s, hold_s, cur_s, br_s, nx_s = R[L[P]], HD[L[P]], CUR[L[P]], BR[L[P]], NX[L[P]]
    pred, pred_pre = cur_all[P], pre_all[P]
    bag0 = br_s | (1 << cur_s)
    cell_s, game_s, half_s, hb_s, hc_s = cellL[P], gL[P], HALF[gL[P]], hb[P], hc[P]
    st = Strat(cell_s, game_s, n_games, pop, NBOOT, np.random.default_rng([SEED, 9]))
    allm = np.ones(S, bool)
    groups = {"overall": (allm, None)}
    for j, (a, b) in enumerate(HBUCKETS):
        groups[f"h{a}-{b}"] = (hb_s == j, None)
    for c, cn in enumerate(HOLDCLS):
        groups[f"hold_{cn}"] = (hc_s == c, None)
    for j, (a, b) in enumerate(HBUCKETS):
        for c, cn in enumerate(HOLDCLS):
            groups[f"cell_h{a}-{b}_{cn}"] = (cell_s == j * 3 + c, None)
    for h in (0, 1):
        groups[f"split_half{h}"] = (half_s == h, pop_half[h])

    NE = S * EPIS * len(TARGETS)
    tgt = np.repeat(np.array(TARGETS), S * EPIS)
    ep = np.tile(np.repeat(np.arange(S), EPIS), len(TARGETS))
    sim_rng = np.random.default_rng([SEED, 11])
    per_start = {"cell": cell_s.tolist(), "game_index": game_s.tolist(), "pred_cur": np.round(pred, 4).tolist(),
                 "pred_pre": np.round(pred_pre, 4).tolist()}
    result["mc"] = {}
    for mi, mode in enumerate(("queue", "bag")):
        forced = np.full((S, 6), -1, np.int64)
        forced[:, 0] = cur_s
        if mode == "queue":
            forced[:, 1:] = nx_s
        seq, after = gen_seq_forced(bag0[ep], forced[ep], CAP + max(DEPTHS) + 8, np.random.default_rng([SEED, 77, mi]))
        assert (seq[:, 0] == cur_s[ep]).all()
        played, mres = {}, {"policies": {}}
        for d in DEPTHS:
            t0 = time.time()
            st0 = dict(STAT)
            spins, pieces, end = play_la(model, rows_s[ep], hold_s[ep], tgt, CAP, seq, after, d, BEAM)
            played[d] = np.stack([(spins[tgt == n] >= n).reshape(S, EPIS).mean(1) for n in TARGETS], 1)
            mres["policies"][f"d{d}"] = {"minutes": round((time.time() - t0) / 60, 2),
                                         "expanded_states": STAT["expanded_states"] - st0["expanded_states"],
                                         **{f"P{n}": {"end_target_dead_cap": [int(((end == k) & (tgt == n)).sum()) for k in (1, 2, 3)],
                                                      "pieces_mean": round(float(pieces[tgt == n].mean()), 2)} for n in TARGETS}}
            per_start[f"played_{mode}_d{d}"] = np.round(played[d], 4).tolist()
            log(mode, f"d{d}", f"{mres['policies'][f'd{d}']['minutes']} min")
        # mean gaps: columns per n = pred, d0, d1, pred-d0, pred-d1, d1-d0
        X = np.concatenate([np.stack([pred[:, j], played[0][:, j], played[1][:, j], pred[:, j] - played[0][:, j],
                                      pred[:, j] - played[1][:, j], played[1][:, j] - played[0][:, j]], 1) for j in range(MAXN)], 1)
        names = ["pred", "played_d0", "played_d1", "pred_minus_d0", "pred_minus_d1", "d1_minus_d0"]
        mres["means"] = {}
        for gname, (gm, gpop) in groups.items():
            pt, bt = st.est(X, gm, gpop)
            ge = {"starts": int(gm.sum()), "games": int(len(np.unique(game_s[gm])))}
            for j, n in enumerate(TARGETS):
                ge[f"P{n}"] = {nm: {"est": r4(pt[j * 6 + q]), "ci95": ci_pair(bt[:, j * 6 + q])} for q, nm in enumerate(names)}
            mres["means"][gname] = ge
        mres["means_format"] = "population-weighted mean (stratified) and 95% game-cluster bootstrap CI"
        if mode == "bag":
            # per-start metrics (review items 1-3): weighted, tie-averaged Spearman, cluster CI, noise-only reference
            w0 = st.weights(allm)
            pm = {}
            for d in DEPTHS:
                for j, n in enumerate(TARGETS):
                    pv, ev = pred[:, j], played[d][:, j]
                    dlt = pv - ev
                    sim = sim_rng.binomial(EPIS, np.clip(pv, 0, 1)[None, :].repeat(100, 0)) / EPIS

                    def mets(w, ev_=ev):
                        dd = pv - ev_
                        return np.array([(w * np.abs(dd)).sum() / w.sum(), wspearman(pv, ev_, w), wpearson(pv, ev_, w),
                                         (w * (np.abs(dd) > 0.05)).sum() / w.sum(), (w * (dd > 0.05)).sum() / w.sum(),
                                         (w * (dd < -0.05)).sum() / w.sum()])
                    pt = mets(w0)
                    bt = np.array([mets(w0 * st.mult[b]) for b in range(min(NBOOT, 300))])
                    noise = np.nanmean(np.array([mets(w0, sim[r]) for r in range(len(sim))]), 0)
                    mn_ = ["mae", "spearman_tieavg", "pearson", "share_absdiff_gt_0.05", "share_pred_over_gt_0.05", "share_pred_under_gt_0.05"]
                    e = {k_: {"est": r4(pt[q]), "ci95": ci_pair(bt[:, q]), "noise_only": r4(noise[q])} for q, k_ in enumerate(mn_)}
                    # weighted calibration by pred bin (gap CI by cluster bootstrap)
                    edges = np.array([0, .2, .4, .6, .8, .9, .95, .99, 1.0001])
                    bi = np.digitize(pv, edges) - 1
                    cal = []
                    for k_ in range(len(edges) - 1):
                        mk = bi == k_
                        if mk.sum() < 5:
                            continue
                        wk = w0 * mk
                        bg = [(wk * st.mult[b] * dlt).sum() / max((wk * st.mult[b]).sum(), 1e-12) for b in range(min(NBOOT, 300))]
                        cal.append({"bin": [float(edges[k_]), round(float(min(edges[k_ + 1], 1)), 2)], "starts": int(mk.sum()),
                                    "pop_share": r4(wk.sum() / w0.sum()), "pred": r4((wk * pv).sum() / wk.sum()),
                                    "played": r4((wk * ev).sum() / wk.sum()), "gap_ci95": ci_pair(bg)})
                    e["calibration_weighted"] = cal
                    pm[f"d{d}_P{n}"] = e
            mres["per_start_metrics"] = pm
            mres["per_start_note"] = ("population-weighted over starts; spearman = weighted Pearson of weighted mid-ranks (ties averaged); "
                                      "noise_only = same metric with played ~ Binomial(episodes, pred)/episodes (a perfect net's value)")
        result["mc"][mode] = mres
        log(mode, json.dumps({f"P{n}": [mres["means"]["overall"][f"P{n}"][k_]["est"] for k_ in ("pred", "played_d0", "played_d1")] for n in TARGETS}))
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    result["summary_overall"] = {mode: {f"P{n}": {k_: [result["mc"][mode]["means"]["overall"][f"P{n}"][k_]["est"],
                                                        result["mc"][mode]["means"]["overall"][f"P{n}"][k_]["ci95"]]
                                                   for k_ in ("pred", "played_d0", "played_d1", "pred_minus_d0", "pred_minus_d1")}
                                         for n in TARGETS} for mode in ("queue", "bag")}
    result["per_start"] = per_start
    result["expand_stats"] = STAT
    result["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("done", os.path.basename(OUTJ))


try:
    main()
finally:
    for f in (TMP_IN, TMP_OUT):
        if os.path.exists(f):
            os.remove(f)
