"""M5c MC check with a lookahead policy over the known next pieces (follow-up of m5c_mc_replay.py).

Usage: <venv python> m5c_mc_lookahead.py <model.pt> <out.json> [--starts 200] [--episodes 32] [--depths 0,1,2,3]
                                         [--beam 8] [--cap 300] [--threads 6] [--seed 20261214] [--sel-starts 500]

Start groups: selected exactly as m5c_mc_replay.py does (same seed, same rng call order, --sel-starts 500), then a
fixed random subset of --starts per group is used (subset rng = seed + 1). The reproduction is checked against the
per-start predictions stored in the m5c_mc_replay.py result (--ref).
Policy with depth d: the piece sequence of every episode is drawn in advance (7-bag, same law as the greedy check).
At each step the current piece and the next d pieces are known. All successors of the current piece are expanded
(fullboard-expand, incl. hold actions); for the following d known pieces a beam of --beam distinct states per root
(ranked by the net value P_remaining, T-spin decrement, target reached = 1) is expanded. The first move of the best
depth-d leaf is played (leaf = net P_remaining with the bag set after those draws; dead ends vanish = 0; if a line
reaches the target inside the horizon it is taken at once). d = 0 is the greedy policy of m5c_mc_replay.py.
All depths use the same starts and the same piece sequences (paired). Every policy is a legal policy for a player
who sees >= d next pieces, so played is still a lower bound of the optimum with 5 known next pieces.
New temp files only: m5c-mcla-<pid>-in/out.bin in results/m2 (removed at exit).
"""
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
STARTS, EPIS, CAP = opt_arg("--starts", 200), opt_arg("--episodes", 32), opt_arg("--cap", 300)
SEL_STARTS = opt_arg("--sel-starts", 500)  # start selection is reproduced with the m5c_mc_replay.py value, then subsampled
DEPTHS = [int(x) for x in opt_arg("--depths", "0,1,2,3").split(",")]
BEAM, BLOCK = opt_arg("--beam", 8), opt_arg("--block", 4000)
REF = opt_arg("--ref", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "results", "m5c-mc-replay-20261214.json"))
THREADS, SEED = opt_arg("--threads", 6), opt_arg("--seed", 20261214)
LATE_W, LATE_LEN, LATE_MIN = opt_arg("--late-walkers", 2000), opt_arg("--late-len", 60), opt_arg("--late-min", 20)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN, HOLD_EMPTY, TARGETS = 5, 7, (1, 2, 3, 4, 5)
torch.set_num_threads(THREADS)
dev = torch.device("cuda")
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88
TMP_IN, TMP_OUT = os.path.join(M2, f"m5c-mcla-{os.getpid()}-in.bin"), os.path.join(M2, f"m5c-mcla-{os.getpid()}-out.bin")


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




# ---------------- lookahead play ----------------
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


HASH_W = np.random.default_rng(7).integers(1, 2 ** 62, 22, dtype=np.uint64) | np.uint64(1)
STAT = {"expanded_states": 0, "children": 0, "expand_calls": 0}


def group_argmax(root, score, n_root):
    """index of the first max-score element per root (-1 if none)."""
    out = np.full(n_root, -1, np.int64)
    if len(root):
        order = np.lexsort((-score, root))
        firsts = order[np.r_[0, np.nonzero(np.diff(root[order]))[0] + 1]]
        out[root[firsts]] = firsts
    return out


def decide(model, rows, hold, rem, seqs, afters, depth, beam):
    """One decision for a block of roots. rows [R,40], hold [R], rem [R] (1..MAXN), seqs/afters [R, depth+1].
    Returns has [R] and the chosen level-0 child (rows40, hold, spin, placed_flag) for roots with has."""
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
        choice[upd] = first[best[upd]]           # deepest level that still has a live line decides
        hit = np.zeros(R, bool)
        hit[root[crem <= 0]] = True
        done |= hit                              # target reached inside the known horizon
        if k == depth:
            break
        sub = np.nonzero(~done[root])[0]
        if len(sub) == 0:
            break
        # distinct states per root, then top-beam by score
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


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    ref = json.load(open(REF, encoding="utf-8")) if os.path.exists(REF) else None
    groups = select_groups(model, np.random.default_rng(SEED))
    log("selection reproduced", [(g[0], len(g[1])) for g in groups])
    result = {"config": {"model": os.path.relpath(MODEL, ROOT), "starts": STARTS, "sel_starts": SEL_STARTS, "episodes": EPIS, "cap": CAP,
                         "seed": SEED, "targets": list(TARGETS), "depths": DEPTHS, "beam": BEAM,
                         "note": "depth d = current piece + d known next pieces; beam of distinct states per root ranked by net value; "
                                 "leaf = net P_remaining; d=0 = greedy of m5c_mc_replay.py; same starts and piece sequences for all d"},
              "groups": {}}
    per_start = {}
    sub_rng = np.random.default_rng(SEED + 1)
    for gi, (name, r20, hd, bg) in enumerate(groups):
        r20, hd, bg = r20.astype(np.int64), np.asarray(hd, np.int64), np.asarray(bg, np.int64)
        sub = np.sort(sub_rng.choice(len(r20), min(STARTS, len(r20)), replace=False))
        pred_all = value_np(model, r20, hd, bg)
        res = {"starts": int(len(sub)), "episodes_per_start_per_n": EPIS}
        ref_played = None
        if ref is not None and name in ref.get("per_start", {}):
            rp = np.array([ref["per_start"][name][f"P{n}"]["pred"] for n in TARGETS]).T
            same = rp.shape == pred_all.shape
            res["selection_check"] = {"ref_starts": int(rp.shape[0]), "same_count": bool(same),
                                      "max_abs_pred_diff_vs_ref": round(float(np.abs(rp - pred_all).max()), 5) if same else None}
            if same:
                ref_played = np.array([ref["per_start"][name][f"P{n}"]["played"] for n in TARGETS]).T[sub]
        r20, hd, bg, pred = r20[sub], hd[sub], bg[sub], pred_all[sub].astype(np.float64)
        S = len(sub)
        tgt = np.repeat(np.array(TARGETS), S * EPIS)
        ep = np.tile(np.repeat(np.arange(S), EPIS), len(TARGETS))
        seq, after = gen_seq(bg[ep], CAP + max(DEPTHS) + 8, np.random.default_rng([SEED, 77, gi]))
        played = {}
        ps = {"start_index_in_ref": sub.tolist(), "pred": np.round(pred, 4).tolist()}
        for d in DEPTHS:
            t0 = time.time()
            st0 = dict(STAT)
            spins, pieces, end = play_la(model, r20[ep], hd[ep], tgt, CAP, seq, after, d, BEAM)
            ev = np.stack([(spins[tgt == n] >= n).reshape(S, EPIS).mean(1) for n in TARGETS], 1)
            played[d] = ev
            ps[f"played_d{d}"] = np.round(ev, 4).tolist()
            dres = {"minutes": round((time.time() - t0) / 60, 2), "expanded_states": STAT["expanded_states"] - st0["expanded_states"],
                    "children": STAT["children"] - st0["children"]}
            for j, n in enumerate(TARGETS):
                m = tgt == n
                g = pred[:, j] - ev[:, j]
                e = {"pred_mean": round(float(pred[:, j].mean()), 4), "played_mean": round(float(ev[:, j].mean()), 4),
                     "played_ci95": ci95(ev[:, j]), "pred_minus_played": round(float(g.mean()), 4), "pred_minus_played_ci95": ci95(g),
                     "share_pred_over_played_gt_0.05": round(float((g > 0.05).mean()), 3),
                     "share_pred_under_played_gt_0.05": round(float((g < -0.05).mean()), 3),
                     "end_target_dead_cap": [int(((end == k) & m).sum()) for k in (1, 2, 3)],
                     "pieces_mean": round(float(pieces[m].mean()), 2)}
                if DEPTHS[0] in played and d != DEPTHS[0]:
                    df = ev[:, j] - played[DEPTHS[0]][:, j]
                    e[f"played_minus_d{DEPTHS[0]}"] = round(float(df.mean()), 4)
                    e[f"played_minus_d{DEPTHS[0]}_ci95"] = ci95(df)
                if ref_played is not None:
                    e["ref_greedy_played_mean_same_starts"] = round(float(ref_played[:, j].mean()), 4)
                dres[f"P{n}"] = e
            res[f"d{d}"] = dres
            log(name, f"d={d}", " ".join(f"P{n} pred {dres[f'P{n}']['pred_mean']:.3f} played {dres[f'P{n}']['played_mean']:.3f}" for n in TARGETS),
                f"({dres['minutes']} min)")
            result["groups"][name] = res
            json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
        per_start[name] = ps
    result["summary"] = {name: {f"P{n}": {"pred": g[f"d{DEPTHS[0]}"][f"P{n}"]["pred_mean"],
                                         **{f"played_d{d}": g[f"d{d}"][f"P{n}"]["played_mean"] for d in DEPTHS}} for n in TARGETS}
                         for name, g in result["groups"].items()}
    result["per_start"] = per_start
    result["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("done", OUTJ)


try:
    main()
finally:
    for f in (TMP_IN, TMP_OUT):
        if os.path.exists(f):
            os.remove(f)
