"""M5c MC check on REAL full replay states (cur + hold + next 5 + bag remainder), follow-up of m5c_mc_replay.py.

Usage: <venv python> m5c_mc_fullstate.py <model.pt> <out.json> [--per-cell C] [--episodes E] [--cap C] [--threads T] [--seed S]

Data: benchmarks/results/m2/boards_full.jsonl (replay_full_state.py; anonymized ids only, nothing identifying is read
or written). Legal states only: <= 20 rows, no full row.

Part A (MC). Stratified sample: min column height bucket (0-2, 3-5, 6-9, 10+) x hold class (empty, T, other),
--per-cell distinct states per cell (fewer if a cell is short). Per start and target n = 1..5, E greedy episodes
(policy greedy on P_{n - done}, same expansion/rules as m5c_mc_replay.py) in two draw modes:
  queue  first piece = cur, the next 4..5 draws follow the real next queue, then random from the real bag state
  bag    first piece = cur, later draws random from the real bag remainder, then fresh bags
pred_cur = net value with cur known (max over cur's children of 1 / P_{n-1} / P_n as the greedy step scores) -> the
matched prediction for both modes. pred_pre = net P_n of the pre-draw state (rows, hold, bag_rem + cur) for reference.
The net never sees the next queue; played is a lower bound of the optimum (greedy, no lookahead).

Part B (human sanity). All legal states with a full window: label = the human placed a T-spin (T, spin normal/mini,
lines >= 1: the net's T-spin definition) within the next k pieces (this one included), k = 7, 14. AUC and calibration
of the net's P1 (cur-conditioned and pre-draw). Humans are not optimal and garbage is ignored: ranking check only.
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
PER_CELL, EPIS, CAP = opt_arg("--per-cell", 50), opt_arg("--episodes", 32), opt_arg("--cap", 300)
THREADS, SEED = opt_arg("--threads", 6), opt_arg("--seed", 20261214)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN, HOLD_EMPTY, TARGETS, TIDX = 5, 7, (1, 2, 3, 4, 5), 5
PIECES = "ijlostz"  # 0..6 = I J L O S T Z (FullBoard.cs)
HBUCKETS = [(0, 2), (3, 5), (6, 9), (10, 20)]
HOLDCLS = ["empty", "T", "other"]
KS = (7, 14)
torch.set_num_threads(THREADS)
dev = torch.device("cuda")
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88
TMP_IN, TMP_OUT = os.path.join(M2, f"m5c-mcfs-{os.getpid()}-in.bin"), os.path.join(M2, f"m5c-mcfs-{os.getpid()}-out.bin")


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
    return net_value(model, torch.from_numpy(rows20.astype(np.int16)).to(dev), torch.from_numpy(hold.astype(np.int64)).to(dev),
                     torch.from_numpy(bag.astype(np.int64)).to(dev)).cpu().numpy()


def q_cur(model, rows20, hold, cur, bagrem):
    """Net value with the current piece known: max over cur's children (play / hold-swap / hold-into-empty) of the
    greedy step score for each target n (spin child -> P_{n-1}, 1 for n = 1; else P_n). Dead start -> 0."""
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


def play(model, rows0, hold0, bag0, tgt, cap, rng, forced):
    """Greedy episodes (vectorised), as m5c_mc_replay.py play() plus forced draws: forced [NE, F] piece per draw
    index (-1 = random from the bag state). A forced piece must be in the bag state (checked)."""
    NE = len(rows0)
    F = forced.shape[1]
    rows = np.zeros((NE, 40), np.uint16)
    rows[:, :20] = rows0.astype(np.uint16)
    hold, bag = hold0.astype(np.int64).copy(), bag0.astype(np.int64).copy()
    spins = np.zeros(NE, np.int64)
    pieces = np.zeros(NE, np.int64)
    draws = np.zeros(NE, np.int64)
    end = np.zeros(NE, np.int8)
    while (end == 0).any():
        act = np.nonzero(end == 0)[0]
        members = ((bag[act, None] >> np.arange(7)) & 1).astype(np.float64)
        u = rng.random(len(act))[:, None] * members.sum(1, keepdims=True)
        p = (np.cumsum(members, 1) <= u).sum(1)
        d = draws[act]
        f = np.where(d < F, forced[act, np.minimum(d, F - 1)], -1)
        p = np.where(f >= 0, f, p)
        assert ((bag[act] >> p) & 1).all(), "forced piece not in bag state"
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
        draws[act] += 1
        spins[sel] += spin[c]
        pieces[sel] += (ch["action"][c] != 1)
        end[sel[spins[sel] >= tgt[sel]]] = 1
        end[sel[(spins[sel] < tgt[sel]) & (pieces[sel] >= cap)]] = 3
    return spins, pieces, end


def heights_np(rows20):
    occ = ((rows20[:, :, None].astype(np.int32) >> np.arange(10)) & 1)
    return (occ * np.arange(1, 21)[None, :, None]).max(1)


def rk(x):
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64)


def avg_rank(x):
    """1-based average ranks (ties averaged)."""
    o = np.argsort(x, kind="stable")
    xs = x[o]
    r = np.empty(len(x))
    starts = np.r_[0, np.nonzero(np.diff(xs))[0] + 1]
    ends = np.r_[starts[1:], len(x)]
    for s, e in zip(starts, ends):
        r[o[s:e]] = (s + e + 1) / 2
    return r


def auc(score, y):
    y = y.astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return None
    r = avg_rank(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


EDGES = np.array([0, .05, .2, .4, .6, .8, .9, .95, .99, 1.0001])


def calib(pv, ev, edges=EDGES):
    bins = []
    b = np.digitize(pv, edges) - 1
    for k in range(len(edges) - 1):
        mk = b == k
        if mk.sum():
            x = ev[mk]
            bins.append({"bin": [float(edges[k]), round(float(min(edges[k + 1], 1)), 2)], "count": int(mk.sum()),
                         "pred": round(float(pv[mk].mean()), 4), "observed": round(float(x.mean()), 4),
                         "observed_ci95": round(float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), 4) if mk.sum() > 1 else None})
    return bins


def ci(x):
    return round(float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), 4) if len(x) > 1 else None


def compare(pv, ev, sim_rng):
    d = pv - ev
    corr = float(np.corrcoef(pv, ev)[0, 1]) if pv.std() > 0 and ev.std() > 0 else None
    spear = float(np.corrcoef(rk(pv), rk(ev))[0, 1]) if pv.std() > 0 and ev.std() > 0 else None
    sim = sim_rng.binomial(EPIS, np.clip(pv, 0, 1)[None, :].repeat(200, 0)) / EPIS
    return {"pred_mean": round(float(pv.mean()), 4), "played_mean": round(float(ev.mean()), 4), "played_ci95": ci(ev),
            "gap_mean": round(float(d.mean()), 4), "gap_ci95": ci(d), "mae": round(float(np.abs(d).mean()), 4),
            "pearson": round(corr, 3) if corr is not None else None, "spearman": round(spear, 3) if spear is not None else None,
            "share_absdiff_gt_0.05": round(float((np.abs(d) > 0.05).mean()), 3),
            "share_absdiff_gt_0.05_noise_only": round(float((np.abs(pv[None, :] - sim) > 0.05).mean()), 3),
            "share_pred_over_played_gt_0.05": round(float((d > 0.05).mean()), 3),
            "share_pred_under_played_gt_0.05": round(float((d < -0.05).mean()), 3)}


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    rng = np.random.default_rng(SEED)

    # ---------------- load real states (anonymized ids only) ----------------
    gid_of, G, I, R, HD, CUR, BR, NX, SPIN = {}, [], [], [], [], [], [], [], []
    n_lines, n_illegal = 0, 0
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n_lines += 1
        rws = list(e["rows"])
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        g = gid_of.setdefault(e["id"], len(gid_of))
        tspin = e["placed"] == "t" and e["spin"] in ("normal", "mini") and e["lines"] >= 1
        legal = len(rws) <= 20 and all(0 <= v < 1023 for v in rws)
        if not legal:
            n_illegal += 1
        G.append(g); I.append(e["i"]); SPIN.append(tspin)
        R.append((rws + [0] * (20 - len(rws))) if legal else [-1] * 20)
        HD.append(HOLD_EMPTY if e["hold"] is None else PIECES.index(e["hold"]))
        CUR.append(PIECES.index(e["cur"]))
        BR.append(sum(1 << PIECES.index(c) for c in e["bag_rem"]))
        NX.append([PIECES.index(c) for c in e["next"]])
    G, I, SPIN = np.array(G), np.array(I), np.array(SPIN)
    R, HD, CUR, BR, NX = np.array(R, np.int64), np.array(HD, np.int64), np.array(CUR, np.int64), np.array(BR, np.int64), np.array(NX, np.int64)
    legal = R[:, 0] >= 0
    assert ((BR >> CUR) & 1 == 0).all()
    # order check: (id, i) contiguous inside each id
    order_ok = bool(np.all((G[1:] != G[:-1]) | (I[1:] == I[:-1] + 1)))
    log("loaded", n_lines, "illegal", n_illegal, "games", len(gid_of), "order_ok", order_ok)
    assert order_ok

    L = np.nonzero(legal)[0]
    h = heights_np(R[L])
    mnh = h.min(1)
    hb = np.digitize(mnh, [3, 6, 10])
    hc = np.where(HD[L] == HOLD_EMPTY, 0, np.where(HD[L] == TIDX, 1, 2))

    # ---------------- net values on all legal states ----------------
    pre_all = value_np(model, R[L], HD[L], BR[L] | (1 << CUR[L])).astype(np.float64)
    log("pre-draw values done")
    cur_all = q_cur(model, R[L], HD[L], CUR[L], BR[L])
    log("cur-conditioned values done")

    # ---------------- Part B: human sanity ----------------
    # last index of each game
    last = np.zeros(len(G), np.int64)
    gl = {}
    for k in range(len(G)):
        gl[G[k]] = k
    last = np.array([gl[g] for g in G])
    cs = np.r_[0, np.cumsum(SPIN)]
    human = {"label": "human placed T-spin (T, normal/mini, lines >= 1) within next k pieces incl. this one; "
                      "states whose game has < k pieces left are dropped (censored)"}
    for kk in KS:
        full = (L + kk - 1) <= last[L]
        y = (cs[np.minimum(L + kk, len(G))] - cs[L]) > 0
        m = full
        entry = {"states": int(m.sum()), "censored": int((~m).sum()), "base_rate": round(float(y[m].mean()), 4)}
        for nm, pv in (("P1_cur", cur_all[:, 0]), ("P1_pre", pre_all[:, 0])):
            entry[nm] = {"auc": round(auc(pv[m], y[m]), 4), "pred_mean": round(float(pv[m].mean()), 4),
                         "calibration": calib(pv[m], y[m].astype(np.float64))}
        entry["auc_by_height_bucket_P1_cur"] = {f"{a}-{b}": (round(auc(cur_all[m & (hb == j), 0], y[m & (hb == j)]), 4)
                                                             if (m & (hb == j)).sum() and auc(cur_all[m & (hb == j), 0], y[m & (hb == j)]) is not None else None)
                                               for j, (a, b) in enumerate(HBUCKETS)}
        entry["base_rate_by_height_bucket"] = {f"{a}-{b}": round(float(y[m & (hb == j)].mean()), 4) if (m & (hb == j)).sum() else None
                                              for j, (a, b) in enumerate(HBUCKETS)}
        # simple baselines for context
        entry["auc_baseline_cur_or_hold_is_T"] = round(auc(((CUR[L] == TIDX) | (HD[L] == TIDX)).astype(float)[m], y[m]), 4)
        entry["auc_baseline_neg_min_height"] = round(auc(-mnh[m].astype(float), y[m]), 4)
        human[f"k{kk}"] = entry
        log(f"human k={kk}", json.dumps({kk2: (v if not isinstance(v, dict) or "auc" not in v else v["auc"]) for kk2, v in entry.items()
                                         if kk2 not in ("label",)}))

    # ---------------- Part A: stratified MC ----------------
    key = np.concatenate([R[L], HD[L, None], CUR[L, None], BR[L, None], NX[L]], 1)
    _, first = np.unique(key, axis=0, return_index=True)
    distinct = np.zeros(len(L), bool)
    distinct[first] = True
    picks, cells = [], {}
    for j, (a, b) in enumerate(HBUCKETS):
        for c, cn in enumerate(HOLDCLS):
            cand = np.nonzero(distinct & (hb == j) & (hc == c))[0]
            sel = np.sort(rng.choice(cand, min(PER_CELL, len(cand)), replace=False))
            cells[f"h{a}-{b}_{cn}"] = {"available_distinct": int(len(cand)), "picked": int(len(sel))}
            picks.append(sel)
    P = np.concatenate(picks)  # indices into L
    S = len(P)
    log("picked", S, json.dumps(cells))
    rows_s, hold_s, cur_s, br_s, nx_s = R[L[P]], HD[L[P]], CUR[L[P]], BR[L[P]], NX[L[P]]
    pred_cur, pred_pre = cur_all[P], pre_all[P]
    bag0 = br_s | (1 << cur_s)

    result = {"config": {"model": os.path.relpath(MODEL, ROOT), "per_cell": PER_CELL, "episodes": EPIS, "cap": CAP, "seed": SEED,
                         "targets": list(TARGETS), "threads": THREADS,
                         "note": "played = greedy policy on the net (cur + hold + bag only, no next-queue lookahead) -> lower bound "
                                 "of optimal P_n. pred_cur = matched prediction (cur known). Garbage is ignored."},
              "source": {"lines": n_lines, "illegal_dropped": n_illegal, "legal": int(len(L)), "games": len(gid_of),
                         "distinct_legal_states": int(distinct.sum())},
              "cells": cells, "human_sanity": human, "mc": {}}

    NE = S * EPIS * len(TARGETS)
    tgt = np.repeat(np.array(TARGETS), S * EPIS)
    ep = np.tile(np.repeat(np.arange(S), EPIS), len(TARGETS))
    sim_rng = np.random.default_rng(99)
    per_start = {"pred_cur": np.round(pred_cur, 4).tolist(), "pred_pre": np.round(pred_pre, 4).tolist(),
                 "cell": [f"{hb[p]}_{hc[p]}" for p in P]}
    for mode in ("queue", "bag"):
        t0 = time.time()
        forced = np.full((S, 6), -1, np.int64)
        forced[:, 0] = cur_s
        if mode == "queue":
            forced[:, 1:] = nx_s
        spins, pieces, end = play(model, rows_s[ep], hold_s[ep], bag0[ep], tgt, CAP, rng, forced[ep])
        mres = {"minutes": None, "overall": {}, "by_cell": {}, "by_height_bucket": {}, "by_hold_class": {}}
        played = np.zeros((S, MAXN))
        for n in TARGETS:
            m = tgt == n
            played[:, n - 1] = (spins[m] >= n).reshape(S, EPIS).mean(1)
        for n in TARGETS:
            pv, ev = pred_cur[:, n - 1], played[:, n - 1]
            m = tgt == n
            o = compare(pv, ev, sim_rng)
            o["pred_pre_mean"] = round(float(pred_pre[:, n - 1].mean()), 4)
            o["pearson_pred_pre"] = round(float(np.corrcoef(pred_pre[:, n - 1], ev)[0, 1]), 3) if pred_pre[:, n - 1].std() > 0 and ev.std() > 0 else None
            o["calibration"] = calib(pv, ev)
            o["end_target_dead_cap"] = [int(((end == k) & m).sum()) for k in (1, 2, 3)]
            o["pieces_mean"] = round(float(pieces[m].mean()), 2)
            mres["overall"][f"P{n}"] = o
        cellid = hb[P] * 3 + hc[P]
        for j, (a, b) in enumerate(HBUCKETS):
            mk = hb[P] == j
            mres["by_height_bucket"][f"{a}-{b}"] = {"starts": int(mk.sum()), **{f"P{n}": {"pred": round(float(pred_cur[mk, n - 1].mean()), 4),
                                                                                        "played": round(float(played[mk, n - 1].mean()), 4),
                                                                                        "played_ci95": ci(played[mk, n - 1]),
                                                                                        "pred_pre": round(float(pred_pre[mk, n - 1].mean()), 4)} for n in TARGETS}}
            for c, cn in enumerate(HOLDCLS):
                mk2 = cellid == j * 3 + c
                if mk2.sum():
                    mres["by_cell"][f"h{a}-{b}_{cn}"] = {"starts": int(mk2.sum()), **{f"P{n}": [round(float(pred_cur[mk2, n - 1].mean()), 3),
                                                                                                 round(float(played[mk2, n - 1].mean()), 3)] for n in TARGETS}}
        for c, cn in enumerate(HOLDCLS):
            mk = hc[P] == c
            mres["by_hold_class"][cn] = {"starts": int(mk.sum()), **{f"P{n}": {"pred": round(float(pred_cur[mk, n - 1].mean()), 4),
                                                                              "played": round(float(played[mk, n - 1].mean()), 4)} for n in TARGETS}}
        mres["by_cell_format"] = "[pred_cur mean, played mean]"
        mres["minutes"] = round((time.time() - t0) / 60, 2)
        result["mc"][mode] = mres
        per_start[f"played_{mode}"] = np.round(played, 4).tolist()
        log(mode, json.dumps({k: [v["pred_mean"], v["played_mean"], v["pearson"]] for k, v in mres["overall"].items()}))
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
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
