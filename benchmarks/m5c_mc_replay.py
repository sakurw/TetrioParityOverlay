"""M5c MC check on harder, realistic starts and on P1..P5 (research doc §10.10c follow-up).

Usage: <venv python> m5c_mc_replay.py <model.pt> <out.json> [--starts S] [--episodes E] [--cap C] [--threads T]
                                      [--seed S] [--late-walkers W] [--late-len L] [--late-min K]

Start groups (each up to S distinct starts):
  replay        distinct real replay boards from benchmarks/results/m2/boards.jsonl (post-T-spin boards of matched
                rounds) that are legal full boards for the rules: <= 20 rows, no full row, holes allowed.
                boards.jsonl stores neither hold nor bag position, so hold empty + fresh bag (127).
  pool_high     held-out (test-shape) m5b pool boards with min column height >= 8; hold empty, bag 127.
  selfplay_late boards reached by greedy self-play (policy: P5, P4 after a T-spin child; i.e. "keep spinning")
                from random held-out pool starts after >= K placed pieces, with the walker's real hold and bag.
  pool_easy     the 300 held-out starts of m5c_fullboard_fvi.py mc_check (reference; same indices).
Per start and per target n = 1..5: E greedy episodes (separate runs per n, policy greedy on P_{n - done},
same expansion/rules as m5c_fullboard_fvi.py mc_check). played P_n = fraction of target-n episodes with n T-spins.
Greedy play only knows the current piece, hold and bag (not the 5 next), so played is a lower bound of the optimum;
pred > played is expected and is not by itself an error.
Replay data contains usernames: only board rows are read; the replay tag is never printed or saved.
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
STARTS, EPIS, CAP = opt_arg("--starts", 500), opt_arg("--episodes", 32), opt_arg("--cap", 300)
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
TMP_IN, TMP_OUT = os.path.join(M2, f"m5c-mcr-{os.getpid()}-in.bin"), os.path.join(M2, f"m5c-mcr-{os.getpid()}-out.bin")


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


# ---------------- evaluation ----------------
def evaluate(model, name, rows20, hold, bag, rng, extra):
    t0 = time.time()
    S = len(rows20)
    pred = value_np(model, rows20, hold, bag)
    NE = S * EPIS * len(TARGETS)
    tgt = np.repeat(np.array(TARGETS), S * EPIS)
    ep = np.tile(np.repeat(np.arange(S), EPIS), len(TARGETS))
    spins, pieces, end, _ = play(model, rows20[ep], hold[ep], bag[ep], tgt, CAP, rng)
    h = heights_np(rows20)
    res = {"starts": S, "episodes_per_start_per_n": EPIS,
           "start_stats": {"min_height_mean": round(float(h.min(1).mean()), 2), "max_height_mean": round(float(h.max(1).mean()), 2),
                           "holes_mean": round(float((h - ((rows20[:, :, None].astype(np.int32) >> np.arange(10)) & 1).sum(1)).sum(1).mean()), 2),
                           "test_shape_share": round(float(is_test(rows20).mean()), 3),
                           "hold_empty_share": round(float((hold == HOLD_EMPTY).mean()), 3), "fresh_bag_share": round(float((bag == 127).mean()), 3)},
           **extra}
    per_start = {}
    sim_rng = np.random.default_rng(99)
    for n in TARGETS:
        m = tgt == n
        ev = (spins[m] >= n).reshape(S, EPIS).mean(1)
        pv = pred[:, n - 1].astype(np.float64)
        d = pv - ev
        ci = lambda x: round(float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), 4)
        bins = []
        edges = np.array([0, .05, .2, .4, .6, .8, .9, .95, .99, 1.0001])
        b = np.digitize(pv, edges) - 1
        for k in range(len(edges) - 1):
            mk = b == k
            if mk.sum():
                bins.append({"bin": [float(edges[k]), round(float(min(edges[k + 1], 1)), 2)], "count": int(mk.sum()),
                             "pred": round(float(pv[mk].mean()), 4), "played": round(float(ev[mk].mean()), 4),
                             "played_ci95": ci(ev[mk]) if mk.sum() > 1 else None})
        # share of |pred - played| > 0.05 that binomial noise alone (32 episodes) would give if played-truth == pred
        sim = sim_rng.binomial(EPIS, np.clip(pv, 0, 1)[None, :].repeat(200, 0)) / EPIS
        noise_share = float((np.abs(pv[None, :] - sim) > 0.05).mean())
        se = np.sqrt(np.clip(ev * (1 - ev), 1 / EPIS, None) / EPIS)
        corr = float(np.corrcoef(pv, ev)[0, 1]) if pv.std() > 0 and ev.std() > 0 else None
        rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64)
        spear = float(np.corrcoef(rk(pv), rk(ev))[0, 1]) if pv.std() > 0 and ev.std() > 0 else None
        res[f"P{n}"] = {"pred_mean": round(float(pv.mean()), 4), "pred_ci95": ci(pv), "played_mean": round(float(ev.mean()), 4),
                        "played_ci95": ci(ev), "gap_mean": round(float(d.mean()), 4), "gap_ci95": ci(d),
                        "mae": round(float(np.abs(d).mean()), 4),
                        "pearson": round(corr, 3) if corr is not None else None, "spearman": round(spear, 3) if spear is not None else None,
                        "share_absdiff_gt_0.05": round(float((np.abs(d) > 0.05).mean()), 3),
                        "share_absdiff_gt_0.05_noise_only": round(noise_share, 3),
                        "share_absdiff_gt_0.05_plus_2se": round(float((np.abs(d) > 0.05 + 2 * se).mean()), 3),
                        "share_pred_over_played_gt_0.05": round(float((d > 0.05).mean()), 3),
                        "share_pred_under_played_gt_0.05": round(float((d < -0.05).mean()), 3),
                        "calibration": bins,
                        "end_target_dead_cap": [int(((end == k) & m).sum()) for k in (1, 2, 3)],
                        "pieces_mean": round(float(pieces[m].mean()), 2)}
        per_start[f"P{n}"] = {"pred": np.round(pv, 4).tolist(), "played": np.round(ev, 4).tolist()}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    log(name, json.dumps({k: (v if not k.startswith("P") else {kk: v[kk] for kk in ("pred_mean", "played_mean", "gap_mean", "pearson", "share_absdiff_gt_0.05")})
                          for k, v in res.items()}))
    return res, per_start


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    rng = np.random.default_rng(SEED)
    result = {"config": {"model": os.path.relpath(MODEL, ROOT), "starts": STARTS, "episodes": EPIS, "cap": CAP, "seed": SEED,
                         "targets": list(TARGETS), "late_walkers": LATE_W, "late_len": LATE_LEN, "late_min": LATE_MIN,
                         "note": "played = greedy policy on the net, current piece + hold + bag only (no 5-next) -> lower bound of optimal P_n"},
              "groups": {}}
    per_start_all = {}

    # replay boards (rows only; tags contain usernames and are never read into the output)
    reps, n_lines, n_illegal = [], 0, 0
    for line in open(os.path.join(M2, "boards.jsonl"), encoding="utf-8"):
        rws = json.loads(line)["rows"]
        n_lines += 1
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        if len(rws) > 20 or any(v < 0 or v >= 1023 for v in rws):
            n_illegal += 1
            continue
        reps.append(rws + [0] * (20 - len(rws)))
    rep = np.unique(np.array(reps, np.int64), axis=0)
    rep_sel = np.sort(rng.choice(len(rep), min(STARTS, len(rep)), replace=False))
    groups = [("replay", rep[rep_sel], np.full(len(rep_sel), HOLD_EMPTY), np.full(len(rep_sel), 127),
               {"source": {"lines": n_lines, "illegal_dropped": n_illegal, "distinct_legal": int(len(rep)),
                           "hold_bag": "not stored in boards.jsonl -> hold empty, bag 127"}})]

    root_np = np.load(os.path.join(M2, "m5b-pool-1000000-root.npy"))
    test_np = is_test(root_np)
    mn = heights_np(root_np).min(1)
    cand = np.nonzero(test_np & (mn >= 8))[0]
    hi = np.sort(rng.choice(cand, STARTS, replace=False))
    groups.append(("pool_high", root_np[hi], np.full(STARTS, HOLD_EMPTY), np.full(STARTS, 127),
                   {"source": {"held_out_pool_boards_min_height_ge_8": int(len(cand))}}))

    # self-play late boards
    t0 = time.time()
    ws = rng.choice(np.nonzero(test_np)[0], LATE_W, replace=False)
    spins, pieces, end, rec = play(model, root_np[ws], np.full(LATE_W, HOLD_EMPTY), np.full(LATE_W, 127),
                                   np.full(LATE_W, 99), LATE_LEN, rng, record=True)
    E = np.concatenate([r[0] for r in rec]); PC = np.concatenate([r[1] for r in rec])
    RW = np.concatenate([r[2] for r in rec]); HD = np.concatenate([r[3] for r in rec]); BG = np.concatenate([r[4] for r in rec])
    late = np.nonzero(PC >= LATE_MIN)[0]
    pick = []
    for w in rng.permutation(np.unique(E[late])):  # one random late state per walker
        cands = late[E[late] == w]
        pick.append(rng.choice(cands))
    pick = np.array(pick)
    pick = pick[dedup(RW[pick], HD[pick], BG[pick])]
    pick = np.sort(rng.choice(pick, min(STARTS, len(pick)), replace=False))
    walk = {"walkers": LATE_W, "walk_len": LATE_LEN, "walkers_reaching_late_min": int(len(np.unique(E[late]))),
            "walk_end_dead_cap": [int((end == 2).sum()), int((end == 3).sum())], "walk_spins_mean": round(float(spins.mean()), 2),
            "picked_pieces_mean": round(float(PC[pick].mean()), 2), "minutes": round((time.time() - t0) / 60, 2)}
    log("selfplay walk", json.dumps(walk))
    groups.append(("selfplay_late", RW[pick], HD[pick], BG[pick], {"source": walk}))

    mc_rng = np.random.default_rng(1234)  # identical to m5c_fullboard_fvi.py MC_START_B
    easy = np.sort(mc_rng.choice(np.nonzero(test_np)[0], 300, replace=False))
    groups.append(("pool_easy", root_np[easy], np.full(300, HOLD_EMPTY), np.full(300, 127),
                   {"source": "the 300 held-out starts of m5c_fullboard_fvi.py mc_check"}))

    for name, r20, hd, bg, extra in groups:
        res, ps = evaluate(model, name, r20.astype(np.int64), np.asarray(hd, np.int64), np.asarray(bg, np.int64), rng, extra)
        result["groups"][name] = res
        per_start_all[name] = ps
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    result["per_start"] = per_start_all
    result["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("done", OUTJ)


try:
    main()
finally:
    for f in (TMP_IN, TMP_OUT):
        if os.path.exists(f):
            os.remove(f)
