"""M5b Monte Carlo check of the fitted value network (m5b_fullboard_fvi.py, encoding A).

Usage: <venv python> m5b_mc_check.py <work dir> <out.json> [--starts S] [--episodes E] [--cap C]
                                     [--model A_s50000_seed0.pt] [--seed K] [--threads T] [--tmp DIR]

Start states: S random pool boards of the held-out test shapes (same shape-hash split as the training
script), hold empty, fresh bag (127). Each start is played E times with independent 7-bag sequences
(drawn piece uniform over the remaining bag set, refilled at 127 when empty).
Policy (greedy on the network): with r = T-spins still needed (4 - done), each successor of the drawn
piece (play p, hold into empty hold, play held piece) is scored by P_{r-1}(child) for a T-spin child
(P_0 = 1) and P_r(child) otherwise; the best one is taken. Successors come from `EdgeVerify
fullboard-expand` on the episode state with bag = {p} (only the drawn piece is expanded; the child bag is
the real bag minus p, refilled) -- same rules as training (no normal line clears, T only as a clearing
T-spin, cell at row >= 20 = dead end).
Episode ends at 4 T-spins, at a dead end (no successor) or after `cap` pieces.
Outputs: per n = 1..4 mean predicted P_n(start) vs mean empirical P(reach >= n T-spins), 95% CI over start
states (per-start frequency; between-start sd / sqrt(S)), calibration by predicted bins, and the same
calibration for the post-move value of every chosen child along the trajectories (states off the pool).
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


WORK, OUTJ = args[0], args[1]
STARTS, EPIS, CAP = opt_arg("--starts", 2000), opt_arg("--episodes", 64), opt_arg("--cap", 300)
MODEL, SEED, THREADS = opt_arg("--model", "A_s50000_seed0.pt"), opt_arg("--seed", 1), opt_arg("--threads", 8)
TMP = opt_arg("--tmp", WORK)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN, HOLD_EMPTY, TARGET = 5, 7, 4
torch.set_num_threads(4)
dev = torch.device("cuda")
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


# ---------------- copied from m5b_fullboard_fvi.py (encoding A, test split) ----------------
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


# ---------------- model, start states ----------------
sd = torch.load(os.path.join(WORK, "m5b-models", MODEL), map_location=dev)
model = MLP(sd["net.0.weight"].shape[1]).to(dev)
model.load_state_dict(sd)
model.eval()
root_np = np.load(os.path.join(WORK, "m5b-pool-1000000-root.npy"))
_, _, rel_np, roof_np = abstract_np(root_np)
test_idx = np.nonzero((shape_hash(rel_np, roof_np) % np.uint64(1000)) < 100)[0]
rng = np.random.default_rng(SEED)
starts = np.sort(rng.choice(test_idx, STARTS, replace=False))
start_rows = root_np[starts].astype(np.uint16)
pred = net_value(model, torch.from_numpy(start_rows.astype(np.int16)).to(dev),
                 torch.full((STARTS,), HOLD_EMPTY, device=dev), torch.full((STARTS,), 127, device=dev)).cpu().numpy()
log(f"starts={STARTS} (test boards {len(test_idx)}) episodes/start={EPIS} cap={CAP} mean pred P1..P4={pred[:, :4].mean(0).round(4).tolist()}")

# ---------------- episodes in lockstep ----------------
NE = STARTS * EPIS
ep_start = np.repeat(np.arange(STARTS), EPIS)
rows = np.zeros((NE, 40), np.uint16)
rows[:, :20] = start_rows[ep_start]
hold = np.full(NE, HOLD_EMPTY, np.int64)
bag = np.full(NE, 127, np.int64)
spins = np.zeros(NE, np.int64)
pieces = np.zeros(NE, np.int64)
end = np.zeros(NE, np.int8)  # 0 running, 1 target reached, 2 dead end, 3 cap
traj_ep, traj_v, traj_r = [], [], []  # chosen child value and its remaining count, per step
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
inp, outp = os.path.join(TMP, "m5b-mc-in.bin"), os.path.join(TMP, "m5b-mc-out.bin")
expand_s = net_s = 0.0
step = 0
while (end == 0).any():
    act = np.nonzero(end == 0)[0]
    # draw p uniformly from the remaining bag set (= random 7-bag sequence)
    members = ((bag[act, None] >> np.arange(7)) & 1).astype(np.float64)
    u = rng.random(len(act))[:, None] * members.sum(1, keepdims=True)
    p = (np.cumsum(members, 1) <= u).sum(1)
    assert ((bag[act] >> p) & 1).all()
    rest = bag[act] & ~(1 << p)
    nbag = np.where(rest == 0, 127, rest)
    recs = np.zeros(len(act), REC)
    recs["rows"] = rows[act]
    recs["hold"] = hold[act]
    recs["bag"] = 1 << p
    recs.tofile(inp)
    t0 = time.time()
    subprocess.run([EXE, "fullboard-expand", inp, outp, str(THREADS)], check=True, capture_output=True)
    expand_s += time.time() - t0
    data = np.fromfile(outp, np.uint8)
    assert data[:4].tobytes() == b"FBX1"
    cnt = np.zeros(len(act), np.int64)
    starts_b = np.zeros(len(act), np.int64)
    pos = 16
    for k in range(len(act)):
        i_, c_ = struct.unpack_from("<ii", data, pos)
        assert i_ == k
        cnt[k], starts_b[k] = c_, pos + 8
        pos += 8 + 88 * c_
    tot = int(cnt.sum())
    keep = np.ones(len(data), bool)  # drop the file header and the 8-byte per-state headers
    keep[:16] = False
    keep[(starts_b - 8)[:, None] + np.arange(8)] = False
    ch = data[keep].view(CH).reshape(-1)
    assert len(ch) == tot
    owner = np.repeat(np.arange(len(act)), cnt)
    assert (ch["drawn"] == p[owner]).all() and (ch["rows"][:, 20:] == 0).all()
    t0 = time.time()
    v = net_value(model, torch.from_numpy(ch["rows"][:, :20].astype(np.int16)).to(dev),
                  torch.from_numpy(ch["hold"].astype(np.int64)).to(dev),
                  torch.from_numpy(nbag[owner]).to(dev)).cpu().numpy()
    net_s += time.time() - t0
    r = (TARGET - spins[act])[owner]
    spin = ch["kind"] != 0
    full = np.concatenate([np.ones((tot, 1), np.float32), v], 1)
    rr = r - spin.astype(np.int64)
    score = full[np.arange(tot), rr]
    # argmax per owner (first best)
    order = np.lexsort((-score, owner))
    firsts = order[np.r_[0, np.nonzero(np.diff(owner[order]))[0] + 1]] if tot else np.zeros(0, np.int64)
    has = cnt > 0
    dead = act[~has]
    end[dead] = 2
    sel = act[has]
    c = firsts
    assert (owner[c] == np.nonzero(has)[0]).all()
    rows[sel] = ch["rows"][c]
    hold[sel] = ch["hold"][c]
    bag[sel] = nbag[has]
    spins[sel] += spin[c]
    pieces[sel] += (ch["action"][c] != 1)
    traj_ep.append(sel); traj_v.append(score[c]); traj_r.append(rr[c])
    end[sel[spins[sel] >= TARGET]] = 1
    capped = sel[(spins[sel] < TARGET) & (pieces[sel] >= CAP)]
    end[capped] = 3
    step += 1
    if step % 10 == 0 or step < 3:
        log(f"step {step}: active {len(act)} children/state {tot / max(1, len(act)):.1f} expand {expand_s:.0f}s net {net_s:.0f}s "
            f"ended target/dead/cap {[(end == k).sum() for k in (1, 2, 3)]}")
for f in (inp, outp):
    os.remove(f)

# ---------------- analysis ----------------
res = {"config": {"starts": STARTS, "episodes_per_start": EPIS, "cap_pieces": CAP, "model": MODEL, "seed": SEED,
                  "test_boards_available": int(len(test_idx))},
       "end": {"target": int((end == 1).sum()), "dead": int((end == 2).sum()), "cap": int((end == 3).sum())},
       "pieces_mean": round(float(pieces.mean()), 2), "pieces_max": int(pieces.max()),
       "lockstep_steps": step, "expand_seconds": round(expand_s, 1), "net_seconds": round(net_s, 1)}
emp = np.stack([(spins >= n).reshape(STARTS, EPIS).mean(1) for n in range(1, 5)], 1)  # S x 4
agg = {}
for n in range(4):
    pv, ev = pred[:, n], emp[:, n]
    d = pv - ev
    agg[f"P{n + 1}"] = {"pred_mean": round(float(pv.mean()), 4), "emp_mean": round(float(ev.mean()), 4),
                        "emp_ci95": round(float(1.96 * ev.std(ddof=1) / np.sqrt(STARTS)), 4),
                        "gap_mean": round(float(d.mean()), 4), "gap_ci95": round(float(1.96 * d.std(ddof=1) / np.sqrt(STARTS)), 4),
                        "frac_starts_emp_below_pred_minus_0.1": round(float((d > 0.1).mean()), 4),
                        "corr_pred_emp": round(float(np.corrcoef(pv, ev)[0, 1]), 4) if pv.std() > 0 and ev.std() > 0 else None}
res["start_states"] = agg
EDGES = [0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0001]


def calib(pv, ev, weights=None):
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (pv >= lo) & (pv < hi)
        if m.sum() == 0:
            continue
        e = ev[m]
        out.append({"bin": f"[{lo},{min(hi, 1)})", "count": int(m.sum()), "pred": round(float(pv[m].mean()), 4),
                    "emp": round(float(e.mean()), 4), "emp_ci95": round(float(1.96 * e.std(ddof=1) / np.sqrt(m.sum())), 4) if m.sum() > 1 else None})
    return out


res["calibration_start"] = {f"P{n + 1}": calib(pred[:, n], emp[:, n]) for n in range(4)}
# trajectory: chosen child value with r' remaining needed vs whether the episode got r' more T-spins
te, tv, tr = np.concatenate(traj_ep), np.concatenate(traj_v), np.concatenate(traj_r)
ok = (spins[te] >= TARGET).astype(np.float64)  # P_{r'}(child) = prob. of r' more T-spins = reaching TARGET
inner = tr > 0  # r' = 0 is the T-spin that completes the target (value 1 by definition)
res["calibration_trajectory"] = {f"r{k}": calib(tv[inner & (tr == k)], ok[inner & (tr == k)]) for k in range(1, 5)}
res["trajectory_states"] = int(inner.sum())
res["trajectory_overall"] = {"pred": round(float(tv[inner].mean()), 4), "emp": round(float(ok[inner].mean()), 4)}
fh = abstract_np(rows[:, :20].astype(np.int16))[0].max(1)
res["final_max_height_mean"] = {k: round(float(fh[end == c].mean()), 2) for k, c in (("target", 1), ("dead", 2), ("cap", 3)) if (end == c).any()}
hmin = abstract_np(start_rows.astype(np.int16))[1]
res["by_start_min_height"] = {f"{lo}-{hi - 1}": {"starts": int(m.sum()), "pred": pred[m, :4].mean(0).round(4).tolist(), "emp": emp[m].mean(0).round(4).tolist()}
                              for lo, hi in ((0, 4), (4, 8), (8, 12), (12, 21)) for m in [(hmin >= lo) & (hmin < hi)] if m.any()}
res["minutes"] = round((time.time() - t_start) / 60, 1)
json.dump(res, open(OUTJ, "w", encoding="utf-8"), indent=1)
log(json.dumps({k: res[k] for k in ("end", "pieces_mean", "pieces_max", "start_states", "trajectory_overall")}))
log("done")
