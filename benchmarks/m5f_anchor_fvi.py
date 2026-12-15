"""M5f: in-loop outcome anchor for the M5c v2 full-board FVI (docs/NET_BIAS_DIAG_20261215.md, proposal 3).

Diagnosis: on hard boards the value LEVEL of v2 is not pinned by 1-ply backups (a uniform shift of the children
survives the backup unchanged), so V sits below its own search policy (pred - e2 = -0.04 at P_5 on pool_high).
Post-hoc fine-tuning on search trajectories fixed the level but wrecked greedy play (siblings not trained).

This script continues A_m5c2_final_seed0.pt with the UNMODIFIED training code of benchmarks/m5c2_fullboard_fvi.py
(source up to the training loop is exec'ed: base pool, pool growth, successors(), backup(), sample_batch()) and adds:
  * e1 rollouts in the loop: E persistent episodes play the no-peek search policy e1 with the CURRENT anchor net
    (drawn piece known; top-K children by leaf score, each scored by TV(child) = E_q max V, the child with the best
    TV is played). The top-K children are added to the pool (=> they become visited train states with the 1-ply
    backup: siblings / off-trajectory states keep the normal target). Episode start: 50% train-shape high base
    boards (min height >= 8), 25% any train base board, 25% visited train board; hold uniform 0..7, bag 1..127,
    target r uniform 1..5. Episode outcome (target reached = 1, dead end = 0; cap 300 pieces = dropped).
  * anchor buffer: every pre-draw state of a finished episode (train-shape boards only) with its remaining target r
    and the 0/1 outcome. A fraction `--anchor-frac` of every batch comes from the buffer; for those rows the target
    of layer r is (1 - lam) * TV + lam * outcome. All other layers / rows: the 1-ply backup as in v2.
  * control arm trained on the SAME batches with the plain 1-ply backup everywhere (restart effects: fresh AdamW,
    smaller visited pool). Both arms share successors() per batch (one expansion, two target nets).
  * level drift: every --record-every steps, V on the diagnosis groups A (100 held-out pool_high starts) and B
    (100 train-shape high boards), hold empty / bag full (benchmarks/results/m2/net-bias-20261215/groups-AB.npz).
  * checkpoint + resume every --ckpt-min minutes (both arms, optimizer, rollouts, buffer, pool deltas as segments).
Usage: <venv python> m5f_anchor_fvi.py [--minutes 100] [--lam 0.5] [--anchor-frac 0.25] [--episodes 1024]
           [--topk 4] [--roll-frac 0.35] [--pre-walks 3] [--pre-roll 40] [--new-cap 1400000] [--threads 6]
           [--ckpt-min 15] [--record-every 1000] [--gpu-gb 2.9] [--out <dir>]
"""
import copy
import json
import os
import subprocess as _sp
import sys
import time

import numpy as np
import torch

HERE_ = os.path.dirname(os.path.abspath(__file__))
ROOT_ = os.path.dirname(HERE_)
A_ = sys.argv[1:]


def o_(name, default):
    return type(default)(A_[A_.index(name) + 1]) if name in A_ else default


F_MIN, LAM, AFRAC = o_("--minutes", 100.0), o_("--lam", 0.5), o_("--anchor-frac", 0.25)
EP_N, TOPK_R, ROLL_FRAC = o_("--episodes", 1024), o_("--topk", 4), o_("--roll-frac", 0.35)
PRE_W, PRE_R, NEWCAP, THR = o_("--pre-walks", 3), o_("--pre-roll", 40), o_("--new-cap", 1_400_000), o_("--threads", 6)
CKPT_MIN, REC_EVERY, GPU_GB = o_("--ckpt-min", 15.0), o_("--record-every", 1000), o_("--gpu-gb", 2.9)
OUTD = o_("--out", os.path.join(ROOT_, "benchmarks", "results", "m2", "m5f"))
BUFCAP, EP_CAP = 400_000, 300
os.makedirs(OUTD, exist_ok=True)
os.makedirs(os.path.join(OUTD, "models"), exist_ok=True)
os.makedirs(os.path.join(OUTD, "pool"), exist_ok=True)
CKF = os.path.join(OUTD, "ckpt.pt")
OUTJ_ = os.path.join(OUTD, "m5f-train.json")
V2 = os.path.join(ROOT_, "benchmarks", "results", "m2", "m5c2-models", "A_m5c2_final_seed0.pt")
torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))

SRC = os.path.join(ROOT_, "benchmarks", "m5c2_fullboard_fvi.py")
sys.argv = ["m5c2_fullboard_fvi.py", os.path.join(ROOT_, "benchmarks", "results", "m2"), os.path.join(OUTD, "unused.json"),
            "--tmp", os.path.join(OUTD, "tmp"), "--models", os.path.join(OUTD, "unused-models"), "--resume", V2,
            "--new-cap", str(NEWCAP), "--threads", str(THR), "--pre-walks", "0", "--seed", "0"]
src = open(SRC, encoding="utf-8").read().split("deadline = t_start + MINUTES * 60")[0]
__file__ = SRC  # the training source derives ROOT / EXE from __file__
exec(compile(src, SRC, "exec"))  # noqa: S102  (pool, successors, backup, sample_batch, walk_phase, model = v2)


class _Sub:
    """fullboard-expand with timeout + retry (stalls were seen under heavy CPU load)."""
    CalledProcessError = _sp.CalledProcessError

    def run(self, cmd, **kw):
        for attempt in range(4):
            try:
                return _sp.run(cmd, timeout=300, **kw)
            except _sp.TimeoutExpired:
                log(f"  expand timeout, retry {attempt + 1}")
        raise RuntimeError("fullboard-expand stalled")


subprocess = _Sub()  # run_expand() looks this name up in the module globals
R = {"config": {"minutes": F_MIN, "lam": LAM, "anchor_frac": AFRAC, "episodes": EP_N, "topk_root": TOPK_R, "roll_frac": ROLL_FRAC,
                "pre_walks": PRE_W, "pre_roll": PRE_R, "new_cap": NEWCAP, "threads": THR, "batch": BATCH, "lr": LR, "warmup": WARMUP,
                "sync": SYNC, "buffer_cap": BUFCAP, "episode_cap": EP_CAP, "resume_from": os.path.relpath(V2, ROOT_),
                "regular_walk_phases": "none (pool grows by pre-walks + the top-K children of the e1 rollouts)",
                "episode_start": "50% train high base (min h >= 8), 25% train base, 25% visited train; hold 0..7, bag 1..127, r 1..5"},
     "records": [], "anchor_flush": [], "restarts": []}


def save_r():
    tmp = OUTJ_ + ".tmp"
    json.dump(R, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, OUTJ_)


# ---------------- arms ----------------
armA = {"model": model.train(), "target": copy.deepcopy(model).eval()}
armC = {"model": copy.deepcopy(model).train(), "target": copy.deepcopy(model).eval()}
for a_ in (armA, armC):
    a_["opt"] = torch.optim.AdamW(a_["model"].parameters(), lr=LR, weight_decay=1e-5)
ab = np.load(os.path.join(ROOT_, "benchmarks", "results", "m2", "net-bias-20261215", "groups-AB.npz"))
GAB = {k: torch.from_numpy(ab[k]).to(dev) for k in ("A", "B")}
H7, B127 = torch.full((100,), 7, device=dev), torch.full((100,), 127, device=dev)


def probe_ab(m):
    m.eval()
    o = {k: net_value(m, GAB[k], H7, B127).cpu().numpy().astype(np.float64) for k in GAB}
    m.train()
    return o


BASE_AB = probe_ab(armA["model"])
MID = {k: (BASE_AB[k] > 0.05) & (BASE_AB[k] < 0.95) for k in BASE_AB}

# ---------------- rollout state ----------------
_, mn_root, _, _ = abstract_np(root_np)
HIGH_TRAIN = np.nonzero(~test_np & (mn_root >= 8))[0]
TRAIN_BASE_NP = TRAIN_BASE.cpu().numpy()
RNG = np.random.default_rng(900)
ro = {k: np.zeros(EP_N, np.int64) for k in ("b", "hold", "bag", "r", "t", "uid")}
st = {"next_uid": 0, "roll_sec": 0.0, "roll_steps": 0, "ep_success": 0, "ep_dead": 0, "ep_drop": 0, "cap_full": False,
      "anchors_total": 0, "anchors_test_shape_skipped": 0, "step": 0, "train_sec": 0.0}
pend = {k: [] for k in ("uid", "b", "h", "g", "r", "v")}
fin = {}  # uid -> outcome (1, 0) or -1 dropped
BUF = {"b": torch.zeros(BUFCAP, dtype=torch.long, device=dev), "h": torch.zeros(BUFCAP, dtype=torch.long, device=dev),
       "g": torch.zeros(BUFCAP, dtype=torch.long, device=dev), "r": torch.zeros(BUFCAP, dtype=torch.long, device=dev),
       "o": torch.zeros(BUFCAP, device=dev)}
bufst = {"n": 0, "ptr": 0}


def roll_reset(sel):
    k = len(sel)
    u = RNG.random(k)
    b = HIGH_TRAIN[RNG.integers(0, len(HIGH_TRAIN), k)]
    b = np.where((u >= 0.5) & (u < 0.75), TRAIN_BASE_NP[RNG.integers(0, len(TRAIN_BASE_NP), k)], b)
    if visited_train:
        vb = np.asarray(visited_train)[RNG.integers(0, len(visited_train), k)]
        b = np.where(u >= 0.75, vb, b)
    ro["b"][sel] = b
    ro["hold"][sel] = RNG.integers(0, 8, k)
    ro["bag"][sel] = RNG.integers(1, 128, k)
    ro["r"][sel] = RNG.integers(1, 6, k)
    ro["t"][sel] = 0
    ro["uid"][sel] = st["next_uid"] + np.arange(k)
    st["next_uid"] += k


@torch.no_grad()
def roll_step(m):
    """One decision of all E episodes with the no-peek e1 policy of net m (root top-K)."""
    m.eval()
    E = EP_N
    bt, ht, gt = (torch.from_numpy(ro[k]).to(dev) for k in ("b", "hold", "bag"))
    V = net_value(m, ROOT_ROWS[bt], ht, gt).cpu().numpy()
    pend["uid"].append(ro["uid"].copy()); pend["b"].append(ro["b"].copy()); pend["h"].append(ro["hold"].copy())
    pend["g"].append(ro["bag"].copy()); pend["r"].append(ro["r"].copy()); pend["v"].append(V[np.arange(E), ro["r"] - 1].astype(np.float32))
    mem = ((ro["bag"][:, None] >> np.arange(7)) & 1).astype(np.float64)
    p = (np.cumsum(mem, 1) <= RNG.random(E)[:, None] * mem.sum(1, keepdims=True)).sum(1)
    rest = ro["bag"] & ~(1 << p)
    nbag = np.where(rest == 0, 127, rest)
    owner, _, rows, ch, _, spin = successors(bt, ht, torch.from_numpy(1 << p).to(dev))
    need = torch.from_numpy(ro["r"]).to(dev)[owner] - spin.long()
    v = net_value(m, rows, ch, torch.from_numpy(nbag).to(dev)[owner])
    s0 = torch.cat([torch.ones(len(v), 1, device=dev), v], 1).gather(1, need[:, None]).squeeze(1).cpu().numpy()
    own, need_np = owner.cpu().numpy(), need.cpu().numpy()
    cnt = np.bincount(own, minlength=E)
    order = np.lexsort((-s0, own))
    so = own[order]
    rank = np.arange(len(order)) - np.searchsorted(so, so, side="left")
    selk = order[rank < TOPK_R]
    tv = np.full(len(selk), -1.0)
    done_c = need_np[selk] == 0
    tv[done_c] = 2.0  # reaching the target now dominates
    nz = np.nonzero(~done_c)[0]
    idx_sel = np.full(len(selk), -1, np.int64)
    if len(nz):
        rows_np = rows[torch.from_numpy(selk[nz]).to(dev)].cpu().numpy()
        idx = lookup_or_add(rows_np)
        ok = idx >= 0
        idx_sel[nz] = idx
        if (~ok).any():
            st["cap_full"] = True
        if ok.any():
            c = selk[nz[ok]]
            bk = backup(m, torch.from_numpy(idx[ok]).to(dev), ch[torch.from_numpy(c).to(dev)], torch.from_numpy(nbag[own[c]]).to(dev))
            tv[nz[ok]] = bk.gather(1, torch.from_numpy(need_np[c] - 1).to(dev)[:, None]).squeeze(1).cpu().numpy()
    o2 = np.lexsort((-tv, own[selk]))
    so2 = own[selk][o2]
    first = o2[np.r_[0, np.nonzero(np.diff(so2))[0] + 1]] if len(o2) else np.zeros(0, np.int64)
    choice = np.full(E, -1, np.int64)
    choice[own[selk][first]] = first
    dead = cnt == 0
    has = (choice >= 0) & ~dead
    has[has] = tv[choice[has]] >= 0
    drop = ~dead & ~has
    fin.update({int(u): 0 for u in ro["uid"][dead]})
    fin.update({int(u): -1 for u in ro["uid"][drop]})
    st["ep_dead"] += int(dead.sum()); st["ep_drop"] += int(drop.sum())
    mv = np.nonzero(has)[0]
    cs = choice[mv]
    succ = done_c[cs]
    fin.update({int(u): 1 for u in ro["uid"][mv[succ]]})
    st["ep_success"] += int(succ.sum())
    cont, cc = mv[~succ], selk[cs[~succ]]
    ro["b"][cont] = idx_sel[cs[~succ]]
    ro["hold"][cont] = ch[torch.from_numpy(cc).to(dev)].cpu().numpy()
    ro["bag"][cont] = nbag[cont]
    ro["r"][cont] = need_np[cc]
    ro["t"][cont] += 1
    cap = cont[ro["t"][cont] >= EP_CAP]
    fin.update({int(u): -1 for u in ro["uid"][cap]})
    st["ep_drop"] += len(cap)
    reset = np.concatenate([np.nonzero(dead | drop)[0], mv[succ], cap])
    if len(reset):
        roll_reset(reset)
    st["roll_steps"] += 1


def flush():
    """Moves records of finished episodes into the anchor buffer; logs outcome - V of the flushed states."""
    if not pend["uid"]:
        return
    P = {k: np.concatenate(v) for k, v in pend.items()}
    known = np.array([u in fin for u in P["uid"].tolist()], bool)
    out = np.array([fin.get(u, -2) for u in P["uid"].tolist()], np.int64)
    keep = ~known
    for k in pend:
        pend[k] = [P[k][keep]]
    use = known & (out >= 0)
    if use.any():
        tst = is_test(ROOT_ROWS[torch.from_numpy(P["b"][use]).to(dev)].cpu().numpy())
        st["anchors_test_shape_skipped"] += int(tst.sum())
        sel = np.nonzero(use)[0][~tst]
        k = len(sel)
        o_np, v_np, r_np = out[sel].astype(np.float64), P["v"][sel].astype(np.float64), P["r"][sel]
        row = {"step": st["step"], "states": k, "outcome_mean": round(float(o_np.mean()), 4), "V_mean": round(float(v_np.mean()), 4),
               "outcome_minus_V": round(float((o_np - v_np).mean()), 4)}
        mid = (v_np > 0.05) & (v_np < 0.95)
        if mid.sum() > 10:
            row["mid_states"] = int(mid.sum())
            row["mid_outcome_minus_V"] = round(float((o_np - v_np)[mid].mean()), 4)
        row["by_r_outcome_minus_V"] = {int(r): round(float((o_np - v_np)[r_np == r].mean()), 4) for r in range(1, 6) if (r_np == r).sum() > 10}
        R["anchor_flush"].append(row)
        idx = (bufst["ptr"] + np.arange(k)) % BUFCAP
        it = torch.from_numpy(idx).to(dev)
        for key, arr in (("b", P["b"][sel]), ("h", P["h"][sel]), ("g", P["g"][sel]), ("r", P["r"][sel])):
            BUF[key][it] = torch.from_numpy(arr.astype(np.int64)).to(dev)
        BUF["o"][it] = torch.from_numpy(out[sel].astype(np.float32)).to(dev)
        bufst["ptr"] = int((bufst["ptr"] + k) % BUFCAP)
        bufst["n"] = min(BUFCAP, bufst["n"] + k)
        st["anchors_total"] += k
    fin.clear()  # every finished episode has all its records in pend, so all of them were moved now


def do_roll(n, m):
    t0 = time.time()
    for _ in range(n):
        if st["cap_full"]:
            break
        roll_step(m)
    flush()
    st["roll_sec"] += time.time() - t0
    m.train()


# ---------------- pool segments (append-only pool -> delta files) ----------------
segst = {"n": N0, "m": M0, "spin": int(len(spin_idx_np)), "segs": []}


def save_segment():
    n, m_, sp = pool["n"], pool["m"], len(SPIN_IDX)
    if n == segst["n"]:
        return
    f = os.path.join(OUTD, "pool", f"seg{len(segst['segs']):03d}.npz")
    np.savez(f, n0=segst["n"], m0=segst["m"], rows=ROOT_ROWS[segst["n"]:n].cpu().numpy(),
             off=OFF[segst["n"] * 7 + 1:n * 7 + 1].cpu().numpy(), mcells=MCELLS[segst["m"]:m_].cpu().numpy(),
             mkind=MKIND[segst["m"]:m_].cpu().numpy(), spin_idx=SPIN_IDX[segst["spin"]:sp].cpu().numpy(),
             spin_rows=SPIN_ROWS[segst["spin"]:sp].cpu().numpy())
    segst["segs"].append(os.path.basename(f))
    segst.update(n=n, m=m_, spin=sp)


def load_segments(segs):
    global SPIN_IDX, SPIN_ROWS, VISITED_T
    for name in segs:
        z = np.load(os.path.join(OUTD, "pool", name))
        n0, m0 = int(z["n0"]), int(z["m0"])
        assert n0 == pool["n"] and m0 == pool["m"]
        k, mm = len(z["rows"]), len(z["mcells"])
        ROOT_ROWS[n0:n0 + k] = torch.from_numpy(z["rows"]).to(dev)
        OFF[n0 * 7 + 1:(n0 + k) * 7 + 1] = torch.from_numpy(z["off"]).to(dev)
        MCELLS[m0:m0 + mm] = torch.from_numpy(z["mcells"]).to(dev)
        MKIND[m0:m0 + mm] = torch.from_numpy(z["mkind"]).to(dev)
        SPIN_IDX = torch.cat([SPIN_IDX, torch.from_numpy(z["spin_idx"]).to(dev)])
        SPIN_ROWS = torch.cat([SPIN_ROWS, torch.from_numpy(z["spin_rows"]).to(dev)])
        rows20 = z["rows"]
        idx = np.arange(n0, n0 + k)
        for x, gi in zip(board_hash(rows20).tolist(), idx.tolist()):
            index_of.setdefault(x, gi)
        it = is_test(rows20)
        visited_train.extend(idx[~it].tolist())
        visited_test.extend(idx[it].tolist())
        pool["n"] += k
        pool["m"] += mm
    VISITED_T = torch.tensor(visited_train, dtype=torch.long, device=dev)
    segst.update(n=pool["n"], m=pool["m"], spin=len(SPIN_IDX), segs=list(segs))


def checkpoint():
    t0 = time.time()
    flush()
    save_segment()
    ck = {"step": st["step"], "st": dict(st), "ro": {k: v.copy() for k, v in ro.items()}, "pend": {k: np.concatenate(v) if v else np.zeros(0) for k, v in pend.items()},
          "fin": dict(fin), "buf": {k: v[:bufst["n"]].cpu() for k, v in BUF.items()}, "bufst": dict(bufst), "segs": list(segst["segs"]),
          "rng": RNG.bit_generator.state, "gtr": gtr.get_state(), "R": R, "walk_stats": dict(walk_stats)}
    for nm, a in (("A", armA), ("C", armC)):
        ck[f"m{nm}"], ck[f"t{nm}"], ck[f"o{nm}"] = a["model"].state_dict(), a["target"].state_dict(), a["opt"].state_dict()
    torch.save(ck, CKF + ".tmp")
    os.replace(CKF + ".tmp", CKF)
    s_ = st["step"]
    torch.save(armA["model"].state_dict(), os.path.join(OUTD, "models", f"anchor_s{s_}.pt"))
    torch.save(armC["model"].state_dict(), os.path.join(OUTD, "models", f"control_s{s_}.pt"))
    log(f"checkpoint at step {s_} ({time.time() - t0:.0f}s), pool {pool['n']}, segs {len(segst['segs'])}")


@torch.no_grad()
def backup2(models, bi, hold, bag):
    """backup() of the training source for several target nets on one shared expansion."""
    r, p, rows, ch, cb, spin = successors(bi, hold, bag)
    prob = torch.zeros(len(bi), 7, device=dev)
    for q in range(7):
        prob[:, q] = ((bag >> q) & 1).float() / POP[bag].float()
    outs = []
    for m in models:
        v = net_value(m, rows, ch, cb)
        full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
        cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])
        best = torch.zeros(len(bi) * 7, MAXN, device=dev)
        best.scatter_reduce_(0, (r * 7 + p)[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
        outs.append((best.view(len(bi), 7, MAXN) * prob[:, :, None]).sum(1))
    return outs


def record():
    row = {"step": st["step"], "minutes": round((time.time() - t_start) / 60, 1), "pool_boards": pool["n"], "visited_train": len(visited_train),
           "anchors_in_buffer": bufst["n"], "anchors_total": st["anchors_total"], "roll_steps": st["roll_steps"],
           "episodes": {k: st[k] for k in ("ep_success", "ep_dead", "ep_drop")}, "roll_min": round(st["roll_sec"] / 60, 1),
           "train_min": round(st["train_sec"] / 60, 1), "gpu_max_alloc_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    for nm, a in (("anchor", armA), ("control", armC)):
        o = probe_ab(a["model"])
        row[nm] = {k: {"V": np.round(o[k].mean(0), 4).tolist(), "dV": np.round((o[k] - BASE_AB[k]).mean(0), 4).tolist(),
                       "dV_mid": [round(float((o[k] - BASE_AB[k])[MID[k][:, n], n].mean()), 4) for n in range(MAXN)]} for k in o}
    R["records"].append(row)
    log("REC", json.dumps({k: row[k] for k in ("step", "minutes", "anchors_in_buffer", "pool_boards")}),
        "A dV anchor", row["anchor"]["A"]["dV"], "control", row["control"]["A"]["dV"])
    save_r()


# ---------------- start or resume ----------------
if os.path.exists(CKF):
    ck = torch.load(CKF, map_location=dev, weights_only=False)
    load_segments(ck["segs"])
    for nm, a in (("A", armA), ("C", armC)):
        a["model"].load_state_dict(ck[f"m{nm}"]); a["target"].load_state_dict(ck[f"t{nm}"]); a["opt"].load_state_dict(ck[f"o{nm}"])
    st.update(ck["st"])
    for k in ro:
        ro[k][:] = ck["ro"][k]
    for k in pend:
        pend[k] = [ck["pend"][k].astype(np.float32 if k == "v" else np.int64)] if len(ck["pend"][k]) else []
    fin.update(ck["fin"])
    bufst.update(ck["bufst"])
    for k in BUF:
        BUF[k][:bufst["n"]] = ck["buf"][k].to(dev)
    RNG.bit_generator.state = ck["rng"]
    gtr.set_state(ck["gtr"].cpu())
    walk_stats.update(ck["walk_stats"])
    R = ck["R"]
    R["restarts"].append({"step": st["step"], "pool_boards": pool["n"]})
    log(f"resumed at step {st['step']}, pool {pool['n']}, buffer {bufst['n']}")
    del ck
else:
    for k in range(PRE_W):
        sec = walk_phase(armA["model"])
        log(f"pre-walk {k}: {sec}s, pool {pool['n']}, visited train {len(visited_train)}")
    R["pre_walk"] = {"phases": PRE_W, "pool_boards": pool["n"], "visited_train": len(visited_train), "walk": dict(walk_stats)}
    roll_reset(np.arange(EP_N))
    t0 = time.time()
    for k in range(PRE_R // 5):
        do_roll(5, armA["model"])
        log(f"pre-roll {5 * (k + 1)} steps: {time.time() - t0:.0f}s, buffer {bufst['n']}, pool {pool['n']}, "
            f"succ/dead/drop {st['ep_success']}/{st['ep_dead']}/{st['ep_drop']}")
    R["pre_roll"] = {"steps": st["roll_steps"], "sec": round(time.time() - t0, 1), "buffer": bufst["n"], "pool_boards": pool["n"]}
    st["roll_sec"] = 0.0
    record()
    checkpoint()

deadline_ = t_start + F_MIN * 60  # from this process start (pass the remaining minutes on a resume)
last_ck = time.time()
t_train0 = time.time() - st["train_sec"] - st["roll_sec"]
log(f"training until {time.strftime('%H:%M', time.localtime(deadline_))}")
while time.time() < deadline_:
    s_ = st["step"]
    if s_ % SYNC == 0:
        armA["target"].load_state_dict(armA["model"].state_dict())
        armC["target"].load_state_dict(armC["model"].state_dict())
    if s_ % 50 == 0 and not st["cap_full"] and st["roll_sec"] < ROLL_FRAC * (time.time() - t_train0):
        do_roll(3, armA["model"])
    t0 = time.time()
    lr = LR * min(1.0, (s_ + 1) / WARMUP)
    nA = int(BATCH * AFRAC) if bufst["n"] >= 5000 else 0
    bi, hold, bag = sample_batch(BATCH - nA)
    if nA:
        j = torch.randint(0, bufst["n"], (nA,), device=dev, generator=gtr)
        bi, hold, bag = torch.cat([bi, BUF["b"][j]]), torch.cat([hold, BUF["h"][j]]), torch.cat([bag, BUF["g"][j]])
    yA, yC = backup2([armA["target"], armC["target"]], bi, hold, bag)
    if nA:
        rr = torch.arange(BATCH - nA, BATCH, device=dev)
        cc = BUF["r"][j] - 1
        yA[rr, cc] = (1 - LAM) * yA[rr, cc] + LAM * BUF["o"][j]
    for a, y in ((armA, yA), (armC, yC)):
        for pg in a["opt"].param_groups:
            pg["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = a["model"](ROOT_ROWS[bi], hold, bag).float()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        a["opt"].zero_grad(set_to_none=True)
        loss.backward()
        a["opt"].step()
    st["step"] += 1
    if st["step"] == 100:
        torch.cuda.synchronize()
        log(f"100 steps; gpu max alloc {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    st["train_sec"] += time.time() - t0
    if st["step"] % REC_EVERY == 0:
        record()
    if time.time() - last_ck > CKPT_MIN * 60:
        checkpoint()
        last_ck = time.time()
record()
checkpoint()
torch.save(armA["model"].state_dict(), os.path.join(OUTD, "models", "anchor_final.pt"))
torch.save(armC["model"].state_dict(), os.path.join(OUTD, "models", "control_final.pt"))
R["final_step"] = st["step"]
R["total_minutes"] = round((time.time() - t_start) / 60, 1)
R["walk_stats"] = dict(walk_stats)
save_r()
for f in (TMP_IN, TMP_OUT):
    if os.path.exists(f):
        os.remove(f)
log("done")
