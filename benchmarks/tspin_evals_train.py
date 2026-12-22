"""G6: multi-head fitted value iteration on full boards (heads: tspin_evals_net.py; doc: docs/TSPIN_EVALS_20261222.md).

Starts from the P_n net m5f/models/control_final.pt, reuses the base pool and the visited boards saved by m5f, and adds
boards visited by walkers that follow the new objectives. Data preparation = the source of m5c2_fullboard_fvi.py up to
its training loop (exec'ed, as m5f does). One shared expansion per batch gives the 1-ply targets of all heads.
Pool records hold the spin kind (1 TSM .. 4 TST) but not the cleared lines nor the holes: both are recomputed here from the
stored rows (lines from the cell count).
Usage: <venv python> tspin_evals_train.py [--minutes 120] [--exe EdgeVerify.exe] [--threads 6] [--sync 100] [--batch 4096]
           [--gpu-gb 3.6] [--ckpt-min 10] [--out DIR]     (resumes from DIR/ckpt.pt when it exists)
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch

HERE_ = os.path.dirname(os.path.abspath(__file__))
ROOT_ = os.path.dirname(HERE_)
A_ = sys.argv[1:]


def o_(name, default):
    return type(default)(A_[A_.index(name) + 1]) if name in A_ else default


F_MIN, SYNC_, BATCH_, THR, GPU_GB, CKPT_MIN = o_("--minutes", 120.0), o_("--sync", 100), o_("--batch", 4096), o_("--threads", 6), o_("--gpu-gb", 3.6), o_("--ckpt-min", 10.0)
M2_ = os.path.join(ROOT_, "benchmarks", "results", "m2")
OUTD = o_("--out", os.path.join(M2_, "g6", "train"))
EXE_ = os.path.abspath(o_("--exe", os.path.join(M2_, "g6", "exe", "EdgeVerify.exe")))
P_NET = os.path.join(M2_, "m5f", "models", "control_final.pt")
SEGD = os.path.join(M2_, "m5f", "pool")
os.makedirs(OUTD, exist_ok=True)
if os.path.exists(os.path.join(OUTD, "stop")):  # stop file: do not touch the GPU
    sys.exit(0)
torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
SRC = os.path.join(HERE_, "m5c2_fullboard_fvi.py")
NEWCAP = 1_700_000
sys.path.insert(0, HERE_)
sys.argv = ["m5c2_fullboard_fvi.py", M2_, os.path.join(OUTD, "unused.json"), "--tmp", os.path.join(OUTD, "tmp"), "--models", os.path.join(OUTD, "unused-models"),
            "--resume", P_NET, "--new-cap", str(NEWCAP), "--threads", str(THR), "--pre-walks", "0", "--seed", "0", "--batch", str(BATCH_)]
src = open(SRC, encoding="utf-8").read().split("deadline = t_start + MINUTES * 60")[0]
assert "NEW_CAP * 140" in src
src = src.replace("NEW_CAP * 140", "NEW_CAP * 108")  # tighter move arrays (117 moves per board measured, 1.4M of the boards known)
__file__ = SRC
exec(compile(src, SRC, "exec"))  # noqa: S102  (pool, add_boards, lookup_or_add, sample_batch, feat_a, net_value, model = P net)
EXE = EXE_
from tspin_evals_net import COL, NAMES, NOUT, NPROB, SCALE, Net, child_scores, decode, pi5_values  # noqa: E402

p_net = model.eval()
R = {"config": {"minutes": F_MIN, "sync": SYNC_, "batch": BATCH_, "lr": LR, "warmup": WARMUP, "new_cap": NEWCAP, "threads": THR,
                "start_net": os.path.relpath(P_NET, ROOT_).replace(os.sep, "/"), "heads": NAMES, "reg_scale": SCALE}, "records": [], "restarts": []}
CKF, OUTR = os.path.join(OUTD, "ckpt.pt"), os.path.join(OUTD, "train.json")


# ---------------- pool segments (visited boards of m5f, then the ones added here) ----------------
def load_segment(path):
    global SPIN_IDX, SPIN_ROWS, VISITED_T
    z = np.load(path)
    n0, m0 = int(z["n0"]), int(z["m0"])
    assert n0 == pool["n"] and m0 == pool["m"]
    k, mm = len(z["rows"]), len(z["mcells"])
    ROOT_ROWS[n0:n0 + k] = torch.from_numpy(z["rows"]).to(dev)
    OFF[n0 * 7 + 1:(n0 + k) * 7 + 1] = torch.from_numpy(z["off"]).to(dev)
    MCELLS[m0:m0 + mm] = torch.from_numpy(z["mcells"]).to(dev)
    MKIND[m0:m0 + mm] = torch.from_numpy(z["mkind"]).to(dev)
    SPIN_IDX = torch.cat([SPIN_IDX, torch.from_numpy(z["spin_idx"]).to(dev)])
    SPIN_ROWS = torch.cat([SPIN_ROWS, torch.from_numpy(z["spin_rows"]).to(dev)])
    idx = np.arange(n0, n0 + k)
    for x_, gi in zip(board_hash(z["rows"]).tolist(), idx.tolist()):
        index_of.setdefault(x_, gi)
    it = is_test(z["rows"])
    visited_train.extend(idx[~it].tolist())
    visited_test.extend(idx[it].tolist())
    pool["n"] += k
    pool["m"] += mm
    VISITED_T = torch.tensor(visited_train, dtype=torch.long, device=dev)


for f_ in sorted(x for x in os.listdir(SEGD) if x.startswith("seg") and x.endswith(".npz")):
    load_segment(os.path.join(SEGD, f_))
seg = {"n": pool["n"], "m": pool["m"], "spin": len(SPIN_IDX), "files": []}


def save_segment():
    n, m_, sp = pool["n"], pool["m"], len(SPIN_IDX)
    if n == seg["n"]:
        return
    f = f"seg{len(seg['files']):03d}.npz"
    np.savez(os.path.join(OUTD, f), n0=seg["n"], m0=seg["m"], rows=ROOT_ROWS[seg["n"]:n].cpu().numpy(), off=OFF[seg["n"] * 7 + 1:n * 7 + 1].cpu().numpy(),
             mcells=MCELLS[seg["m"]:m_].cpu().numpy(), mkind=MKIND[seg["m"]:m_].cpu().numpy(), spin_idx=SPIN_IDX[seg["spin"]:sp].cpu().numpy(),
             spin_rows=SPIN_ROWS[seg["spin"]:sp].cpu().numpy())
    seg["files"].append(f)
    seg.update(n=n, m=m_, spin=sp)


# ---------------- per-spin attack and holes (not stored in the pool) ----------------
POP10 = torch.tensor([bin(i).count("1") for i in range(1024)], device=dev)
SP = {"att": torch.zeros(0, device=dev), "holes": torch.zeros(0, device=dev)}
FULL_ATT = torch.tensor([0., 0., 2., 4., 6.], device=dev)


def update_spin_info():
    a = len(SP["att"])
    if a == len(SPIN_IDX):
        return
    idx, rows = SPIN_IDX[a:], SPIN_ROWS[a:].long()
    root = (torch.searchsorted(OFF[:pool["n"] * 7 + 1], idx, right=True) - 1) // 7
    cells = POP10[ROOT_ROWS[root].long()].sum(1) + 4 - POP10[rows].sum(1)
    assert (cells % 10 == 0).all()
    lines, kind = cells // 10, MKIND[idx].long()
    assert (lines[kind >= 2] == kind[kind >= 2] - 1).all() and (lines >= 1).all()
    att = torch.where(kind == 1, (lines == 2).float(), FULL_ATT[kind])
    holes = POP10[rows[:, 1:] & ~rows[:, :-1]].sum(1).float()
    SP["att"], SP["holes"] = torch.cat([SP["att"], att]), torch.cat([SP["holes"], holes])
    R["spin_records"] = {"kinds": torch.bincount(MKIND[SPIN_IDX].long(), minlength=5).tolist(), "mini_with_2_lines": int((SP["att"][MKIND[SPIN_IDX] == 1] > 0).sum())}


update_spin_info()
log("pool", pool, "visited train", len(visited_train), json.dumps(R["spin_records"]))


def children(bi, hold, bag):
    """successors() plus kind / attack / holes of every child (same enumeration and order as successors())."""
    ar = torch.arange(len(bi), device=dev)
    Rr, Pp, MI, H, B = [], [], [], [], []
    for p in range(7):
        has = ((bag >> p) & 1) == 1
        rest = bag & ~(1 << p)
        bn = torch.where(rest == 0, 127, rest)
        for sel, piece, after in ((has, torch.full_like(hold, p), hold), (has & (hold != HOLD_EMPTY) & (hold != p), hold.clamp(max=6), torch.full_like(hold, p))):
            rs = ar[sel]
            key = bi[sel] * 7 + piece[sel]
            lo = OFF[key]
            cnt = OFF[key + 1] - lo
            rep = torch.repeat_interleave(torch.arange(len(rs), device=dev), cnt)
            m = torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(len(rep), device=dev)
            Rr.append(rs[rep]); Pp.append(torch.full_like(m, p)); MI.append(m); H.append(after[sel][rep]); B.append(bn[sel][rep])
        e = has & (hold == HOLD_EMPTY)
        rs = ar[e]
        Rr.append(rs); Pp.append(torch.full_like(rs, p)); MI.append(torch.full_like(rs, -1)); H.append(torch.full_like(rs, p)); B.append(bn[e])
    Rr, Pp, MI, H, B = (torch.cat(x) for x in (Rr, Pp, MI, H, B))
    kind = torch.where(MI >= 0, MKIND[MI.clamp(min=0)].long(), 0)
    rows = ROOT_ROWS[bi[Rr]].int()
    k = torch.nonzero((MI >= 0) & (kind == 0)).squeeze(1)
    c = MCELLS[MI[k]].long()
    rows.index_put_((k[:, None].expand(-1, 4).reshape(-1), (c // 10).reshape(-1)), (1 << (c % 10)).int().reshape(-1), accumulate=True)
    k = torch.nonzero(kind).squeeze(1)
    j = torch.searchsorted(SPIN_IDX, MI[k])
    rows[k] = SPIN_ROWS[j].int()
    att, holes = torch.zeros(len(Rr), device=dev), torch.zeros(len(Rr), device=dev)
    att[k], holes[k] = SP["att"][j], SP["holes"][j]
    return Rr, Pp, rows.short(), H, B, kind, att, holes


@torch.no_grad()
def value(net, rows, hold, bag):
    return torch.cat([decode(net(feat_a(rows[k:k + 32768], hold[k:k + 32768], bag[k:k + 32768]))) for k in range(0, len(rows), 32768)])


@torch.no_grad()
def backup_all(net, bi, hold, bag):
    """1-ply targets of all heads: own optimum = max per column, pi5 columns = value of the pi5 child."""
    n = len(bi)
    r, p, rows, ch, cb, kind, att, holes = children(bi, hold, bag)
    v = value(net, rows, ch, cb)
    own = r * 7 + p
    best = torch.zeros(n * 7, NOUT, device=dev).scatter_reduce_(0, own[:, None].expand(-1, NOUT), child_scores(v, p, kind, att), "amax", include_self=True)
    sc = torch.where(kind > 0, v[:, 3], v[:, 4])
    top = torch.full((n * 7,), -1.0, device=dev).scatter_reduce_(0, own, sc, "amax")
    ix = torch.where(sc == top[own], torch.arange(len(own), device=dev), len(own))
    c = torch.full((n * 7,), len(own), device=dev).scatter_reduce_(0, own, ix, "amin")
    ok = c < len(own)
    c = c[ok]
    for col, x in pi5_values(v[c], kind[c], att[c], holes[c]).items():
        best[ok, col] = x
    prob = ((bag[:, None] >> torch.arange(7, device=dev)) & 1).float() / POP[bag][:, None].float()
    return (best.view(n, 7, NOUT) * prob[:, :, None]).sum(1)


# ---------------- walkers following the new objectives (add the boards they visit) ----------------
gw2 = np.random.default_rng(4100)
WPOL = ["V", "A", "Q1", "F14", "D2", "VP"]
W = {k: np.zeros(2048, np.int64) for k in ("b", "hold", "bag")}
wst = {"added_before": pool["n"], "dead_ends": 0}


def w_reset(sel):
    k = len(sel)
    b = np.asarray(visited_train)[gw2.integers(0, len(visited_train), k)]
    tb = TRAIN_BASE.cpu().numpy()
    W["b"][sel] = np.where(gw2.random(k) < 0.5, b, tb[gw2.integers(0, len(tb), k)])
    W["hold"][sel], W["bag"][sel] = gw2.integers(0, 8, k), gw2.integers(1, 128, k)


@torch.no_grad()
def walk_new(net, steps):
    n = 2048
    pol = np.arange(n) % len(WPOL)
    col = torch.from_numpy(np.array([COL["P5"] if w == "VP" else COL[w] for w in WPOL])[pol]).to(dev)
    for _ in range(steps):
        mem = ((W["bag"][:, None] >> np.arange(7)) & 1).astype(float)
        p = (np.cumsum(mem, 1) <= gw2.random(n)[:, None] * mem.sum(1, keepdims=True)).sum(1)
        rest = W["bag"] & ~(1 << p)
        nbag = np.where(rest == 0, 127, rest)
        r, pp, rows, ch, _, kind, att, _ = children(torch.from_numpy(W["b"]).to(dev), torch.from_numpy(W["hold"]).to(dev), torch.from_numpy(1 << p).to(dev))
        v = value(net, rows, ch, torch.from_numpy(nbag).to(dev)[r])
        s = child_scores(v, pp, kind, att).gather(1, col[r][:, None]).squeeze(1) + 1e-7 * torch.rand(len(r), device=dev)
        rn = torch.from_numpy(gw2.random(n) < 0.1).to(dev)
        s = torch.where(rn[r], torch.rand(len(r), device=dev), s).cpu().numpy()
        rr = r.cpu().numpy()
        order = np.lexsort((-s, rr))
        first = order[np.r_[0, np.nonzero(np.diff(rr[order]))[0] + 1]]
        live = rr[first]
        rows_np = rows[torch.from_numpy(first).to(dev)].cpu().numpy()
        idx = lookup_or_add(rows_np)
        update_spin_info()  # new spin records must have attack / holes before the next step
        good = idx >= 0
        W["b"][live[good]], W["hold"][live[good]], W["bag"][live[good]] = idx[good], ch.cpu().numpy()[first[good]], nbag[live[good]]
        dead = np.setdiff1d(np.arange(n), live[good])
        wst["dead_ends"] += len(dead)
        w_reset(dead)
    update_spin_info()


# ---------------- training ----------------
net = Net(NF).to(dev)
net.load_p_net(torch.load(P_NET, map_location=dev))
tgt_net = copy.deepcopy(net).eval()
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-5)
st = {"step": 0, "walks": 0, "minutes": 0.0}
STOPF = os.path.join(OUTD, "stop")  # create this file to end the run cleanly
SC = torch.tensor(SCALE, device=dev)
WALK_AT = [1500, 4000, 7000, 10000]

if os.path.exists(CKF):
    ck = torch.load(CKF, map_location=dev, weights_only=False)
    for f_ in ck["files"]:
        load_segment(os.path.join(OUTD, f_))
    seg.update(n=pool["n"], m=pool["m"], spin=len(SPIN_IDX), files=list(ck["files"]))
    update_spin_info()
    net.load_state_dict(ck["net"]); tgt_net.load_state_dict(ck["tgt"]); opt.load_state_dict(ck["opt"])
    st.update(ck["st"]); R = ck["R"]; gtr.set_state(ck["gtr"].cpu())
    R["restarts"].append(st["step"])
    log("resumed at step", st["step"], "pool", pool)
w_reset(np.arange(2048))
P0 = {k: net_value(p_net, ROOT_ROWS[b], h, g).mean(0).tolist() for k, (b, h, g) in PROBE.items()} if PROBE else {}
gp2 = torch.Generator(device=dev)
gp2.manual_seed(55)
PB = {"base": TRAIN_BASE[torch.randint(0, len(TRAIN_BASE), (8192,), device=dev, generator=gp2)],
      "visited": VISITED_T[torch.randint(0, 1_000_000, (8192,), device=dev, generator=gp2)]}
PH, PG = torch.randint(0, 8, (8192,), device=dev, generator=gp2), torch.randint(1, 128, (8192,), device=dev, generator=gp2)
PREF = {k: net_value(p_net, ROOT_ROWS[b], PH, PG) for k, b in PB.items()}


def record_(final=False):
    row = {"step": st["step"], "minutes": round(st["minutes"], 1), "pool_boards": pool["n"], "gpu_max_alloc_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    net.eval()
    for k, b in PB.items():
        v = value(net, ROOT_ROWS[b], PH, PG)
        y = torch.cat([backup_all(net, b[i:i + 2048], PH[i:i + 2048], PG[i:i + 2048]) for i in range(0, 8192, 2048)])
        row[k] = {n: round(float(x), 4) for n, x in zip(NAMES, v.mean(0))}
        row[k + "_resid"] = {n: round(float(x), 4) for n, x in zip(NAMES, (v - y).abs().mean(0))}
        row[k + "_P_drift"] = {"mean": [round(float(x), 4) for x in (v[:, :5] - PREF[k]).mean(0)], "abs": [round(float(x), 4) for x in (v[:, :5] - PREF[k]).abs().mean(0)]}
    net.train()
    R["records"].append(row)
    json.dump(R, open(OUTR, "w", encoding="utf-8"), indent=1)
    show = ("P5", "Q1", "Q2", "F7", "F14", "D1", "D2", "K1", "K3", "V", "A", "VP", "AP", "N", "H")
    log("REC", st["step"], pool["n"], {k: [row[k][n] for n in show] for k in PB}, "Pdrift", row["visited_P_drift"]["mean"])


def checkpoint_():
    save_segment()
    torch.save({"net": net.state_dict(), "tgt": tgt_net.state_dict(), "opt": opt.state_dict(), "st": dict(st), "R": R, "files": list(seg["files"]), "gtr": gtr.get_state()}, CKF + ".tmp")
    os.replace(CKF + ".tmp", CKF)
    torch.save(net.state_dict(), os.path.join(OUTD, "net.pt"))


log("GPU after setup", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
# self-check: children() equals successors(), and the P columns of backup_all() equal backup() of the source
bi, hold, bag = sample_batch(2048)
a, b = children(bi, hold, bag), successors(bi, hold, bag)
ka = sorted(zip(a[0].tolist(), a[1].tolist(), a[3].tolist(), a[4].tolist(), board_hash(a[2].cpu().numpy()).tolist(), (a[5] > 0).tolist()))
kb = sorted(zip(b[0].tolist(), b[1].tolist(), b[3].tolist(), b[4].tolist(), board_hash(b[2].cpu().numpy()).tolist(), b[5].tolist()))
assert ka == kb
if st["step"] == 0:
    d_ = (backup_all(net, bi, hold, bag)[:, :5] - backup(p_net, bi, hold, bag)).abs()
    R["self_check"] = {"children_equal": True, "P_backup_max_abs_diff": round(float(d_.max()), 5), "mean": round(float(d_.mean()), 6)}
    log("self check", json.dumps(R["self_check"]))
del a, b, ka, kb
t_beg, last_ck, base_min = time.time(), time.time(), st["minutes"]
if st["step"] == 0:
    record_()
while time.time() - t_beg < F_MIN * 60 and not os.path.exists(STOPF):
    s_ = st["step"]
    if s_ % SYNC_ == 0:
        tgt_net.load_state_dict(net.state_dict())
    if st["walks"] < len(WALK_AT) and s_ >= WALK_AT[st["walks"]]:
        t0 = time.time()
        walk_new(tgt_net, 40)
        st["walks"] += 1
        log(f"walk phase {st['walks']}: {time.time() - t0:.0f}s, pool {pool['n']}, dead ends {wst['dead_ends']}")
    bi, hold, bag = sample_batch(BATCH_)
    y = torch.cat([backup_all(tgt_net, bi[i:i + 1024], hold[i:i + 1024], bag[i:i + 1024]) for i in range(0, BATCH_, 1024)])
    raw = net(feat_a(ROOT_ROWS[bi], hold, bag))
    loss_p = nn.functional.binary_cross_entropy_with_logits(raw[:, :NPROB], y[:, :NPROB].clamp(0, 1), reduction="none").mean(0).sum() / 5
    loss_r = nn.functional.mse_loss(raw[:, NPROB:], y[:, NPROB:] / SC, reduction="none").mean(0).sum()
    for pg in opt.param_groups:
        pg["lr"] = LR * min(1.0, (s_ + 1) / WARMUP) * (1.0 if time.time() - t_beg < (F_MIN - 12) * 60 else 0.3)  # smaller steps in the last 12 minutes
    opt.zero_grad(set_to_none=True)
    (loss_p + loss_r).backward()
    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    opt.step()
    st["step"] += 1
    st["minutes"] = base_min + (time.time() - t_beg) / 60
    if st["step"] == 100:
        log("100 steps", round(time.time() - t_beg, 1), "s; gpu max", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
    if st["step"] % 1000 == 0:
        record_()
    if time.time() - last_ck > CKPT_MIN * 60:
        checkpoint_()
        last_ck = time.time()
record_()
checkpoint_()
for f_ in (TMP_IN, TMP_OUT):
    if os.path.exists(f_):
        os.remove(f_)
log("done")
