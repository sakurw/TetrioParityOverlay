"""M5c layer diagnostics (2026-12-14): why do P_4 / P_5 of the m5c full-board FVI net not learn?

Usage: <venv python> m5c_layer_diag.py <work dir> <out.json> [--boards K] [--mode diag|exp|both] [--exp-steps N] [--budget-min M]

Read-only on the m5c artifacts. Loads a K-board subset of the m5b base pool (CPU subset, small GPU footprint) and the
saved m5c checkpoints (<work dir>/m5c-models/A_m5c_{s10000,s20000,s30000,final}_seed0.pt).
diag: per checkpoint and layer n: pred mean/std, 1-ply self backup, |residual|, signed residual, the part of the
      target that comes through T-spin children (backup with vs without spin children), share of (state, piece)
      draws whose best child is a T-spin child, per-layer gradient norm of the m5c loss (BCE mean over 5 outputs),
      head row norms / bias, monotonicity violations.
exp:  short fine-tunes on the base subset only (the m5c visited pool was not saved): constant LR, different target
      sync intervals; reports how fast the per-layer means move per step / per sync.
The visited pool is missing, so numbers are for base (uniform) boards only.
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

args = sys.argv[1:]


def opt_arg(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


WORK, OUTJ = args[0], args[1]
KB, MODE = opt_arg("--boards", 150_000), opt_arg("--mode", "both")
EXP_STEPS, BUDGET_MIN, BATCH = opt_arg("--exp-steps", 2000), opt_arg("--budget-min", 16.0), opt_arg("--batch", 4096)
MAXN, HOLD_EMPTY = 5, 7
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
dev = torch.device("cuda")
t_start = time.time()
result = json.load(open(OUTJ, encoding="utf-8")) if os.path.exists(OUTJ) else {}
result["config"] = {"boards": KB, "mode": MODE, "exp_steps": EXP_STEPS, "batch": BATCH}


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


def save():
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)


# ---------------- shape split (identical to m5c) ----------------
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
    with np.errstate(over="ignore"):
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


# ---------------- CPU subset of the base pool ----------------
root_all = np.load(os.path.join(WORK, "m5b-pool-1000000-root.npy"), mmap_mode="r")
off_all = np.load(os.path.join(WORK, "m5b-pool-1000000-off.npy"))
N0 = len(root_all)
sel = np.sort(np.random.default_rng(31).choice(N0, KB, replace=False))
root_np = np.asarray(root_all[sel])
cnt7 = np.diff(off_all).reshape(N0, 7)[sel].reshape(-1)
lo7 = off_all[:-1].reshape(N0, 7)[sel].reshape(-1)
new_off = np.concatenate([[0], np.cumsum(cnt7)])
mi = np.repeat(lo7 - new_off[:-1], cnt7) + np.arange(new_off[-1])
mkind_np = np.load(os.path.join(WORK, "m5b-pool-1000000-mkind.npy"), mmap_mode="r")[mi]
mcells_np = np.load(os.path.join(WORK, "m5b-pool-1000000-mcells.npy"), mmap_mode="r")[mi]
spin_local = np.nonzero(mkind_np != 0)[0]
spin_rows_np = np.load(os.path.join(WORK, "m5b-pool-1000000-mrows.npy"), mmap_mode="r")[mi[spin_local], :20].astype(np.int16)
ROOT_ROWS = torch.from_numpy(root_np.astype(np.int16)).to(dev)
OFF = torch.from_numpy(new_off.astype(np.int64)).to(dev)
MCELLS = torch.from_numpy(np.ascontiguousarray(mcells_np)).to(dev)
MKIND = torch.from_numpy(np.ascontiguousarray(mkind_np)).to(dev)
SPIN_IDX = torch.from_numpy(spin_local).to(dev)
SPIN_ROWS = torch.from_numpy(spin_rows_np).to(dev)
TRAIN_BASE = torch.from_numpy(np.nonzero(~is_test(root_np))[0]).to(dev)
POP = torch.tensor([bin(i).count("1") for i in range(128)], device=dev)
result["pool"] = {"boards": KB, "moves": int(new_off[-1]), "spin_moves": int(len(spin_local)), "train_boards": int(len(TRAIN_BASE)),
                  "spin_move_share": round(len(spin_local) / int(new_off[-1]), 5)}
log("pool", json.dumps(result["pool"]), f"gpu alloc {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB")
del off_all, mi, mkind_np, mcells_np

# ---------------- encoding A + model (identical to m5c) ----------------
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


def successors(bi, hold, bag):
    """Identical to m5c successors()."""
    ar = torch.arange(len(bi), device=dev)
    R, P, MI, RB, H, B, S = [], [], [], [], [], [], []
    for p in range(7):
        has = ((bag >> p) & 1) == 1
        rest = bag & ~(1 << p)
        bn = torch.where(rest == 0, torch.full_like(rest, 127), rest)

        def add(sel_, piece, hold_after):
            rs = ar[sel_]
            lo = OFF[bi[sel_] * 7 + piece[sel_]]
            cnt = OFF[bi[sel_] * 7 + piece[sel_] + 1] - lo
            rep = torch.repeat_interleave(torch.arange(len(rs), device=dev), cnt)
            m = torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(len(rep), device=dev)
            R.append(rs[rep]); P.append(torch.full_like(m, p)); MI.append(m); RB.append(torch.full_like(m, -1))
            H.append(hold_after[sel_][rep]); B.append(bn[sel_][rep]); S.append(MKIND[m] != 0)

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
def backup(model, bi, hold, bag, chunk=4096, detail=False):
    """m5c backup. detail=True also returns the backup WITHOUT T-spin children, the probability mass of piece draws
    whose best child is a T-spin child (per layer), and the mass of draws that have any T-spin child."""
    out = torch.empty(len(bi), MAXN, device=dev)
    if detail:
        out_ns = torch.empty(len(bi), MAXN, device=dev)
        sel_mass = torch.empty(len(bi), MAXN, device=dev)
        has_mass = torch.empty(len(bi), device=dev)
        dead_mass = torch.empty(len(bi), device=dev)
        nchild = nspin = 0
    for k in range(0, len(bi), chunk):
        b_, h_, g_ = bi[k:k + chunk], hold[k:k + chunk], bag[k:k + chunk]
        r, p, rows, ch, cb, spin = successors(b_, h_, g_)
        prob = torch.zeros(len(b_), 7, device=dev)
        for q in range(7):
            prob[:, q] = ((g_ >> q) & 1).float() / POP[g_].float()
        v = net_value(model, rows, ch, cb)
        full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
        cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])
        key = (r * 7 + p)[:, None].expand(-1, MAXN)
        best = torch.zeros(len(b_) * 7, MAXN, device=dev)
        best.scatter_reduce_(0, key, cand, "amax", include_self=True)
        out[k:k + chunk] = (best.view(len(b_), 7, MAXN) * prob[:, :, None]).sum(1)
        if detail:
            bns = torch.zeros(len(b_) * 7, MAXN, device=dev)
            bns.scatter_reduce_(0, key, torch.where(spin[:, None], torch.zeros_like(cand), cand), "amax", include_self=True)
            bsp = torch.full((len(b_) * 7, MAXN), -1.0, device=dev)
            bsp.scatter_reduce_(0, key, torch.where(spin[:, None], cand, torch.full_like(cand, -1.0)), "amax", include_self=True)
            anyc = torch.zeros(len(b_) * 7, device=dev)
            anyc.scatter_reduce_(0, r * 7 + p, torch.ones(len(r), device=dev), "amax", include_self=True)
            out_ns[k:k + chunk] = (bns.view(len(b_), 7, MAXN) * prob[:, :, None]).sum(1)
            sel_mass[k:k + chunk] = ((bsp > bns).float().view(len(b_), 7, MAXN) * prob[:, :, None]).sum(1)
            has_mass[k:k + chunk] = ((bsp[:, 0] >= 0).float().view(len(b_), 7) * prob).sum(1)
            dead_mass[k:k + chunk] = ((1 - anyc).view(len(b_), 7) * prob).sum(1)
            nchild += len(spin); nspin += int(spin.sum())
    if detail:
        return out, out_ns, sel_mass, has_mass, dead_mass, nspin / max(nchild, 1), nchild / len(bi)
    return out


def load(name):
    sd = torch.load(os.path.join(WORK, "m5c-models", name), map_location=dev)
    m = MLP(sd["net.0.weight"].shape[1]).to(dev)
    m.load_state_dict(sd)
    return m


def rl(t):
    return [round(float(x), 5) for x in t.tolist()]


g = torch.Generator(device=dev); g.manual_seed(5)
NP = 8192
P_BI = TRAIN_BASE[torch.randint(0, len(TRAIN_BASE), (NP,), device=dev, generator=g)]
P_HOLD = torch.randint(0, 8, (NP,), device=dev, generator=g)
P_BAG = torch.randint(1, 128, (NP,), device=dev, generator=g)
CKPTS = [("s10000", "A_m5c_s10000_seed0.pt"), ("s20000", "A_m5c_s20000_seed0.pt"), ("s30000", "A_m5c_s30000_seed0.pt"), ("final", "A_m5c_final_seed0.pt")]


def m5c_lr(s, steps=40_000):
    return 1e-3 * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)) + 1e-6


def diag_model(model, prev=None):
    model.eval()
    row = {}
    pv = net_value(model, ROOT_ROWS[P_BI], P_HOLD, P_BAG)
    y, y_ns, sel_mass, has_mass, dead_mass, spin_share, nchild = backup(model, P_BI, P_HOLD, P_BAG, detail=True)
    row["pred_mean"], row["pred_std"] = rl(pv.mean(0)), rl(pv.std(0))
    row["pred_q05_q50_q95"] = [rl(torch.quantile(pv[:, n], torch.tensor([0.05, 0.5, 0.95], device=dev))) for n in range(MAXN)]
    row["backup_mean"] = rl(y.mean(0))
    row["abs_residual"] = rl((pv - y).abs().mean(0))
    row["signed_residual_backup_minus_pred"] = rl((y - pv).mean(0))
    row["backup_without_spin_children_mean"] = rl(y_ns.mean(0))
    row["spin_link_gain_mean"] = rl((y - y_ns).mean(0))  # how much of the target arrives through P_{n-1} of T-spin children
    row["draw_mass_best_child_is_spin"] = rl(sel_mass.mean(0))
    row["draw_mass_with_any_spin_child"] = round(float(has_mass.mean()), 5)
    row["states_with_any_spin_child"] = round(float((has_mass > 0).float().mean()), 5)
    row["draw_mass_dead_end"] = round(float(dead_mass.mean()), 5)
    row["spin_share_of_children"], row["children_per_state"] = round(spin_share, 5), round(nchild, 1)
    row["mono_violation_share_Pn_gt_Pn-1_by_0.02"] = rl((pv[:, 1:] > pv[:, :-1] + 0.02).float().mean(0))
    row["corr_with_layer_below"] = [round(float(np.corrcoef(pv[:, n].cpu().numpy(), pv[:, n - 1].cpu().numpy())[0, 1]), 3) for n in range(1, MAXN)]
    if prev is not None:  # target = previous checkpoint (lagged target, upper bound on what the target net gave)
        yp = backup(prev, P_BI, P_HOLD, P_BAG)
        row["abs_residual_vs_prev_ckpt_target"] = rl((pv - yp).abs().mean(0))
    # per-layer gradient norms of the m5c loss (BCE averaged over batch and the 5 outputs), self target
    model.train()
    params = [p for p in model.parameters()]
    logits = model(ROOT_ROWS[P_BI[:BATCH]], P_HOLD[:BATCH], P_BAG[:BATCH]).float()
    grads = []
    for n in range(MAXN):
        ln = nn.functional.binary_cross_entropy_with_logits(logits[:, n], y[:BATCH, n]) / MAXN
        gs = torch.autograd.grad(ln, params, retain_graph=True)
        grads.append(torch.cat([x.flatten() for x in gs]))
    G = torch.stack(grads)
    row["grad_norm_per_layer"] = [float(f"{x:.4g}") for x in G.norm(dim=1).tolist()]
    row["grad_norm_share"] = rl(G.norm(dim=1) / G.norm(dim=1).sum())
    cs = nn.functional.cosine_similarity(G[:, None, :], G[None, :, :], dim=2)
    row["grad_cos_with_layer_below"] = rl(torch.stack([cs[n, n - 1] for n in range(1, MAXN)]))
    # entropy floor: BCE with soft targets has loss H(y) at the optimum; excess = loss - H(y)
    with torch.no_grad():
        yb = y[:BATCH].clamp(1e-6, 1 - 1e-6)
        ent = -(yb * yb.log() + (1 - yb) * (1 - yb).log()).mean(0)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y[:BATCH], reduction="none").mean(0)
        row["bce_excess_per_layer"] = [float(f"{x:.4g}") for x in (bce - ent).tolist()]
    head = model.net[-1]
    row["head_row_norm"], row["head_bias"] = rl(head.weight.detach().norm(dim=1)), rl(head.bias.detach())
    model.eval()
    return row


if MODE in ("diag", "both"):
    result["m5c_lr_at_step"] = {str(s): float(f"{m5c_lr(s):.3g}") for s in (0, 5000, 10000, 20000, 30000, 34000, 36000, 38000, 39999)}
    torch.manual_seed(0)
    init = MLP(ROOT_ROWS.shape[1] and 155 if False else feat_a(ROOT_ROWS[:2], P_HOLD[:2], P_BAG[:2]).shape[1]).to(dev)
    result["diag"] = {"init_seed0": diag_model(init)}
    log("init", json.dumps(result["diag"]["init_seed0"]))
    prev = None
    for label, fn in CKPTS:
        m = load(fn)
        result["diag"][label] = diag_model(m, prev)
        log(label, json.dumps(result["diag"][label]))
        prev = m
    del prev, m, init
    save()


def finetune(label, start, steps, sync, lr, tau=0.0, copy_rows=None):
    """Constant-LR fine-tune on the base subset. sync = hard target sync interval; tau > 0 = Polyak target instead."""
    model = load(start)
    if copy_rows:  # warm start: head row dst := head row src
        with torch.no_grad():
            for dst, src in copy_rows:
                model.net[-1].weight[dst] = model.net[-1].weight[src]
                model.net[-1].bias[dst] = model.net[-1].bias[src]
    target = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    gt = torch.Generator(device=dev); gt.manual_seed(77)
    rows = []

    def probe(s):
        model.eval()
        pv = net_value(model, ROOT_ROWS[P_BI], P_HOLD, P_BAG)
        bk = backup(model, P_BI, P_HOLD, P_BAG)
        rows.append({"step": s, "pred_mean": rl(pv.mean(0)), "pred_std": rl(pv.std(0)), "abs_residual": rl((pv - bk).abs().mean(0))})
        model.train()

    t0 = time.time()
    model.train()
    for s in range(steps):
        if tau == 0.0 and s % sync == 0:
            target.load_state_dict(model.state_dict())
        if s % 500 == 0:
            probe(s)
        bi = TRAIN_BASE[torch.randint(0, len(TRAIN_BASE), (BATCH,), device=dev, generator=gt)]
        hold = torch.randint(0, 8, (BATCH,), device=dev, generator=gt)
        bag = torch.randint(1, 128, (BATCH,), device=dev, generator=gt)
        y = backup(target, bi, hold, bag, chunk=BATCH)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ROOT_ROWS[bi], hold, bag).float()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if tau > 0.0:
            with torch.no_grad():
                for pt, pm in zip(target.parameters(), model.parameters()):
                    pt.lerp_(pm, tau)
    probe(steps)
    sec = time.time() - t0
    d = [round(b - a, 4) for a, b in zip(rows[0]["pred_mean"], rows[-1]["pred_mean"])]
    res = {"start": start, "steps": steps, "sync": sync, "tau": tau, "lr": lr, "copy_rows": copy_rows, "seconds": round(sec, 1),
           "delta_pred_mean": d, "delta_per_1k_steps": [round(x * 1000 / steps, 4) for x in d], "probes": rows}
    log(label, json.dumps({k: v for k, v in res.items() if k != "probes"}), "end", json.dumps(rows[-1]))
    return res


if MODE in ("exp", "both"):
    exps = result.setdefault("exp", {})
    plan = [
        # (label, start, sync, lr, tau, copy_rows)
        ("s10k_sync2000_lr1e-3", "A_m5c_s10000_seed0.pt", 2000, 1e-3, 0.0, None),   # m5c regime at that point
        ("s10k_sync250_lr1e-3", "A_m5c_s10000_seed0.pt", 250, 1e-3, 0.0, None),
        ("final_sync2000_lr3e-4", "A_m5c_final_seed0.pt", 2000, 3e-4, 0.0, None),
        ("final_sync250_lr3e-4", "A_m5c_final_seed0.pt", 250, 3e-4, 0.0, None),
        ("final_sync250_lr3e-4_warmP5fromP4", "A_m5c_final_seed0.pt", 250, 3e-4, 0.0, [(4, 3)]),
        ("final_polyak0.01_lr3e-4", "A_m5c_final_seed0.pt", 0, 3e-4, 0.01, None),
    ]
    for label, start, sync, lr, tau, cr in plan:
        if label in exps:
            continue
        if (time.time() - t_start) / 60 > BUDGET_MIN:
            log("budget reached, skipping", label)
            exps.setdefault("_skipped", []).append(label)
            continue
        exps[label] = finetune(label, start, EXP_STEPS, sync, lr, tau, cr)
        save()

result["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
result["gpu_max_reserved_GB"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
result["total_minutes"] = round((time.time() - t_start) / 60, 1)
save()
log("done", result["gpu_max_alloc_GB"], "GB alloc", result["gpu_max_reserved_GB"], "GB reserved")
