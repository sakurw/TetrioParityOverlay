"""Experiment 5a: Cheapest (<= 2.0 GPU hours) refutation pilot for multi-aim B-tree leaf + proxy distillation (no TD).

Triggered by Experiment 1b (v4 out-of-sample S_tree6 = 0.7021 +- 0.0824 < 0.75, S_residual = 0.2979 > 0.25, K=3 over 1-cand z = 1.42 <= 2.0).
Tests whether direct, zero-TD supervision from frozen-run15 B-tree rollouts across ALL FIVE aims (aim = 1..5) on undecided tall boards
and 5-ply masked search leaves (both top-32 chosen leaves and top-128 \\ top-32 proxy-excluded leaves) can significantly reduce out-of-sample
v4 undecided tall value scatter without degrading exact P_2/P_3 calibration or violating proof upper bounds.

Strict data hygiene:
  - Training boards & harvested 5-ply leaves come ONLY from allowed pre-2026-12-15 training-split replay games (excluding m6_expert.excluded_games()
    with twin-recording closure, held-out checkpoint games, all v3/v4 boards and their left-right mirrors, and m6_common.held_out test shapes).
  - Checkpoint selection uses ONLY the 256 held-out training-split states (`ckpt_dev`).
  - Optional 1-parameter per-layer tapered logit shift is fitted ONLY by 5-fold replay-game CV on v3 undecided tall states.
  - Out-of-sample refutation gate runs ONCE on v4 undecided tall states (reusing exp1b's 160 paired B(aim=n) games when present) + truth-audit (444 states).

Expected runtime: ~45-70 min on RTX 4080 SUPER (~30-45 min on A100), hard-capped strictly below 2.0 GPU hours (--max-hours 1.85).
    python -u new/exp5a_btree_retrain_pilot.py tiny [--gpu-gb 2.8]
    python -u new/exp5a_btree_retrain_pilot.py label [--vis-states 1200] [--leaf-states 1200] [--leaf-queues 4] [--lines 8] [--depth 2] [--chunk 64] [--max-hours 1.85] [--gpu-gb 4.0] [--out new/out/exp5a]
    python -u new/exp5a_btree_retrain_pilot.py train [--updates 1200] [--batch 2048] [--lr 1e-4] [--lr-proxy 3e-4] [--gpu-gb 4.0] [--out new/out/exp5a]
    python -u new/exp5a_btree_retrain_pilot.py score [--exp1b-dir new/out/exp1b] [--exp1-dir new/out/exp1] [--gpu-gb 4.0] [--out new/out/exp5a]
    python -u new/exp5a_btree_retrain_pilot.py run [--max-hours 1.85] [--gpu-gb 4.0] [--exp1b-dir new/out/exp1b] [--out new/out/exp5a]
Stop: create file STOP in the output folder; never kill a CUDA process."""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ORIG_ARGV = sys.argv[:]
ORIG_CWD = os.getcwd()
NEW_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(NEW_DIR)
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
for _p in (NEW_DIR, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp1_scatter_causes as E1  # noqa: E402 (note: chdirs into BENCH_DIR)
import exp1b_clean_gate as E1B  # noqa: E402
import m6_common as C  # noqa: E402
import m6_expert as EX  # noqa: E402
import m6_fast  # noqa: E402
import m6_refine as E_  # noqa: E402
import m6_refine_b as G  # noqa: E402
import m6_refine_player as P1  # noqa: E402
import remix_test as R_  # noqa: E402
from m6_common import NL, dev  # noqa: E402

C.move_feats = m6_fast.move_feats
m6_fast.ROOTS = 1024  # 4x safety room inside m6_fast.CAP = 7,864,320

OUT_DIR = os.path.abspath(os.path.join(ORIG_CWD, E1.cli_opt("--out", os.path.join(NEW_DIR, "out", "exp5a"))))
EXP1B_DIR = os.path.abspath(os.path.join(ORIG_CWD, E1.cli_opt("--exp1b-dir", os.path.join(NEW_DIR, "out", "exp1b"))))
EXP1_DIR = os.path.abspath(os.path.join(ORIG_CWD, E1.cli_opt("--exp1-dir", os.path.join(NEW_DIR, "out", "exp1"))))

THRESHOLDS_PATH = os.path.join(NEW_DIR, "exp5a-thresholds.json")
with open(THRESHOLDS_PATH, encoding="utf-8") as _tf:
    THRESHOLDS_FIXED_BEFOREHAND = json.load(_tf)


class TimeBudgetExceeded(Exception):
    pass


def check_guard(stop_path, t_start=None, max_hours=None):
    E1.check_stop(stop_path)
    if t_start is not None and max_hours is not None and (time.time() - t_start) / 3600.0 >= max_hours:
        torch.cuda.synchronize()
        raise TimeBudgetExceeded(f"wall-clock limit {max_hours:.2f} h reached cleanly")


# ------------------------------------------------ board hygiene & mirror exclusion ------------------------------------------------
def board_bytes_with_mirrors(rows_np):
    """Returns a set of 40-byte keys for rows_np [N, 20] int16 and their left-right mirrors."""
    if len(rows_np) == 0:
        return set()
    r = rows_np.astype(np.int16)
    out = {x.tobytes() for x in r}
    rt = torch.from_numpy(r).to(dev)
    z = torch.zeros(len(rt), dtype=torch.long, device=dev)
    mr = C.mirror(rt, z, z, z)[0].cpu().numpy().astype(np.int16)
    out |= {x.tobytes() for x in mr}
    return out


def allowed_board_mask(rows_np, forbidden_keys, min_col=6):
    """True where lowest column >= min_col, not in C.held_out (mirror-closed shape split), and not in forbidden_keys."""
    if len(rows_np) == 0:
        return np.zeros(0, bool)
    r = rows_np.astype(np.int16)
    tall = P1.lowest(r) >= min_col
    not_forb = np.array([x.tobytes() not in forbidden_keys for x in r], bool)
    keep = tall & not_forb
    if keep.any():
        idx = np.nonzero(keep)[0]
        ho = []
        for s in range(0, len(idx), 16384):
            rt = torch.from_numpy(r[idx[s:s + 16384]]).to(dev)
            ho.append(C.held_out(rt).cpu().numpy())
        keep[idx] &= ~np.concatenate(ho)
    return keep


# ------------------------------------------------ detached multi-aim B-tree teacher (aim = 1..5, no TD) ------------------------------------------------
def btree_1aim_6piece(TR, rows, hold, bag, win, aim_n, L=8, depth=2, delta=0.005, seed=0):
    """Evaluates frozen-run15 B-tree for a single aim_n in 1..5 on 6-piece states."""
    N = len(rows)
    if N == 0:
        return np.zeros((0,), np.float32)
    d_use = min(depth, 2) if aim_n <= 2 else depth
    m_sel = min(3, d_use)
    tr = E1B.clean_tree_rollout(TR, rows, hold, bag, win, aim_n, L=L, depth=d_use, seed=seed + aim_n * 1009)
    out = E1B.select_tree_answer(tr, K_use=3, m_sel=m_sel, m_eval=d_use, delta=delta, split_lines=False)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def btree_5aim_6piece(TR, rows, hold, bag, win, L=8, depth=2, delta=0.005, seed=0):
    """Evaluates frozen-run15 B-tree (K=3 move-diverse top=128 + 5-ply root rescue, exact m=1 bag enumeration, L Sobol lines to `depth`)
    independently for ALL FIVE aims aim_n = 1..5 on 6-piece states (bag = set before win[:, 1]), enforcing P_1 >= ... >= P_5."""
    N = len(rows)
    if N == 0:
        return np.zeros((0, NL), np.float32)
    out = np.empty((N, NL), np.float64)
    for aim_n in range(1, NL + 1):
        out[:, aim_n - 1] = btree_1aim_6piece(TR, rows, hold, bag, win, aim_n, L=L, depth=depth, delta=delta, seed=seed)
    out = np.minimum.accumulate(np.clip(out, 0.0, 1.0), axis=1)
    return out.astype(np.float32)


def label_visible_w_1aim(TR, w_rows, w_hold, w_g0, w_q5, aim_n, L=8, depth=2, seed=0):
    """Exact 1/|tail| 6th-piece enumeration over tail(w_g0, w_q5) -> B-tree(aim_n) target for W(w_rows, w_hold, w_g0, w_q5)."""
    N = len(w_rows)
    if N == 0:
        return np.zeros((0,), np.float32)
    tail = P1.bags(w_g0, w_q5)[:, -1]
    after1 = P1.bags(w_g0, w_q5[:, :1])[:, 0]
    have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
    ii, cc = np.nonzero(have)
    win6 = np.concatenate([w_q5[ii], cc[:, None]], axis=1)
    vals = btree_1aim_6piece(TR, w_rows[ii], w_hold[ii], after1[ii], win6, aim_n, L=L, depth=depth, seed=seed).astype(np.float64)
    acc = np.zeros((N,), np.float64)
    np.add.at(acc, ii, vals)
    cnt = np.maximum(have.sum(1), 1)
    return np.clip(acc / cnt, 0.0, 1.0).astype(np.float32)


def label_visible_w_states(TR, w_rows, w_hold, w_g0, w_q5, L=8, depth=2, seed=0):
    """Exact 1/|tail| 6th-piece enumeration over tail(w_g0, w_q5) -> B-tree(aim=1..5) target for W(w_rows, w_hold, w_g0, w_q5)."""
    N = len(w_rows)
    if N == 0:
        return np.zeros((0, NL), np.float32)
    tail = P1.bags(w_g0, w_q5)[:, -1]
    after1 = P1.bags(w_g0, w_q5[:, :1])[:, 0]
    have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
    ii, cc = np.nonzero(have)
    win6 = np.concatenate([w_q5[ii], cc[:, None]], axis=1)
    vals = btree_5aim_6piece(TR, w_rows[ii], w_hold[ii], after1[ii], win6, L=L, depth=depth, seed=seed).astype(np.float64)
    acc = np.zeros((N, NL), np.float64)
    np.add.at(acc, ii, vals)
    cnt = np.maximum(have.sum(1, keepdims=True), 1)
    return np.minimum.accumulate(np.clip(acc / cnt, 0.0, 1.0), axis=1).astype(np.float32)


def draw_sobol_6piece_queues(g0, Q, seed):
    """Draws Q Sobol-stratified 6-piece windows [N, Q, 6] from bag bitmask g0 [N], returning (pcs [N, Q, 6], bag1 [N, Q])."""
    N = len(g0)
    assert Q <= E_.SOBOL.shape[0]
    u = E1.draw_sobol(N, Q, 6, seed)
    tails = np.repeat(g0.astype(np.int64)[:, None], Q, axis=1)
    pcs = np.empty((N, Q, 6), np.int64)
    bag1 = None
    for t in range(6):
        p_t, tails = G.draw(tails, u[..., t])
        pcs[:, :, t] = p_t
        if t == 0:
            bag1 = tails.copy()
    return pcs, bag1


def label_masked_leaf_w_states(TR, l_rows, l_hold, l_g6, Q=4, L=8, depth=2, seed=0):
    """Expectation of B-tree(aim=1..5) over Q Sobol-stratified 6-piece queues drawn from g6 -> target for W(l_rows, l_hold, g6, [7]*5)."""
    N = len(l_rows)
    if N == 0:
        return np.zeros((0, NL), np.float32)
    pcs, bag1 = draw_sobol_6piece_queues(l_g6, Q, seed)
    r_rep = np.repeat(l_rows, Q, axis=0)
    h_rep = np.repeat(l_hold, Q, axis=0)
    vals = btree_5aim_6piece(TR, r_rep, h_rep, bag1.reshape(-1), pcs.reshape(-1, 6), L=L, depth=depth, seed=seed)
    mean_v = vals.astype(np.float64).reshape(N, Q, NL).mean(1)
    return np.minimum.accumulate(np.clip(mean_v, 0.0, 1.0), axis=1).astype(np.float32)


@torch.no_grad()
def harvest_tall_candidates_and_leaves(TR, root_rows, root_hold, root_bag, root_win, forbidden_keys, max_vis, max_leaf, seed=101):
    """From allowed undecided tall 6-piece training roots, harvests:
      1. Visible-queue post-move W-states (cr, ch, bag1, q5 = win[:, 1:]) from K=3 diverse root candidates,
      2. Masked 5-ply search leaves (l_rows, l_hold, g6): 50% from top-32 chosen leaves, 50% from (top-128 \\ top-32) proxy-missed leaves."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(root_rows))
    vis_list, leaf32_list, leaf_miss_list = [], [], []
    seen_vis, seen_leaf = set(), set()

    half = max_leaf // 2
    for s in range(0, len(order), 64):
        need_vis = len(vis_list) < max_vis
        need_leaf = len(leaf32_list) < half or len(leaf_miss_list) < (max_leaf - half)
        if not need_vis and not need_leaf:
            break
        ix = order[s:s + 64]
        r_b = root_rows[ix].astype(np.int16)
        h_b = root_hold[ix].astype(np.int64)
        g_b = root_bag[ix].astype(np.int64)
        w_b = root_win[ix].astype(np.int64)
        aim_pick = rng.choice([2, 3, 4, 5], size=len(ix), p=[0.15, 0.25, 0.30, 0.30]).astype(np.int64)

        # 1. Diverse root candidates -> visible-queue W-states (cr, ch, g_b, w_b[:, 1:])
        if need_vis:
            cand = TR.diverse_candidates(r_b, h_b, g_b, w_b, aim_pick, K=3, close=0.20, rescue=True, top=128)
            cr, ch, valid = cand["cr"], cand["ch"], cand["valid"]
            ii, kk = np.nonzero(valid)
            if len(ii):
                ok_m = allowed_board_mask(cr[ii, kk], forbidden_keys, min_col=6)
                for idx_m in np.nonzero(ok_m)[0]:
                    i0, k0 = int(ii[idx_m]), int(kk[idx_m])
                    key = (cr[i0, k0].tobytes(), int(ch[i0, k0]), int(g_b[i0]), w_b[i0, 1:].astype(np.uint8).tobytes())
                    if key not in seen_vis:
                        seen_vis.add(key)
                        vis_list.append((cr[i0, k0].copy(), int(ch[i0, k0]), int(g_b[i0]), w_b[i0, 1:].astype(np.uint8).copy()))
                        if len(vis_list) >= max_vis:
                            break

        if not need_leaf:
            continue

        # 2. 5-ply masked leaves from 64:5 (top=32 vs top=128) -> (l_rows, l_hold, g6)
        af6 = np.concatenate([g_b[:, None], P1.bags(g_b, w_b[:, 1:])], axis=1)
        g6 = af6[:, 5]
        r_t = torch.from_numpy(r_b).to(dev)
        h_t = torch.from_numpy(h_b).to(dev)
        nd_t = torch.from_numpy(aim_pick).to(dev)
        sq_t = torch.from_numpy(w_b).to(dev)
        af_t = torch.from_numpy(af6).to(dev)
        lv32, lv128 = {}, {}
        C.pick_beam(TR.E.net, r_t, h_t, nd_t, sq_t, af_t, 5, 64, inner=TR.E.prox, top=32, leaves=lv32)
        C.pick_beam(TR.E.net, r_t, h_t, nd_t, sq_t, af_t, 5, 64, inner=TR.E.prox, top=128, leaves=lv128)
        if not lv128 or len(lv128.get("root", ())) == 0:
            continue

        set32 = set()
        if lv32 and len(lv32.get("root", ())):
            rt32 = lv32["root"].cpu().numpy()
            rw32 = lv32["rows"].cpu().numpy().astype(np.int16)
            hd32 = lv32["hold"].cpu().numpy().astype(np.int64)
            ok32 = allowed_board_mask(rw32, forbidden_keys, min_col=6)
            first_seen_r = set()
            for j in range(len(rt32)):
                r_id = int(rt32[j])
                b_key = (r_id, rw32[j].tobytes(), int(hd32[j]))
                set32.add(b_key)
                if ok32[j] and r_id not in first_seen_r:
                    first_seen_r.add(r_id)
                    g_key = (rw32[j].tobytes(), int(hd32[j]), int(g6[r_id]))
                    if g_key not in seen_leaf:
                        seen_leaf.add(g_key)
                        leaf32_list.append((rw32[j].copy(), int(hd32[j]), int(g6[r_id]), 0))

        rt128 = lv128["root"].cpu().numpy()
        rw128 = lv128["rows"].cpu().numpy().astype(np.int16)
        hd128 = lv128["hold"].cpu().numpy().astype(np.int64)
        ok128 = allowed_board_mask(rw128, forbidden_keys, min_col=6)
        first_miss_r = set()
        for j in range(len(rt128)):
            r_id = int(rt128[j])
            if not ok128[j] or r_id in first_miss_r:
                continue
            if (r_id, rw128[j].tobytes(), int(hd128[j])) not in set32:
                first_miss_r.add(r_id)
                g_key = (rw128[j].tobytes(), int(hd128[j]), int(g6[r_id]))
                if g_key not in seen_leaf:
                    seen_leaf.add(g_key)
                    leaf_miss_list.append((rw128[j].copy(), int(hd128[j]), int(g6[r_id]), 1))

    half = max_leaf // 2
    take32 = leaf32_list[:half]
    take_miss = leaf_miss_list[:max_leaf - len(take32)]
    if len(take32) + len(take_miss) < max_leaf:
        extra = leaf32_list[len(take32):len(take32) + (max_leaf - len(take32) - len(take_miss))]
        take32 = take32 + extra
    leaves = take32 + take_miss
    rng.shuffle(leaves)
    vis = vis_list[:max_vis]

    vis_d = dict(
        rows=np.array([x[0] for x in vis], np.int16) if vis else np.zeros((0, 20), np.int16),
        hold=np.array([x[1] for x in vis], np.uint8) if vis else np.zeros((0,), np.uint8),
        g0=np.array([x[2] for x in vis], np.uint8) if vis else np.zeros((0,), np.uint8),
        q5=np.array([x[3] for x in vis], np.uint8) if vis else np.zeros((0, 5), np.uint8),
    )
    leaf_d = dict(
        rows=np.array([x[0] for x in leaves], np.int16) if leaves else np.zeros((0, 20), np.int16),
        hold=np.array([x[1] for x in leaves], np.uint8) if leaves else np.zeros((0,), np.uint8),
        g0=np.array([x[2] for x in leaves], np.uint8) if leaves else np.zeros((0,), np.uint8),
        proxy_missed=np.array([x[3] for x in leaves], np.uint8) if leaves else np.zeros((0,), np.uint8),
    )
    return vis_d, leaf_d


def build_dev_proxy_eval(TR, ckpt_dev, L=8, depth=2, seed=7001):
    """Labels the 256 held-out `ckpt_dev` states with 5-aim B-tree values AND top=128 candidate first-move B-tree values (for P_5)
    so checkpoint selection and proxy top=32 regret evaluation touch zero v3/v4 states."""
    r, h, g, w = ckpt_dev["rows"], ckpt_dev["hold"], ckpt_dev["bag"], ckpt_dev["win"]
    y_dev = btree_5aim_6piece(TR, r, h, g, w, L=L, depth=depth, seed=seed)

    # Top-128 candidate first moves on P_5 and their B-tree m=1..depth values for proxy top=32 regret check
    N = len(r)
    need5 = np.full(N, 5, np.int64)
    cand = TR.diverse_candidates(r, h, g, w, need5, K=3, close=0.20, rescue=True, top=128)
    cr, ch, cs, valid = cand["cr"], cand["ch"], cand["cs"], cand["valid"]
    K0 = cr.shape[1]
    q5 = w[:, 1:].astype(np.uint8)
    cand_bt = np.full((N, K0), -1.0, np.float32)
    for k in range(K0):
        use = np.nonzero(valid[:, k])[0]
        if not len(use):
            continue
        spin_u = cs[use, k].astype(bool)
        for sp_flag, aim_n in ((True, 4), (False, 5)):
            m = spin_u == sp_flag
            if m.any():
                sub_u = use[m]
                cand_bt[sub_u, k] = label_visible_w_1aim(
                    TR, cr[sub_u, k], ch[sub_u, k].astype(np.int64), g[sub_u], q5[sub_u].astype(np.int64),
                    aim_n=aim_n, L=L, depth=depth, seed=seed + 50 + k * 7 + aim_n,
                )
    return dict(
        rows=r.astype(np.int16), hold=h.astype(np.int64), bag=g.astype(np.int64), win=w.astype(np.int64),
        game=ckpt_dev["game"].astype(np.int64), y_btree=y_dev,
        cand_rows=cr.astype(np.int16), cand_hold=ch.astype(np.int64), cand_spin=cs.astype(bool),
        cand_valid=valid.astype(bool), cand_btree_P5=cand_bt,
    )


# ------------------------------------------------ stage 1: label generation ------------------------------------------------
def run_label(t_start, max_hours, stop_path):
    dev_f = os.path.join(OUT_DIR, "dev-ckpt-256.npz")
    harv_f = os.path.join(OUT_DIR, "harvested-states.npz")
    vis_merged = os.path.join(OUT_DIR, "labels-vis.npz")
    leaf_merged = os.path.join(OUT_DIR, "labels-leaf.npz")
    if all(os.path.exists(p) for p in (dev_f, harv_f, vis_merged, leaf_merged)):
        return

    vis_want = E1.cli_opt("--vis-states", 1200)
    leaf_want = E1.cli_opt("--leaf-states", 1200)
    leaf_q = E1.cli_opt("--leaf-queues", 4)
    L_lines = E1.cli_opt("--lines", 8)
    depth = E1.cli_opt("--depth", 2)
    chunk_sz = E1.cli_opt("--chunk", 64)

    ds_v3, ds_v4 = E1B.load_clean_dataset("v3"), E1B.load_clean_dataset("v4")
    ckpt_dev, undec_tr, held = EX.starts()
    v3_v4_forb = board_bytes_with_mirrors(ds_v3["rows"]) | board_bytes_with_mirrors(ds_v4["rows"])
    ok_dev = np.array([x.tobytes() not in v3_v4_forb for x in ckpt_dev["rows"].astype(np.int16)], bool)
    if not ok_dev.all():
        ckpt_dev = {k: v[ok_dev] for k, v in ckpt_dev.items()}
    assert len(ckpt_dev["rows"]) > 0, "no ckpt_dev states left after v3/v4 exclusion"
    rand_tr = EX.random_starts(held)
    forbidden = v3_v4_forb | board_bytes_with_mirrors(ckpt_dev["rows"])

    ok_u = allowed_board_mask(undec_tr["rows"], forbidden, min_col=6)
    tall_idx = np.nonzero(rand_tr["tall"])[0]
    rng = np.random.default_rng(20261225)
    tall_sub = tall_idx[rng.permutation(len(tall_idx))[:min(len(tall_idx), 12000)]]
    ok_r = allowed_board_mask(rand_tr["rows"][tall_sub], forbidden, min_col=6)
    pool_rows = np.concatenate([undec_tr["rows"][ok_u], rand_tr["rows"][tall_sub][ok_r]], axis=0)
    pool_hold = np.concatenate([undec_tr["hold"][ok_u], rand_tr["hold"][tall_sub][ok_r]], axis=0)
    pool_bag = np.concatenate([undec_tr["bag"][ok_u], rand_tr["bag"][tall_sub][ok_r]], axis=0)
    pool_win = np.concatenate([undec_tr["win"][ok_u], rand_tr["win"][tall_sub][ok_r]], axis=0)
    assert len(pool_rows) > 0, "no allowed tall training states after hygiene filters"

    TR = E1.TreeRunner(stop_path=stop_path)
    try:
        if not os.path.exists(dev_f):
            check_guard(stop_path, t_start, max_hours)
            t0 = time.time()
            dev_d = build_dev_proxy_eval(TR, ckpt_dev, L=L_lines, depth=depth, seed=7001)
            m6_fast.check()
            E1.atomic_savez(dev_f, **dev_d)
            print(json.dumps({"stage": "dev_labels", "states": int(len(dev_d["rows"])), "seconds": round(time.time() - t0, 1)}), flush=True)

        if not os.path.exists(harv_f):
            check_guard(stop_path, t_start, max_hours)
            t0 = time.time()
            vis_d, leaf_d = harvest_tall_candidates_and_leaves(
                TR, pool_rows, pool_hold, pool_bag, pool_win, forbidden, vis_want, leaf_want, seed=20261225,
            )
            assert len(vis_d["rows"]) > 0 and len(leaf_d["rows"]) > 0, "harvested empty vis or leaf set"
            m6_fast.check()
            E1.atomic_savez(
                harv_f,
                vis_rows=vis_d["rows"], vis_hold=vis_d["hold"], vis_g0=vis_d["g0"], vis_q5=vis_d["q5"],
                leaf_rows=leaf_d["rows"], leaf_hold=leaf_d["hold"], leaf_g0=leaf_d["g0"], leaf_proxy_missed=leaf_d["proxy_missed"],
            )
            print(json.dumps({
                "stage": "harvest", "vis_states": int(len(vis_d["rows"])), "leaf_states": int(len(leaf_d["rows"])),
                "proxy_missed_share": round(float(leaf_d["proxy_missed"].mean()) if len(leaf_d["rows"]) else 0.0, 3),
                "seconds": round(time.time() - t0, 1),
            }), flush=True)

        H = np.load(harv_f)
        # Chunked visible-queue & leaf B-tree(aim=1..5) labels (budget guard reserves >= 20 min for train + score)
        label_budget_h = max(0.25, max_hours - 0.35)
        vis_budget_h = max(0.20, 0.55 * label_budget_h)
        if not os.path.exists(vis_merged):
            vr, vh, vg, vq = H["vis_rows"], H["vis_hold"].astype(np.int64), H["vis_g0"].astype(np.int64), H["vis_q5"].astype(np.int64)
            parts = []
            for s in range(0, len(vr), chunk_sz):
                e = min(s + chunk_sz, len(vr))
                pf = os.path.join(OUT_DIR, f"vis-part-{s:05d}.npz")
                if not os.path.exists(pf):
                    try:
                        check_guard(stop_path, t_start, vis_budget_h if len(parts) >= 4 else label_budget_h)
                    except TimeBudgetExceeded:
                        if len(parts) >= 4:
                            break
                        raise
                    t0, s0 = time.time(), TR.E.searches
                    y = label_visible_w_states(TR, vr[s:e], vh[s:e], vg[s:e], vq[s:e], L=L_lines, depth=depth, seed=810_000 + s)
                    m6_fast.check()
                    E1.atomic_savez(pf, start=s, end=e, rows=vr[s:e], hold=H["vis_hold"][s:e], g0=H["vis_g0"][s:e], q5=H["vis_q5"][s:e], y=y)
                    print(json.dumps({"stage": "label_vis", "chunk": [s, e], "of": int(len(vr)), "seconds": round(time.time() - t0, 1), "searches": int(TR.E.searches - s0)}), flush=True)
                parts.append(np.load(pf))
            assert len(parts) > 0, "no visible-queue label chunks produced"
            E1.atomic_savez(
                vis_merged,
                rows=np.concatenate([p["rows"] for p in parts]),
                hold=np.concatenate([p["hold"] for p in parts]),
                g0=np.concatenate([p["g0"] for p in parts]),
                q5=np.concatenate([p["q5"] for p in parts]),
                y=np.concatenate([p["y"] for p in parts]),
            )

        if not os.path.exists(leaf_merged):
            lr, lh, lg, lm = H["leaf_rows"], H["leaf_hold"].astype(np.int64), H["leaf_g0"].astype(np.int64), H["leaf_proxy_missed"]
            parts = []
            for s in range(0, len(lr), chunk_sz):
                e = min(s + chunk_sz, len(lr))
                pf = os.path.join(OUT_DIR, f"leaf-part-{s:05d}.npz")
                if not os.path.exists(pf):
                    try:
                        check_guard(stop_path, t_start, label_budget_h)
                    except TimeBudgetExceeded:
                        if len(parts) >= 4:
                            break
                        raise
                    t0, s0 = time.time(), TR.E.searches
                    y = label_masked_leaf_w_states(TR, lr[s:e], lh[s:e], lg[s:e], Q=leaf_q, L=L_lines, depth=depth, seed=910_000 + s)
                    m6_fast.check()
                    E1.atomic_savez(pf, start=s, end=e, rows=lr[s:e], hold=H["leaf_hold"][s:e], g0=H["leaf_g0"][s:e], proxy_missed=lm[s:e], y=y)
                    print(json.dumps({"stage": "label_leaf", "chunk": [s, e], "of": int(len(lr)), "seconds": round(time.time() - t0, 1), "searches": int(TR.E.searches - s0)}), flush=True)
                parts.append(np.load(pf))
            assert len(parts) > 0, "no leaf label chunks produced"
            E1.atomic_savez(
                leaf_merged,
                rows=np.concatenate([p["rows"] for p in parts]),
                hold=np.concatenate([p["hold"] for p in parts]),
                g0=np.concatenate([p["g0"] for p in parts]),
                proxy_missed=np.concatenate([p["proxy_missed"] for p in parts]),
                y=np.concatenate([p["y"] for p in parts]),
            )
    finally:
        del TR
        torch.cuda.empty_cache()


# ------------------------------------------------ stage 2: multi-aim supervised trainer (no TD) ------------------------------------------------
class MultiAimDistiller:
    """Distills 5-aim B-tree targets (aim = 1..5) + certified P_1..P_3 W-bounds into both `net` (row 1024x4) and `prox` (mlp 512x3)."""

    def __init__(self, ck, lr_net=1e-4, lr_prox=3e-4, ema_decay=0.985, anchor=0.15):
        def make(cfg, sd):
            m = C.Net(**cfg).to(dev)
            if sd["inb.weight"].shape[1] == m.inb.in_features - 1:
                w = sd["inb.weight"]
                sd = {**sd, "inb.weight": torch.cat([w[:, :C.NBF - 1], torch.zeros_like(w[:, :1]), w[:, C.NBF - 1:]], 1)}
            m.load_state_dict(sd)
            return m.eval().requires_grad_(False)

        self.cfg, self.pcfg = ck["cfg"], ck["pcfg"]
        self.anchor = anchor
        self.ema_decay = ema_decay
        self.lr_net, self.lr_prox = lr_net, lr_prox
        self.start = [make(ck["cfg"], ck["ema"]), make(ck["pcfg"], ck["proxy"])]
        self.nets = [copy.deepcopy(x).train().requires_grad_(True) for x in self.start]
        self.emas = [copy.deepcopy(x).eval().requires_grad_(False) for x in self.start]
        self.opt = torch.optim.AdamW([
            {"params": list(self.nets[0].parameters()), "lr": lr_net},
            {"params": list(self.nets[1].parameters()), "lr": lr_prox},
        ], weight_decay=1e-5)
        self.updates = 0

    def _bce_all_layers(self, net, b, h, g, q, y5, mf_full):
        mf = (mf_full if net.look else mf_full[:, :C.NTF]) if net.tfeat else None
        z = net(b, h, g, q, mf=mf)
        if z.shape[1] > NL:
            with torch.no_grad():
                mf_s = (mf_full if self.start[0].look else mf_full[:, :C.NTF]) if self.start[0].tfeat else None
                t_extra = torch.sigmoid(self.start[0](b, h, g, q, mf=mf_s))[:, NL:]
            target = torch.cat([y5, t_extra], dim=1)
        else:
            target = y5
        return F.binary_cross_entropy_with_logits(z, target, reduction="none")[:, :NL].sum(1).mean()

    def _bound_loss(self, net, pb, ph, pg, pq, plo, phi, mf_full):
        mf = (mf_full if net.look else mf_full[:, :C.NTF]) if net.tfeat else None
        z = net(pb, ph, pg, pq, mf=mf)
        with torch.no_grad():
            mf_s = (mf_full if self.start[0].look else mf_full[:, :C.NTF]) if self.start[0].tfeat else None
            t_base = torch.sigmoid(self.start[0](pb, ph, pg, pq, mf=mf_s))
            p_now = torch.sigmoid(z[:, :3]).float()
            viol = (p_now < plo - 0.003) | (p_now > phi + 0.003)
            clamped = torch.minimum(torch.maximum(p_now, plo), phi)
            target = t_base.clone()
            target[:, :3] = torch.where(viol, clamped, t_base[:, :3])
            w = torch.full_like(target, self.anchor)
            w[:, :3] = torch.where(viol, torch.ones_like(p_now), torch.full_like(p_now, self.anchor))
        return (w * F.binary_cross_entropy_with_logits(z, target, reduction="none")).sum(1).mean()

    def step(self, vis_batch, leaf_batch, bnd_batch, total_updates):
        self.opt.zero_grad(set_to_none=True)
        vb, vh, vg, vq, vy = vis_batch
        lb, lh, lg, ly = leaf_batch
        pb, ph, pg, pq, plo, phi = bnd_batch

        # Partially mask 25% of visible-queue states (1..4 visible pieces) so intermediate beam plies k=1..4 are calibrated too
        nv, nl = len(vb), len(lb)
        seen = torch.where(torch.rand(nv, device=dev) < 0.25, torch.randint(1, 5, (nv,), device=dev), 5)
        vq_m = torch.where(torch.arange(5, device=dev)[None, :] < seen[:, None], vq, 7)
        lq_m = torch.full((nl, 5), 7, dtype=torch.long, device=dev)

        b_all = torch.cat([vb, lb], dim=0)
        h_all = torch.cat([vh, lh], dim=0)
        g_all = torch.cat([vg, lg], dim=0)
        q_all = torch.cat([vq_m, lq_m], dim=0)
        y_all = torch.cat([vy, ly], dim=0)

        b_all, h_all, g_all, q_all = EX.flip(torch.rand(len(b_all), device=dev) < 0.5, b_all, h_all, g_all, q_all)
        pb_f, ph_f, pg_f, pq_f = EX.flip(torch.rand(len(pb), device=dev) < 0.5, pb, ph, pg, pq)

        need_look = int(bool(self.nets[0].look or self.nets[1].look or self.start[0].look))
        mf_all = C.move_feats(b_all, h_all, q_all, need_look)
        mf_bnd = C.move_feats(pb_f, ph_f, pq_f, need_look)

        losses = []
        total_loss = torch.zeros((), device=dev)
        w_bnd = len(pb_f) / max(len(b_all), 1)
        for net in self.nets:
            l_val = self._bce_all_layers(net, b_all, h_all, g_all, q_all, y_all, mf_all)
            l_bnd = self._bound_loss(net, pb_f, ph_f, pg_f, pq_f, plo, phi, mf_bnd)
            total_loss = total_loss + l_val + w_bnd * l_bnd
            losses.append((float(l_val.detach()), float(l_bnd.detach())))

        total_loss.backward()
        for m in self.nets:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)

        warm = min(1.0, (self.updates + 1) / 40.0)
        cos = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(self.updates / max(total_updates, 1), 1.0)))
        self.opt.param_groups[0]["lr"] = self.lr_net * warm * cos
        self.opt.param_groups[1]["lr"] = self.lr_prox * warm * cos
        self.opt.step()
        self.updates += 1

        d = min(self.ema_decay, (self.updates + 1) / (self.updates + 20.0))
        with torch.no_grad():
            for e, m in zip(self.emas, self.nets):
                torch._foreach_lerp_(list(e.parameters()), list(m.parameters()), 1.0 - d)
        return losses

    def state_for_engine(self):
        return {
            "cfg": self.cfg,
            "pcfg": self.pcfg,
            "ema": self.emas[0].state_dict(),
            "proxy": self.emas[1].state_dict(),
            "updates": self.updates,
        }


def engine_arrays_safe(eng, rows, hold, bag, sq, aims_np, stop_path=None, t_start=None, max_hours=None):
    """Calls E_.Engine.arrays respecting `(node, aim) <= eng.G` and bisecting on E_.Full."""
    N = len(rows)
    if N == 0:
        return (
            np.zeros((0, NL), np.float64),
            np.zeros((0, NL, 20), np.int16),
            np.zeros((0, NL), np.int64),
            np.zeros((0, NL), bool),
            np.zeros((0, NL), bool),
            np.zeros((0, NL), np.float64),
            np.zeros((0, NL), np.float64),
        )
    max_aims = max(1, max(bin(int(a)).count("1") for a in aims_np))
    step = max(1, eng.G // max_aims)

    def _call(r, h, g, w, am):
        check_guard(stop_path, t_start, max_hours)
        try:
            return eng.arrays(r, h, g, w, am)
        except E_.Cancelled as exc:
            torch.cuda.synchronize()
            raise E1.Stopped("STOP file detected inside Engine") from exc
        except E_.Full:
            if len(r) <= 1:
                raise
            mid = len(r) // 2
            x = _call(r[:mid], h[:mid], g[:mid], w[:mid], am[:mid])
            y = _call(r[mid:], h[mid:], g[mid:], w[mid:], am[mid:])
            return tuple(np.concatenate([a, b], 0) for a, b in zip(x, y))

    chunks = [_call(rows[s:s + step], hold[s:s + step], bag[s:s + step], sq[s:s + step], aims_np[s:s + step]) for s in range(0, N, step)]
    return chunks[0] if len(chunks) == 1 else tuple(np.concatenate([c[i] for c in chunks], 0) for i in range(len(chunks[0])))


def eval_ckpt_on_dev(ckpt_path, dev_d, stop_path=None, t_start=None, max_hours=None, eval_unmatched=False):
    """Scores a checkpoint on the 256 held-out training-split `ckpt_dev` states:
      1) mean P_2..P_5 64:5 (top=32) MSE vs 5-aim B-tree targets (checkpoint selection metric),
      2) proxy top=32 B-tree first-move regret vs top=128 candidate list."""
    eng = E_.Engine(ckpt_path, E_.SHOWN, groups=320)
    if stop_path:
        eng.stop = lambda: os.path.exists(stop_path)
    r, h, g, w = dev_d["rows"], dev_d["hold"].astype(np.uint8), dev_d["bag"].astype(np.int64), dev_d["win"].astype(np.uint8)
    try:
        res = engine_arrays_safe(eng, r, h, g, w, np.full(len(r), 31, np.uint8), stop_path=stop_path, t_start=t_start, max_hours=max_hours)
    finally:
        del eng
        torch.cuda.empty_cache()
    p32 = res[0]
    mr32 = res[1][:, 4]  # P_5 chosen first move under top=32
    mh32 = res[2][:, 4]
    ms32 = res[3][:, 4]
    ok32 = res[4][:, 4]

    mse_p25 = float(((p32[:, 1:] - dev_d["y_btree"][:, 1:]) ** 2).mean())

    # Proxy top=32 regret on P_5 against best B-tree value among diverse top=128 candidates
    c_val = dev_d["cand_valid"]
    c_bt = np.where(c_val, dev_d["cand_btree_P5"], -1.0)
    has_alt = (c_val.sum(1) > 1) & (c_bt.max(1) >= 0.0) & (ok32 | eval_unmatched)
    regrets = []
    unmatched = []
    for i in np.nonzero(has_alt)[0]:
        best_bt = float(c_bt[i].max())
        if not ok32[i]:
            regrets.append(best_bt)
            continue
        matched = -1.0
        for k in range(c_val.shape[1]):
            if c_val[i, k] and mh32[i] == dev_d["cand_hold"][i, k] and ms32[i] == dev_d["cand_spin"][i, k] and (mr32[i] == dev_d["cand_rows"][i, k]).all():
                matched = float(c_bt[i, k])
                break
        if matched >= 0.0:
            regrets.append(max(0.0, best_bt - matched))
        elif eval_unmatched:
            unmatched.append((int(i), best_bt))
    if unmatched:
        TR = E1.TreeRunner(stop_path=stop_path)
        try:
            ui = np.array([x[0] for x in unmatched], np.int64)
            q5 = dev_d["win"][ui, 1:].astype(np.int64)
            u_spin = ms32[ui].astype(bool)
            u_vals = np.empty(len(ui), np.float64)
            for sp_flag, aim_n in ((True, 4), (False, 5)):
                m = u_spin == sp_flag
                if m.any():
                    u_vals[m] = label_visible_w_1aim(
                        TR, mr32[ui[m]], mh32[ui[m]].astype(np.int64), g[ui[m]], q5[m],
                        aim_n=aim_n, L=8, depth=2, seed=7099 + aim_n,
                    )
            for idx_u, (_, best_bt) in enumerate(unmatched):
                regrets.append(max(0.0, best_bt - float(u_vals[idx_u])))
        finally:
            del TR
            torch.cuda.empty_cache()
    mean_regret = float(np.mean(regrets)) if regrets else 0.0
    return mse_p25, mean_regret, int(len(regrets))


def run_train(t_start, max_hours, stop_path):
    best_f = os.path.join(OUT_DIR, "best.pt")
    meta_f = os.path.join(OUT_DIR, "train-log.json")
    assert os.path.abspath(best_f) != os.path.abspath(EX.RUN15), "refusing to overwrite untouched run15 checkpoint"
    if os.path.exists(best_f) and os.path.exists(meta_f):
        return

    vis_z = np.load(os.path.join(OUT_DIR, "labels-vis.npz"))
    leaf_z = np.load(os.path.join(OUT_DIR, "labels-leaf.npz"))
    dev_d = dict(np.load(os.path.join(OUT_DIR, "dev-ckpt-256.npz")))
    _, _, held = EX.starts()
    _, B = EX.bounds(held)
    ds_v3, ds_v4 = E1B.load_clean_dataset("v3"), E1B.load_clean_dataset("v4")
    forb = board_bytes_with_mirrors(ds_v3["rows"]) | board_bytes_with_mirrors(ds_v4["rows"]) | board_bytes_with_mirrors(dev_d["rows"])
    ok_b = np.array([x.tobytes() not in forb for x in B["rows"].astype(np.int16)], bool)

    V_dev = [
        torch.from_numpy(vis_z["rows"].astype(np.int16)).to(dev),
        torch.from_numpy(vis_z["hold"].astype(np.int64)).to(dev),
        torch.from_numpy(vis_z["g0"].astype(np.int64)).to(dev),
        torch.from_numpy(vis_z["q5"].astype(np.int64)).to(dev),
        torch.from_numpy(vis_z["y"].astype(np.float32)).to(dev),
    ]
    L_dev = [
        torch.from_numpy(leaf_z["rows"].astype(np.int16)).to(dev),
        torch.from_numpy(leaf_z["hold"].astype(np.int64)).to(dev),
        torch.from_numpy(leaf_z["g0"].astype(np.int64)).to(dev),
        torch.from_numpy(leaf_z["y"].astype(np.float32)).to(dev),
    ]
    P_dev = [
        torch.from_numpy(B["rows"][ok_b].astype(np.int16)).to(dev),
        torch.from_numpy(B["hold"][ok_b].astype(np.int64)).to(dev),
        torch.from_numpy(B["bag"][ok_b].astype(np.int64)).to(dev),
        torch.from_numpy(B["q5"][ok_b].astype(np.int64)).to(dev),
        torch.from_numpy(B["lo"][ok_b].astype(np.float32)).to(dev),
        torch.from_numpy(B["hi"][ok_b].astype(np.float32)).to(dev),
    ]
    assert len(V_dev[0]) > 0 and len(L_dev[0]) > 0 and len(P_dev[0]) > 0, "empty training tensor set"

    batch_sz = E1.cli_opt("--batch", 2048)
    reuse = E1.cli_opt("--reuse", 3.0)
    n_sup = len(V_dev[0]) + len(L_dev[0])
    default_upd = max(120, min(1600, int(round(reuse * n_sup / max(0.8 * batch_sz, 1)))))
    total_updates = E1.cli_opt("--updates", default_upd)
    eval_every = max(40, total_updates // 6)
    lr_net = E1.cli_opt("--lr", 1e-4)
    lr_prox = E1.cli_opt("--lr-proxy", 3e-4)

    torch.manual_seed(20261225)
    np.random.seed(20261225)
    base_mse, base_regret, n_reg = eval_ckpt_on_dev(EX.RUN15, dev_d, stop_path=stop_path, t_start=t_start, max_hours=max_hours)
    dist = MultiAimDistiller(torch.load(EX.RUN15, map_location=dev), lr_net=lr_net, lr_prox=lr_prox)
    try:
        torch.save(dist.state_for_engine(), best_f + ".tmp")
        os.replace(best_f + ".tmp", best_f)
        best_mse, best_upd, worse_streak = base_mse, 0, 0
        checks = [{"update": 0, "dev_p25_mse": round(base_mse, 6), "dev_proxy_regret": round(base_regret, 5), "regret_states": n_reg}]

        n_v = max(1, int(0.4 * batch_sz))
        n_l = max(1, int(0.4 * batch_sz))
        n_p = max(1, batch_sz - n_v - n_l)
        gen = torch.Generator(device=dev).manual_seed(20261225)

        for u in range(1, total_updates + 1):
            check_guard(stop_path, t_start, max_hours - 0.10)
            iv = torch.randint(len(V_dev[0]), (n_v,), device=dev, generator=gen)
            il = torch.randint(len(L_dev[0]), (n_l,), device=dev, generator=gen)
            ip = torch.randint(len(P_dev[0]), (n_p,), device=dev, generator=gen)
            ls = dist.step([x[iv] for x in V_dev], [x[il] for x in L_dev], [x[ip] for x in P_dev], total_updates)

            if u % eval_every == 0 or u == total_updates:
                m6_fast.check()
                tmp_ck = os.path.join(OUT_DIR, f"ckpt-{u:04d}.pt")
                torch.save(dist.state_for_engine(), tmp_ck + ".tmp")
                os.replace(tmp_ck + ".tmp", tmp_ck)
                c_mse, c_reg, _ = eval_ckpt_on_dev(tmp_ck, dev_d, stop_path=stop_path, t_start=t_start, max_hours=max_hours)
                checks.append({
                    "update": u, "dev_p25_mse": round(c_mse, 6), "dev_proxy_regret": round(c_reg, 5),
                    "net_loss": [round(x, 4) for x in ls[0]], "proxy_loss": [round(x, 4) for x in ls[1]],
                })
                print(json.dumps(checks[-1]), flush=True)
                if c_mse < best_mse:
                    best_mse, best_upd = c_mse, u
                    os.replace(tmp_ck, best_f)
                else:
                    os.remove(tmp_ck)
                worse_streak = worse_streak + 1 if len(checks) >= 2 and c_mse > checks[-2]["dev_p25_mse"] else 0
                if worse_streak >= 2:
                    break
    finally:
        del dist
        torch.cuda.empty_cache()

    E1.atomic_json(meta_f, {
        "vis_states": int(len(V_dev[0])), "leaf_states": int(len(L_dev[0])), "bound_states": int(len(P_dev[0])),
        "total_updates_planned": int(total_updates), "best_update": int(best_upd),
        "base_dev_p25_mse": round(base_mse, 6), "best_dev_p25_mse": round(best_mse, 6),
        "base_dev_proxy_regret": round(base_regret, 5), "checks": checks,
    })


# ------------------------------------------------ stage 3: out-of-sample v4 + audit gate ------------------------------------------------
def load_or_play_eval_games(ds, want_games=48, stop_path=None, t_start=None, max_hours=None):
    """Reuses exp1b's v3/v4 paired B(aim=n) games (0 GPU cost!) when present, else falls back to exp1 or compact CRN play."""
    name = ds["name"]
    f1b = os.path.join(EXP1B_DIR, f"{name}-games.npz")
    if os.path.exists(f1b):
        z = dict(np.load(f1b))
        if np.array_equal(z["ix"], ds["undec_tall"]):
            return z
    old_e1 = E1B.EXP1_DIR
    E1B.EXP1_DIR = EXP1_DIR
    try:
        e1 = E1B.load_exp1_games_if_complete(ds)
    finally:
        E1B.EXP1_DIR = old_e1
    if e1 is not None:
        return dict(ix=e1["ix"], reach_B5=e1["reach_B5"], won_B_aim=e1["won_B_aim"])

    fb = os.path.join(OUT_DIR, f"{name}-fallback-games.npz")
    if os.path.exists(fb):
        return dict(np.load(fb))
    check_guard(stop_path, t_start, max_hours)
    TR = E1.TreeRunner(stop_path=stop_path)
    try:
        ix = ds["undec_tall"]
        seq = E1.make_crn_sequences(ds["bag"][ix], ds["win"][ix], want_games, 970_000 + (0 if name == "v3" else 1))
        ep = np.repeat(np.arange(len(ix)), want_games)
        reach_B5 = E1.play_crn_arm(TR, ds["rows"][ix][ep], ds["hold"][ix][ep], ds["bag"][ix][ep], 5, seq, E1.B_CFG, 71).reshape(len(ix), want_games)
        won_B_aim = np.full((3, len(ix), want_games), -1, np.int8)
        for ai, aim_n in enumerate((2, 3, 4)):
            check_guard(stop_path, t_start, max_hours)
            loc = np.nonzero(ds["undec_layer"][ix, aim_n - 1])[0]
            if len(loc):
                ep_l = np.repeat(loc, want_games)
                sq_l = seq.reshape(len(ix), want_games, -1)[loc].reshape(-1, seq.shape[1])
                rc = E1.play_crn_arm(TR, ds["rows"][ix][ep_l], ds["hold"][ix][ep_l], ds["bag"][ix][ep_l], aim_n, sq_l, E1.B_CFG, 80 + aim_n)
                won_B_aim[ai, loc] = (rc.reshape(len(loc), want_games) >= aim_n).astype(np.int8)
        E1.atomic_savez(fb, ix=ix, reach_B5=reach_B5, won_B_aim=won_B_aim)
    finally:
        del TR
        torch.cuda.empty_cache()
    return dict(np.load(fb))


def engine_m0_predictions(ckpt_path, ds, stop_path=None, t_start=None, max_hours=None):
    """Computes clean 64:5 (top=32) m=0 predictions [1600, 5] on open tall cells of `ds`, leaving certified/low cells at ds['v']."""
    eng = E_.Engine(ckpt_path, E_.SHOWN, groups=320)
    if stop_path:
        eng.stop = lambda: os.path.exists(stop_path)
    open_l = (ds["s"]["band"][:, None] >= 1) & (~ds["cert"]) & (ds["v"] > E1.LOW_U) & (ds["v"] < E1.HIGH_U)
    ix = np.nonzero(open_l[:, 1:].any(1))[0]
    raw = ds["v"].copy()
    try:
        if len(ix):
            p = engine_arrays_safe(
                eng, ds["rows"][ix], ds["hold"][ix].astype(np.uint8), ds["bag"][ix].astype(np.int64),
                ds["win"][ix].astype(np.uint8), np.full(len(ix), 31, np.uint8),
                stop_path=stop_path, t_start=t_start, max_hours=max_hours,
            )[0]
            for aim_n in (2, 3, 4, 5):
                u = open_l[ix, aim_n - 1]
                raw[ix[u], aim_n - 1] = p[u, aim_n - 1]
    finally:
        del eng
        torch.cuda.empty_cache()
    return raw


def fit_v3_m0_shifts(ds_v3, games_v3, raw_v3):
    """Fits 1-parameter tapered logit shift per layer (P_2..P_5) strictly on v3 undecided tall states via 5-fold game CV."""
    ix = ds_v3["undec_tall"]
    shifts = {}
    for aim_n in (2, 3, 4, 5):
        loc = np.nonzero(ds_v3["undec_layer"][ix, aim_n - 1])[0]
        sel_ix = ix[loc]
        w, gm = ds_v3["s"]["w"][sel_ix], ds_v3["s"]["game"][sel_ix]
        lo_d, hi_d = ds_v3["lo_disp"][sel_ix, aim_n - 1], ds_v3["hi_disp"][sel_ix, aim_n - 1]
        b_mat = (games_v3["reach_B5"][loc] >= aim_n).astype(np.float64) if aim_n == 5 else games_v3["won_B_aim"][aim_n - 2, loc].astype(np.float64)
        assert b_mat.shape[1] > 1 and np.isin(b_mat, (0.0, 1.0)).all()
        ym = b_mat.mean(1)
        p0 = raw_v3[sel_ix, aim_n - 1]
        cv_sh = np.clip(E1B.cv_1param_shift(p0, ym, gm, w), lo_d, hi_d)
        cv_no = np.clip(p0, lo_d, hi_d)
        d_mse, se_mse, _ = E1.weighted_boot(((cv_sh - ym) ** 2) - ((cv_no - ym) ** 2), w, gm)
        shifts[aim_n] = round(float(E1B.fit_logit_shift(p0, ym, w)), 4) if (d_mse < -1.0 * max(se_mse, 1e-12)) else 0.0
    return shifts


def apply_shifts_and_monotone(ds, raw_p, shifts):
    """Applies v3-fitted shifts on open tall layers and downward monotonicity (never pulling earlier exact layers upward)."""
    out = ds["v"].copy()
    open_l = (ds["s"]["band"][:, None] >= 1) & (~ds["cert"]) & (ds["v"] > E1.LOW_U) & (ds["v"] < E1.HIGH_U)
    for aim_n in (2, 3, 4, 5):
        u = open_l[:, aim_n - 1]
        cal = E1B.apply_logit_shift(raw_p[u, aim_n - 1], shifts[aim_n])
        out[u, aim_n - 1] = np.clip(cal, ds["lo_disp"][u, aim_n - 1], ds["hi_disp"][u, aim_n - 1])
    out = np.minimum.accumulate(np.clip(out, 0.0, 1.0), axis=1)
    out = np.clip(out, ds["lo_disp"], ds["hi_disp"])
    assert (out <= ds["hi_disp"] + 1e-12).all() and (out >= ds["lo_disp"] - 1e-12).all()
    return out


def paired_dataset_score(ds, games, pred_base, pred_new):
    ix = ds["undec_tall"]
    sq_b_all, sq_n_all, w_all, g_all = [], [], [], []
    by_layer = {}
    for aim_n in (2, 3, 4, 5):
        loc = np.nonzero(ds["undec_layer"][ix, aim_n - 1])[0]
        sel_ix = ix[loc]
        w, gm = ds["s"]["w"][sel_ix], ds["s"]["game"][sel_ix]
        b_mat = (games["reach_B5"][loc] >= aim_n).astype(np.float64) if aim_n == 5 else games["won_B_aim"][aim_n - 2, loc].astype(np.float64)
        assert b_mat.shape[1] > 1 and np.isin(b_mat, (0.0, 1.0)).all()
        ym = b_mat.mean(1)
        nz = b_mat.var(1, ddof=1) / b_mat.shape[1]
        sq_b = (pred_base[sel_ix, aim_n - 1] - ym) ** 2 - nz
        sq_n = (pred_new[sel_ix, aim_n - 1] - ym) ** 2 - nz
        mb = E1.weighted_boot(sq_b, w, gm)[0]
        mn = E1.weighted_boot(sq_n, w, gm)[0]
        by_layer[f"P{aim_n}"] = {
            "states": int(len(sel_ix)),
            "rmse_run15": round(max(mb, 0.0) ** 0.5, 4),
            "rmse_exp5a": round(max(mn, 0.0) ** 0.5, 4),
            "S_mse_cut_over_run15": round(1.0 - mn / max(mb, 1e-9), 4),
        }
        sq_b_all.append(sq_b); sq_n_all.append(sq_n); w_all.append(w); g_all.append(gm)

    sq_b_cat, sq_n_cat = np.concatenate(sq_b_all), np.concatenate(sq_n_all)
    w_cat, g_cat = np.concatenate(w_all), np.concatenate(g_all)
    mb, _, bb = E1.weighted_boot(sq_b_cat, w_cat, g_cat)
    mn, _, bn = E1.weighted_boot(sq_n_cat, w_cat, g_cat)
    diff_m, diff_se, _ = E1.weighted_boot(sq_b_cat - sq_n_cat, w_cat, g_cat)
    s_cut = 1.0 - mn / max(mb, 1e-9)
    s_cut_se = float(np.std(1.0 - bn / np.maximum(bb, 1e-9)))

    d2_0 = np.floor(pred_base * 100.0 + 0.5) / 100.0
    d2_1 = np.floor(pred_new * 100.0 + 0.5) / 100.0
    new_viol = int((((d2_1 - 0.005) > ds["hi"] + 1e-6) & ~((d2_0 - 0.005) > ds["hi"] + 1e-6)).sum())
    return {
        "games_per_state": int(games["reach_B5"].shape[1]),
        "by_layer": by_layer,
        "pooled_P2_to_P5": {
            "rmse_run15": round(max(mb, 0.0) ** 0.5, 4),
            "rmse_exp5a": round(max(mn, 0.0) ** 0.5, 4),
            "S_mse_cut_over_run15_and_se": [round(s_cut, 4), round(s_cut_se, 4)],
            "paired_mse_drop_z": round(diff_m / max(diff_se, 1e-12), 2),
            "new_proof_upper_violations_1600_states": new_viol,
        },
    }


def audit_gate_check(cand_path, base_path, stop_path=None, t_start=None, max_hours=None):
    """Evaluates middle-exact P_2 (352) and P_3 (57) bias, paired cluster-SE MAE change, and 444-state proof upper violations."""
    a = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
    d = np.loadtxt(os.path.join(BENCH_DIR, R_.O, "dump-audit.tsv"))
    d = d[np.argsort(d[:, 0])]
    lo_d, hi_d = d[:, 16:21], np.maximum(d[:, 16:21], d[:, 21:26])

    def eval_net(path):
        eng = E_.Engine(path, E_.SHOWN, groups=320)
        if stop_path:
            eng.stop = lambda: os.path.exists(stop_path)
        try:
            raw = engine_arrays_safe(
                eng, a["rows"].astype(np.int16), a["hold"].astype(np.uint8), a["before"].astype(np.int64),
                a["win"].astype(np.uint8), np.full(len(a["rows"]), 31, np.uint8),
                stop_path=stop_path, t_start=t_start, max_hours=max_hours,
            )[0]
        finally:
            del eng
            torch.cuda.empty_cache()
        return np.minimum.accumulate(np.clip(raw, lo_d, hi_d), axis=1)

    p_base, p_cand = eval_net(base_path), eval_net(cand_path)
    hi_oracle = np.concatenate([a["hi"], a["hi"][:, 2:3], a["hi"][:, 2:3]], axis=1)
    d2_0 = np.floor(p_base * 100.0 + 0.5) / 100.0
    d2_1 = np.floor(p_cand * 100.0 + 0.5) / 100.0
    new_viol = int((((d2_1 - 0.005) > hi_oracle + 1e-6) & ~((d2_0 - 0.005) > hi_oracle + 1e-6)).sum())

    out = {"new_proof_upper_violations_444_states": new_viol}
    for n in (2, 3):
        k = (a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1]
        truth = 0.5 * (a["lo"][k, n - 1] + a["hi"][k, n - 1])
        cl = np.unique(a["cluster"][k], return_inverse=True)[1]
        eb = p_base[k, n - 1] - truth
        ec = p_cand[k, n - 1] - truth
        mae_diff, mae_se = R_.se(np.abs(ec) - np.abs(eb), cl)
        out[f"P_{n}"] = {
            "values": int(k.sum()),
            "run15_signed_and_mae": [round(float(eb.mean()), 4), round(float(np.abs(eb).mean()), 4)],
            "exp5a_signed_and_mae": [round(float(ec.mean()), 4), round(float(np.abs(ec).mean()), 4)],
            "mae_minus_run15_and_se": [round(mae_diff, 4), round(mae_se, 4)],
            "mae_z": round(mae_diff / max(mae_se, 1e-12), 2),
        }
    return out


def run_score(t_start=None, max_hours=None, stop_path=None):
    check_guard(stop_path, t_start, max_hours)
    best_f = os.path.join(OUT_DIR, "best.pt")
    assert os.path.exists(best_f), f"missing trained checkpoint {best_f}"
    dev_d = dict(np.load(os.path.join(OUT_DIR, "dev-ckpt-256.npz")))
    _, reg_base, n_reg = eval_ckpt_on_dev(EX.RUN15, dev_d, stop_path=stop_path, t_start=t_start, max_hours=max_hours, eval_unmatched=True)
    _, reg_new, _ = eval_ckpt_on_dev(best_f, dev_d, stop_path=stop_path, t_start=t_start, max_hours=max_hours, eval_unmatched=True)

    ds_v3, ds_v4 = E1B.load_clean_dataset("v3"), E1B.load_clean_dataset("v4")
    g_v3 = load_or_play_eval_games(ds_v3, 32, stop_path=stop_path, t_start=t_start, max_hours=max_hours)
    g_v4 = load_or_play_eval_games(ds_v4, 48, stop_path=stop_path, t_start=t_start, max_hours=max_hours)

    raw_base_v3 = engine_m0_predictions(EX.RUN15, ds_v3, stop_path=stop_path, t_start=t_start, max_hours=max_hours)
    raw_base_v4 = engine_m0_predictions(EX.RUN15, ds_v4, stop_path=stop_path, t_start=t_start, max_hours=max_hours)
    raw_new_v3 = engine_m0_predictions(best_f, ds_v3, stop_path=stop_path, t_start=t_start, max_hours=max_hours)
    raw_new_v4 = engine_m0_predictions(best_f, ds_v4, stop_path=stop_path, t_start=t_start, max_hours=max_hours)

    sh_base = fit_v3_m0_shifts(ds_v3, g_v3, raw_base_v3)
    sh_new = fit_v3_m0_shifts(ds_v3, g_v3, raw_new_v3)
    zero_sh = {2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}

    res_v3 = paired_dataset_score(ds_v3, g_v3, apply_shifts_and_monotone(ds_v3, raw_base_v3, sh_base), apply_shifts_and_monotone(ds_v3, raw_new_v3, sh_new))
    res_v4_cal = paired_dataset_score(ds_v4, g_v4, apply_shifts_and_monotone(ds_v4, raw_base_v4, sh_base), apply_shifts_and_monotone(ds_v4, raw_new_v4, sh_new))
    res_v4_raw = paired_dataset_score(ds_v4, g_v4, apply_shifts_and_monotone(ds_v4, raw_base_v4, zero_sh), apply_shifts_and_monotone(ds_v4, raw_new_v4, zero_sh))
    aud = audit_gate_check(best_f, EX.RUN15, stop_path=stop_path, t_start=t_start, max_hours=max_hours)

    th = THRESHOLDS_FIXED_BEFOREHAND
    s_v4 = res_v4_cal["pooled_P2_to_P5"]["S_mse_cut_over_run15_and_se"][0]
    z_v4 = res_v4_cal["pooled_P2_to_P5"]["paired_mse_drop_z"]
    reg_diff = reg_new - reg_base
    reg_rel_cut = (reg_base - reg_new) / max(reg_base, 1e-9) if reg_base > 1e-6 else 0.0
    total_viol = (
        res_v3["pooled_P2_to_P5"]["new_proof_upper_violations_1600_states"]
        + res_v4_cal["pooled_P2_to_P5"]["new_proof_upper_violations_1600_states"]
        + aud["new_proof_upper_violations_444_states"]
    )
    audit_ok = (
        abs(aud["P_2"]["exp5a_signed_and_mae"][0]) <= th["truth_audit_P2_abs_signed_bias_max"]
        and abs(aud["P_3"]["exp5a_signed_and_mae"][0]) <= th["truth_audit_P3_abs_signed_bias_max"]
        and aud["P_2"]["mae_z"] <= th["truth_audit_mae_increase_paired_se_max"]
        and aud["P_3"]["mae_z"] <= th["truth_audit_mae_increase_paired_se_max"]
    )
    proxy_ok = (reg_diff <= th["proxy_top32_btree_regret_increase_max"]) and (reg_rel_cut >= th["proxy_top32_btree_regret_relative_cut_min"])
    v4_ok = (s_v4 >= th["S_v4_m0_mse_cut_over_run15_min"]) and (z_v4 > th["v4_m0_mse_cut_paired_se_min"])
    proof_ok = total_viol <= th["new_proof_upper_violations_max"]
    pass_5a = bool(v4_ok and proxy_ok and audit_ok and proof_ok)

    report = {
        "thresholds_fixed_beforehand": th,
        "v3_fitted_1param_shifts": {"run15": sh_base, "exp5a": sh_new},
        "held_out_dev_proxy_top32_regret": {
            "states_with_multi_cand": n_reg,
            "run15_regret": round(reg_base, 5),
            "exp5a_regret": round(reg_new, 5),
            "relative_cut": round(reg_rel_cut, 4),
        },
        "truth_audit_exact": aud,
        "v3_in_sample_cal": res_v3,
        "v4_out_of_sample_gate_v3cal": res_v4_cal,
        "v4_out_of_sample_unshifted": res_v4_raw,
        "decisions": {
            "v4_mse_cut_ok": bool(v4_ok),
            "proxy_regret_ok": bool(proxy_ok),
            "truth_audit_ok": bool(audit_ok),
            "proof_upper_bounds_ok": bool(proof_ok),
            "pass_stage_5a_proceed_to_5b": pass_5a,
            "refuted_stop_retraining": not pass_5a,
        },
    }
    out_f = os.path.join(OUT_DIR, "exp5a-gate.json")
    E1.atomic_json(out_f, report)
    print(json.dumps(report, indent=1), flush=True)


def tiny():
    torch.manual_seed(11)
    np.random.seed(11)
    ds_v3, ds_v4 = E1B.load_clean_dataset("v3"), E1B.load_clean_dataset("v4")
    ckpt_dev, undec_tr, held = EX.starts()
    _, B = EX.bounds(held)
    forb = board_bytes_with_mirrors(ds_v3["rows"]) | board_bytes_with_mirrors(ds_v4["rows"]) | board_bytes_with_mirrors(ckpt_dev["rows"])
    ok_u = allowed_board_mask(undec_tr["rows"], forb, min_col=6)
    sub = np.nonzero(ok_u)[0][:16]
    TR = E1.TreeRunner()
    try:
        vis_d, leaf_d = harvest_tall_candidates_and_leaves(
            TR, undec_tr["rows"][sub], undec_tr["hold"][sub], undec_tr["bag"][sub], undec_tr["win"][sub], forb, 4, 4, seed=11,
        )
        assert len(vis_d["rows"]) > 0 and len(leaf_d["rows"]) > 0, "tiny harvested empty vis or leaf set"
        yv = label_visible_w_states(TR, vis_d["rows"], vis_d["hold"].astype(np.int64), vis_d["g0"].astype(np.int64), vis_d["q5"].astype(np.int64), L=8, depth=2, seed=21)
        yl = label_masked_leaf_w_states(TR, leaf_d["rows"], leaf_d["hold"].astype(np.int64), leaf_d["g0"].astype(np.int64), Q=2, L=8, depth=2, seed=31)
        assert np.isfinite(yv).all() and np.isfinite(yl).all()
        assert (np.diff(yv, axis=1) <= 1e-6).all() and (np.diff(yl, axis=1) <= 1e-6).all(), "5-aim B-tree targets must be monotone"
        dev_tiny = build_dev_proxy_eval(TR, {k: v[:4] for k, v in ckpt_dev.items()}, L=8, depth=2, seed=7001)
        m6_fast.check()
    finally:
        del TR
        torch.cuda.empty_cache()

    base_mse, base_reg, n_reg = eval_ckpt_on_dev(EX.RUN15, dev_tiny)
    assert np.isfinite(base_mse) and np.isfinite(base_reg)

    eng = E_.Engine(EX.RUN15, E_.SHOWN, groups=320)
    try:
        a = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
        aud_p = engine_arrays_safe(eng, a["rows"][:4].astype(np.int16), a["hold"][:4].astype(np.uint8), a["before"][:4].astype(np.int64), a["win"][:4].astype(np.uint8), np.full(4, 31, np.uint8))[0]
        assert aud_p.shape == (4, NL) and np.isfinite(aud_p).all()
    finally:
        del eng
        torch.cuda.empty_cache()

    dist = MultiAimDistiller(torch.load(EX.RUN15, map_location=dev))
    vb = [torch.from_numpy(vis_d["rows"]).to(dev), torch.from_numpy(vis_d["hold"].astype(np.int64)).to(dev), torch.from_numpy(vis_d["g0"].astype(np.int64)).to(dev), torch.from_numpy(vis_d["q5"].astype(np.int64)).to(dev), torch.from_numpy(yv).to(dev)]
    lb = [torch.from_numpy(leaf_d["rows"]).to(dev), torch.from_numpy(leaf_d["hold"].astype(np.int64)).to(dev), torch.from_numpy(leaf_d["g0"].astype(np.int64)).to(dev), torch.from_numpy(yl).to(dev)]
    pb = [torch.from_numpy(B[k][:4].astype(t)).to(dev) for k, t in (("rows", np.int16), ("hold", np.int64), ("bag", np.int64), ("q5", np.int64), ("lo", np.float32), ("hi", np.float32))]
    losses = [dist.step(vb, lb, pb, 4) for _ in range(4)]
    assert all(np.isfinite(x) for step_l in losses for pair in step_l for x in pair)
    m6_fast.check()
    print("tiny check ok:", {
        "vis_targets_P1_to_P5_mean": np.round(yv.mean(0), 4).tolist(),
        "leaf_targets_P1_to_P5_mean": np.round(yl.mean(0), 4).tolist(),
        "dev4_mse_regret": [round(base_mse, 5), round(base_reg, 5), n_reg],
        "first_last_net_bce": [round(losses[0][0][0], 4), round(losses[-1][0][0], 4)],
    }, flush=True)


def main():
    if len(ORIG_ARGV) < 2 or ORIG_ARGV[1] not in ("tiny", "label", "train", "score", "run"):
        print(__doc__)
        sys.exit(1)
    mode = ORIG_ARGV[1]
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(E1.cli_opt("--gpu-gb", 2.8 if mode == "tiny" else 4.0) / total_gb, 0.95))
    torch.set_num_threads(1)

    if mode == "tiny":
        tiny()
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    stop_path = os.path.join(OUT_DIR, "STOP")
    max_hours = min(float(E1.cli_opt("--max-hours", 1.85)), THRESHOLDS_FIXED_BEFOREHAND["max_stage_gpu_hours"])
    out_th = os.path.join(OUT_DIR, "exp5a-thresholds.json")
    if os.path.abspath(out_th) != os.path.abspath(THRESHOLDS_PATH):
        E1.atomic_json(out_th, THRESHOLDS_FIXED_BEFOREHAND)
    t_start = time.time()

    try:
        check_guard(stop_path, t_start, max_hours)
        if mode in ("label", "run"):
            run_label(t_start, max_hours, stop_path)
        if mode in ("train", "run"):
            run_train(t_start, max_hours, stop_path)
        if mode in ("score", "run"):
            run_score(t_start, max_hours, stop_path)
    except (E1.Stopped, TimeBudgetExceeded) as exc:
        print(json.dumps({"stopped": str(exc), "hours_elapsed": round((time.time() - t_start) / 3600.0, 3)}), flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
