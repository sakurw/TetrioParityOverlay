"""Experiment 1b: Unclamped out-of-sample (v3 -> v4) scatter gate and high-precision paired CRN aim=n audit.

Settles the open gate left unresolved by Experiment 1 after fixing all five measurement issues in exp1_scatter_causes.py:
  1. Display-bound clamp fix: shown-candidate.tsv cols 8:13 / 13:18 are multi-bag min/max shown values (== v_shown when bags == 1),
     NOT 60 ms proof bounds. Uses true 60 ms bounds (dev-W5.tsv on v3 if present, else certified-exact v or [0, 1]), never clamping
     uncertified predictions at v_shown and never reading 8 s oracle bounds inside predictors.
  2. Calibration fix: replaces in-dataset 4-bin unregularized CV (which="best", <10-game zeroing, lower-clamped at raw) with an
     out-of-sample 1-parameter tapered logit shift fitted ONLY on v3 undecided 6+ states (5-fold game-clustered CV gate on v3),
     plus zero-parameter raw and frozen external W5-shift baselines, evaluated once out-of-sample on v4.
  3. Clean m=0..6 multi-candidate tree: single L=32 Rao-Blackwellized Sobol pass storing K0=3 root candidates (candidate 0 = 1-cand
     run15 top=32; candidates 1..2 from top=128 + 5-ply proxy-starved root rescue) WITHOUT K1=2 4-line in-sample max noise, plus
     split-half (16 select / 16 value) unbiased check alongside all-32-line evaluation.
  4. High-precision paired CRN aim=n vs aim=5 games on v4: reuses new/out/exp1's 64 paired games when available and adds +96 fresh
     paired CRN games (G_v4 = 160 total; 80 standalone) for B(aim=n), B(aim=5), run15(aim=n), and run15(aim=5), cutting binomial
     target noise variance 2.5x and measuring matched-G v4 "wrong value" verdicts under aim=n vs aim=5.

Expected runtime on local RTX 4080 SUPER: ~24-34 min when new/out/exp1 exists (~35-45 min standalone), strictly <= 60 min.
    python -u new/exp1b_clean_gate.py tiny [--gpu-gb 2.8]
    python -u new/exp1b_clean_gate.py run [--v4-games 160] [--v3-games 64] [--lines 32] [--chunk 64] [--gpu-gb 4.0] [--exp1-dir new/out/exp1] [--out new/out/exp1b]
    python -u new/exp1b_clean_gate.py score [--exp1-dir new/out/exp1] [--out new/out/exp1b]
Stop: create file STOP in the output folder; never kill a CUDA process."""
import json
import os
import sys
import time

import numpy as np
import torch

ORIG_ARGV = sys.argv[:]
ORIG_CWD = os.getcwd()
NEW_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(NEW_DIR)
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
for _p in (NEW_DIR, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp1_scatter_causes as E1  # noqa: E402
import m6_fast  # noqa: E402
import m6_refine_b as G  # noqa: E402
import m6_refine_player as P1  # noqa: E402
import refit_w5 as W  # noqa: E402

m6_fast.ROOTS = 1024  # 4x room inside m6_fast.CAP = 7,864,320 (matches v4_more_room.py safety margin)

OUT_DIR = os.path.abspath(os.path.join(ORIG_CWD, E1.cli_opt("--out", os.path.join(NEW_DIR, "out", "exp1b"))))
EXP1_DIR = os.path.abspath(os.path.join(ORIG_CWD, E1.cli_opt("--exp1-dir", os.path.join(NEW_DIR, "out", "exp1"))))

# ------------------------------------------------ pre-fixed decision thresholds ------------------------------------------------
THRESHOLDS_FIXED_BEFOREHAND = {
    "S_tree6_full_search_only_pass_for_exp2": 0.75,   # >= 75% v4 undecided MSE cut (>= 2.0x RMSE cut) -> Exp 2 search-only suffices
    "S_tree6_component_pass_plus_retrain": 0.50,      # [0.50, 0.75) -> run Exp 2 as component AND trigger Exp 4/5 leaf/proxy retraining
    "S_residual_trigger_retrain": 0.25,               # > 25% irreducible m=6 residual on v4 -> leaf/proxy retraining required
    "delta_S_multi_cand_over_1cand_min": 0.05,        # >= 5% extra MSE cut and > 2.0 paired SE -> keep multi-cand root over 1-cand
    "multi_cand_paired_se_min": 2.0,
    "aim_mean_gap_protocol_flag": 0.02,               # >= +0.02 mean V^B(aim=n) - V^B(aim=5) and > 2.5 SE -> require aim=n in v5
    "aim_gap_paired_se_min": 2.5,
    "aim_newly_wrong_states_flag": 3,                 # >= 3 newly uncovered P_2..P_4 wrong values at matched G on v4 -> require aim=n
}
DELTAS = (0.0, 0.005, 0.010, 0.020)
A_GRID = np.linspace(-1.0, 1.5, 501)


def taper_logit(p):
    """0 at <= .02 or >= .98, 1 on [.05, .95], linear in logit in between (as in refine_b2_score.taper)."""
    x = W.lg(np.clip(p, 1e-6, 1.0 - 1e-6))
    e = W.lg(np.array([0.02, 0.05, 0.95, 0.98]))
    return np.clip(np.minimum((x - e[0]) / (e[1] - e[0]), (e[3] - x) / (e[3] - e[2])), 0.0, 1.0)


def apply_logit_shift(p, a):
    if abs(a) < 1e-12:
        return p.copy()
    x = W.lg(np.clip(p, 1e-6, 1.0 - 1e-6))
    s = 1.0 / (1.0 + np.exp(-(x + float(a) * taper_logit(p))))
    return np.where((p > 0.02) & (p < 0.98), s, p)


def fit_logit_shift(raw_p, target_y, weights):
    """Closed-form weighted mean-matching tapered logit shift a in [-1.0, 1.5] on (0.02, 0.98)."""
    mid = (raw_p > 0.02) & (raw_p < 0.98) & (weights > 0)
    if mid.sum() < 8:
        return 0.0
    p_m, y_m, w_m = raw_p[mid], target_y[mid], weights[mid]
    x = W.lg(np.clip(p_m, 1e-6, 1.0 - 1e-6))
    tap = taper_logit(p_m)
    cand = 1.0 / (1.0 + np.exp(-(x[None, :] + A_GRID[:, None] * tap[None, :])))
    err = (cand - y_m[None, :]) @ w_m
    return float(np.interp(0.0, err, A_GRID))


def load_clean_dataset(which):
    """Loads v3 or v4 via exp1_scatter_causes.load_dev_dataset and replaces the buggy lo_disp / hi_disp bounds."""
    ds = E1.load_dev_dataset(which)
    old_hi = ds["hi_disp"].copy()
    v, cert = ds["v"], ds["cert"]
    dev_w5_tsv = os.path.join(BENCH_DIR, "results", "m2", "w5-on-v3", "dev-W5.tsv")
    if which == "v3" and os.path.exists(dev_w5_tsv):
        t = np.loadtxt(dev_w5_tsv)
        t = t[np.argsort(t[:, 0])]
        assert len(t) == len(v) and (t[:, 0] == np.arange(len(v))).all()
        lo_60 = np.clip(t[:, 8:13], 0.0, 1.0)
        hi_60 = np.where(t[:, 13:18] < 0.0, 1.0, np.clip(t[:, 13:18], 0.0, 1.0))
        ds["lo_disp"] = np.where(cert, v, np.minimum(lo_60, v))
        ds["hi_disp"] = np.where(cert, v, np.maximum(hi_60, v))
        ds["disp_bounds_source"] = "dev-W5.tsv (60 ms prover bounds)"
    else:
        ds["lo_disp"] = np.where(cert, v, 0.0)
        ds["hi_disp"] = np.where(cert, v, 1.0)
        ds["disp_bounds_source"] = "certified-exact v else [0, 1] (no 8s oracle bounds)"
    assert (ds["lo_disp"] <= v + 1e-12).all() and (v <= ds["hi_disp"] + 1e-12).all()
    assert (ds["lo_disp"] <= ds["hi_disp"] + 1e-12).all()
    und = ds["undec_layer"][:, 1:]
    if und.any():
        hi_above_v = (ds["hi_disp"][:, 1:][und] > v[:, 1:][und] + 1e-6) | (ds["hi_disp"][:, 1:][und] >= 1.0 - 1e-9)
        lo_below_v = (ds["lo_disp"][:, 1:][und] < v[:, 1:][und] - 1e-6) | (ds["lo_disp"][:, 1:][und] <= 1e-9)
        assert float(hi_above_v.mean()) > 0.85, f"{which}: hi_disp collapsed onto v_shown (exp1 cols 13:18 bug)"
        assert float(lo_below_v.mean()) > 0.85, f"{which}: lo_disp collapsed onto v_shown (exp1 cols 8:13 bug)"
    if not (which == "v3" and os.path.exists(dev_w5_tsv)):
        assert np.all(ds["lo_disp"][~cert] == 0.0) and np.all(ds["hi_disp"][~cert] == 1.0)
    ds["exp1_hi_disp_eq_v_share"] = round(float(np.mean(np.abs(old_hi[:, 1:][und] - v[:, 1:][und]) < 1e-12)), 4)
    return ds


# ------------------------------------------------ clean K0=3, K1=1 tree rollout ------------------------------------------------
def clean_tree_rollout(TR, rows, hold, bag, win, aim_n, L=32, depth=6, seed=0):
    """Single CRN pass storing all K0=3 root candidates (k=0 is 1-cand run15 top=32; k=1..2 from top=128 + 5-ply root rescue)
    without K1=2 m=1 sub-move max-bias. Stores full L-line and split (first L/2, second L/2) Rao-Blackwellized values."""
    assert L >= 8 and L % 2 == 0
    N = len(rows)
    need = np.full(N, aim_n, np.int64)
    u = E1.draw_sobol(N, L, depth, seed)
    root = TR.diverse_candidates(rows, hold, bag, win, need, K=3, close=0.20, rescue=True)
    p32, p128, p_strat, ok0 = root["p32"], root["p128"], root["p_strat"], root["ok0"]
    cr, ch, cs, valid = root["cr"], root["ch"], root["cs"], root["valid"]
    K0 = cr.shape[1]

    q5 = win[:, 1:]
    tail = P1.bags(bag, q5)[:, -1]
    after1 = P1.bags(bag, q5[:, :1])[:, 0]
    have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
    p1_draw, tail2 = G.draw(np.repeat(tail[:, None], L, 1), u[..., 0])

    left1 = np.where(valid, aim_n - cs, -9)
    P1_v = np.full((N, K0, 7), np.nan, np.float64)
    fin1 = valid & (left1 <= 0)
    P1_v[fin1[:, :, None] & have[:, None, :]] = 1.0
    i, k, c = np.nonzero(have[:, None, :] & (valid & (left1 > 0))[:, :, None])
    at = np.full((N, K0, 7), -1, np.int64)
    at[i, k, c] = np.arange(len(i))
    x1, _ = TR.search(
        cr[i, k], ch[i, k], after1[i], np.concatenate([q5[i], c[:, None]], 1),
        left1[i, k], firsts=False, top=32,
    ) if len(i) else ([np.zeros(0)] * 6, None)
    if len(i):
        P1_v[i, k, c] = x1[0]

    with np.errstate(invalid="ignore"):
        m1_cand = np.where(valid, np.nanmean(np.where(have[:, None, :], P1_v, np.nan), 2), -np.inf)
    cand_full = np.full((depth + 1, N, K0), -np.inf, np.float64)
    cand_h0 = np.full((depth + 1, N, K0), -np.inf, np.float64)
    cand_h1 = np.full((depth + 1, N, K0), -np.inf, np.float64)
    for arr in (cand_full, cand_h0, cand_h1):
        arr[0, :, 0] = p32
        if K0 > 1:
            arr[0, :, 1:] = np.where(valid[:, 1:], p_strat[:, None], -np.inf)
        arr[1] = m1_cand

    if depth < 2 or not len(i):
        for m in range(2, depth + 1):
            cand_full[m], cand_h0[m], cand_h1[m] = m1_cand, m1_cand, m1_cand
        return dict(
            p32=p32.astype(np.float32), p128=p128.astype(np.float32), p_strat=p_strat.astype(np.float32),
            ok0=ok0, valid=valid, cand_full=cand_full.astype(np.float32),
            cand_h0=cand_h0.astype(np.float32), cand_h1=cand_h1.astype(np.float32),
        )

    ii, kk, ll = np.nonzero(np.broadcast_to((valid & (left1 > 0))[:, :, None], (N, K0, L)))
    j = at[ii, kk, p1_draw[ii, ll]]
    v1_line, sp1, ok1 = x1[0][j].astype(np.float64), x1[3][j].astype(bool), x1[4][j].astype(bool)
    l2 = left1[ii, kk] - sp1
    cur_val = np.where(np.broadcast_to(fin1[:, :, None], (N, K0, L)), 1.0, 0.0)
    cur_val[ii, kk, ll] = np.where(~ok1, 0.0, np.where(l2 <= 0, 1.0, v1_line))

    st = dict(
        pid=j.copy(), rows=x1[1][j].astype(np.int16), hold=x1[2][j].astype(np.int64),
        g=P1.bags(after1[ii], q5[ii][:, 1:2])[:, 0],
        q5=np.concatenate([q5[ii][:, 1:], p1_draw[ii, ll][:, None]], 1),
        left=l2, live=ok1 & (l2 > 0) & (v1_line > 0.02) & (v1_line < 0.98), base=len(i),
    )
    tails = tail2
    half = L // 2
    s0, s1 = slice(0, half), slice(half, L)
    for m in range(2, depth + 1):
        pieces, tails = G.draw(tails, u[..., m - 1])
        live = np.nonzero(st["live"])[0]
        if len(live):
            key, inv = np.unique(np.stack([st["pid"][live], pieces[ii[live], ll[live]]], 1), axis=0, return_inverse=True)
            f = np.zeros(len(key), int)
            f[inv.ravel()] = np.arange(len(live))
            jj = live[f]
            sq = np.concatenate([st["q5"][jj], pieces[ii[jj], ll[jj]][:, None]], 1)
            xm, _ = TR.search(st["rows"][jj], st["hold"][jj], st["g"][jj], sq, st["left"][jj], firsts=False, top=32)
            mk = inv.ravel()
            pm, rm, hm, spm, okm = xm[0][mk], xm[1][mk], xm[2][mk], xm[3][mk], xm[4][mk]
            ln = st["left"][live] - spm
            vu = np.where(~okm, 0.0, np.where(ln <= 0, 1.0, pm))
            cur_val[ii[live], kk[live], ll[live]] = vu
            st["pid"][live] = st["base"] + mk
            st["rows"][live], st["hold"][live] = rm, hm
            st["g"][live] = P1.bags(st["g"][live], st["q5"][live][:, 1:2])[:, 0]
            st["q5"][live] = sq[mk][:, 1:]
            st["left"][live] = ln
            st["live"][live] = okm & (ln > 0) & (vu > 0.02) & (vu < 0.98)
            st["base"] += len(key)

        cand_full[m], _ = E1.rao_blackwell_lines(P1_v, have, p1_draw, cur_val, valid, ok0, p32)
        cand_h0[m], _ = E1.rao_blackwell_lines(P1_v, have, p1_draw[:, s0], cur_val[:, :, s0], valid, ok0, p32)
        cand_h1[m], _ = E1.rao_blackwell_lines(P1_v, have, p1_draw[:, s1], cur_val[:, :, s1], valid, ok0, p32)

    return dict(
        p32=p32.astype(np.float32), p128=p128.astype(np.float32), p_strat=p_strat.astype(np.float32),
        ok0=ok0, valid=valid, cand_full=cand_full.astype(np.float32),
        cand_h0=cand_h0.astype(np.float32), cand_h1=cand_h1.astype(np.float32),
    )


def select_tree_answer(tree_d, K_use, m_sel, m_eval, delta=0.005, split_lines=False):
    """Extracts [N] prediction for K_use in {1, 2, 3}, selection depth m_sel, evaluation depth m_eval."""
    valid = tree_d["valid"].astype(bool).copy()
    valid[:, K_use:] = False
    ok0 = tree_d["ok0"].astype(bool)
    p0 = tree_d["p32"].astype(np.float64) if K_use == 1 else tree_d["p_strat"].astype(np.float64)
    if K_use == 1:
        ev = tree_d["cand_full"][m_eval, :, 0].astype(np.float64)
        return np.where(ok0 & valid[:, 0] & np.isfinite(ev), np.clip(ev, 0.0, 1.0), p0)
    sel_arr = (tree_d["cand_h0"] if (split_lines and m_eval >= 2) else tree_d["cand_full"])[min(m_sel, m_eval)].astype(np.float64)
    val_arr = (tree_d["cand_h1"] if (split_lines and m_eval >= 2) else tree_d["cand_full"])[m_eval].astype(np.float64)
    sel_sc = np.where(valid, sel_arr, -np.inf)
    alt_sc = sel_sc.copy()
    alt_sc[:, 0] = -np.inf
    k_alt = alt_sc.argmax(1)
    ar = np.arange(len(p0))
    pick = np.where(alt_sc[ar, k_alt] > sel_sc[:, 0] + delta, k_alt, 0)
    ev = val_arr[ar, pick]
    return np.where(ok0 & valid[:, 0] & np.isfinite(ev), np.clip(ev, 0.0, 1.0), p0)


# ------------------------------------------------ reusing Exp 1 + running new chunks ------------------------------------------------
def load_exp1_games_if_complete(ds):
    """Loads Exp 1's 64 paired CRN games for ds ('v3' or 'v4') if all chunks in EXP1_DIR exist and match undec_tall."""
    name = ds["name"]
    if not os.path.isdir(EXP1_DIR):
        return None
    parts = sorted(
        os.path.join(EXP1_DIR, f) for f in os.listdir(EXP1_DIR)
        if f.startswith(f"{name}-part-") and f.endswith(".npz") and ".tmp" not in f
    )
    if not parts:
        return None
    Z = [np.load(f) for f in parts]
    ix = np.concatenate([z["ix"] for z in Z])
    if not np.array_equal(ix, ds["undec_tall"]):
        return None
    g_cnt = Z[0]["reach_B5"].shape[1]
    assert all(z["reach_r15"].shape[1] == g_cnt and z["reach_B5"].shape[1] == g_cnt and z["won_B_aim"].shape[2] == g_cnt for z in Z)
    won_b_aim = np.concatenate([z["won_B_aim"] for z in Z], 1)
    for ai, aim_n in enumerate((2, 3, 4)):
        loc = ds["undec_layer"][ix, aim_n - 1]
        assert np.isin(won_b_aim[ai, loc], (0, 1)).all(), f"{name}: invalid reused exp1 won_B_aim for P{aim_n}"
    return dict(
        ix=ix,
        part_sizes=[len(z["ix"]) for z in Z],
        reach_r15=np.concatenate([z["reach_r15"] for z in Z], 0),
        reach_B5=np.concatenate([z["reach_B5"] for z in Z], 0),
        won_B_aim=won_b_aim,
        T_exp1=np.concatenate([z["T"] for z in Z], 1),
    )


def run_trees(TR, ds, L_lines, chunk_sz):
    name = ds["name"]
    ds_id = 0 if name == "v3" else 1
    ix_all = ds["undec_tall"]
    for aim_n in (2, 3, 4, 5):
        merged_f = os.path.join(OUT_DIR, f"{name}-tree-P{aim_n}.npz")
        if os.path.exists(merged_f):
            continue
        loc_all = np.nonzero(ds["undec_layer"][ix_all, aim_n - 1])[0]
        sub_states = ix_all[loc_all]
        d_max = 4 if aim_n == 2 else 6
        parts = []
        for s in range(0, len(sub_states), chunk_sz):
            e = min(s + chunk_sz, len(sub_states))
            p_f = os.path.join(OUT_DIR, f"{name}-tree-P{aim_n}.{s:04d}.npz")
            if not os.path.exists(p_f):
                E1.check_stop(TR.stop_path)
                t0, s0 = time.time(), TR.E.searches
                ix_c = sub_states[s:e]
                o = clean_tree_rollout(
                    TR, ds["rows"][ix_c], ds["hold"][ix_c], ds["bag"][ix_c], ds["win"][ix_c],
                    aim_n, L=L_lines, depth=d_max, seed=850_000 + ds_id * 10_000 + aim_n * 1000 + s,
                )
                m6_fast.check()
                E1.atomic_savez(p_f, ix=ix_c, loc=loc_all[s:e], **o)
                print(json.dumps({
                    "stage": "tree", "dataset": name, "P": aim_n, "chunk": [s, e], "of": int(len(sub_states)),
                    "seconds": round(time.time() - t0, 1), "searches": int(TR.E.searches - s0),
                }), flush=True)
            parts.append(np.load(p_f))
        E1.atomic_savez(
            merged_f,
            ix=np.concatenate([p["ix"] for p in parts]),
            loc=np.concatenate([p["loc"] for p in parts]),
            p32=np.concatenate([p["p32"] for p in parts]),
            p128=np.concatenate([p["p128"] for p in parts]),
            p_strat=np.concatenate([p["p_strat"] for p in parts]),
            ok0=np.concatenate([p["ok0"] for p in parts]),
            valid=np.concatenate([p["valid"] for p in parts], 0),
            cand_full=np.concatenate([p["cand_full"] for p in parts], 1),
            cand_h0=np.concatenate([p["cand_h0"] for p in parts], 1),
            cand_h1=np.concatenate([p["cand_h1"] for p in parts], 1),
        )


def run_games_for_dataset(TR, ds, want_games, chunk_sz, with_r15_aim=False):
    """Ensures `want_games` paired CRN games exist for ds, reusing Exp 1's 64 games first and only running the delta."""
    name = ds["name"]
    ds_id = 0 if name == "v3" else 1
    ix_all = ds["undec_tall"]
    merged_f = os.path.join(OUT_DIR, f"{name}-games.npz")
    if os.path.exists(merged_f):
        z = np.load(merged_f)
        if np.array_equal(z["ix"], ix_all) and z["reach_B5"].shape[1] >= want_games and (not with_r15_aim or z["won_r15_aim"].shape[2] > 0):
            return

    exp1 = load_exp1_games_if_complete(ds)
    have_g = exp1["reach_B5"].shape[1] if exp1 is not None else 0
    extra_g = max(want_games - have_g, 0)
    exp1_matches_chunks = (
        exp1 is not None
        and exp1["part_sizes"] == [min(s + chunk_sz, len(ix_all)) - s for s in range(0, len(ix_all), chunk_sz)]
    )

    extra_parts = []
    r15_old_parts = []
    for part, s in enumerate(range(0, len(ix_all), chunk_sz)):
        e = min(s + chunk_sz, len(ix_all))
        sub_ix = ix_all[s:e]
        r_s, h_s, g_s, w_s = ds["rows"][sub_ix], ds["hold"][sub_ix], ds["bag"][sub_ix], ds["win"][sub_ix]

        # Fast run15(aim=2,3,4) on Exp 1's exact 64 CRN sequences so all 4 arms are paired across all episodes
        if with_r15_aim and have_g > 0 and exp1_matches_chunks:
            ro_f = os.path.join(OUT_DIR, f"{name}-r15aim-exp1-{s:04d}.npz")
            if not os.path.exists(ro_f):
                E1.check_stop(TR.stop_path)
                t0 = time.time()
                seq0 = E1.make_crn_sequences(g_s, w_s, have_g, 810_000 + ds_id * 10_000 + part)
                won_r15_old = np.full((3, len(sub_ix), have_g), -1, np.int8)
                for ai, aim_n in enumerate((2, 3, 4)):
                    loc = np.nonzero(ds["undec_layer"][sub_ix, aim_n - 1])[0]
                    if len(loc):
                        ep_l = np.repeat(loc, have_g)
                        sq_l = seq0.reshape(len(sub_ix), have_g, -1)[loc].reshape(-1, seq0.shape[1])
                        rc = E1.play_crn_arm(TR, r_s[ep_l], h_s[ep_l], g_s[ep_l], aim_n, sq_l, None, [40 + aim_n, ds_id, part])
                        won_r15_old[ai, loc] = (rc.reshape(len(loc), have_g) >= aim_n).astype(np.int8)
                m6_fast.check()
                E1.atomic_savez(ro_f, ix=sub_ix, won_r15_aim=won_r15_old)
                print(json.dumps({"stage": "r15_aim_exp1_crn", "dataset": name, "chunk": [s, e], "seconds": round(time.time() - t0, 1)}), flush=True)
            r15_old_parts.append(np.load(ro_f))

        if extra_g > 0:
            p_f = os.path.join(OUT_DIR, f"{name}-extra-{extra_g}g-{s:04d}.npz")
            if not os.path.exists(p_f):
                E1.check_stop(TR.stop_path)
                t0, s0 = time.time(), TR.E.searches
                seq = E1.make_crn_sequences(g_s, w_s, extra_g, 910_000 + ds_id * 10_000 + part)
                ep = np.repeat(np.arange(len(sub_ix)), extra_g)
                reach_r15 = E1.play_crn_arm(TR, r_s[ep], h_s[ep], g_s[ep], 5, seq, None, [111, ds_id, part]).reshape(len(sub_ix), extra_g)
                reach_B5 = E1.play_crn_arm(TR, r_s[ep], h_s[ep], g_s[ep], 5, seq, E1.B_CFG, [112, ds_id, part]).reshape(len(sub_ix), extra_g)
                won_B_aim = np.full((3, len(sub_ix), extra_g), -1, np.int8)
                won_r15_aim = np.full((3, len(sub_ix), extra_g), -1, np.int8)
                for ai, aim_n in enumerate((2, 3, 4)):
                    loc = np.nonzero(ds["undec_layer"][sub_ix, aim_n - 1])[0]
                    if len(loc):
                        ep_l = np.repeat(loc, extra_g)
                        sq_l = seq.reshape(len(sub_ix), extra_g, -1)[loc].reshape(-1, seq.shape[1])
                        rc_b = E1.play_crn_arm(TR, r_s[ep_l], h_s[ep_l], g_s[ep_l], aim_n, sq_l, E1.B_CFG, [120 + aim_n, ds_id, part])
                        won_B_aim[ai, loc] = (rc_b.reshape(len(loc), extra_g) >= aim_n).astype(np.int8)
                        if with_r15_aim:
                            rc_r = E1.play_crn_arm(TR, r_s[ep_l], h_s[ep_l], g_s[ep_l], aim_n, sq_l, None, [130 + aim_n, ds_id, part])
                            won_r15_aim[ai, loc] = (rc_r.reshape(len(loc), extra_g) >= aim_n).astype(np.int8)
                m6_fast.check()
                E1.atomic_savez(
                    p_f, ix=sub_ix, reach_r15=reach_r15, reach_B5=reach_B5,
                    won_B_aim=won_B_aim, won_r15_aim=won_r15_aim,
                )
                print(json.dumps({
                    "stage": "extra_games", "dataset": name, "games": extra_g, "chunk": [s, e], "of": int(len(ix_all)),
                    "seconds": round(time.time() - t0, 1), "searches": int(TR.E.searches - s0),
                    "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                }), flush=True)
            extra_parts.append(np.load(p_f))

    if have_g > 0 and extra_g > 0:
        assert np.array_equal(np.concatenate([p["ix"] for p in extra_parts]), ix_all)
        r15_all = np.concatenate([exp1["reach_r15"], np.concatenate([p["reach_r15"] for p in extra_parts], 0)], 1)
        b5_all = np.concatenate([exp1["reach_B5"], np.concatenate([p["reach_B5"] for p in extra_parts], 0)], 1)
        b_aim_all = np.concatenate([exp1["won_B_aim"], np.concatenate([p["won_B_aim"] for p in extra_parts], 1)], 2)
        if with_r15_aim and r15_old_parts:
            assert np.array_equal(np.concatenate([p["ix"] for p in r15_old_parts]), ix_all)
            r15_aim_all = np.concatenate([
                np.concatenate([p["won_r15_aim"] for p in r15_old_parts], 1),
                np.concatenate([p["won_r15_aim"] for p in extra_parts], 1),
            ], 2)
        elif with_r15_aim:
            r15_aim_all = np.concatenate([p["won_r15_aim"] for p in extra_parts], 1)
        else:
            r15_aim_all = np.full((3, len(ix_all), 0), -1, np.int8)
    elif have_g > 0:
        r15_all, b5_all, b_aim_all = exp1["reach_r15"], exp1["reach_B5"], exp1["won_B_aim"]
        if r15_old_parts:
            assert np.array_equal(np.concatenate([p["ix"] for p in r15_old_parts]), ix_all)
            r15_aim_all = np.concatenate([p["won_r15_aim"] for p in r15_old_parts], 1)
        else:
            r15_aim_all = np.full((3, len(ix_all), 0), -1, np.int8)
    else:
        assert np.array_equal(np.concatenate([p["ix"] for p in extra_parts]), ix_all)
        r15_all = np.concatenate([p["reach_r15"] for p in extra_parts], 0)
        b5_all = np.concatenate([p["reach_B5"] for p in extra_parts], 0)
        b_aim_all = np.concatenate([p["won_B_aim"] for p in extra_parts], 1)
        r15_aim_all = np.concatenate([p["won_r15_aim"] for p in extra_parts], 1) if with_r15_aim else np.full((3, len(ix_all), 0), -1, np.int8)

    E1.atomic_savez(
        merged_f, ix=ix_all, reused_exp1_games=np.array(have_g),
        reach_r15=r15_all, reach_B5=b5_all, won_B_aim=b_aim_all, won_r15_aim=r15_aim_all,
    )


# ------------------------------------------------ v3 calibration fit & out-of-sample v4 scoring ------------------------------------------------
def cv_1param_shift(raw_p, target_y, game, weights, seed=17):
    """5-fold replay-game CV for 1-parameter tapered logit shift; returns out-of-fold predictions."""
    g = np.unique(game, return_inverse=True)[1]
    ng = int(g.max()) + 1
    if ng < 5 or len(raw_p) < 16:
        return raw_p.copy()
    fold = np.random.default_rng(seed).permutation(ng)[g] % 5
    out = raw_p.copy()
    for f in range(5):
        tr, va = fold != f, fold == f
        a_f = fit_logit_shift(raw_p[tr], target_y[tr], weights[tr])
        out[va] = apply_logit_shift(raw_p[va], a_f)
    return out


def fit_v3_calibration(ds_v3, trees_v3, games_v3):
    """Fits per-layer (K_use, delta, shift_a) strictly on v3 undecided 6+ states by 5-fold game-clustered CV."""
    ix = ds_v3["undec_tall"]
    cfg = {}
    for aim_n in (2, 3, 4, 5):
        tr = trees_v3[aim_n]
        loc = tr["loc"]
        sel_ix = ix[loc]
        w = ds_v3["s"]["w"][sel_ix]
        gm = ds_v3["s"]["game"][sel_ix]
        lo_d, hi_d = ds_v3["lo_disp"][sel_ix, aim_n - 1], ds_v3["hi_disp"][sel_ix, aim_n - 1]

        b_mat = (games_v3["reach_B5"][loc] >= aim_n).astype(np.float64) if aim_n == 5 else games_v3["won_B_aim"][aim_n - 2, loc].astype(np.float64)
        assert np.array_equal(tr["ix"], sel_ix) and np.isin(b_mat, (0.0, 1.0)).all()
        ym = b_mat.mean(1)
        G_ep = b_mat.shape[1]
        assert G_ep > 1
        nz = b_mat.var(1, ddof=1) / G_ep
        d_eval = 4 if aim_n == 2 else 6
        m_sel = min(3, d_eval)

        # Fit 1-cand shift on v3 CV first
        raw_1c = select_tree_answer(tr, 1, m_sel, d_eval)
        cv_1c_sh = np.clip(cv_1param_shift(raw_1c, ym, gm, w), lo_d, hi_d)
        cv_1c_no = np.clip(raw_1c, lo_d, hi_d)
        diff_1c, se_1c, _ = E1.weighted_boot(((cv_1c_sh - ym) ** 2) - ((cv_1c_no - ym) ** 2), w, gm)
        use_shift_1c = bool(diff_1c < -1.0 * max(se_1c, 1e-12))
        a_1c = fit_logit_shift(raw_1c, ym, w) if use_shift_1c else 0.0

        # Select (K_use in {1, 2, 3}, delta, use_shift) for B-Tree by v3 5-fold CV
        best_mse, best_tuple = np.inf, (1, 0.0, False)
        for K_use in (1, 2, 3):
            for delta in ((0.0,) if K_use == 1 else DELTAS):
                raw_k = select_tree_answer(tr, K_use, m_sel, d_eval, delta=delta)
                p_no = np.clip(raw_k, lo_d, hi_d)
                mse_no = float((w * ((p_no - ym) ** 2 - nz)).sum() / w.sum())
                if mse_no < best_mse:
                    best_mse, best_tuple = mse_no, (K_use, delta, False)
                p_sh = np.clip(cv_1param_shift(raw_k, ym, gm, w), lo_d, hi_d)
                d_sh, se_sh, _ = E1.weighted_boot(((p_sh - ym) ** 2) - ((p_no - ym) ** 2), w, gm)
                if d_sh < -1.0 * max(se_sh, 1e-12):
                    mse_sh = float((w * ((p_sh - ym) ** 2 - nz)).sum() / w.sum())
                    if mse_sh < best_mse:
                        best_mse, best_tuple = mse_sh, (K_use, delta, True)

        K_star, d_star, sh_star = best_tuple
        raw_star = select_tree_answer(tr, K_star, m_sel, d_eval, delta=d_star)
        a_star = fit_logit_shift(raw_star, ym, w) if sh_star else 0.0
        # Also fit K=3 fixed shift and split-half shift on v3 CV so K=3 vs K=1 and split16 checks are always available out-of-sample
        raw_k3 = select_tree_answer(tr, 3, m_sel, d_eval, delta=0.005)
        cv_k3_sh = np.clip(cv_1param_shift(raw_k3, ym, gm, w), lo_d, hi_d)
        cv_k3_no = np.clip(raw_k3, lo_d, hi_d)
        diff_k3, se_k3, _ = E1.weighted_boot(((cv_k3_sh - ym) ** 2) - ((cv_k3_no - ym) ** 2), w, gm)
        a_k3 = fit_logit_shift(raw_k3, ym, w) if (diff_k3 < -1.0 * max(se_k3, 1e-12)) else 0.0

        raw_k3_sp = select_tree_answer(tr, 3, m_sel, d_eval, delta=0.005, split_lines=True)
        cv_k3_sp_sh = np.clip(cv_1param_shift(raw_k3_sp, ym, gm, w), lo_d, hi_d)
        cv_k3_sp_no = np.clip(raw_k3_sp, lo_d, hi_d)
        diff_k3_sp, se_k3_sp, _ = E1.weighted_boot(((cv_k3_sp_sh - ym) ** 2) - ((cv_k3_sp_no - ym) ** 2), w, gm)
        a_k3_sp = fit_logit_shift(raw_k3_sp, ym, w) if (diff_k3_sp < -1.0 * max(se_k3_sp, 1e-12)) else 0.0

        raw_bt_sp = select_tree_answer(tr, K_star, m_sel, d_eval, delta=d_star, split_lines=True)
        cv_bt_sp_sh = np.clip(cv_1param_shift(raw_bt_sp, ym, gm, w), lo_d, hi_d)
        cv_bt_sp_no = np.clip(raw_bt_sp, lo_d, hi_d)
        diff_bt_sp, se_bt_sp, _ = E1.weighted_boot(((cv_bt_sp_sh - ym) ** 2) - ((cv_bt_sp_no - ym) ** 2), w, gm)
        a_bt_sp = fit_logit_shift(raw_bt_sp, ym, w) if (diff_bt_sp < -1.0 * max(se_bt_sp, 1e-12)) else 0.0

        cfg[aim_n] = {
            "eval_depth": int(d_eval),
            "sel_depth": int(m_sel),
            "chosen_K": int(K_star),
            "chosen_delta": float(d_star),
            "use_logit_shift": bool(sh_star),
            "shift_a_btree": round(float(a_star), 4),
            "shift_a_btree_split16": round(float(a_bt_sp), 4),
            "shift_a_1cand": round(float(a_1c), 4),
            "shift_a_K3_delta005": round(float(a_k3), 4),
            "shift_a_K3_split16": round(float(a_k3_sp), 4),
            "v3_cv_rmse": round(max(best_mse, 0.0) ** 0.5, 4),
            "v3_states": int(len(sel_ix)),
        }
    return cfg


def eval_dataset(ds, trees, games, v3_cfg):
    name = ds["name"]
    ix = ds["undec_tall"]
    exp1_opt = load_exp1_games_if_complete(ds)
    out = {
        "dataset": name,
        "undecided_tall_states": int(len(ix)),
        "games_per_state": int(games["reach_B5"].shape[1]),
        "reused_exp1_games": int(games["reused_exp1_games"]),
        "disp_bounds_source": ds["disp_bounds_source"],
        "exp1_bug_hi_disp_eq_v_shown_share": ds["exp1_hi_disp_eq_v_share"],
        "by_layer": {},
    }

    pool_sq0, pool_sq_1c, pool_sq_bt, pool_sq_k3, pool_sq_k3_sp, pool_sq_bt_sp, pool_w, pool_g = [], [], [], [], [], [], [], []
    aim_gaps, aim_z = [], []
    matched_wrong_aim5, matched_wrong_aimN, matched_wrong_after_btree = {}, {}, {}

    # Prepare full [N, 5] prediction matrix for monotone 5-layer verdict check
    pred_5layer = ds["v"].copy()

    for li, aim_n in enumerate((2, 3, 4, 5)):
        tr = trees[aim_n]
        loc = tr["loc"]
        sel_ix = ix[loc]
        assert np.array_equal(tr["ix"], sel_ix)
        w = ds["s"]["w"][sel_ix]
        gm = ds["s"]["game"][sel_ix]
        mh = ds["s"]["minh"][sel_ix]
        lo_d, hi_d = ds["lo_disp"][sel_ix, aim_n - 1], ds["hi_disp"][sel_ix, aim_n - 1]
        vs = ds["v"][sel_ix, aim_n - 1]
        cfg = v3_cfg[aim_n]
        d_ev, m_sl = cfg["eval_depth"], cfg["sel_depth"]

        b5_mat = (games["reach_B5"][loc] >= aim_n).astype(np.float64)
        r5_mat = (games["reach_r15"][loc] >= aim_n).astype(np.float64)
        G_ep = b5_mat.shape[1]
        assert G_ep > 1
        y_b5, nz_b5 = b5_mat.mean(1), b5_mat.var(1, ddof=1) / G_ep
        y_r5 = r5_mat.mean(1)

        if aim_n < 5:
            bn_mat = games["won_B_aim"][aim_n - 2, loc].astype(np.float64)
            assert np.isin(bn_mat, (0.0, 1.0)).all()
            y_bn, nz_bn = bn_mat.mean(1), bn_mat.var(1, ddof=1) / G_ep
            d_aim = bn_mat - b5_mat
            aim_mean, aim_se, _ = E1.weighted_boot(d_aim.mean(1), w, gm)
            var_aim = E1.weighted_boot(d_aim.mean(1) ** 2 - d_aim.var(1, ddof=1) / G_ep, w, gm)[0]
            aim_gaps.append(aim_mean)
            aim_z.append(aim_mean / max(aim_se, 1e-9))

            rn_raw = games["won_r15_aim"]
            r15_aim_info = None
            if rn_raw.shape[2] > 0:
                rn_mat = rn_raw[aim_n - 2, loc].astype(np.float64)
                assert np.isin(rn_mat, (0.0, 1.0)).all()
                G_rn = rn_mat.shape[1]
                r5_tail = (games["reach_r15"][loc, -G_rn:] >= aim_n).astype(np.float64)
                bn_tail = bn_mat[:, -G_rn:]
                r15_aim_gap, r15_aim_se, _ = E1.weighted_boot((rn_mat - r5_tail).mean(1), w, gm)
                b_vs_r15_aimN, b_vs_r15_se, _ = E1.weighted_boot((bn_tail - rn_mat).mean(1), w, gm)
                r15_aim_info = {
                    "games": int(G_rn),
                    "mean_run15_aimN_minus_run15_aim5": [round(r15_aim_gap, 4), round(r15_aim_se, 4)],
                    "mean_B_aimN_minus_run15_aimN": [round(b_vs_r15_aimN, 4), round(b_vs_r15_se, 4)],
                }
        else:
            bn_mat, y_bn, nz_bn = b5_mat, y_b5, nz_b5
            aim_mean, aim_se, var_aim, r15_aim_info = 0.0, 0.0, 0.0, None

        b5_vs_r5, b5_vs_r5_se, _ = E1.weighted_boot(y_b5 - y_r5, w, gm)

        # Predictors (all strictly clamped ONLY to genuine 60 ms display bounds [lo_d, hi_d])
        clp = lambda arr: np.clip(arr, lo_d, hi_d)  # noqa: E731
        p0_w45 = clp(tr["p32"].astype(np.float64))
        p0_w5 = clp(np.maximum(p0_w45, W.move(p0_w45, ds["w5_shift"][aim_n], mh))) if aim_n in ds["w5_shift"] else p0_w45
        p0_div_w45 = clp(tr["p_strat"].astype(np.float64))

        raw_1c_m1 = clp(select_tree_answer(tr, 1, 1, 1))
        raw_1c_m2 = clp(select_tree_answer(tr, 1, 2, 2))
        raw_1c_m4 = clp(select_tree_answer(tr, 1, 3, 4))
        u_1c_md = select_tree_answer(tr, 1, m_sl, d_ev)
        raw_1c_md = clp(u_1c_md)
        w5_1c_md = clp(np.maximum(raw_1c_md, W.move(raw_1c_md, ds["w5_shift"][aim_n], mh))) if aim_n in ds["w5_shift"] else raw_1c_md
        cal_1c_md = clp(apply_logit_shift(u_1c_md, cfg["shift_a_1cand"]))

        u_k3_md = select_tree_answer(tr, 3, m_sl, d_ev, delta=0.005, split_lines=False)
        raw_k3_md = clp(u_k3_md)
        cal_k3_md = clp(apply_logit_shift(u_k3_md, cfg["shift_a_K3_delta005"]))
        cal_k3_split = clp(apply_logit_shift(select_tree_answer(tr, 3, m_sl, d_ev, delta=0.005, split_lines=True), cfg["shift_a_K3_split16"]))

        u_bt = select_tree_answer(tr, cfg["chosen_K"], m_sl, d_ev, delta=cfg["chosen_delta"])
        raw_bt = clp(u_bt)
        cal_bt = clp(apply_logit_shift(u_bt, cfg["shift_a_btree"]))
        cal_bt_split = clp(apply_logit_shift(select_tree_answer(tr, cfg["chosen_K"], m_sl, d_ev, delta=cfg["chosen_delta"], split_lines=True), cfg["shift_a_btree_split16"]))
        pred_5layer[sel_ix, aim_n - 1] = cal_bt

        # Also check Exp 1's saved K1=2 tree without the buggy hd clamp if available
        cal_exp1_T = None
        if exp1_opt is not None:
            t_e1 = exp1_opt["T_exp1"][min(d_ev, 6), loc, li].astype(np.float64)
            if np.isfinite(t_e1).all():
                cal_exp1_T = clp(apply_logit_shift(t_e1, cfg["shift_a_K3_delta005"]))

        sq = lambda p: (p - y_bn) ** 2 - nz_bn  # noqa: E731
        sq0 = sq(vs)
        sq_aim5 = (vs - y_b5) ** 2 - nz_b5
        sq_1c = sq(cal_1c_md)
        sq_bt = sq(cal_bt)
        sq_k3 = sq(cal_k3_md)
        sq_k3_sp = sq(cal_k3_split)
        sq_bt_sp = sq(cal_bt_split)

        mse0, _, b_mse0 = E1.weighted_boot(sq0, w, gm)
        mse_aim5 = E1.weighted_boot(sq_aim5, w, gm)[0]
        mse_1c, _, b_1c = E1.weighted_boot(sq_1c, w, gm)
        mse_bt, _, b_bt = E1.weighted_boot(sq_bt, w, gm)
        mse_k3, _, b_k3 = E1.weighted_boot(sq_k3, w, gm)
        mse_k3_sp, _, b_k3_sp = E1.weighted_boot(sq_k3_sp, w, gm)

        rmse_of = lambda p: round(max(E1.weighted_boot(sq(p), w, gm)[0], 0.0) ** 0.5, 4)  # noqa: E731
        bias_of = lambda p: round(E1.weighted_boot(p - y_bn, w, gm)[0], 4)  # noqa: E731

        # Matched-G Clopper-Pearson 95% lower-limit verdict comparison on this layer (aim=5 vs aim=n)
        lo_p, hi_p = ds["lo"][sel_ix, aim_n - 1], ds["hi"][sel_ix, aim_n - 1]
        w5_cnt = b5_mat.sum(1).astype(int)
        wn_cnt = bn_mat.sum(1).astype(int)
        L_aim5 = np.minimum(np.maximum(lo_p, [E1.V3.R.lower(int(k), int(G_ep), 0.05) for k in w5_cnt]), np.maximum(hi_p, lo_p))
        L_aimN = np.minimum(np.maximum(lo_p, [E1.V3.R.lower(int(k), int(G_ep), 0.05) for k in wn_cnt]), np.maximum(hi_p, lo_p))
        v_aim5 = E1.V3.judge(vs[:, None], L_aim5[:, None], lo_p[:, None], hi_p[:, None])[:, 0]
        v_aimN = E1.V3.judge(vs[:, None], L_aimN[:, None], lo_p[:, None], hi_p[:, None])[:, 0]
        v_bt_N = E1.V3.judge(cal_bt[:, None], L_aimN[:, None], lo_p[:, None], hi_p[:, None])[:, 0]
        top_aim5 = np.array([1.0 - E1.V3.R.lower(int(G_ep - k), int(G_ep), 0.05) for k in w5_cnt])
        top_aimN = np.array([1.0 - E1.V3.R.lower(int(G_ep - k), int(G_ep), 0.05) for k in wn_cnt])
        sus_aim5 = int(((vs > top_aim5 + 0.02) & (vs <= hi_p + 0.005) & (hi_p - lo_p > 1e-4)).sum())
        sus_aimN = int(((vs > top_aimN + 0.02) & (vs <= hi_p + 0.005) & (hi_p - lo_p > 1e-4)).sum())

        if aim_n < 5:
            matched_wrong_aim5[f"P{aim_n}"] = int((v_aim5 == 1).sum())
            matched_wrong_aimN[f"P{aim_n}"] = int((v_aimN == 1).sum())
            matched_wrong_after_btree[f"P{aim_n}"] = int((v_bt_N == 1).sum())

        rmses = {
            "shown_80ms": round(max(mse0, 0.0) ** 0.5, 4),
            "clean_m0_top32_W45": rmse_of(p0_w45),
            "clean_m0_top32_W5": rmse_of(p0_w5),
            "diverse_m0_top128_W45": rmse_of(p0_div_w45),
            "1cand_m1_raw": rmse_of(raw_1c_m1),
            "1cand_m2_raw": rmse_of(raw_1c_m2),
            "1cand_m4_raw": rmse_of(raw_1c_m4),
            f"1cand_m{d_ev}_raw": rmse_of(raw_1c_md),
            f"1cand_m{d_ev}_W5_external": rmse_of(w5_1c_md),
            f"1cand_m{d_ev}_v3cal": round(max(mse_1c, 0.0) ** 0.5, 4),
            f"Btree_K3_m{d_ev}_raw": rmse_of(raw_k3_md),
            f"Btree_K3_m{d_ev}_v3cal": round(max(mse_k3, 0.0) ** 0.5, 4),
            f"Btree_K3_m{d_ev}_split16_v3cal": rmse_of(cal_k3_split),
            f"Btree_v3chosen_m{d_ev}_v3cal": round(max(mse_bt, 0.0) ** 0.5, 4),
        }
        if cal_exp1_T is not None:
            rmses[f"exp1_K1eq2_tree_m{min(d_ev, 6)}_unclamped_v3cal"] = rmse_of(cal_exp1_T)

        out["by_layer"][f"P{aim_n}"] = {
            "states": int(len(sel_ix)),
            "mean_B_aimN_minus_B_aim5_and_se": [round(aim_mean, 4), round(aim_se, 4)],
            "mean_B_aim5_minus_run15_aim5_and_se": [round(b5_vs_r5, 4), round(b5_vs_r5_se, 4)],
            "run15_aimN_breakdown": r15_aim_info,
            "aim_var_over_mse0": round(float(var_aim / max(mse0, 1e-9)), 4) if aim_n < 5 else 0.0,
            "aim_var_over_mse_aim5": round(float(var_aim / max(mse_aim5, 1e-9)), 4) if aim_n < 5 else 0.0,
            "bias_vs_B_aimN": {
                "shown_80ms": bias_of(vs),
                f"1cand_m{d_ev}_raw": bias_of(raw_1c_md),
                f"1cand_m{d_ev}_v3cal": bias_of(cal_1c_md),
                f"Btree_K3_m{d_ev}_split16_v3cal": bias_of(cal_k3_split),
                f"Btree_v3chosen_m{d_ev}_v3cal": bias_of(cal_bt),
            },
            "rmse_vs_B_aimN": rmses,
            "mse_cut_shares_of_mse0": {
                "S_1cand_raw": round(1.0 - E1.weighted_boot(sq(raw_1c_md), w, gm)[0] / max(mse0, 1e-9), 4),
                "S_1cand_v3cal": round(1.0 - mse_1c / max(mse0, 1e-9), 4),
                "S_1cand_v3cal_se": round(float(np.std(1.0 - b_1c / np.maximum(b_mse0, 1e-9))), 4),
                "S_Btree_K3_v3cal": round(1.0 - mse_k3 / max(mse0, 1e-9), 4),
                "S_Btree_K3_split16_v3cal": round(1.0 - mse_k3_sp / max(mse0, 1e-9), 4),
                "S_Btree_v3chosen_v3cal": round(1.0 - mse_bt / max(mse0, 1e-9), 4),
                "S_Btree_v3chosen_se": round(float(np.std(1.0 - b_bt / np.maximum(b_mse0, 1e-9))), 4),
                "S_residual": round(mse_bt / max(mse0, 1e-9), 4),
            },
            "matched_G_verdicts_on_undecided_states": {
                "wrong_under_L_aim5": int((v_aim5 == 1).sum()),
                "wrong_under_L_aimN": int((v_aimN == 1).sum()),
                "newly_wrong_aimN_not_aim5": int(((v_aimN == 1) & (v_aim5 != 1)).sum()),
                "wrong_aim5_not_aimN": int(((v_aim5 == 1) & (v_aimN != 1)).sum()),
                "wrong_after_Btree_under_L_aimN": int((v_bt_N == 1).sum()),
                "high_side_suspects_aim5_vs_aimN": [sus_aim5, sus_aimN],
            },
        }
        pool_sq0.append(sq0)
        pool_sq_1c.append(sq_1c)
        pool_sq_bt.append(sq_bt)
        pool_sq_k3.append(sq_k3)
        pool_sq_k3_sp.append(sq_k3_sp)
        pool_sq_bt_sp.append(sq_bt_sp)
        pool_w.append(w)
        pool_g.append(gm)

    pred_5layer = np.maximum.accumulate(np.clip(pred_5layer, 0.0, 1.0)[:, ::-1], axis=1)[:, ::-1]
    pred_5layer = np.minimum.accumulate(np.clip(pred_5layer, ds["lo_disp"], ds["hi_disp"]), axis=1)
    pred_5layer = np.clip(pred_5layer, ds["lo_disp"], ds["hi_disp"])
    assert (pred_5layer <= ds["hi_disp"] + 1e-12).all() and (pred_5layer >= ds["lo_disp"] - 1e-12).all()
    k_off_before = ds["k"]
    k_off_after = E1.V3.judge(pred_5layer, ds["L"], ds["lo"], ds["hi"])
    d2_0 = np.floor(ds["v"] * 100.0 + 0.5) / 100.0
    d2_1 = np.floor(pred_5layer * 100.0 + 0.5) / 100.0
    new_upper_viol = int((((d2_1 - 0.005) > ds["hi"] + 1e-6) & ~((d2_0 - 0.005) > ds["hi"] + 1e-6)).sum())

    all_sq0, all_sq1c = np.concatenate(pool_sq0), np.concatenate(pool_sq_1c)
    all_sqbt, all_sqk3 = np.concatenate(pool_sq_bt), np.concatenate(pool_sq_k3)
    all_sqk3_sp, all_sqbt_sp = np.concatenate(pool_sq_k3_sp), np.concatenate(pool_sq_bt_sp)
    all_w, all_g = np.concatenate(pool_w), np.concatenate(pool_g)

    m0, _, b0 = E1.weighted_boot(all_sq0, all_w, all_g)
    m1c, _, b1c = E1.weighted_boot(all_sq1c, all_w, all_g)
    mbt, _, bbt = E1.weighted_boot(all_sqbt, all_w, all_g)
    mk3, _, bk3 = E1.weighted_boot(all_sqk3, all_w, all_g)
    mk3_sp, _, bk3_sp = E1.weighted_boot(all_sqk3_sp, all_w, all_g)
    mbt_sp, _, bbt_sp = E1.weighted_boot(all_sqbt_sp, all_w, all_g)

    s_1c = 1.0 - m1c / max(m0, 1e-9)
    s_1c_se = float(np.std(1.0 - b1c / np.maximum(b0, 1e-9)))
    s_bt = 1.0 - mbt / max(m0, 1e-9)
    s_bt_se = float(np.std(1.0 - bbt / np.maximum(b0, 1e-9)))
    s_k3 = 1.0 - mk3 / max(m0, 1e-9)
    s_k3_se = float(np.std(1.0 - bk3 / np.maximum(b0, 1e-9)))
    s_k3_sp = 1.0 - mk3_sp / max(m0, 1e-9)
    s_k3_sp_se = float(np.std(1.0 - bk3_sp / np.maximum(b0, 1e-9)))
    s_bt_sp = 1.0 - mbt_sp / max(m0, 1e-9)
    s_bt_sp_se = float(np.std(1.0 - bbt_sp / np.maximum(b0, 1e-9)))

    d_multi_k3, se_multi_k3, _ = E1.weighted_boot(all_sq1c - all_sqk3, all_w, all_g)
    delta_s_k3 = d_multi_k3 / max(m0, 1e-9)
    z_multi_k3 = d_multi_k3 / max(se_multi_k3, 1e-12)
    d_multi_k3_sp, se_multi_k3_sp, _ = E1.weighted_boot(all_sq1c - all_sqk3_sp, all_w, all_g)
    delta_s_k3_sp = d_multi_k3_sp / max(m0, 1e-9)
    z_multi_k3_sp = d_multi_k3_sp / max(se_multi_k3_sp, 1e-12)

    w_all, g_all = ds["s"]["w"], ds["s"]["game"]
    wrong_pct_0, wrong_se_0, bw0 = E1.weighted_boot((k_off_before == 1).any(1).astype(np.float64), w_all, g_all)
    wrong_pct_1, wrong_se_1, bw1 = E1.weighted_boot((k_off_after == 1).any(1).astype(np.float64), w_all, g_all)

    newly_wrong_aim = sum(
        out["by_layer"][f"P{n}"]["matched_G_verdicts_on_undecided_states"]["newly_wrong_aimN_not_aim5"]
        for n in (2, 3, 4)
    )
    max_aim_gap = max(aim_gaps) if aim_gaps else 0.0
    max_aim_z = max(aim_z) if aim_z else 0.0

    th = THRESHOLDS_FIXED_BEFOREHAND
    out["pooled_P2_to_P5"] = {
        "rmse_shown_80ms": round(max(m0, 0.0) ** 0.5, 4),
        "rmse_1cand_v3cal": round(max(m1c, 0.0) ** 0.5, 4),
        "rmse_Btree_K3_v3cal": round(max(mk3, 0.0) ** 0.5, 4),
        "rmse_Btree_K3_split16_v3cal": round(max(mk3_sp, 0.0) ** 0.5, 4),
        "rmse_Btree_v3chosen_v3cal": round(max(mbt, 0.0) ** 0.5, 4),
        "S_1cand_v3cal_and_se": [round(s_1c, 4), round(s_1c_se, 4)],
        "S_Btree_K3_v3cal_and_se": [round(s_k3, 4), round(s_k3_se, 4)],
        "S_Btree_K3_split16_v3cal_and_se": [round(s_k3_sp, 4), round(s_k3_sp_se, 4)],
        "S_Btree_v3chosen_split16_and_se": [round(s_bt_sp, 4), round(s_bt_sp_se, 4)],
        "deciding_S_tree6": round(s_bt, 4),
        "deciding_S_tree6_se": round(s_bt_se, 4),
        "S_residual": round(1.0 - s_bt, 4),
        "delta_S_K3_over_1cand_and_z": [round(delta_s_k3, 4), round(z_multi_k3, 2)],
        "delta_S_K3_split16_over_1cand_and_z": [round(delta_s_k3_sp, 4), round(z_multi_k3_sp, 2)],
        "max_mean_aim_gap_P2_to_P4_and_z": [round(max_aim_gap, 4), round(max_aim_z, 2)],
        "matched_G_wrong_counts_P2_to_P4": {
            "under_aim5": matched_wrong_aim5,
            "under_aimN": matched_wrong_aimN,
            "after_Btree_under_aimN": matched_wrong_after_btree,
            "newly_uncovered_by_aimN_total": int(newly_wrong_aim),
        },
        "official_1600_state_wrong_pct_before_after": [
            [round(100.0 * wrong_pct_0, 2), round(100.0 * wrong_se_0, 2)],
            [round(100.0 * wrong_pct_1, 2), round(100.0 * wrong_se_1, 2)],
            round(100.0 * float(np.std(bw1 - bw0)), 2),
        ],
        "new_proof_upper_violations_1600_states": new_upper_viol,
        "decisions": {
            "full_search_only_pass_start_exp2_only": bool(s_bt >= th["S_tree6_full_search_only_pass_for_exp2"] and new_upper_viol == 0),
            "component_pass_start_exp2_and_retrain": bool(
                th["S_tree6_component_pass_plus_retrain"] <= s_bt < th["S_tree6_full_search_only_pass_for_exp2"] and new_upper_viol == 0
            ),
            "trigger_exp4_exp5_leaf_retrain": bool((1.0 - s_bt) > th["S_residual_trigger_retrain"]),
            "keep_multi_cand_over_1cand": bool(
                delta_s_k3 >= th["delta_S_multi_cand_over_1cand_min"] and z_multi_k3 > th["multi_cand_paired_se_min"]
            ),
            "require_per_aim_games_in_v5": bool(
                (max_aim_gap >= th["aim_mean_gap_protocol_flag"] and max_aim_z > th["aim_gap_paired_se_min"])
                or newly_wrong_aim >= th["aim_newly_wrong_states_flag"]
            ),
        },
    }
    return out


def tiny():
    _ = load_clean_dataset("v3")
    ds = load_clean_dataset("v4")
    TR = E1.TreeRunner()
    sub = ds["undec_tall"][ds["undec_layer"][ds["undec_tall"], 3]][:4]
    r, h, g, w = ds["rows"][sub], ds["hold"][sub], ds["bag"][sub], ds["win"][sub]
    tr = clean_tree_rollout(TR, r, h, g, w, 4, L=8, depth=4, seed=19)
    p1 = select_tree_answer(tr, 1, 3, 4)
    p3 = select_tree_answer(tr, 3, 3, 4, delta=0.005)
    p3s = select_tree_answer(tr, 3, 2, 4, delta=0.005, split_lines=True)
    seq = E1.make_crn_sequences(g, w, 4, 919)
    ep = np.repeat(np.arange(len(sub)), 4)
    b5 = (E1.play_crn_arm(TR, r[ep], h[ep], g[ep], 5, seq, E1.B_CFG, 1).reshape(len(sub), 4) >= 4).mean(1)
    b4 = (E1.play_crn_arm(TR, r[ep], h[ep], g[ep], 4, seq, E1.B_CFG, 2).reshape(len(sub), 4) >= 4).mean(1)
    m6_fast.check()
    assert np.isfinite(p1).all() and np.isfinite(p3).all() and np.isfinite(p3s).all()
    assert (ds["hi_disp"][sub, 3] == 1.0).all(), "uncertified v4 hi_disp must be 1.0, not v_shown"
    print("tiny check ok:", {
        "exp1_hi_disp_eq_v_share_v4": ds["exp1_hi_disp_eq_v_share"],
        "1cand_m4": np.round(p1, 4).tolist(),
        "Btree_K3_m4": np.round(p3, 4).tolist(),
        "B_aim5_vs_aim4_P4": [np.round(b5, 3).tolist(), np.round(b4, 3).tolist()],
    }, flush=True)


def main():
    if len(ORIG_ARGV) < 2 or ORIG_ARGV[1] not in ("run", "score", "tiny"):
        print(__doc__)
        sys.exit(1)
    mode = ORIG_ARGV[1]
    if mode in ("run", "tiny"):
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(E1.cli_opt("--gpu-gb", 4.0 if mode == "run" else 2.8) / total_gb, 0.95))
        torch.set_num_threads(1)

    if mode == "tiny":
        tiny()
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    stop_path = os.path.join(OUT_DIR, "STOP")

    if mode == "run":
        try:
            E1.check_stop(stop_path)
            E1.atomic_json(os.path.join(OUT_DIR, "exp1b-thresholds.json"), THRESHOLDS_FIXED_BEFOREHAND)
            ds_v3, ds_v4 = load_clean_dataset("v3"), load_clean_dataset("v4")
            has_e1 = (load_exp1_games_if_complete(ds_v3) is not None) and (load_exp1_games_if_complete(ds_v4) is not None)
            g_v3 = E1.cli_opt("--v3-games", 64 if has_e1 else 48)
            g_v4 = E1.cli_opt("--v4-games", 160 if has_e1 else 80)
            L_lines = E1.cli_opt("--lines", 32)
            chunk_sz = E1.cli_opt("--chunk", 64)
            TR = E1.TreeRunner(stop_path=stop_path)
            t_start = time.time()
            for ds in (ds_v3, ds_v4):
                run_trees(TR, ds, L_lines, chunk_sz)
            run_games_for_dataset(TR, ds_v3, g_v3, chunk_sz, with_r15_aim=False)
            run_games_for_dataset(TR, ds_v4, g_v4, chunk_sz, with_r15_aim=True)
        except E1.Stopped as exc:
            print(str(exc), flush=True)
            sys.exit(3)
        print(json.dumps({"status": "EXP1B RUN COMPLETE", "minutes": round((time.time() - t_start) / 60.0, 2)}), flush=True)
        return

    ds_v3, ds_v4 = load_clean_dataset("v3"), load_clean_dataset("v4")
    trees_v3 = {n: dict(np.load(os.path.join(OUT_DIR, f"v3-tree-P{n}.npz"))) for n in (2, 3, 4, 5)}
    trees_v4 = {n: dict(np.load(os.path.join(OUT_DIR, f"v4-tree-P{n}.npz"))) for n in (2, 3, 4, 5)}
    games_v3 = dict(np.load(os.path.join(OUT_DIR, "v3-games.npz")))
    games_v4 = dict(np.load(os.path.join(OUT_DIR, "v4-games.npz")))

    v3_cfg = fit_v3_calibration(ds_v3, trees_v3, games_v3)
    res_v3 = eval_dataset(ds_v3, trees_v3, games_v3, v3_cfg)
    res_v4 = eval_dataset(ds_v4, trees_v4, games_v4, v3_cfg)
    report = {
        "thresholds_fixed_beforehand": THRESHOLDS_FIXED_BEFOREHAND,
        "v3_fitted_calibration": v3_cfg,
        "datasets": {"v3_in_sample_fit": res_v3, "v4_out_of_sample_gate": res_v4},
    }
    out_f = os.path.join(OUT_DIR, "exp1b-clean-gate.json")
    E1.atomic_json(out_f, report)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
