"""E1 robustness check 2 (real-queue MC) + combiner for the E1 robustness checks (2026-12-15).

Usage:
  run      <venv python> e1_robustness_realqueue.py run <model.pt> <out.json> [--seed 20261215] [--episodes 32] [--cap 300]
               [--chunks 4] [--threads 6] [--gpu-gb 1.5] [--block-states 40000] [--boot 1000]
               [--ckpt-dir benchmarks/results/m2/e1-robust-ckpt-check2] [--e1-ckpt-dir benchmarks/results/m2/e1-ckpt]
  combine  <venv python> e1_robustness_realqueue.py combine <check1.json> <check2.json> <check3.json> <out.json>

Check 2 (real-queue mode), b8d1 only, seed-0 model, the SAME 346 real E1 starts (selection reproduced with E1's seed):
  root value: unchanged E1 definition (window = cur + real next[0], later draws only through the leaf net).
  MC: draws are FORCED to the REAL recorded queue of the round from the start's current piece onward, for as many
      pieces as the replay holds (cur + next[0..4] of the start, then every later state's queue of the same round,
      aligned by the hold rule: a hold into an empty hold consumes one extra draw; alignment checked on every line),
      then random from the 7-bag state. A forced prefix is cut at the first piece that is inconsistent with the bag
      state (counted; expected 0).
  default mode: E1's own b8d1 per-start results (checkpoints in --e1-ckpt-dir) are reused, not rerun; this run's root
      values on the same starts are compared with E1's stored ones as a harness check.
  statistics: identical to E1 (stratified by height bucket x hold class, game-cluster bootstrap with E1's rng), plus the
      paired difference played(real queue) - played(default).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
HBUCKETS = [(0, 2), (3, 5), (6, 9), (10, 20)]
HOLDCLS = ["empty", "T", "other"]
TARGETS = (1, 2, 3, 4, 5)
PIECES = "ijlostz"


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def ci_pair(boot):
    boot = np.asarray(boot, np.float64)
    boot = boot[np.isfinite(boot)]
    return [r4(np.percentile(boot, 2.5)), r4(np.percentile(boot, 97.5))] if len(boot) > 10 else None


# ======================================================================================================== combine
def gate_summary(res, label):
    """Extract the D1 gate view from an e1_root_value_vs_mc.py-style result block for one config."""
    real = res["real"]["means"]
    out = {"label": label, "layers": {}}
    all_pass = True
    for n in TARGETS:
        ov = real["overall"][f"P{n}"]["gap"]
        hb = {f"h{a}-{b}": real[f"h{a}-{b}"][f"P{n}"]["gap"] for (a, b) in HBUCKETS}
        fail_pt = [k for k, v in hb.items() if abs(v["est"]) > 0.03]
        ci_out = [k for k, v in hb.items() if v["ci95"] and (v["ci95"][0] > 0.03 or v["ci95"][1] < -0.03)]
        p_ok = abs(ov["est"]) <= 0.01
        lay = {"mean_signed_gap": ov["est"], "ci95_game_cluster": ov["ci95"], "overall_pass_point": p_ok,
               "overall_ci_inside_0.01": bool(ov["ci95"] and -0.01 <= ov["ci95"][0] and ov["ci95"][1] <= 0.01),
               "root": real["overall"][f"P{n}"]["root"]["est"], "played": real["overall"][f"P{n}"]["played"]["est"],
               "height_bucket_gap": {k: {"est": v["est"], "ci95": v["ci95"]} for k, v in hb.items()},
               "height_buckets_fail_point": fail_pt, "height_buckets_ci_outside_0.03": ci_out}
        all_pass &= p_ok and not fail_pt
        out["layers"][f"P{n}"] = lay
    out["gate_pass_point_estimates"] = bool(all_pass)
    out["gate_note"] = "pass = |overall mean gap| <= 0.01 for every P_n AND |height-bucket mean gap| <= 0.03 for every bucket and P_n (point estimates, as in E1)"
    return out


def combine(p1, p2, p3, outp):
    j1, j2, j3 = (json.load(open(p, encoding="utf-8")) for p in (p1, p2, p3))
    e1 = json.load(open(os.path.join(ROOT, "benchmarks", "results", "e1-root-value-vs-mc-20261215.json"), encoding="utf-8"))
    out = {"date": "2026-12-15", "config": "b8d1 (beam 8, cur + next[0] known), 32 episodes per start and P_n, cap 300",
           "gate": "plan D1: |mean signed gap root - played| <= 0.01 per layer P_n (real states, overall), <= 0.03 per height bucket",
           "sources": {"e1_reference": "benchmarks/results/e1-root-value-vs-mc-20261215.json",
                       "check1": os.path.relpath(p1, ROOT), "check2": os.path.relpath(p2, ROOT), "check3": os.path.relpath(p3, ROOT)},
           "e1_reference_seed0_default": gate_summary(e1["results"]["b8d1"], "E1 seed-0 model, default mode (reference)"),
           "checks": {}}
    c1 = j1["results"].get("b8d1", {})
    out["checks"]["1_seed1_model"] = (gate_summary(c1, "seed-1 model, same E1 real states, default mode") | {
        "start_signature": j1["config"]["start_signature"], "same_starts_as_e1": j1["config"]["start_signature"] == e1["config"]["start_signature"],
        "pool_high_gap": {f"P{n}": c1["pool_high"][f"P{n}"]["gap"]["est"] for n in TARGETS},
        "pool_easy_gap": {f"P{n}": c1["pool_easy"][f"P{n}"]["gap"]["est"] for n in TARGETS},
        "same_first_move_as_decide": c1["same_first_move_as_decide"], "minutes": j1.get("minutes")}) if "real" in c1 else {"missing": True}
    out["checks"]["2_real_queue"] = j2.get("summary", {"missing": True})
    c3 = j3["results"].get("b8d1", {})
    out["checks"]["3_fresh_sample"] = (gate_summary(c3, "seed-0 model, new stratified selection (seed 20261216), default mode") | {
        "start_signature": j3["config"]["start_signature"], "selection_seed": j3["config"]["seed"], "cells": j3["cells"],
        "overlap_with_e1_states": overlap_count(e1["config"]["seed"], j3["config"]["seed"]),
        "pool_high_gap": {f"P{n}": c3["pool_high"][f"P{n}"]["gap"]["est"] for n in TARGETS},
        "pool_easy_gap": {f"P{n}": c3["pool_easy"][f"P{n}"]["gap"]["est"] for n in TARGETS},
        "minutes": j3.get("minutes")}) if "real" in c3 else {"missing": True}
    json.dump(out, open(outp, "w", encoding="utf-8"), indent=1)
    print("written", outp)


def overlap_count(seed_a, seed_b, per_cell=32):
    """Number of real states picked by both selections (E1 selection code reproduced; CPU only, no model)."""
    gid, G, R, HD = {}, [], [], []
    train = set()
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        g = gid.setdefault(e["id"], len(gid))
        if e.get("split") == "train":
            train.add(g)
        rws = list(e["rows"])
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        legal = len(rws) <= 20 and all(0 <= v < 1023 for v in rws)
        G.append(g)
        R.append((rws + [0] * (20 - len(rws))) if legal else [-1] * 20)
        HD.append(7 if e["hold"] is None else PIECES.index(e["hold"]))
    n_games = len(gid)
    del gid
    G, R, HD = np.array(G), np.array(R, np.int64), np.array(HD)
    excl = np.zeros(n_games, bool)
    excl[list(train)] = True
    L = np.nonzero((R[:, 0] >= 0) & ~excl[G])[0]
    occ = (R[L][:, :, None] >> np.arange(10)) & 1
    h = (occ * np.arange(1, 21)[None, :, None]).max(1)
    hb = np.digitize(h.min(1), [3, 6, 10])
    hc = np.where(HD[L] == 7, 0, np.where(HD[L] == 5, 1, 2))
    cell = hb * 3 + hc
    sel = []
    for s in (seed_a, seed_b):
        rng = np.random.default_rng(s)
        p = []
        for c in range(12):
            cand = np.nonzero(cell == c)[0]
            p.append(np.sort(rng.choice(cand, min(per_cell, len(cand)), replace=False)))
        sel.append(np.concatenate(p))
    both = np.intersect1d(L[sel[0]], L[sel[1]])
    per = {f"h{a}-{b}_{cn}": int(np.isin(L[sel[1]][cell[sel[1]] == j * 3 + c], both).sum())
           for j, (a, b) in enumerate(HBUCKETS) for c, cn in enumerate(HOLDCLS)}
    return {"total": int(len(both)), "of": int(len(sel[1])), "per_cell": per}


# ======================================================================================================== run
def run(argv):
    MODEL, OUTJ = argv[0], argv[1]
    A = argv[2:]

    def opt(name, default):
        return type(default)(A[A.index(name) + 1]) if name in A else default

    SEED, EPIS, CAP = opt("--seed", 20261215), opt("--episodes", 32), opt("--cap", 300)
    NCHUNK, THREADS, GPU_GB = opt("--chunks", 4), opt("--threads", 6), opt("--gpu-gb", 1.5)
    BLOCK, NBOOT = opt("--block-states", 40000), opt("--boot", 1000)
    CKPT = opt("--ckpt-dir", os.path.join(M2, "e1-robust-ckpt-check2"))
    E1CK = opt("--e1-ckpt-dir", os.path.join(M2, "e1-ckpt"))
    os.makedirs(CKPT, exist_ok=True)
    t_start = time.time()

    def log(*a):
        print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)

    # import the unchanged E1 script as a module (its trailing `try: main()` is not executed)
    path = os.path.join(HERE, "e1_root_value_vs_mc.py")
    src = open(path, encoding="utf-8").read()
    cut = src.rindex("\ntry:\n    main()")
    E1 = types.ModuleType("e1_root_value_vs_mc")
    E1.__file__ = path
    old = sys.argv
    sys.argv = [path, MODEL, OUTJ, "--configs", "8:1", "--threads", str(THREADS), "--gpu-gb", str(GPU_GB),
                "--block-states", str(BLOCK), "--seed", str(SEED), "--ckpt-dir", CKPT]
    try:
        exec(compile(src[:cut], path, "exec"), E1.__dict__)
    finally:
        sys.argv = old
    DP, FS2, torch = E1.DP, E1.FS2, E1.torch
    MAXN, HOLD_EMPTY = 5, 7
    beam, depth = 8, 1
    try:
        sd = torch.load(MODEL, map_location=DP.dev)
        model = DP.MLP(sd["net.0.weight"].shape[1]).to(DP.dev)
        model.load_state_dict(sd)
        model.eval()

        # ---- E1 real starts, selection reproduced exactly (same code as E1 main) ----
        rng = np.random.default_rng(SEED)
        D = E1.load_real()
        L = np.nonzero(D["ok"])[0]
        mnh = DP.heights_np(D["R"][L]).min(1)
        hb = np.digitize(mnh, [3, 6, 10])
        hc = np.where(D["HD"][L] == HOLD_EMPTY, 0, np.where(D["HD"][L] == E1.TIDX, 1, 2))
        cellL = hb * 3 + hc
        pop = np.bincount(cellL, minlength=12)
        picks = []
        for j in range(4):
            for c in range(3):
                cand = np.nonzero(cellL == j * 3 + c)[0]
                picks.append(np.sort(rng.choice(cand, min(32, len(cand)), replace=False)))
        P = np.concatenate(picks)
        Sr = len(P)
        rI = L[P]
        real = dict(rows=D["R"][rI], hold=D["HD"][rI], bag0=D["BR"][rI] | (1 << D["CUR"][rI]),
                    win=np.concatenate([D["CUR"][rI][:, None], D["NX"][rI]], 1), cell=cellL[P], game=D["G"][rI], hb=hb[P], hc=hc[P])
        log("real starts", Sr)

        # ---- real queue per round (line order = file order; alignment checked) ----
        want = {int(x): k for k, x in enumerate(rI)}
        QLEN = CAP + 13
        forced = np.full((Sr, QLEN), -1, np.int64)
        qinfo = {"lines": 0, "align_fail_rounds": 0, "step2_hold_rule_mismatch": 0}
        cur_gid, Q, pos, prev, gid = None, None, 0, None, {}
        pending = []   # (start k, queue position) of selected lines in the current round

        def flush():
            for k, p in pending:
                q = Q[p:p + QLEN]
                forced[k, :len(q)] = [PIECES.index(ch) for ch in q]
            pending.clear()

        for n, line in enumerate(open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8")):
            e = json.loads(line)
            g = gid.setdefault(e["id"], len(gid))
            qinfo["lines"] += 1
            q6 = e["cur"] + e["next"]
            if g != cur_gid or prev is None or e["i"] != prev["i"] + 1:
                if Q is not None:
                    flush()
                cur_gid, Q, pos = g, q6, 0
            else:
                step = 2 if (prev["hold"] is None and prev["hold_used"]) else 1
                pos += step
                ov = Q[pos:pos + 6]
                if q6[:len(ov)] != ov:
                    qinfo["align_fail_rounds"] += 1
                    flush()
                    Q, pos = q6, 0
                else:
                    Q = Q[:pos] + q6 if len(Q) < pos + 6 else Q
            if n in want:
                pending.append((want[n], pos))
            prev = {"i": e["i"], "hold": e["hold"], "hold_used": e["hold_used"]}
        flush()
        del gid
        assert (forced[:, :2] == real["win"][:, :2]).all() and (forced[:, :6] == real["win"]).all()
        # bag consistency of the forced prefix (cut at the first inconsistent piece)
        cut_n = 0
        known = np.zeros(Sr, np.int64)
        for k in range(Sr):
            bag = int(real["bag0"][k])
            for t in range(QLEN):
                p = forced[k, t]
                if p < 0:
                    break
                if not (bag >> p) & 1:
                    forced[k, t:] = -1
                    cut_n += 1
                    break
                rest = bag & ~(1 << p)
                bag = 127 if rest == 0 else rest
            known[k] = int((forced[k] >= 0).sum())
        qinfo["bag_inconsistent_cut"] = cut_n
        qinfo["real_pieces_known_per_start"] = {"min": int(known.min()), "median": float(np.median(known)), "mean": r4(known.mean()),
                                                "max": int(known.max()), "share_ge_cap": r4((known >= CAP).mean())}
        log("queue info", qinfo)
        if "--dry" in A:
            return

        # ---- MC with the real queue, per chunk with checkpoints ----
        chunks = np.array_split(np.random.default_rng([SEED, 104]).permutation(Sr), NCHUNK)
        ROOTV, PLAY, DEAD, CAPN, PCS, RQUSED = (np.zeros((Sr, MAXN)) for _ in range(6))
        for ci, cidx in enumerate(chunks):
            fn = os.path.join(CKPT, f"e1rq-b8d1-s{SEED}-e{EPIS}-c{ci}of{NCHUNK}.npz")
            if os.path.exists(fn):
                z = np.load(fn)
                assert (z["idx"] == cidx).all()
                ROOTV[cidx], PLAY[cidx], DEAD[cidx], CAPN[cidx], PCS[cidx], RQUSED[cidx] = z["root"], z["played"], z["dead"], z["cap"], z["pieces"], z["rq_used"]
                log(f"chunk {ci} loaded")
                continue
            t0 = time.time()
            Sc = len(cidx)
            ep = np.tile(np.repeat(np.arange(Sc), EPIS), len(TARGETS))
            tgt = np.repeat(np.array(TARGETS), Sc * EPIS)
            seq, after = FS2.gen_seq_forced(real["bag0"][cidx][ep], forced[cidx][ep], QLEN, np.random.default_rng([SEED, 177, ci]))
            first_ep = np.arange(len(TARGETS) * Sc) * EPIS
            rr = np.zeros((len(first_ep), 40), np.uint16)
            rr[:, :20] = real["rows"][cidx][ep[first_ep]]
            hh = real["hold"][cidx][ep[first_ep]]
            remn = tgt[first_ep]
            sq, af = seq[first_ep, :depth + 1], after[first_ep, :depth + 1]
            has, chosen, val, lvl, hitd = E1.root_value(model, rr, hh, remn, sq, af, depth, beam)
            spins, pieces, end = DP.play_la(model, real["rows"][cidx][ep], real["hold"][cidx][ep], tgt, CAP, seq, after, depth, beam,
                                            DP.block_for(depth, beam))
            pl = np.stack([(spins[tgt == n] >= n).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            dd = np.stack([(end[tgt == n] == 2).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            cp = np.stack([(end[tgt == n] == 3).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            pc = np.stack([pieces[tgt == n].reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            # share of the episode's draws that came from the real queue (pieces placed + held extras ~ draws used)
            kn = known[cidx][ep]
            ru = np.stack([np.minimum(1.0, kn[tgt == n] / np.maximum(pieces[tgt == n], 1)).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            resh = lambda x: x.reshape(len(TARGETS), Sc).T  # noqa: E731
            mins = (time.time() - t0) / 60
            np.savez(fn, idx=cidx, root=resh(val), played=pl, dead=dd, cap=cp, pieces=pc, rq_used=ru, minutes=mins)
            ROOTV[cidx], PLAY[cidx], DEAD[cidx], CAPN[cidx], PCS[cidx], RQUSED[cidx] = resh(val), pl, dd, cp, pc, ru
            log(f"chunk {ci} ({Sc} starts) {mins:.1f} min; root {resh(val).mean(0).round(3)} played {pl.mean(0).round(3)}")

        # ---- default mode: E1's b8d1 per-start results (reused) ----
        S_all = Sr + 200
        e1chunks = np.array_split(np.random.default_rng([SEED, 4]).permutation(S_all), 6)
        R0, P0, D0, C0 = (np.zeros((S_all, MAXN)) for _ in range(4))
        for ci, cidx in enumerate(e1chunks):
            fs = [f for f in os.listdir(E1CK) if f.endswith(f"-b8d1-c{ci}of6.npz")]
            assert len(fs) == 1, fs
            z = np.load(os.path.join(E1CK, fs[0]))
            assert (z["idx"] == cidx).all()
            R0[cidx], P0[cidx], D0[cidx], C0[cidx] = z["root"], z["played"], z["dead"], z["cap"]
        R0, P0, D0, C0 = R0[:Sr], P0[:Sr], D0[:Sr], C0[:Sr]
        rdiff = np.abs(ROOTV - R0)
        harness = {"max_abs_root_diff_vs_e1": r4(rdiff.max()), "share_root_equal_2dec": r4((np.round(ROOTV, 2) == np.round(R0, 2)).mean()),
                   "mean_root_diff_vs_e1": r4((ROOTV - R0).mean())}
        log("harness", harness)

        # ---- statistics (E1's estimator, E1's bootstrap rng) ----
        st = FS2.Strat(real["cell"], real["game"], D["n_games"], pop, NBOOT, np.random.default_rng([SEED, 9]))
        sub = {"overall": np.ones(Sr, bool)}
        for j, (a, b) in enumerate(HBUCKETS):
            sub[f"h{a}-{b}"] = real["hb"] == j
        for c, cn in enumerate(HOLDCLS):
            sub[f"hold_{cn}"] = real["hc"] == c

        def means_of(rv, pv, dv, cv, extra=None):
            cols = [rv, pv, rv - pv, dv, cv] + ([] if extra is None else [extra])
            nm = ["root", "played", "gap", "dead_share", "cap_share"] + ([] if extra is None else ["played_minus_default"])
            K = len(nm)
            X = np.concatenate([np.stack([c[:, j] for c in cols], 1) for j in range(MAXN)], 1)
            out = {}
            for sname, sm in sub.items():
                pt, bt = st.est(X, sm)
                e = {"starts": int(sm.sum()), "games": int(len(np.unique(real["game"][sm])))}
                for j, n in enumerate(TARGETS):
                    e[f"P{n}"] = {k: {"est": r4(pt[j * K + q]), "ci95": ci_pair(bt[:, j * K + q])} for q, k in enumerate(nm)}
                out[sname] = e
            return out

        m_rq = means_of(ROOTV, PLAY, DEAD, CAPN, extra=PLAY - P0)
        m_df = means_of(R0, P0, D0, C0)
        # same root for both modes in the gap; also the gap with E1's stored (default) root, to isolate the MC change
        m_rq_e1root = means_of(R0, PLAY, DEAD, CAPN)
        summary = {}
        for mode, mm in (("real_queue", m_rq), ("default_random_after_window_reused_e1", m_df), ("real_queue_with_e1_root", m_rq_e1root)):
            summary[mode] = gate_summary({"real": {"means": mm}}, mode)
        summary["real_queue"]["played_minus_default"] = {
            f"P{n}": {s: m_rq[s][f"P{n}"]["played_minus_default"] for s in m_rq} for n in TARGETS}
        summary["real_queue"]["real_draw_share_of_episode_pieces_mean"] = {f"P{n}": r4(RQUSED[:, j].mean()) for j, n in enumerate(TARGETS)}
        summary["harness_root_vs_e1"] = harness
        summary["queue_info"] = qinfo
        result = {"config": {"model": os.path.relpath(MODEL, ROOT), "config": "b8d1", "seed": SEED, "episodes": EPIS, "cap": CAP,
                             "chunks": NCHUNK, "gpu_gb_cap": GPU_GB, "block_states": BLOCK, "boot": NBOOT,
                             "mc_real_queue": "draws forced to the round's recorded queue from the start's current piece for as many pieces "
                                              "as the replay holds, then random (7-bag)",
                             "default_mode": "E1 b8d1 per-start results reused from " + os.path.relpath(E1CK, ROOT)},
                  "starts": Sr, "summary": summary,
                  "means": {"real_queue": m_rq, "default": m_df}, "minutes": round((time.time() - t_start) / 60, 2)}
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
        log("real queue overall gap", {f"P{n}": m_rq["overall"][f"P{n}"]["gap"]["est"] for n in TARGETS})
        log("default overall gap", {f"P{n}": m_df["overall"][f"P{n}"]["gap"]["est"] for n in TARGETS})
        log("done")
    finally:
        for f in list(DP.TMP_ALL) + [DP.TMP_IN, DP.TMP_OUT, FS2.TMP_IN, FS2.TMP_OUT]:
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "overlap":
        print(json.dumps(overlap_count(int(sys.argv[2]), int(sys.argv[3]))))
    else:
        combine(*sys.argv[2:6])
