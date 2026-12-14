"""E1 (docs/DISPLAY_PLAN_20261215.md, milestone D1): is the ROOT VALUE of the runtime search close to the rate reached
when the SAME search policy plays from that root (Monte Carlo)?  Display definition A = "probability reached when
playing with this tool's search".

Usage: <venv python> e1_root_value_vs_mc.py <model.pt> <out.json> [--configs 8:1,8:3,16:5] [--per-cell 32]
           [--episodes 32] [--cap 300] [--threads 6] [--seed 20261215] [--gpu-gb 2.5] [--chunks 4] [--boot 1000]
           [--budget-min 200] [--ckpt-dir benchmarks/results/m2/e1-ckpt] [--block-states 100000]

Policy (imported unchanged from m5c_mc_lookahead_deep.py: decide / play_la, i.e. the m5c_mc_lookahead.py policy):
  config b{B}d{d}: the current piece and the next d pieces are known. Level 0 expands every successor of the current
  piece (incl. hold actions); levels 1..d keep a beam of B distinct states per root ranked by the step score; the score
  of a child is 1 if the target is reached on that line (T-spin count), else the net value P_remaining(child, bag set
  after the known draws). The first move of the best line at the DEEPEST level that still has a live line is played; a
  line that reaches the target inside the horizon stops the search at that level (score 1).
Root value (what the overlay would display), computed by root_value() below = the same search at the start state:
  value = max score over the lines at the deepest level that still has a live line (= the score of the line whose
  first move the policy plays). Unknown draws: there is NO explicit chance node anywhere in the search. Pieces inside
  the window are taken as known (the real queue); everything after the window enters only through the leaf net, which
  takes the bag set after the last known draw as input and was trained to output the expectation over later draws.
  This is exactly how the policy itself treats unknown draws. A dead root (no successor) has value 0. The chosen first
  move is checked against the imported decide() (share identical is reported).
MC: --episodes episodes per start and target n (1..5). The first d+1 draws of every episode are FORCED to the window
  the root value saw (real states: cur + real next[:d]; pool starts: a fixed random 6-piece window per start), later
  draws are random from the bag state (7-bag law). So for each start the root value and the played rate condition on
  the same information. Episode ends: target reached / dead end / --cap pieces (cap counts as failure).

Starts:
  real   benchmarks/results/m2/boards_full.jsonl, legal states, stratified min-height bucket (0-2,3-5,6-9,10-20) x hold
         class (empty/T/other), --per-cell per cell drawn from all legal states of the cell (real frequency);
         estimates are stratified (shares = real legal-state counts of the eligible rounds) with a game(round)-cluster
         bootstrap (Strat class imported from m5c_mc_fullstate_v2.py). Held-out: the v2 nets were trained only on
         synthetic pool boards; in addition every round that contains a state tagged split == "train" in the file
         (an older display-accuracy split) is excluded. Round ids are mapped to integers in memory and never written.
  pool_high / pool_easy  the 100 test-shape starts per group used by m5c2-mc-lookahead-deep-20261214.json (selection
         reproduced exactly, checked against its stored pred); bootstrap over starts. Hold empty, full bag.
Checkpoint / resume: one npz per (config, chunk of starts) in --ckpt-dir; a rerun with the same arguments loads them.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib
import json
import sys
import time
import types

import numpy as np

ARGS = sys.argv[1:]


def opt(name, default):
    return type(default)(ARGS[ARGS.index(name) + 1]) if name in ARGS else default


MODEL, OUTJ = ARGS[0], ARGS[1]
CONFIGS = [tuple(int(v) for v in x.split(":")) for x in opt("--configs", "8:1,8:3,16:5").split(",") if x]
PER_CELL, EPIS, CAP = opt("--per-cell", 32), opt("--episodes", 32), opt("--cap", 300)
THREADS, SEED, GPU_GB = opt("--threads", 6), opt("--seed", 20261215), opt("--gpu-gb", 2.5)
NCHUNK, NBOOT, BUDGET = opt("--chunks", 4), opt("--boot", 1000), opt("--budget-min", 200.0)
BLOCK_STATES = opt("--block-states", 100000)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
CKPT = opt("--ckpt-dir", os.path.join(M2, "e1-ckpt"))
os.makedirs(CKPT, exist_ok=True)
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


def import_script(fname, argv):
    """Import an existing benchmark script as a module WITHOUT running its main(): the source is executed up to its
    trailing `try: main()` block (the file itself is not modified)."""
    path = os.path.join(HERE, fname)
    src = open(path, encoding="utf-8").read()
    cut = src.rindex("\ntry:\n    main()")
    mod = types.ModuleType(fname[:-3])
    mod.__file__ = path
    old = sys.argv
    sys.argv = [path] + argv
    try:
        exec(compile(src[:cut], path, "exec"), mod.__dict__)
    finally:
        sys.argv = old
    return mod


# fullstate_v2 first (sets the per-process GPU memory cap), then the deep lookahead policy
FS2 = import_script("m5c_mc_fullstate_v2.py", [MODEL, OUTJ, "--gpu-gb", str(GPU_GB), "--threads", "1"])
DP = import_script("m5c_mc_lookahead_deep.py", [MODEL, OUTJ, "--threads", str(THREADS)])
import torch  # noqa: E402  (already imported by the modules)

torch.set_num_threads(1)
DP.BLOCK_STATES = BLOCK_STATES
dev = DP.dev
MAXN, HOLD_EMPTY, TARGETS, TIDX = 5, 7, (1, 2, 3, 4, 5), 5
PIECES = "ijlostz"
HBUCKETS = [(0, 2), (3, 5), (6, 9), (10, 20)]
HOLDCLS = ["empty", "T", "other"]


# ---------------- root value: the policy's decide() with the backed-up value recorded ----------------
def root_value(model, rows, hold, rem, seqs, afters, depth, beam):
    """Same steps as m5c_mc_lookahead_deep.decide() (helpers imported from it); additionally returns the value of the
    chosen line (= max score at the deepest level that still has a live line; 1 if a line hits the target; 0 dead)."""
    R = len(rows)
    f_rows, f_hold, f_root, f_rem, f_first = rows, hold, np.arange(R), rem, None
    choice = np.full(R, -1, np.int64)
    val = np.zeros(R, np.float64)
    lvl = np.full(R, -1, np.int64)
    done = np.zeros(R, bool)
    c0 = None
    for k in range(depth + 1):
        if len(f_root) == 0:
            break
        recs = np.zeros(len(f_root), DP.REC)
        recs["rows"], recs["hold"], recs["bag"] = f_rows, f_hold, 1 << seqs[f_root, k].astype(np.int64)
        owner, ch = DP.run_expand_fast(recs)
        tot = len(ch)
        if tot == 0:
            break
        root = f_root[owner]
        spin = ch["kind"] != 0
        crem = f_rem[owner] - spin.astype(np.int64)
        v = DP.value_t(model, ch, afters[root, k].astype(np.int64))
        score = np.where(crem <= 0, np.float32(1), v[np.arange(tot), np.clip(crem - 1, 0, MAXN - 1)]).astype(np.float32)
        if k == 0:
            c0 = (ch["rows"].copy(), ch["hold"].astype(np.int64), spin.copy(), ch["action"] != 1)
            first = np.arange(tot)
        else:
            first = f_first[owner]
        best = DP.group_argmax_sorted(root, score, R)
        upd = (best >= 0) & ~done
        choice[upd] = first[best[upd]]
        val[upd] = score[best[upd]]
        lvl[upd] = k
        hit = np.zeros(R, bool)
        hit[root[crem <= 0]] = True
        done |= hit
        if k == depth:
            break
        sub = np.nonzero(~done[root])[0]
        if len(sub) == 0:
            break
        bits = score[sub].astype(np.float32).view(np.uint32).astype(np.int64)
        comp = (root[sub].astype(np.int64) << 32) | (np.int64(0xFFFFFFFF) - bits)
        o = np.argsort(comp, kind="stable")
        sub, comp = sub[o], comp[o]
        key = DP.state_key(ch, sub, crem)
        dup = np.r_[False, (comp[1:] == comp[:-1]) & (key[1:] == key[:-1])]
        sub = sub[~dup]
        rs = root[sub]
        rank = np.arange(len(rs)) - np.searchsorted(rs, rs, side="left")
        keep = sub[rank < beam]
        f_rows, f_hold, f_root, f_rem, f_first = ch["rows"][keep], ch["hold"][keep].astype(np.int64), root[keep], crem[keep], first[keep]
    has = choice >= 0
    c = choice[has]
    chosen = (c0[0][c], c0[1][c]) if c0 is not None else None
    return has, chosen, val, lvl, done


# ---------------- starts ----------------
def load_real():
    gid_of, train_g, G, R, HD, CUR, BR, NX = {}, set(), [], [], [], [], [], []
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e["id"] not in gid_of:
            gid_of[e["id"]] = len(gid_of)
        g = gid_of[e["id"]]
        if e.get("split") == "train":
            train_g.add(g)
        rws = list(e["rows"])
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        legal = len(rws) <= 20 and all(0 <= v < 1023 for v in rws)
        G.append(g)
        R.append((rws + [0] * (20 - len(rws))) if legal else [-1] * 20)
        HD.append(HOLD_EMPTY if e["hold"] is None else PIECES.index(e["hold"]))
        CUR.append(PIECES.index(e["cur"]))
        BR.append(sum(1 << PIECES.index(c) for c in e["bag_rem"]))
        NX.append([PIECES.index(c) for c in e["next"]])
    n_games = len(gid_of)
    del gid_of  # only the integer index leaves this function
    G, R, HD, CUR, BR, NX = (np.array(a, np.int64) for a in (G, R, HD, CUR, BR, NX))
    excl = np.zeros(n_games, bool)
    excl[list(train_g)] = True
    ok = (R[:, 0] >= 0) & ~excl[G]
    return dict(G=G, R=R, HD=HD, CUR=CUR, BR=BR, NX=NX, ok=ok, n_games=n_games, n_excl_games=int(excl.sum()),
                n_lines=len(G), n_illegal=int((R[:, 0] < 0).sum()))


def deep_pool_starts(model):
    """The pool_high / pool_easy starts of m5c2-mc-lookahead-deep-20261214.json (selection of m5c_mc_lookahead.py ->
    200 -> 100). Only the rng calls are reproduced; boards.jsonl is read for its rows only (as the original does)."""
    rng = np.random.default_rng(20261214)
    reps = []
    for line in open(os.path.join(M2, "boards.jsonl"), encoding="utf-8"):
        rws = json.loads(line)["rows"]
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        if len(rws) > 20 or any(v < 0 or v >= 1023 for v in rws):
            continue
        reps.append(rws + [0] * (20 - len(rws)))
    nrep = len(np.unique(np.array(reps, np.int64), axis=0))
    del reps
    rng.choice(nrep, min(500, nrep), replace=False)
    root_np = np.load(os.path.join(M2, "m5b-pool-1000000-root.npy"))
    test_np = DP.is_test(root_np)
    mn = DP.heights_np(root_np).min(1)
    hi = np.sort(rng.choice(np.nonzero(test_np & (mn >= 8))[0], 500, replace=False))
    easy = np.sort(np.random.default_rng(1234).choice(np.nonzero(test_np)[0], 300, replace=False))
    sub_rng, pick_rng = np.random.default_rng(20261214 + 1), np.random.default_rng(20261214 + 2)
    sizes = {"replay": 500, "pool_high": 500, "selfplay_late": 500, "pool_easy": 300}
    deep = json.load(open(os.path.join(ROOT, "benchmarks", "results", "m5c2-mc-lookahead-deep-20261214.json"), encoding="utf-8"))
    out = {}
    for name, n in sizes.items():
        sub = np.sort(sub_rng.choice(n, 200, replace=False))
        pk = np.sort(pick_rng.choice(200, 100, replace=False))
        if name in ("pool_high", "pool_easy"):
            assert pk.tolist() == deep["per_start"][name]["start_index_in_reuse_list"], name
            rows = root_np[(hi if name == "pool_high" else easy)[sub[pk]]].astype(np.int64)
            pred = DP.value_np(model, rows, np.full(len(rows), HOLD_EMPTY), np.full(len(rows), 127))
            diff = float(np.abs(pred - np.array(deep["per_start"][name]["pred"])).max())
            ref = {t: deep["groups"][name]["configs"][t] for t in deep["groups"][name]["configs"] if not t.endswith("_reuse")}
            out[name] = (rows, diff, ref, {t: np.array(deep["per_start"][name][f"played_{t}"]) for t in ref})
    return out


# ---------------- statistics ----------------
r4 = FS2.r4
ci_pair = FS2.ci_pair


def boot_iid(n, nboot, rng):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=nboot).astype(np.float64)


def per_start_metrics(root, played, w, mult, sim):
    """MAE, 2-decimal agreement, share |gap| > 0.05, mean signed gap (weighted); point, bootstrap, noise-only reference."""
    def mets(w_, ev):
        g = root - ev
        sw = w_.sum()
        return np.array([(w_ * g).sum() / sw, (w_ * np.abs(g)).sum() / sw,
                         (w_ * (np.round(root, 2) == np.round(ev, 2))).sum() / sw,
                         (w_ * (np.abs(g) > 0.05)).sum() / sw])
    pt = mets(w, played)
    bt = np.array([mets(w * mult[b], played) for b in range(len(mult))])
    noise = np.mean(np.array([mets(w, sim[r]) for r in range(len(sim))]), 0)
    names = ["mean_signed_gap", "mae", "agree_2dec", "share_absgap_gt_0.05"]
    return {nm: {"est": r4(pt[q]), "ci95": ci_pair(bt[:, q]), "noise_only": r4(noise[q])} for q, nm in enumerate(names)}


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = DP.MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    rng = np.random.default_rng(SEED)

    # real states
    D = load_real()
    L = np.nonzero(D["ok"])[0]
    mnh = DP.heights_np(D["R"][L]).min(1)
    hb = np.digitize(mnh, [3, 6, 10])
    hc = np.where(D["HD"][L] == HOLD_EMPTY, 0, np.where(D["HD"][L] == TIDX, 1, 2))
    cellL = hb * 3 + hc
    pop = np.bincount(cellL, minlength=12)
    log("real states: lines", D["n_lines"], "illegal", D["n_illegal"], "games", D["n_games"], "excluded games (split=train)",
        D["n_excl_games"], "eligible legal states", len(L))
    picks, cells = [], {}
    for j, (a, b) in enumerate(HBUCKETS):
        for c, cn in enumerate(HOLDCLS):
            cand = np.nonzero(cellL == j * 3 + c)[0]
            sel = np.sort(rng.choice(cand, min(PER_CELL, len(cand)), replace=False))
            cells[f"h{a}-{b}_{cn}"] = {"legal_states": int(len(cand)), "picked": int(len(sel)), "picked_games": int(len(np.unique(D["G"][L[sel]])))}
            picks.append(sel)
    P = np.concatenate(picks)
    Sr = len(P)
    rI = L[P]
    real = dict(rows=D["R"][rI], hold=D["HD"][rI], bag0=D["BR"][rI] | (1 << D["CUR"][rI]),
                win=np.concatenate([D["CUR"][rI][:, None], D["NX"][rI]], 1), cell=cellL[P], game=D["G"][rI], hb=hb[P], hc=hc[P])
    # pool starts
    pools = deep_pool_starts(model)
    wrng = np.random.default_rng([SEED, 3])
    groups = [("real", real)]
    for name in ("pool_high", "pool_easy"):
        rows, diff, ref, refps = pools[name]
        n = len(rows)
        wseq, _ = FS2.gen_seq_forced(np.full(n, 127), np.full((n, 6), -1), 6, wrng)   # fixed window per start
        groups.append((name, dict(rows=rows, hold=np.full(n, HOLD_EMPTY), bag0=np.full(n, 127), win=wseq.astype(np.int64),
                                  pred_diff_vs_deep=diff, ref=ref, refps=refps)))
        log(name, "starts", n, "max |pred - deep pred|", round(diff, 5))
    # all starts in one table, split into chunks (fixed order)
    rows_all = np.concatenate([g["rows"] for _, g in groups]).astype(np.int64)
    hold_all = np.concatenate([g["hold"] for _, g in groups]).astype(np.int64)
    bag_all = np.concatenate([g["bag0"] for _, g in groups]).astype(np.int64)
    win_all = np.concatenate([g["win"] for _, g in groups]).astype(np.int64)
    gname = np.concatenate([np.full(len(g["rows"]), i) for i, (_, g) in enumerate(groups)])
    S = len(rows_all)
    sig = hashlib.sha256(np.concatenate([rows_all.ravel(), hold_all, bag_all, win_all.ravel(), [EPIS, CAP, SEED]]).tobytes()).hexdigest()[:16]
    chunks = np.array_split(np.random.default_rng([SEED, 4]).permutation(S), NCHUNK)
    log("starts", S, "signature", sig, "chunks", [len(c) for c in chunks])

    result = {"config": {"model": os.path.relpath(MODEL, ROOT), "configs": [f"b{b}d{d}" for b, d in CONFIGS], "per_cell": PER_CELL,
                         "episodes": EPIS, "cap": CAP, "seed": SEED, "threads": THREADS, "gpu_gb_cap": GPU_GB, "boot": NBOOT,
                         "start_signature": sig,
                         "definition": {
                             "root_value": "max over the root's lines of the backed-up search score = score of the line whose first move "
                                           "the policy plays (deepest level that still has a live line); score = 1 if the line reaches "
                                           "the target n inside the window, else net P_remaining(leaf, bag set after the known draws); "
                                           "dead root = 0. No explicit chance node: draws inside the window are known (real queue / fixed "
                                           "window), later draws only through the leaf net (expectation by training). Same as the policy.",
                             "mc": "same policy (imported decide/play_la of m5c_mc_lookahead_deep.py) from the start; first d+1 draws "
                                   "forced to the root's window, later draws random (7-bag law); success = n T-spins before a dead "
                                   "end or the piece cap",
                             "gap": "root_value - played (positive = display too high)",
                             "noise_only": "same metric with played ~ Binomial(episodes, root_value)/episodes (a perfectly calibrated "
                                           "root value)",
                             "gate": "plan D1: |mean gap| <= 0.01 per layer P_n (overall), <= 0.03 per bucket"},
                         "held_out": "v2 nets were trained only on synthetic pool boards; additionally rounds containing any state "
                                     "tagged split=train in boards_full.jsonl are excluded; round ids are never written"},
              "source": {k: D[k] for k in ("n_lines", "n_illegal", "n_games", "n_excl_games")} | {"eligible_legal_states": int(len(L))},
              "cells": cells, "pool_check": {}, "results": {}, "timing": {}, "skipped": []}
    for name, g in groups[1:]:
        result["pool_check"][name] = {"starts": int(len(g["rows"])), "max_abs_pred_vs_deep": round(g["pred_diff_vs_deep"], 5)}
    st = FS2.Strat(real["cell"], real["game"], D["n_games"], pop, NBOOT, np.random.default_rng([SEED, 9]))
    sim_rng = np.random.default_rng([SEED, 11])
    rate = None
    for (beam, depth) in CONFIGS:
        tag = f"b{beam}d{depth}"
        ROOTV = np.zeros((S, MAXN)); PLAY = np.zeros((S, MAXN)); DEAD = np.zeros((S, MAXN)); CAPN = np.zeros((S, MAXN))
        LVL = np.zeros((S, MAXN)); HIT = np.zeros((S, MAXN)); SAME = np.zeros((S, MAXN)); PCS = np.zeros((S, MAXN))
        tconf, skipped = 0.0, False
        for ci, cidx in enumerate(chunks):
            fn = os.path.join(CKPT, f"e1-{sig}-{tag}-c{ci}of{NCHUNK}.npz")
            if os.path.exists(fn):
                z = np.load(fn)
                assert (z["idx"] == cidx).all()
                for arr, k in ((ROOTV, "root"), (PLAY, "played"), (DEAD, "dead"), (CAPN, "cap"), (LVL, "lvl"), (HIT, "hit"),
                               (SAME, "same"), (PCS, "pieces")):
                    arr[cidx] = z[k]
                tconf += float(z["minutes"])
                log(tag, f"chunk {ci} loaded from checkpoint")
                continue
            el = (time.time() - t_start) / 60
            if rate is not None:
                est = rate * (1 + depth * beam) * len(cidx)
                if el + est > BUDGET:
                    result["skipped"].append({"config": tag, "chunk": ci, "estimated_minutes": round(est, 1), "elapsed": round(el, 1)})
                    log("skip", tag, "chunk", ci, f"est {est:.1f} min elapsed {el:.1f}")
                    skipped = True
                    continue
            t0 = time.time()
            Sc = len(cidx)
            ep = np.tile(np.repeat(np.arange(Sc), EPIS), len(TARGETS))
            tgt = np.repeat(np.array(TARGETS), Sc * EPIS)
            forced = np.full((Sc, 6), -1, np.int64)
            forced[:, :depth + 1] = win_all[cidx, :depth + 1]
            seq, after = FS2.gen_seq_forced(bag_all[cidx][ep], forced[ep], CAP + 5 + 8, np.random.default_rng([SEED, 77, ci, depth, beam]))
            # root values: one root per (start, n); the window is the forced prefix (identical in every episode)
            first_ep = np.arange(len(TARGETS) * Sc) * EPIS            # first episode of each (n, start) block
            rr = np.zeros((len(first_ep), 40), np.uint16)
            rr[:, :20] = rows_all[cidx][ep[first_ep]]
            hh = hold_all[cidx][ep[first_ep]]
            remn = tgt[first_ep]
            sq, af = seq[first_ep, :depth + 1], after[first_ep, :depth + 1]
            has, chosen, val, lvl, hitd = root_value(model, rr, hh, remn, sq, af, depth, beam)
            has2, c2 = DP.decide(model, rr, hh, remn, sq, af, depth, beam)
            same = has == has2
            if has.any() and (has == has2).all():
                same[has] = (chosen[0] == c2[0]).all(1) & (chosen[1] == c2[1])
            spins, pieces, end = DP.play_la(model, rows_all[cidx][ep], hold_all[cidx][ep], tgt, CAP, seq, after, depth, beam,
                                            DP.block_for(depth, beam))
            pl = np.stack([(spins[tgt == n] >= n).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            dd = np.stack([(end[tgt == n] == 2).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            cp = np.stack([(end[tgt == n] == 3).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            pc = np.stack([pieces[tgt == n].reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
            resh = lambda x: x.reshape(len(TARGETS), Sc).T  # noqa: E731
            mins = (time.time() - t0) / 60
            np.savez(fn, idx=cidx, root=resh(val), played=pl, dead=dd, cap=cp, lvl=resh(lvl), hit=resh(hitd.astype(float)),
                     same=resh(same.astype(float)), pieces=pc, minutes=mins)
            ROOTV[cidx], PLAY[cidx], DEAD[cidx], CAPN[cidx] = resh(val), pl, dd, cp
            LVL[cidx], HIT[cidx], SAME[cidx], PCS[cidx] = resh(lvl), resh(hitd.astype(float)), resh(same.astype(float)), pc
            tconf += mins
            rate = mins / (1 + depth * beam) / Sc
            log(tag, f"chunk {ci} ({Sc} starts) {mins:.1f} min; root {resh(val).mean(0).round(3)} played {pl.mean(0).round(3)}"
                f" same-choice {same.mean():.4f}")
        if skipped:
            result["results"][tag] = {"incomplete": True}
            json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
            continue
        result["timing"][tag] = round(tconf, 2)
        res = {"same_first_move_as_decide": r4(SAME.mean()),
               "root_hit_target_in_window_share": {f"P{n}": r4(HIT[:, j].mean()) for j, n in enumerate(TARGETS)},
               "root_value_level_mean": {f"P{n}": r4(LVL[:, j].mean()) for j, n in enumerate(TARGETS)}}
        # ---- real states: stratified, game-cluster bootstrap ----
        m = gname == 0
        rv, pv = ROOTV[m], PLAY[m]
        X = np.concatenate([np.stack([rv[:, j], pv[:, j], rv[:, j] - pv[:, j], DEAD[m][:, j], CAPN[m][:, j]], 1) for j in range(MAXN)], 1)
        nm5 = ["root", "played", "gap", "dead_share", "cap_share"]
        sub = {"overall": np.ones(Sr, bool)}
        for j, (a, b) in enumerate(HBUCKETS):
            sub[f"h{a}-{b}"] = real["hb"] == j
        for c, cn in enumerate(HOLDCLS):
            sub[f"hold_{cn}"] = real["hc"] == c
        for j, (a, b) in enumerate(HBUCKETS):
            for c, cn in enumerate(HOLDCLS):
                sub[f"cell_h{a}-{b}_{cn}"] = real["cell"] == j * 3 + c
        means = {}
        for sname, sm in sub.items():
            pt, bt = st.est(X, sm)
            e = {"starts": int(sm.sum()), "games": int(len(np.unique(real["game"][sm])))}
            for j, n in enumerate(TARGETS):
                e[f"P{n}"] = {k: {"est": r4(pt[j * 5 + q]), "ci95": ci_pair(bt[:, j * 5 + q])} for q, k in enumerate(nm5)}
            means[sname] = e
        w0 = st.weights(np.ones(Sr, bool))
        multb = st.mult[:300]
        psm = {}
        for j, n in enumerate(TARGETS):
            sim = sim_rng.binomial(EPIS, np.clip(rv[:, j], 0, 1)[None, :].repeat(100, 0)) / EPIS
            psm[f"P{n}"] = per_start_metrics(rv[:, j], pv[:, j], w0, multb, sim)
        res["real"] = {"means": means, "per_start": psm}
        # ---- pool groups: unweighted, bootstrap over starts ----
        for gi, (name, g) in enumerate(groups[1:], start=1):
            m = gname == gi
            rv, pv = ROOTV[m], PLAY[m]
            n_ = int(m.sum())
            mult = boot_iid(n_, NBOOT, np.random.default_rng([SEED, 21, gi]))
            e = {"starts": n_}
            for j, n in enumerate(TARGETS):
                gap = rv[:, j] - pv[:, j]
                bm = mult @ np.stack([rv[:, j], pv[:, j], gap], 1) / n_
                sim = sim_rng.binomial(EPIS, np.clip(rv[:, j], 0, 1)[None, :].repeat(100, 0)) / EPIS
                e[f"P{n}"] = {"root": {"est": r4(rv[:, j].mean()), "ci95": ci_pair(bm[:, 0])},
                              "played": {"est": r4(pv[:, j].mean()), "ci95": ci_pair(bm[:, 1])},
                              "gap": {"est": r4(gap.mean()), "ci95": ci_pair(bm[:, 2])},
                              "dead_share": r4(DEAD[m][:, j].mean()), "cap_share": r4(CAPN[m][:, j].mean()),
                              "per_start": per_start_metrics(rv[:, j], pv[:, j], np.ones(n_), mult[:300], sim)}
                if tag in g["ref"]:
                    # harness check: same policy, same starts, random windows in the deep run (16 episodes)
                    refp = g["refps"][tag][:, j]
                    df = pv[:, j] - refp
                    e[f"P{n}"]["deep_run_played_random_windows"] = {"est": r4(refp.mean()), "this_minus_deep": r4(df.mean()),
                                                                     "ci95": ci_pair(mult @ df / n_)}
            res[name] = e
        # ---- gate (plan D1) ----
        gate = {}
        for j, n in enumerate(TARGETS):
            ov = means["overall"][f"P{n}"]["gap"]
            hbk = {f"h{a}-{b}": means[f"h{a}-{b}"][f"P{n}"]["gap"] for (a, b) in HBUCKETS}
            cel = {k[5:]: means[k][f"P{n}"]["gap"] for k in means if k.startswith("cell_")}
            gate[f"P{n}"] = {"overall_gap": ov["est"], "overall_ci95": ov["ci95"], "overall_pass_point": abs(ov["est"]) <= 0.01,
                             "overall_ci_inside_band": bool(ov["ci95"] and -0.01 <= ov["ci95"][0] and ov["ci95"][1] <= 0.01),
                             "height_buckets_fail_point": [k for k, v in hbk.items() if abs(v["est"]) > 0.03],
                             "height_buckets_ci_outside_band": [k for k, v in hbk.items() if v["ci95"] and (v["ci95"][0] > 0.03 or v["ci95"][1] < -0.03)],
                             "cells_fail_point": [k for k, v in cel.items() if abs(v["est"]) > 0.03],
                             "cells_ci_outside_band": [k for k, v in cel.items() if v["ci95"] and (v["ci95"][0] > 0.03 or v["ci95"][1] < -0.03)],
                             "pool_high_gap": res["pool_high"][f"P{n}"]["gap"]["est"], "pool_easy_gap": res["pool_easy"][f"P{n}"]["gap"]["est"]}
        res["gate"] = gate
        result["results"][tag] = res
        result["minutes"] = round((time.time() - t_start) / 60, 2)
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
        log(tag, "real overall gap", {f"P{n}": means["overall"][f"P{n}"]["gap"]["est"] for n in TARGETS},
            "pool_high", {f"P{n}": res["pool_high"][f"P{n}"]["gap"]["est"] for n in TARGETS},
            "pool_easy", {f"P{n}": res["pool_easy"][f"P{n}"]["gap"]["est"] for n in TARGETS})
    result["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("done", os.path.basename(OUTJ))


try:
    main()
finally:
    for f in list(DP.TMP_ALL) + [DP.TMP_IN, DP.TMP_OUT, FS2.TMP_IN, FS2.TMP_OUT]:
        if os.path.exists(f):
            os.remove(f)
