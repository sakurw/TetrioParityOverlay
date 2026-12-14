"""No-peek (e1, e2) and peek (d1, d2) lookahead MC on the REAL full-state distribution for the M5c net
(follow-up of docs/REVIEW_DEEP_LOOKAHEAD_20261215.md items 4-6: e1/e2 were never measured on real states, and the
e2 top-1 pruning at chance layer 1 picked a different move than unpruned in 24% of decisions; top-4 only 4%).

Usage: <venv python> m5c_mc_realstate_nopeek.py <model.pt> <out.json> [--targets 3,5] [--episodes 16]
           [--plan-mid 360] [--plan-hi 100] [--plan-lo 40] [--min-cell 3] [--chunk 8] [--deadline-min 165]
           [--threads 6] [--gpu-gb 1.8] [--seed 20261215] [--beam 8] [--topk 8,4] [--boot 1000]
           [--block-e2 250] [--ckpt-dir <dir>] [--analyze-only]

Policies (all on the SAME piece sequences per episode = paired):
  d0 = greedy (cur known)                         play_la of m5c_mc_lookahead.py, depth 0
  e1 = no-peek expectimax, 1 chance layer         play_e of m5c_mc_nopeek_deep.py, root top-8
  e2 = no-peek expectimax, 2 chance layers        play_e, root top-8, chance layer 1 max nodes top-4 (review item 6)
  d1 = cur + 1 known next piece, beam 8           play_la depth 1
  d2 = cur + 2 known next pieces, beam 8          play_la depth 2
e_k uses only the current piece: a legal policy for the player of the net's target V*_0, so played(e_k) is a lower
bound of V*_0; d_k sees k next pieces (lower bound of the k-next optimum).
pred = pred_cur (net value with cur known) = matched prediction (q_cur of m5c_mc_fullstate_v2.py).

Starts: real legal states of boards_full.jsonl (loading and the 12 cells min-height bucket x hold class exactly as
m5c_mc_fullstate_v2.py). Each cell is further split by the sampling band of pred_cur over the targets
(mid: some target's pred in [0.05, 0.95); hi: all >= 0.95; lo: otherwise), giving 36 sampling strata. The mid band
is oversampled (--plan-mid starts vs --plan-hi / --plan-lo, each spread over the 12 cells proportional to the real
frequency, at least --min-cell). Every estimate is the stratified estimator sum_s (N_s / N) mean_s with N_s = number
of legal real states in stratum s (exact), so the oversampling is undone. Pred-band groups per target n use
post-strata (sampling stratum x band of pred_n) with exact population counts. CIs: 95% game(round)-cluster
bootstrap with fixed stratum shares (Strat of m5c_mc_fullstate_v2.py). Draw mode "bag": draw 1 = real cur, later
draws uniform from the real bag remainder, then fresh bags (the mode in which pred_cur is the matched value).

Checkpoint/resume: the plan, the population predictions and one file per finished (chunk, policy) are stored in
--ckpt-dir; a restart reuses them (sequences are regenerated per start from (seed, start) and checked by checksum).
Starts are run in a random order; after --deadline-min (from the first launch) no new chunk is started and the
analysis uses only chunks with all 5 policies (random subset within each stratum; weights use realized counts).
Helpers are reused by executing the prefix (before main) of m5c_mc_fullstate_v2.py, m5c_mc_nopeek_deep.py (which
itself executes the prefix of m5c_mc_lookahead.py); those files are not modified. Round ids are mapped to an integer
game index in memory; ids and usernames are never written. Temp files: m5c-rsnp-<pid>-in/out.bin in results/m2.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BM = os.path.join(ROOT, "benchmarks")
args = sys.argv[1:]


def opt(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


MODEL, OUTJ = args[0], args[1]
TARGETS_RUN = tuple(int(x) for x in opt("--targets", "3,5").split(","))
EPIS, THREADS, GPU_GB, SEED = opt("--episodes", 16), opt("--threads", 6), opt("--gpu-gb", 1.8), opt("--seed", 20261215)
PLAN = {"mid": opt("--plan-mid", 360), "hi": opt("--plan-hi", 100), "lo": opt("--plan-lo", 40)}
MIN_CELL, CHUNK, DEADLINE = opt("--min-cell", 3), opt("--chunk", 8), opt("--deadline-min", 165.0)
BEAM, TOPK_S, NBOOT, BLOCK_E2 = opt("--beam", 8), opt("--topk", "8,4"), opt("--boot", 1000), opt("--block-e2", 250)
CKPT = opt("--ckpt-dir", os.path.join(BM, "results", "m2", "m5c2-realstate-nopeek-ckpt"))
ANALYZE_ONLY = "--analyze-only" in args
POLICIES = ("d0", "e1", "d1", "d2", "e2")
BANDS = ("lo", "mid", "hi")


def exec_prefix(path, argv):
    """Execute the part of a benchmark script before its main() (module-level setup + helpers) in a fresh namespace."""
    sys.argv = argv
    ns = {"__file__": path, "__name__": "prefix_" + os.path.basename(path)[:-3]}
    exec(compile(open(path, encoding="utf-8").read().split("\ndef main():")[0], path, "exec"), ns)
    return ns


common = ["--threads", str(THREADS), "--gpu-gb", str(GPU_GB)]
FS = exec_prefix(os.path.join(BM, "m5c_mc_fullstate_v2.py"), ["x", MODEL, OUTJ, "--beam", str(BEAM)] + common)
NP = exec_prefix(os.path.join(BM, "m5c_mc_nopeek_deep.py"), ["x", MODEL, OUTJ, "--topk", TOPK_S, "--episodes", str(EPIS),
                                                            "--block", "1000"] + common)
LA = NP["g"]  # namespace of the m5c_mc_lookahead.py prefix (play_la, decide)
torch = FS["torch"]
M2, MAXN, HOLD_EMPTY, TIDX, PIECES, HBUCKETS, HOLDCLS = FS["M2"], FS["MAXN"], FS["HOLD_EMPTY"], FS["TIDX"], FS["PIECES"], FS["HBUCKETS"], FS["HOLDCLS"]
CAP = LA["CAP"]
assert CAP == FS["CAP"] == 300 and NP["TOPK"] == [int(x) for x in TOPK_S.split(",")]
TMP_IN, TMP_OUT = os.path.join(M2, f"m5c-rsnp-{os.getpid()}-in.bin"), os.path.join(M2, f"m5c-rsnp-{os.getpid()}-out.bin")
for ns in (FS, LA):
    ns["TMP_IN"], ns["TMP_OUT"] = TMP_IN, TMP_OUT
watchdog = NP["_SubprocessWithWatchdog"]()  # timeout + retry around fullboard-expand
FS["subprocess"] = LA["subprocess"] = watchdog
LA["BLOCK"] = 1000  # peek decisions per block (RAM bound at depth 2)
value_np = FS["value_np"]  # chunked host->device version (GPU budget)
LA["value_np"] = NP["value_np"] = value_np
torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
t_start = time.time()
LOGF = None


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


NP["log"] = log


def load_population():
    """Real states, legal only; same parsing as m5c_mc_fullstate_v2.py main(). Round ids -> integer index in memory."""
    gid_of, G, I, R, HD, CUR, BR = {}, [], [], [], [], [], []
    n_lines, n_illegal = 0, 0
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n_lines += 1
        rws = list(e["rows"])
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        if e["id"] not in gid_of:
            gid_of[e["id"]] = len(gid_of)
        legal = len(rws) <= 20 and all(0 <= v < 1023 for v in rws)
        n_illegal += not legal
        G.append(gid_of[e["id"]]); I.append(e["i"])
        R.append((rws + [0] * (20 - len(rws))) if legal else [-1] * 20)
        HD.append(HOLD_EMPTY if e["hold"] is None else PIECES.index(e["hold"]))
        CUR.append(PIECES.index(e["cur"]))
        BR.append(sum(1 << PIECES.index(c) for c in e["bag_rem"]))
    n_games = len(gid_of)
    del gid_of
    G, I = np.array(G), np.array(I)
    R, HD, CUR, BR = np.array(R, np.int64), np.array(HD, np.int64), np.array(CUR, np.int64), np.array(BR, np.int64)
    assert ((BR >> CUR) & 1 == 0).all()
    assert bool(np.all((G[1:] != G[:-1]) | (I[1:] == I[:-1] + 1)))
    L = np.nonzero(R[:, 0] >= 0)[0]
    return {"n_lines": n_lines, "n_illegal": n_illegal, "n_games": n_games, "G": G[L], "R": R[L], "HD": HD[L], "CUR": CUR[L], "BR": BR[L]}


def band_of(p):
    return np.where(p >= 0.95, 2, np.where(p >= 0.05, 1, 0))  # 0 lo, 1 mid, 2 hi


def sampling_band(pred_t):
    """pred_t [N, len(TARGETS_RUN)] -> 0 lo / 1 mid / 2 hi."""
    b = band_of(pred_t)
    return np.where((b == 1).any(1), 1, np.where((b == 2).all(1), 2, 0))


def seqs_for(starts, cur, bag0):
    """Per start: own rng (seed, 77, start) -> T*EPIS episodes, rows ordered (target, episode). Returns arrays in the
    chunk order (target, start, episode) and a checksum."""
    T, S = len(TARGETS_RUN), len(starts)
    Lq = CAP + 2 + 8
    seq = np.zeros((T * S * EPIS, Lq), np.int8)
    after = np.zeros((T * S * EPIS, Lq), np.int16)
    for j, s in enumerate(starts):
        forced = np.full((T * EPIS, 1), -1, np.int64)
        forced[:, 0] = cur[j]
        sq, af = FS["gen_seq_forced"](np.full(T * EPIS, bag0[j]), forced, Lq, np.random.default_rng([SEED, 77, int(s)]))
        for ti in range(T):
            rows = ti * S * EPIS + j * EPIS + np.arange(EPIS)
            seq[rows], after[rows] = sq[ti * EPIS:(ti + 1) * EPIS], af[ti * EPIS:(ti + 1) * EPIS]
    return seq, after, int(hashlib.sha256(seq.tobytes() + after.tobytes()).hexdigest()[:12], 16)


def run_policy(model, name, rows0, hold0, tgt, seq, after):
    depth = int(name[1])
    if name[0] == "d":
        return LA["play_la"](model, rows0, hold0, tgt, CAP, seq, after, depth, BEAM)
    NP["KJ"] = {j: NP["TOPK"][depth - j + 1] for j in range(2, depth + 1)}  # as in m5c_mc_nopeek_deep.py main()
    NP["BLOCK"] = BLOCK_E2 if depth >= 2 else 1000
    return NP["play_e"](model, rows0, hold0, tgt, seq, after, depth)


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def main():
    os.makedirs(CKPT, exist_ok=True)
    sd = torch.load(MODEL, map_location=FS["dev"])
    model = FS["MLP"](sd["net.0.weight"].shape[1]).to(FS["dev"])
    model.load_state_dict(sd)
    model.eval()
    pop = load_population()
    N = len(pop["R"])
    log("loaded legal", N, "illegal", pop["n_illegal"], "games", pop["n_games"])

    # ---- population predictions (cached) ----
    mtag = hashlib.sha256(open(MODEL, "rb").read()).hexdigest()[:16]
    pc_path = os.path.join(CKPT, f"pop_predcur_{mtag}_{N}.npy")
    if os.path.exists(pc_path):
        pred_all = np.load(pc_path)
    else:
        pred_all = FS["q_cur"](model, pop["R"], pop["HD"], pop["CUR"], pop["BR"])
        np.save(pc_path, pred_all)
    log("pred_cur for all legal states ready")
    mnh = FS["heights_np"](pop["R"]).min(1)
    hb = np.digitize(mnh, [3, 6, 10])
    hc = np.where(pop["HD"] == HOLD_EMPTY, 0, np.where(pop["HD"] == TIDX, 1, 2))
    cell = hb * 3 + hc
    tcols = [n - 1 for n in TARGETS_RUN]
    sband = sampling_band(pred_all[:, tcols])
    strat = cell * 3 + sband                              # 36 sampling strata
    pop_strat = np.bincount(strat, minlength=36)

    # ---- plan (stored) ----
    plan_path = os.path.join(CKPT, "plan.json")
    cfg_key = {"model": mtag, "targets": list(TARGETS_RUN), "episodes": EPIS, "seed": SEED, "plan": PLAN, "min_cell": MIN_CELL,
               "beam": BEAM, "topk": TOPK_S, "chunk": CHUNK, "n_legal": int(N)}
    if os.path.exists(plan_path):
        plan = json.load(open(plan_path, encoding="utf-8"))
        assert plan["cfg"] == cfg_key, "checkpoint dir holds a different configuration"
    else:
        rng = np.random.default_rng([SEED, 1])
        picks = []
        alloc = {}
        for bi, bn in enumerate(BANDS):
            cnt = np.array([pop_strat[c * 3 + bi] for c in range(12)], np.float64)
            want = PLAN[bn] * cnt / max(cnt.sum(), 1)
            k = np.minimum(np.maximum(np.round(want), MIN_CELL), cnt).astype(int)
            for c in range(12):
                s = c * 3 + bi
                cand = np.nonzero(strat == s)[0]
                if k[c] > 0:
                    picks.append(np.sort(rng.choice(cand, k[c], replace=False)))
                alloc[f"h{HBUCKETS[c // 3][0]}-{HBUCKETS[c // 3][1]}_{HOLDCLS[c % 3]}_{bn}"] = {"legal_states": int(len(cand)), "planned": int(k[c])}
        P = np.concatenate(picks)
        P = P[rng.permutation(len(P))]                     # random run order (truncation = random subset per stratum)
        plan = {"cfg": cfg_key, "first_launch": time.time(), "starts": P.tolist(), "alloc": alloc}
        json.dump(plan, open(plan_path, "w", encoding="utf-8"), indent=1)
    P = np.array(plan["starts"], np.int64)
    nchunks = (len(P) + CHUNK - 1) // CHUNK
    log("plan", len(P), "starts,", nchunks, "chunks; minutes since first launch", round((time.time() - plan["first_launch"]) / 60, 1))

    # ---- run chunks ----
    T = len(TARGETS_RUN)
    for ci in range(nchunks):
        if ANALYZE_ONLY:
            break
        cs = P[ci * CHUNK:(ci + 1) * CHUNK]
        files = {p: os.path.join(CKPT, f"chunk{ci:03d}_{p}.json") for p in POLICIES}
        if all(os.path.exists(f) for f in files.values()):
            continue
        if (time.time() - plan["first_launch"]) / 60 > DEADLINE:
            log(f"deadline {DEADLINE} min reached before chunk {ci}; stopping")
            break
        S = len(cs)
        rows_s, hold_s, cur_s = pop["R"][cs], pop["HD"][cs], pop["CUR"][cs]
        bag0 = pop["BR"][cs] | (1 << cur_s)
        seq, after, chk = seqs_for(cs, cur_s, bag0)
        tgt = np.repeat(np.array(TARGETS_RUN), S * EPIS)
        ep = np.tile(np.repeat(np.arange(S), EPIS), T)
        assert (seq[:, 0] == cur_s[ep]).all()
        for p in POLICIES:
            if os.path.exists(files[p]):
                old = json.load(open(files[p], encoding="utf-8"))
                assert old["starts"] == cs.tolist() and old["seq_checksum"] == chk
                continue
            t0 = time.time()
            spins, pieces, end = run_policy(model, p, rows_s[ep], hold_s[ep], tgt, seq, after)
            played = np.stack([(spins[tgt == n] >= n).reshape(S, EPIS).mean(1) for n in TARGETS_RUN], 1)
            rec = {"starts": cs.tolist(), "seq_checksum": chk, "policy": p, "minutes": round((time.time() - t0) / 60, 3),
                   "played": played.round(5).tolist(),
                   "end_target_dead_cap": {f"P{n}": [int(((end == k) & (tgt == n)).sum()) for k in (1, 2, 3)] for n in TARGETS_RUN},
                   "pieces_sum": {f"P{n}": int(pieces[tgt == n].sum()) for n in TARGETS_RUN}}
            json.dump(rec, open(files[p], "w", encoding="utf-8"))
            log(f"chunk {ci + 1}/{nchunks} {p} {rec['minutes']:.2f} min", " ".join(f"P{n} {played[:, k].mean():.3f}" for k, n in enumerate(TARGETS_RUN)))

    # ---- analysis on complete chunks ----
    done_starts, played = [], {p: [] for p in POLICIES}
    minutes = {p: 0.0 for p in POLICIES}
    ends = {p: {f"P{n}": np.zeros(3, np.int64) for n in TARGETS_RUN} for p in POLICIES}
    pieces_sum = {p: {f"P{n}": 0 for n in TARGETS_RUN} for p in POLICIES}
    for ci in range(nchunks):
        files = {p: os.path.join(CKPT, f"chunk{ci:03d}_{p}.json") for p in POLICIES}
        if not all(os.path.exists(f) for f in files.values()):
            continue
        recs = {p: json.load(open(f, encoding="utf-8")) for p, f in files.items()}
        assert len({tuple(r["starts"]) for r in recs.values()}) == 1 and len({r["seq_checksum"] for r in recs.values()}) == 1
        done_starts += recs["d0"]["starts"]
        for p in POLICIES:
            played[p].append(np.array(recs[p]["played"]))
            minutes[p] += recs[p]["minutes"]
            for n in TARGETS_RUN:
                ends[p][f"P{n}"] += np.array(recs[p]["end_target_dead_cap"][f"P{n}"])
                pieces_sum[p][f"P{n}"] += recs[p]["pieces_sum"][f"P{n}"]
    D = np.array(done_starts, np.int64)
    S = len(D)
    assert S > 0, "no complete chunk"
    PL = {p: np.concatenate(played[p]) for p in POLICIES}  # [S, T]
    pred = pred_all[D][:, tcols]
    st_s, game_s, hb_s = strat[D], pop["G"][D], hb[D]
    log("analysis on", S, "starts")

    # columns per target: levels then paired differences
    lev = ["pred", "d0", "e1", "e2", "d1", "d2"]
    dif = [("pred", "e2"), ("d2", "e2"), ("e2", "e1"), ("pred", "e1"), ("pred", "d1"), ("pred", "d2"), ("d1", "e1"),
           ("d2", "d1"), ("e1", "d0"), ("e2", "d0"), ("pred", "d0")]
    names = lev + [f"{a}-{b}" for a, b in dif]

    def cols(k):
        V = {"pred": pred[:, k], **{p: PL[p][:, k] for p in POLICIES}}
        return np.stack([V[x] for x in lev] + [V[a] - V[b] for a, b in dif], 1)

    X = np.concatenate([cols(k) for k in range(T)], 1)
    nm_ = len(names)
    Strat = FS["Strat"]
    st_main = Strat(st_s, game_s, pop["n_games"], pop_strat, NBOOT, np.random.default_rng([SEED, 9]))

    def block(stobj, mask, pop_cells, k, covered_pop):
        pt, bt = stobj.est(X[:, k * nm_:(k + 1) * nm_], mask)
        present = np.zeros(len(pop_cells), bool)
        present[np.unique(stobj.cell[mask])] = True
        out = {"starts": int(mask.sum()), "games": int(len(np.unique(game_s[mask]))),
               "pop_share_of_group_covered_by_sampled_cells": r4(pop_cells[present].sum() / max(covered_pop, 1))}
        for q, nm in enumerate(names):
            out[nm] = {"est": r4(pt[q]), "ci95": FS["ci_pair"](bt[:, q])}
        return out

    res = {}
    for k, n in enumerate(TARGETS_RUN):
        rk = {}
        allm = np.ones(S, bool)
        rk["overall"] = block(st_main, allm, pop_strat, k, N)
        for j, (a, b) in enumerate(HBUCKETS):
            m = hb_s == j
            if m.any():
                rk[f"h{a}-{b}"] = block(st_main, m, pop_strat, k, int(np.bincount(hb, minlength=4)[j]))
        # pred bands of P_n: post-strata (sampling stratum x band of pred_n), exact population counts
        bpop = band_of(pred_all[:, n - 1])
        cell2_pop = strat * 3 + bpop
        pop2 = np.bincount(cell2_pop, minlength=108)
        b_s = band_of(pred[:, k])
        st2 = Strat(st_s * 3 + b_s, game_s, pop["n_games"], pop2, NBOOT, np.random.default_rng([SEED, 9]))
        for bi, bn in enumerate(BANDS):
            m = b_s == bi
            if m.any():
                rk[f"band_{bn}"] = block(st2, m, pop2, k, int((bpop == bi).sum()))
                for j, (a, b) in enumerate(HBUCKETS):
                    mm = m & (hb_s == j)
                    if bn == "mid" and mm.sum() >= 5:
                        rk[f"band_mid_h{a}-{b}"] = block(st2, mm, pop2, k, int(((bpop == bi) & (hb == j)).sum()))
        rk["population_band_share"] = {bn: r4((bpop == bi).mean()) for bi, bn in enumerate(BANDS)}
        res[f"P{n}"] = rk
        o = rk["overall"]; mid = rk.get("band_mid", {})
        log(f"P{n} overall", " ".join(f"{x} {o[x]['est']}" for x in lev),
            "| pred-e2", o["pred-e2"]["est"], o["pred-e2"]["ci95"], "d2-e2", o["d2-e2"]["est"], o["d2-e2"]["ci95"], "e2-e1", o["e2-e1"]["est"], o["e2-e1"]["ci95"])
        if mid:
            log(f"P{n} mid   ", " ".join(f"{x} {mid[x]['est']}" for x in lev),
                "| pred-e2", mid["pred-e2"]["est"], mid["pred-e2"]["ci95"], "d2-e2", mid["d2-e2"]["est"], mid["d2-e2"]["ci95"], "e2-e1", mid["e2-e1"]["est"], mid["e2-e1"]["ci95"])

    realized = np.bincount(st_s, minlength=36)
    out = {"config": {"model": os.path.relpath(MODEL, ROOT), "targets": list(TARGETS_RUN), "episodes": EPIS, "cap": CAP, "seed": SEED,
                      "beam": BEAM, "topk": TOPK_S, "plan": PLAN, "min_cell": MIN_CELL, "chunk": CHUNK, "deadline_min": DEADLINE,
                      "boot": NBOOT, "threads": THREADS, "gpu_gb_cap": GPU_GB, "draw_mode": "bag",
                      "notes": ["pred = pred_cur (net value with cur known) = matched prediction",
                                "d0 greedy; e1/e2 no-peek expectimax (cur only; root top-8, e2 chance layer 1 top-4, last chance layer exact); "
                                "d1/d2 = 1/2 known next pieces, beam 8; all on the same piece sequences (paired)",
                                "e_k <= V*_0 (net target) as legal no-peek policies; d_k <= optimum with k known next pieces",
                                "pred-e2 > 0 would mean the net is above its own target's lower bound; d2-e2 is an upper bound on the value "
                                "of 2 next pieces' information at this search budget (also contains the pruning-scheme difference); e2-e1 = depth value",
                                "strata: min-height bucket x hold class (as m5c_mc_fullstate_v2.py) x sampling band of pred_cur over the targets "
                                "(mid oversampled); shares = exact real legal-state frequencies; bands of P_n: post-strata with exact counts",
                                "CIs: 95% percentile, game(round)-cluster bootstrap, stratum shares fixed",
                                "garbage ignored; no normal line clears in the net's world; one model, one seed"]},
          "source": {"lines": pop["n_lines"], "illegal_dropped": pop["n_illegal"], "legal": int(N), "games": pop["n_games"]},
          "sample": {"planned": int(len(P)), "completed": int(S), "games": int(len(np.unique(game_s))),
                     "completed_by_band": {bn: int((sampling_band(pred) == bi).sum()) for bi, bn in enumerate(BANDS)},
                     "strata": {k_: {**v, "completed": int(realized[i])} for i, (k_, v) in enumerate(
                         sorted(plan["alloc"].items(), key=lambda kv: (HBUCKETS.index(tuple(int(x) for x in kv[0][1:].split("_")[0].split("-"))) * 3
                                                                      + HOLDCLS.index(kv[0].split("_")[1])) * 3 + BANDS.index(kv[0].split("_")[2])))},
                     "effective_n_overall": r4(1 / ((pop_strat[st_s] / np.maximum(realized[st_s], 1)) ** 2).sum() * (pop_strat[st_s] / np.maximum(realized[st_s], 1)).sum() ** 2)},
          "results_format": "per target: group -> column -> {est, ci95}; columns: levels pred,d0,e1,e2,d1,d2 and paired differences a-b",
          "results": res,
          "work": {p: {"minutes": round(minutes[p], 2), **{f"P{n}": {"end_target_dead_cap": ends[p][f"P{n}"].tolist(),
                                                                   "pieces_mean": round(pieces_sum[p][f"P{n}"] / (S * EPIS), 2)} for n in TARGETS_RUN}}
                   for p in POLICIES},
          "expand_retries": NP["ST"].get("expand_retries", 0),
          "per_start": {"stratum": st_s.tolist(), "game_index": game_s.tolist(), "pred_cur": np.round(pred, 4).tolist(),
                        **{f"played_{p}": np.round(PL[p], 4).tolist() for p in POLICIES}},
          "minutes_this_process": round((time.time() - t_start) / 60, 2),
          "minutes_since_first_launch": round((time.time() - plan["first_launch"]) / 60, 2)}
    json.dump(out, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("done", os.path.basename(OUTJ))


try:
    main()
finally:
    for f in (TMP_IN, TMP_OUT, NP["g"].get("TMP_IN"), NP["g"].get("TMP_OUT"), FS.get("TMP_IN"), FS.get("TMP_OUT")):
        if f and os.path.exists(f):
            os.remove(f)
