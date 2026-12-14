"""No-peek expectimax lookahead MC for the M5c net (follow-up of m5c_mc_lookahead.py and review run C, nopeek_e1.py).

Usage: <venv python> m5c_mc_nopeek_deep.py <model.pt> <out.json> --peek <m5c_mc_lookahead result.json>
           [--groups replay,pool_high,pool_easy] [--depths 0,1,2] [--topk 8,4,2] [--episodes 16] [--threads 6]
           [--block 1000] [--gpu-gb 2.5] [--max-starts N] [--start-offset 0] [--expand-timeout 120]

Policy e_k (k chance layers): only the current piece is known. Children of the current piece (fullboard-expand, incl.
hold actions) are scored by Q_k; Q_0 = net P_remaining (target reached = 1, dead end = 0). For k >= 1,
Q_k(c) = E_{q ~ uniform(bag set of c)} max_{c' child of c with piece q} Q_{k-1}(c').
Pruning (max nodes only, chance nodes are exact): at the root and at every (node, drawn piece) max node of chance
layer i (i = 1..k-1) only the top --topk[i] distinct children by Q_0 (leaf net score) are expanded further; pruned
children are dropped from the max. The last chance layer is exact (all children, leaf = net). e_0 = greedy = d0.
Starts and piece sequences are those of m5c_mc_lookahead.py (start indices taken from the --peek result, sequences
re-drawn with the same rng call, episodes = 16 as in the peek run), so results are paired per start with peek d_k.
Temp files: m5c-nopeek-<pid>-in/out.bin in results/m2 (removed at exit). Replay usernames are never read.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "benchmarks", "m5c_mc_lookahead.py")
args = sys.argv[1:]


def opt(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


MODEL, OUTJ = args[0], args[1]
PEEK = opt("--peek", os.path.join(ROOT, "benchmarks", "results", "m5c2-mc-lookahead-20261214.json"))
GROUPS = opt("--groups", "replay,pool_high,pool_easy").split(",")
DEPTHS = [int(x) for x in opt("--depths", "0,1,2").split(",")]
TOPK = [int(x) for x in opt("--topk", "8,4,2").split(",")]
EPIS, THREADS, BLOCK = opt("--episodes", 16), opt("--threads", 6), opt("--block", 1000)
GPU_GB, MAX_STARTS, START_OFF = opt("--gpu-gb", 2.5), opt("--max-starts", 0), opt("--start-offset", 0)

# reuse the helpers of m5c_mc_lookahead.py (prefix before main() only; the file is not modified)
sys.argv = ["x", MODEL, OUTJ, "--threads", str(THREADS), "--episodes", str(EPIS)]
g = {"__file__": SRC, "__name__": "la"}
exec(compile(open(SRC, encoding="utf-8").read().split("def main():")[0], SRC, "exec"), g)
torch = g["torch"]
M2, SEED, CAP, MAXN, REC = g["M2"], g["SEED"], g["CAP"], g["MAXN"], g["REC"]
g["TMP_IN"] = os.path.join(M2, f"m5c-nopeek-{os.getpid()}-in.bin")
g["TMP_OUT"] = os.path.join(M2, f"m5c-nopeek-{os.getpid()}-out.bin")
run_expand, value_np, gen_seq, ci95 = g["run_expand"], g["value_np"], g["gen_seq"], g["ci95"]
HASH_W = g["HASH_W"]
TARGETS = (1, 2, 3, 4, 5)
torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


class _SubprocessWithWatchdog:
    """fullboard-expand is called through this shim: timeout + retry (a stalled EdgeVerify call was seen once under
    heavy CPU load). Retries are counted in the result (work.expand_retries)."""
    import subprocess as _sp
    CalledProcessError = _sp.CalledProcessError

    def run(self, cmd, **kw):
        for attempt in range(4):
            try:
                return self._sp.run(cmd, timeout=EXPAND_TIMEOUT, **kw)
            except self._sp.TimeoutExpired:
                stat("expand_retries", 1)
                log(f"  expand timeout ({EXPAND_TIMEOUT}s), retry {attempt + 1}")
        raise RuntimeError("fullboard-expand stalled 4 times")


EXPAND_TIMEOUT = opt("--expand-timeout", 120)
g["subprocess"] = _SubprocessWithWatchdog()
ST = {}


def stat(key, n):
    ST[key] = ST.get(key, 0) + int(n)


def popcount7(b):
    return ((b[:, None] >> np.arange(7)) & 1).sum(1)


def expand_score(model, rows, hold, rem, bagset, nb_override=None):
    """Expand nodes whose next piece is drawn uniformly from bagset. Returns owner, children, drawn piece, bag after,
    remaining target after, leaf score (net P_rem, 1 if target reached)."""
    recs = np.zeros(len(rows), REC)
    recs["rows"], recs["hold"], recs["bag"] = rows, hold, bagset
    owner, ch = run_expand(recs)
    stat("expand_records", len(rows)); stat("piece_expansions", popcount7(bagset).sum()); stat("children_evaluated", len(ch))
    q = ch["drawn"].astype(np.int64)
    if nb_override is None:
        rest = bagset[owner] & ~(1 << q)
        nb = np.where(rest == 0, 127, rest)
    else:
        nb = nb_override[owner]
    spin = ch["kind"] != 0
    crem = rem[owner] - spin.astype(np.int64)
    if len(ch):
        v = value_np(model, ch["rows"][:, :20], ch["hold"], nb)
        score = np.where(crem <= 0, np.float32(1), v[np.arange(len(ch)), np.clip(crem - 1, 0, MAXN - 1)]).astype(np.float64)
    else:
        score = np.zeros(0)
    return owner, ch, q, nb, crem, spin, score


def topk_distinct(group, ch_rows, ch_hold, crem, score, cand, k):
    """Among indices cand, keep per group the top-k distinct (rows, hold, rem) by score."""
    if len(cand) == 0:
        return cand
    key = (ch_rows[cand, :20].astype(np.uint64) * HASH_W[None, :20]).sum(1) + ch_hold[cand].astype(np.uint64) * HASH_W[20] \
        + crem[cand].astype(np.uint64) * HASH_W[21]
    o = np.lexsort((-score[cand], key, group[cand]))
    gs, ks = group[cand][o], key[o]
    uniq = np.r_[True, (gs[1:] != gs[:-1]) | (ks[1:] != ks[:-1])]
    cand = cand[o[uniq]]
    o = np.lexsort((-score[cand], group[cand]))
    gs = group[cand][o]
    rank = np.arange(len(gs)) - np.searchsorted(gs, gs, side="left")
    return cand[o[rank < k]]


def node_value(model, rows, hold, rem, bagset, j):
    """Q_j of nodes (all live, rem >= 1) whose next piece is unknown (uniform over bagset). j >= 1 chance layers."""
    N = len(rows)
    owner, ch, q, nb, crem, spin, score = expand_score(model, rows, hold, rem, bagset)
    stat(f"chance_layer_children_j{j}", len(ch))
    val = score.copy()
    if j >= 2 and len(ch):
        live = np.nonzero(crem > 0)[0]
        grp = owner * 7 + q
        keep = topk_distinct(grp, ch["rows"], ch["hold"], crem, score, live, KJ[j])
        stat(f"live_children_j{j}", len(live)); stat(f"kept_children_j{j}", len(keep))
        pruned = np.ones(len(ch), bool)
        pruned[keep] = False
        pruned[crem <= 0] = False
        val[pruned] = -1.0
        if len(keep):
            val[keep] = node_value(model, ch["rows"][keep], ch["hold"][keep].astype(np.int64), crem[keep], nb[keep], j - 1)
    best = np.zeros(N * 7)
    if len(ch):
        np.maximum.at(best, owner * 7 + q, val)
    best = best.reshape(N, 7)
    mem = ((bagset[:, None] >> np.arange(7)) & 1).astype(np.float64)
    return (best * mem).sum(1) / mem.sum(1)


KJ = {}


def decide(model, rows, hold, rem, p0, after0, depth):
    """One decision for a block of roots (current piece p0 known, bag after drawing it = after0). Returns has and the
    chosen root child."""
    R = len(rows)
    owner, ch, q, nb, crem, spin, score = expand_score(model, rows, hold, rem, (1 << p0).astype(np.int64), nb_override=after0)
    stat("decisions", R)
    val = score.copy()
    if depth >= 1 and len(ch):
        live = np.nonzero(crem > 0)[0]
        keep = topk_distinct(owner, ch["rows"], ch["hold"], crem, score, live, TOPK[0])
        stat("root_live_children", len(live)); stat("root_kept_children", len(keep))
        pruned = np.ones(len(ch), bool)
        pruned[keep] = False
        pruned[crem <= 0] = False
        val[pruned] = -1.0
        if len(keep):
            val[keep] = node_value(model, ch["rows"][keep], ch["hold"][keep].astype(np.int64), crem[keep], nb[keep], depth)
    choice = np.full(R, -1, np.int64)
    if len(ch):
        o = np.lexsort((-score, -val, owner))
        firsts = o[np.r_[0, np.nonzero(np.diff(owner[o]))[0] + 1]]
        choice[owner[firsts]] = firsts
    has = choice >= 0
    c = choice[has]
    return has, (ch["rows"][c], ch["hold"][c].astype(np.int64), spin[c], ch["action"][c] != 1)


def play_e(model, rows0, hold0, tgt, seq, after, depth):
    NE = len(rows0)
    rows = np.zeros((NE, 40), np.uint16)
    rows[:, :20] = rows0.astype(np.uint16)
    hold = hold0.astype(np.int64).copy()
    spins = np.zeros(NE, np.int64); pieces = np.zeros(NE, np.int64); pos = np.zeros(NE, np.int64)
    end = np.zeros(NE, np.int8)
    it = 0
    while (end == 0).any():
        act_all = np.nonzero(end == 0)[0]
        for b in range(0, len(act_all), BLOCK):
            act = act_all[b:b + BLOCK]
            has, c = decide(model, rows[act], hold[act], np.minimum(tgt[act] - spins[act], MAXN),
                            seq[act, pos[act]].astype(np.int64), after[act, pos[act]].astype(np.int64), depth)
            end[act[~has]] = 2
            sel = act[has]
            if len(sel):
                rows[sel], hold[sel] = c[0], c[1]
                spins[sel] += c[2]
                pieces[sel] += c[3]
                pos[sel] += 1
                end[sel[spins[sel] >= tgt[sel]]] = 1
                end[sel[(spins[sel] < tgt[sel]) & (pieces[sel] >= CAP)]] = 3
        it += 1
        if depth >= 2 and it % 20 == 0:
            log(f"  e{depth} step {it} active {int((end == 0).sum())}")
    return spins, pieces, end


def load_groups():
    """Start pools of select_groups() in m5c_mc_lookahead.py for replay, pool_high, pool_easy (same rng call order;
    the self-play group is not rebuilt: pool_easy uses its own rng). gi = index in the original group list."""
    rng = np.random.default_rng(SEED)
    reps = []
    for line in open(os.path.join(M2, "boards.jsonl"), encoding="utf-8"):
        rws = json.loads(line)["rows"]  # rows only; the replay tag (usernames) is never read
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        if len(rws) > 20 or any(v < 0 or v >= 1023 for v in rws):
            continue
        reps.append(rws + [0] * (20 - len(rws)))
    rep = np.unique(np.array(reps, np.int64), axis=0)
    rep_sel = np.sort(rng.choice(len(rep), min(500, len(rep)), replace=False))
    root_np = np.load(os.path.join(M2, "m5b-pool-1000000-root.npy"))
    test_np = g["is_test"](root_np)
    mn = g["heights_np"](root_np).min(1)
    cand = np.nonzero(test_np & (mn >= 8))[0]
    hi = np.sort(rng.choice(cand, 500, replace=False))
    easy = np.sort(np.random.default_rng(1234).choice(np.nonzero(test_np)[0], 300, replace=False))
    return {"replay": (0, rep[rep_sel]), "pool_high": (1, root_np[hi].astype(np.int64)), "pool_easy": (3, root_np[easy].astype(np.int64))}


def main():
    global KJ
    sd = torch.load(MODEL, map_location=g["dev"])
    model = g["MLP"](sd["net.0.weight"].shape[1]).to(g["dev"])
    model.load_state_dict(sd)
    model.eval()
    peek = json.load(open(PEEK, encoding="utf-8"))
    assert peek["config"]["episodes"] == EPIS and peek["config"]["cap"] == CAP and peek["config"]["seed"] == SEED
    pdepths = peek["config"]["depths"]
    pools = load_groups()
    result = {"config": {"model": os.path.relpath(MODEL, ROOT), "peek_result": os.path.relpath(PEEK, ROOT), "episodes": EPIS, "cap": CAP,
                         "seed": SEED, "depths": DEPTHS, "topk": TOPK, "groups": GROUPS,
                         "note": "e_k = no-peek expectimax with k chance layers (only the current piece known); chance nodes exact "
                                 "(uniform over the bag set); top-k distinct children by leaf net score kept at the root (topk[0]) and at "
                                 "max nodes of chance layer i (topk[i]); last chance layer exact; e0 = greedy = d0. Same starts and piece "
                                 "sequences as the peek run; CIs are 95% over starts of the per-start difference."},
              "groups": {}}
    per_start = {}
    for name in GROUPS:
        gi, pool = pools[name]
        ps_peek = peek["per_start"][name]
        sub = np.array(ps_peek["start_index_in_ref"])
        r20 = pool[sub]
        S = len(sub)
        hd, bg = np.full(S, 7, np.int64), np.full(S, 127, np.int64)
        pred = value_np(model, r20, hd, bg).astype(np.float64)
        pred_diff = float(np.abs(pred - np.array(ps_peek["pred"])).max())
        tgt = np.repeat(np.array(TARGETS), S * EPIS)
        ep = np.tile(np.repeat(np.arange(S), EPIS), len(TARGETS))
        seq, after = gen_seq(bg[ep], CAP + max(pdepths) + 8, np.random.default_rng([SEED, 77, gi]))  # identical call
        use = np.arange(S)
        if MAX_STARTS:
            use = use[START_OFF:START_OFF + MAX_STARTS]
        em = np.isin(ep, use)
        res = {"starts": int(len(use)), "selection_check_max_abs_pred_diff_vs_peek": round(pred_diff, 5)}
        pk = {d: np.array(ps_peek[f"played_d{d}"])[use] for d in pdepths}
        ps = {"pred": np.round(pred[use], 4).tolist()}
        played = {}
        for d in DEPTHS:
            KJ = {j: TOPK[d - j + 1] for j in range(2, d + 1)}  # chance layer with j layers left (incl. itself) = layer d-j+1 -> its top-k
            t0 = time.time()
            st0 = dict(ST)
            spins, pieces, end = play_e(model, r20[ep[em]], hd[ep[em]], tgt[em], seq[em], after[em], d)
            tg = tgt[em]
            ev = np.stack([(spins[tg == n] >= n).reshape(len(use), EPIS).mean(1) for n in TARGETS], 1)
            played[d] = ev
            ps[f"played_e{d}"] = np.round(ev, 4).tolist()
            res["per_start"] = {"start_positions": use.tolist(), **ps}  # saved after every depth
            dst = {k: ST.get(k, 0) - st0.get(k, 0) for k in ST}
            dres = {"minutes": round((time.time() - t0) / 60, 2), "topk_used": TOPK[:d] if d else [], "work": dst,
                    "piece_expansions_per_decision": round(dst.get("piece_expansions", 0) / max(1, dst.get("decisions", 1)), 1),
                    "leaf_evals_per_decision": round(dst.get("children_evaluated", 0) / max(1, dst.get("decisions", 1)), 1)}
            if d >= 1:
                dres["root_kept_share_of_live_children"] = round(dst.get("root_kept_children", 0) / max(1, dst.get("root_live_children", 1)), 4)
                for j in range(2, d + 1):
                    dres[f"chance_layer_{d - j + 1}_kept_share_of_live_children"] = round(dst.get(f"kept_children_j{j}", 0) / max(1, dst.get(f"live_children_j{j}", 1)), 4)
            for jn, n in enumerate(TARGETS):
                m = tg == n
                e = {"pred_mean": round(float(pred[use, jn].mean()), 4), "played_mean": round(float(ev[:, jn].mean()), 4), "played_ci95": ci95(ev[:, jn]),
                     "pred_minus_played": round(float((pred[use, jn] - ev[:, jn]).mean()), 4), "pred_minus_played_ci95": ci95(pred[use, jn] - ev[:, jn]),
                     "end_target_dead_cap": [int(((end == k) & m).sum()) for k in (1, 2, 3)], "pieces_mean": round(float(pieces[m].mean()), 2)}
                if d in pk:
                    df = pk[d][:, jn] - ev[:, jn]
                    e[f"peek_d{d}_played_mean"] = round(float(pk[d][:, jn].mean()), 4)
                    e[f"peek_d{d}_minus_e{d}"] = round(float(df.mean()), 4)
                    e[f"peek_d{d}_minus_e{d}_ci95"] = ci95(df)
                if d - 1 in played:
                    df = ev[:, jn] - played[d - 1][:, jn]
                    e[f"e{d}_minus_e{d - 1}"] = round(float(df.mean()), 4)
                    e[f"e{d}_minus_e{d - 1}_ci95"] = ci95(df)
                if d == 0:
                    e["abs_diff_vs_peek_d0_per_start_max"] = round(float(np.abs(pk[0][:, jn] - ev[:, jn]).max()), 4)
                dres[f"P{n}"] = e
            res[f"e{d}"] = dres
            log(name, f"e{d}", " ".join(f"P{n} {dres[f'P{n}']['played_mean']:.3f}" + (f" (dk-ek {dres[f'P{n}'].get(f'peek_d{d}_minus_e{d}', float('nan')):+.3f}±{dres[f'P{n}'].get(f'peek_d{d}_minus_e{d}_ci95', float('nan')):.3f})" if d in pk else "")
                                        for n in TARGETS), f"({dres['minutes']} min, {dres['piece_expansions_per_decision']} piece-exp/decision)")
            result["groups"][name] = res
            json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
        # peek-vs-peek and cross summaries on the same starts
        summ = {}
        for jn, n in enumerate(TARGETS):
            row = {"pred": round(float(pred[use, jn].mean()), 4)}
            for d in DEPTHS:
                row[f"e{d}"] = round(float(played[d][:, jn].mean()), 4)
            for d in pdepths:
                row[f"peek_d{d}"] = round(float(pk[d][:, jn].mean()), 4)
            for d in DEPTHS:
                if d in pk and d > 0:
                    df = pk[d][:, jn] - played[d][:, jn]
                    row[f"d{d}-e{d}"] = [round(float(df.mean()), 4), ci95(df)]
                if d > 0 and d - 1 in played:
                    df = played[d][:, jn] - played[d - 1][:, jn]
                    row[f"e{d}-e{d - 1}"] = [round(float(df.mean()), 4), ci95(df)]
                if d > 0 and d - 1 in pk:  # depth gain without extra information on top of peek d(k-1)? e_k vs d_(k-1)
                    df = played[d][:, jn] - pk[d - 1][:, jn]
                    row[f"e{d}-d{d - 1}"] = [round(float(df.mean()), 4), ci95(df)]
            summ[f"P{n}"] = row
        res["summary"] = summ
        per_start[name] = ps
        result["groups"][name] = res
        json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    result["per_start"] = per_start
    result["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("done", OUTJ)


try:
    main()
finally:
    for f in (g["TMP_IN"], g["TMP_OUT"]):
        if os.path.exists(f):
            os.remove(f)
