"""G5 (docs/GOAL_TASKS.md, docs/UPPER_BOUND_20261222.md): lower/upper bracket of the OPTIMAL P_n on real full boards.

Usage: <venv python> g5_upper_bound.py <model.pt> <out.json> --exe <EdgeVerify.exe with ub-clair> [--round main]
           [--episodes 64] [--beam 16] [--depth 5] [--mode nested|pertarget] [--from-rounds main --per-cell-cap 4]
           [--groups real,pool_high] [--node-budget 20000] [--witness 16:12] [--threads 6] [--gpu-gb 2.5] [--chunks 8]
           [--seed 20261222] [--analyze main,topup] [--ckpt-dir benchmarks/results/m2/g5-ckpt]
       ... --round R --reclair <nodes> [--witness 64:16]   retry unfinished searches of round R (bigger budget / beam)
       ... --round R --crosscheck <k>                      re-derive k exhausted searches per chunk by plain breadth-first enumeration

State = what the player sees: board, hold, current piece + 5 next pieces, 7-bag remainder (real states of
boards_full.jsonl, the E1 selection of e1_root_value_vs_mc.py reproduced; pool_high = E1's 100 high test boards with
E1's fixed 6-piece window). Sequences: the 6 visible pieces forced, everything after random by the 7-bag law.

Lower bound (LB): the search policy b{beam}d{depth} of m5c_mc_lookahead_deep.py (non-anticipative: it reads the
  current piece and the next `depth` <= 5 pieces only). mode nested: one episode per sequence with target 5, the event
  "n spins reached" is read for n = 1..5 from the same episode (any policy is a lower bound for every n). mode
  pertarget: separate episodes per n with the policy aiming at n (E1's definition).
Upper bound (UB) = information relaxation, paired on the same sequences: for an episode in which the policy did NOT
  reach n, EdgeVerify ub-clair searches every move sequence of a player who knows the whole sequence (exhaustive DFS,
  exact transposition table, no beam). Only "exhausted without reaching n" proves that NO player reaches n on that
  sequence; a witness or an unfinished search (node budget / horizon) counts as "possible". So
      UB_n - LB_n = share of sequences where the policy failed and impossibility is not proven   (>= 0 pathwise)
  and E[UB_n] >= clairvoyant value >= optimal P_n >= E[LB_n]. Searches that hit the budget are retried with a
  clairvoyant beam (--witness beam:depth, same policy code with a longer known window) only to label them as
  "possible (witness)" vs "unknown"; both count as possible.
  struct = the cell-count bound alone (StructRemain in UpperBound.cs), reported separately.
Rounds: every invocation is one round (own seed stream, own checkpoints). --from-rounds R selects, among the real
  starts, those with no unresolved failure in rounds R (optionally --per-cell-cap per stratum cell) for more episodes;
  --analyze R1,R2 pools rounds per start. Population means use the first analysed round only (fixed sample size per
  start, unbiased); pooled counts are used for per-start certification (0 unresolved failures in all E episodes ->
  Clopper-Pearson 95% upper limit of the gap = 1 - 0.05^(1/E)).
Round ids of boards_full.jsonl are mapped to integers in memory (cluster bootstrap) and never written.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import subprocess
import sys
import time
import types

import numpy as np

ARGS = sys.argv[1:]


def opt(name, default):
    return type(default)(ARGS[ARGS.index(name) + 1]) if name in ARGS else default


MODEL, OUTJ = ARGS[0], ARGS[1]
EXE = opt("--exe", "")
ROUND = opt("--round", "main")
EPIS, BEAM, DEPTH, MODE = opt("--episodes", 64), opt("--beam", 16), opt("--depth", 5), opt("--mode", "nested")
FROM, CELLCAP = opt("--from-rounds", ""), opt("--per-cell-cap", 0)
GROUPS = opt("--groups", "real,pool_high").split(",")
NODE_BUDGET = opt("--node-budget", 20000)
SUBBLOCK = opt("--subblock", 2400)  # episodes per saved play block
WIT = tuple(int(v) for v in opt("--witness", "16:12").split(":"))
THREADS, GPU_GB, NCHUNK, SEED = opt("--threads", 6), opt("--gpu-gb", 2.5), opt("--chunks", 8), opt("--seed", 20261222)
ANALYZE = [r for r in opt("--analyze", "").split(",") if r]
# --reclair: retry budget in nodes (0 = witness beam only); --crosscheck: exhausted searches per chunk to re-derive
RECLAIR, XCHECK = opt("--reclair", 0), opt("--crosscheck", 0)
RECLAIR_ON = "--reclair" in ARGS
E1_SEED, PER_CELL, CAP, SEQ_UB, NBOOT = 20261215, 32, 300, 128, 1000
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
CKPT = opt("--ckpt-dir", os.path.join(M2, "g5-ckpt"))
os.makedirs(CKPT, exist_ok=True)
t_start = time.time()
MAXN, HOLD_EMPTY, TIDX = 5, 7, 5
PIECES = "ijlostz"
HBUCKETS = [(0, 2), (3, 5), (6, 9), (10, 20)]
HOLDCLS = ["empty", "T", "other"]


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


def import_script(fname, argv):
    """Import an existing benchmark script WITHOUT running its main() (same as e1_root_value_vs_mc.py)."""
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


def load_real():
    """Same reader as e1_root_value_vs_mc.load_real (ids -> integers in memory only)."""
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
    del gid_of
    G, R, HD, CUR, BR, NX = (np.array(a, np.int64) for a in (G, R, HD, CUR, BR, NX))
    excl = np.zeros(n_games, bool)
    excl[list(train_g)] = True
    ok = (R[:, 0] >= 0) & ~excl[G]
    return dict(G=G, R=R, HD=HD, CUR=CUR, BR=BR, NX=NX, ok=ok, n_games=n_games)


def heights(rows20):
    occ = ((rows20[:, :, None].astype(np.int32) >> np.arange(10)) & 1)
    return (occ * np.arange(1, 21)[None, :, None]).max(1)


def build_starts(DP, FS2):
    """E1's start table: real (stratified 12 cells x PER_CELL, seed E1_SEED) + pool_high (100, fixed window)."""
    rng = np.random.default_rng(E1_SEED)
    D = load_real()
    L = np.nonzero(D["ok"])[0]
    mnh = heights(D["R"][L]).min(1)
    hb = np.digitize(mnh, [3, 6, 10])
    hc = np.where(D["HD"][L] == HOLD_EMPTY, 0, np.where(D["HD"][L] == TIDX, 1, 2))
    cellL = hb * 3 + hc
    pop = np.bincount(cellL, minlength=12)
    picks = []
    for j in range(4):
        for c in range(3):
            cand = np.nonzero(cellL == j * 3 + c)[0]
            picks.append(np.sort(rng.choice(cand, min(PER_CELL, len(cand)), replace=False)))
    P = np.concatenate(picks)
    rI = L[P]
    T = dict(rows=D["R"][rI], hold=D["HD"][rI], bag0=D["BR"][rI] | (1 << D["CUR"][rI]),
             win=np.concatenate([D["CUR"][rI][:, None], D["NX"][rI]], 1), cell=cellL[P], game=D["G"][rI], hb=hb[P],
             group=np.zeros(len(P), np.int64))
    # pool_high: selection of m5c_mc_lookahead.py -> 200 -> 100 (rng calls reproduced as in e1 deep_pool_starts)
    rng2 = np.random.default_rng(20261214)
    reps = []
    for line in open(os.path.join(M2, "boards.jsonl"), encoding="utf-8"):
        rws = json.loads(line)["rows"]  # rows only
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        if len(rws) > 20 or any(v < 0 or v >= 1023 for v in rws):
            continue
        reps.append(rws + [0] * (20 - len(rws)))
    nrep = len(np.unique(np.array(reps, np.int64), axis=0))
    del reps
    rng2.choice(nrep, min(500, nrep), replace=False)
    root_np = np.load(os.path.join(M2, "m5b-pool-1000000-root.npy"))
    test_np = DP.is_test(root_np)
    mn = DP.heights_np(root_np).min(1)
    hi = np.sort(rng2.choice(np.nonzero(test_np & (mn >= 8))[0], 500, replace=False))
    sub_rng, pick_rng = np.random.default_rng(20261214 + 1), np.random.default_rng(20261214 + 2)
    out = None
    for name, n in {"replay": 500, "pool_high": 500}.items():
        sub = np.sort(sub_rng.choice(n, 200, replace=False))
        pk = np.sort(pick_rng.choice(200, 100, replace=False))
        if name == "pool_high":
            out = root_np[hi[sub[pk]]].astype(np.int64)
    n = len(out)
    wseq, _ = FS2.gen_seq_forced(np.full(n, 127), np.full((n, 6), -1), 6, np.random.default_rng([E1_SEED, 3]))
    ph = dict(rows=out, hold=np.full(n, HOLD_EMPTY), bag0=np.full(n, 127), win=wseq.astype(np.int64), cell=np.full(n, -1),
              game=np.full(n, -1), hb=np.full(n, -1), group=np.ones(n, np.int64))
    S = {k: np.concatenate([T[k], ph[k]]) for k in T}
    S["pop"], S["n_games"], S["n_real"] = pop, D["n_games"], len(P)
    return S


def chunk_episodes(FS2, S, cidx, ci, tag, epis, tgts):
    """Episode table of one chunk (deterministic: seed, round tag, chunk index)."""
    rseed = int.from_bytes(tag.encode()[:6].ljust(6, b"\0"), "little")
    Sc = len(cidx)
    ep = np.tile(np.repeat(np.arange(Sc), epis), len(tgts))
    tgt = np.repeat(np.array(tgts), Sc * epis)
    seq, after = FS2.gen_seq_forced(S["bag0"][cidx][ep], S["win"][cidx][ep], CAP + 5 + 8, np.random.default_rng([SEED, 77, rseed, ci]))
    return ep, tgt, seq, after, S["rows"][cidx][ep], S["hold"][cidx][ep]


def run_clair(rows, hold, tgt, seq, budget):
    """EdgeVerify ub-clair on episodes (rows [F,20], hold, target, seq [F, >= SEQ_UB]) -> best, status, struct, nodes."""
    fin = os.path.join(CKPT, f"tmp-{os.getpid()}-clair-in.bin")
    fout = os.path.join(CKPT, f"tmp-{os.getpid()}-clair-out.bin")
    rec = np.zeros(len(rows), np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("s0", "u1"), ("tgt", "u1"), ("pad", "u1"), ("seq", "u1", SEQ_UB)]))
    rec["rows"], rec["hold"], rec["tgt"], rec["seq"] = rows, hold, tgt, seq[:, :SEQ_UB]
    with open(fin, "wb") as f:
        f.write(b"UBC1" + np.array([len(rows), SEQ_UB], "<i4").tobytes() + rec.tobytes())
    r = subprocess.run([EXE, "ub-clair", fin, fout, str(THREADS), str(budget)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("ub-clair failed: " + r.stderr[-2000:])
    log("  ub-clair:", r.stdout.strip().splitlines()[-1])
    raw = np.fromfile(fout, np.uint8)
    assert raw[:4].tobytes() == b"UBR1" and int(np.frombuffer(raw[4:8].tobytes(), "<i4")[0]) == len(rows)
    res = raw[12:].reshape(len(rows), 16)
    os.remove(fin); os.remove(fout)
    return res[:, 0].astype(np.int64), res[:, 1].astype(np.int64), res[:, 2].astype(np.int64), np.ascontiguousarray(res[:, 8:16]).view("<i8")[:, 0].copy()


def ckpt_name(tag, ci, n):
    return os.path.join(CKPT, f"g5-{tag}-c{ci}of{n}.npz")


def load_round(tag):
    """All chunks of a round -> per-episode table."""
    files = sorted(f for f in os.listdir(CKPT) if f.startswith(f"g5-{tag}-c") and f.endswith(".npz") and ".play." not in f)
    if not files:
        raise SystemExit(f"no checkpoints for round {tag}")
    n = int(files[0].split("of")[-1][:-4])
    if len(files) != n:   # chunks are a random partition of the starts, so a partial round is an unbiased subsample
        log(f"round {tag}: only {len(files)} of {n} chunks present")
    zs = [np.load(os.path.join(CKPT, f)) for f in files]
    keys = ["start", "tgt", "spins", "end", "pieces", "cbest", "cstatus", "cnodes", "cstruct", "wspins"]
    out = {k: np.concatenate([z[k] for z in zs]) for k in keys}
    out["meta"] = {k: zs[0][k].item() for k in ("episodes", "beam", "depth", "mode", "node_budget")}
    out["minutes"] = float(sum(z["minutes"] for z in zs))
    out["chunks"] = [len(files), n]
    return out


def unresolved_matrix(T, S):
    """Per start and n: episodes, LB successes, proven-impossible, witness, unknown, struct-impossible."""
    cnt = np.zeros((S, MAXN, 6), np.int64)
    for j, n in enumerate(range(1, MAXN + 1)):
        use = T["tgt"] >= n if T["meta"]["mode"] == "nested" else T["tgt"] == n
        st = T["start"][use]
        ok = T["spins"][use] >= n
        best = np.maximum(T["cbest"][use], T["wspins"][use])
        wit = ~ok & (best >= n)
        imp = ~ok & ~wit & (T["cstatus"][use] == 0)
        unk = ~ok & ~wit & ~imp
        simp = ~ok & (T["cstruct"][use] >= 0) & (T["cstruct"][use] < n)
        for q, m in enumerate((np.ones(len(st), bool), ok, imp, wit, unk, simp)):
            cnt[:, j, q] = np.bincount(st[m], minlength=S)
    return cnt


def run_round(DP, FS2, model, S):
    NS = len(S["rows"])
    gsel = np.zeros(NS, bool)
    if "real" in GROUPS:
        gsel |= S["group"] == 0
    if "pool_high" in GROUPS:
        gsel |= S["group"] == 1
    if FROM:
        cnt = sum(unresolved_matrix(load_round(r), NS) for r in FROM.split(","))
        clean = (cnt[:, :, 0].min(1) > 0) & ((cnt[:, :, 3] + cnt[:, :, 4]).sum(1) == 0) & (S["group"] == 0)
        if CELLCAP > 0:
            rng = np.random.default_rng([SEED, 5])
            keep = np.zeros(NS, bool)
            for c in range(12):
                cand = np.nonzero(clean & (S["cell"] == c))[0]
                keep[rng.choice(cand, min(CELLCAP, len(cand)), replace=False)] = True
            clean = keep
        gsel &= clean
    starts = np.nonzero(gsel)[0]
    log("round", ROUND, "starts", len(starts), "episodes", EPIS, f"policy b{BEAM}d{DEPTH}", MODE)
    chunks = np.array_split(np.random.default_rng([SEED, 4]).permutation(starts), NCHUNK)
    tgts = (5,) if MODE == "nested" else (1, 2, 3, 4, 5)
    for ci, cidx in enumerate(chunks):
        fn = ckpt_name(ROUND, ci, NCHUNK)
        if os.path.exists(fn):
            log("chunk", ci, "exists")
            continue
        t0 = time.time()
        Sc = len(cidx)
        ep, tgt, seq, after, rows, hold = chunk_episodes(FS2, S, cidx, ci, ROUND, EPIS, tgts)
        # the played episodes are saved in sub-blocks, so a GPU fault under a shared card loses only one block
        pfn = fn[:-4] + ".play.npz"
        NE = len(tgt)
        spins, pieces, end = np.zeros(NE, np.int64), np.zeros(NE, np.int64), np.zeros(NE, np.int64)
        done, play_min = 0, 0.0
        if os.path.exists(pfn):
            zp = np.load(pfn)
            assert (zp["start"] == cidx[ep]).all()
            done = int(zp["done"]) if "done" in zp else NE
            spins[:done], pieces[:done], end[:done], play_min = zp["spins"][:done], zp["pieces"][:done], zp["end"][:done], float(zp["minutes"])
        while done < NE:
            tb = time.time()
            sl = slice(done, min(NE, done + SUBBLOCK))
            spins[sl], pieces[sl], end[sl] = DP.play_la(model, rows[sl], hold[sl], tgt[sl], CAP, seq[sl], after[sl], DEPTH, BEAM, DP.block_for(DEPTH, BEAM))
            done, play_min = sl.stop, play_min + (time.time() - tb) / 60
            np.savez(pfn + ".tmp.npz", start=cidx[ep], spins=spins, pieces=pieces, end=end, minutes=play_min, done=done)
            os.replace(pfn + ".tmp.npz", pfn)
        t0 = time.time() - play_min * 60
        t1 = time.time()
        cbest = np.full(NE, -1, np.int64); cstatus = np.full(NE, -1, np.int64); cnodes = np.zeros(NE, np.int64)
        cstruct = np.full(NE, -1, np.int64); wspins = np.full(NE, -1, np.int64)
        fail = np.nonzero(spins < tgt)[0]
        if len(fail):
            cbest[fail], cstatus[fail], cstruct[fail], cnodes[fail] = run_clair(rows[fail], hold[fail], tgt[fail], seq[fail], NODE_BUDGET)
            # label unfinished searches with a clairvoyant beam (label only; "unknown" and "witness" both count as possible)
            und = fail[(cstatus[fail] >= 2) & (cbest[fail] < tgt[fail])]
            if len(und) and WIT[0] > 0:
                ws, _, _ = DP.play_la(model, rows[und], hold[und], tgt[und], CAP, seq[und], after[und], WIT[1], WIT[0], DP.block_for(WIT[1], WIT[0]))
                wspins[und] = ws
        mins = (time.time() - t0) / 60
        np.savez(fn, start=cidx[ep], tgt=tgt, spins=spins, end=end, pieces=pieces, cbest=cbest, cstatus=cstatus, cnodes=cnodes,
                 cstruct=cstruct, wspins=wspins, minutes=mins, episodes=EPIS, beam=BEAM, depth=DEPTH, mode=MODE, node_budget=NODE_BUDGET)
        os.remove(pfn)
        log(f"chunk {ci}: {Sc} starts, {NE} episodes, play {(t1 - t0) / 60:.1f} min, total {mins:.1f} min; failed {len(fail)}"
            f" status {np.bincount(cstatus[fail], minlength=4).tolist() if len(fail) else []}; mean spins {spins.mean():.3f}")


def round_chunks(tag):
    files = sorted(f for f in os.listdir(CKPT) if f.startswith(f"g5-{tag}-c") and f.endswith(".npz") and ".play." not in f)
    for f in files:
        z = dict(np.load(os.path.join(CKPT, f)))
        ci = int(f.split("-c")[-1].split("of")[0])
        yield os.path.join(CKPT, f), ci, z


def reclair(DP, FS2, model, S, tag, budget, wit):
    """Retry the unfinished clairvoyant searches of a round with a larger node budget and/or a stronger witness beam.
    The checkpoint keeps the first result in cstatus0/cbest0; a retry never turns a proof into a non-proof."""
    for fn, ci, z in round_chunks(tag):
        tgts = (5,) if z["mode"].item() == "nested" else (1, 2, 3, 4, 5)
        st = z["start"]
        cidx = st[:len(st) // len(tgts)][::int(z["episodes"])]
        ep, tgt, seq, after, rows, hold = chunk_episodes(FS2, S, cidx, ci, tag, int(z["episodes"]), tgts)
        assert (cidx[ep] == st).all() and (tgt == z["tgt"]).all()
        und = np.nonzero((z["cstatus"] >= 2) & (np.maximum(z["cbest"], z["wspins"]) < z["tgt"]))[0]
        if "cstatus0" not in z:
            z["cstatus0"], z["cbest0"], z["cnodes0"], z["wspins0"] = z["cstatus"].copy(), z["cbest"].copy(), z["cnodes"].copy(), z["wspins"].copy()
        if len(und) and budget > 0:
            b, s_, _, nd = run_clair(rows[und], hold[und], tgt[und], seq[und], budget)
            z["cbest"][und] = np.maximum(z["cbest"][und], b)
            z["cstatus"][und], z["cnodes"][und] = s_, nd
            und = und[(s_ >= 2) & (z["cbest"][und] < tgt[und])]
        if len(und) and wit[0] > 0:
            ws, _, _ = DP.play_la(model, rows[und], hold[und], tgt[und], CAP, seq[und], after[und], wit[1], wit[0], DP.block_for(wit[1], wit[0]))
            z["wspins"][und] = np.maximum(z["wspins"][und], ws)
        z["reclair_budget"], z["reclair_witness"] = budget, np.array(wit)
        np.savez(fn, **z)
        log("reclair", os.path.basename(fn), "retried", int(((z["cstatus0"] >= 2)).sum()), "still unfinished",
            int(((z["cstatus"] >= 2) & (np.maximum(z["cbest"], z["wspins"]) < z["tgt"])).sum()))


def crosscheck(DP, FS2, S, tag, limit, max_frontier=150000):
    """Independent recomputation of the clairvoyant maximum for exhausted searches: level-by-level breadth-first
    enumeration of EVERY reachable (board, hold) with fullboard-expand (Pilot.Expand), no pruning, no bound."""
    rng = np.random.default_rng([SEED, 31])
    out = {"checked": 0, "equal": 0, "mismatch": [], "skipped_large": 0}
    for fn, ci, z in round_chunks(tag):
        tgts = (5,) if z["mode"].item() == "nested" else (1, 2, 3, 4, 5)
        st = z["start"]
        cidx = st[:len(st) // len(tgts)][::int(z["episodes"])]
        ep, tgt, seq, after, rows, hold = chunk_episodes(FS2, S, cidx, ci, tag, int(z["episodes"]), tgts)
        cand = np.nonzero((z["cstatus"] == 0) & (z["cnodes"] > 0))[0]
        cand = rng.permutation(cand)[:limit]
        for e in cand:
            front = {(tuple(int(v) for v in rows[e]), int(hold[e])): 0}
            best, t, big = 0, 0, False
            while front and best < tgt[e] and t < SEQ_UB:
                keys = list(front.keys())
                recs = np.zeros(len(keys), DP.REC)
                recs["rows"][:, :20] = np.array([k[0] for k in keys], np.uint16)
                recs["hold"] = [k[1] for k in keys]
                recs["bag"] = 1 << int(seq[e, t])
                owner, ch = DP.run_expand_fast(recs)
                sp = np.array([front[k] for k in keys])[owner] + (ch["kind"] != 0)
                nxt = {}
                r20 = ch["rows"][:, :20]
                for i in range(len(ch)):
                    k = (tuple(int(v) for v in r20[i]), int(ch["hold"][i]))
                    if nxt.get(k, -1) < sp[i]:
                        nxt[k] = int(sp[i])
                if len(sp):
                    best = max(best, int(sp.max()))
                front, t = nxt, t + 1
                if len(front) > max_frontier:
                    big = True
                    break
            if big:
                out["skipped_large"] += 1
                continue
            best = min(best, int(tgt[e]))
            out["checked"] += 1
            if best == int(z["cbest"][e]):
                out["equal"] += 1
            else:
                out["mismatch"].append({"chunk": ci, "episode": int(e), "bfs": best, "dfs": int(z["cbest"][e])})
        log("crosscheck", os.path.basename(fn), out["checked"], "checked", out["equal"], "equal")
    return out


def cp_upper(k, n, conf=0.95):
    """One-sided Clopper-Pearson upper limit of a proportion (k successes of n): p with P(Bin(n, p) <= k) = 1 - conf."""
    import math
    k, n = np.asarray(k).astype(np.int64), np.asarray(n).astype(np.int64)
    out = np.ones(k.shape)
    cache = {}
    for idx in np.ndindex(k.shape):
        kk, nn = int(k[idx]), int(n[idx])
        if kk >= nn:
            continue
        if (kk, nn) not in cache:
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) / 2
                cdf = sum(math.comb(nn, i) * mid ** i * (1 - mid) ** (nn - i) for i in range(kk + 1))
                lo, hi = (mid, hi) if cdf > 1 - conf else (lo, mid)
            cache[(kk, nn)] = hi
        out[idx] = cache[(kk, nn)]
    return out


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def analyze(FS2, S, rounds):
    NS, NR = len(S["rows"]), S["n_real"]
    tabs = [load_round(r) for r in rounds]
    cnts = [unresolved_matrix(t, NS) for t in tabs]
    first, pooled = cnts[0], sum(cnts)
    out = {"rounds": {r: dict(t["meta"], minutes=round(t["minutes"], 1), episodes_total=int(len(t["tgt"])), chunks_present_of=t["chunks"],
                              starts=int((c[:, 0, 0] > 0).sum()),
                              failed_episodes=int((t["spins"] < t["tgt"]).sum()),
                              clair_status_counts=dict(zip(["exhausted", "witness", "budget", "horizon"],
                                                           np.bincount(t["cstatus"][t["cstatus"] >= 0], minlength=4).tolist())),
                              clair_nodes_total=int(t["cnodes"].sum()),
                              clair_nodes_p50_p90_max=[int(v) for v in np.percentile(t["cnodes"][t["cstatus"] >= 0], [50, 90, 100])] if (t["cstatus"] >= 0).any() else None)
                       for r, t, c in zip(rounds, tabs, cnts)}}
    # an exhausted search covers every path, the policy's own path included: its maximum cannot be below the policy
    out["check_exhausted_best_ge_policy_spins"] = {"exhausted": int(sum((t["cstatus"] == 0).sum() for t in tabs)),
                                                   "violations": int(sum(((t["cstatus"] == 0) & (t["cbest"] < t["spins"])).sum() for t in tabs))}
    real = np.arange(NS) < NR
    st = FS2.Strat(S["cell"][:NR], S["game"][:NR], S["n_games"], S["pop"], NBOOT, np.random.default_rng([SEED, 9]))

    def rates(c):
        e = np.maximum(c[:, :, 0], 1)
        lb = c[:, :, 1] / e
        gap = (c[:, :, 3] + c[:, :, 4]) / e
        return lb, lb + gap, gap, c[:, :, 2] / e, c[:, :, 3] / e, c[:, :, 4] / e, 1 - c[:, :, 5] / e

    # ---- population means (first round only: same number of episodes for every start) ----
    lb, ub, gap, imp, wit, unk, sub_ = rates(first)
    has = first[:, 0, 0] > 0
    names = ["lb", "ub", "gap", "failed_proven_impossible", "failed_witness", "failed_unknown", "struct_ub"]
    means = {}
    subsets = {"overall": np.ones(NR, bool)}
    for j, (a, b) in enumerate(HBUCKETS):
        subsets[f"h{a}-{b}"] = S["hb"][:NR] == j
    cov = has[:NR]   # real starts covered by the first round (all of them unless the round is partial)
    out["real_starts_covered"] = {"covered": int(cov.sum()), "of": int(NR),
                                  "per_cell": np.bincount(S["cell"][:NR][cov], minlength=12).tolist()}
    for sname, sm in subsets.items():
        sm = sm & cov
        e = {"starts": int(sm.sum())}
        for j in range(MAXN):
            X = np.stack([a[:NR, j] for a in (lb, ub, gap, imp, wit, unk, sub_)], 1)
            pt, bt = st.est(X, sm)
            e[f"P{j + 1}"] = {nm: {"est": r4(pt[q]), "ci95": [r4(np.percentile(bt[:, q], 2.5)), r4(np.percentile(bt[:, q], 97.5))]}
                              for q, nm in enumerate(names)}
        means[sname] = e
    if has[NR:].any():
        m = ~real & has
        e = {"starts": int(m.sum())}
        rng = np.random.default_rng([SEED, 21])
        mult = rng.multinomial(m.sum(), np.full(m.sum(), 1.0 / m.sum()), size=NBOOT) / m.sum()
        for j in range(MAXN):
            X = np.stack([a[m, j] for a in (lb, ub, gap, imp, wit, unk, sub_)], 1)
            bt = mult @ X
            e[f"P{j + 1}"] = {nm: {"est": r4(X[:, q].mean()), "ci95": [r4(np.percentile(bt[:, q], 2.5)), r4(np.percentile(bt[:, q], 97.5))]}
                              for q, nm in enumerate(names)}
        means["pool_high"] = e
    out["means_first_round"] = {"round": rounds[0], "note": "real: population-weighted (12 cells) with game-cluster bootstrap; "
                                "gap = ub - lb = share of sequences where the policy failed and impossibility is not proven", "by_subset": means}

    # ---- per-start brackets ----
    w = st.weights(cov)
    w = w / w.sum()

    def brackets(c, label):
        e_ = c[:NR, :, 0]
        unres = c[:NR, :, 3] + c[:NR, :, 4]
        fails = e_ - c[:NR, :, 1]
        gap_pt = np.where(cov[:, None], unres / np.maximum(e_, 1), np.inf)
        gap_hi = np.where(cov[:, None], cp_upper(unres, np.maximum(e_, 1)), np.inf)
        lb_pt = np.where(cov[:, None], c[:NR, :, 1] / np.maximum(e_, 1), -np.inf)
        lb_lo = np.where(cov[:, None], 1 - cp_upper(fails, np.maximum(e_, 1)), -np.inf)
        fails = np.where(cov[:, None], fails, 1)
        unres = np.where(cov[:, None], unres, 1)
        o = {"episodes_per_start_min_median_max": [int(e_[cov, 0].min()), int(np.median(e_[cov, 0])), int(e_[cov, 0].max())], "starts": int(cov.sum())}
        for j in range(MAXN):
            d = {}
            for thr in (0.005, 0.01, 0.02):
                d[f"bracket_point_le_{thr}"] = {"starts": int((gap_pt[:, j] <= thr).sum()), "pop_share": r4((w * (gap_pt[:, j] <= thr)).sum())}
                d[f"bracket_cp95_le_{thr}"] = {"starts": int((gap_hi[:, j] <= thr).sum()), "pop_share": r4((w * (gap_hi[:, j] <= thr)).sum())}
                d[f"lb_alone_point_ge_{1 - thr}"] = {"starts": int((lb_pt[:, j] >= 1 - thr).sum()), "pop_share": r4((w * (lb_pt[:, j] >= 1 - thr)).sum())}
                d[f"lb_alone_cp95_ge_{1 - thr}"] = {"starts": int((lb_lo[:, j] >= 1 - thr).sum()), "pop_share": r4((w * (lb_lo[:, j] >= 1 - thr)).sum())}
            d["zero_failures"] = {"starts": int((fails[:, j] == 0).sum()), "pop_share": r4((w * (fails[:, j] == 0)).sum())}
            d["zero_unresolved"] = {"starts": int((unres[:, j] == 0).sum()), "pop_share": r4((w * (unres[:, j] == 0)).sum())}
            d["rescued_by_ub"] = {"starts": int(((unres[:, j] == 0) & (fails[:, j] > 0)).sum()),
                                  "pop_share": r4((w * ((unres[:, j] == 0) & (fails[:, j] > 0))).sum()),
                                  "note": "policy failed at least once, every failure proven impossible"}
            by_h = {}
            for jj, (a, b) in enumerate(HBUCKETS):
                m = (S["hb"][:NR] == jj) & cov
                wh = w[m] / w[m].sum()
                by_h[f"h{a}-{b}"] = {"starts": int(m.sum()), "zero_unresolved_pop_share": r4((wh * (unres[m, j] == 0)).sum()),
                                     "zero_failures_pop_share": r4((wh * (fails[m, j] == 0)).sum()),
                                     "bracket_cp95_le_0.02_pop_share": r4((wh * (gap_hi[m, j] <= 0.02)).sum()),
                                     "bracket_cp95_le_0.01_pop_share": r4((wh * (gap_hi[m, j] <= 0.01)).sum()),
                                     "bracket_cp95_le_0.005_pop_share": r4((wh * (gap_hi[m, j] <= 0.005)).sum())}
            d["by_height"] = by_h
            o[f"P{j + 1}"] = d
        o["note"] = (label + "; point = estimated gap; cp95 = one-sided 95% Clopper-Pearson upper limit of the gap (lower limit of LB "
                     "for lb_alone); pop_share = stratified population weight of the real-state distribution")
        return o
    out["per_start_first_round"] = brackets(first, f"round {rounds[0]}")
    if len(rounds) > 1:
        out["per_start_pooled"] = brackets(pooled, "rounds pooled: " + ",".join(rounds))
        tp = pooled[:NR, 0, 0] > first[:NR, 0, 0]
        if tp.any():
            e_ = pooled[:NR, :, 0]; unres = pooled[:NR, :, 3] + pooled[:NR, :, 4]; fails = e_ - pooled[:NR, :, 1]
            gh = cp_upper(unres, e_)
            o = {"starts_topped_up": int(tp.sum()), "episodes_per_start": int(e_[tp, 0].min())}
            for j in range(MAXN):
                o[f"P{j + 1}"] = {"zero_failures": int((fails[tp, j] == 0).sum()), "zero_unresolved": int((unres[tp, j] == 0).sum()),
                                  "cp95_le_0.005": int((gh[tp, j] <= 0.005).sum()), "cp95_le_0.01": int((gh[tp, j] <= 0.01).sum()),
                                  "cp95_le_0.02": int((gh[tp, j] <= 0.02).sum()),
                                  "failures_total": int(fails[tp, j].sum()), "unresolved_total": int(unres[tp, j].sum()),
                                  "episodes_total": int(e_[tp, j].sum())}
            out["topped_up_starts"] = o
    out["per_start_table"] = {"note": "real starts in E1 order then pool_high; columns per n: episodes, lb successes, failed+proven impossible, "
                              "failed+witness, failed+unknown, failed+struct impossible (pooled rounds)",
                              "min_height": heights(S["rows"]).min(1).tolist(), "group": S["group"].tolist(),
                              "counts": pooled.tolist()}
    return out


def main():
    FS2 = import_script("m5c_mc_fullstate_v2.py", [MODEL, OUTJ, "--gpu-gb", str(GPU_GB), "--threads", "1"])
    DP = import_script("m5c_mc_lookahead_deep.py", [MODEL, OUTJ, "--threads", str(THREADS)])
    import torch
    torch.set_num_threads(1)
    S = build_starts(DP, FS2)
    log("starts: real", S["n_real"], "pool_high", len(S["rows"]) - S["n_real"])
    try:
        if RECLAIR_ON or XCHECK:
            assert EXE and os.path.exists(EXE)
            DP.EXE = FS2.EXE = EXE
            if RECLAIR_ON:
                sd = torch.load(MODEL, map_location=DP.dev)
                model = DP.MLP(sd["net.0.weight"].shape[1]).to(DP.dev)
                model.load_state_dict(sd)
                model.eval()
                reclair(DP, FS2, model, S, ROUND, RECLAIR, WIT)
            if XCHECK:
                res = crosscheck(DP, FS2, S, ROUND, XCHECK)
                json.dump(res, open(OUTJ, "w", encoding="utf-8"), indent=1)
                log("crosscheck", res["checked"], "equal", res["equal"], "mismatch", len(res["mismatch"]), "skipped", res["skipped_large"])
            return
        if not ANALYZE:
            assert EXE and os.path.exists(EXE), "--exe <EdgeVerify.exe built from the current tree (ub-clair)> is required"
            DP.EXE = FS2.EXE = EXE  # one move generator for LB and UB
            DP.TMP_IN = DP.TMP_IN.replace(M2, CKPT); DP.TMP_OUT = DP.TMP_OUT.replace(M2, CKPT)
            sd = torch.load(MODEL, map_location=DP.dev)
            model = DP.MLP(sd["net.0.weight"].shape[1]).to(DP.dev)
            model.load_state_dict(sd)
            model.eval()
            run_round(DP, FS2, model, S)
        rounds = ANALYZE or [ROUND]
        res = analyze(FS2, S, rounds)
        res["config"] = {"model": os.path.relpath(MODEL, ROOT).replace("\\", "/"), "seed": SEED, "e1_seed": E1_SEED, "cap": CAP,
                         "sequence_length_for_ub": SEQ_UB, "analysed_rounds": rounds,
                         "exe": "EdgeVerify built from the working tree into a scratch directory (same move generator for LB and UB)"}
        res["minutes"] = round((time.time() - t_start) / 60, 1)
        json.dump(res, open(OUTJ, "w", encoding="utf-8"), indent=1)
        log("written", os.path.basename(OUTJ))
    finally:
        for f in list(DP.TMP_ALL) + [DP.TMP_IN, DP.TMP_OUT, FS2.TMP_IN, FS2.TMP_OUT]:
            if os.path.exists(f):
                os.remove(f)


if __name__ == "__main__":
    main()
