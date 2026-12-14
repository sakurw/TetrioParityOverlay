"""D1 hold-used root (docs/D1_INTEGRATION_SPEC_20261215.md 3.3): is the b8d1 root value with HoldUsed = true (level 0 =
only "place the current piece, hold unchanged") still close to the rate reached when the same policy plays from that
root under the same restriction (Monte Carlo)?  Also: the free-hold value of the same state (what E1 measured).

Usage: <venv python> -I d1_hold_used_mc.py <model.pt> <outdir> [--per-cell 80] [--episodes 32] [--cap 300]
           [--threads 6] [--seed 20261216] [--gpu-gb 1.8] [--boot 1000] [--chunks 4]

States: benchmarks/results/m2/boards_full.jsonl records with hold_used == true (the player pressed hold on that turn),
  legal rows, rounds with split == "train" excluded (as E1). The root is the state AFTER the hold press:
    hold was empty : cur' = next[0], hold' = cur, next' = next[1:5], R' = bag set before next'[0] = R minus next[0]
    hold was X     : cur' = X,       hold' = cur, next' = next,      R' = R
  (R = bag_rem of the record, empty = 127). Checked against the record's placed / hold_after.
  Stratified by min-height bucket (0-2, 3-5, 6-9, 10-20), --per-cell per bucket, real frequency weights, game-cluster
  bootstrap (Strat of m5c_mc_fullstate_v2.py). Round ids are mapped to integers in memory and never written.
Values (Python, same helpers as e1_root_value_vs_mc.py root_value): restricted root (level-0 children with
  child.hold == root hold only) and free root. MC: first decision restricted the same way, then the unchanged b8d1
  policy (play_la of m5c_mc_lookahead_deep.py); draws: cur' then next'[0] forced, later random from R' (7-bag law).
Writes <outdir>/hold-states.bin (int32 S, then per state ushort rows[20], sbyte hold', short R', sbyte win[5]
  (cur', next'[0..3]), byte bucket, byte identical-root flag), hold-py.f64 [S,2,5] (restricted, free) and hold-mc.json.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import threading
import time
import types

import numpy as np

ARGS = sys.argv[1:]


def opt(name, default):
    return type(default)(ARGS[ARGS.index(name) + 1]) if name in ARGS else default


MODEL, OUTDIR = ARGS[0], ARGS[1]
PER_CELL, EPIS, CAP = opt("--per-cell", 80), opt("--episodes", 32), opt("--cap", 300)
THREADS, SEED, GPU_GB = opt("--threads", 6), opt("--seed", 20261216), opt("--gpu-gb", 1.8)
NBOOT, NCHUNK = opt("--boot", 1000), opt("--chunks", 4)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
os.makedirs(OUTDIR, exist_ok=True)
t_start = time.time()


def log(*a):
    print(f"[{(time.time() - t_start) / 60:6.1f}m]", *a, flush=True)


def import_script(fname, argv):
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


FS2 = import_script("m5c_mc_fullstate_v2.py", [MODEL, OUTDIR, "--gpu-gb", str(GPU_GB), "--threads", "1"])
DP = import_script("m5c_mc_lookahead_deep.py", [MODEL, OUTDIR, "--threads", str(THREADS)])
import torch  # noqa: E402

torch.set_num_threads(1)
dev = DP.dev
MAXN, HOLD_EMPTY, TARGETS = 5, 7, (1, 2, 3, 4, 5)
PIECES = "ijlostz"
HBUCKETS = [(0, 2), (3, 5), (6, 9), (10, 20)]
BEAM, DEPTH = 8, 1

# ---- restriction hook: the NEXT run_expand_fast call of this thread keeps only children with child.hold == rec.hold ----
_orig_expand = DP.run_expand_fast
_tl = threading.local()


def _expand(recs):
    owner, ch = _orig_expand(recs)
    if getattr(_tl, "restrict", False):
        _tl.restrict = False
        keep = ch["hold"].astype(np.int64) == recs["hold"].astype(np.int64)[owner]
        owner, ch = owner[keep], ch[keep]
    return owner, ch


DP.run_expand_fast = _expand


def root_value(model, rows, hold, rem, seqs, afters, depth, beam, restrict):
    """Copy of e1_root_value_vs_mc.root_value (value of the line the policy plays); restrict = HoldUsed root."""
    R = len(rows)
    f_rows, f_hold, f_root, f_rem, f_first = rows, hold, np.arange(R), rem, None
    val = np.zeros(R, np.float64)
    done = np.zeros(R, bool)
    for k in range(depth + 1):
        if len(f_root) == 0:
            break
        recs = np.zeros(len(f_root), DP.REC)
        recs["rows"], recs["hold"], recs["bag"] = f_rows, f_hold, 1 << seqs[f_root, k].astype(np.int64)
        _tl.restrict = bool(restrict and k == 0)
        owner, ch = DP.run_expand_fast(recs)
        _tl.restrict = False
        tot = len(ch)
        if tot == 0:
            break
        root = f_root[owner]
        spin = ch["kind"] != 0
        crem = f_rem[owner] - spin.astype(np.int64)
        v = DP.value_t(model, ch, afters[root, k].astype(np.int64))
        score = np.where(crem <= 0, np.float32(1), v[np.arange(tot), np.clip(crem - 1, 0, MAXN - 1)]).astype(np.float32)
        first = np.arange(tot) if k == 0 else f_first[owner]
        best = DP.group_argmax_sorted(root, score, R)
        upd = (best >= 0) & ~done
        val[upd] = score[best[upd]]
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
    return val


def mask(s):
    m = sum(1 << PIECES.index(c) for c in s)
    return 127 if m == 0 else m


def minus(bag, p):
    r = bag & ~(1 << p)
    return 127 if r == 0 else r


def load_states():
    gid_of, train_g, out = {}, set(), []
    n_used, n_bad, n_illegal = 0, 0, 0
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e["id"] not in gid_of:
            gid_of[e["id"]] = len(gid_of)
        g = gid_of[e["id"]]
        if e.get("split") == "train":
            train_g.add(g)
        if not e["hold_used"]:
            continue
        n_used += 1
        rws = list(e["rows"])
        while rws and rws[-1] == 0:
            rws = rws[:-1]
        if not (len(rws) <= 20 and all(0 <= v < 1023 for v in rws)):
            n_illegal += 1
            continue
        cur, nx, R = PIECES.index(e["cur"]), [PIECES.index(c) for c in e["next"]], mask(e["bag_rem"])
        if (R >> nx[0] & 1) == 0:
            n_bad += 1
            continue
        if e["hold"] is None:
            c2, h2, n2, R2 = nx[0], cur, nx[1:5], minus(R, nx[0])
        else:
            c2, h2, n2, R2 = PIECES.index(e["hold"]), cur, nx[:4], R
        if e.get("placed") is not None and PIECES.index(e["placed"]) != c2 or e.get("hold_after") is not None and PIECES.index(e["hold_after"]) != h2:
            n_bad += 1
            continue
        if (R2 >> n2[0] & 1) == 0:
            n_bad += 1
            continue
        out.append((g, rws + [0] * (20 - len(rws)), h2, R2, [c2] + n2, e["hold"] is None))
    n_games = len(gid_of)
    del gid_of
    keep = [s for s in out if s[0] not in train_g]
    return keep, dict(hold_used_records=n_used, illegal=n_illegal, inconsistent=n_bad, eligible=len(keep),
                      excluded_train_rounds=len(train_g)), n_games


def r4(x):
    return round(float(x), 4)


def ci(b):
    return [r4(np.quantile(b, 0.025)), r4(np.quantile(b, 0.975))]


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = DP.MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    rng = np.random.default_rng(SEED)
    states, src, n_games = load_states()
    G = np.array([s[0] for s in states])
    RW = np.array([s[1] for s in states], np.int64)
    mnh = DP.heights_np(RW).min(1)
    hb = np.digitize(mnh, [3, 6, 10])
    pop = np.bincount(hb, minlength=4)
    log("hold-used states", src, "per bucket", pop.tolist())
    picks = []
    for j in range(4):
        cand = np.nonzero(hb == j)[0]
        picks.append(np.sort(rng.choice(cand, min(PER_CELL, len(cand)), replace=False)))
    P = np.concatenate(picks)
    S = len(P)
    rows = RW[P]
    hold = np.array([states[i][2] for i in P], np.int64)
    rem = np.array([states[i][3] for i in P], np.int64)
    win = np.array([states[i][4] for i in P], np.int64)
    was_empty = np.array([states[i][5] for i in P])
    ident = hold == win[:, 0]   # held piece == current: no swap children, restricted root == free root
    cell, game = hb[P], G[P]
    # states file for the C# bench
    rec = np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("rem", "<i2"), ("win", "i1", 5), ("cell", "u1"), ("ident", "u1")])
    st = np.zeros(S, rec)
    st["rows"], st["hold"], st["rem"], st["win"], st["cell"], st["ident"] = rows, hold, rem, win, cell, ident
    with open(os.path.join(OUTDIR, "hold-states.bin"), "wb") as f:
        f.write(np.int32(S).tobytes())
        f.write(st.tobytes())
    log("picked", S, "identical-root", int(ident.sum()), "hold was empty", int(was_empty.sum()))
    # root values (restricted / free), one root per (state, n)
    seqs = np.stack([win[:, 0], win[:, 1]], 1)
    afters = np.stack([rem, np.array([minus(r, p) for r, p in zip(rem, win[:, 1])])], 1)
    rr = np.zeros((S * MAXN, 40), np.uint16)
    rr[:, :20] = np.repeat(rows, MAXN, 0)
    hh = np.repeat(hold, MAXN)
    nn = np.tile(np.arange(1, MAXN + 1), S)
    sq, af = np.repeat(seqs, MAXN, 0), np.repeat(afters, MAXN, 0)
    vr = root_value(model, rr, hh, nn, sq, af, DEPTH, BEAM, True).reshape(S, MAXN)
    vf = root_value(model, rr, hh, nn, sq, af, DEPTH, BEAM, False).reshape(S, MAXN)
    np.stack([vr, vf], 1).astype(np.float64).tofile(os.path.join(OUTDIR, "hold-py.f64"))
    log("root restricted", vr.mean(0).round(4), "free", vf.mean(0).round(4))
    # MC, restricted first decision
    PLAY = np.zeros((S, MAXN)); DEAD = np.zeros((S, MAXN)); CAPN = np.zeros((S, MAXN))
    chunks = np.array_split(np.arange(S), NCHUNK)
    for ci_, cidx in enumerate(chunks):
        t0 = time.time()
        Sc = len(cidx)
        ep = np.tile(np.repeat(np.arange(Sc), EPIS), len(TARGETS))
        tgt = np.repeat(np.array(TARGETS), Sc * EPIS)
        NE = len(ep)
        forced = np.full((NE, 1), -1, np.int64)
        forced[:, 0] = win[cidx, 1][ep]
        s2, a2 = FS2.gen_seq_forced(rem[cidx][ep], forced, CAP + 5 + 8, np.random.default_rng([SEED, 77, ci_]))
        seq = np.concatenate([win[cidx, 0][ep][:, None].astype(np.int8), s2], 1)
        after = np.concatenate([rem[cidx][ep][:, None].astype(np.int16), a2], 1)
        r0 = np.zeros((NE, 40), np.uint16)
        r0[:, :20] = rows[cidx][ep]
        h0 = hold[cidx][ep].copy()
        # first decision, restricted (blocks of 20000 roots)
        spins0 = np.zeros(NE, np.int64)
        pcs0 = np.zeros(NE, np.int64)
        alive = np.ones(NE, bool)
        for blk in np.array_split(np.arange(NE), max(1, -(-NE // 20000))):
            _tl.restrict = True
            has, c = DP.decide(model, r0[blk], h0[blk], np.minimum(tgt[blk], MAXN), seq[blk, :DEPTH + 1], after[blk, :DEPTH + 1], DEPTH, BEAM)
            _tl.restrict = False
            alive[blk[~has]] = False
            sel = blk[has]
            assert (c[1] == h0[sel]).all(), "restricted first move changed the hold"
            r0[sel], h0[sel] = c[0], c[1]
            spins0[sel] += c[2]
            pcs0[sel] += c[3]
        hitnow = alive & (spins0 >= tgt)
        go = np.nonzero(alive & ~hitnow)[0]
        spins = spins0.copy()
        end = np.where(~alive, 2, np.where(hitnow, 1, 0))
        if len(go):
            sp, pc, en = DP.play_la(model, r0[go, :20], h0[go], tgt[go] - spins0[go], CAP - 1,
                                    seq[go, 1:], after[go, 1:], DEPTH, BEAM, DP.block_for(DEPTH, BEAM))
            spins[go] += sp
            end[go] = en
        ok = spins >= tgt
        PLAY[cidx] = np.stack([ok[tgt == n].reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
        DEAD[cidx] = np.stack([(end[tgt == n] == 2).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
        CAPN[cidx] = np.stack([(end[tgt == n] == 3).reshape(Sc, EPIS).mean(1) for n in TARGETS], 1)
        log(f"chunk {ci_} ({Sc}) {(time.time() - t0) / 60:.1f} min; root {vr[cidx].mean(0).round(3)} played {PLAY[cidx].mean(0).round(3)}")
    np.save(os.path.join(OUTDIR, "hold-played.npy"), PLAY)
    st_ = FS2.Strat(cell, game, n_games, pop, NBOOT, np.random.default_rng([SEED, 9]))
    res = {"config": {"model": os.path.relpath(MODEL, ROOT), "beam": BEAM, "depth": DEPTH, "per_cell": PER_CELL, "episodes": EPIS,
                      "cap": CAP, "seed": SEED, "boot": NBOOT,
                      "note": "cap 300 pieces incl. the first (restricted) placement; first move restricted to child.hold == root hold"},
           "source": src, "picked": int(S), "picked_games": int(len(np.unique(game))), "bucket_population": pop.tolist(),
           "identical_root_share_picked": r4(ident.mean()), "hold_was_empty_share_picked": r4(was_empty.mean()), "groups": {}}
    subs = {"overall": np.ones(S, bool), "root_differs": ~ident, "root_identical": ident}
    for j, (a, b) in enumerate(HBUCKETS):
        subs[f"h{a}-{b}"] = cell == j
    for name, m in subs.items():
        if m.sum() == 0:
            continue
        X = np.concatenate([np.stack([vr[:, j], PLAY[:, j], vr[:, j] - PLAY[:, j], vf[:, j], vf[:, j] - vr[:, j], vf[:, j] - PLAY[:, j],
                                      DEAD[:, j], CAPN[:, j]], 1) for j in range(MAXN)], 1)
        pt, bt = st_.est(X, m)
        e = {"states": int(m.sum()), "games": int(len(np.unique(game[m])))}
        keys = ["root_restricted", "played_restricted", "gap_restricted", "root_free", "free_minus_restricted", "free_minus_played_restricted",
                "dead_share", "cap_share"]
        for j, n in enumerate(TARGETS):
            e[f"P{n}"] = {k: {"est": r4(pt[j * 8 + q]), "ci95": ci(bt[:, j * 8 + q])} for q, k in enumerate(keys)}
            e[f"P{n}"]["max_abs_free_minus_restricted"] = r4(np.abs(vf[m, j] - vr[m, j]).max())
        res["groups"][name] = e
    gate = {}
    for j, n in enumerate(TARGETS):
        ov = res["groups"]["overall"][f"P{n}"]["gap_restricted"]
        hbk = {f"h{a}-{b}": res["groups"][f"h{a}-{b}"][f"P{n}"]["gap_restricted"] for (a, b) in HBUCKETS if f"h{a}-{b}" in res["groups"]}
        gate[f"P{n}"] = {"overall_gap": ov["est"], "overall_ci95": ov["ci95"], "overall_pass_point": abs(ov["est"]) <= 0.01,
                         "height_buckets_fail_point": [k for k, v in hbk.items() if abs(v["est"]) > 0.03],
                         "height_buckets_ci_outside_band": [k for k, v in hbk.items() if v["ci95"][0] > 0.03 or v["ci95"][1] < -0.03]}
    res["gate"] = gate
    res["minutes"] = round((time.time() - t_start) / 60, 2)
    json.dump(res, open(os.path.join(OUTDIR, "hold-mc.json"), "w", encoding="utf-8"), indent=1)
    log("done; gate", {k: (v["overall_gap"], v["overall_ci95"]) for k, v in gate.items()})


try:
    main()
finally:
    for f in list(DP.TMP_ALL) + [DP.TMP_IN, DP.TMP_OUT, FS2.TMP_IN, FS2.TMP_OUT]:
        if os.path.exists(f):
            os.remove(f)
