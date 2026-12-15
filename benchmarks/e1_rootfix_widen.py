"""E1 with the corrected root value AND a policy that widens on a beam dead end (companion of e1_rootfix.py).

Policy "widen" (b{B}d{d}w): the E1 lookahead policy (m5c_mc_lookahead_deep.decide) unchanged, except when every kept
line dies on a known piece before level d (no target hit): the same search is redone at full width (beam 10**6, no
pruning); if a line there reaches level d or hits the target, its first move is played, otherwise the original fallback
move is kept (every move dies). Root value = corrected backed-up value (e1_rootfix.py "fixed") of the search whose move
is played: kept-beam value if the kept tree reached level d / hit; else the full-width value if it survives; else 0.

MC: e1_root_value_vs_mc.main() with the same starts, the same piece sequences (same seeds) and the same statistics/gate;
only decide() / root_value() are replaced and the checkpoints go to a NEW directory (benchmarks/results/m2/e1-rootfix-widen-ckpt).

Usage: <venv python> e1_rootfix_widen.py <model.pt> <out.json> [--configs 8:1] [--gpu-gb 1.8] [--threads 6]
           [--block-states 40000]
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

A = sys.argv[1:]


def opt(name, default):
    return type(default)(A[A.index(name) + 1]) if name in A else default


MODEL, OUTJ = A[0], A[1]
CFG, GPU_GB, THREADS, BLOCK = opt("--configs", "8:1"), opt("--gpu-gb", 1.8), opt("--threads", 6), opt("--block-states", 40000)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
CK = os.path.join(M2, "e1-rootfix-widen-ckpt")
os.makedirs(CK, exist_ok=True)
src_path = os.path.join(HERE, "e1_root_value_vs_mc.py")
src = open(src_path, encoding="utf-8").read()
E = types.ModuleType("e1")
E.__file__ = src_path
_old = sys.argv
sys.argv = [src_path, MODEL, OUTJ, "--configs", CFG, "--per-cell", "32", "--episodes", "32", "--chunks", "6",
            "--threads", str(THREADS), "--gpu-gb", str(GPU_GB), "--budget-min", "1000", "--ckpt-dir", CK,
            "--block-states", str(BLOCK)]
try:
    exec(compile(src[:src.rindex("\ntry:\n    main()")], src_path, "exec"), E.__dict__)
finally:
    sys.argv = _old
DP, FS2 = E.DP, E.FS2
MAXN = E.MAXN
WIDE = 10 ** 6
STATS = {"decide_roots": 0, "dead_end_roots": 0, "widened_survivor_roots": 0}


def search(model, rows, hold, rem, seqs, afters, depth, beam):
    """E1 root_value(), additionally returning the four first-move fields that play_la needs."""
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
    fields = tuple(x[c] for x in c0) if c0 is not None else None
    return has, fields, val, lvl, done


def widened(model, rows, hold, rem, seqs, afters, depth, beam):
    """policy 'widen': returns has, (rows, hold, spin, piece) of the played move, fixed root value, level, hit."""
    has, f, val, lvl, done = search(model, rows, hold, rem, seqs, afters, depth, beam)
    R = len(rows)
    STATS["decide_roots"] += R
    dead = (lvl >= 0) & (lvl < depth) & ~done
    val = np.where(dead, 0.0, val)
    if f is not None:
        full = [np.zeros((R,) + x.shape[1:], x.dtype) for x in f]
        for q in range(4):
            full[q][has] = f[q]
    di = np.nonzero(dead)[0]
    STATS["dead_end_roots"] += len(di)
    step = 50 if depth <= 1 else 2
    for b in range(0, len(di), step):
        ix = di[b:b + step]
        h2, f2, v2, l2, d2 = search(model, rows[ix], hold[ix], rem[ix], seqs[ix], afters[ix], depth, WIDE)
        ok = (l2 == depth) | d2
        if ok.any():
            pos = np.cumsum(h2) - 1   # index into f2 per root with a move
            sel = np.nonzero(ok)[0]
            for q in range(4):
                full[q][ix[sel]] = f2[q][pos[sel]]
            val[ix[sel]] = v2[sel]
            STATS["widened_survivor_roots"] += len(sel)
    fo = tuple(x[has] for x in full) if f is not None else None
    return has, fo, val, lvl, done


def decide_w(model, rows, hold, rem, seqs, afters, depth, beam):
    has, f, _, _, _ = widened(model, rows, hold, rem, seqs, afters, depth, beam)
    return has, f


def root_value_w(model, rows, hold, rem, seqs, afters, depth, beam):
    has, f, val, lvl, done = widened(model, rows, hold, rem, seqs, afters, depth, beam)
    return has, (f[0], f[1]) if f is not None else None, val, lvl, done


DP.decide = decide_w          # play_la looks decide() up in DP's globals
E.root_value = root_value_w
t0 = time.time()
try:
    E.main()
    r = json.load(open(OUTJ, encoding="utf-8"))
    r["widen"] = {"policy": __doc__.split("\n\n")[1], "stats": STATS, "ckpt_dir": os.path.relpath(CK, ROOT)}
    json.dump(r, open(OUTJ, "w", encoding="utf-8"), indent=1)
    print("widen stats", STATS, f"{(time.time() - t0) / 60:.1f} min", flush=True)
finally:
    for fpath in list(DP.TMP_ALL) + [DP.TMP_IN, DP.TMP_OUT, FS2.TMP_IN, FS2.TMP_OUT]:
        if os.path.exists(fpath):
            os.remove(fpath)
